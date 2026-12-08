//! `response_format` JSON end to end: front end, scheduler and `RuntimeAdapter` over a model-free runtime whose
//! logits always rank an illegal token first. The reply's content must be a JSON document matching the schema, the
//! reasoning stays unconstrained, an unconstrained request in the same batch gets the tokens it gets alone, a schema
//! the masker cannot honour is a 400, and `text` / no `response_format` reach the back end as before.

mod common;

use std::convert::Infallible;
use std::path::Path;
use std::sync::{Arc, Mutex};

use common::{encode, fixed_hooks, fixture, mini_tokenizer, reply, special};
use ink_api::{Frontend, RequestMeta, Response, ServerConfig};
use ink_backend::MockBackend;
use ink_record::Source;
use ink_rt_api::{
    Dump, EngineConfig, Glue, Graphs, LOGIT_ROW, Runtime, RuntimeError, RuntimeStats, SegIn, SpecRuntime, TapFn,
};
use ink_runtime::RuntimeAdapter;
use ink_sched::{Config, EngineBackend};
use ink_text::Tokenizer;
use serde_json::{Value, json};

const SCHEMA: &str = r#"{"type":"object","properties":{"name":{"type":"string","maxLength":5},
  "n":{"type":"integer","minimum":3,"maximum":40},
  "tags":{"type":"array","items":{"enum":["a","b"]},"minItems":1,"maxItems":2}},
  "required":["name","n","tags"],"additionalProperties":false}"#;

/// The fake model's preference at every output position: the scripted token of that position, then a fixed
/// adversarial order (end of sampling, end of message, a new message, a text opener, JSON-breaking bytes, ...), then
/// every other id, whitespace last.
#[derive(Clone)]
struct Model {
    script: Vec<u32>,
    order: Vec<u32>,
}

impl Model {
    /// `ws_first`: whitespace ranks right after the script and the illegal tokens, before every useful token.
    /// `calls`: the scripted reply is a tool call (a header, then a body that is not JSON) instead of reasoning and text.
    /// `header`: the header the scripted call starts with (the tool call case only).
    fn new(tok: &Tokenizer, ws_first: bool, calls: bool, header: &str) -> Self {
        let id = |s: &str| u32::try_from(special(tok, s)).expect("id");
        let text = |s: &str| -> Vec<u32> {
            encode(tok, s)
                .into_iter()
                .map(|t| u32::try_from(t).expect("id"))
                .collect()
        };
        let mut script = vec![id("<|message_model|>"), id("<|content_thinking|>")];
        script.extend(text("I think { not json"));
        script.extend([id("<|end_message|>"), id("<|message_model|>"), id("<|content_text|>")]);
        script.extend(text("not json"));
        script.extend([id("<|end_message|>"), id("<|content_model_end_sampling|>")]);
        if calls {
            script = vec![id("<|message_model|>")];
            script.extend(text(header));
            script.push(id("<|content_invoke_tool_json|>"));
            script.extend(text("not json"));
            script.extend([id("<|end_message|>"), id("<|content_model_end_sampling|>")]);
        }
        let mut order = vec![
            id("<|content_model_end_sampling|>"),
            id("<|end_message|>"),
            id("<|message_model|>"),
            id("<|content_text|>"),
        ];
        order.extend(text("x}],:\"an1{["));
        let ws = text(" \t\n\r");
        if ws_first {
            order.splice(4..4, ws.iter().copied());
        }
        let n = u32::try_from(tok.vocab_size()).expect("small vocabulary");
        order.extend((0..n).filter(|t| !ws.contains(t)));
        order.extend(ws);
        let mut seen = std::collections::HashSet::new();
        order.retain(|t| seen.insert(*t));
        Self { script, order }
    }

    /// Ids by preference at output position `i`.
    fn ranking(&self, i: usize) -> impl Iterator<Item = u32> + '_ {
        self.script
            .get(i)
            .copied()
            .into_iter()
            .chain(self.order.iter().copied())
    }
}

/// What the fake engine saw.
#[derive(Debug, Default)]
struct Log {
    /// `mask_allowed` calls.
    allow_masks: usize,
    /// Largest number of sampling rows in one forward call, and whether such a call mixed masked and unmasked rows.
    most_rows: usize,
    mixed_call: bool,
}

/// Per sampling row of the last call: its output position and the masks applied to it.
struct Row {
    out: usize,
    allowed: Option<Vec<u32>>,
    denied: Vec<i32>,
}

/// A model-free runtime with the adapter test's slot and page bookkeeping; its logit rows rank tokens by [`Model`].
struct FakeEngine {
    model: Model,
    lengths: Vec<usize>,
    /// Per slot: the position of its first sampled token (output position 0).
    start: Vec<Option<usize>>,
    pending: Vec<(usize, usize)>,
    committed: bool,
    rows: Vec<Row>,
    log: Arc<Mutex<Log>>,
}

impl FakeEngine {
    fn new(slots: usize, model: Model, log: Arc<Mutex<Log>>) -> Self {
        Self {
            model,
            lengths: vec![0; slots],
            start: vec![None; slots],
            pending: Vec::new(),
            committed: true,
            rows: Vec::new(),
            log,
        }
    }

    fn pick(&self, r: &Row) -> i32 {
        let ok = |t: u32| {
            r.allowed
                .as_ref()
                .is_none_or(|w| w.get(t as usize / 32).is_some_and(|w| w >> (t % 32) & 1 == 1))
                && !r.denied.contains(&i32::try_from(t).expect("id"))
        };
        // nothing allowed: the device argmax of an all -inf row is id 0
        self.model
            .ranking(r.out)
            .find(|&t| ok(t))
            .map_or(0, |t| i32::try_from(t).expect("id"))
    }
}

impl Runtime for FakeEngine {
    fn identity(&self) -> Source {
        Source::this_build()
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.lengths[slot] = 0;
        self.start[slot] = None;
        Ok(())
    }
    fn length(&self, slot: usize) -> Result<usize, RuntimeError> {
        Ok(self.lengths[slot])
    }
    fn free_pages(&self) -> Result<usize, RuntimeError> {
        let held: usize = self.lengths.iter().map(|l| l.div_ceil(1024)).sum();
        Ok(64 - held)
    }
    fn forward(&mut self, segs: &[SegIn<'_>]) -> Result<usize, RuntimeError> {
        // a step takes time, as on a card: requests submitted together share steps
        std::thread::sleep(std::time::Duration::from_millis(2));
        self.pending = segs.iter().map(|s| (s.slot, s.ids.len())).collect();
        self.committed = false;
        self.rows.clear();
        for s in segs.iter().filter(|s| s.logits == 1) {
            if self.lengths[s.slot] == 0 {
                self.start[s.slot] = None;
            }
            let pos = self.lengths[s.slot] + s.ids.len();
            let start = *self.start[s.slot].get_or_insert(pos);
            self.rows.push(Row {
                out: pos - start,
                allowed: None,
                denied: Vec::new(),
            });
        }
        let mut log = self.log.lock().expect("log");
        log.most_rows = log.most_rows.max(self.rows.len());
        Ok(self.rows.len())
    }
    fn commit(&mut self, kept: &[u32]) -> Result<(), RuntimeError> {
        if self.committed || kept.len() != self.pending.len() {
            return Err(RuntimeError::request("commit does not match the last call".to_owned()));
        }
        self.committed = true;
        for (&(slot, _), &k) in self.pending.iter().zip(kept) {
            self.lengths[slot] += k as usize;
        }
        Ok(())
    }
    /// Logit `-rank` of each ranked id, -inf for the rest and for ids the allow-mask removed.
    fn logits_host(&self, rows: usize, out: &mut Vec<f32>) -> Result<(), RuntimeError> {
        out.clear();
        out.resize(rows * LOGIT_ROW, f32::NEG_INFINITY);
        for (r, row) in self.rows.iter().take(rows).enumerate() {
            let mut seen = std::collections::HashSet::new();
            for (rank, t) in self.model.ranking(row.out).filter(|t| seen.insert(*t)).enumerate() {
                let masked = row
                    .allowed
                    .as_ref()
                    .is_some_and(|w| w[t as usize / 32] >> (t % 32) & 1 == 0);
                if !masked {
                    out[r * LOGIT_ROW + t as usize] = -(rank as f32);
                }
            }
        }
        Ok(())
    }
    fn argmax_host(&self, rows: usize, out: &mut Vec<i32>) -> Result<(), RuntimeError> {
        out.clear();
        out.extend(self.rows.iter().take(rows).map(|r| self.pick(r)));
        let mut log = self.log.lock().expect("log");
        let masked = self.rows.iter().filter(|r| r.allowed.is_some()).count();
        log.mixed_call |= masked > 0 && masked < self.rows.len();
        Ok(())
    }
    fn mask_logits(&mut self, first: usize, rows: usize, ids: &[i32]) -> Result<(), RuntimeError> {
        for r in &mut self.rows[first..first + rows] {
            r.denied.extend_from_slice(ids);
        }
        Ok(())
    }
    fn mask_allowed(&mut self, row: usize, allowed: &[u32]) -> Result<(), RuntimeError> {
        self.rows[row].allowed = Some(allowed.to_vec());
        self.log.lock().expect("log").allow_masks += 1;
        Ok(())
    }
    fn set_graphs(&mut self, _: Graphs) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn set_glue(&mut self, _: Glue) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn set_tap(&mut self, _: Option<TapFn>) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn stats(&self) -> Result<RuntimeStats, RuntimeError> {
        Ok(RuntimeStats::default())
    }
    fn marks(&mut self) -> Result<Vec<(String, f32)>, RuntimeError> {
        Ok(Vec::new())
    }
    fn dump(&mut self, _: Dump, _: &Path) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn spec(&mut self) -> Option<&mut dyn SpecRuntime> {
        None
    }
}

/// A front end over the scheduler and the adapter on the fake engine, and the engine's log.
fn engine_frontend() -> (Frontend, Arc<Mutex<Log>>) {
    engine_frontend_for(false, false, "")
}

fn engine_frontend_for(ws_first: bool, calls: bool, header: &str) -> (Frontend, Arc<Mutex<Log>>) {
    let tok = mini_tokenizer();
    let model = Model::new(&tok, ws_first, calls, header);
    let log = Arc::new(Mutex::new(Log::default()));
    let backend = EngineBackend::spawn(Config::default(), {
        let log = Arc::clone(&log);
        move || {
            let cfg = EngineConfig {
                max_slots: 4,
                num_pages: 64,
                ..EngineConfig::default()
            };
            Ok::<_, Infallible>(RuntimeAdapter::new(Box::new(FakeEngine::new(4, model, log)), &cfg))
        }
    })
    .expect("spawns");
    let cfg = ServerConfig {
        eos_token_id: u32::try_from(special(&tok, "<|content_model_end_sampling|>")).expect("small id"),
        ..ServerConfig::default()
    };
    let fe = Frontend::new(tok, cfg, Arc::new(backend), fixed_hooks()).expect("front end");
    (fe, log)
}

fn chat_body(user: &str, extra: &str) -> String {
    format!(
        r#"{{"messages":[{{"role":"user","content":"{user}"}}],"max_tokens":300,"temperature":0,"return_token_ids":true{extra}}}"#
    )
}

fn schema_format() -> String {
    let schema: Value = serde_json::from_str(SCHEMA).expect("schema");
    format!(r#","response_format":{{"type":"json_schema","json_schema":{{"name":"t","schema":{schema}}}}}"#)
}

async fn full(fe: &Frontend, body: &str) -> (u16, Value) {
    match fe.chat(body, &RequestMeta::default(), |_| true).await {
        Response::Json { status, body } => (status, serde_json::from_str(&body).expect("JSON body")),
        other => panic!("expected a JSON response, got {other:?}"),
    }
}

async fn streamed_content(fe: &Frontend, body: &str) -> String {
    let mut content = String::new();
    let r = fe
        .chat(body, &RequestMeta::default(), |f| {
            if let Some(j) = f.strip_prefix("data: ").and_then(|f| f.strip_suffix("\n\n"))
                && let Ok(j) = serde_json::from_str::<Value>(j)
            {
                content.push_str(j["choices"][0]["delta"]["content"].as_str().unwrap_or_default());
            }
            true
        })
        .await;
    assert_eq!(r, Response::Streamed);
    content
}

/// The schema of [`SCHEMA`], checked by hand.
fn satisfies_schema(v: &Value) -> bool {
    let Some(o) = v.as_object() else { return false };
    let name = o
        .get("name")
        .and_then(Value::as_str)
        .is_some_and(|s| s.chars().count() <= 5);
    let n = o
        .get("n")
        .and_then(Value::as_i64)
        .is_some_and(|n| (3..=40).contains(&n));
    let tags = o
        .get("tags")
        .and_then(Value::as_array)
        .is_some_and(|t| (1..=2).contains(&t.len()) && t.iter().all(|x| x == "a" || x == "b"));
    name && n && tags && o.len() == 3
}

/// A json_schema request through the real step loop against a model that always prefers an illegal token: the content
/// (full and streamed) is a JSON document matching the schema, the reasoning is the model's own unconstrained text,
/// with logprobs every sampled token ranks first among the allowed ones (the mask applies before the logprob copy).
#[tokio::test]
async fn json_schema_content_is_a_valid_document_under_an_adversarial_model() {
    let (fe, log) = engine_frontend();
    let (status, j) = full(&fe, &chat_body("A", &schema_format())).await;
    assert_eq!(status, 200, "{j}");
    let message = &j["choices"][0]["message"];
    let content = message["content"].as_str().expect("content");
    let doc: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("{content:?} is not JSON: {e}"));
    assert!(satisfies_schema(&doc), "{doc} does not satisfy the schema");
    assert_eq!(message["reasoning"], "I think { not json", "reasoning is unconstrained");
    assert_eq!(j["choices"][0]["finish_reason"], "stop");
    assert!(log.lock().expect("log").allow_masks > 0);

    let streamed = streamed_content(&fe, &chat_body("A", &format!("{},\"stream\":true", schema_format()))).await;
    assert_eq!(streamed, content, "streaming carries the same document");

    let lp = format!("{},\"logprobs\":true,\"top_logprobs\":2", schema_format());
    let (status, j) = full(&fe, &chat_body("A", &lp)).await;
    assert_eq!(status, 200, "{j}");
    assert_eq!(j["choices"][0]["message"]["content"], content);
    let entries = j["choices"][0]["logprobs"]["content"].as_array().expect("logprobs");
    assert!(!entries.is_empty());
    for e in entries {
        let lp = e["logprob"].as_f64().expect("logprob");
        let tops = e["top_logprobs"].as_array().expect("top logprobs");
        assert!(
            tops.iter().all(|t| t["logprob"].as_f64().is_some_and(|t| t <= lp)),
            "{e}"
        );
    }

    // json_object: any JSON object
    let (status, j) = full(&fe, &chat_body("A", r#","response_format":{"type":"json_object"}"#)).await;
    assert_eq!(status, 200, "{j}");
    let content = j["choices"][0]["message"]["content"].as_str().expect("content");
    let doc: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("{content:?} is not JSON: {e}"));
    assert!(doc.is_object(), "{doc}");
}

/// A model that prefers whitespace to every JSON token (what Inkling-2-Mini did on the GPU when pushed off prose: it
/// padded until `max_tokens`) still writes the whole document: whitespace-only tokens cannot start the content or
/// follow one another between JSON tokens.
#[tokio::test]
async fn a_model_that_prefers_whitespace_still_finishes_the_document() {
    let (fe, _) = engine_frontend_for(true, false, "");
    for format in [
        schema_format(),
        r#","response_format":{"type":"json_object"}"#.to_owned(),
    ] {
        let (status, j) = full(&fe, &chat_body("A", &format)).await;
        assert_eq!(status, 200, "{j}");
        assert_eq!(j["choices"][0]["finish_reason"], "stop", "{j}");
        let content = j["choices"][0]["message"]["content"].as_str().expect("content");
        let doc: Value = serde_json::from_str(content).unwrap_or_else(|e| panic!("{content:?} is not JSON: {e}"));
        assert!(doc.is_object(), "{doc}");
        assert!(!content.starts_with(char::is_whitespace), "{content:?}");
    }
}

/// An unconstrained request batched with a constrained one gets, token for token, the reply it gets alone (which the
/// mask would have changed: its content is not JSON), and its rows are never masked.
#[tokio::test]
async fn an_unconstrained_request_in_the_same_batch_is_unaffected() {
    let plain = chat_body("B", "");
    let alone = {
        let (fe, log) = engine_frontend();
        let r = full(&fe, &plain).await;
        assert_eq!(
            log.lock().expect("log").allow_masks,
            0,
            "no mask without response_format"
        );
        r
    };
    assert_eq!(alone.0, 200);
    assert_eq!(alone.1["choices"][0]["message"]["content"], "not json");

    let (fe, log) = engine_frontend();
    let constrained = chat_body("A", &schema_format());
    let (batched, json) = tokio::join!(full(&fe, &plain), full(&fe, &constrained));
    assert_eq!(batched, alone, "same body, token ids included");
    let content = json.1["choices"][0]["message"]["content"]
        .as_str()
        .expect("content")
        .to_owned();
    assert!(
        satisfies_schema(&serde_json::from_str(&content).expect("JSON")),
        "{content}"
    );
    let log = log.lock().expect("log");
    assert!(
        log.most_rows >= 2 && log.mixed_call,
        "the two requests shared forward calls: {log:?}"
    );
}

/// A schema the masker cannot honour, an unknown type, a schema-less json_schema, and the combinations it refuses are
/// HTTP 400 in the engine's error shape; nothing reaches the back end.
#[tokio::test]
async fn unsupported_response_formats_are_bad_requests() {
    let f = fixture();
    let cases = [
        (
            r#","response_format":{"type":"json_schema","json_schema":{"name":"t","schema":{"type":"string","pattern":"a+"}}}"#,
            "pattern",
            "response_format",
        ),
        (r#","response_format":{"type":"yaml"}"#, "yaml", "response_format"),
        (
            r#","response_format":{"type":"json_schema","json_schema":{"name":"t"}}"#,
            "json_schema.schema",
            "response_format",
        ),
        (r#","response_format":"json""#, "type", "response_format"),
        (
            r#","response_format":{"type":"json_object"},"min_tokens":3"#,
            "min_tokens",
            "min_tokens",
        ),
    ];
    for (extra, needle, param) in cases {
        let r =
            f.fe.chat(&chat_body("A", extra), &RequestMeta::default(), |_| true)
                .await;
        let Response::Json { status, body } = r else {
            panic!("{extra}: {r:?}")
        };
        assert_eq!(status, 400, "{extra}: {body}");
        let j: Value = serde_json::from_str(&body).expect("error body");
        assert_eq!(j["error"]["type"], "BadRequestError", "{extra}");
        assert_eq!(j["error"]["code"], 400);
        assert_eq!(j["error"]["param"], param, "{extra}");
        let message = j["error"]["message"].as_str().expect("message");
        assert!(message.contains(needle), "{extra}: {message}");
    }
    assert!(f.backend.submitted().is_empty(), "nothing reached the back end");
}

/// `response_format` absent, null or `text`: the same response as before, and no constraint reaches the back end.
#[tokio::test]
async fn text_or_no_response_format_is_unchanged() {
    let mut bodies = Vec::new();
    for extra in [
        "",
        r#","response_format":null"#,
        r#","response_format":{"type":"text"}"#,
    ] {
        let f = fixture();
        f.backend.push(reply(&f.tok, "Think.", "Hello there.", 2));
        let r =
            f.fe.chat(&chat_body("A", extra), &RequestMeta::default(), |_| true)
                .await;
        let submitted = f.backend.submitted();
        assert_eq!(submitted.len(), 1);
        assert!(submitted[0].constraint.is_none(), "{extra}");
        bodies.push(r);
    }
    assert!(
        matches!(&bodies[0], Response::Json { status: 200, .. }),
        "{:?}",
        bodies[0]
    );
    assert!(bodies.iter().all(|b| *b == bodies[0]), "{bodies:?}");
    let Response::Json { body, .. } = &bodies[0] else {
        unreachable!()
    };
    let j: Value = serde_json::from_str(body).expect("body");
    assert_eq!(j["choices"][0]["message"]["content"], json!("Hello there."));
}

const TOOLS: &str = r#","tools":[
  {"type":"function","function":{"name":"get","strict":STRICT,"parameters":{"type":"object","properties":{
     "n":{"type":"integer","minimum":3,"maximum":40},"tag":{"enum":["a","b"]}},"required":["n","tag"],"additionalProperties":false}}},
  {"type":"function","function":{"name":"put","parameters":{"type":"object"}}}]"#;

/// A tool with `"strict": true` masks every tool call's body: under a model that writes a call whose body is not
/// JSON (and always prefers an illegal token), the call names a tool of the request and its arguments match that
/// tool's `parameters`. Without a strict tool nothing is masked and the model's own body comes through.
#[tokio::test]
async fn strict_tool_call_arguments_match_the_tool_schema() {
    let (fe, log) = engine_frontend_for(false, true, "get");
    let (status, j) = full(&fe, &chat_body("A", &TOOLS.replace("STRICT", "false"))).await;
    assert_eq!(status, 200, "{j}");
    assert_eq!(log.lock().expect("log").allow_masks, 0, "no mask without a strict tool");
    let free = j["choices"][0]["message"].clone();

    // both tools, then the strict one alone (the scripted header is `get`, which selects `get`'s grammar)
    let only_get = format!(
        "{}]",
        TOOLS.replace("STRICT", "true").rsplit_once(",\n").expect("two tools").0
    );
    for tools in [TOOLS.replace("STRICT", "true"), only_get] {
        let (status, j) = full(&fe, &chat_body("A", &tools)).await;
        assert_eq!(status, 200, "{j}");
        assert!(log.lock().expect("log").allow_masks > 0);
        let message = &j["choices"][0]["message"];
        assert_ne!(message, &free, "the unmasked call was not JSON: {free}");
        let calls = message["tool_calls"].as_array().expect("tool calls");
        assert_eq!(calls.len(), 1, "{message}");
        let f = &calls[0]["function"];
        let name = f["name"].as_str().expect("name");
        assert_eq!(name, "get", "{name:?} is not the header-named tool");
        let args: Value = serde_json::from_str(f["arguments"].as_str().expect("arguments"))
            .unwrap_or_else(|e| panic!("{f} arguments are not JSON: {e}"));
        let o = args.as_object().expect("an object");
        assert!(
            name != "get"
                || (o.len() == 2
                    && o.get("n")
                        .and_then(Value::as_i64)
                        .is_some_and(|n| (3..=40).contains(&n))
                    && o.get("tag").is_some_and(|t| t == "a" || t == "b")),
            "{args} does not match the parameters of `get`"
        );
        assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
    }

    // parameters the masker cannot honour, and `$ref`, are bad requests
    for (bad, word) in [
        (
            r#""type":"object","properties":{"s":{"type":"string","pattern":"^a"}}"#,
            "pattern",
        ),
        (
            r##""type":"object","properties":{"s":{"$ref":"#/$defs/s"}},"$defs":{"s":{"type":"string"}}"##,
            "$ref",
        ),
    ] {
        let tools = format!(
            r#","tools":[{{"type":"function","function":{{"name":"t","strict":true,"parameters":{{{bad}}}}}}}]"#
        );
        let (status, j) = full(&fe, &chat_body("A", &tools)).await;
        assert_eq!(status, 400, "{j}");
        assert_eq!(j["error"]["param"], "tools");
        assert!(j["error"]["message"].as_str().is_some_and(|m| m.contains(word)), "{j}");
    }
}

/// `get` strict, `put` non-strict: the two per-tool grammars (strict parameters vs. a plain JSON object).
const MIXED_TOOLS: &str = r#","tools":[
  {"type":"function","function":{"name":"get","strict":true,"parameters":{"type":"object","properties":{
     "n":{"type":"integer","minimum":3,"maximum":40},"tag":{"enum":["a","b"]}},"required":["n","tag"],"additionalProperties":false}}},
  {"type":"function","function":{"name":"put","parameters":{"type":"object"}}}]"#;

/// With both tools offered (`get` strict, `put` non-strict), the header of a call (the ordinary tokens between
/// `<|message_model|>` and `<|content_invoke_tool_json|>`, ASCII whitespace trimmed) selects the call's body grammar:
/// the header-named tool's grammar when it names a tool of the request, the all-tools grammar otherwise. The scripted
/// model always prefers an illegal token, so the mask is what makes the call well-formed.
#[tokio::test]
async fn the_header_of_a_tool_call_selects_the_grammar() {
    let json_object = r#","response_format":{"type":"json_object"}"#;
    for rf in [None, Some(json_object)] {
        for (header, name) in [("get", "get"), ("put", "put"), ("nope", "")] {
            let (fe, log) = engine_frontend_for(false, true, header);
            let extra = format!("{}{}", MIXED_TOOLS, rf.unwrap_or_default());
            let (status, j) = full(&fe, &chat_body("A", &extra)).await;
            assert_eq!(status, 200, "{j}");
            assert!(log.lock().expect("log").allow_masks > 0);
            let message = &j["choices"][0]["message"];
            let calls = message["tool_calls"].as_array().expect("tool calls");
            assert_eq!(calls.len(), 1, "{message}");
            let f = &calls[0]["function"];
            let got = f["name"].as_str().expect("name");
            let args: Value = serde_json::from_str(f["arguments"].as_str().expect("arguments"))
                .unwrap_or_else(|e| panic!("{f} arguments are not JSON: {e}"));
            match name {
                "get" => assert_eq!(got, "get", "header `get` must select `get`'s grammar"),
                "put" => assert_eq!(got, "put", "header `put` must select `put`'s grammar"),
                _ => {
                    assert!(["get", "put"].contains(&got), "{got:?} is not a tool of the request");
                }
            }
            if got == "get" {
                let o = args.as_object().expect("an object");
                assert!(
                    o.len() == 2
                        && o.get("n")
                            .and_then(Value::as_i64)
                            .is_some_and(|n| (3..=40).contains(&n))
                        && o.get("tag").is_some_and(|t| t == "a" || t == "b"),
                    "{args} does not match the parameters of `get`"
                );
            } else {
                // non-strict `put`: a plain JSON object
                assert!(args.is_object(), "{args}");
            }
            assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
        }
    }
}

/// A schema whose text is `pad` bytes over its shape, using `description` (an annotation keyword the masker ignores)
/// to pad it: [`padded_schema`].
fn padded_schema(pad: usize) -> String {
    let mut s = String::from(r#"{"type":"object","properties":{"s":{"type":"string","description":""#);
    s.push_str(&"a".repeat(pad));
    s.push_str(r#""}}}"#);
    s
}

/// The schema text of a request is capped at 262144 bytes: over the limit is HTTP 400 naming the limit, at or under
/// the limit the request is accepted.
#[tokio::test]
async fn response_format_schema_size_limit() {
    let (fe, _log) = engine_frontend_for(false, false, "");
    let base = padded_schema(0).len();
    let under = 262_144 - base - 16;
    let schema = padded_schema(under);
    assert!(schema.len() < 262_144, "{}", schema.len());
    let over = padded_schema(under + 64);
    assert!(over.len() > 262_144, "{}", over.len());
    for (schema, status) in [(schema.as_str(), 200u16), (over.as_str(), 400u16)] {
        let extra = String::from(r#","response_format":{"type":"json_schema","json_schema":{"name":"t","schema":"#)
            + schema
            + "}}";
        let (s, j) = full(&fe, &chat_body("A", &extra)).await;
        if status == 400 {
            assert_eq!(s, 400, "{j}");
            assert_eq!(j["error"]["param"], "response_format", "{j}");
            assert!(
                j["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("262144-byte limit")),
                "{j}"
            );
        } else {
            assert_eq!(s, 200, "{j}");
        }
    }
}

/// A front end for the size-limit tests whose context limit leaves room for a schema near the 262144-byte cap. The
/// mini tokenizer has one token per byte and a strict tool's `parameters` text is rendered into the prompt, so a
/// near-limit request would otherwise be refused for its prompt length before the size limit could accept it.
fn size_limit_frontend() -> Frontend {
    let tok = mini_tokenizer();
    let cfg = ServerConfig {
        eos_token_id: u32::try_from(special(&tok, "<|content_model_end_sampling|>")).expect("small id"),
        max_model_len: 1_048_576,
        ..ServerConfig::default()
    };
    Frontend::new(tok, cfg, Arc::new(MockBackend::new()), fixed_hooks()).expect("front end")
}

/// The sum of strict tools' `parameters` texts is capped at 262144 bytes: over the limit is HTTP 400 naming the
/// limit, at or under the limit the request is accepted.
#[tokio::test]
async fn strict_tool_parameters_size_limit() {
    let fe = size_limit_frontend();
    let base = padded_schema(0).len();
    let under = 262_144 - base - 16;
    let parameters = padded_schema(under);
    assert!(parameters.len() < 262_144, "{}", parameters.len());
    let over = padded_schema(under + 64);
    assert!(over.len() > 262_144, "{}", over.len());
    for (parameters, status) in [(parameters.as_str(), 200u16), (over.as_str(), 400u16)] {
        let extra = String::from(r#","tools":[{"type":"function","function":{"name":"t","strict":true,"parameters":"#)
            + parameters
            + "}}]";
        let (s, j) = full(&fe, &chat_body("A", &extra)).await;
        if status == 400 {
            assert_eq!(s, 400, "{j}");
            assert_eq!(j["error"]["param"], "tools", "{j}");
            assert!(
                j["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("262144-byte limit")),
                "{j}"
            );
        } else {
            assert_eq!(s, 200, "{j}");
        }
    }
}

/// More than 64 tools in a request with a strict tool is HTTP 400 naming the limit; 64 is accepted.
#[tokio::test]
async fn more_than_64_tools_with_a_strict_tool_is_400() {
    let (fe, _log) = engine_frontend_for(false, true, "t0");
    fn tool_defs(n: usize) -> String {
        let tools: Vec<Value> = (0..n)
            .map(|i| {
                json!({"type":"function","function":{"name":format!("t{i}"),"strict":i == 0,"parameters":{"type":"object"}}})
            })
            .collect();
        format!(",\"tools\":{}", serde_json::to_string(&tools).expect("tools"))
    }
    let over = tool_defs(65);
    let under = tool_defs(64);
    let (s, j) = full(&fe, &chat_body("A", &over)).await;
    assert_eq!(s, 400, "{j}");
    assert_eq!(j["error"]["param"], "tools", "{j}");
    assert!(j["error"]["message"].as_str().is_some_and(|m| m.contains("64")), "{j}");
    let (s, j) = full(&fe, &chat_body("A", &under)).await;
    assert_eq!(s, 200, "{j}");
}
