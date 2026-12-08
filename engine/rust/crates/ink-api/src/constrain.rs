//! `response_format` `json_object` / `json_schema` of `/v1/chat/completions`: the content of Inkling's reply is one JSON
//! document (matching the schema), by an allow-mask on every output token the back end samples
//! ([`TokenConstraint`]).
//!
//! The mask comes from `ink-jsonfsm`'s [`Masker`] while the model writes the content message and from a gate over
//! Inkling's output grammar (the token-id view of `ink-parse`'s machine) around it. Reasoning and tool-call arguments
//! are unconstrained (upstream atlas-ingine does the same); in this slice every constrained request decodes one row
//! per step, so this constraint only reports the mask for the next sampled token. Every path by which text could
//! reach `content` without passing the masker is closed:
//!
//! | Gate state | Entered by | Allowed next |
//! |---|---|---|
//! | `Boundary` | start; `<|end_message|>` of reasoning or a tool call | `<|message_model|>`; after a tool call also EOS and the stop ids |
//! | `Header` | `<|message_model|>` | ordinary tokens (a tool name), `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>` |
//! | `Reasoning` | `<|content_thinking|>` | anything (no mask) |
//! | `ToolArgs` | `<|content_invoke_tool_json|>` | anything (no mask); with strict tools the call masker's tokens, as `Json` |
//! | `Json` | `<|content_text|>` | the masker's tokens; once the value may end, `<|end_message|>` too and no whitespace-only token |
//! | `Closed` | `<|end_message|>` after a complete value | EOS and the stop ids |
//!
//! Strict tools (`tools[].function.strict: true`, [`strict_tools`]) mask the body of every tool call: one JSON object
//! `{"name": ..., "args": {...}}` whose name is a tool of the request and whose `args` match that tool's `parameters`
//! when it is strict. Without `response_format` nothing else is masked: the gate is `Outside` (unmasked) until `<|content_invoke_tool_json|>`, which the parser takes as a call's start from every state but a call's body,
//! and returns there at the call's `<|end_message|>`.
//!
//! Strict tools also track the reply's header: the ordinary tokens between `<|message_model|>` and
//! `<|content_invoke_tool_json|>` (whitespace trimmed, capped at 256 bytes). Inside the `Header` state (and, without
//! `response_format`, in the `Outside` gate, which sees every token) the bytes are accumulated only while a strict-tools
//! grammar exists; they are consumed when the call opens. When the trimmed header exactly equals the name of a tool of
//! the request, the body of that call is masked with that tool's grammar (its own `parameters` when strict, else a
//! plain JSON object); when the header is empty, not a tool name, or no header was tracked, it is masked with the
//! all-tools grammar (the behaviour of a plain strict-tools request).
//!
//! Trailing whitespace is bounded by the `Json` rule: whitespace never ends a value that can end, so once the value
//! can end only tokens that continue it or `<|end_message|>` are allowed, and after a finished value only the latter.
//! Whitespace between JSON tokens is bounded too: no whitespace-only token starts the content or follows another
//! one there (inside a string whitespace is content and stays free), so every second token at the latest moves the
//! document forward.

use std::fmt;
use std::sync::Arc;

use ink_backend::TokenConstraint;
use ink_jsonfsm::{Format, Grammar, Masker, VocabIndex};
use ink_text::{SpecialIds, Tokenizer};
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::error::ApiError;

/// Maximum bytes of schema text accepted in one `response_format` schema: a larger schema is an HTTP 400.
pub(crate) const MAX_SCHEMA_BYTES: usize = 262_144;
/// Maximum tools in a request that carries a strict tool: more is an HTTP 400.
pub(crate) const MAX_TOOLS: usize = 64;

/// Compiles `format`, logging one warn line when the compile takes over 100 ms (schema size in bytes and compile
/// time in ms; never the schema text).
fn timed_compile<'a>(format: ink_jsonfsm::Format<'a>, schema_size: usize) -> Result<Grammar, ink_jsonfsm::SchemaError> {
    let t0 = std::time::Instant::now();
    let grammar = Grammar::compile(format);
    let ms = t0.elapsed().as_millis();
    if ms > 100 {
        tracing::warn!(
            schema_bytes = schema_size,
            compile_ms = ms,
            "grammar compile took over 100 ms"
        );
    }
    grammar
}

/// The tokenizer's side of every constrained request, built once per front end.
pub(crate) struct JsonVocab {
    vocab: Arc<VocabIndex>,
    message_model: u32,
    content_text: u32,
    content_thinking: u32,
    end_message: u32,
    invoke_tool_json: u32,
    /// The token that is exactly one line feed: the masker allows it only where whitespace is between JSON tokens
    /// (inside a string a raw line feed is illegal), which is how the gate tells the two apart.
    line_feed: Option<u32>,
    /// `Header`: the ordinary tokens and the three openers.
    header: Arc<[u32]>,
    /// The ordinary tokens' exact bytes (special and out-of-range tokens are empty): header tracking.
    ordinary_bytes: Arc<[Vec<u8>]>,
    /// Special-token flags: header tracking stops at any special token that is not `<|message_model|>`.
    special: Arc<[bool]>,
}

impl fmt::Debug for JsonVocab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsonVocab")
            .field("vocab_size", &self.vocab.vocab_size())
            .finish_non_exhaustive()
    }
}

fn set(words: &mut [u32], id: u32) {
    if let Some(w) = words.get_mut((id / 32) as usize) {
        *w |= 1 << (id % 32);
    }
}

fn has(words: &[u32], id: u32) -> bool {
    words.get((id / 32) as usize).is_some_and(|w| w >> (id % 32) & 1 == 1)
}

impl JsonVocab {
    /// Every token's exact bytes (special tokens marked) into the masker's index.
    pub(crate) fn new(tok: &Tokenizer, ids: &SpecialIds) -> Self {
        let n = tok.vocab_size();
        let (mut bytes, mut special) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for id in 0..u32::try_from(n).unwrap_or(u32::MAX) {
            special.push(tok.is_special(id));
            // an id without a token, or outside the byte-level alphabet, has no bytes: never allowed in JSON
            bytes.push(tok.token_bytes(id).unwrap_or_default());
        }
        let line_feed = (0u32..)
            .zip(bytes.iter().zip(&special))
            .find_map(|(id, (b, &s))| (!s && b.as_slice() == b"\n").then_some(id));
        let ordinary_bytes = bytes
            .iter()
            .zip(&special)
            .map(|(b, &s)| if s { Vec::new() } else { b.clone() })
            .collect::<Vec<_>>();
        let vocab = Arc::new(VocabIndex::build(&bytes, &special));
        let mut header = vec![0u32; vocab.mask_words()];
        for (id, (b, &s)) in (0u32..).zip(bytes.iter().zip(&special)) {
            if !s && !b.is_empty() {
                set(&mut header, id);
            }
        }
        for id in [ids.content_thinking, ids.content_text, ids.invoke_tool_json] {
            set(&mut header, id);
        }
        Self {
            vocab,
            message_model: ids.message_model,
            content_text: ids.content_text,
            content_thinking: ids.content_thinking,
            end_message: ids.end_message,
            invoke_tool_json: ids.invoke_tool_json,
            line_feed,
            header: header.into(),
            ordinary_bytes: ordinary_bytes.into(),
            special: special.into(),
        }
    }

    fn special_id(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(true)
    }

    fn ordinary_bytes(&self, id: u32) -> Option<&[u8]> {
        self.ordinary_bytes
            .get(id as usize)
            .filter(|b| !b.is_empty())
            .map(Vec::as_slice)
    }

    fn mask_of(&self, ids: &[u32]) -> Arc<[u32]> {
        let mut words = vec![0u32; self.vocab.mask_words()];
        for &id in ids {
            set(&mut words, id);
        }
        words.into()
    }
}

/// One tool's call grammar: the tool's name fixed, its `args` matching its `parameters` when the tool is strict,
/// any JSON object otherwise.
pub(crate) struct ToolGrammar {
    pub(crate) name: String,
    pub(crate) grammar: Arc<Grammar>,
}

/// A request with a strict tool: one grammar per tool (its own name fixed), the all-tools grammar (any tool's name,
/// strict tools' own `parameters`, others any JSON object), and the tool names.
pub(crate) struct StrictTools {
    pub(crate) tools: Vec<ToolGrammar>,
    pub(crate) all: Arc<Grammar>,
    pub(crate) names: Vec<String>,
}

/// Where the reply is in Inkling's output grammar (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gate {
    Boundary,
    Header,
    Reasoning,
    ToolArgs,
    Json,
    Closed,
    /// Without `response_format`: everything outside a tool call's body, unmasked.
    Outside,
}

/// One JSON document being written under a masker: the content message or a tool call's body.
#[derive(Clone)]
struct Doc {
    masker: Masker,
    /// The document has no token yet, or its last token was only whitespace between JSON tokens: no further
    /// whitespace-only token there (a model pushed off its preferred text otherwise pads with whitespace until
    /// `max_tokens`; seen on the GPU, 2026-11-30).
    after_ws: bool,
}

impl Doc {
    fn new(v: &JsonVocab, grammar: &Arc<Grammar>) -> Self {
        Self {
            masker: Masker::new(Arc::clone(&v.vocab), Arc::clone(grammar)),
            after_ws: true,
        }
    }

    fn complete(&self) -> bool {
        self.masker.is_complete()
    }

    /// Whether whitespace here would be between JSON tokens (not inside a string).
    fn between_tokens(&self, v: &JsonVocab) -> bool {
        v.line_feed.is_none_or(|lf| {
            let mut words = vec![0u32; v.vocab.mask_words()];
            self.masker.fill_mask(&mut words);
            has(&words, lf)
        })
    }

    /// The masker's tokens; once the value may end, `<|end_message|>` too and no whitespace-only token.
    fn allowed(&self, v: &JsonVocab) -> Arc<[u32]> {
        let mut words = vec![0u32; v.vocab.mask_words()];
        self.masker.fill_mask(&mut words);
        let between_tokens = v.line_feed.is_none_or(|lf| has(&words, lf));
        if self.complete() || (self.after_ws && between_tokens) {
            for (w, ws) in words.iter_mut().zip(v.vocab.ws_mask()) {
                *w &= !ws;
            }
        }
        if self.complete() {
            set(&mut words, v.end_message);
        }
        words.into()
    }

    /// Feeds a token of the document (not the `<|end_message|>` that ends it).
    fn advance(&mut self, v: &JsonVocab, token: u32) -> Result<(), String> {
        let ws = has(v.vocab.ws_mask(), token);
        if ws && (self.complete() || (self.after_ws && self.between_tokens(v))) {
            return Err(format!("whitespace token {token} is not allowed here"));
        }
        let between = ws && self.between_tokens(v);
        self.masker.advance(token).map_err(|e| e.to_string())?;
        self.after_ws = between;
        Ok(())
    }
}

/// One request's constraint: the gate, the content's JSON masker (`response_format`) and the masker of the tool call
/// being written (strict tools).
#[derive(Clone)]
pub(crate) struct ReplyJson {
    vocab: Arc<JsonVocab>,
    /// `response_format`: the content message's document.
    content: Option<Doc>,
    /// Strict tools: one grammar per tool, the all-tools grammar, and the tool names.
    tools: Option<Arc<StrictTools>>,
    call: Option<Doc>,
    gate: Gate,
    tool_called: bool,
    /// EOS and the request's stop token ids: what may end the reply.
    stops: Vec<u32>,
    /// Header bytes accumulated between `<|message_model|>` and `<|content_invoke_tool_json|>` (ordinary tokens only,
    /// ASCII whitespace trimmed at comparison, capped at 256 bytes).
    header: Vec<u8>,
    /// The header passed 256 bytes: treat it as not a tool name.
    header_overflow: bool,
    /// The header is being tracked right now (armed by `<|message_model|>`, in the `Header` state by the gate itself).
    header_tracked: bool,
}

/// ASCII whitespace trimmed.
fn trim_header(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|&b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    if start >= bytes.len() {
        return &bytes[..0];
    }
    let end = bytes
        .iter()
        .rposition(|&b| !b.is_ascii_whitespace())
        .map(|i| i + 1)
        .unwrap_or(start);
    &bytes[start..end]
}

impl fmt::Debug for ReplyJson {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReplyJson")
            .field("gate", &self.gate)
            .field("tool_called", &self.tool_called)
            .field("content", &self.content.as_ref().map(Doc::complete))
            .field("call", &self.call.as_ref().map(Doc::complete))
            .finish_non_exhaustive()
    }
}

impl ReplyJson {
    /// `content`: the grammar of `response_format`; `tools`: the strict tools (one grammar per tool plus the
    /// all-tools grammar). At least one is given.
    pub(crate) fn new(
        vocab: Arc<JsonVocab>,
        content: Option<Arc<Grammar>>,
        tools: Option<Arc<StrictTools>>,
        stops: Vec<u32>,
    ) -> Self {
        Self {
            gate: if content.is_some() {
                Gate::Boundary
            } else {
                Gate::Outside
            },
            content: content.map(|g| Doc::new(&vocab, &g)),
            vocab,
            tools,
            call: None,
            tool_called: false,
            stops,
            header: Vec::new(),
            header_overflow: false,
            header_tracked: false,
        }
    }

    /// Accumulates an ordinary token's bytes into the header (only while a strict-tools grammar exists).
    fn accumulate_header(&mut self, token: u32) {
        if self.tools.is_none() {
            return;
        }
        let Some(bytes) = self.vocab.ordinary_bytes(token) else {
            return;
        };
        let room = 256usize.saturating_sub(self.header.len());
        if bytes.len() > room {
            self.header.extend_from_slice(&bytes[..room]);
            self.header_overflow = true;
        } else {
            self.header.extend_from_slice(bytes);
        }
    }

    fn clear_header(&mut self) {
        self.header.clear();
        self.header_overflow = false;
        self.header_tracked = false;
    }

    /// The grammar a call body is masked with: the header-named tool's grammar when the trimmed header is exactly
    /// the name of a tool of the request, the all-tools grammar otherwise.
    fn call_grammar(&self) -> Option<Arc<Grammar>> {
        let tools = self.tools.as_ref()?;
        let header = trim_header(&self.header);
        let named = (!self.header_overflow && !header.is_empty())
            .then(|| std::str::from_utf8(header).ok())
            .flatten()
            .and_then(|name| {
                tools
                    .names
                    .iter()
                    .position(|n| n == name)
                    .and_then(|i| tools.tools.get(i).filter(|t| t.name == name))
            });
        match named {
            Some(t) => Some(Arc::clone(&t.grammar)),
            None => Some(Arc::clone(&tools.all)),
        }
    }

    /// Enters a tool call's body.
    fn open_call(&mut self) {
        self.call = self.call_grammar().map(|g| Doc::new(&self.vocab, &g));
        self.gate = Gate::ToolArgs;
        self.clear_header();
    }

    /// Leaves a tool call's body.
    fn close_call(&mut self) {
        self.call = None;
        self.tool_called = true;
        self.gate = if self.content.is_some() {
            Gate::Boundary
        } else {
            Gate::Outside
        };
    }
}

impl TokenConstraint for ReplyJson {
    fn allowed(&self) -> Option<Arc<[u32]>> {
        let v = &self.vocab;
        Some(match self.gate {
            Gate::Reasoning | Gate::Outside => return None,
            Gate::ToolArgs => return self.call.as_ref().map(|d| d.allowed(v)),
            Gate::Boundary if self.tool_called => {
                let mut ids = self.stops.clone();
                ids.push(v.message_model);
                v.mask_of(&ids)
            }
            Gate::Boundary => v.mask_of(&[v.message_model]),
            Gate::Header => Arc::clone(&v.header),
            Gate::Json => self.content.as_ref().map_or_else(|| v.mask_of(&[]), |d| d.allowed(v)),
            Gate::Closed => v.mask_of(&self.stops),
        })
    }

    fn advance(&mut self, token: u32) -> Result<(), String> {
        let v = Arc::clone(&self.vocab);
        let refused = |state: Gate| Err(format!("token {token} is not allowed in state {state:?}"));
        let eos = self.stops.first() == Some(&token);
        match self.gate {
            Gate::Outside if token == v.invoke_tool_json => self.open_call(),
            Gate::Outside => {
                if token == v.message_model {
                    self.clear_header();
                    self.header_tracked = self.tools.is_some();
                } else if self.header_tracked {
                    if self.vocab.special_id(token) {
                        self.header_tracked = false;
                    } else {
                        self.accumulate_header(token);
                    }
                }
            }
            Gate::Boundary if token == v.message_model => {
                self.clear_header();
                self.header_tracked = self.tools.is_some();
                self.gate = Gate::Header;
            }
            Gate::Boundary if self.tool_called && self.stops.contains(&token) => self.gate = Gate::Closed,
            Gate::Header if token == v.content_thinking => {
                self.clear_header();
                self.gate = Gate::Reasoning;
            }
            Gate::Header if token == v.content_text => {
                self.clear_header();
                self.gate = Gate::Json;
            }
            Gate::Header if token == v.invoke_tool_json => self.open_call(),
            Gate::Header if has(&v.header, token) => {
                if self.tools.is_some() {
                    self.accumulate_header(token);
                }
            }
            // EOS under ignore_eos: the parser is back where text is content
            Gate::Reasoning if token == v.end_message || eos => {
                self.clear_header();
                self.gate = Gate::Boundary;
            }
            Gate::Reasoning if token == v.invoke_tool_json => self.open_call(),
            Gate::Reasoning => {}
            Gate::ToolArgs => match &mut self.call {
                Some(d) if d.complete() && token == v.end_message => self.close_call(),
                Some(d) => d.advance(&v, token)?,
                None if token == v.end_message || eos => self.close_call(),
                None => {}
            },
            Gate::Json => match &mut self.content {
                Some(d) if d.complete() && token == v.end_message => self.gate = Gate::Closed,
                Some(d) => d.advance(&v, token)?,
                None => return refused(Gate::Json),
            },
            Gate::Closed if self.stops.contains(&token) => {}
            state => return refused(state),
        }
        Ok(())
    }

    fn boxed_clone(&self) -> Box<dyn TokenConstraint> {
        Box::new(self.clone())
    }
}

#[derive(Deserialize)]
struct Body<'a> {
    #[serde(borrow, default)]
    response_format: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct SchemaFormat<'a> {
    #[serde(borrow, default)]
    json_schema: Option<JsonSchema<'a>>,
}

#[derive(Deserialize)]
struct JsonSchema<'a> {
    /// `schema` (OpenAI); vLLM also reads `json_schema`.
    #[serde(borrow, default, alias = "json_schema")]
    schema: Option<&'a RawValue>,
}

/// The grammar of a chat request's `response_format`, or `None` for `text` and an absent or null field. The schema is
/// compiled from its own text in the request (exact numbers: never through `f64`).
///
/// # Errors
/// HTTP 400 for a malformed field, a schema whose text exceeds the 262144-byte limit, an unknown type, or a schema
/// the masker cannot honour (its message and keyword).
pub(crate) fn response_format(body: &Value, text: &str) -> Result<Option<Grammar>, ApiError> {
    const PARAM: &str = "response_format";
    let Some(rf) = body.get(PARAM).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let kind = rf
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::bad_param("response_format must be an object with a string `type`", PARAM))?;
    let format_text = match kind {
        "text" => return Ok(None),
        "json_object" => None,
        "json_schema" => {
            // the body parsed once already: its text is valid JSON
            let raw = serde_json::from_str::<Body<'_>>(text)
                .ok()
                .and_then(|b| b.response_format)
                .and_then(|r| serde_json::from_str::<SchemaFormat<'_>>(r.get()).ok())
                .and_then(|f| f.json_schema)
                .and_then(|j| j.schema)
                .filter(|s| s.get() != "null")
                .ok_or_else(|| {
                    ApiError::bad_param(
                        "response_format of type `json_schema` needs `json_schema.schema`",
                        PARAM,
                    )
                })?;
            if raw.get().len() > MAX_SCHEMA_BYTES {
                return Err(ApiError::bad_param(
                    format!("response_format schema exceeds the {MAX_SCHEMA_BYTES}-byte limit"),
                    PARAM,
                ));
            }
            Some(raw.get())
        }
        other => {
            return Err(ApiError::bad_param(
                format!("response_format type `{other}` is not supported (text, json_object, json_schema)"),
                PARAM,
            ));
        }
    };
    let format = format_text.map_or(Format::JsonObject, Format::JsonSchema);
    let size = format_text.map_or(0, str::len);
    timed_compile(format, size).map(Some).map_err(|e| {
        let keyword = e.keyword().map(|k| format!(" (keyword `{k}`)")).unwrap_or_default();
        ApiError::bad_param(
            format!("response_format JSON schema is not supported: {}{keyword}", e.message()),
            PARAM,
        )
    })
}

#[derive(Deserialize)]
struct ToolsBody<'a> {
    #[serde(borrow, default)]
    tools: Vec<ToolDef<'a>>,
}

#[derive(Deserialize)]
struct ToolDef<'a> {
    #[serde(borrow)]
    function: FunctionDef<'a>,
}

#[derive(Deserialize)]
struct FunctionDef<'a> {
    name: String,
    #[serde(borrow, default)]
    parameters: Option<&'a RawValue>,
    #[serde(default)]
    strict: Option<bool>,
}

fn has_ref(v: &Value) -> bool {
    match v {
        Value::Object(o) => o.contains_key("$ref") || o.values().any(has_ref),
        Value::Array(a) => a.iter().any(has_ref),
        _ => false,
    }
}

/// The strict tools of a request: one grammar per tool (`{"name": ..., "args": {...}}`, what the chat template
/// renders and Inkling writes after `<|content_invoke_tool_json|>`: the name fixed to the tool's name, the `args`
/// matching the tool's `parameters` schema when it is strict, a plain JSON object otherwise), the all-tools grammar
/// (name one of the request's tools, strict tools' `parameters`, others a JSON object), and the tool names. Compiled
/// once per request. `None` without a strict tool or with `tool_choice` `"none"`: tool calls stay unconstrained.
/// Each schema is compiled from its own text in the request (exact numbers).
///
/// # Errors
/// HTTP 400 for more than 64 tools in a request with a strict tool, for strict `parameters` whose text sums past
/// the 262144-byte limit, for strict `parameters` the masker cannot honour (its message and keyword) or that use
/// `$ref` (a pointer is relative to the tool's own schema, which is one branch of the call grammar here).
pub(crate) fn strict_tools(body: &Value, text: &str) -> Result<Option<StrictTools>, ApiError> {
    const PARAM: &str = "tools";
    let strict = |t: &Value| t["function"]["strict"] == Value::Bool(true);
    let listed = body.get(PARAM).and_then(Value::as_array);
    if body.get("tool_choice").and_then(Value::as_str) == Some("none") || !listed.is_some_and(|t| t.iter().any(strict))
    {
        return Ok(None);
    }
    if listed.is_some_and(|t| t.iter().any(|t| strict(t) && has_ref(&t["function"]["parameters"]))) {
        return Err(ApiError::bad_param(
            "`$ref` is not supported in the parameters of a strict tool",
            PARAM,
        ));
    }
    // the body parsed once already: its text is valid JSON
    let tools = serde_json::from_str::<ToolsBody<'_>>(text)
        .map_err(|e| ApiError::bad_param(format!("tools with a strict function could not be read: {e}"), PARAM))?
        .tools;
    if tools.len() > MAX_TOOLS {
        return Err(ApiError::bad_param(
            format!("a request with a strict tool may list at most {MAX_TOOLS} tools"),
            PARAM,
        ));
    }
    let param_bytes = tools
        .iter()
        .filter(|t| t.function.strict == Some(true))
        .filter_map(|t| t.function.parameters)
        .map(|p| p.get().len())
        .sum::<usize>();
    if param_bytes > MAX_SCHEMA_BYTES {
        return Err(ApiError::bad_param(
            format!("strict tool parameters exceed the {MAX_SCHEMA_BYTES}-byte limit"),
            PARAM,
        ));
    }
    let call = |name: &str, args: &str| {
        format!(
            r#"{{"type":"object","properties":{{"name":{name},"args":{args}}},"required":["name","args"],"additionalProperties":false}}"#
        )
    };
    let quoted = |name: &str| Value::String(name.to_owned()).to_string();
    let compile = |schema: &str| {
        timed_compile(Format::JsonSchema(schema), schema.len()).map_err(|e| {
            let keyword = e.keyword().map(|k| format!(" (keyword `{k}`)")).unwrap_or_default();
            ApiError::bad_param(
                format!("strict tool parameters are not supported: {}{keyword}", e.message()),
                PARAM,
            )
        })
    };
    let mut per_tool = Vec::new();
    let mut branches = Vec::new();
    let mut others = Vec::new();
    let mut names = Vec::new();
    for f in tools.iter().map(|t| &t.function) {
        names.push(f.name.clone());
        if f.strict == Some(true) {
            let args = f.parameters.map_or(r#"{"type":"object"}"#, RawValue::get);
            let schema = call(&format!(r#"{{"const":{}}}"#, quoted(&f.name)), args);
            per_tool.push(ToolGrammar {
                name: f.name.clone(),
                grammar: Arc::new(compile(&schema)?),
            });
            branches.push(schema);
        } else {
            others.push(quoted(&f.name));
            let schema = call(&format!(r#"{{"const":{}}}"#, quoted(&f.name)), r#"{"type":"object"}"#);
            per_tool.push(ToolGrammar {
                name: f.name.clone(),
                grammar: Arc::new(compile(&schema)?),
            });
        }
    }
    if !others.is_empty() {
        branches.push(call(
            &format!(r#"{{"enum":[{}]}}"#, others.join(",")),
            r#"{"type":"object"}"#,
        ));
    }
    let schema = match branches.as_slice() {
        [one] => one.clone(),
        _ => format!(r#"{{"anyOf":[{}]}}"#, branches.join(",")),
    };
    Ok(Some(StrictTools {
        tools: per_tool,
        all: Arc::new(compile(&schema)?),
        names,
    }))
}
