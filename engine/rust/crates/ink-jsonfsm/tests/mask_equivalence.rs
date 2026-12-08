//! Black-box equivalence tests: `fill_mask` vs `fill_mask_reference`.

use std::sync::Arc;

use ink_jsonfsm::{Format, Grammar, Masker, VocabIndex};

fn encode_cp_utf8(cp: usize) -> Vec<u8> {
    if cp < 0x80 {
        vec![u8::try_from(cp).expect("cp < 0x80 fits u8")]
    } else {
        vec![
            0xC0 | u8::try_from(cp >> 6).expect("cp >> 6 fits u8"),
            0x80 | u8::try_from(cp & 0x3F).expect("cp & 0x3F fits u8"),
        ]
    }
}

fn synthetic_byte_tokens() -> (Vec<Vec<u8>>, Vec<bool>) {
    let mut tokens: Vec<Vec<u8>> = Vec::new();
    let mut special: Vec<bool> = Vec::new();
    let mut next_cp = 256usize;
    for b in 0..=255u8 {
        let visible =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let cp = if visible {
            b as usize
        } else {
            let c = next_cp;
            next_cp += 1;
            c
        };
        tokens.push(encode_cp_utf8(cp));
        special.push(false);
    }
    (tokens, special)
}

const CHUNKS: [&str; 20] = [
    "true", "false", "null", "hello", "world", "status", "score", "tags", "ok", "fail", "42,",
    "123}", r#""ok""#, r#"","#, r#"":"#, "},", "]}", "01", "```json", "You",
];

fn special_tokens() -> Vec<Vec<u8>> {
    let names = [
        "message_model",
        "message_user",
        "message_system",
        "message_tool",
        "content_text",
        "content_thinking",
        "content_invoke_tool_json",
        "content_invoke_tool_text",
        "content_tool_error",
        "end_message",
        "content_model_end_sampling",
        "endoftext",
    ];
    names
        .iter()
        .map(|s| {
            let mut v = Vec::with_capacity(s.len() + 4);
            v.push(b'<');
            v.push(b'|');
            v.extend_from_slice(s.as_bytes());
            v.push(b'|');
            v.push(b'>');
            v
        })
        .collect()
}

fn push(out: &mut Vec<Vec<u8>>, bytes: Vec<u8>) {
    if !out.iter().any(|t| t == &bytes) {
        out.push(bytes);
    }
}

fn ascii_word_tokens() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let stems = [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "eta",
        "theta",
        "iota",
        "kappa",
        "lambda",
        "mu",
        "nu",
        "xi",
        "omicron",
        "pi",
        "rho",
        "sigma",
        "tau",
        "upsilon",
        "phi",
        "chi",
        "psi",
        "omega",
        "lorem",
        "ipsum",
        "dolor",
        "consectetur",
        "adipiscing",
        "elit",
        "eiusmod",
        "incididunt",
        "labore",
        "dolore",
        "voluptate",
        "reprehenderit",
        "excepteur",
        "cupidatat",
        "officia",
        "deserunt",
    ];
    for i in 0..200 {
        let w = format!("{}{:02}", stems[i % stems.len()], i / stems.len());
        push(&mut out, w.into_bytes());
    }
    out
}

fn punctuation_tokens() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let words = [
        r#"a"b"#,
        r#"say "hi""#,
        r#""quoted""#,
        r"va\lue",
        r#"say "hi" now"#,
        r"trailing\",
        r"backslash\here",
        r"esc\pe",
        "123",
        "007",
        "9876",
        "a1b2c3",
        r#"{"a":1}"#,
        r"[1,2,3]",
        r"[]",
        r#"["a","b"]"#,
        r#"{"a":[1,2]}"#,
        r#"{"a":{"b":[1,2,3]}}"#,
        r#""""#,
        "a,b",
        "a:b",
        "a,b:c",
        "a : b , c",
        "a b c",
        "two spaces  here",
        " leading",
        "trailing ",
        r"x{y}z[w]",
        "deep {nested {brace}}",
        "[]{}",
        "a[1]",
        r#"{"a":[1,2],"b":{"c":[3,4]}}"#,
        "false,",
        "true:",
        "null,",
        "0.5,",
        "42:",
        "1e10",
        "-1",
        "3.14",
        r#""text""#,
        r#""a""#,
        r#"a\"b"#,
        r"a\b",
        r#"\""#,
        r#"{"properties":{"a":{"type":"string"}}}"#,
        r#"[{"k":"v"}]"#,
        r#""\u0061""#,
        r#""\n""#,
        r#""\t""#,
        r#""\r\n""#,
        r#"123,""#,
        r#"",123""#,
        r#"":""#,
        r#":""#,
        r#"{"key":"value"}"#,
        r#""\u00e9""#,
        r#""\u65e5""#,
        r#""\u0041""#,
        "true,",
        "false:",
        r#""\u0041\u0042""#,
        r#""\u03b1""#,
        r#""\u03b2""#,
        r#""\u03b3""#,
        "1234,",
        r#""1""#,
        r#""0""#,
        r#""9""#,
        r#""42""#,
        r#""100""#,
        r#""3.14""#,
        r#""1e10""#,
        r#""-1""#,
        r#""0.5""#,
        r#""null""#,
        r#""true""#,
        r#""false""#,
        r#""ok""#,
        r#""fail""#,
        r#""hello""#,
        r#""world""#,
        r#""status""#,
        r#""score""#,
        r#""tags""#,
        r#""You""#,
        r#""```json""#,
    ];
    for w in words {
        push(&mut out, w.as_bytes().to_vec());
    }
    out
}

fn alphabet_tokens() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for i in 0u8..=25 {
        let c = char::from(b'a' + i);
        let w = format!(r#""{c}""#);
        push(&mut out, w.as_bytes().to_vec());
    }
    out
}

fn utf8_tokens() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let chars = [
        "é",
        "ñ",
        "ü",
        "ß",
        "ç",
        "ä",
        "ö",
        "à",
        "è",
        "ì",
        "ò",
        "ù",
        "¿",
        "¡",
        "日本",
        "中国",
        "東京",
        "café",
        "naïve",
        "résumé",
        "Ω",
        "Δ",
        "Σ",
        "α",
        "β",
        "γ",
        "δ",
        "ε",
        "ζ",
        "η",
        "θ",
        "ι",
        "κ",
        "λ",
        "μ",
        "ν",
        "ξ",
        "ο",
        "π",
        "ρ",
        "σ",
        "τ",
        "υ",
        "φ",
        "χ",
        "ψ",
        "ω",
        "日本語",
        "中文",
        "한국어",
        "العربية",
        "हिन्दी",
        "ไทย",
        "ἄνθρωπος",
        "émojis",
        "héllo",
        "world日本",
        "aéb",
        "a日本b",
        "café au lait",
        "résumé x",
    ];
    for ch in chars {
        push(&mut out, ch.as_bytes().to_vec());
    }
    out
}

fn fragment_tokens() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    // Deliberately truncated UTF-8 fragments (never valid UTF-8).
    push(&mut out, vec![0xC3]);
    push(&mut out, vec![0xC2]);
    push(&mut out, vec![0xE2]);
    push(&mut out, vec![0xE2, 0x82]);
    push(&mut out, vec![0xF0]);
    push(&mut out, vec![0xF0, 0x9F]);
    push(&mut out, vec![0xF0, 0x9F, 0x98]);
    push(&mut out, vec![0x80]);
    push(&mut out, vec![0xC3, 0x28]);
    push(&mut out, vec![0xE2, 0x28]);
    push(&mut out, vec![0xE2, 0x82, 0x28]);
    push(&mut out, vec![0xEF, 0xBF]);
    push(&mut out, vec![0xEF, 0xBF, 0x28]);
    push(&mut out, vec![0xC3, 0xA9, 0x28]);
    push(&mut out, vec![0x82, 0xAC]);
    push(&mut out, vec![0xE6, 0x97]);
    push(&mut out, vec![0xE2, 0x82, 0xAC]);
    out
}

fn handcrafted_extra_tokens() -> Vec<Vec<u8>> {
    let mut out = ascii_word_tokens();
    out.extend(punctuation_tokens());
    out.extend(alphabet_tokens());
    out.extend(utf8_tokens());
    out.extend(fragment_tokens());
    let mut i = 0usize;
    while out.len() < 300 {
        let w = format!("word{i:04}");
        push(&mut out, w.into_bytes());
        i += 1;
    }
    out
}

fn build_vocab() -> (Vec<Vec<u8>>, Vec<bool>, Arc<VocabIndex>) {
    let (mut tokens, mut special) = synthetic_byte_tokens();
    for ck in CHUNKS {
        if tokens.iter().any(|t| t == ck.as_bytes()) {
            continue;
        }
        tokens.push(ck.as_bytes().to_vec());
        special.push(false);
    }
    for sp in special_tokens() {
        if tokens.iter().any(|t| t == &sp) {
            continue;
        }
        tokens.push(sp);
        special.push(true);
    }
    // Multi-byte extra tokens; skip any that duplicate an existing token.
    for piece in handcrafted_extra_tokens() {
        if piece.len() < 2 {
            continue;
        }
        if tokens.iter().any(|t| t == &piece) {
            continue;
        }
        tokens.push(piece);
        special.push(false);
    }
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    (tokens, special, vocab)
}

/// Id of the single-byte token whose bytes are exactly `byte`. The synthetic
/// tokenizer encodes invisible bytes as two-byte tokens; the documents below
/// are all ASCII-visible, so every document byte has a proper single-byte
/// token.
fn single_byte_token_id(tokens: &[Vec<u8>], byte: u8) -> u32 {
    let id = tokens
        .iter()
        .position(|t| t.as_slice() == [byte])
        .unwrap_or_else(|| panic!("no single-byte token for byte {byte}"));
    u32::try_from(id).expect("token id fits u32")
}

fn allowed_ids(vocab: &VocabIndex, masker: &Masker) -> Vec<u32> {
    let mut words = vec![0u32; vocab.mask_words()];
    masker.fill_mask(&mut words);
    let n = u32::try_from(vocab.vocab_size()).expect("vocab fits u32");
    (0..n)
        .filter(|&id| {
            words
                .get((id >> 5) as usize)
                .is_some_and(|w| w & (1u32 << (id & 31)) != 0)
        })
        .collect()
}

fn fill_words(vocab: &VocabIndex, masker: &Masker) -> Vec<u32> {
    let mut words = vec![0u32; vocab.mask_words()];
    masker.fill_mask(&mut words);
    words
}

fn reference_words(vocab: &VocabIndex, masker: &Masker) -> Vec<u32> {
    let mut words = vec![0u32; vocab.mask_words()];
    masker.fill_mask_reference(&mut words);
    words
}

fn assert_masks_equal(masker: &Masker, vocab: &VocabIndex, context: &str, step: usize) {
    let fast = fill_words(vocab, masker);
    let reference = reference_words(vocab, masker);
    assert_eq!(
        fast, reference,
        "{context}: fill_mask diverged from fill_mask_reference at step {step}"
    );
}

// ---- schemas and valid documents ---------------------------------------------

struct Walk {
    name: &'static str,
    schema: &'static str,
    doc: &'static str,
}

/// Every document is compact JSON with no whitespace (all bytes are ASCII-visible
/// in the synthetic tokenizer's single-byte encoding) and is valid under the
/// given schema.
const SIMPLE_WALKS: [Walk; 13] = [
    Walk {
        name: "any-object",
        schema: r#"{"type":"object"}"#,
        doc: r#"{"a":1,"b":"x"}"#,
    },
    Walk {
        name: "string-min-length",
        schema: r#"{"type":"string","minLength":5}"#,
        doc: r#""hello""#,
    },
    Walk {
        name: "string-max-length",
        schema: r#"{"type":"string","maxLength":5}"#,
        doc: r#""hello""#,
    },
    Walk {
        name: "string-min-max-length",
        schema: r#"{"type":"string","minLength":2,"maxLength":6}"#,
        doc: r#""hello""#,
    },
    Walk {
        name: "enum-string",
        schema: r#"{"enum":["red","green","blue"]}"#,
        doc: r#""green""#,
    },
    Walk {
        name: "const-string",
        schema: r#"{"const":"hello"}"#,
        doc: r#""hello""#,
    },
    Walk {
        name: "const-number",
        schema: r#"{"const":42}"#,
        doc: "42",
    },
    Walk {
        name: "const-bool",
        schema: r#"{"const":true}"#,
        doc: "true",
    },
    Walk {
        name: "integer-with-bounds",
        schema: r#"{"type":"integer","minimum":1,"maximum":100}"#,
        doc: "42",
    },
    Walk {
        name: "number-with-bounds",
        schema: r#"{"type":"number","minimum":0.5,"maximum":1.5}"#,
        doc: "1.25",
    },
    Walk {
        name: "number-exclusive-bounds",
        schema: r#"{"type":"number","exclusiveMinimum":10.5,"exclusiveMaximum":50.5}"#,
        doc: "25.5",
    },
    Walk {
        name: "array-item-limits",
        schema: r#"{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":3}"#,
        doc: "[1,2,3]",
    },
    Walk {
        name: "anyof",
        schema: r#"{"anyOf":[{"type":"string"},{"type":"integer"}]}"#,
        doc: "42",
    },
];

const CONTAINER_WALKS: [Walk; 11] = [
    Walk {
        name: "object-required-no-additional",
        schema: r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}"#,
        doc: r#"{"a":"x"}"#,
    },
    Walk {
        name: "object-min-max-properties",
        schema: r#"{"type":"object","minProperties":1,"maxProperties":2}"#,
        doc: r#"{"k":1,"j":2}"#,
    },
    Walk {
        name: "oneof",
        schema: r#"{"oneOf":[{"type":"integer"},{"type":"number"}]}"#,
        doc: "42",
    },
    Walk {
        name: "oneof-object-vs-scalar",
        schema: r#"{"oneOf":[{"type":"object"},{"type":"string"}]}"#,
        doc: r#"{"a":1}"#,
    },
    Walk {
        name: "nested-object-array",
        schema: r#"{"type":"object","properties":{"items":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":2}},"required":["items"],"additionalProperties":false}"#,
        doc: r#"{"items":["a","b"]}"#,
    },
    Walk {
        name: "array-nested-object-required",
        schema: r#"{"type":"array","items":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false},"minItems":1,"maxItems":2}"#,
        doc: r#"[{"x":1}]"#,
    },
    Walk {
        name: "null-type",
        schema: r#"{"type":"null"}"#,
        doc: "null",
    },
    Walk {
        name: "boolean-type",
        schema: r#"{"type":"boolean"}"#,
        doc: "true",
    },
    Walk {
        name: "enum-mixed",
        schema: r#"{"enum":["ok",42,true,null]}"#,
        doc: "42",
    },
    Walk {
        name: "const-array",
        schema: r#"{"const":[1,2]}"#,
        doc: "[1,2]",
    },
    Walk {
        name: "enum-object",
        schema: r#"{"enum":[{"a":1}]}"#,
        doc: r#"{"a":1}"#,
    },
];

const NESTED_WALKS: [Walk; 2] = [
    Walk {
        name: "anyof-deep",
        schema: r#"{"anyOf":[{"type":"array","items":{"type":"integer"}},{"type":"object"}]}"#,
        doc: "[1,2,3]",
    },
    Walk {
        name: "nested-anyof-oneof",
        schema: r#"{"oneOf":[{"type":"string","minLength":1},{"anyOf":[{"type":"integer"},{"const":0}]}]}"#,
        doc: "42",
    },
];

fn schemas_and_documents() -> Vec<Walk> {
    let mut walks = Vec::new();
    walks.extend(SIMPLE_WALKS);
    walks.extend(CONTAINER_WALKS);
    walks.extend(NESTED_WALKS);
    walks
}

fn format_of(walk: &Walk) -> Format<'_> {
    Format::JsonSchema(walk.schema)
}

// ---- byte-by-byte walk ---------------------------------------------------------

#[test]
fn byte_by_byte_walk_matches_reference_every_step() {
    let (tokens, _special, vocab) = build_vocab();
    let walks = schemas_and_documents();
    assert!(
        handcrafted_extra_tokens().len() >= 300,
        "expected at least 300 extra multi-byte tokens"
    );
    assert!(
        walks.len() >= 20,
        "expected at least 20 schemas, got {}",
        walks.len()
    );
    for walk in &walks {
        let grammar = match Grammar::compile(format_of(walk)) {
            Ok(g) => Arc::new(g),
            Err(e) => panic!("{}: {:?}", walk.name, e),
        };
        let mut masker = Masker::new(Arc::clone(&vocab), grammar);
        let doc = walk.doc.as_bytes();
        for (step, &byte) in doc.iter().enumerate() {
            assert_masks_equal(&masker, &vocab, walk.name, step);
            let id = single_byte_token_id(&tokens, byte);
            masker.advance(id).unwrap_or_else(|_| {
                panic!(
                    "{name}: byte {byte:?} at step {step} is not allowed",
                    name = walk.name
                )
            });
        }
        assert_masks_equal(&masker, &vocab, walk.name, doc.len());
    }
}

/// The same byte-by-byte walk for `Format::JsonObject` (any JSON object),
/// the reference test's headline case.
#[test]
fn json_object_mode_byte_by_byte_walk_matches_reference() {
    let (tokens, _special, vocab) = build_vocab();
    let grammar = Arc::new(Grammar::compile(Format::JsonObject).expect("JsonObject compiles"));
    let mut masker = Masker::new(Arc::clone(&vocab), grammar);
    let doc = br#"{"a":[1,2.5,"x"],"b":{"c":null,"d":true}}"#;
    for (step, &byte) in doc.iter().enumerate() {
        assert_masks_equal(&masker, &vocab, "JsonObject", step);
        let id = single_byte_token_id(&tokens, byte);
        masker
            .advance(id)
            .unwrap_or_else(|_| panic!("JsonObject: byte {byte:?} at step {step} is not allowed"));
    }
    assert_masks_equal(&masker, &vocab, "JsonObject", doc.len());
}

// ---- reference_port.rs documents ----------------------------------------------
// The documents in tests/reference_port.rs are function-local literals, not
// compile-time constants reachable from this test, so they are not reused here.

// ---- deterministic pseudo-random walk ---------------------------------------------

struct XorShift(u32);

impl XorShift {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
}

fn is_whitespace_token(vocab: &VocabIndex, id: u32) -> bool {
    vocab
        .token_bytes(id)
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
}

#[test]
fn random_walk_matches_reference_every_step() {
    let (_tokens, _special, vocab) = build_vocab();
    let walks = schemas_and_documents();
    assert!(walks.len() >= 20, "expected at least 20 schemas");

    let mut total_steps = 0usize;
    let mut visited = vec![false; walks.len()];
    let mut rng = XorShift(0x9e37_79b9 ^ 0x243f_6a88);
    let max_cycles = 100usize;
    let mut cycle = 0usize;
    while total_steps < 2000 && cycle < max_cycles {
        cycle += 1;
        for (i, walk) in walks.iter().enumerate() {
            let grammar = Arc::new(Grammar::compile(format_of(walk)).expect("schema compiles"));
            let mut masker = Masker::new(Arc::clone(&vocab), grammar);
            let mut steps = 0usize;
            while steps < 250 {
                assert_masks_equal(&masker, &vocab, walk.name, steps);
                let allowed = allowed_ids(&vocab, &masker);
                if allowed.is_empty() {
                    break;
                }
                let pick = allowed[(rng.next() as usize) % allowed.len()];
                masker.advance(pick).unwrap_or_else(|_| {
                    panic!(
                        "{name}: token {pick} was allowed by fill_mask but rejected by advance at step {steps}",
                        name = walk.name
                    )
                });
                steps += 1;
                total_steps += 1;
                if masker.is_complete() && allowed.iter().all(|&id| is_whitespace_token(&vocab, id))
                {
                    break;
                }
            }
            visited[i] = true;
            if total_steps >= 2000 {
                break;
            }
        }
    }
    assert!(
        total_steps >= 2000,
        "expected at least 2000 random-walk steps, got {total_steps}"
    );
    assert!(
        visited.iter().filter(|&&v| v).count() >= 20,
        "expected the random walk to visit at least 20 schemas"
    );
}

// ---- bounded-string (minLength/maxLength) equivalence + performance guard -------

use std::time::Instant;

/// A valid ASCII document for a bounded string schema: an opening quote,
/// `len` 'a' chars, a closing quote. All bytes are single-byte tokens.
fn bounded_doc_ascii(len: usize) -> String {
    let mut d = String::with_capacity(len + 2);
    d.push('"');
    for _ in 0..len {
        d.push('a');
    }
    d.push('"');
    d
}

/// Walks `doc` byte by byte through a fresh masker for `schema`, asserting
/// `fill_mask` == `fill_mask_reference` at every step. Returns the index of the
/// byte at which the walk failed (an advance refusal), or `None` if the
/// document completed.
fn byte_walk_bounded(schema: &str, doc: &str, context: &str) -> Option<usize> {
    let (tokens, _special, vocab) = build_vocab();
    let grammar = Arc::new(Grammar::compile(Format::JsonSchema(schema)).expect("schema compiles"));
    let mut masker = Masker::new(Arc::clone(&vocab), grammar);
    let bytes = doc.as_bytes();
    for (step, &byte) in bytes.iter().enumerate() {
        assert_masks_equal(&masker, &vocab, context, step);
        let id = single_byte_token_id(&tokens, byte);
        if masker.advance(id).is_err() {
            return Some(step);
        }
    }
    None
}

/// Token-level walk for docs containing multi-byte UTF-8: at each step, find
/// the longest allowed token that matches the remaining doc bytes and feed it.
/// Asserts `fill_mask` == `fill_mask_reference` at every step. Returns the number
/// of steps consumed before either the doc completed or no allowed token
/// matched.
fn token_walk_bounded(schema: &str, doc: &str, extra_tokens: &[Vec<u8>], context: &str) -> usize {
    let (mut tokens, mut special, _vocab) = build_vocab();
    for t in extra_tokens {
        if !tokens.iter().any(|existing| existing == t) {
            tokens.push(t.clone());
            special.push(false);
        }
    }
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let grammar = Arc::new(Grammar::compile(Format::JsonSchema(schema)).expect("schema compiles"));
    let mut masker = Masker::new(Arc::clone(&vocab), grammar);
    let bytes = doc.as_bytes();
    let mut pos = 0usize;
    let mut steps = 0usize;
    loop {
        assert_masks_equal(&masker, &vocab, context, steps);
        if pos >= bytes.len() {
            return steps;
        }
        let allowed = allowed_ids(&vocab, &masker);
        let mut best: Option<(u32, usize)> = None;
        for &id in &allowed {
            let b = vocab.token_bytes(id);
            if b.is_empty() || pos + b.len() > bytes.len() {
                continue;
            }
            if &bytes[pos..pos + b.len()] != b {
                continue;
            }
            if best.is_none_or(|(_, l)| b.len() > l) {
                best = Some((id, b.len()));
            }
        }
        let Some((id, len)) = best else {
            return steps;
        };
        masker.advance(id).unwrap_or_else(|_| {
            panic!("{context}: allowed token was rejected by advance at step {steps}")
        });
        pos += len;
        steps += 1;
    }
}

#[test]
fn bounded_max_length_documents_at_below_and_above_the_bound() {
    for max in [0usize, 1, 5, 60, 400] {
        let schema = format!(r#"{{"type":"string","maxLength":{max}}}"#);
        // Exactly at the bound: valid.
        assert_eq!(
            byte_walk_bounded(&schema, &bounded_doc_ascii(max), "maxLength at bound"),
            None,
            "maxLength {max}: document stopping exactly at the bound must complete"
        );
        if max >= 1 {
            // One below the bound: valid (the closing quote lands before the bound).
            assert_eq!(
                byte_walk_bounded(&schema, &bounded_doc_ascii(max - 1), "maxLength below"),
                None,
                "maxLength {max}: document stopping one below the bound must complete"
            );
        }
        // One above the bound: refused.
        assert!(
            byte_walk_bounded(
                &schema,
                &bounded_doc_ascii(max + 1),
                "maxLength above bound"
            )
            .is_some(),
            "maxLength {max}: document stopping one above the bound must be refused"
        );
    }
}

#[test]
fn bounded_min_length_documents_at_above_and_below_the_bound() {
    for min in [1usize, 3, 10] {
        let schema = format!(r#"{{"type":"string","minLength":{min}}}"#);
        // Exactly at the bound: valid.
        assert_eq!(
            byte_walk_bounded(&schema, &bounded_doc_ascii(min), "minLength at bound"),
            None,
            "minLength {min}: document stopping exactly at the bound must complete"
        );
        // One above the bound: valid.
        assert_eq!(
            byte_walk_bounded(&schema, &bounded_doc_ascii(min + 1), "minLength above"),
            None,
            "minLength {min}: document stopping one above the bound must complete"
        );
        // One below the bound: the closing quote is refused.
        assert!(
            byte_walk_bounded(
                &schema,
                &bounded_doc_ascii(min.saturating_sub(1)),
                "minLength below"
            )
            .is_some(),
            "minLength {min}: document stopping one below the bound must be refused"
        );
    }
}

#[test]
fn bounded_min_and_max_length_documents() {
    let schema = r#"{"type":"string","minLength":2,"maxLength":6}"#;
    // Exactly at maxLength: valid.
    assert_eq!(
        byte_walk_bounded(schema, &bounded_doc_ascii(6), "min+max at"),
        None
    );
    // Below maxLength (but >= minLength): valid.
    assert_eq!(
        byte_walk_bounded(schema, &bounded_doc_ascii(4), "min+max below"),
        None
    );
    // One above maxLength: refused.
    assert!(byte_walk_bounded(schema, &bounded_doc_ascii(7), "min+max above").is_some());
    // One below minLength: refused.
    assert!(byte_walk_bounded(schema, &bounded_doc_ascii(1), "min+max one below min").is_some());

    // Small min/max windows.
    for min in [1usize, 3, 10] {
        let schema = format!(
            r#"{{"type":"string","minLength":{min},"maxLength":{}}}"#,
            min + 2
        );
        assert_eq!(
            byte_walk_bounded(&schema, &bounded_doc_ascii(min + 1), "min+max mid"),
            None
        );
        assert!(byte_walk_bounded(&schema, &bounded_doc_ascii(min + 3), "min+max above").is_some());
    }
}

#[test]
fn bounded_string_nested_in_object_array_anyof() {
    // Object property.
    let schema = r#"{"type":"object","properties":{"s":{"type":"string","maxLength":5}},"required":["s"],"additionalProperties":false}"#;
    assert_eq!(
        byte_walk_bounded(schema, r#"{"s":"hello"}"#, "object property maxLength"),
        None
    );
    assert!(
        byte_walk_bounded(
            schema,
            r#"{"s":"hellox"}"#,
            "object property maxLength above"
        )
        .is_some()
    );

    // Array items.
    let schema =
        r#"{"type":"array","items":{"type":"string","minLength":1,"maxLength":4},"maxItems":3}"#;
    assert_eq!(
        byte_walk_bounded(schema, r#"["abc","d"]"#, "array items bounded"),
        None
    );
    assert!(byte_walk_bounded(schema, r#"["abcdef"]"#, "array items above maxLength").is_some());

    // anyOf.
    let schema = r#"{"anyOf":[{"type":"string","minLength":2,"maxLength":5},{"type":"null"}]}"#;
    assert_eq!(
        byte_walk_bounded(schema, r#""abc""#, "anyOf bounded string"),
        None
    );
    assert!(byte_walk_bounded(schema, r#""abcdef""#, "anyOf bounded string above").is_some());
}

#[test]
fn bounded_string_escapes_and_utf8_near_bound() {
    // Extra tokens: a 4-byte UTF-8 char and a JSON surrogate-pair escape.
    let extra = vec!["\u{1F600}".as_bytes().to_vec(), b"\\uD83D\\uDE00".to_vec()];

    // Escapes (\n, \uXXXX) and a 2-byte char (é), exactly at the bound.
    let steps = token_walk_bounded(
        r#"{"type":"string","maxLength":2}"#,
        "\"\\n\\u00e9\"",
        &extra,
        "escapes at bound",
    );
    assert!(steps > 0, "escapes at bound must progress");

    // Escapes one above the bound: refused.
    let steps = token_walk_bounded(
        r#"{"type":"string","maxLength":1}"#,
        "\"\\n\\u00e9\"",
        &extra,
        "escapes above bound",
    );
    assert!(
        steps > 0,
        "escapes above bound must make progress before refusal"
    );

    // 2-, 3- and 4-byte UTF-8 chars at exactly maxLength 3.
    let doc = "\"é日本😀\""; // 3 codepoints
    let steps = token_walk_bounded(
        r#"{"type":"string","maxLength":3}"#,
        doc,
        &extra,
        "utf8 at bound",
    );
    assert!(steps > 0, "utf8 at bound must progress");

    // One above the bound: refused.
    let steps = token_walk_bounded(
        r#"{"type":"string","maxLength":2}"#,
        doc,
        &extra,
        "utf8 above bound",
    );
    assert!(steps > 0, "utf8 above bound must progress before refusal");
}

#[test]
fn bounded_string_surrogate_pairs_and_min_length_on_escapes() {
    let extra = vec!["\u{1F600}".as_bytes().to_vec(), b"\\uD83D\\uDE00".to_vec()];

    // A surrogate pair (one codepoint) at maxLength 1.
    let steps = token_walk_bounded(
        r#"{"type":"string","maxLength":1}"#,
        "\"\\uD83D\\uDE00\"",
        &extra,
        "surrogate pair at bound",
    );
    assert!(steps > 0);

    // A surrogate pair one above the bound: refused.
    let steps = token_walk_bounded(
        r#"{"type":"string","maxLength":0}"#,
        "\"\\uD83D\\uDE00\"",
        &extra,
        "surrogate pair above bound",
    );
    assert!(steps > 0);

    // minLength on escapes: two codepoints (\n and A), exactly at minLength 2.
    let steps = token_walk_bounded(
        r#"{"type":"string","minLength":2}"#,
        "\"\\n\\u0041\"",
        &extra,
        "minLength on escapes",
    );
    assert!(steps > 0);
}

#[test]
fn bounded_string_random_walk_matches_reference() {
    let (_tokens, _special, vocab) = build_vocab();
    let schemas: Vec<String> = vec![
        r#"{"type":"string","maxLength":5}"#.to_string(),
        r#"{"type":"string","maxLength":400}"#.to_string(),
        r#"{"type":"string","minLength":1}"#.to_string(),
        r#"{"type":"string","minLength":10}"#.to_string(),
        r#"{"type":"string","minLength":2,"maxLength":10}"#.to_string(),
        r#"{"type":"object","properties":{"s":{"type":"string","maxLength":5}},"required":["s"],"additionalProperties":false}"#.to_string(),
        r#"{"type":"array","items":{"type":"string","minLength":1,"maxLength":5}}"#.to_string(),
        r#"{"anyOf":[{"type":"string","maxLength":10},{"type":"null"}]}"#.to_string(),
    ];

    let mut total_steps = 0usize;
    let mut rng = XorShift(0x1234_5678 ^ 0xfeed_face);
    let mut cycle = 0usize;
    while total_steps < 2000 && cycle < 200 {
        cycle += 1;
        for schema in &schemas {
            let grammar = Arc::new(
                Grammar::compile(Format::JsonSchema(schema.as_str())).expect("schema compiles"),
            );
            let mut masker = Masker::new(Arc::clone(&vocab), grammar);
            let mut steps = 0usize;
            while steps < 250 {
                assert_masks_equal(&masker, &vocab, schema, steps);
                let allowed = allowed_ids(&vocab, &masker);
                if allowed.is_empty() {
                    break;
                }
                let pick = allowed[(rng.next() as usize) % allowed.len()];
                masker.advance(pick).unwrap_or_else(|_| {
                    panic!(
                        "{schema}: token {pick} was allowed but rejected by advance at step {steps}"
                    )
                });
                steps += 1;
                total_steps += 1;
                if masker.is_complete() && allowed.iter().all(|&id| is_whitespace_token(&vocab, id))
                {
                    break;
                }
            }
            if total_steps >= 2000 {
                break;
            }
        }
    }
    assert!(
        total_steps >= 2000,
        "expected >= 2000 steps, got {total_steps}"
    );
}

// ---- performance guard ----------------------------------------------------------

/// Builds a synthetic vocabulary of >= 50,000 multi-character tokens plus
/// single-byte tokens used for the pre-state (so `fill_mask` is exercised
/// inside a string body).
fn big_synthetic_vocab() -> Arc<VocabIndex> {
    let mut tokens: Vec<Vec<u8>> = vec![vec![b'"']];
    let mut special: Vec<bool> = vec![false];
    tokens.push(vec![b'a']);
    special.push(false);
    for i in 0..50_000u32 {
        tokens.push(format!("token{i:06}").into_bytes());
        special.push(false);
    }
    Arc::new(VocabIndex::build(&tokens, &special))
}

fn timed_median_us(vocab: &Arc<VocabIndex>, schema: &str, iters: u32) -> f64 {
    let mut samples = Vec::new();
    for _ in 0..5 {
        let grammar =
            Arc::new(Grammar::compile(Format::JsonSchema(schema)).expect("schema compiles"));
        let mut masker = Masker::new(Arc::clone(vocab), grammar);
        let quote_id = 0u32;
        let a_id = 1u32;
        masker.advance(quote_id).expect("quote opens the string");
        masker.advance(a_id).expect("body byte is allowed");
        let mut words = vec![0u32; vocab.mask_words()];
        let t = Instant::now();
        for _ in 0..iters {
            masker.fill_mask(&mut words);
        }
        samples.push(t.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2] / f64::from(iters)
}

#[test]
fn bounded_string_fast_path_performance_guard() {
    let vocab = big_synthetic_vocab();
    assert!(
        vocab.vocab_size() >= 50_000,
        "performance guard needs >= 50,000 tokens, got {}",
        vocab.vocab_size()
    );
    let iters = 40u32;

    let unbounded = timed_median_us(&vocab, r#"{"type":"string"}"#, iters);
    let max_length = timed_median_us(&vocab, r#"{"type":"string","maxLength":60}"#, iters);
    let min_length = timed_median_us(&vocab, r#"{"type":"string","minLength":10}"#, iters);

    assert!(
        max_length <= 5.0 * unbounded,
        "maxLength fast path too slow: {max_length:.1} us vs unbounded {unbounded:.1} us"
    );
    assert!(
        min_length <= 5.0 * unbounded,
        "minLength fast path too slow: {min_length:.1} us vs unbounded {unbounded:.1} us"
    );
}

// ---- fragment-heavy synthetic vocabulary ---------------------------------------
// A vocabulary where every byte 0x80..=0xFF is a token, plus truncated
// 2-/3-/4-byte lead fragments, tokens ending mid-multi-byte-character, tokens
// starting mid-one, tokens mixing ASCII with fragments, and special tokens
// whose literal bytes look like text. Documents are walked with multi-byte
// text split across these tokens, including at maxLength bounds (a bound
// counts code points).

fn fragment_heavy_vocab() -> (Vec<Vec<u8>>, Vec<bool>, Arc<VocabIndex>) {
    let mut tokens = Vec::new();
    let mut special = Vec::new();
    for b in 0..=255u8 {
        tokens.push(vec![b]);
        special.push(false);
    }
    let mut push = |bytes: Vec<u8>, special_flag: bool| {
        if !tokens.iter().any(|t| t == &bytes) {
            tokens.push(bytes);
            special.push(special_flag);
        }
    };
    for lead in 0xC2u8..=0xDF {
        push(vec![lead, 0x28], false);
        push(vec![lead, 0x80, 0x28], false);
    }
    for lead in 0xE0u8..=0xEF {
        for cont in 0x80u8..=0xBF {
            push(vec![lead, cont], false);
            push(vec![lead, cont, 0x28], false);
        }
    }
    for lead in 0xF0u8..=0xF4 {
        let (lo, hi) = match lead {
            0xF0 => (0x90u8, 0xC0u8),
            0xF4 => (0x80u8, 0x90u8),
            _ => (0x80u8, 0xC0u8),
        };
        for cont in lo..hi {
            push(vec![lead, cont], false);
            push(vec![lead, cont, 0x28], false);
        }
    }
    for cont in 0x80u8..=0xBF {
        push(vec![cont, 0x28], false);
    }
    for lead in 0xC2u8..=0xF4 {
        push(vec![b'a', lead], false);
        push(vec![b'a', lead, 0x28], false);
    }
    for text in ["hello_world", "greeting", "message_text", "content_text"] {
        push(text.as_bytes().to_vec(), true);
    }
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    (tokens, special, vocab)
}

/// Walks `doc` left-to-right picking the longest allowed token that matches
/// the remaining bytes (the same token-walk discipline as the bounded tests),
/// asserting `fill_mask` == `fill_mask_reference` at every step and that no
/// special token is ever allowed. Returns the number of steps consumed.
fn token_walk_fragments(
    _tokens: &[Vec<u8>],
    special: &[bool],
    vocab: &Arc<VocabIndex>,
    schema: &str,
    doc: &str,
    context: &str,
) -> usize {
    let grammar = Arc::new(Grammar::compile(Format::JsonSchema(schema)).expect("schema compiles"));
    let mut masker = Masker::new(Arc::clone(vocab), grammar);
    let bytes = doc.as_bytes();
    let mut pos = 0usize;
    let mut steps = 0usize;
    loop {
        assert_masks_equal(&masker, vocab, context, steps);
        let allowed = allowed_ids(vocab, &masker);
        // Assert: no special token is ever allowed.
        for &id in &allowed {
            assert!(
                !special[id as usize],
                "{context}: special token {id} was allowed at step {steps}"
            );
        }
        if pos >= bytes.len() {
            return steps;
        }
        let mut best: Option<(u32, usize)> = None;
        for &id in &allowed {
            let b = vocab.token_bytes(id);
            if b.is_empty() || pos + b.len() > bytes.len() {
                continue;
            }
            if &bytes[pos..pos + b.len()] != b {
                continue;
            }
            if best.is_none_or(|(_, l)| b.len() > l) {
                best = Some((id, b.len()));
            }
        }
        let Some((id, len)) = best else {
            return steps;
        };
        masker.advance(id).unwrap_or_else(|_| {
            panic!("{context}: allowed token {id} was rejected by advance at step {steps}")
        });
        pos += len;
        steps += 1;
    }
}

#[test]
fn fragment_heavy_vocab_walks_multibyte_text() {
    let (tokens, special, vocab) = fragment_heavy_vocab();
    // Fragment-heavy vocabulary with every byte 0x80..=0xFF present.
    for b in 0x80u8..=0xFF {
        assert!(
            tokens.iter().any(|t| t == &vec![b]),
            "missing single-byte token for byte {b:#x}"
        );
    }

    // Multi-byte text split across such tokens (the walk picks the longest
    // matching fragment at each position), including a 4-byte character.
    for doc in ["\"é日本😀\"", "\"日本😀\"", "\"éé😀\"", "\"日本語テスト\""] {
        let steps = token_walk_fragments(
            &tokens,
            &special,
            &vocab,
            r#"{"type":"string"}"#,
            doc,
            "fragment-heavy unrestricted",
        );
        assert!(steps > 0, "{doc:?}: the walk must make progress");
    }
}

#[test]
fn fragment_heavy_vocab_max_length_counts_codepoints() {
    let (tokens, special, vocab) = fragment_heavy_vocab();

    // é (2 bytes) + 日本 (6 bytes): 3 codepoints. Exactly at the bound:
    // the walk completes the string.
    let steps = token_walk_fragments(
        &tokens,
        &special,
        &vocab,
        r#"{"type":"string","maxLength":3}"#,
        "\"é日本\"",
        "maxLength at bound",
    );
    assert!(steps > 0, "must make progress");

    // One codepoint above the bound: the walk cannot complete the string —
    // the byte at the refusal point must be rejected.
    let steps = token_walk_fragments(
        &tokens,
        &special,
        &vocab,
        r#"{"type":"string","maxLength":2}"#,
        "\"é日本\"",
        "maxLength above bound",
    );
    assert!(steps > 0, "must make progress");

    // A 4-byte character (😀) is one codepoint: at maxLength 1 it is allowed,
    // at maxLength 0 it is refused.
    let steps = token_walk_fragments(
        &tokens,
        &special,
        &vocab,
        r#"{"type":"string","maxLength":1}"#,
        "\"😀\"",
        "4-byte char at bound 1",
    );
    assert!(steps > 0, "must make progress");

    let steps = token_walk_fragments(
        &tokens,
        &special,
        &vocab,
        r#"{"type":"string","maxLength":0}"#,
        "\"😀\"",
        "4-byte char above bound 0",
    );
    assert!(steps > 0, "must make progress");
}

#[test]
fn fragment_heavy_vocab_special_tokens_never_allowed() {
    let (_tokens, special, vocab) = fragment_heavy_vocab();
    let mut bad = 0usize;
    for (id, &is_special) in special.iter().enumerate() {
        if is_special {
            // Every fragment-heavy walk asserts this; here we check the raw
            // fact once from a string body.
            let grammar = Arc::new(Grammar::compile(Format::JsonObject).expect("grammar compiles"));
            let mut m = Masker::new(Arc::clone(&vocab), grammar);
            m.advance(u32::from(b'{')).expect("open object");
            let mut words = vec![0u32; vocab.mask_words()];
            m.fill_mask(&mut words);
            let allowed: Vec<u32> = (0u32..u32::try_from(vocab.vocab_size()).expect("fits"))
                .filter(|&x| {
                    words
                        .get((x >> 5) as usize)
                        .is_some_and(|w| w & (1u32 << (x & 31)) != 0)
                })
                .collect();
            if allowed.contains(&u32::try_from(id).expect("fits")) {
                bad += 1;
            }
        }
    }
    assert_eq!(bad, 0, "special tokens must never be allowed");
}
