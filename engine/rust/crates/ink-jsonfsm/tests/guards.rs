//! Guards for the normal test suite: a seeded schema sweep on a synthetic
//! vocabulary, and adversarial schemas that must neither panic nor blow up in
//! time.
//!
//! Every time bound compares two measurements taken in the same process (a
//! debug build on a busy machine is slow in both), plus a fixed floor for timer
//! and scheduler noise. A measurement that exceeds its bound is repeated and
//! the smallest sample decides, so a single preempted call cannot fail a test.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use ink_jsonfsm::{Decimal, Format, Grammar, Masker, SchemaError, VocabIndex};

// ---- synthetic vocabulary ----------------------------------------------------

/// ASCII word-token count (string-safe tokens).
const WORD_TOKENS: usize = 50_000;

/// JSON chunks, numbers, whitespace, escapes and whole multi-byte characters:
/// the multi-byte tokens a real tokenizer has next to its words, so a walk
/// crosses several grammar states inside one token.
const CHUNK_TOKENS: [&str; 78] = [
    "{\"",
    "\"}",
    "\",",
    "\":",
    "\": ",
    "\",\"",
    "\":\"",
    "\"]",
    "[\"",
    "[]",
    "{}",
    ", ",
    "],",
    "},",
    "]}",
    "}]",
    "[[",
    "]]",
    "[{",
    ",\"",
    ":\"",
    "\"\"",
    "true",
    "false",
    "null",
    "tru",
    "nul",
    "fals",
    "10",
    "42",
    "123",
    "0.5",
    ".5",
    "e+",
    "-1",
    "1e3",
    "00",
    "-0",
    "1,",
    "0]",
    "5}",
    "  ",
    "\n",
    " \n",
    "\t\t",
    "\n  ",
    "\\n",
    "\\\"",
    "\\\\",
    "\\u",
    "\\u00",
    "\\u00e9",
    "\\ud83d",
    "\\ude00",
    "a\"",
    "a\\",
    "ok\"",
    "\u{e9}",
    "\u{65e5}\u{672c}",
    "\u{1f600}",
    "a\u{e9}b",
    " the",
    " and",
    "ok",
    "fail",
    "yes",
    "no",
    "hello",
    "world",
    "\"a\"",
    "\"name\"",
    "\"status\":",
    "\"ok\"",
    "name",
    "status",
    "value",
    "child",
    "p0",
];

/// The sweep's vocabulary and what the walks need to know about its tokens.
struct GuardVocab {
    index: Arc<VocabIndex>,
    /// Tokens that are partial-UTF-8 fragments.
    fragments: usize,
    /// Per token: it holds a JSON structural byte (`"`, `,`, `:`, `]`, `}`), so
    /// picking it tends to move a walk out of the value it is in.
    steers: Vec<bool>,
}

/// Adapted from `guard_vocab(true)` in `tests/mask_performance.rs`: one token
/// per byte (ids 0..=255, so any byte can be fed as a token), 50,000 ASCII
/// word tokens, the partial-UTF-8 fragment family (truncated 2-/3-/4-byte
/// leads, tokens that end or start in the middle of a character, ASCII mixed
/// with fragments), special tokens that look like text, and the JSON chunk
/// tokens above.
fn build_guard_vocab() -> GuardVocab {
    let mut tokens: Vec<Vec<u8>> = Vec::new();
    let mut special: Vec<bool> = Vec::new();
    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    for b in 0..=255u8 {
        tokens.push(vec![b]);
        special.push(false);
        seen.insert(vec![b]);
    }
    for i in 0..WORD_TOKENS {
        let word = format!("word{i:06}").into_bytes();
        seen.insert(word.clone());
        tokens.push(word);
        special.push(false);
    }
    let mut fragments = 0usize;
    let mut push = |bytes: Vec<u8>, is_special: bool, count: &mut usize| {
        if seen.insert(bytes.clone()) {
            tokens.push(bytes);
            special.push(is_special);
            *count += 1;
        }
    };
    for lead in 0xC2u8..=0xDF {
        push(vec![lead, 0x28], false, &mut fragments);
        push(vec![lead, 0x80, 0x28], false, &mut fragments);
    }
    for lead in 0xE0u8..=0xEF {
        for cont in 0x80u8..=0xBF {
            push(vec![lead, cont], false, &mut fragments);
            push(vec![lead, cont, 0x28], false, &mut fragments);
        }
    }
    for lead in 0xF0u8..=0xF4 {
        let (lo, hi) = match lead {
            0xF0 => (0x90u8, 0xC0u8),
            0xF4 => (0x80u8, 0x90u8),
            _ => (0x80u8, 0xC0u8),
        };
        for cont in lo..hi {
            push(vec![lead, cont], false, &mut fragments);
            push(vec![lead, cont, 0x28], false, &mut fragments);
        }
    }
    for cont in 0x80u8..=0xBF {
        push(vec![cont, 0x28], false, &mut fragments);
        // The rest of a character whose lead byte ended the previous token.
        push(vec![cont, b'a'], false, &mut fragments);
        push(vec![cont, b'"'], false, &mut fragments);
    }
    for lead in 0xC2u8..=0xF4 {
        push(vec![b'a', lead], false, &mut fragments);
        push(vec![b'a', lead, 0x28], false, &mut fragments);
    }
    let mut others = 0usize;
    for text in ["hello_world", "greeting", "message_text", "content_text"] {
        push(text.as_bytes().to_vec(), true, &mut others);
    }
    for text in CHUNK_TOKENS {
        push(text.as_bytes().to_vec(), false, &mut others);
    }
    let steers = tokens
        .iter()
        .map(|t| {
            t.iter()
                .any(|b| matches!(b, b'"' | b',' | b':' | b']' | b'}'))
        })
        .collect();
    GuardVocab {
        index: Arc::new(VocabIndex::build(&tokens, &special)),
        fragments,
        steers,
    }
}

/// One vocabulary for the whole file (building it takes a while in a debug
/// build, and it is immutable).
fn guard_vocab() -> &'static GuardVocab {
    static VOCAB: OnceLock<GuardVocab> = OnceLock::new();
    VOCAB.get_or_init(build_guard_vocab)
}

// ---- helpers -------------------------------------------------------------------

fn compile(schema: &str) -> Result<Grammar, SchemaError> {
    Grammar::compile(Format::JsonSchema(schema))
}

fn masker_for(schema: &str) -> Masker {
    let grammar = compile(schema).unwrap_or_else(|e| panic!("schema refused: {}", e.message()));
    Masker::new(Arc::clone(&guard_vocab().index), Arc::new(grammar))
}

/// Feeds `bytes` one single-byte token at a time (ids 0..=255).
fn feed(masker: &mut Masker, bytes: &[u8]) {
    for (at, &b) in bytes.iter().enumerate() {
        masker
            .advance(u32::from(b))
            .unwrap_or_else(|e| panic!("byte {b:#04x} at offset {at} refused: {e}"));
    }
}

fn new_words() -> Vec<u32> {
    vec![0u32; guard_vocab().index.mask_words()]
}

fn is_allowed(words: &[u32], id: u32) -> bool {
    words
        .get((id >> 5) as usize)
        .is_some_and(|w| w & (1u32 << (id & 31)) != 0)
}

fn allowed_ids(words: &[u32]) -> Vec<u32> {
    let mut ids = Vec::new();
    for (i, &w) in words.iter().enumerate() {
        let mut x = w;
        while x != 0 {
            let bit = x.trailing_zeros();
            x &= x - 1;
            if let Ok(id) = u32::try_from(i * 32 + bit as usize) {
                ids.push(id);
            }
        }
    }
    ids
}

/// `None` when `fill_mask` equals the per-token reference scan in this state,
/// else a description of the first tokens that differ.
fn mask_difference(masker: &Masker) -> Option<String> {
    let vocab = &guard_vocab().index;
    let mut fast = new_words();
    let mut reference = new_words();
    masker.fill_mask(&mut fast);
    masker.fill_mask_reference(&mut reference);
    if fast == reference {
        return None;
    }
    let mut out = String::new();
    let mut listed = 0usize;
    let mut total = 0usize;
    for id in 0..u32::try_from(vocab.vocab_size()).unwrap_or(u32::MAX) {
        let (f, r) = (is_allowed(&fast, id), is_allowed(&reference, id));
        if f != r {
            total += 1;
            if listed < 6 {
                listed += 1;
                let _ = write!(
                    out,
                    " token {id} {:?} fill_mask={f} reference={r};",
                    String::from_utf8_lossy(vocab.token_bytes(id))
                );
            }
        }
    }
    Some(format!("{total} tokens differ:{out}"))
}

fn assert_masks_equal(masker: &Masker, context: &str) {
    if let Some(diff) = mask_difference(masker) {
        panic!("{context}: fill_mask differs from fill_mask_reference: {diff}");
    }
}

fn micros(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e6
}

/// One timed `fill_mask`, in microseconds.
fn fill_us(masker: &Masker, words: &mut [u32]) -> f64 {
    let start = Instant::now();
    masker.fill_mask(words);
    micros(start)
}

/// The smallest of `runs` timed `fill_mask` calls: the cost of the state
/// itself, without what the scheduler added.
fn min_fill_us(masker: &Masker, words: &mut [u32], runs: usize) -> f64 {
    (0..runs)
        .map(|_| fill_us(masker, words))
        .fold(f64::INFINITY, f64::min)
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples.get(samples.len() / 2).copied().unwrap_or(0.0)
}

/// An unbounded string body: `{"type":"string"}` after its opening quote.
fn unbounded_string_state() -> Masker {
    let mut masker = masker_for(r#"{"type":"string"}"#);
    feed(&mut masker, b"\"");
    masker
}

/// Median `fill_mask` of an unbounded string body: the cheapest ordinary
/// state, and the baseline the per-step bounds are multiples of.
fn unbounded_string_median_us() -> f64 {
    let masker = unbounded_string_state();
    let mut words = new_words();
    masker.fill_mask(&mut words); // warm-up
    median((0..400).map(|_| fill_us(&masker, &mut words)).collect())
}

/// The per-token reference scan of an unbounded string body (smallest of
/// three), in microseconds.
fn unbounded_string_reference_us() -> f64 {
    let masker = unbounded_string_state();
    let mut words = new_words();
    (0..3)
        .map(|_| {
            let start = Instant::now();
            masker.fill_mask_reference(&mut words);
            micros(start)
        })
        .fold(f64::INFINITY, f64::min)
}

/// Compiles `schema` `runs` times and returns the last result with the
/// smallest wall time in microseconds.
fn timed_compile(schema: &str, runs: usize) -> (Result<Grammar, SchemaError>, f64) {
    let mut best = f64::INFINITY;
    let mut result = compile(schema);
    for _ in 0..runs {
        let start = Instant::now();
        result = compile(schema);
        best = best.min(micros(start));
    }
    (result, best)
}

/// A compile error must be a statement about the schema, never a broken
/// invariant of the compiler.
fn assert_clean_error(error: &SchemaError, context: &str) {
    assert!(
        !error.message().to_ascii_lowercase().contains("internal"),
        "{context}: compile reported an internal error: {}",
        error.message()
    );
    assert!(
        !error.message().is_empty(),
        "{context}: compile error without a message"
    );
}

/// Feeds `text` byte by byte and returns the smallest-of-three `fill_mask`
/// time before every byte and after the last one. Every `verify_every`-th
/// state is also compared with the reference scan (0: none of them), and so
/// is the state after the last byte.
fn walk_timed(masker: &mut Masker, text: &[u8], verify_every: usize, context: &str) -> Vec<f64> {
    let mut words = new_words();
    let mut times = Vec::with_capacity(text.len() + 1);
    for (at, &b) in text.iter().enumerate() {
        times.push(min_fill_us(masker, &mut words, 3));
        assert!(
            is_allowed(&words, u32::from(b)),
            "{context}: byte {b:#04x} at offset {at} is not in the mask"
        );
        if verify_every != 0 && at % verify_every == 0 {
            assert_masks_equal(masker, &format!("{context}, before offset {at}"));
        }
        feed(masker, &[b]);
    }
    times.push(min_fill_us(masker, &mut words, 3));
    assert_masks_equal(masker, &format!("{context}, after the last byte"));
    times
}

/// Asserts `case[i] <= factor * baseline[i] + floor_us` for every step of two
/// walks over the same text, and returns the largest ratio seen.
fn assert_steps_within(
    case: &[f64],
    baseline: &[f64],
    factor: f64,
    floor_us: f64,
    context: &str,
) -> f64 {
    assert_eq!(
        case.len(),
        baseline.len(),
        "{context}: walks differ in length"
    );
    let mut worst = 0.0f64;
    for (step, (&c, &b)) in case.iter().zip(baseline).enumerate() {
        worst = worst.max(c / b.max(0.01));
        assert!(
            c <= factor * b + floor_us,
            "{context}: step {step} took {c:.1} us against a baseline of {b:.1} us (limit {factor} x + {floor_us} us)"
        );
    }
    worst
}

// ---- deterministic PRNG (xorshift64*), as in examples/sweep.rs ---------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        let n = u64::try_from(n.max(1)).unwrap_or(1);
        usize::try_from(self.next() % n).unwrap_or(0)
    }
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next() % den < num
    }
}

// ---- schema text builder -------------------------------------------------------

#[derive(Clone)]
enum J {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out
}

impl J {
    fn to_json(&self) -> String {
        match self {
            J::Null => "null".to_string(),
            J::Bool(b) => b.to_string(),
            J::Num(s) => s.clone(),
            J::Str(s) => format!("\"{}\"", escape_json_str(s)),
            J::Arr(items) => {
                let parts: Vec<String> = items.iter().map(J::to_json).collect();
                format!("[{}]", parts.join(","))
            }
            J::Obj(members) => {
                let parts: Vec<String> = members
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", escape_json_str(k), v.to_json()))
                    .collect();
                format!("{{{}}}", parts.join(","))
            }
        }
    }
}

fn member(key: &str, value: J) -> (String, J) {
    (key.to_string(), value)
}

fn num(n: usize) -> J {
    J::Num(n.to_string())
}

fn typed(name: &str) -> (String, J) {
    member("type", J::Str(name.to_string()))
}

// ---- schema generator: examples/sweep.rs, trimmed ---------------------------------
//
// Same keyword coverage as the operator sweep, with smaller objects, enums and
// bounds so that a walk of a few dozen tokens gets through several values.
// Unions are `anyOf` only: `oneOf` with overlapping alternatives can still
// reach a state with no token allowed (known gap, docs/LIMITS.md), which the
// dead-end assertion below would report on every run.
//
// Two more things are kept away from the time bound, and only from it (mask
// equality, dead ends and compile errors are checked on every schema):
// - No literal or property name starts with `word0`, the prefix the 50,000
//   word tokens share. A literal in progress is matched on the general path,
//   whose cost grows with the tokens that share the accepted prefix
//   (docs/LIMITS.md, "Mask cost"); with a whole vocabulary behind one prefix
//   that is the ignored test
//   `literal_sharing_a_prefix_with_50_000_tokens_stays_within_the_step_bound`.
// - Schemas with an `anyOf` of two or more possible objects are generated and
//   walked, but their steps are not timed: see `has_object_union`.

const PROP_POOL: [&str; 24] = [
    "a",
    "b",
    "c",
    "d",
    "e",
    "k",
    "p0",
    "x",
    "y",
    "z",
    "score",
    "status",
    "tags",
    "ok",
    "name",
    "value",
    "kind",
    "mode",
    "count",
    "flag",
    "wide",
    "caf\u{e9}",
    "\u{65e5}\u{672c}",
    "a b",
];

const WORDS: [&str; 12] = [
    "ok",
    "fail",
    "yes",
    "no",
    "",
    "a",
    "hello",
    "world",
    "the",
    " and the",
    "caf\u{e9}",
    "\u{1f600} \"quoted\" \\ back",
];

fn digits(rng: &mut Rng, count: usize) -> String {
    let mut text = String::new();
    for at in 0..count {
        let lowest = usize::from(at == 0);
        let digit = lowest + rng.below(10 - lowest);
        text.push(char::from_digit(u32::try_from(digit).unwrap_or(1), 10).unwrap_or('1'));
    }
    text
}

fn decimal_string(rng: &mut Rng) -> String {
    let sign = if rng.chance(1, 3) { "-" } else { "" };
    match rng.below(4) {
        0 => format!("{sign}{}", rng.below(50)),
        1 => format!("{sign}{}.{:02}", rng.below(50), rng.below(100)),
        2 => format!("{sign}{}", digits(rng, 30)),
        _ => format!("{sign}{}.{}", digits(rng, 12), digits(rng, 18)),
    }
}

fn gen_scalar_value(rng: &mut Rng) -> J {
    match rng.below(6) {
        0 => J::Null,
        1 => J::Bool(rng.chance(1, 2)),
        2 => {
            let n = rng.below(21);
            J::Num(if n < 10 {
                format!("-{}", 10 - n)
            } else {
                (n - 10).to_string()
            })
        }
        3 => J::Num(decimal_string(rng)),
        4 => J::Str(WORDS[rng.below(WORDS.len())].to_string()),
        _ => {
            let len = rng.below(30);
            let mut text = String::new();
            for _ in 0..len {
                text.push(char::from(b"abcdefghijklmnopqrstuvwxyz"[rng.below(26)]));
            }
            J::Str(text)
        }
    }
}

fn gen_enum_values(rng: &mut Rng) -> Vec<J> {
    let count = 1 + rng.below(30);
    let mut values: Vec<J> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for _ in 0..count * 4 {
        if values.len() >= count {
            break;
        }
        let value = match rng.below(10) {
            0 => J::Arr(vec![gen_scalar_value(rng), gen_scalar_value(rng)]),
            1 => J::Obj(vec![member("k", gen_scalar_value(rng))]),
            _ => gen_scalar_value(rng),
        };
        if seen.insert(value.to_json()) {
            values.push(value);
        }
    }
    values
}

fn gen_const_or_enum(rng: &mut Rng) -> J {
    if rng.chance(1, 3) {
        return J::Obj(vec![member("const", gen_scalar_value(rng))]);
    }
    let mut members = vec![member("enum", J::Arr(gen_enum_values(rng)))];
    match rng.below(4) {
        0 => members.push(member("minimum", J::Num(decimal_string(rng)))),
        1 => members.push(member("minLength", num(rng.below(5)))),
        2 => members.push(member("minItems", num(rng.below(3)))),
        _ => {}
    }
    J::Obj(members)
}

fn gen_string(rng: &mut Rng) -> J {
    let (min_length, max_length) = match rng.below(10) {
        // far above any walk: the budget never bites
        0 => {
            let min = rng.below(4);
            (min, min + 1000 + rng.below(99_000))
        }
        // unsatisfiable
        1 => {
            let min = 1 + rng.below(8);
            (min, min - 1)
        }
        _ => {
            let min = rng.below(7);
            (min, min + rng.below(13))
        }
    };
    let mut members = vec![typed("string")];
    if rng.chance(3, 4) {
        members.push(member("minLength", num(min_length)));
    }
    if rng.chance(3, 4) {
        members.push(member("maxLength", num(max_length)));
    }
    J::Obj(members)
}

fn gen_number(rng: &mut Rng) -> J {
    let ty = if rng.chance(1, 2) {
        "integer"
    } else {
        "number"
    };
    let mut members = vec![typed(ty)];
    let mut lo = decimal_string(rng);
    let mut hi = decimal_string(rng);
    // No f64: order the two bounds with the crate's exact decimals.
    let swapped = match (Decimal::parse(&lo), Decimal::parse(&hi)) {
        (Ok(l), Ok(h)) => l > h,
        _ => false,
    };
    // One time in twelve the bounds stay the wrong way round (unsatisfiable).
    if swapped != rng.chance(1, 12) {
        std::mem::swap(&mut lo, &mut hi);
    }
    let (low_key, high_key) = match rng.below(6) {
        0 => ("minimum", "maximum"),
        1 => ("exclusiveMinimum", "maximum"),
        2 => ("minimum", "exclusiveMaximum"),
        3 => ("exclusiveMinimum", "exclusiveMaximum"),
        4 => ("minimum", ""),
        _ => ("", "maximum"),
    };
    if !low_key.is_empty() {
        members.push(member(low_key, J::Num(lo)));
    }
    if !high_key.is_empty() {
        members.push(member(high_key, J::Num(hi)));
    }
    J::Obj(members)
}

fn gen_leaf(rng: &mut Rng) -> J {
    match rng.below(7) {
        0 | 1 => {
            let ty = ["boolean", "null", "string", "integer", "number"][rng.below(5)];
            J::Obj(vec![typed(ty)])
        }
        2 => gen_string(rng),
        3 => gen_number(rng),
        4 => gen_const_or_enum(rng),
        5 => {
            // a type list, with a constraint that applies to one of the types
            let types = [
                "string", "number", "integer", "boolean", "null", "array", "object",
            ];
            let start = rng.below(types.len());
            let count = 2 + rng.below(3);
            let list = (0..count)
                .map(|i| J::Str(types[(start + i) % types.len()].to_string()))
                .collect();
            let mut members = vec![member("type", J::Arr(list))];
            match rng.below(3) {
                0 => members.push(member("minLength", num(rng.below(5)))),
                1 => members.push(member("minimum", J::Num(decimal_string(rng)))),
                _ => {}
            }
            J::Obj(members)
        }
        _ => J::Obj(vec![member("const", gen_scalar_value(rng))]),
    }
}

fn gen_child(rng: &mut Rng, depth: usize) -> J {
    if depth == 0 {
        gen_leaf(rng)
    } else {
        gen_schema(rng, depth - 1)
    }
}

fn gen_object(rng: &mut Rng, depth: usize) -> J {
    let count = rng.below(7);
    let mut props: Vec<(String, J)> = Vec::new();
    for _ in 0..count {
        let name = PROP_POOL[rng.below(PROP_POOL.len())];
        if props.iter().all(|(n, _)| n != name) {
            props.push(member(name, gen_child(rng, depth)));
        }
    }
    let mut members = vec![typed("object")];
    if !props.is_empty() {
        members.push(member("properties", J::Obj(props.clone())));
    }
    if rng.chance(1, 2) {
        let mut required: Vec<J> = props
            .iter()
            .filter(|_| rng.chance(1, 2))
            .map(|(n, _)| J::Str(n.clone()))
            .collect();
        if rng.chance(1, 12) && !required.is_empty() {
            // a required name that is not declared
            required.push(J::Str("ghost".to_string()));
        }
        if !required.is_empty() {
            members.push(member("required", J::Arr(required)));
        }
    }
    match rng.below(4) {
        0 => members.push(member("additionalProperties", J::Bool(false))),
        1 => members.push(member("additionalProperties", J::Bool(true))),
        2 => members.push(member("additionalProperties", gen_child(rng, depth))),
        _ => {}
    }
    if rng.chance(1, 3) {
        members.push(member("minProperties", num(rng.below(4))));
    }
    if rng.chance(1, 3) {
        members.push(member("maxProperties", num(rng.below(8))));
    }
    J::Obj(members)
}

fn gen_array(rng: &mut Rng, depth: usize) -> J {
    let min_items = rng.below(3);
    let max_items = if rng.chance(1, 10) {
        10_000
    } else {
        min_items + rng.below(4)
    };
    let mut members = vec![typed("array")];
    if rng.chance(3, 4) {
        members.push(member("items", gen_child(rng, depth)));
    }
    if rng.chance(2, 3) {
        members.push(member("minItems", num(min_items)));
    }
    if rng.chance(1, 12) {
        // unsatisfiable: minItems above maxItems
        members.retain(|(k, _)| k != "minItems");
        members.push(member("minItems", num(5)));
        members.push(member("maxItems", num(4)));
    } else if rng.chance(1, 2) {
        members.push(member("maxItems", num(max_items)));
    }
    J::Obj(members)
}

fn gen_overlapping_branch(rng: &mut Rng) -> J {
    match rng.below(3) {
        0 => J::Obj(vec![
            typed("number"),
            member("minimum", J::Num(format!("-{}", rng.below(50)))),
            member("maximum", J::Num(rng.below(50).to_string())),
        ]),
        1 => {
            let min = rng.below(6);
            J::Obj(vec![
                typed("string"),
                member("minLength", num(min)),
                member("maxLength", num(min + rng.below(12))),
            ])
        }
        _ => {
            let ty = ["boolean", "null", "string", "integer", "number"][rng.below(5)];
            J::Obj(vec![typed(ty)])
        }
    }
}

/// `anyOf` only (see the note at the top of the generator).
fn gen_union(rng: &mut Rng, depth: usize) -> J {
    let count = if rng.chance(1, 8) {
        16
    } else {
        2 + rng.below(6)
    };
    let branches = (0..count)
        .map(|_| {
            if rng.chance(1, 2) {
                gen_overlapping_branch(rng)
            } else {
                gen_child(rng, depth)
            }
        })
        .collect();
    J::Obj(vec![member("anyOf", J::Arr(branches))])
}

fn gen_schema(rng: &mut Rng, depth: usize) -> J {
    if rng.chance(1, 8) {
        return J::Obj(vec![member("$ref", J::Str("#/$defs/plain".to_string()))]);
    }
    match rng.below(7) {
        0 | 1 => gen_object(rng, depth),
        2 => gen_array(rng, depth),
        3 => gen_union(rng, depth),
        4 => gen_string(rng),
        5 => gen_number(rng),
        _ => gen_const_or_enum(rng),
    }
}

/// Can a value of this schema be an object? (Conservative: `true` when in
/// doubt.)
fn may_be_object(schema: &J) -> bool {
    let J::Obj(members) = schema else {
        return true;
    };
    let get = |key: &str| members.iter().find(|(k, _)| k == key).map(|(_, v)| v);
    if let Some(J::Arr(branches)) = get("anyOf") {
        return branches.iter().any(may_be_object);
    }
    if let Some(J::Str(target)) = get("$ref") {
        return target != "#/$defs/plain";
    }
    if let Some(value) = get("const") {
        return matches!(value, J::Obj(_));
    }
    if let Some(J::Arr(values)) = get("enum") {
        return values.iter().any(|v| matches!(v, J::Obj(_)));
    }
    match get("type") {
        Some(J::Str(name)) => name == "object",
        Some(J::Arr(names)) => names
            .iter()
            .any(|n| matches!(n, J::Str(name) if name == "object")),
        _ => true,
    }
}

/// Does the schema hold an `anyOf` with two or more alternatives that can be
/// objects? Such a union reaches the key state measured by the ignored test
/// `object_union_with_declared_and_free_keys_stays_within_the_step_bound`.
fn has_object_union(schema: &J) -> bool {
    match schema {
        J::Arr(items) => items.iter().any(has_object_union),
        J::Obj(members) => members.iter().any(|(key, value)| {
            let here = key == "anyOf"
                && matches!(value, J::Arr(branches)
                    if branches.iter().filter(|b| may_be_object(b)).count() >= 2);
            here || has_object_union(value)
        }),
        _ => false,
    }
}

/// A generated schema: its text (`None` is "any JSON object" mode) and
/// whether its steps are held to the time bound.
struct Generated {
    text: Option<String>,
    timed: bool,
}

fn gen_document(rng: &mut Rng) -> Generated {
    if rng.chance(1, 25) {
        return Generated {
            text: None,
            timed: true,
        };
    }
    let root = if rng.chance(1, 25) {
        // a recursive $ref: the compiler must refuse it cleanly
        J::Obj(vec![member("$ref", J::Str("#/$defs/rec".to_string()))])
    } else {
        gen_schema(rng, 3)
    };
    let rec = J::Obj(vec![
        typed("object"),
        member(
            "properties",
            J::Obj(vec![member(
                "child",
                J::Obj(vec![member("$ref", J::Str("#/$defs/rec".to_string()))]),
            )]),
        ),
    ]);
    let plain = J::Obj(vec![
        typed("string"),
        member("minLength", num(1)),
        member("maxLength", num(10)),
    ]);
    let mut members = vec![member(
        "$defs",
        J::Obj(vec![member("rec", rec), member("plain", plain)]),
    )];
    let timed = !has_object_union(&root);
    if let J::Obj(root_members) = root {
        members.extend(root_members);
    }
    Generated {
        text: Some(J::Obj(members).to_json()),
        timed,
    }
}

// ---- (a) the seeded sweep ----------------------------------------------------------

const SWEEP_SEED: u64 = 20_261_201;
const SWEEP_SCHEMAS: usize = 240;
const SWEEP_STEPS: usize = 28;
const SWEEP_THREADS: usize = 8;
/// A step may cost this many unbounded-string medians...
const SWEEP_STEP_FACTOR: f64 = 20.0;
/// ...or this many microseconds, whichever is larger. The floor covers the
/// general-path states (a value start with several bounded numbers, a key
/// among declared names), which cost 0.1-0.3 ms in a release build and seven
/// to ten times that in a debug build; a string state that lost its fast
/// path costs tens of milliseconds on this vocabulary.
const SWEEP_STEP_FLOOR_US: f64 = if cfg!(debug_assertions) {
    4_000.0
} else {
    400.0
};

#[derive(Default)]
struct SweepOutcome {
    schemas: usize,
    compiled: usize,
    refused: usize,
    steps: usize,
    complete: usize,
    step_cap: usize,
    untimed_schemas: usize,
    untimed_slow_steps: usize,
    fills: Vec<f64>,
    slowest_us: f64,
    slowest: String,
    failures: Vec<String>,
}

impl SweepOutcome {
    fn merge(&mut self, other: SweepOutcome) {
        self.schemas += other.schemas;
        self.compiled += other.compiled;
        self.refused += other.refused;
        self.steps += other.steps;
        self.complete += other.complete;
        self.step_cap += other.step_cap;
        self.untimed_schemas += other.untimed_schemas;
        self.untimed_slow_steps += other.untimed_slow_steps;
        self.fills.extend(other.fills);
        if other.slowest_us > self.slowest_us {
            self.slowest_us = other.slowest_us;
            self.slowest = other.slowest;
        }
        self.failures.extend(other.failures);
    }
}

/// Picks the next token of a walk: a structural token four times in ten (so
/// strings, arrays and objects get closed and walks reach the end of the
/// value), else a multi-byte token, else any allowed token.
fn pick_token(rng: &mut Rng, allowed: &[u32], vocab: &GuardVocab) -> u32 {
    let roll = rng.below(10);
    if roll < 4 {
        let steering: Vec<u32> = allowed
            .iter()
            .copied()
            .filter(|&id| vocab.steers[id as usize])
            .collect();
        if !steering.is_empty() {
            return steering[rng.below(steering.len())];
        }
    }
    if roll < 8 {
        let multi: Vec<u32> = allowed
            .iter()
            .copied()
            .filter(|&id| vocab.index.token_bytes(id).len() > 1)
            .collect();
        if !multi.is_empty() {
            return multi[rng.below(multi.len())];
        }
    }
    allowed[rng.below(allowed.len())]
}

/// Compiles schema `schema_idx` of the seeded sequence and walks it, checking
/// every step. Failures are collected (with the schema and the bytes fed) so
/// the report names the case.
fn sweep_one(schema_idx: usize, limit_us: f64, out: &mut SweepOutcome) {
    let vocab = guard_vocab();
    // One generator per schema, as in examples/sweep.rs: a walk's choices never
    // shift the schemas after it.
    let index = u64::try_from(schema_idx).unwrap_or(0) + 1;
    let mut rng = Rng::new(SWEEP_SEED ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let generated = gen_document(&mut rng);
    let schema_text = generated
        .text
        .clone()
        .unwrap_or_else(|| "(json object mode)".to_string());
    out.schemas += 1;
    let compiled = match &generated.text {
        Some(text) => Grammar::compile(Format::JsonSchema(text)),
        None => Grammar::compile(Format::JsonObject),
    };
    let grammar = match compiled {
        Ok(grammar) => Arc::new(grammar),
        Err(error) => {
            out.refused += 1;
            if error.message().to_ascii_lowercase().contains("internal") {
                out.failures.push(format!(
                    "schema {schema_idx}: compile reported an internal error {:?} for {schema_text}",
                    error.message()
                ));
            }
            return;
        }
    };
    out.compiled += 1;
    if !generated.timed {
        out.untimed_schemas += 1;
    }
    let mut masker = Masker::new(Arc::clone(&vocab.index), grammar);
    let mut words = new_words();
    let mut reference = new_words();
    let mut fed: Vec<u8> = Vec::new();
    for step in 0..SWEEP_STEPS {
        if masker.is_complete() {
            out.complete += 1;
            return;
        }
        out.steps += 1;
        let here = |what: &str| {
            format!(
                "schema {schema_idx} step {step}: {what}; bytes fed {:?}; schema {schema_text}",
                String::from_utf8_lossy(&fed)
            )
        };
        let mut took = fill_us(&masker, &mut words);
        if took > limit_us {
            took = took.min(min_fill_us(&masker, &mut words, 5));
        }
        out.fills.push(took);
        if !generated.timed {
            out.untimed_slow_steps += usize::from(took > limit_us);
        } else if took > limit_us {
            out.failures.push(here(&format!(
                "fill_mask took {took:.1} us (smallest of 6), over the limit of {limit_us:.1} us"
            )));
        } else if took > out.slowest_us {
            out.slowest_us = took;
            out.slowest = here("slowest timed fill_mask");
        }
        masker.fill_mask_reference(&mut reference);
        if words != reference {
            let diff = mask_difference(&masker).unwrap_or_default();
            out.failures.push(here(&format!(
                "fill_mask differs from fill_mask_reference ({diff})"
            )));
            return;
        }
        let allowed = allowed_ids(&words);
        if allowed.is_empty() {
            out.failures.push(here(
                "dead end: no token is allowed and the value is not complete",
            ));
            return;
        }
        let token = pick_token(&mut rng, &allowed, vocab);
        if masker.advance(token).is_err() {
            out.failures.push(here(&format!(
                "advance refused token {token}, which the mask allows"
            )));
            return;
        }
        fed.extend_from_slice(vocab.index.token_bytes(token));
    }
    if masker.is_complete() {
        out.complete += 1;
    } else {
        out.step_cap += 1;
    }
}

#[test]
fn seeded_sweep_on_a_synthetic_vocabulary() {
    let vocab = guard_vocab();
    assert!(
        vocab.index.vocab_size() >= 50_000,
        "expected at least 50,000 tokens, got {}",
        vocab.index.vocab_size()
    );
    assert!(
        vocab.fragments >= 2_000,
        "expected at least 2,000 partial-UTF-8 fragment tokens, got {}",
        vocab.fragments
    );

    let baseline_us = unbounded_string_median_us();
    let limit_us = (SWEEP_STEP_FACTOR * baseline_us).max(SWEEP_STEP_FLOOR_US);
    // Every step is bounded by a multiple of this baseline, so the baseline
    // itself must be the fast path: two row copies against a scan of every
    // token (hundreds of times apart in any build; without the string fast path
    // the two are about equal).
    let reference_us = unbounded_string_reference_us();
    assert!(
        50.0 * baseline_us <= reference_us,
        "the unbounded-string fill_mask ({baseline_us:.1} us) is not 50 times faster than the per-token reference scan ({reference_us:.1} us): the string fast path is gone"
    );

    // Schemas are independent (one generator each), so the outcome does not
    // depend on how they are spread over the threads.
    let sweep_start = Instant::now();
    let mut total = SweepOutcome::default();
    let outcomes: Vec<SweepOutcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..SWEEP_THREADS)
            .map(|worker| {
                scope.spawn(move || {
                    let mut out = SweepOutcome::default();
                    for schema_idx in (worker..SWEEP_SCHEMAS).step_by(SWEEP_THREADS) {
                        sweep_one(schema_idx, limit_us, &mut out);
                    }
                    out
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a sweep worker panicked"))
            .collect()
    });
    for outcome in outcomes {
        total.merge(outcome);
    }

    let sweep_median = median(total.fills.clone());
    println!(
        "sweep: seed {SWEEP_SEED}, {} tokens ({} fragments), {} schemas, {} compiled, {} refused, {} steps, {} walks complete, {} at the step cap",
        vocab.index.vocab_size(),
        vocab.fragments,
        total.schemas,
        total.compiled,
        total.refused,
        total.steps,
        total.complete,
        total.step_cap
    );
    println!(
        "sweep: unbounded-string median {baseline_us:.1} us (reference scan {reference_us:.0} us), limit {limit_us:.1} us, fill_mask median {sweep_median:.1} us, slowest timed step {:.1} us; {} schemas with a union of objects not timed ({} of their steps over the limit)",
        total.slowest_us, total.untimed_schemas, total.untimed_slow_steps
    );
    println!("sweep: {}", total.slowest);

    assert!(
        total.failures.is_empty(),
        "{} sweep failures, first ones:\n{}",
        total.failures.len(),
        total
            .failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );

    // The sweep must have exercised something: these catch a generator or a
    // walk that quietly stopped doing its job.
    println!(
        "sweep: elapsed {:.1} s",
        sweep_start.elapsed().as_secs_f64()
    );
    assert!(
        total.compiled >= SWEEP_SCHEMAS / 2,
        "too few schemas compiled"
    );
    assert!(
        total.untimed_schemas <= total.compiled / 4,
        "too many schemas outside the time bound: {} of {}",
        total.untimed_schemas,
        total.compiled
    );
    assert!(total.refused >= 10, "too few schemas were refused");
    assert!(total.steps >= 1_500, "too few steps: {}", total.steps);
    assert!(
        total.complete >= total.compiled / 3,
        "too few walks reached a complete value: {} of {}",
        total.complete,
        total.compiled
    );
}

// ---- (b) adversarial schemas --------------------------------------------------------

/// A 50-byte prefix every enum value shares; it is made of vocabulary words,
/// so multi-byte tokens stay candidates all the way through it.
fn enum_prefix() -> String {
    let mut prefix = String::new();
    for i in 0..5 {
        let _ = write!(prefix, "word{:06}", i * 7);
    }
    prefix
}

fn prefix_enum_schema(prefix: &str, count: usize) -> String {
    let mut text = String::from("{\"enum\":[");
    for i in 0..count {
        if i > 0 {
            text.push(',');
        }
        let _ = write!(text, "\"{prefix}-{i:05}\"");
    }
    text.push_str("]}");
    text
}

#[test]
fn enum_of_10_000_strings_with_a_long_common_prefix() {
    let prefix = enum_prefix();
    let small_schema = prefix_enum_schema(&prefix, 100);
    let large_schema = prefix_enum_schema(&prefix, 10_000);

    let (small, small_compile_us) = timed_compile(&small_schema, 3);
    let (large, large_compile_us) = timed_compile(&large_schema, 2);
    let small = Arc::new(small.unwrap_or_else(|e| panic!("100 values refused: {}", e.message())));
    let large =
        Arc::new(large.unwrap_or_else(|e| panic!("10,000 values refused: {}", e.message())));
    // 100 times the values: 100 times the work, with a factor of 4 to spare.
    println!(
        "enum: compile 100 values {small_compile_us:.0} us, 10,000 values {large_compile_us:.0} us"
    );
    assert!(
        large_compile_us <= 400.0 * small_compile_us + 5_000.0,
        "compiling 10,000 enum values took {large_compile_us:.0} us against {small_compile_us:.0} us for 100"
    );

    // Walk the value both enums share, byte by byte, to the end. The reference
    // scan clones the machine once per token, which takes many seconds with
    // 10,000 literals alive, so the small enum is compared with the reference
    // and the large one with the small one: while more of the shared prefix
    // is left than the longest token is long, the two masks must be equal.
    let text = format!("\"{prefix}-00042\"");
    let text = text.as_bytes();
    let vocab = &guard_vocab().index;
    let longest_token = (0..u32::try_from(vocab.vocab_size()).unwrap_or(0))
        .map(|id| vocab.token_bytes(id).len())
        .max()
        .unwrap_or(0);
    let mut small_masker = Masker::new(Arc::clone(vocab), small);
    let mut large_masker = Masker::new(Arc::clone(vocab), large);
    let (mut small_words, mut large_words) = (new_words(), new_words());
    let (mut small_times, mut large_times) = (Vec::new(), Vec::new());
    let mut compared = 0usize;
    for (at, &b) in text.iter().enumerate() {
        small_times.push(min_fill_us(&small_masker, &mut small_words, 2));
        large_times.push(min_fill_us(&large_masker, &mut large_words, 2));
        if at % 8 == 0 {
            assert_masks_equal(&small_masker, &format!("enum of 100, before offset {at}"));
        }
        if at + longest_token <= prefix.len() {
            compared += 1;
            assert!(
                small_words == large_words,
                "before offset {at} the mask of 10,000 values differs from the mask of 100"
            );
        }
        feed(&mut small_masker, &[b]);
        feed(&mut large_masker, &[b]);
    }
    assert!(compared >= 20, "only {compared} masks compared");
    assert!(small_masker.is_complete() && large_masker.is_complete());
    assert_masks_equal(&small_masker, "enum of 100, complete");
    assert_masks_equal(&large_masker, "enum of 10,000, complete");
    // 100 times the values: 100 times the work, with a factor of 4 to spare.
    let worst = assert_steps_within(
        &large_times,
        &small_times,
        400.0,
        500.0,
        "enum of 10,000 against enum of 100",
    );
    println!(
        "enum: fill_mask median {:.1} us with 100 values, {:.1} us with 10,000, worst step ratio {worst:.1}",
        median(small_times),
        median(large_times)
    );
}

#[test]
fn sixteen_any_of_string_branches_with_different_length_bounds() {
    let mut branches = Vec::new();
    for i in 0..16 {
        branches.push(format!(
            "{{\"type\":\"string\",\"minLength\":{},\"maxLength\":{}}}",
            i,
            4 + 2 * i
        ));
    }
    let union_schema = format!("{{\"anyOf\":[{}]}}", branches.join(","));
    let single_schema = r#"{"type":"string","maxLength":34}"#;
    // 34 code points (the largest maxLength), crossing every branch's bound,
    // with a two-byte character, an escape and a vocabulary word on the way.
    let text = "\"ab\u{e9}d\\nword000123 the quick brown fo\"";
    assert_eq!(
        text.chars().count() - 2 - 1,
        34,
        "the body is 34 code points"
    );

    let mut union = masker_for(&union_schema);
    let mut single = masker_for(single_schema);
    let union_times = walk_timed(&mut union, text.as_bytes(), 5, "16 string branches");
    let single_times = walk_timed(&mut single, text.as_bytes(), 5, "single string");
    assert!(union.is_complete() && single.is_complete());
    // 16 live branches may cost 16 single branches, twice over.
    let worst = assert_steps_within(
        &union_times,
        &single_times,
        32.0,
        300.0,
        "16 anyOf string branches against one string",
    );
    println!(
        "string union: fill_mask median {:.1} us with 16 branches, {:.1} us with one, worst step ratio {worst:.1}",
        median(union_times),
        median(single_times)
    );

    // One code point more than the widest branch allows is not accepted.
    let mut over = masker_for(&union_schema);
    feed(&mut over, &text.as_bytes()[..text.len() - 1]);
    let mut words = new_words();
    over.fill_mask(&mut words);
    assert_eq!(
        allowed_ids(&words),
        vec![u32::from(b'"')],
        "at the largest maxLength only the closing quote is allowed"
    );
}

fn forty_property_object(maximum_of_last: usize) -> String {
    let mut text = String::from("{\"type\":\"object\",\"properties\":{");
    for p in 0..40 {
        if p > 0 {
            text.push(',');
        }
        if p == 39 {
            let _ = write!(
                text,
                "\"prop{p:02}\":{{\"type\":\"integer\",\"minimum\":0,\"maximum\":{maximum_of_last}}}"
            );
        } else {
            let _ = write!(text, "\"prop{p:02}\":{{\"type\":\"integer\"}}");
        }
    }
    text.push_str("},\"required\":[\"prop00\",\"prop39\"],\"additionalProperties\":false}");
    text
}

#[test]
fn sixteen_any_of_object_branches_with_forty_identical_property_names() {
    let branches: Vec<String> = (0..16).map(|i| forty_property_object(100 + i)).collect();
    let union_schema = format!("{{\"anyOf\":[{}]}}", branches.join(","));
    let single_schema = forty_property_object(100);
    // Three of the forty properties: every key byte is matched against the
    // forty names of all sixteen branches.
    let text = String::from("{\"prop00\":0,\"prop17\":17,\"prop39\":107}");

    let (union_grammar, union_compile_us) = timed_compile(&union_schema, 3);
    let (_, single_compile_us) = timed_compile(&single_schema, 3);
    println!(
        "object union: compile one branch {single_compile_us:.0} us, 16 branches {union_compile_us:.0} us"
    );
    assert!(
        union_compile_us <= 64.0 * single_compile_us + 5_000.0,
        "compiling 16 object branches took {union_compile_us:.0} us against {single_compile_us:.0} us for one"
    );
    let union_grammar =
        union_grammar.unwrap_or_else(|e| panic!("16 object branches refused: {}", e.message()));
    let mut union = Masker::new(Arc::clone(&guard_vocab().index), Arc::new(union_grammar));
    let union_times = walk_timed(&mut union, text.as_bytes(), 9, "16 object branches");
    // prop39 = 107 is over the maximum of the first seven branches only.
    assert!(union.is_complete(), "107 satisfies branches 7..=15");

    // The baseline has one branch, so its last value stays inside its bound.
    let single_text = text.replace("\"prop39\":107", "\"prop39\":100");
    assert_eq!(single_text.len(), text.len());
    let mut single = masker_for(&single_schema);
    let single_times = walk_timed(&mut single, single_text.as_bytes(), 9, "one object branch");
    assert!(single.is_complete());
    let worst = assert_steps_within(
        &union_times,
        &single_times,
        32.0,
        500.0,
        "16 anyOf object branches against one object",
    );
    println!(
        "object union: fill_mask median {:.1} us with 16 branches, {:.1} us with one, worst step ratio {worst:.1}",
        median(union_times),
        median(single_times)
    );
}

fn nested_arrays(levels: usize) -> String {
    let mut text = String::new();
    for _ in 0..levels {
        text.push_str("{\"type\":\"array\",\"items\":");
    }
    text.push_str("{\"type\":\"integer\"}");
    text.push_str(&"}".repeat(levels));
    text
}

fn nested_objects(levels: usize) -> String {
    let mut text = String::new();
    for _ in 0..levels {
        text.push_str("{\"type\":\"object\",\"additionalProperties\":");
    }
    text.push_str("{\"type\":\"integer\"}");
    text.push_str(&"}".repeat(levels));
    text
}

/// Objects nested through `properties`: two levels of schema text per level.
fn nested_properties(levels: usize) -> String {
    let mut text = String::new();
    for _ in 0..levels {
        text.push_str("{\"type\":\"object\",\"properties\":{\"c\":");
    }
    text.push_str("{\"type\":\"integer\"}");
    text.push_str(&"}}".repeat(levels));
    text
}

/// Opens containers with `open` until the machine refuses and returns how
/// many levels were opened; the mask is compared with the reference on the
/// way. With a `close` byte it then writes `leaf` if that is allowed and
/// closes every level again.
fn open_until_refused(masker: &mut Masker, open: &[u8], leaf: &[u8], close: Option<u8>) -> usize {
    let mut words = new_words();
    let mut opened = 0usize;
    while opened < 10_000 {
        let mut probe = masker.clone();
        if !open.iter().all(|&b| probe.advance(u32::from(b)).is_ok()) {
            break;
        }
        *masker = probe;
        opened += 1;
        if opened.is_multiple_of(16) {
            assert_masks_equal(masker, &format!("{opened} levels open"));
        }
    }
    assert_masks_equal(masker, &format!("{opened} levels open, the next refused"));
    masker.fill_mask(&mut words);
    assert!(
        !allowed_ids(&words).is_empty(),
        "dead end with {opened} levels open"
    );
    let Some(close) = close else {
        return opened;
    };
    let mut probe = masker.clone();
    if leaf.iter().all(|&b| probe.advance(u32::from(b)).is_ok()) {
        *masker = probe;
    }
    for level in 0..opened {
        masker.fill_mask(&mut words);
        assert!(
            is_allowed(&words, u32::from(close)),
            "cannot close level {} of {opened}",
            opened - level
        );
        feed(masker, &[close]);
    }
    opened
}

#[test]
fn nesting_at_the_depth_limit_and_one_beyond() {
    let (shallow, shallow_us) = timed_compile(&nested_arrays(8), 5);
    assert!(shallow.is_ok());
    for (name, schema_at, schema_beyond, open, close) in [
        (
            "arrays",
            nested_arrays(64),
            nested_arrays(65),
            &b"["[..],
            Some(b']'),
        ),
        // Objects are opened down to the level the machine refuses and not
        // closed again: at the stack limit no value can follow the last key
        // (ignored test `a_value_at_the_stack_limit_can_be_finished`).
        (
            "objects",
            nested_objects(64),
            nested_objects(65),
            &b"{\"c\":"[..],
            None,
        ),
    ] {
        let (at_limit, at_limit_us) = timed_compile(&schema_at, 3);
        let at_limit =
            at_limit.unwrap_or_else(|e| panic!("64 nested {name} refused: {}", e.message()));
        let (beyond, beyond_us) = timed_compile(&schema_beyond, 3);
        let error = beyond.err().unwrap_or_else(|| {
            panic!("65 nested {name} compiled; the depth limit is 64 (docs/LIMITS.md)")
        });
        assert_clean_error(&error, name);
        // 8 times the depth of the baseline; a factor of 8 to spare.
        let limit_us = 64.0 * shallow_us + 5_000.0;
        assert!(
            at_limit_us <= limit_us && beyond_us <= limit_us,
            "{name}: compile took {at_limit_us:.0} us at the limit and {beyond_us:.0} us beyond it, against {shallow_us:.0} us for depth 8"
        );

        let mut masker = Masker::new(Arc::clone(&guard_vocab().index), Arc::new(at_limit));
        let opened = open_until_refused(&mut masker, open, b"7", close);
        println!(
            "nesting: 64 {name} compile in {at_limit_us:.0} us (depth 8: {shallow_us:.0} us), 65 refused in {beyond_us:.0} us with {:?}; the machine opened {opened} levels",
            error.message()
        );
        assert!(
            close.is_none() || masker.is_complete(),
            "{name}: closed value is not complete"
        );
        assert!(
            (1..=64).contains(&opened),
            "{name}: the machine opened {opened} levels; its stack limit is 64"
        );
    }

    // Far beyond: the schema parser's own nesting limit, and a text deep
    // enough to overflow the stack of anything that recursed without a limit.
    for levels in [66, 200, 100_000] {
        let (deep, _) = timed_compile(&nested_arrays(levels), 1);
        let error = deep
            .err()
            .unwrap_or_else(|| panic!("{levels} nested arrays compiled"));
        assert_clean_error(&error, "deep nesting");
    }
}

#[test]
fn huge_length_and_count_bounds_compile_cleanly_or_are_refused() {
    let unbounded_us = unbounded_string_median_us();
    let huge = [
        ("2^31 - 1", "2147483647".to_string()),
        ("2^31", "2147483648".to_string()),
        ("2^63", "9223372036854775808".to_string()),
        ("40 digits", "9".repeat(40)),
        ("1e40", "1e40".to_string()),
    ];
    let cases = [
        ("maxLength", "string", &b"\"word000001 abc"[..], &b"\""[..]),
        ("maxItems", "array", &b"[1, [], \"a\""[..], &b"]"[..]),
        (
            "maxProperties",
            "object",
            &b"{\"a\": 1, \"b\": [true]"[..],
            &b"}"[..],
        ),
    ];
    for (keyword, ty, body, close) in cases {
        let small_schema = format!("{{\"type\":\"{ty}\",\"{keyword}\":1000}}");
        let (small, small_compile_us) = timed_compile(&small_schema, 5);
        assert!(small.is_ok(), "{small_schema} must compile");
        let mut small_masker = masker_for(&small_schema);
        let small_times = walk_timed(&mut small_masker, body, 4, &small_schema);
        for (label, value) in &huge {
            let schema = format!("{{\"type\":\"{ty}\",\"{keyword}\":{value}}}");
            let (compiled, compile_us) = timed_compile(&schema, 5);
            assert!(
                compile_us <= 20.0 * small_compile_us + 2_000.0,
                "{schema}: compile took {compile_us:.0} us against {small_compile_us:.0} us for a bound of 1000"
            );
            match compiled {
                Err(error) => {
                    assert_clean_error(&error, &schema);
                    assert_eq!(
                        error.keyword(),
                        Some(keyword),
                        "{schema}: the error names another keyword: {}",
                        error.message()
                    );
                    println!("bounds: {keyword} {label}: refused, {:?}", error.message());
                }
                Ok(grammar) => {
                    let mut masker =
                        Masker::new(Arc::clone(&guard_vocab().index), Arc::new(grammar));
                    let times = walk_timed(&mut masker, body, 4, &schema);
                    assert_steps_within(&times, &small_times, 20.0, 300.0, &schema);
                    let last = times.last().copied().unwrap_or(0.0);
                    assert!(
                        last <= 20.0 * unbounded_us
                            + 20.0 * small_times[small_times.len() - 1]
                            + 300.0,
                        "{schema}: fill_mask took {last:.1} us"
                    );
                    feed(&mut masker, close);
                    assert!(masker.is_complete(), "{schema}: closed value is complete");
                    println!("bounds: {keyword} {label}: compiled, walk ok");
                }
            }
        }
    }
}

/// A schema of about `bytes` bytes whose bulk is `shape`.
fn bulky_schema(shape: &str, bytes: usize) -> String {
    match shape {
        "whitespace" => format!(
            "{{\"type\":\"string\",{}\"maxLength\":5}}",
            " \n\t ".repeat(bytes / 4)
        ),
        "description" => format!(
            "{{\"type\":\"string\",\"description\":\"{}\",\"maxLength\":5}}",
            "lorem ipsum \\\" \u{e9} ".repeat(bytes / 17)
        ),
        "enum" => {
            let mut text = String::from("{\"enum\":[");
            let mut i = 0usize;
            while text.len() < bytes {
                let _ = write!(text, "\"value-{i:07}-{}\",", "x".repeat(i % 40));
                i += 1;
            }
            text.push_str("\"abc\"]}");
            text
        }
        _ => {
            let mut text = String::from("{\"type\":\"object\",\"properties\":{");
            let mut i = 0usize;
            while text.len() < bytes {
                let _ = write!(text, "\"property_{i:07}\":{{\"type\":\"integer\"}},");
                i += 1;
            }
            text.push_str("\"abc\":{\"type\":\"string\",\"maxLength\":5}},\"required\":[\"abc\"]}");
            text
        }
    }
}

/// Compiles a 1 MiB schema of the given shape against the same shape at
/// 64 KiB, then walks `document` through both.
fn check_one_mebibyte_schema(shape: &str, document: &[u8]) {
    const MIB: usize = 1024 * 1024;
    let small_schema = bulky_schema(shape, MIB / 16);
    let large_schema = bulky_schema(shape, MIB);
    assert!(
        large_schema.len() >= MIB,
        "{shape}: {} bytes",
        large_schema.len()
    );
    let (small, small_us) = timed_compile(&small_schema, 2);
    let (large, large_us) = timed_compile(&large_schema, 1);
    assert!(small.is_ok(), "{shape}: the 64 KiB schema must compile");
    println!(
        "1 MiB {shape}: {} bytes compile in {large_us:.0} us, {} bytes in {small_us:.0} us (ratio {:.1})",
        large_schema.len(),
        small_schema.len(),
        large_us / small_us.max(1.0)
    );
    // 16 times the text: 16 times the work, with a factor of 4 to spare.
    assert!(
        large_us <= 64.0 * small_us + 20_000.0,
        "{shape}: compiling 1 MiB took {large_us:.0} us against {small_us:.0} us for 64 KiB"
    );
    match large {
        Err(error) => {
            assert_clean_error(&error, shape);
            println!("1 MiB {shape}: refused, {:?}", error.message());
        }
        Ok(grammar) => {
            let mut large_masker = Masker::new(Arc::clone(&guard_vocab().index), Arc::new(grammar));
            let mut small_masker = masker_for(&small_schema);
            // The reference scan clones the machine once per token, and with
            // thousands of enum values alive one scan takes many seconds:
            // the 1 MiB walk is compared with it after the last byte only.
            let large_times = walk_timed(&mut large_masker, document, 0, shape);
            let small_times = walk_timed(&mut small_masker, document, 3, shape);
            assert!(large_masker.is_complete(), "{shape}: document is complete");
            let worst = assert_steps_within(&large_times, &small_times, 64.0, 500.0, shape);
            println!(
                "1 MiB {shape}: compiled, fill_mask median {:.1} us (64 KiB: {:.1} us), worst step ratio {worst:.1}",
                median(large_times),
                median(small_times)
            );
        }
    }
}

#[test]
fn one_mebibyte_schema_text_of_whitespace() {
    check_one_mebibyte_schema("whitespace", b"\"abc\"");
}

#[test]
fn one_mebibyte_schema_text_with_a_long_description() {
    check_one_mebibyte_schema("description", b"\"abc\"");
}

#[test]
fn one_mebibyte_schema_text_of_enum_values() {
    check_one_mebibyte_schema("enum", b"\"abc\"");
}

#[test]
fn one_mebibyte_schema_text_of_properties() {
    check_one_mebibyte_schema("properties", b"{\"abc\":\"abc\"}");
}

/// Name, schema, the bytes that open one more level, a leaf, the closing byte.
type RecursiveCase = (&'static str, &'static str, &'static [u8], &'static [u8], u8);

#[test]
fn recursive_ref_is_refused_or_walks_to_the_stack_limit() {
    let (plain, plain_us) = timed_compile(&nested_objects(8), 5);
    assert!(plain.is_ok());
    // name, schema, bytes that open one more level, leaf, closing byte
    let cases: [RecursiveCase; 6] = [
        (
            "object property refers to its own definition",
            r##"{"$defs":{"rec":{"type":"object","properties":{"child":{"$ref":"#/$defs/rec"}},"additionalProperties":false}},"$ref":"#/$defs/rec"}"##,
            b"{\"child\":",
            b"{}",
            b'}',
        ),
        (
            "root refers to itself",
            r##"{"type":"object","properties":{"child":{"$ref":"#"}}}"##,
            b"{\"child\":",
            b"{}",
            b'}',
        ),
        (
            "a $ref that is its own target",
            r##"{"$defs":{"loop":{"$ref":"#/$defs/loop"}},"$ref":"#/$defs/loop"}"##,
            b"[",
            b"1",
            b']',
        ),
        (
            "two definitions refer to each other",
            r##"{"$defs":{"a":{"type":"array","items":{"$ref":"#/$defs/b"}},"b":{"type":"array","items":{"$ref":"#/$defs/a"}}},"$ref":"#/$defs/a"}"##,
            b"[",
            b"",
            b']',
        ),
        (
            "recursion with a way out",
            r##"{"$defs":{"tree":{"anyOf":[{"type":"null"},{"type":"array","items":{"$ref":"#/$defs/tree"},"maxItems":2}]}},"$ref":"#/$defs/tree"}"##,
            b"[",
            b"null",
            b']',
        ),
        (
            "recursion through additionalProperties",
            r##"{"$defs":{"map":{"type":"object","additionalProperties":{"$ref":"#/$defs/map"}}},"$ref":"#/$defs/map"}"##,
            b"{\"k\":",
            b"{}",
            b'}',
        ),
    ];
    for (name, schema, open, leaf, close) in cases {
        let (compiled, compile_us) = timed_compile(schema, 3);
        // Expanding to the depth limit is 8 times the depth of the baseline.
        assert!(
            compile_us <= 64.0 * plain_us + 20_000.0,
            "{name}: compile took {compile_us:.0} us against {plain_us:.0} us for 8 nested objects"
        );
        match compiled {
            Err(error) => {
                assert_clean_error(&error, name);
                println!(
                    "recursive $ref, {name}: refused in {compile_us:.0} us, {:?}",
                    error.message()
                );
            }
            Ok(grammar) => {
                let mut masker = Masker::new(Arc::clone(&guard_vocab().index), Arc::new(grammar));
                let opened = open_until_refused(&mut masker, open, leaf, Some(close));
                println!("recursive $ref, {name}: compiled, the machine opened {opened} levels");
                assert!(
                    opened <= 64,
                    "{name}: {opened} levels open; the stack limit is 64"
                );
                assert!(masker.is_complete(), "{name}: closed value is not complete");
            }
        }
    }

    // "Any JSON object" mode is the one grammar that really recurses: walk it
    // down until the machine refuses another level. Arrays are closed again
    // to a complete value; objects are not, because at the stack limit no
    // value can follow the last key (ignored test
    // `a_value_at_the_stack_limit_can_be_finished`).
    for (name, open, close) in [
        ("objects", &b"{\"k\":"[..], None),
        ("arrays", &b"["[..], Some(b']')),
    ] {
        let grammar = Grammar::compile(Format::JsonObject).expect("json object mode compiles");
        let mut masker = Masker::new(Arc::clone(&guard_vocab().index), Arc::new(grammar));
        let mut outer = 0usize;
        if close.is_some() {
            // the top-level value must be an object
            feed(&mut masker, b"{\"k\":");
            outer = 1;
        }
        let opened = open_until_refused(&mut masker, open, b"", close) + outer;
        println!("json object mode: nested {name} refused after {opened} levels");
        assert!(
            (2..=64).contains(&opened),
            "{name}: {opened} levels open; the stack limit is 64"
        );
        if close.is_some() {
            feed(&mut masker, b"}");
            assert!(masker.is_complete(), "{name}: closed value is not complete");
        }
    }
}

// ---- cases that fail today (see each `ignore` reason) -----------------------------------

/// The sweep's step bound for one state: `fill_mask` (smallest of 20) against
/// 20 unbounded-string medians or the sweep's floor.
fn assert_state_within_the_step_bound(schema: &str, fed: &[u8]) {
    let baseline_us = unbounded_string_median_us();
    let limit_us = (SWEEP_STEP_FACTOR * baseline_us).max(SWEEP_STEP_FLOOR_US);
    let mut masker = masker_for(schema);
    feed(&mut masker, fed);
    assert_masks_equal(&masker, schema);
    let mut words = new_words();
    let took = min_fill_us(&masker, &mut words, 20);
    println!(
        "{schema} after {:?}: fill_mask {took:.1} us, unbounded-string median {baseline_us:.1} us, limit {limit_us:.1} us, {} tokens allowed",
        String::from_utf8_lossy(fed),
        allowed_ids(&words).len()
    );
    assert!(
        took <= limit_us,
        "{schema} after {:?}: fill_mask took {took:.1} us, limit {limit_us:.1} us ({:.0} unbounded-string medians)",
        String::from_utf8_lossy(fed),
        took / baseline_us.max(0.01)
    );
}

#[test]
fn object_union_with_declared_and_free_keys_stays_within_the_step_bound() {
    assert_state_within_the_step_bound(
        r#"{"anyOf":[{"type":"object","properties":{"y":{"type":"string"}},"additionalProperties":false},{"type":"object","additionalProperties":{"type":"integer"}}]}"#,
        b"{\"",
    );
}

#[test]
#[ignore = "debug build only: a literal behind the prefix of 50,000 tokens costs 108 unbounded-string medians (6 ms); a release build stays under the floor (0.3 ms, 36 medians)"]
fn literal_sharing_a_prefix_with_50_000_tokens_stays_within_the_step_bound() {
    assert_state_within_the_step_bound(r#"{"const":"word000001word000002"}"#, b"\"");
}

#[test]
fn sixty_four_objects_nested_through_properties_compile() {
    let at_limit = compile(&nested_properties(64));
    assert!(
        at_limit.is_ok(),
        "64 objects nested through `properties` refused: {}",
        at_limit
            .err()
            .map(|e| e.message().to_string())
            .unwrap_or_default()
    );
    let Err(beyond) = compile(&nested_properties(65)) else {
        panic!("65 objects nested through `properties` compiled");
    };
    assert_clean_error(&beyond, "65 objects nested through properties");
}

#[test]
fn a_value_at_the_stack_limit_can_be_finished() {
    let grammar = Grammar::compile(Format::JsonObject).expect("json object mode compiles");
    let mut masker = Masker::new(Arc::clone(&guard_vocab().index), Arc::new(grammar));
    let opened = open_until_refused(&mut masker, b"{\"k\":", b"", None);
    assert_eq!(opened, 64, "levels opened before the machine refuses");
    let mut words = new_words();
    masker.fill_mask(&mut words);
    let vocab = &guard_vocab().index;
    let useful: Vec<u32> = allowed_ids(&words)
        .into_iter()
        .filter(|&id| {
            vocab
                .token_bytes(id)
                .iter()
                .any(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
        })
        .collect();
    assert!(
        !useful.is_empty(),
        "after {opened} times `{{\"k\":` only whitespace tokens are allowed: the value cannot be finished"
    );
}
