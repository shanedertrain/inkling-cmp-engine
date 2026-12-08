//! Performance guard: string-state `fill_mask` cost on a vocabulary with
//! fragment tokens vs the same vocabulary without fragments. Guards the fix
//! for the partial-UTF-8 fragment slowdown: inside a string state, `fill_mask`
//! must not be more than 3x slower with ~2,000 fragment tokens present than
//! without them.

use std::sync::Arc;
use std::time::Instant;

use ink_jsonfsm::{Format, Grammar, Masker, VocabIndex};

/// ASCII word-token count (string-safe tokens).
const WORD_TOKENS: usize = 50_000;

/// The vocabulary shared by both guard runs: single-byte tokens for every
/// byte (so a byte can be advanced by feeding the matching token) plus
/// ASCII word tokens. `with_fragments` additionally adds the fragment family:
/// every byte 0x80..=0xFF as a token (covered by the single-byte tokens),
/// truncated 2-/3-/4-byte lead fragments, tokens ending mid-multi-byte-
/// character and tokens starting mid-one, tokens mixing ASCII with such
/// fragments, and special tokens whose literal bytes look like text.
fn guard_vocab(with_fragments: bool) -> (Arc<VocabIndex>, usize) {
    let mut tokens: Vec<Vec<u8>> = Vec::new();
    let mut special: Vec<bool> = Vec::new();
    // Single-byte token per byte, ids 0..=255 (the walk advances these).
    for b in 0..=255u8 {
        tokens.push(vec![b]);
        special.push(false);
    }
    for i in 0..WORD_TOKENS {
        tokens.push(format!("word{i:06}").into_bytes());
        special.push(false);
    }
    let mut fragment_count = 0usize;
    let mut push_fragment = |bytes: Vec<u8>| {
        if !tokens.iter().any(|t| t == &bytes) {
            tokens.push(bytes);
            special.push(false);
            fragment_count += 1;
        }
    };
    if with_fragments {
        // 2-byte lead truncations: lead + oob second byte, lead + valid
        // continuation + bad second continuation.
        for lead in 0xC2u8..=0xDF {
            push_fragment(vec![lead, 0x28]);
            push_fragment(vec![lead, 0x80, 0x28]);
        }
        // 3-byte lead truncations: lead + one valid-but-incomplete
        // continuation, and lead + valid continuation + invalid one.
        for lead in 0xE0u8..=0xEF {
            for cont in 0x80u8..=0xBF {
                push_fragment(vec![lead, cont]);
                push_fragment(vec![lead, cont, 0x28]);
            }
        }
        // 4-byte lead truncations.
        for lead in 0xF0u8..=0xF4 {
            let (lo, hi) = match lead {
                0xF0 => (0x90u8, 0xC0u8),
                0xF4 => (0x80u8, 0x90u8),
                _ => (0x80u8, 0xC0u8),
            };
            for cont in lo..hi {
                push_fragment(vec![lead, cont]);
                push_fragment(vec![lead, cont, 0x28]);
            }
        }
        // Tokens starting mid-a-multi-byte-character (first byte a
        // continuation byte): singletons are covered by the single-byte
        // tokens, so add a continuation + bad-continuation pair.
        for cont in 0x80u8..=0xBF {
            push_fragment(vec![cont, 0x28]);
        }
        // Tokens mixing ASCII with fragments.
        for lead in 0xC2u8..=0xF4 {
            push_fragment(vec![b'a', lead]);
            push_fragment(vec![b'a', lead, 0x28]);
        }
        // Special tokens whose literal bytes look like text.
        for text in ["hello_world", "greeting", "message_text", "content_text"] {
            let v = text.as_bytes().to_vec();
            if !tokens.iter().any(|t| t == &v) {
                tokens.push(v);
                special.push(true);
            }
        }
    }
    let index = VocabIndex::build(&tokens, &special);
    (Arc::new(index), fragment_count)
}

enum GuardState {
    PlainBody,
    EscapeBackslash,
    UnicodeEscape,
    PartialUtf8(usize), // number of pending continuation bytes: 1, 2, or 3
    Bounded,
    PropertyName,
}

impl GuardState {
    fn make(&self, vocab: &Arc<VocabIndex>) -> Masker {
        match self {
            GuardState::PlainBody => {
                let grammar = Arc::new(
                    Grammar::compile(Format::JsonSchema(r#"{"type":"string"}"#))
                        .expect("grammar compiles"),
                );
                let mut m = Masker::new(Arc::clone(vocab), grammar);
                advance(&mut m, b"\"");
                m
            }
            GuardState::EscapeBackslash => {
                let grammar = Arc::new(
                    Grammar::compile(Format::JsonSchema(r#"{"type":"string"}"#))
                        .expect("grammar compiles"),
                );
                let mut m = Masker::new(Arc::clone(vocab), grammar);
                advance(&mut m, b"\"\\");
                m
            }
            GuardState::UnicodeEscape => {
                let grammar = Arc::new(
                    Grammar::compile(Format::JsonSchema(r#"{"type":"string"}"#))
                        .expect("grammar compiles"),
                );
                let mut m = Masker::new(Arc::clone(vocab), grammar);
                advance(&mut m, b"\"\\u");
                m
            }
            GuardState::PartialUtf8(depth) => {
                let grammar = Arc::new(
                    Grammar::compile(Format::JsonSchema(r#"{"type":"string"}"#))
                        .expect("grammar compiles"),
                );
                let mut m = Masker::new(Arc::clone(vocab), grammar);
                advance(&mut m, b"\"");
                let lead = match depth {
                    1 => 0xC3u8,
                    2 => 0xE2u8,
                    3 => 0xF0u8,
                    _ => unreachable!(),
                };
                advance(&mut m, &[lead]);
                m
            }
            GuardState::Bounded => {
                let grammar = Arc::new(
                    Grammar::compile(Format::JsonSchema(r#"{"type":"string","maxLength":60}"#))
                        .expect("grammar compiles"),
                );
                let mut m = Masker::new(Arc::clone(vocab), grammar);
                advance(&mut m, b"\"abc");
                m
            }
            GuardState::PropertyName => {
                let grammar =
                    Arc::new(Grammar::compile(Format::JsonObject).expect("grammar compiles"));
                let mut m = Masker::new(Arc::clone(vocab), grammar);
                advance(&mut m, b"{\"a");
                m
            }
        }
    }
}

fn advance(masker: &mut Masker, bytes: &[u8]) {
    // Single-byte tokens are ids 0..=255 (built first in the guard vocabulary).
    for &b in bytes {
        masker
            .advance(u32::from(b))
            .unwrap_or_else(|e| panic!("byte {b:#x} refused: {e:?}"));
    }
}

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn measure_state(state: &GuardState, vocab: &Arc<VocabIndex>) -> f64 {
    // Per-iteration samples after warm-up: this isolates the steady-state
    // cost of fill_mask (memo hit + mask copy), which is what the guard
    // measures across states.
    let mut samples = Vec::new();
    for _ in 0..5 {
        let masker = state.make(vocab);
        let iters = 200u32;
        let mut words = vec![0u32; vocab.mask_words()];
        // One warm-up call to stabilize the memo/caches before sampling.
        masker.fill_mask(&mut words);
        for _ in 0..iters {
            let t = Instant::now();
            masker.fill_mask(&mut words);
            samples.push(t.elapsed().as_secs_f64() * 1e6);
        }
    }
    median_us(samples)
}

#[test]
fn string_states_with_fragments_within_3x_of_without_fragments() {
    let (with, fragment_count) = guard_vocab(true);
    let (without, _) = guard_vocab(false);
    assert!(with.vocab_size() >= 50_000, "expected >= 50,000 tokens");
    assert!(
        fragment_count >= 2_000,
        "expected >= 2,000 fragment tokens, got {fragment_count}"
    );

    let states = [
        (GuardState::PlainBody, "plain body"),
        (GuardState::EscapeBackslash, "after escape backslash"),
        (GuardState::UnicodeEscape, "inside \\u escape"),
        (
            GuardState::PartialUtf8(1),
            "pending partial UTF-8 (1 continuation byte)",
        ),
        (
            GuardState::PartialUtf8(2),
            "pending partial UTF-8 (2 continuation bytes)",
        ),
        (
            GuardState::PartialUtf8(3),
            "pending partial UTF-8 (3 continuation bytes)",
        ),
        (GuardState::Bounded, "bounded"),
        (GuardState::PropertyName, "property-name string"),
    ];

    let mut failures = Vec::new();
    for (state, name) in &states {
        let with_us = measure_state(state, &with);
        let without_us = measure_state(state, &without);
        let ratio = with_us / without_us.max(0.1);
        println!(
            "{name:42} with-fragments {with_us:8.1} us, without {without_us:8.1} us, ratio {ratio:.2}x"
        );
        if ratio > 3.0 {
            failures.push(format!(
                "{name}: {with_us:.1} us vs {without_us:.1} us ({ratio:.2}x)"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "string states too slow with fragments: {}",
        failures.join("; ")
    );
}

/// Builds the union-string state used by the guard: an object whose single
/// required property `answer` is an `anyOf` of eight string branches with
/// growing minLength/maxLength bounds, advanced to mid-string.
const UNION_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "answer": { "anyOf": [
      { "type": "string", "minLength": 1, "maxLength": 300 },
      { "type": "string", "minLength": 2, "maxLength": 340 },
      { "type": "string", "minLength": 3, "maxLength": 380 },
      { "type": "string", "minLength": 4, "maxLength": 420 },
      { "type": "string", "minLength": 5, "maxLength": 460 },
      { "type": "string", "minLength": 6, "maxLength": 500 },
      { "type": "string", "minLength": 7, "maxLength": 540 },
      { "type": "string", "minLength": 8, "maxLength": 580 }
    ] }
  },
  "required": ["answer"],
  "additionalProperties": false
}"#;

const SINGLE_BRANCH_SCHEMA: &str = r#"{
  "type": "object",
  "properties": {
    "answer": { "type": "string", "minLength": 1, "maxLength": 580 }
  },
  "required": ["answer"],
  "additionalProperties": false
}"#;

fn mid_string_masker(schema: &str, vocab: &Arc<VocabIndex>) -> Masker {
    let grammar = Arc::new(Grammar::compile(Format::JsonSchema(schema)).expect("grammar compiles"));
    let mut m = Masker::new(Arc::clone(vocab), grammar);
    advance(&mut m, b"{\"answer\":\"");
    m
}

fn measure_us(masker: &mut Masker, vocab: &Arc<VocabIndex>) -> f64 {
    let mut samples = Vec::new();
    let mut words = vec![0u32; vocab.mask_words()];
    masker.fill_mask(&mut words); // warm-up
    for _ in 0..5 {
        for _ in 0..200 {
            let t = Instant::now();
            masker.fill_mask(&mut words);
            samples.push(t.elapsed().as_secs_f64() * 1e6);
        }
    }
    median_us(samples)
}

#[test]
fn union_string_state_fill_mask_cost_stays_near_baseline() {
    let (vocab, _) = guard_vocab(false);
    assert!(vocab.vocab_size() >= 50_000, "expected >= 50,000 tokens");

    let mut union = mid_string_masker(UNION_SCHEMA, &vocab);
    let mut single = mid_string_masker(SINGLE_BRANCH_SCHEMA, &vocab);

    let union_us = measure_us(&mut union, &vocab);
    let baseline_us = measure_us(&mut single, &vocab);
    let ratio = union_us / baseline_us.max(0.1);
    println!(
        "union 8-branch {union_us:8.1} us, single-branch baseline {baseline_us:8.1} us, ratio {ratio:.2}x"
    );
    // 8 live string branches may cost the sum of 8 single branches (twice that allowed), plus 20 us for timer noise
    // on sub-microsecond medians; the per-token walk this guards against costs 650,000 us here
    assert!(
        union_us <= 16.0 * baseline_us + 20.0,
        "union string state too slow relative to single-branch baseline: {union_us:.1} us vs {baseline_us:.1} us ({ratio:.2}x)"
    );
}

// ---------------------------------------------------------------------------
// Length-bounded string states on the operator's benchmark vocabulary.
//
// The mask of a string body with `maxLength` (or `minLength`) must cost what an
// unbounded string body costs as long as the remaining budget is larger than
// the longest token's code-point count; the bound may only cost extra work
// when it actually bites. These tests use `testdata/inkling-vocab.bin`, the
// exact vocabulary `examples/sweep` and `examples/bench_schema` take, so the
// guard is measured on the tokenizer the operator's numbers come from.
// ---------------------------------------------------------------------------

/// `token` contains a `"` byte (a token that can close the string, so the
/// `minLength` check decides it).
fn contains_quote(token: &[u8]) -> bool {
    token.contains(&b'"')
}

fn clear_bit(words: &mut [u32], id: u32) {
    words[(id >> 5) as usize] &= !(1u32 << (id & 31));
}

/// Loads `testdata/inkling-vocab.bin` (the same format `examples/sweep` reads:
/// `u32` count, then per token `special:u8`, `len:u32`, `bytes`) and returns the
/// index, the id of the single-byte token for every byte the tests advance, and
/// the ids of the tokens that can close a string.
type InklingVocab = (Arc<VocabIndex>, [u32; 256], Vec<u32>);

/// `None` where the crate is vendored without `testdata/` (the vocabulary
/// file stays in the source repository, where these tests always run).
fn inkling_vocab() -> Option<InklingVocab> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/inkling-vocab.bin");
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("skipped: {path} is not here (vendored copy)");
        return None;
    };
    let count = u32::from_le_bytes(bytes[0..4].try_into().expect("token count")) as usize;
    let (mut tokens, mut special, mut pos) =
        (Vec::with_capacity(count), Vec::with_capacity(count), 4);
    for _ in 0..count {
        special.push(bytes[pos] != 0);
        let len =
            u32::from_le_bytes(bytes[pos + 1..pos + 5].try_into().expect("token length")) as usize;
        tokens.push(bytes[pos + 5..pos + 5 + len].to_vec());
        pos += 5 + len;
    }
    let mut byte_ids = [u32::MAX; 256];
    let mut quote_ids = Vec::new();
    for (id, token) in tokens.iter().enumerate() {
        if special[id] || token.is_empty() {
            continue;
        }
        if token.len() == 1 {
            byte_ids[usize::from(token[0])] = u32::try_from(id).expect("id fits in u32");
        }
        if contains_quote(token) {
            quote_ids.push(u32::try_from(id).expect("id fits in u32"));
        }
    }
    Some((
        Arc::new(VocabIndex::build(&tokens, &special)),
        byte_ids,
        quote_ids,
    ))
}

/// Compiles `schema` and advances the single-byte tokens of `text` into it.
fn inkling_masker(
    schema: &str,
    vocab: &Arc<VocabIndex>,
    byte_ids: &[u32; 256],
    text: &[u8],
) -> Masker {
    let grammar = Arc::new(Grammar::compile(Format::JsonSchema(schema)).expect("grammar compiles"));
    let mut m = Masker::new(Arc::clone(vocab), grammar);
    for &b in text {
        let id = byte_ids[usize::from(b)];
        assert!(
            id != u32::MAX,
            "vocabulary has no single-byte token for {b:#04x}"
        );
        m.advance(id)
            .unwrap_or_else(|e| panic!("byte {b:#04x} refused: {e:?}"));
    }
    m
}

/// The `answer` property of the operator's benchmark schema, without and with
/// the two length bounds the task names (`maxLength` 400, `minLength` 400).
const ANSWER_UNBOUNDED: &str = r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}"#;
const ANSWER_MAX_LENGTH: &str = r#"{"type":"object","properties":{"answer":{"type":"string","maxLength":400}},"required":["answer"],"additionalProperties":false}"#;
const ANSWER_MIN_LENGTH: &str = r#"{"type":"object","properties":{"answer":{"type":"string","minLength":400}},"required":["answer"],"additionalProperties":false}"#;

/// 17 codepoints into `answer`: the longest string-safe token in this
/// vocabulary is 26 codepoints, so both bounds are still far from biting.
const ANSWER_PREFIX: &[u8] = b"{\"answer\":\"Eleven is a prime";

#[test]
fn bounded_string_state_costs_what_an_unbounded_string_state_costs() {
    let Some((vocab, byte_ids, quote_ids)) = inkling_vocab() else {
        return;
    };
    assert!(
        vocab.vocab_size() >= 200_000,
        "expected >= 200,000 tokens, got {}",
        vocab.vocab_size()
    );

    let mut unbounded = inkling_masker(ANSWER_UNBOUNDED, &vocab, &byte_ids, ANSWER_PREFIX);
    let mut bounded = [
        (
            "maxLength 400",
            inkling_masker(ANSWER_MAX_LENGTH, &vocab, &byte_ids, ANSWER_PREFIX),
        ),
        (
            "minLength 400",
            inkling_masker(ANSWER_MIN_LENGTH, &vocab, &byte_ids, ANSWER_PREFIX),
        ),
    ];

    // With 383 codepoints of budget left every token of this vocabulary fits,
    // so the `maxLength` mask is the unbounded mask: a bound that cost work (or
    // clipped tokens) here would show up as a cost or mask difference. The
    // `minLength` bound only decides the closing-quote tokens at this point
    // (they may not close a 17-codepoint string that needs 400), so its mask
    // may differ from the unbounded one only in those tokens.
    let mut wide = vec![0u32; vocab.mask_words()];
    let mut fast = vec![0u32; vocab.mask_words()];
    unbounded.fill_mask(&mut wide);
    for (name, masker) in &bounded {
        masker.fill_mask(&mut fast);
        if name.starts_with("maxLength") {
            assert_eq!(
                fast, wide,
                "{name}: a bound that cannot bite yet changed the allowed-token mask"
            );
        } else {
            assert!(
                quote_ids
                    .iter()
                    .all(|&id| fast[(id >> 5) as usize] >> (id & 31) & 1 == 0),
                "{name}: the closing quote must not be allowed before minLength is met"
            );
            let mut without_quotes = fast.clone();
            let mut wide_without_quotes = wide.clone();
            for &id in &quote_ids {
                clear_bit(&mut without_quotes, id);
                clear_bit(&mut wide_without_quotes, id);
            }
            assert_eq!(
                without_quotes, wide_without_quotes,
                "{name}: a bound that cannot bite yet changed the non-quote part of the mask"
            );
        }
    }

    // Walk 200 fresh string states, timing `fill_mask` at every one of them:
    // one mask per decoder step is what a real request pays, and a repeated
    // state would let a state cache hide a slow bound (the landed parent of
    // this test did exactly that). Both sides advance the same byte after
    // each fill, and the A/B fills are interleaved so load drift hits both.
    // The walk stays at 217 codepoints, far from either bound.
    let a = byte_ids[usize::from(b'a')];
    let mut unbounded_us = Vec::new();
    let mut bounded_us: Vec<Vec<f64>> = vec![Vec::new(); bounded.len()];
    for _ in 0..200 {
        let t = Instant::now();
        unbounded.fill_mask(&mut wide);
        unbounded_us.push(t.elapsed().as_secs_f64() * 1e6);
        for (slot, (_, masker)) in bounded_us.iter_mut().zip(bounded.iter_mut()) {
            let t = Instant::now();
            masker.fill_mask(&mut fast);
            slot.push(t.elapsed().as_secs_f64() * 1e6);
        }
        unbounded.advance(a).expect("byte 'a' is allowed");
        for (_, masker) in &mut bounded {
            masker.advance(a).expect("byte 'a' is allowed");
        }
    }
    let unbounded_median = median_us(unbounded_us);
    let mut failures = Vec::new();
    for (slot, (name, _)) in bounded_us.into_iter().zip(bounded.iter()) {
        let bounded_median = median_us(slot);
        let ratio = bounded_median / unbounded_median.max(0.1);
        println!(
            "{name:14} {bounded_median:8.1} us, unbounded {unbounded_median:8.1} us, ratio {ratio:.2}x"
        );
        if ratio > 3.0 {
            failures.push(format!(
                "{name}: {bounded_median:.1} us vs unbounded {unbounded_median:.1} us ({ratio:.2}x)"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "bounded string state too slow relative to the unbounded shape measured in the same test: {}",
        failures.join("; ")
    );
}

#[test]
fn bounded_string_state_near_the_bound_is_exact() {
    let Some((vocab, byte_ids, _)) = inkling_vocab() else {
        return;
    };
    let mut fast = vec![0u32; vocab.mask_words()];
    let mut reference = vec![0u32; vocab.mask_words()];
    let quote = byte_ids[usize::from(b'"')];

    // maxLength 3, two codepoints in: one codepoint of budget is left, so no
    // multi-codepoint token may continue and the closing quote is allowed.
    let near_max = inkling_masker(
        r#"{"type":"object","properties":{"answer":{"type":"string","maxLength":3}},"required":["answer"],"additionalProperties":false}"#,
        &vocab,
        &byte_ids,
        b"{\"answer\":\"ab",
    );
    near_max.fill_mask(&mut fast);
    near_max.fill_mask_reference(&mut reference);
    assert_eq!(
        fast, reference,
        "maxLength 3 near the bound: fast mask differs from the reference"
    );
    assert!(
        fast[(quote >> 5) as usize] >> (quote & 31) & 1 == 1,
        "maxLength 3 at two codepoints: the closing quote must be allowed"
    );
    let allowed_near_max: u32 = fast.iter().map(|w| w.count_ones()).sum();

    let wide = inkling_masker(ANSWER_UNBOUNDED, &vocab, &byte_ids, b"{\"answer\":\"ab");
    wide.fill_mask(&mut fast);
    let allowed_wide: u32 = fast.iter().map(|w| w.count_ones()).sum();
    assert!(
        allowed_near_max < allowed_wide,
        "maxLength 3 near the bound must clip tokens: {allowed_near_max} allowed vs {allowed_wide} unbounded"
    );

    // minLength 20, nineteen codepoints in: the closing quote must wait for the
    // last codepoint, and the mask must still be the reference mask.
    let schema = r#"{"type":"object","properties":{"answer":{"type":"string","minLength":20}},"required":["answer"],"additionalProperties":false}"#;
    let mut near_min = inkling_masker(
        schema,
        &vocab,
        &byte_ids,
        b"{\"answer\":\"abcdefghijklmnopqrs",
    );
    near_min.fill_mask(&mut fast);
    near_min.fill_mask_reference(&mut reference);
    assert_eq!(
        fast, reference,
        "minLength 20 near the bound: fast mask differs from the reference"
    );
    assert!(
        fast[(quote >> 5) as usize] >> (quote & 31) & 1 == 0,
        "minLength 20 at nineteen codepoints: the closing quote must not be allowed"
    );
    let last = byte_ids[usize::from(b't')];
    near_min
        .advance(last)
        .expect("the twentieth codepoint is allowed");
    near_min.fill_mask(&mut fast);
    near_min.fill_mask_reference(&mut reference);
    assert_eq!(
        fast, reference,
        "minLength 20 at the bound: fast mask differs from the reference"
    );
    assert!(
        fast[(quote >> 5) as usize] >> (quote & 31) & 1 == 1,
        "minLength 20 at twenty codepoints: the closing quote must be allowed"
    );
}

/// A string body next to a string literal in progress (`const`, `enum`): the
/// operator's sweep found 220 ms for one such mask on this vocabulary.
const LITERAL_OR_STRING: &str = r#"{"oneOf":[{"const":"no"},{"enum":["never","nope"]},{"type":"string","minLength":1,"maxLength":10}]}"#;

#[test]
fn string_next_to_a_literal_is_exact_and_costs_what_a_string_costs() {
    let Some((vocab, byte_ids, _)) = inkling_vocab() else {
        return;
    };
    let mut fast = vec![0u32; vocab.mask_words()];
    let mut reference = vec![0u32; vocab.mask_words()];

    // Every state from the opening quote to the bound, on a path that keeps
    // the literals alive as long as possible, then on one that drops them.
    for text in [&b"\"nope"[..], &b"\"nevermore1"[..], &b"\"xyz"[..]] {
        for end in 1..=text.len() {
            let m = inkling_masker(LITERAL_OR_STRING, &vocab, &byte_ids, &text[..end]);
            m.fill_mask(&mut fast);
            m.fill_mask_reference(&mut reference);
            assert_eq!(
                fast,
                reference,
                "after {:?}: fast mask differs from the reference",
                String::from_utf8_lossy(&text[..end])
            );
        }
    }

    let time = |schema: &str| {
        let m = inkling_masker(schema, &vocab, &byte_ids, b"\"n");
        let mut words = vec![0u32; vocab.mask_words()];
        median_us(
            (0..41)
                .map(|_| {
                    let t0 = Instant::now();
                    m.fill_mask(&mut words);
                    t0.elapsed().as_secs_f64() * 1e6
                })
                .collect(),
        )
    };
    let plain_us = time(r#"{"type":"string","minLength":1,"maxLength":10}"#);
    let mixed_us = time(LITERAL_OR_STRING);
    println!("literal next to string {mixed_us:.1} us, string alone {plain_us:.1} us");
    assert!(
        mixed_us <= 16.0 * plain_us + 200.0,
        "literal next to a string costs {mixed_us:.1} us, a string alone {plain_us:.1} us"
    );
}

#[test]
fn string_state_after_a_backslash_is_exact_and_costs_what_a_string_costs() {
    let Some((vocab, byte_ids, _)) = inkling_vocab() else {
        return;
    };
    let mut fast = vec![0u32; vocab.mask_words()];
    let mut reference = vec![0u32; vocab.mask_words()];

    // Right after a backslash: unbounded, at every distance from a
    // `maxLength`, below a `minLength`, next to a literal, and in a key.
    let cases: [(&str, &[u8]); 9] = [
        (r#"{"type":"string"}"#, b"\"ab\\"),
        (r#"{"type":"string","maxLength":6}"#, b"\"\\"),
        (r#"{"type":"string","maxLength":6}"#, b"\"abc\\"),
        (r#"{"type":"string","maxLength":6}"#, b"\"abcd\\"),
        (r#"{"type":"string","maxLength":6}"#, b"\"abcde\\"),
        (r#"{"type":"string","minLength":4}"#, b"\"a\\"),
        (r#"{"type":"string","minLength":4}"#, b"\"ab\\n\\"),
        (LITERAL_OR_STRING, b"\"n\\"),
        (
            r#"{"type":"object","additionalProperties":{"type":"integer"}}"#,
            b"{\"k\\",
        ),
    ];
    for (schema, text) in cases {
        let m = inkling_masker(schema, &vocab, &byte_ids, text);
        m.fill_mask(&mut fast);
        m.fill_mask_reference(&mut reference);
        assert_eq!(
            fast,
            reference,
            "{schema} after {:?}: fast mask differs from the reference",
            String::from_utf8_lossy(text)
        );
        assert!(
            fast.iter().any(|w| *w != 0),
            "{schema} after {:?}: an escaped character must be allowed",
            String::from_utf8_lossy(text)
        );
    }

    let time = |text: &[u8]| {
        let m = inkling_masker(r#"{"type":"string"}"#, &vocab, &byte_ids, text);
        let mut words = vec![0u32; vocab.mask_words()];
        median_us(
            (0..41)
                .map(|_| {
                    let t0 = Instant::now();
                    m.fill_mask(&mut words);
                    t0.elapsed().as_secs_f64() * 1e6
                })
                .collect(),
        )
    };
    let plain_us = time(b"\"ab");
    let escape_us = time(b"\"ab\\");
    println!("after a backslash {escape_us:.1} us, plain string state {plain_us:.1} us");
    assert!(
        escape_us <= 16.0 * plain_us + 200.0,
        "after a backslash {escape_us:.1} us, plain string state {plain_us:.1} us"
    );
}
