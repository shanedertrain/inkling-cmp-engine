//! Black-box tests through the public API: `VocabIndex` and `Masker`.
//!
//! Expected values come from the specification (`docs/DESIGN.md`), RFC 8259 and
//! the reference test (`reference/atlas/test_json_fsm.cpp`), never from this
//! crate's output.

use std::collections::BTreeSet;
use std::sync::Arc;

use ink_jsonfsm::{Format, Grammar, Masker, Rejected, VocabIndex};

// ---- the reference test's synthetic tokenizer ------------------------------

/// The reference test’s synthetic byte-level tokenizer shape: one token per
/// byte 0..=255 (visible bytes as that byte, invisible bytes as a two-byte
/// UTF-8 encoding of cp 256+k, exactly as `make_test_tokenizer_json` builds
/// it), plus the multi-byte JSON chunk tokens, plus the special tokens.
fn synthetic_tokenizer() -> (Vec<Vec<u8>>, Vec<bool>) {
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

/// Chunk tokens appended after the 256 byte-tokens (the reference skips any
/// chunk that collides with an existing vocab entry, so we do the same).
const CHUNKS: [&str; 20] = [
    "true", "false", "null", "hello", "world", "status", "score", "tags", "ok", "fail", "42,",
    "123}", "\"ok\"", "\",", "\":", "},", "]}", "01", "```json", "You",
];
const SPECIALS: [&str; 12] = [
    "<|message_model|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|content_tool_error|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|endoftext|>",
];

fn full_tokenizer() -> (Vec<Vec<u8>>, Vec<bool>) {
    let (mut tokens, mut special) = synthetic_tokenizer();
    for ck in CHUNKS {
        if tokens.iter().any(|t| t == ck.as_bytes()) {
            continue;
        }
        tokens.push(ck.as_bytes().to_vec());
        special.push(false);
    }
    for sp in SPECIALS {
        tokens.push(sp.as_bytes().to_vec());
        special.push(true);
    }
    (tokens, special)
}

// ---- masker helpers -------------------------------------------------------

/// The "any JSON object" grammar (`Format::JsonObject`, the reference test's
/// `JsonFormatMode::JsonObject`).
fn json_object_grammar() -> Arc<Grammar> {
    Arc::new(Grammar::compile(Format::JsonObject).expect("JsonObject mode compiles"))
}

fn new_masker(vocab: &Arc<VocabIndex>) -> Masker {
    Masker::new(Arc::clone(vocab), json_object_grammar())
}

fn tok_id(tokens: &[Vec<u8>], piece: &[u8]) -> u32 {
    let pos = tokens
        .iter()
        .position(|t| t.as_slice() == piece)
        .expect("token piece exists in the synthetic tokenizer");
    u32::try_from(pos).expect("token id fits u32")
}

fn fill(masker: &Masker, vocab: &VocabIndex) -> Vec<u32> {
    let mut words = vec![0u32; vocab.mask_words()];
    masker.fill_mask(&mut words);
    words
}

fn expected_words(vocab_size: usize, ids: &BTreeSet<u32>) -> Vec<u32> {
    let mut words = vec![0u32; vocab_size.div_ceil(32)];
    for &id in ids {
        if let Some(word) = words.get_mut((id >> 5) as usize) {
            *word |= 1u32 << (id & 31);
        }
    }
    words
}

fn bit_set(words: &[u32], id: u32) -> bool {
    words
        .get((id >> 5) as usize)
        .is_some_and(|w| w & (1u32 << (id & 31)) != 0)
}

fn allowed_ids(vocab: &VocabIndex, masker: &Masker) -> BTreeSet<u32> {
    let words = fill(masker, vocab);
    let n = u32::try_from(vocab.vocab_size()).expect("vocab fits u32");
    (0..n).filter(|&id| bit_set(&words, id)).collect()
}

/// Feeds token pieces, asserting each of them is allowed (the reference test's
/// `feed_pieces`).
fn feed(masker: &mut Masker, tokens: &[Vec<u8>], pieces: &[&[u8]]) {
    for piece in pieces {
        let id = tok_id(tokens, piece);
        masker.advance(id).expect("piece must be allowed");
    }
}

/// Ids of tokens that are a valid string body on their own: every byte is a
/// legal unescaped string character (RFC 8259 §7: no control chars, no `"`,
/// no `\`) and the token decodes as complete UTF-8.
fn spec_string_safe(tokens: &[Vec<u8>], special: &[bool]) -> BTreeSet<u32> {
    tokens
        .iter()
        .enumerate()
        .filter(|(id, bytes)| {
            !special[*id]
                && !bytes.is_empty()
                && bytes.iter().all(|&c| c >= 0x20 && c != b'"' && c != b'\\')
                && std::str::from_utf8(bytes).is_ok()
        })
        .map(|(id, _)| u32::try_from(id).expect("token id fits u32"))
        .collect()
}

// ---- VocabIndex: sizes ----------------------------------------------------

#[test]
fn vocab_size_and_mask_words_cover_all_tokens() {
    let (tokens, special) = full_tokenizer();
    let index = VocabIndex::build(&tokens, &special);
    assert_eq!(index.vocab_size(), tokens.len());
    assert_eq!(index.mask_words(), tokens.len().div_ceil(32));
}

// ---- VocabIndex: special/empty exclusion ----------------------------------

#[test]
fn special_tokens_are_excluded_from_buckets_and_masks() {
    let (tokens, special) = full_tokenizer();
    let index = VocabIndex::build(&tokens, &special);
    for (id, &sp) in special.iter().enumerate() {
        if !sp {
            continue;
        }
        let id_u32 = u32::try_from(id).expect("token id fits u32");
        assert!(index.is_special(id_u32));
        let first = tokens[id][0];
        assert!(
            !index.bucket(first).contains(&id_u32),
            "special token {id} leaked into first-byte bucket {first}"
        );
        let w = (id_u32 >> 5) as usize;
        assert_eq!(index.ws_mask()[w] & (1 << (id_u32 & 31)), 0);
        assert_eq!(index.string_safe_mask()[w] & (1 << (id_u32 & 31)), 0);
    }
}

#[test]
fn empty_tokens_are_excluded_entirely() {
    let tokens = vec![vec![b'a'], vec![], vec![b' ']];
    let special = vec![false; 3];
    let index = VocabIndex::build(&tokens, &special);
    assert_eq!(index.vocab_size(), 3);
    assert!(index.bucket(b'a').contains(&0));
    for b in 0..=255u8 {
        assert!(!index.bucket(b).contains(&1));
    }
    assert_eq!(
        index.ws_mask().iter().map(|w| w.count_ones()).sum::<u32>(),
        1,
        "only the whitespace-only token should appear in the ws mask"
    );
    assert_eq!(index.ws_mask()[0] & (1 << 1), 0, "empty token in ws mask");
}

#[test]
fn mismatched_special_slice_is_tolerated() {
    let tokens = vec![vec![b'x'], vec![b'y']];
    let special = vec![true];
    let index = VocabIndex::build(&tokens, &special);
    assert_eq!(index.vocab_size(), 2);
    assert!(index.is_special(0));
    assert!(!index.is_special(1));
}

// ---- VocabIndex: buckets --------------------------------------------------

#[test]
fn buckets_contain_exactly_the_right_first_byte_ids() {
    let (tokens, special) = full_tokenizer();
    let index = VocabIndex::build(&tokens, &special);
    let mut expected: [Vec<u32>; 256] = std::array::from_fn(|_| Vec::new());
    for (id, bytes) in tokens.iter().enumerate() {
        if special[id] || bytes.is_empty() {
            continue;
        }
        expected[bytes[0] as usize].push(u32::try_from(id).expect("token id fits u32"));
    }
    for (first, ids) in expected.iter().enumerate() {
        assert_eq!(
            index.bucket(u8::try_from(first).expect("byte index fits u8")),
            ids.as_slice(),
            "bucket {first}"
        );
    }
}

// ---- VocabIndex: ws_mask --------------------------------------------------

#[test]
fn ws_mask_matches_reference_semantics() {
    let tokens = vec![
        vec![b' '],
        vec![b'\t'],
        vec![b'\n'],
        vec![b'\r'],
        vec![b'a'],
        vec![b' ', b'\t'],
    ];
    let special = vec![false; tokens.len()];
    let index = VocabIndex::build(&tokens, &special);
    let expected = [true, true, true, true, false, true];
    for (id, &is_ws) in expected.iter().enumerate() {
        let w = id >> 5;
        let bit = 1u32 << (id & 31);
        assert_eq!(index.ws_mask()[w] & bit != 0, is_ws, "ws bit {id}");
    }

    // The synthetic tokenizer has no whitespace-only token: space (0x20) is
    // invisible there (not in 33..=126 / 161..=172 / 174..=255), so it encodes
    // as two-byte UTF-8, not as the whitespace byte itself.
    let (toks, special) = full_tokenizer();
    let idx = VocabIndex::build(&toks, &special);
    assert!(idx.ws_mask().iter().all(|w| *w == 0));
}

// ---- VocabIndex: string_safe_mask ----------------------------------------

#[test]
fn string_safe_mask_matches_reference_semantics() {
    let tokens = vec![
        b"hello".to_vec(),
        b"\xC3\xA9".to_vec(),
        vec![0x27],
        vec![0x1F],
        b"\"".to_vec(),
        b"\\".to_vec(),
        vec![0xC3],
        vec![0xC2, 0x80], // overlong U+0000: reference is structure-only, so safe
        vec![0xED, 0xA0, 0x80],
        vec![0xF4, 0x90, 0x80, 0x80],
        vec![0xE2, 0x82],
        vec![0xF1, 0x90, 0xFF],
    ];
    let special = vec![false; tokens.len()];
    let index = VocabIndex::build(&tokens, &special);
    let expected_safe = [
        true, true, true, false, false, false, false, true, false, false, false, false,
    ];
    for (id, &safe) in expected_safe.iter().enumerate() {
        let w = id >> 5;
        let bit = 1u32 << (id & 31);
        assert_eq!(
            index.string_safe_mask()[w] & bit != 0,
            safe,
            "string_safe bit {id}"
        );
    }
}

#[test]
fn synthetic_tokenizer_string_safe_bits() {
    // Every token in the synthetic tokenizer is valid UTF-8; a token is
    // string-safe iff it contains no control bytes, no '"' or '\\'.
    let (tokens, special) = full_tokenizer();
    let idx = VocabIndex::build(&tokens, &special);
    for (id, bytes) in tokens.iter().enumerate() {
        if special[id] {
            continue;
        }
        let expected_safe = bytes.iter().all(|&c| c >= 0x20 && c != b'"' && c != b'\\');
        let w = id >> 5;
        let bit = 1u32 << (id & 31);
        assert_eq!(
            idx.string_safe_mask()[w] & bit != 0,
            expected_safe,
            "string_safe bit {id}"
        );
    }
}

// ---- VocabIndex: out-of-range safety --------------------------------------

#[test]
fn out_of_range_ids_never_panic() {
    let (tokens, special) = full_tokenizer();
    let index = VocabIndex::build(&tokens, &special);
    assert!(index.token_bytes(u32::MAX).is_empty());
    assert!(!index.is_special(u32::MAX));
    let _ = index.bucket(0u8);
}

// ---- Masker: fill_mask vs the reference semantics -------------------------

#[test]
fn mask_at_start_allows_only_the_object_opening() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let masker = new_masker(&vocab);

    // JsonObject mode: the only legal first byte is `{`. The synthetic
    // tokenizer has no whitespace-only token and no chunk token starts with
    // `{`, so exactly one token is allowed.
    let expected: BTreeSet<u32> = BTreeSet::from([tok_id(&tokens, b"{")]);
    assert_eq!(
        fill(&masker, &vocab),
        expected_words(vocab.vocab_size(), &expected)
    );
}

#[test]
fn mask_at_value_start_matches_json_value_grammar() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let mut masker = new_masker(&vocab);
    feed(&mut masker, &tokens, &[b"{", b"\"", b"a", b"\"", b":"]);

    // A JSON value may start with a string, a number (or `-`), `{`, `[`,
    // `true`, `false` or `null` (RFC 8259 §3-§8). In the object `{"a":` a
    // value is required.
    let mut expected: BTreeSet<u32> = BTreeSet::new();
    for piece in [
        &b"\""[..],
        b"-",
        b"0",
        b"1",
        b"2",
        b"3",
        b"4",
        b"5",
        b"6",
        b"7",
        b"8",
        b"9",
        b"[",
        b"f",
        b"n",
        b"t",
        b"{",
    ] {
        expected.insert(tok_id(&tokens, piece));
    }
    // Whole-value chunk tokens: literals, a complete string, a number
    // followed by the object's comma, and the closing `}` of the object.
    for piece in [
        &b"true"[..],
        b"false",
        b"null",
        b"\"ok\"",
        b"\",",
        b"\":",
        b"42,",
        b"123}",
    ] {
        expected.insert(tok_id(&tokens, piece));
    }
    assert_eq!(
        fill(&masker, &vocab),
        expected_words(vocab.vocab_size(), &expected)
    );
}

#[test]
fn mask_inside_value_string_matches_string_body_grammar() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let mut masker = new_masker(&vocab);
    feed(
        &mut masker,
        &tokens,
        &[b"{", b"\"", b"a", b"\"", b":", b"\""],
    );

    // Inside a value string every token that is a valid string body is
    // allowed, plus `"` (closing the string), plus `\` (starting an escape),
    // plus `",` (closing the string and continuing with the object's comma).
    let mut expected = spec_string_safe(&tokens, &special);
    expected.insert(tok_id(&tokens, b"\""));
    expected.insert(tok_id(&tokens, b"\\"));
    expected.insert(tok_id(&tokens, b"\","));
    assert_eq!(
        fill(&masker, &vocab),
        expected_words(vocab.vocab_size(), &expected)
    );
}

#[test]
fn mask_after_value_allows_comma_or_close() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let mut masker = new_masker(&vocab);
    // A closed string value cannot be continued, unlike a number.
    feed(
        &mut masker,
        &tokens,
        &[b"{", b"\"", b"a", b"\"", b":", b"\"", b"x", b"\""],
    );
    assert!(!masker.is_complete());

    // After a complete member only `,` or `}` may follow (whitespace aside,
    // and this tokenizer has no whitespace-only token). The chunk `},` is not
    // allowed: after `}` the object is closed, so the trailing `,` is invalid.
    let expected: BTreeSet<u32> = BTreeSet::from([tok_id(&tokens, b","), tok_id(&tokens, b"}")]);
    assert_eq!(
        fill(&masker, &vocab),
        expected_words(vocab.vocab_size(), &expected)
    );
}

#[test]
fn mask_after_complete_value_allows_no_json_token() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let mut masker = new_masker(&vocab);
    feed(
        &mut masker,
        &tokens,
        &[b"{", b"\"", b"a", b"\"", b":", b"1", b"}"],
    );
    assert!(masker.is_complete());

    // A complete value leaves room only for trailing whitespace, which this
    // tokenizer cannot express, so no token is allowed. (End-of-message
    // handling belongs to `ChannelMasker`, not to `Masker`.)
    assert!(allowed_ids(&vocab, &masker).is_empty());
}

// ---- Masker: advance ------------------------------------------------------

#[test]
fn advance_accepts_the_reference_object_sequence() {
    // The reference test's `feed_pieces` sequence on a JsonObject masker
    // (`test_thinking_channel_unconstrained_then_json_object`).
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let mut masker = new_masker(&vocab);
    let pieces: [&[u8]; 22] = [
        b"{", b"\"", b"score", b"\":", b"42,", b"\"", b"tags", b"\":", b"[", b"\"", b"a", b"\\",
        b"n", b"\"", b",", b"true", b"]", b",", b"\"", b"ok", b"\":", b"123}",
    ];
    feed(&mut masker, &tokens, &pieces);
    assert!(masker.is_complete());

    // The payload is `{"score":42,"tags":["a\n",true],"ok":123}`.
    let mut reference = String::new();
    for piece in pieces {
        reference.push_str(std::str::from_utf8(piece).expect("piece is UTF-8"));
    }
    assert_eq!(
        reference,
        "{\"score\":42,\"tags\":[\"a\\n\",true],\"ok\":123}"
    );
}

#[test]
fn advance_on_disallowed_token_errors_and_keeps_state() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let mut masker = new_masker(&vocab);

    // The reference test asserts these are not allowed at the start.
    for piece in [&b"```json"[..], b"You", b"[", b"0", b"true"] {
        let id = tok_id(&tokens, piece);
        let err: Rejected = masker.advance(id).expect_err("token is out of turn");
        assert_eq!(err.token(), id);
    }
    // The failed advances did not move the machine: `{` is still accepted.
    masker
        .advance(tok_id(&tokens, b"{"))
        .expect("`{` opens the object");
    assert!(!masker.is_complete());
    // ... and now `[` is still not allowed, while `"` is.
    assert!(masker.advance(tok_id(&tokens, b"[")).is_err());
    masker.advance(tok_id(&tokens, b"\"")).expect("key string");
}

#[test]
fn advance_rejects_special_and_out_of_range_tokens() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let mut masker = new_masker(&vocab);

    let special_id = tok_id(&tokens, b"<|content_text|>");
    assert!(masker.advance(special_id).is_err());

    let out_of_range = u32::try_from(vocab.vocab_size()).expect("vocab fits u32");
    assert!(masker.advance(out_of_range).is_err());
    assert!(masker.advance(u32::MAX).is_err());

    // An empty token is never allowed either.
    let empty_vocab = Arc::new(VocabIndex::build(&[vec![], vec![b'{']], &[false, false]));
    let mut empty_masker = new_masker(&empty_vocab);
    assert!(empty_masker.advance(0).is_err());
    empty_masker.advance(1).expect("`{` is allowed");
}

#[test]
fn advance_never_panics_on_out_of_range_ids() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let masker = new_masker(&vocab);
    let mut words = vec![0u32; vocab.mask_words()];
    masker.fill_mask(&mut words);
    for id in [u32::MAX, u32::MAX - 1, 1 << 20] {
        assert!(!bit_set(&words, id));
    }
}

// ---- Masker: fill_mask precomputations -----------------------------------

#[test]
fn whitespace_only_tokens_are_allowed_where_whitespace_is() {
    // `ws_mask` precomputation: a whitespace-only token is allowed exactly
    // when whitespace is allowed here.
    let tokens: Vec<Vec<u8>> = vec![
        b" ".to_vec(),
        b"  ".to_vec(),
        b"{".to_vec(),
        b"\n ".to_vec(),
        b"a".to_vec(),
    ];
    let special = vec![false; tokens.len()];
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let masker = new_masker(&vocab);
    let expected: BTreeSet<u32> = BTreeSet::from([0, 1, 2, 3]);
    assert_eq!(
        fill(&masker, &vocab),
        expected_words(vocab.vocab_size(), &expected)
    );
}

#[test]
fn raw_byte_vocabulary_never_panics_and_masks_string_bodies() {
    // Every byte value 0..=255 as its own raw token, so some tokens are not
    // even valid UTF-8. Inside a value string a token is allowed iff the
    // automaton can still be in a valid state after its byte: printable ASCII
    // and DEL are string characters (or, for `"` / `\`, a legal boundary),
    // and a valid UTF-8 lead byte may stand at a token boundary.
    let tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let special = vec![false; tokens.len()];
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let mut masker = new_masker(&vocab);
    feed(
        &mut masker,
        &tokens,
        &[b"{", b"\"", b"a", b"\"", b":", b"\""],
    );

    let expected: BTreeSet<u32> = (0x20u32..=0x7F).chain(0xC2..=0xF4).collect();
    assert_eq!(
        fill(&masker, &vocab),
        expected_words(vocab.vocab_size(), &expected)
    );
}

#[test]
fn mask_bits_agree_with_advance_for_every_token() {
    // The mask must never advertise a token that `advance` rejects, and must
    // not omit a token that `advance` accepts. This cross-checks the
    // first-byte-bucket and whitespace fast paths against plain byte feeding,
    // including whitespace-only tokens in several automaton states.
    let (mut tokens, mut special) = full_tokenizer();
    for ws in [&b" "[..], b"  ", b"\n ", b"\t "] {
        tokens.push(ws.to_vec());
        special.push(false);
    }
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let prefixes: [&[&[u8]]; 6] = [
        &[],
        &[b"{"],
        &[b"{", b"\"", b"a"],
        &[b"{", b"\"", b"a", b"\"", b":"],
        &[b"{", b"\"", b"a", b"\"", b":", b"1"],
        &[b"{", b"\"", b"a", b"\"", b":", b"1", b"}"],
    ];
    for prefix in prefixes {
        let mut probe = new_masker(&vocab);
        for piece in prefix {
            probe
                .advance(tok_id(&tokens, piece))
                .expect("prefix is allowed");
        }
        let words = fill(&probe, &vocab);
        for (id, bytes) in tokens.iter().enumerate() {
            let id_u32 = u32::try_from(id).expect("token id fits u32");
            let mut fresh = new_masker(&vocab);
            for piece in prefix {
                fresh
                    .advance(tok_id(&tokens, piece))
                    .expect("prefix is allowed");
            }
            let advanced = fresh.advance(id_u32).is_ok();
            assert_eq!(
                bit_set(&words, id_u32),
                advanced,
                "token {id} ({bytes:?}) after prefix {prefix:?}"
            );
        }
    }
}

// ---- Masker: mask buffer handling ----------------------------------------

#[test]
fn fill_mask_tolerates_word_count_mismatch() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let masker = new_masker(&vocab);

    // A wrong-length buffer is not partially filled: nothing is allowed, so
    // the whole slice is cleared and the call returns without panicking.
    let mut short = vec![u32::MAX; 1];
    masker.fill_mask(&mut short);
    assert_eq!(short, vec![0]);

    let mut long = vec![u32::MAX; vocab.mask_words() + 4];
    masker.fill_mask(&mut long);
    assert!(long.iter().all(|w| *w == 0));
}

#[test]
fn fill_mask_shortcuts_match_a_straightforward_per_token_scan() {
    // The whitespace-only and string-safe fast paths must produce exactly the
    // same mask as feeding every token byte by byte. `advance` on a clone is
    // that straightforward scan; it never uses the precomputed masks.
    let (mut tokens, mut special) = full_tokenizer();
    for ws in [&b" "[..], b"  ", b"\n ", b"\t "] {
        tokens.push(ws.to_vec());
        special.push(false);
    }
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let vocab_size = u32::try_from(vocab.vocab_size()).expect("vocab fits u32");
    let prefixes: [&[&[u8]]; 5] = [
        &[],
        &[b"{", b"\"", b"a", b"\"", b":"],
        &[b"{", b"\"", b"a", b"\"", b":", b"\""],
        &[b"{", b"\"", b"a", b"\"", b":", b"1"],
        &[b"{", b"\"", b"a", b"\"", b":", b"1", b"}"],
    ];
    for prefix in prefixes {
        let mut masker = new_masker(&vocab);
        for piece in prefix {
            masker
                .advance(tok_id(&tokens, piece))
                .expect("prefix is allowed");
        }
        let words = fill(&masker, &vocab);
        for id in 0..vocab_size {
            let mut probe = masker.clone();
            let expected = probe.advance(id).is_ok();
            assert_eq!(
                bit_set(&words, id),
                expected,
                "token {id} ({:?}) after prefix {prefix:?}",
                tokens[id as usize]
            );
        }
    }
}

#[test]
fn rejected_is_a_public_error_type() {
    fn assert_error<E: std::error::Error>() {}
    assert_error::<Rejected>();
}

#[test]
fn masker_accepts_a_schema_compiled_grammar() {
    // `Masker::new` takes any compiled grammar and builds the automaton from
    // that grammar (not from an unconditional `Format::JsonObject`). A schema
    // that only restricts the root to an object is the same automaton as
    // `Format::JsonObject`, so that request's mask is the object-start mask.
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let grammar = Arc::new(
        Grammar::compile(Format::JsonSchema(r#"{"type":"object"}"#)).expect("schema compiles"),
    );
    let mut masker = Masker::new(Arc::clone(&vocab), Arc::clone(&grammar));
    assert_eq!(masker.grammar(), grammar.as_ref());

    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, tok_id(&tokens, b"{")));
    assert!(!bit_set(&words, tok_id(&tokens, b"[")));
    assert!(!bit_set(&words, tok_id(&tokens, b"0")));
    masker.advance(tok_id(&tokens, b"{")).expect("object opens");
}

#[test]
fn schema_grammar_constrains_the_mask_instead_of_substituting_json_object() {
    // `{"type":"array"}` must stop the mask from opening with `{`.
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let grammar = Arc::new(
        Grammar::compile(Format::JsonSchema(
            r#"{"type":"array","items":{"type":"integer"},"minItems":1}"#,
        ))
        .expect("schema compiles"),
    );
    let mut masker = Masker::new(Arc::clone(&vocab), grammar);

    let words = fill(&masker, &vocab);
    assert!(
        !bit_set(&words, tok_id(&tokens, b"{")),
        "array grammar must reject an object start"
    );
    assert!(bit_set(&words, tok_id(&tokens, b"[")));
    assert!(!bit_set(&words, tok_id(&tokens, b"0")));
    assert!(!bit_set(&words, tok_id(&tokens, b"\"")));

    masker.advance(tok_id(&tokens, b"[")).expect("array opens");
    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, tok_id(&tokens, b"0")));
    assert!(bit_set(&words, tok_id(&tokens, b"1")));
    assert!(
        !bit_set(&words, tok_id(&tokens, b"]")),
        "minItems 1 forbids closing the empty array"
    );

    masker.advance(tok_id(&tokens, b"1")).expect("integer item");
    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, tok_id(&tokens, b"]")));
}

#[test]
fn schema_object_required_enum_and_type_are_enforced() {
    // The reference test's strict schema (test_json_fsm.cpp,
    // test_strict_json_schema_required_enum_integer_and_no_duplicates).
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let grammar = Arc::new(
        Grammar::compile(Format::JsonSchema(
            r#"{
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["ok", "fail"]},
                    "score": {"type": "integer"}
                },
                "required": ["status", "score"],
                "additionalProperties": false
            }"#,
        ))
        .expect("schema compiles"),
    );
    let mut masker = Masker::new(Arc::clone(&vocab), grammar);

    feed(&mut masker, &tokens, &[b"{", b"\""]);
    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, tok_id(&tokens, b"status")));
    assert!(bit_set(&words, tok_id(&tokens, b"score")));
    assert!(!bit_set(&words, tok_id(&tokens, b"hello")));

    feed(&mut masker, &tokens, &[b"status", b"\":"]);
    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, tok_id(&tokens, b"\"ok\"")));
    assert!(!bit_set(&words, tok_id(&tokens, b"true")));
    assert!(!bit_set(&words, tok_id(&tokens, b"0")));

    feed(&mut masker, &tokens, &[b"\"ok\""]);
    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, tok_id(&tokens, b",")));
    assert!(!bit_set(&words, tok_id(&tokens, b"}")));

    feed(&mut masker, &tokens, &[b",", b"\""]);
    let words = fill(&masker, &vocab);
    assert!(!bit_set(&words, tok_id(&tokens, b"status")));
    assert!(bit_set(&words, tok_id(&tokens, b"score")));

    feed(&mut masker, &tokens, &[b"score", b"\":", b"4"]);
    let words = fill(&masker, &vocab);
    assert!(!bit_set(&words, tok_id(&tokens, b".")));
    assert!(!bit_set(&words, tok_id(&tokens, b"e")));
    assert!(bit_set(&words, tok_id(&tokens, b"2")));
    feed(&mut masker, &tokens, &[b"2"]);

    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, tok_id(&tokens, b"}")));
    masker
        .advance(tok_id(&tokens, b"}"))
        .expect("object closes");
    assert!(masker.is_complete());
}

#[test]
fn whitespace_only_tokens_are_checked_byte_by_byte() {
    // `ws_mask` must not be turned into "accept if the first byte is accepted":
    // a maxLength-bounded string accepts one space but not two.
    let tokens: Vec<Vec<u8>> = vec![b" ".to_vec(), b"  ".to_vec(), b"\"".to_vec(), b"a".to_vec()];
    let special = vec![false; tokens.len()];
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let grammar = Arc::new(
        Grammar::compile(Format::JsonSchema(r#"{"type":"string","maxLength":1}"#))
            .expect("schema compiles"),
    );
    let mut masker = Masker::new(Arc::clone(&vocab), grammar);

    // Leading whitespace before the string is still JSON whitespace.
    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, 0));
    assert!(bit_set(&words, 1));
    assert!(bit_set(&words, 2));

    masker.advance(2).expect("opening quote");
    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, 0), "one space fits maxLength 1");
    assert!(
        !bit_set(&words, 1),
        "two spaces exceed maxLength 1, so the token must be byte-checked"
    );
    assert!(bit_set(&words, 3));
}

#[test]
fn schema_union_grammar_constrains_the_mask() {
    // A disjoint oneOf: booleans and null are allowed, object/string/number
    // starts are not.
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let grammar = Arc::new(
        Grammar::compile(Format::JsonSchema(
            r#"{"oneOf":[{"type":"boolean"},{"type":"null"}]}"#,
        ))
        .expect("schema compiles"),
    );
    let mut masker = Masker::new(Arc::clone(&vocab), grammar);

    let words = fill(&masker, &vocab);
    for piece in [&b"true"[..], b"false", b"null"] {
        assert!(bit_set(&words, tok_id(&tokens, piece)), "{piece:?} allowed");
    }
    for piece in [&b"{"[..], b"[", b"\"", b"0"] {
        assert!(
            !bit_set(&words, tok_id(&tokens, piece)),
            "{piece:?} not allowed"
        );
    }
    masker
        .advance(tok_id(&tokens, b"null"))
        .expect("null branch");
    assert!(masker.is_complete());
}

#[test]
fn schema_numeric_bounds_constrain_the_mask() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let grammar = Arc::new(
        Grammar::compile(Format::JsonSchema(
            r#"{"type":"object","properties":{"n":{"type":"integer","minimum":2}},"required":["n"],"additionalProperties":false}"#,
        ))
        .expect("schema compiles"),
    );
    let mut masker = Masker::new(Arc::clone(&vocab), grammar);

    feed(&mut masker, &tokens, &[b"{", b"\"", b"n", b"\":", b"1"]);
    let words = fill(&masker, &vocab);
    assert!(
        !bit_set(&words, tok_id(&tokens, b"}")),
        "1 is below minimum 2"
    );
    assert!(bit_set(&words, tok_id(&tokens, b"2")));
    assert!(!bit_set(&words, tok_id(&tokens, b".")), "integer type");

    feed(&mut masker, &tokens, &[b"2"]);
    let words = fill(&masker, &vocab);
    assert!(bit_set(&words, tok_id(&tokens, b"}")));
}
