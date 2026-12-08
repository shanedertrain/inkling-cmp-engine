//! Black-box tests for `ChannelMasker` through the public API: inactive before
//! the start token, active inside, and end-token-only after the JSON value is
//! complete. Expected values come from `docs/DESIGN.md` ("inactive until a
//! start token is seen, active inside, and after the JSON value is complete
//! only the configured end tokens are allowed").

use std::sync::Arc;

use ink_jsonfsm::{ChannelConfig, ChannelMasker, Format, Grammar, Masker, VocabIndex};

// ---- tiny dedicated vocab ids 0..6 ------------------------------------------
// 0 = `{`, 1 = `}`, 2 = `1`, 3 = ` ` (whitespace),
// 4 = START (special), 5 = END (special)
const START: u32 = 4;
const END: u32 = 5;

fn tiny_vocab() -> (Vec<Vec<u8>>, Vec<bool>) {
    let tokens = vec![
        b"{".to_vec(),
        b"}".to_vec(),
        b"1".to_vec(),
        b" ".to_vec(),
        b"STRT".to_vec(),
        b"ENDT".to_vec(),
    ];
    let special = vec![false, false, false, false, true, true];
    (tokens, special)
}

fn new_channel(start_active: bool) -> (Arc<VocabIndex>, ChannelMasker) {
    let (tokens, special) = tiny_vocab();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let grammar = Arc::new(Grammar::compile(Format::JsonObject).expect("JsonObject compiles"));
    let inner = Masker::new(Arc::clone(&vocab), grammar);
    let cfg = ChannelConfig {
        start: START,
        end: vec![END],
        start_active,
    };
    (vocab, ChannelMasker::new(inner, cfg))
}

fn words(vocab: &VocabIndex) -> Vec<u32> {
    vec![0u32; vocab.mask_words()]
}

fn bit_set(words: &[u32], id: u32) -> bool {
    words
        .get((id >> 5) as usize)
        .is_some_and(|w| w & (1u32 << (id & 31)) != 0)
}

// ---- inactive before start ---------------------------------------------------

#[test]
fn inactive_before_start_token() {
    let (vocab, ch) = new_channel(false);
    assert!(!ch.is_active());

    // fill_mask is false and words are left untouched.
    let mut w = words(&vocab);
    w[0] = 0xDEAD_BEEF;
    assert!(!ch.fill_mask(&mut w));
    assert_eq!(w[0], 0xDEAD_BEEF, "words untouched while inactive");
}

#[test]
fn advance_until_start_token_is_ignored_and_stays_inactive() {
    let (vocab, mut ch) = new_channel(false);
    // Non-start tokens are consumed without error and without activating.
    ch.advance(2).expect("ignored while inactive");
    ch.advance(0).expect("ignored while inactive");
    ch.advance(END).expect("ignored while inactive");
    assert!(!ch.is_active());
    let mut w = words(&vocab);
    assert!(!ch.fill_mask(&mut w));
}

#[test]
fn start_token_activates_the_channel() {
    let (vocab, mut ch) = new_channel(false);
    assert!(!ch.is_active());
    ch.advance(START).expect("start token is consumed");
    assert!(ch.is_active());

    // Once active, JSON tokens are masked by the inner masker.
    let mut w = words(&vocab);
    assert!(ch.fill_mask(&mut w));
    assert!(bit_set(&w, 0), "opening brace is allowed at object start");
    assert!(!bit_set(&w, END), "end token is not allowed mid-object");
}

#[test]
fn start_active_skips_the_start_token() {
    let (vocab, ch) = new_channel(true);
    assert!(ch.is_active(), "start_active starts active");
    let mut w = words(&vocab);
    assert!(ch.fill_mask(&mut w));
    assert!(bit_set(&w, 0), "opening brace is allowed");
}

// ---- active inside -----------------------------------------------------------

#[test]
fn start_active_masks_mid_stream() {
    let (vocab, mut ch) = new_channel(true);
    ch.advance(0).expect("opening brace opens the object");
    let mut w = words(&vocab);
    assert!(ch.fill_mask(&mut w));
    // After an opening brace an object may close immediately: `}` is
    // allowed, while a bare value like `1` is not.
    assert!(bit_set(&w, 1), "closing brace closes an empty object");
    assert!(!bit_set(&w, 2), "a bare value is not allowed directly");
}

#[test]
fn end_token_is_rejected_before_completion() {
    let (vocab, mut ch) = new_channel(true);
    ch.advance(0).expect("opening brace opens the object");
    // The JSON value is not complete yet: the end token is not allowed.
    assert!(ch.advance(END).is_err());
    // The failed advance did not move the machine.
    let mut w = words(&vocab);
    assert!(ch.fill_mask(&mut w));
    assert!(bit_set(&w, 2) || bit_set(&w, 3), "a token is allowed");
}

// ---- completed value: end-token-only ----------------------------------------

#[test]
fn complete_value_allows_only_configured_end_tokens() {
    let (vocab, mut ch) = new_channel(true);
    ch.advance(0).expect("opening brace opens the object");
    ch.advance(1).expect("closing brace closes the object");

    let mut w = words(&vocab);
    assert!(ch.fill_mask(&mut w));
    assert!(bit_set(&w, END), "end token is allowed after completion");
    for id in [0, 1, 2, 3] {
        assert!(
            !bit_set(&w, id),
            "only the end token is allowed after completion ({id})"
        );
    }
}

#[test]
fn advancing_end_token_finishes_the_channel() {
    let (vocab, mut ch) = new_channel(true);
    ch.advance(0).expect("opening brace opens the object");
    ch.advance(1).expect("closing brace closes the object");

    assert!(ch.fill_mask(&mut words(&vocab)));
    ch.advance(END).expect("end token is consumed");
    assert!(!ch.is_active());

    let mut w = vec![0xAB; vocab.mask_words()];
    assert!(!ch.fill_mask(&mut w));
    assert!(
        w.iter().all(|&word| word == 0xAB),
        "words untouched while done"
    );
}

#[test]
fn is_active_and_fill_mask_track_state_after_end() {
    let (_vocab, mut ch) = new_channel(true);
    ch.advance(0).expect("opening brace opens the object");
    ch.advance(1).expect("closing brace closes the object");
    ch.advance(END).expect("end token consumed");
    assert!(!ch.is_active());
}
