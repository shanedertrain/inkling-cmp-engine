//! Per-request token masker: turns a compiled grammar plus a tokenizer index
//! into the allowed-token bitmask the sampler applies to its logits.
//!
//! A token is allowed when feeding all of its bytes to a clone of the
//! [`Machine`] is accepted, exactly like the reference's
//! `can_advance_any`/`fill_mask` pair. [`VocabIndex`] precomputations keep a
//! step from scanning every token byte by byte: the scan is restricted to
//! first-byte buckets the automaton accepts, and the reference's whitespace
//! and string-safe shortcuts are used where they apply.
//!
//! [`Masker::new`] builds the automaton directly from the request's validated
//! [`Grammar`] via [`Machine::new`], which cannot fail and performs no second
//! validation.
//!
//! Adapted from `atlas-ingine` `native/src/text/json_fsm.cpp` (Apache-2.0, Copyright 2026 satellitedown); see NOTICE.

use crate::machine::{Machine, TokenTemplate};
use crate::schema::Grammar;
use crate::vocab::VocabIndex;
use std::fmt;
use std::sync::Arc;

/// Why [`Masker::advance`] refused a token: the token was not in the mask the
/// caller was supposed to sample from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rejected {
    token: u32,
}

impl Rejected {
    /// The token id that was rejected.
    #[must_use]
    pub fn token(&self) -> u32 {
        self.token
    }
}

impl fmt::Display for Rejected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "token {} is not allowed at this step", self.token)
    }
}

impl std::error::Error for Rejected {}

/// One request's masker. Not shared between requests; cheap to clone (clones
/// share the static plain-candidate mask).
#[derive(Debug, Clone)]
pub struct Masker {
    vocab: Arc<VocabIndex>,
    /// The grammar this request is constrained by, kept so callers can inspect
    /// it; the machine below is built from exactly this grammar.
    grammar: Arc<Grammar>,
    machine: Machine,
}

impl Masker {
    /// Creates a masker for one request over a shared tokenizer index and a
    /// shared, immutable grammar. The machine is built from that grammar
    /// directly; validation already happened in [`Grammar::compile`].
    #[must_use]
    pub fn new(vocab: Arc<VocabIndex>, grammar: Arc<Grammar>) -> Masker {
        let machine = Machine::new(&grammar);
        Masker {
            vocab,
            grammar,
            machine,
        }
    }

    /// Writes the allowed-token bitmask: bit `v` set means token `v` is
    /// allowed, so `words[v / 32] & (1 << (v % 32))`. Every word is cleared
    /// first, so a caller may reuse the buffer.
    ///
    /// If `words.len() != vocab.mask_words()`, nothing is allowed: the whole
    /// slice is cleared to zero and the call returns without panicking.
    pub fn fill_mask(&self, words: &mut [u32]) {
        if words.len() != self.vocab.mask_words() {
            words.fill(0);
            return;
        }
        // Reference fast path: every live branch is done, so only JSON
        // whitespace may follow. The whitespace-only token mask is exact.
        if self.machine.all_branches_done() {
            let ws = self.vocab.ws_mask();
            let n = words.len().min(ws.len());
            words[..n].copy_from_slice(&ws[..n]);
            return;
        }

        // Reference fast path: every live branch is string-ish (a string
        // body, or an additional-properties key string, nested inside any
        // number of string-ish union frames). Copy the clipped safe row,
        // OR the clipped plain row, and byte-check the quote candidates
        // (which can close the string or trip the duplicate-key and
        // minLength checks).
        let mut literal_rests = Vec::new();
        if let Some((budget, after_backslash)) =
            self.machine.string_mixed_budget(&mut literal_rests)
        {
            if after_backslash {
                self.fill_fast_escape_mask(words, budget);
            } else {
                self.fill_fast_string_mask(words, budget);
            }
            self.add_literal_tokens(words, &literal_rests);
            return;
        }
        words.fill(0);
        self.fill_mask_uncached(words);
    }

    /// The string-ish fast path: safe-token row plus plain candidates plus
    /// quote candidates. Rows are clipped to the remaining budget: safe
    /// tokens are cumulative by codepoint count, plain candidates are
    /// cumulative by the minimum budget they need to be accepted. Acceptance
    /// of the quote candidates (which can close the string or trip the
    /// duplicate-key and minLength checks) depends on the exact state, so
    /// they are always byte-checked per step.
    fn fill_fast_string_mask(&self, words: &mut [u32], budget: i64) {
        let max_cp = self.vocab.max_string_safe_codepoints();
        let max_plain = self.vocab.max_plain_min_budget();
        let budget_cp = usize::try_from(budget.max(0)).unwrap_or(0);
        let row = self.vocab.safe_mask_cumulative(budget_cp.min(max_cp));
        let n = words.len().min(row.len());
        words[..n].copy_from_slice(&row[..n]);
        let plain = self.vocab.plain_mask_cumulative(budget_cp.min(max_plain));
        for (dst, src) in words.iter_mut().zip(plain.iter()) {
            *dst |= *src;
        }
        for &id in self.vocab.string_quote_candidates() {
            if self.token_allowed(id) {
                set_bit(words, id);
            }
        }
    }

    /// The same right after a backslash: the token's first byte is the
    /// escaped character. One precomputed row, clipped to the remaining
    /// budget, plus the tokens that hold a later quote, byte-checked.
    fn fill_fast_escape_mask(&self, words: &mut [u32], budget: i64) {
        let budget_cp = usize::try_from(budget.max(0)).unwrap_or(0);
        let row = self.vocab.escape_mask_cumulative(budget_cp);
        let n = words.len().min(row.len());
        words[..n].copy_from_slice(&row[..n]);
        words[n..].fill(0);
        for &id in self.vocab.escape_quote_candidates() {
            if self.token_allowed(id) {
                set_bit(words, id);
            }
        }
    }

    /// Adds the tokens that only a string literal in progress accepts (a
    /// `const` or `enum` alternative next to a string body). Such a token
    /// agrees with the rest of one literal over their common length, so
    /// only those few tokens are byte-checked against the whole machine.
    fn add_literal_tokens(&self, words: &mut [u32], literal_rests: &[Vec<u8>]) {
        let mut seen_first = [false; 256];
        for rest in literal_rests {
            let Some(&first) = rest.first() else {
                continue;
            };
            if std::mem::replace(&mut seen_first[usize::from(first)], true) {
                continue;
            }
            for &id in self.vocab.bucket(first) {
                if get_bit(words, id) {
                    continue;
                }
                let bytes = self.vocab.token_bytes(id);
                let fits = literal_rests.iter().any(|r| {
                    let n = r.len().min(bytes.len());
                    r[..n] == bytes[..n]
                });
                if fits && self.token_allowed(id) {
                    set_bit(words, id);
                }
            }
        }
    }

    fn fill_mask_uncached(&self, words: &mut [u32]) {
        // General path: iterate only the first-byte buckets the machine
        // accepts. The first byte and each accepted second byte are absorbed
        // once (into a reusable [`TokenTemplate`]) instead of per token; the
        // >= 3-byte tokens of a group are then walked as a prefix trie: one
        // feed per shared prefix, rejected subtrees pruned, and tokens are
        // only checked individually where the group is too small for the
        // prefix split to pay off. Identical in result to the reference's
        // per-token machine clone.
        let possible = self.machine.possible_first_bytes();
        for byte in 0..=u8::MAX {
            if self.vocab.bucket(byte).is_empty() {
                continue;
            }
            // A bucket whose first byte the automaton cannot accept leads nowhere.
            if let Some(set) = &possible
                && !set[byte as usize]
            {
                continue;
            }
            let Some(template) = self.machine.branches_after_byte(byte) else {
                continue;
            };
            for &id in self.vocab.single_byte_ids(byte) {
                set_bit(words, id);
            }
            for &second in self.vocab.bucket_second_bytes(byte) {
                let Some(tpl2) = template.feed(&[second]) else {
                    continue; // every token with this second byte is refused
                };
                for &id in self.vocab.two_byte_ids(byte, second) {
                    set_bit(words, id);
                }
                let ids = self.vocab.bucket_by_second(byte, second);
                if !ids.is_empty() {
                    self.fill_long_tokens(words, tpl2, ids, 2);
                }
            }
        }
    }

    /// Exact decision for the >= 3-byte tokens of one (first, second) group,
    /// whose tokens are sorted lexicographically and share the `depth`-byte
    /// prefix already absorbed into `template`.
    ///
    /// At each node, tokens that end exactly there are allowed (every one of
    /// their bytes was accepted). The remaining tokens are split by their next
    /// byte; because the list is sorted, each next byte occupies one contiguous
    /// run. A run whose byte the automaton rejects is pruned as a whole. When a
    /// node holds too few tokens to share much (roughly one per next byte),
    /// they are fed directly from the node's template instead, which avoids
    /// paying for an extra prefix feed per token.
    fn fill_long_tokens(
        &self,
        words: &mut [u32],
        template: TokenTemplate,
        ids: &[u32],
        depth: usize,
    ) {
        let mut stack: Vec<(TokenTemplate, usize, usize, usize)> =
            vec![(template, 0, ids.len(), depth)];
        while let Some((tpl, lo, hi, depth)) = stack.pop() {
            // Tokens equal to (or, defensively, shorter than) the prefix come
            // first in lexicographic order; every one of their bytes was
            // accepted, so they are allowed.
            let mut start = lo;
            while start < hi && self.vocab.token_bytes(ids[start]).len() <= depth {
                set_bit(words, ids[start]);
                start += 1;
            }
            if start >= hi {
                continue;
            }

            let mut seen = [false; 256];
            let mut distinct = 0usize;
            for &id in &ids[start..hi] {
                if let Some(&byte) = self.vocab.token_bytes(id).get(depth)
                    && !seen[byte as usize]
                {
                    seen[byte as usize] = true;
                    distinct += 1;
                }
            }

            if hi - start <= 2 * distinct + 4 {
                // Too few tokens to share prefixes: decide them one by one.
                for &id in &ids[start..hi] {
                    let tail = self.vocab.token_bytes(id).get(depth..).unwrap_or(&[]);
                    if tpl.feed_remaining(tail) {
                        set_bit(words, id);
                    }
                }
                continue;
            }

            // Split the range by next byte (contiguous in sorted order) and
            // absorb each accepted byte once for the whole run.
            while start < hi {
                let bytes = self.vocab.token_bytes(ids[start]);
                let Some(&byte) = bytes.get(depth) else {
                    start += 1;
                    continue;
                };
                let mut end = start + 1;
                while end < hi && self.vocab.token_bytes(ids[end]).get(depth) == Some(&byte) {
                    end += 1;
                }
                if let Some(child) = tpl.feed(&[byte]) {
                    stack.push((child, start, end, depth + 1));
                }
                start = end;
            }
        }
    }

    /// The straightforward exact mask: for each non-special, non-empty token,
    /// clone the machine, feed all its bytes, and set the bit iff every byte
    /// is accepted. No fast paths; used to verify [`Masker::fill_mask`].
    #[doc(hidden)]
    pub fn fill_mask_reference(&self, words: &mut [u32]) {
        if words.len() != self.vocab.mask_words() {
            words.fill(0);
            return;
        }
        words.fill(0);
        for &id in self.vocab.non_special_ids() {
            let bytes = self.vocab.token_bytes(id);
            let mut machine = self.machine.clone();
            if bytes.iter().all(|&byte| machine.push(byte)) {
                set_bit(words, id);
            }
        }
    }

    /// Feeds one sampled token.
    ///
    /// # Errors
    /// Returns [`Rejected`] when the token is not in the current mask: a
    /// special token, an empty token, a token id outside the vocabulary, or a
    /// token whose bytes the automaton refuses. The machine state is left
    /// unchanged, so the caller can sample again.
    pub fn advance(&mut self, token: u32) -> Result<(), Rejected> {
        let bytes = self.vocab.token_bytes(token);
        if bytes.is_empty() || self.vocab.is_special(token) {
            return Err(Rejected { token });
        }
        let mut machine = self.machine.clone();
        if !bytes.iter().all(|&byte| machine.push(byte)) {
            return Err(Rejected { token });
        }
        self.machine = machine;
        Ok(())
    }

    /// `true` when a full JSON value has been produced and only trailing
    /// whitespace may still follow.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.machine.is_complete()
    }

    /// The grammar this request is constrained by, as handed to
    /// [`Masker::new`].
    #[must_use]
    pub fn grammar(&self) -> &Grammar {
        &self.grammar
    }

    /// Would `id` be allowed right now? Special and empty tokens are rejected
    /// by the vocabulary precomputations; every other token is verified byte
    /// by byte against a clone of the machine.
    fn token_allowed(&self, id: u32) -> bool {
        let bytes = self.vocab.token_bytes(id);
        if bytes.is_empty() || self.vocab.is_special(id) {
            return false;
        }
        let mut machine = self.machine.clone();
        bytes.iter().all(|&byte| machine.push(byte))
    }
}

fn get_bit(words: &[u32], id: u32) -> bool {
    words
        .get((id >> 5) as usize)
        .is_some_and(|word| word & (1u32 << (id & 31)) != 0)
}

fn set_bit(words: &mut [u32], id: u32) {
    let w = (id >> 5) as usize;
    if let Some(word) = words.get_mut(w) {
        *word |= 1u32 << (id & 31);
    }
}

#[cfg(test)]
mod reference_scan_tests {
    use super::{Grammar, Masker, VocabIndex};
    use crate::Format;
    use std::sync::Arc;

    /// A vocabulary that exercises every `fill_mask` shortcut: all 256 raw
    /// byte tokens, string-safe multi-byte tokens, tokens that contain
    /// `"`/`\`/control characters, tokens that end in the middle of a UTF-8
    /// sequence, whitespace-only tokens and special tokens.
    fn shortcut_exercising_tokenizer() -> (Vec<Vec<u8>>, Vec<bool>) {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let mut special: Vec<bool> = vec![false; tokens.len()];
        let plain: [&[u8]; 18] = [
            b"hello",
            b"world",
            b"the",
            b"true",
            b"false",
            b"null",
            b"abc def",
            b"ok!",
            "\u{00e9}".as_bytes(),         // 2-byte UTF-8, string-safe
            "\u{65e5}\u{672c}".as_bytes(), // 3-byte UTF-8, string-safe
            b"\"ok\"",                     // contains a closing quote
            b"\",",                        // closes a string and continues with a comma
            b"\":",                        // closes a key and opens the value
            b"a\\n",                       // contains a backslash
            b"tab\there",                  // contains a control character
            &[0xE2],                       // partial UTF-8 (needs a continuation byte)
            &[0x82, 0xAC],                 // a lone UTF-8 continuation run
            b"  ",                         // whitespace-only token
        ];
        for piece in plain {
            if !tokens.iter().any(|t| t.as_slice() == piece) {
                tokens.push(piece.to_vec());
                special.push(false);
            }
        }
        for piece in [&b"\n "[..], b"\t ", b" ,", b" ]"] {
            if !tokens.iter().any(|t| t.as_slice() == piece) {
                tokens.push(piece.to_vec());
                special.push(false);
            }
        }
        for piece in [&b"<|end|>"[..], b"<|content_text|>"] {
            tokens.push(piece.to_vec());
            special.push(true);
        }
        (tokens, special)
    }

    /// Id of the single-byte token for `byte` (the raw tokens are ids 0..=255).
    fn byte_token(byte: u8) -> u32 {
        u32::from(byte)
    }

    /// Walks `text` through a masker one byte token at a time and asserts at
    /// every step (including after the last byte) that `fill_mask` is
    /// bit-for-bit equal to `fill_mask_reference`, the straightforward
    /// per-token machine clone.
    fn assert_fill_mask_matches_reference(
        tokens: &[Vec<u8>],
        special: &[bool],
        format: Format<'_>,
        text: &[u8],
        context: &str,
    ) {
        let vocab = Arc::new(VocabIndex::build(tokens, special));
        let grammar = Arc::new(Grammar::compile(format).expect("grammar compiles"));
        let mut masker = Masker::new(vocab.clone(), grammar);
        let mut fast = vec![0u32; vocab.mask_words()];
        let mut reference = vec![0u32; vocab.mask_words()];
        for (step, &byte) in text.iter().enumerate() {
            masker.fill_mask(&mut fast);
            masker.fill_mask_reference(&mut reference);
            assert_eq!(
                fast, reference,
                "{context}: fill_mask diverged from fill_mask_reference before step {step} (byte {byte:?})"
            );
            masker.advance(byte_token(byte)).unwrap_or_else(|_| {
                panic!("{context}: byte {byte:?} at step {step} is not allowed")
            });
        }
        masker.fill_mask(&mut fast);
        masker.fill_mask_reference(&mut reference);
        assert_eq!(
            fast, reference,
            "{context}: fill_mask diverged from fill_mask_reference after the final byte"
        );
    }

    #[test]
    fn in_additional_properties_key_and_value_strings() {
        // `JsonObject` mode has `additionalProperties: true`, so the `ObjKeyStr`
        // state after `{` `"` hits the additional-properties key-string fast
        // path, and `"x y` hits the unrestricted string-body fast path. The
        // text also covers value starts, arrays, numbers, whitespace and a
        // nested object.
        let (tokens, special) = shortcut_exercising_tokenizer();
        assert_fill_mask_matches_reference(
            &tokens,
            &special,
            Format::JsonObject,
            br#"{"a": [1, 2.5, "x y"], "b": {"c": null, "d": true}}"#,
            "JsonObject member with key/value strings",
        );
    }

    #[test]
    fn for_a_strict_tool_schema() {
        // `additionalProperties: false` key matching, `enum` prefixes, integer
        // bounds and a bounded array: the general byte-by-byte path throughout.
        let (tokens, special) = shortcut_exercising_tokenizer();
        let schema = r#"{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":2000},"mode":{"enum":["read","write","append"]},"tags":{"type":"array","items":{"type":"string"},"maxItems":8}},"required":["path","mode"],"additionalProperties":false}"#;
        assert_fill_mask_matches_reference(
            &tokens,
            &special,
            Format::JsonSchema(schema),
            br#"{"path": "src/main.rs", "limit": 12, "mode": "re"#,
            "strict tool schema",
        );
    }

    #[test]
    fn for_bounded_and_union_strings() {
        // A length-bounded string disables the unrestricted string fast path;
        // a `oneOf` gives the machine several live branches; an enum string
        // prefix stays in an `EnumLit` state.
        let (tokens, special) = shortcut_exercising_tokenizer();
        assert_fill_mask_matches_reference(
            &tokens,
            &special,
            Format::JsonSchema(r#"{"type":"string","minLength":2,"maxLength":4}"#),
            b"\"ab",
            "minLength/maxLength string body",
        );
        assert_fill_mask_matches_reference(
            &tokens,
            &special,
            Format::JsonSchema(r#"{"oneOf":[{"type":"boolean"},{"type":"null"}]}"#),
            b"tru",
            "oneOf union",
        );
        assert_fill_mask_matches_reference(
            &tokens,
            &special,
            Format::JsonSchema(r#"{"enum":["read","write","append"]}"#),
            b"\"rea",
            "enum string prefix",
        );
        assert_fill_mask_matches_reference(
            &tokens,
            &special,
            Format::JsonSchema(r#"{"type":"array","items":{"type":"integer"},"maxItems":3}"#),
            b"[1,-2,",
            "bounded integer array",
        );
    }

    #[test]
    fn with_incomplete_utf8_tokens() {
        // The tokenizer has partial UTF-8 tokens (0xE2 alone, a lone
        // continuation run), so the string fast path cannot copy the
        // string-safe mask blindly: it must byte-check every non-safe
        // candidate. Compare it to the reference inside both a value string and
        // an additional-properties key.
        let (tokens, special) = shortcut_exercising_tokenizer();
        assert_fill_mask_matches_reference(
            &tokens,
            &special,
            Format::JsonObject,
            b"{\"\xE2\x82\xAC",
            "additional-properties key with partial UTF-8",
        );
        assert_fill_mask_matches_reference(
            &tokens,
            &special,
            Format::JsonObject,
            b"{\"k\": \"\xE2\x82\xAC",
            "value string with partial UTF-8",
        );
    }
}
