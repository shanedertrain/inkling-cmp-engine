//! Precomputed per-tokenizer byte index, built once per tokenizer and shared
//! across requests (`Arc<VocabIndex>`). Immutable, `Send + Sync`.
//!
//! Adapted from `atlas-ingine` `native/src/text/json_fsm.cpp` (Apache-2.0,
//! Copyright 2026 satellitedown); see NOTICE.
//!
//! Buckets tokens by first byte, and precomputes a whitespace-only-token mask
//! and a string-safe-token mask so that per-step mask computation does not
//! re-check every token byte by byte.

/// A token whose bytes are all JSON whitespace (space, tab, LF, CR).
fn is_json_ws(c: u8) -> bool {
    c == b' ' || c == b'\t' || c == b'\n' || c == b'\r'
}

/// Full UTF-8 validation plus the string-body rules of the reference: no
/// control characters, no `"`, no `\`. Mirrors
/// `is_complete_string_safe_utf8` in `reference/atlas/json_fsm.cpp`.
fn is_complete_string_safe_utf8(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let mut rem: u8 = 0;
    let mut min_next: u8 = 0x80;
    let mut max_next: u8 = 0xBF;
    for &u in bytes {
        if rem > 0 {
            if u < min_next || u > max_next {
                return false;
            }
            rem -= 1;
            min_next = 0x80;
            max_next = 0xBF;
            continue;
        }
        if u < 0x20 || u == b'"' || u == b'\\' {
            return false;
        }
        if u < 0x80 {
            continue;
        }
        if (0xC2..=0xDF).contains(&u) {
            rem = 1;
            min_next = 0x80;
            max_next = 0xBF;
        } else if u == 0xE0 {
            rem = 2;
            min_next = 0xA0;
            max_next = 0xBF;
        } else if (0xE1..=0xEC).contains(&u) || (0xEE..=0xEF).contains(&u) {
            rem = 2;
            min_next = 0x80;
            max_next = 0xBF;
        } else if u == 0xED {
            rem = 2;
            min_next = 0x80;
            max_next = 0x9F;
        } else if u == 0xF0 {
            rem = 3;
            min_next = 0x90;
            max_next = 0xBF;
        } else if (0xF1..=0xF3).contains(&u) {
            rem = 3;
            min_next = 0x80;
            max_next = 0xBF;
        } else if u == 0xF4 {
            rem = 3;
            min_next = 0x80;
            max_next = 0x8F;
        } else {
            return false;
        }
    }
    rem == 0
}

/// Builds cumulative plain-candidate masks: row `k` = the union of every
/// plain candidate whose minimum accepted budget is `<= k` (row 0 is empty).
/// The minimum accepted budget is a pure function of the token bytes (see
/// [`crate::machine::plain_candidate_min_budget`]); candidates whose bytes can
/// never be accepted get no row entry.
fn build_plain_mask_cumulative(
    plain_candidates: &[u32],
    tokens: &[Vec<u8>],
    mask_words: usize,
) -> (Vec<Vec<u32>>, usize) {
    build_budget_rows(
        plain_candidates,
        tokens,
        mask_words,
        crate::machine::plain_candidate_min_budget,
    )
}

/// Row `k` = every candidate whose minimum accepted budget, by `min_budget`
/// (a pure function of the token bytes), is `<= k`. Candidates it refuses
/// get no row entry.
fn build_budget_rows(
    candidates: &[u32],
    tokens: &[Vec<u8>],
    mask_words: usize,
    min_budget: fn(&[u8]) -> Option<usize>,
) -> (Vec<Vec<u32>>, usize) {
    let mut plain_min_budget: Vec<(u32, usize)> = Vec::new();
    for &id in candidates {
        if let Some(min_budget) = min_budget(tokens.get(id as usize).map_or(&[][..], Vec::as_slice))
        {
            plain_min_budget.push((id, min_budget));
        }
    }
    plain_min_budget.sort_unstable_by_key(|&(_, b)| b);
    let max_plain_min_budget = plain_min_budget.last().map_or(0, |&(_, b)| b);
    let mut running: Vec<u32> = vec![0u32; mask_words];
    let mut next = 0usize;
    while next < plain_min_budget.len() && plain_min_budget[next].1 == 0 {
        set_bit(&mut running, plain_min_budget[next].0);
        next += 1;
    }
    let mut plain_mask_cumulative: Vec<Vec<u32>> = vec![running.clone()];
    for budget in 1..=max_plain_min_budget {
        while next < plain_min_budget.len() && plain_min_budget[next].1 <= budget {
            set_bit(&mut running, plain_min_budget[next].0);
            next += 1;
        }
        plain_mask_cumulative.push(running.clone());
    }
    (plain_mask_cumulative, max_plain_min_budget)
}

/// Classifies one token: buckets it by first/second byte, sets the ws and
/// string-safe masks, and tracks the plain-candidate rows.
fn classify_tokens(
    index: &mut VocabIndex,
    tokens: &[Vec<u8>],
    special: &[bool],
    mask_words: usize,
    safe_masks_per_codepoint: &mut Vec<Vec<u32>>,
) {
    for (id, bytes) in tokens.iter().enumerate() {
        // Only ids that fit in `u32` can be addressed by the public API
        // and set in a 32-bit-word mask. Higher ids stay visible in
        // `vocab_size()` but are not bucketed, never silently aliased onto
        // `u32::MAX`.
        let Ok(id_u32) = u32::try_from(id) else {
            continue;
        };
        if special.get(id).copied().unwrap_or(false) || bytes.is_empty() {
            continue;
        }

        index.by_first_byte[bytes[0] as usize].push(id_u32);
        index.non_special_ids.push(id_u32);
        let first = bytes[0];
        if bytes.len() == 1 {
            index.single_byte_ids[first as usize].push(id_u32);
        } else {
            let second = bytes[1];
            let second_set = &mut index.second_bytes[first as usize];
            if !second_set.contains(&second) {
                second_set.push(second);
                second_set.sort_unstable();
            }
            if bytes.len() == 2 {
                index
                    .two_byte_ids
                    .entry((first, second))
                    .or_default()
                    .push(id_u32);
            } else {
                index
                    .by_first_second
                    .entry((first, second))
                    .or_default()
                    .push(id_u32);
            }
        }

        if bytes.iter().all(|&c| is_json_ws(c)) {
            set_bit(&mut index.ws_mask, id_u32);
        }
        if is_complete_string_safe_utf8(bytes) {
            set_bit(&mut index.string_safe_mask, id_u32);
            if let Ok(s) = std::str::from_utf8(bytes) {
                let cp = crate::schema::utf8_codepoint_length(s);
                index.max_string_safe_codepoints = index.max_string_safe_codepoints.max(cp);
                while safe_masks_per_codepoint.len() <= cp {
                    safe_masks_per_codepoint.push(vec![0u32; mask_words]);
                }
                set_bit(&mut safe_masks_per_codepoint[cp], id_u32);
            }
        } else if bytes.contains(&b'"') {
            index.string_quote_candidates.push(id_u32);
        } else {
            index.string_plain_candidates.push(id_u32);
        }
    }
}

/// Immutable per-tokenizer index: bucketed tokens, whitespace-only mask,
/// string-safe mask, and the special-token set. Built once; cheap to clone
/// (shared via `Arc`).
///
/// Memory bound (`vocab_size` tokens): the index stores each token once as a
/// byte vector plus 32-bit ids in the bucket rows and `non_special_ids`
/// (about 100 bytes per token plus the token bytes), plus `mask_words * 4`
/// bytes for each of the masks and per-budget cumulative rows (one
/// `mask_words * 4`-byte row per code point, at most the max safe codepoint
/// count). For the exact 200,058-token vocabulary the built index is on the
/// order of 10 MB; `build` runs in tens of milliseconds on that file (~55 ms
/// today).
#[derive(Debug, Clone)]
pub struct VocabIndex {
    tokens: Vec<Vec<u8>>,
    special: Vec<bool>,
    /// `by_first_byte[b]` = ids of non-special, non-empty tokens whose first
    /// byte is `b` (in id order).
    by_first_byte: [Vec<u32>; 256],
    /// Whitespace-only token bit mask, `(vocab_size + 31) / 32` words.
    ws_mask: Vec<u32>,
    /// String-safe token bit mask, `(vocab_size + 31) / 32` words.
    string_safe_mask: Vec<u32>,
    /// Non-special, non-empty tokens that are not complete string-safe UTF-8
    /// and contain no `"` byte: accepting one of these in the unrestricted
    /// string-body fast path is a pure function of the token bytes (given the
    /// fast-path invariants), so a static mask for them can be reused.
    string_plain_candidates: Vec<u32>,
    /// Non-special, non-empty tokens that are not complete string-safe UTF-8
    /// and contain a `"` byte (a closing quote): accepting one of these
    /// depends on the machine state (a duplicate-key check, a minLength
    /// check), so they are checked individually per step.
    string_quote_candidates: Vec<u32>,
    /// Every non-special, non-empty token id (in id order); the reference
    /// per-token check iterates exactly this list.
    non_special_ids: Vec<u32>,
    /// Length-1 token ids per first byte (only first bytes with such tokens).
    single_byte_ids: [Vec<u32>; 256],
    /// Distinct sorted second bytes per first byte (tokens with >= 2 bytes).
    second_bytes: [Vec<u8>; 256],
    /// Ids of length-2 tokens with a given (first byte, second byte), in id
    /// order.
    two_byte_ids: std::collections::HashMap<(u8, u8), Vec<u32>>,
    /// Ids of tokens with >= 3 bytes for a given (first byte, second byte),
    /// sorted lexicographically by the token bytes (so a prefix walk visits
    /// every shared prefix group contiguously, shortest tokens first).
    by_first_second: std::collections::HashMap<(u8, u8), Vec<u32>>,
    /// Largest code-point count across all string-safe tokens (0 when there
    /// are none). The bounded-string fast path relies on this: a remaining
    /// length budget >= this value means every string-safe token fits.
    max_string_safe_codepoints: usize,
    /// Cumulative masks of string-safe tokens grouped by code-point count:
    /// row `k` holds the bits of every string-safe token with at most `k`
    /// codepoints. Row 0 is empty. The bounded-string fast path copies row
    /// `min(remaining_budget, max_string_safe_codepoints)` so every safe
    /// token that fits stays allowed.
    safe_mask_cumulative: Vec<Vec<u32>>,
    /// Cumulative masks of quote-free, non-safe string candidates (plain
    /// candidates) grouped by minimum remaining budget needed to accept them
    /// (see [`crate::machine::plain_candidate_min_budget`]). Row `k` holds
    /// the bits of every plain candidate accepted with a remaining budget >=
    /// `k`. Row 0 is empty. The bounded-string fast path copies row
    /// `min(remaining_budget, max_plain_min_budget)`.
    plain_mask_cumulative: Vec<Vec<u32>>,
    /// Largest minimum-budget across all plain candidates (0 when there are
    /// none) — the last row index of `plain_mask_cumulative`.
    max_plain_min_budget: usize,
    /// The same rows for a token read right after a backslash in a string
    /// (see [`crate::machine::escape_candidate_min_budget`]): tokens whose
    /// first byte is an escaped character and which hold no later quote.
    escape_mask_cumulative: Vec<Vec<u32>>,
    /// Tokens that start with an escaped character and hold a later quote:
    /// they can close the string, so they are byte-checked per step.
    escape_quote_candidates: Vec<u32>,
}

impl VocabIndex {
    /// Builds the index from `tokens[id]` (the raw bytes token `id` decodes to)
    /// and `special[id]` (`true` for control tokens, which are never allowed
    /// inside JSON). Mismatched lengths are tolerated by treating missing
    /// entries as `false` / absent — special-ness never widens the allowed
    /// set, and empty byte slices are skipped entirely (no bucket, no masks).
    #[must_use]
    pub fn build(tokens: &[Vec<u8>], special: &[bool]) -> VocabIndex {
        let vocab_size = tokens.len();
        let mask_words = vocab_size.div_ceil(32);
        let mut index = VocabIndex {
            tokens: tokens.to_vec(),
            special: Vec::with_capacity(vocab_size),
            by_first_byte: std::array::from_fn(|_| Vec::new()),
            ws_mask: vec![0u32; mask_words],
            string_safe_mask: vec![0u32; mask_words],
            string_plain_candidates: Vec::new(),
            string_quote_candidates: Vec::new(),
            non_special_ids: Vec::new(),
            single_byte_ids: std::array::from_fn(|_| Vec::new()),
            second_bytes: std::array::from_fn(|_| Vec::new()),
            two_byte_ids: std::collections::HashMap::new(),
            by_first_second: std::collections::HashMap::new(),
            max_string_safe_codepoints: 0,
            safe_mask_cumulative: Vec::new(),
            plain_mask_cumulative: Vec::new(),
            max_plain_min_budget: 0,
            escape_mask_cumulative: Vec::new(),
            escape_quote_candidates: Vec::new(),
        };
        index
            .special
            .extend((0..vocab_size).map(|id| special.get(id).copied().unwrap_or(false)));

        let mut safe_masks_per_codepoint: Vec<Vec<u32>> = Vec::new();
        classify_tokens(
            &mut index,
            tokens,
            special,
            mask_words,
            &mut safe_masks_per_codepoint,
        );

        // Build the cumulative safe-mask rows (row k = union of tokens with
        // at most k codepoints).
        let max_cp = index.max_string_safe_codepoints;
        // Build the plain-candidate cumulative masks: row `k` = union of the
        // plain candidates at most k-codepoint-budget-budgets away (see
        // `build_plain_mask_cumulative`).
        let (plain_mask_cumulative, max_plain_min_budget) =
            build_plain_mask_cumulative(&index.string_plain_candidates, &index.tokens, mask_words);
        index.max_plain_min_budget = max_plain_min_budget;
        index.plain_mask_cumulative = plain_mask_cumulative;
        let mut escape_candidates = Vec::new();
        for &first in b"\"\\/bfnrtu" {
            for id in index.bucket(first).to_vec() {
                let bytes = index.tokens.get(id as usize).map_or(&[][..], Vec::as_slice);
                if bytes.iter().skip(1).any(|&b| b == b'"') {
                    index.escape_quote_candidates.push(id);
                } else {
                    escape_candidates.push(id);
                }
            }
        }
        index.escape_mask_cumulative = build_budget_rows(
            &escape_candidates,
            &index.tokens,
            mask_words,
            crate::machine::escape_candidate_min_budget,
        )
        .0;
        let mut cumulative: Vec<Vec<u32>> = vec![vec![0u32; mask_words]];
        for cp in 1..=max_cp {
            let mut row = cumulative[cp - 1].clone();
            for (dst, src) in row.iter_mut().zip(safe_masks_per_codepoint[cp].iter()) {
                *dst |= *src;
            }
            cumulative.push(row);
        }
        index.safe_mask_cumulative = cumulative;

        // Sort every >= 3-byte group lexicographically by the token bytes so
        // the mask step can walk the group as a prefix trie: tokens equal to a
        // prefix come first, then longer tokens grouped by their next byte.
        let token_bytes = &index.tokens;
        for ids in index.by_first_second.values_mut() {
            ids.sort_unstable_by(|a, b| {
                let left = token_bytes.get(*a as usize).map_or(&[][..], Vec::as_slice);
                let right = token_bytes.get(*b as usize).map_or(&[][..], Vec::as_slice);
                left.cmp(right).then(a.cmp(b))
            });
        }
        index
    }

    /// Number of tokens covered by this index.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Number of 32-bit words needed to hold `vocab_size()` bits.
    #[must_use]
    pub fn mask_words(&self) -> usize {
        self.vocab_size().div_ceil(32)
    }

    /// The raw bytes token `id` decodes to. Out-of-range ids yield an empty
    /// slice — never a panic.
    #[must_use]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.tokens.get(id as usize).map_or(&[], Vec::as_slice)
    }

    /// Whether token `id` is a special control token. Out-of-range ids are not
    /// special (they are never allowed by the mask, like any invalid id).
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    /// Ids of non-special, non-empty tokens whose first byte is `first_byte`.
    #[must_use]
    pub fn bucket(&self, first_byte: u8) -> &[u32] {
        &self.by_first_byte[first_byte as usize]
    }

    /// Whitespace-only token bit mask (one word per 32 tokens).
    #[must_use]
    pub fn ws_mask(&self) -> &[u32] {
        &self.ws_mask
    }

    /// String-safe token bit mask (one word per 32 tokens).
    #[must_use]
    pub fn string_safe_mask(&self) -> &[u32] {
        &self.string_safe_mask
    }

    /// Quote-containing non-safe candidate ids: acceptance depends on the
    /// machine state, so the string-body fast path byte-checks these per step.
    #[must_use]
    pub(crate) fn string_quote_candidates(&self) -> &[u32] {
        &self.string_quote_candidates
    }

    /// Cumulative mask of string-safe tokens with at most `budget`
    /// codepoints (row 0 is empty).
    #[must_use]
    pub(crate) fn safe_mask_cumulative(&self, budget: usize) -> &[u32] {
        let max = self.max_string_safe_codepoints;
        let row = budget.min(max);
        self.safe_mask_cumulative
            .get(row)
            .map_or(&[][..], Vec::as_slice)
    }

    /// Largest code-point count across all string-safe tokens (0 when
    /// there are none).
    #[must_use]
    pub(crate) fn max_string_safe_codepoints(&self) -> usize {
        self.max_string_safe_codepoints
    }

    /// Cumulative mask of quote-free, non-safe candidates with minimum
    /// accepted budget <= `budget` (row 0 is empty).
    #[must_use]
    pub(crate) fn plain_mask_cumulative(&self, budget: usize) -> &[u32] {
        let max = self.max_plain_min_budget;
        let row = budget.min(max);
        self.plain_mask_cumulative
            .get(row)
            .map_or(&[][..], Vec::as_slice)
    }

    /// Largest minimum-budget across all plain candidates (0 when there are
    /// none).
    #[must_use]
    pub(crate) fn max_plain_min_budget(&self) -> usize {
        self.max_plain_min_budget
    }

    /// Mask of the tokens accepted right after a backslash in a string with
    /// `budget` codepoints left, those that hold a later quote excepted.
    #[must_use]
    pub(crate) fn escape_mask_cumulative(&self, budget: usize) -> &[u32] {
        let rows = &self.escape_mask_cumulative;
        rows.get(budget.min(rows.len().saturating_sub(1)))
            .map_or(&[][..], Vec::as_slice)
    }

    /// Tokens that start with an escaped character and hold a later quote.
    #[must_use]
    pub(crate) fn escape_quote_candidates(&self) -> &[u32] {
        &self.escape_quote_candidates
    }

    /// Every non-special, non-empty token id in id order. Iteration is the
    /// reference per-token check.
    #[must_use]
    pub fn non_special_ids(&self) -> &[u32] {
        &self.non_special_ids
    }

    /// Length-1 token ids in the given first-byte bucket.
    #[must_use]
    pub fn single_byte_ids(&self, first_byte: u8) -> &[u32] {
        &self.single_byte_ids[first_byte as usize]
    }

    /// Sorted distinct second bytes across the given first-byte bucket.
    #[must_use]
    pub fn bucket_second_bytes(&self, first_byte: u8) -> &[u8] {
        &self.second_bytes[first_byte as usize]
    }

    /// Ids of length-2 tokens with the given (first byte, second byte), in id
    /// order.
    #[must_use]
    pub(crate) fn two_byte_ids(&self, first_byte: u8, second_byte: u8) -> &[u32] {
        self.two_byte_ids
            .get(&(first_byte, second_byte))
            .map_or(&[], Vec::as_slice)
    }

    /// Ids of tokens with at least three bytes and the given (first byte,
    /// second byte), sorted lexicographically by the token bytes (shortest
    /// first within each prefix chain). This is the prefix-trie order the mask
    /// step walks; empty when the group has no such token.
    #[must_use]
    pub(crate) fn bucket_by_second(&self, first_byte: u8, second_byte: u8) -> &[u32] {
        self.by_first_second
            .get(&(first_byte, second_byte))
            .map_or(&[], Vec::as_slice)
    }
}

fn set_bit(words: &mut [u32], id: u32) {
    let w = (id >> 5) as usize;
    if w < words.len() {
        words[w] |= 1u32 << (id & 31);
    }
}
