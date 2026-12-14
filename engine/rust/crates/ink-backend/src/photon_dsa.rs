//! PHOTON-DSA v2: domain-agnostic structural turn partitioner and relevance-gated submodular
//! greedy weighted set cover for selective exact-resolution prefill and eviction pinning.
//!
//! Adapted in clean-room Rust from `catonooka/nefon` v0.2.5 (MIT license) / Strata PR #9651,
//! tuned for Inkling-2-Mini's native special-token chat delimiters (`200_000 = <|message_user|>`,
//! `200_001 = <|message_model|>`, `200_002 = <|message_system|>`, `200_003 = <|message_tool|>`,
//! special range `>= 199_998`) with automatic fallback to generic `<delim><role>` templates and
//! fixed-block partitioning for unstructured single-document prompts.

use std::collections::HashMap;
use std::sync::Arc;

/// Token width of one DSA selection tile (matches `nefon` v0.2.5 and aligns closely with NSA's
/// `128 / 3 ~= 42.7`-token prefill query tile).
pub const TILE_TOKENS: usize = 48;

/// Lowest special/control token ID in Inkling-2-Mini (`199_998 = <|unused|>`).
pub const INKLING_SPECIAL_MIN: i32 = 199_998;
/// Inkling-2-Mini user turn delimiter (`<|message_user|>`).
pub const INKLING_MSG_USER: i32 = 200_000;
/// Inkling-2-Mini model turn delimiter (`<|message_model|>`).
pub const INKLING_MSG_MODEL: i32 = 200_001;
/// Inkling-2-Mini system turn delimiter (`<|message_system|>`).
pub const INKLING_MSG_SYSTEM: i32 = 200_002;
/// Inkling-2-Mini tool response delimiter (`<|message_tool|>`).
pub const INKLING_MSG_TOOL: i32 = 200_003;

/// Default minimum fresh (uncached) tokens before DSA selective prefill activates.
pub const DEFAULT_MIN_PROMPT_TOKENS: usize = 8192;
/// Default leading tokens kept at full exact 3-branch NSA resolution (system prompt + tool schemas).
pub const DEFAULT_FRONT_EXACT: usize = 4096;
/// Default trailing tokens kept at full exact 3-branch NSA resolution (active user query + recent context).
pub const DEFAULT_MIN_TAIL: usize = 4096;
/// Default middle exact-tile budget (`48 * 48 = 2,304` tokens upgraded to full 3-branch NSA).
pub const DEFAULT_BUDGET_TILES: usize = 48;
/// Default maximum segment length in 48-token tiles before splitting (`42 * 48 = 2,016` tokens).
pub const DEFAULT_MAX_SEG_TILES: usize = 42;
/// Default submodular coverage decay factor after a segment is chosen.
pub const DEFAULT_GAMMA_DECAY: f32 = 0.30;
/// Default Tail-of-Query Recency Salience multiplier on the closing 128 query tokens.
pub const DEFAULT_INTENT_BOOST: f32 = 6.0;

/// Configuration for PHOTON-DSA v2 selective exact-tile prefill on `--nsa-paged-kv`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotonDsaConfig {
    /// Minimum fresh (uncached) tokens required to trigger DSA selective prefill (`default: 8192`).
    pub min_prompt_tokens: usize,
    /// Leading prompt tokens always kept at exact 3-branch resolution (`default: 4096`).
    pub front_exact: usize,
    /// Trailing prompt tokens always kept at exact 3-branch resolution (`default: 4096`).
    pub min_tail: usize,
    /// Maximum compressed-middle `48`-token tiles upgraded to exact 3-branch resolution (`default: 48`).
    pub budget_tiles: usize,
    /// Structural segments longer than this many `48`-token tiles are split (`default: 42`).
    pub max_seg_tiles: usize,
    /// Coverage discount applied to query features after a covering segment is selected (`default: 0.30`).
    pub gamma_decay: f32,
    /// Recency salience multiplier on the closing 128 tokens of the active query (`default: 6.0`).
    pub intent_boost: f32,
    /// Minimum token ID treated as a special/control token (`default: 199_998` for Inkling-2-Mini).
    pub special_id_min: i32,
}

impl Default for PhotonDsaConfig {
    fn default() -> Self {
        Self {
            min_prompt_tokens: DEFAULT_MIN_PROMPT_TOKENS,
            front_exact: DEFAULT_FRONT_EXACT,
            min_tail: DEFAULT_MIN_TAIL,
            budget_tiles: DEFAULT_BUDGET_TILES,
            max_seg_tiles: DEFAULT_MAX_SEG_TILES,
            gamma_decay: DEFAULT_GAMMA_DECAY,
            intent_boost: DEFAULT_INTENT_BOOST,
            special_id_min: INKLING_SPECIAL_MIN,
        }
    }
}

/// A contiguous run of `48`-token tiles `[t_lo, t_hi)` relative to `comp_start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// Inclusive start tile index.
    pub t_lo: usize,
    /// Exclusive end tile index.
    pub t_hi: usize,
}

/// Detected turn boundary grammar inside the compressed prompt prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnBoundary {
    /// Inkling-2-Mini single-token initiating role (`<|message_user|>` = `200_000`).
    SingleToken(i32),
    /// Generic two-token `<delim><role>` turn initiator (e.g., `<|im_start|>user`).
    DelimRole { delim: i32, role: Option<i32> },
    /// Unstructured document (no repeating chat delimiters).
    Unstructured,
}

/// Partitions `tokens[comp_start .. comp_start + n_pre]` into structural turn segments (or fixed
/// `~24`-tile blocks for unstructured documents), returning the segments and detected boundary rule.
fn build_segments_inner(
    tokens: &[i32],
    comp_start: usize,
    n_pre: usize,
    max_seg_tiles: usize,
    special_id_min: i32,
) -> (Vec<Segment>, TurnBoundary) {
    let n_tiles = n_pre / TILE_TOKENS;
    if n_tiles == 0 || comp_start + n_pre > tokens.len() {
        return (Vec::new(), TurnBoundary::Unstructured);
    }
    let slice = &tokens[comp_start..comp_start + n_pre];
    let max_cuts = (n_pre / 32).max(3);

    // 1a. Fast path for Inkling-2-Mini native single-token role boundaries (`<|message_user|>`).
    let mut raw_cuts: Vec<usize> = Vec::new();
    let mut boundary = TurnBoundary::Unstructured;

    let user_positions: Vec<usize> = slice
        .iter()
        .enumerate()
        .filter_map(|(i, &tok)| (tok == INKLING_MSG_USER).then_some(i))
        .collect();
    if user_positions.len() >= 3 && user_positions.len() <= max_cuts {
        raw_cuts = user_positions;
        boundary = TurnBoundary::SingleToken(INKLING_MSG_USER);
    } else {
        // 1b. Generic high-ID `<delim><role>` detector (for non-Inkling chat templates / unit tests).
        let mut spec_cnt: HashMap<i32, usize> = HashMap::with_capacity(32);
        let mut spec_next: HashMap<i32, HashMap<i32, usize>> = HashMap::with_capacity(32);
        for w in slice.windows(2) {
            if w[0] >= special_id_min {
                *spec_cnt.entry(w[0]).or_insert(0) += 1;
                *spec_next.entry(w[0]).or_default().entry(w[1]).or_insert(0) += 1;
            }
        }
        let mut best_delim: Option<i32> = None;
        let mut best_cnt = 0usize;
        for (&tok, &cnt) in &spec_cnt {
            let n_roles = spec_next.get(&tok).map_or(0, HashMap::len);
            if cnt >= 6 && cnt <= max_cuts && n_roles >= 2 && cnt > best_cnt {
                best_delim = Some(tok);
                best_cnt = cnt;
            }
        }
        if let Some(delim) = best_delim {
            let mut role_cnt: HashMap<i32, usize> = HashMap::new();
            let mut role_first: HashMap<i32, usize> = HashMap::new();
            let mut marks: Vec<(usize, i32)> = Vec::with_capacity(best_cnt);
            for i in 0..n_pre.saturating_sub(1) {
                if slice[i] == delim {
                    let is_special_submsg = (i + 2 < n_pre && slice[i + 2] >= special_id_min)
                        || (i + 3 < n_pre && slice[i + 3] >= special_id_min);
                    if is_special_submsg {
                        continue;
                    }
                    let role = slice[i + 1];
                    marks.push((i, role));
                    *role_cnt.entry(role).or_insert(0) += 1;
                    role_first.entry(role).or_insert(i);
                }
            }
            let mut init_role: Option<i32> = None;
            let mut best_rc = usize::MAX;
            let mut best_first = usize::MAX;
            for (&role, &cnt) in &role_cnt {
                if cnt >= 4 {
                    let rf = role_first[&role];
                    if cnt < best_rc || (cnt == best_rc && rf < best_first) {
                        best_rc = cnt;
                        best_first = rf;
                        init_role = Some(role);
                    }
                }
            }
            match init_role {
                Some(r) => {
                    for &(pos, role) in &marks {
                        if role == r {
                            raw_cuts.push(pos);
                        }
                    }
                }
                None => {
                    for &(pos, _) in &marks {
                        raw_cuts.push(pos);
                    }
                }
            }
            boundary = TurnBoundary::DelimRole { delim, role: init_role };
        }
    }

    // 2. Convert token cuts to tile cuts.
    let mut tile_cuts = vec![0usize];
    if raw_cuts.len() >= 3 {
        for c in raw_cuts {
            let tc = (c / TILE_TOKENS).min(n_tiles);
            if tc > *tile_cuts.last().expect("non-empty") {
                tile_cuts.push(tc);
            }
        }
    } else {
        // Fallback for unstructured single-document prompts: ~24-tile (1,152-token) blocks.
        let step = 24usize.min(max_seg_tiles).max(1);
        let mut tc = step;
        while tc < n_tiles {
            tile_cuts.push(tc);
            tc += step;
        }
    }
    if *tile_cuts.last().expect("non-empty") < n_tiles {
        tile_cuts.push(n_tiles);
    }

    // 3. Split overly long segments (> max_seg_tiles) and merge tiny fragments (< 4 tiles).
    let split_tok = match boundary {
        TurnBoundary::SingleToken(t) => Some(t),
        TurnBoundary::DelimRole { delim, .. } => Some(delim),
        TurnBoundary::Unstructured => None,
    };
    let mut segs: Vec<Segment> = Vec::new();
    for pair in tile_cuts.windows(2) {
        let mut a = pair[0];
        let b = pair[1];
        if b <= a {
            continue;
        }
        if b - a < 4
            && let Some(last) = segs.last_mut()
            && b - last.t_lo <= max_seg_tiles
        {
            last.t_hi = b;
            continue;
        }
        while b - a > max_seg_tiles {
            let mut mid = a + max_seg_tiles;
            if let Some(dtok) = split_tok {
                let p_hi = ((a + max_seg_tiles) * TILE_TOKENS).min(n_pre.saturating_sub(1));
                let p_lo = (a + max_seg_tiles / 2) * TILE_TOKENS;
                for p in (p_lo..=p_hi).rev() {
                    if slice[p] == dtok {
                        let st = p / TILE_TOKENS;
                        if st > a + 4 && st < b {
                            mid = st;
                            break;
                        }
                    }
                }
            }
            segs.push(Segment { t_lo: a, t_hi: mid });
            a = mid;
        }
        if b > a {
            if b - a < 4
                && let Some(last) = segs.last_mut()
                && b - last.t_lo <= max_seg_tiles
            {
                last.t_hi = b;
            } else {
                segs.push(Segment { t_lo: a, t_hi: b });
            }
        }
    }
    (segs, boundary)
}

/// Public wrapper to inspect structural segments for `tokens[comp_start .. comp_start + n_pre]`.
#[must_use]
pub fn build_segments(tokens: &[i32], comp_start: usize, n_pre: usize, cfg: &PhotonDsaConfig) -> Vec<Segment> {
    build_segments_inner(tokens, comp_start, n_pre, cfg.max_seg_tiles.max(8), cfg.special_id_min).0
}

#[inline]
fn pack_bigram(a: i32, b: i32) -> u64 {
    (u64::from(a.cast_unsigned()) << 32) | u64::from(b.cast_unsigned())
}

/// Selects up to `cfg.budget_tiles` `48`-token tile indices (relative to `comp_start`) inside
/// `tokens[comp_start .. comp_start + n_pre]` that best cover `query_tokens` via IDF^2 unigram +
/// bigram scoring, Tail-of-Query Recency Salience, phrase coherence, and submodular greedy weighted
/// set cover. Returns sorted unique tile indices.
#[must_use]
pub fn select_tiles(
    tokens: &[i32],
    comp_start: usize,
    n_pre: usize,
    query_tokens: &[i32],
    cfg: &PhotonDsaConfig,
) -> Vec<usize> {
    let n_tiles = n_pre / TILE_TOKENS;
    if n_tiles == 0 || query_tokens.is_empty() || cfg.budget_tiles == 0 || comp_start + n_pre > tokens.len() {
        return Vec::new();
    }

    let max_seg_tiles = cfg.max_seg_tiles.max(8);
    let (segs, boundary) = build_segments_inner(tokens, comp_start, n_pre, max_seg_tiles, cfg.special_id_min);
    let n_segs = segs.len();
    if n_segs == 0 {
        return Vec::new();
    }

    // 1. Isolate the active turn's query: snap start to the last initiating turn boundary so a
    // preceding assistant message never dilutes the active query weights.
    let q_len = query_tokens.len();
    let mut q_start = q_len.saturating_sub(1536);
    const MIN_TURN_TOKS: usize = 64;
    match boundary {
        TurnBoundary::SingleToken(init_tok) => {
            for i in (q_start..q_len.saturating_sub(1)).rev() {
                if query_tokens[i] == init_tok && q_len - i >= MIN_TURN_TOKS {
                    q_start = i;
                    break;
                }
            }
        }
        TurnBoundary::DelimRole {
            delim,
            role: Some(role),
        } => {
            for i in (q_start..q_len.saturating_sub(3)).rev() {
                if query_tokens[i] == delim && query_tokens[i + 1] == role {
                    let is_spec_sub =
                        query_tokens[i + 2] >= cfg.special_id_min || query_tokens[i + 3] >= cfg.special_id_min;
                    if !is_spec_sub && q_len - i >= MIN_TURN_TOKS {
                        q_start = i;
                        break;
                    }
                }
            }
        }
        TurnBoundary::DelimRole { role: None, .. } | TurnBoundary::Unstructured => {
            // Even in unstructured documents, if the tail carries a final Inkling user marker, snap to it.
            for i in (q_start..q_len.saturating_sub(1)).rev() {
                if query_tokens[i] == INKLING_MSG_USER && q_len - i >= MIN_TURN_TOKS {
                    q_start = i;
                    break;
                }
            }
        }
    }

    let q_slice = &query_tokens[q_start..];
    let q_win = q_slice.len();
    let tail_sal_start = q_win.saturating_sub(128);

    // Build query unigram & bigram feature tables with Tail-of-Query Recency Salience flags.
    let mut u_idx: HashMap<i32, usize> = HashMap::with_capacity(q_win * 2);
    let mut b_idx: HashMap<u64, usize> = HashMap::with_capacity(q_win * 2);
    let mut u_in_intent: Vec<bool> = Vec::with_capacity(q_win);
    let mut b_in_intent: Vec<bool> = Vec::with_capacity(q_win);

    for (i, &tok) in q_slice.iter().enumerate() {
        let in_sal = i >= tail_sal_start;
        match u_idx.get(&tok) {
            Some(&id) => {
                if in_sal {
                    u_in_intent[id] = true;
                }
            }
            None => {
                let id = u_in_intent.len();
                u_idx.insert(tok, id);
                u_in_intent.push(in_sal);
            }
        }
        if i + 1 < q_win {
            let bk = pack_bigram(tok, q_slice[i + 1]);
            match b_idx.get(&bk) {
                Some(&id) => {
                    if in_sal {
                        b_in_intent[id] = true;
                    }
                }
                None => {
                    let id = b_in_intent.len();
                    b_idx.insert(bk, id);
                    b_in_intent.push(in_sal);
                }
            }
        }
    }
    let qu = u_in_intent.len();
    let qb = b_in_intent.len();
    if qu == 0 {
        return Vec::new();
    }

    // 2. Segment-level postings & document frequencies in O(N).
    let mut df_u = vec![0usize; qu];
    let mut seen_u = vec![usize::MAX; qu];
    let mut df_b = vec![0usize; qb];
    let mut seen_b = vec![usize::MAX; qb];
    let mut seg_u: Vec<Vec<usize>> = vec![Vec::new(); n_segs];
    let mut seg_b: Vec<Vec<usize>> = vec![Vec::new(); n_segs];

    for (s, seg) in segs.iter().enumerate() {
        let p0 = comp_start + seg.t_lo * TILE_TOKENS;
        let p1 = comp_start + seg.t_hi * TILE_TOKENS;
        let su = &mut seg_u[s];
        let sb = &mut seg_b[s];
        for p in p0..p1 {
            if let Some(&qi) = u_idx.get(&tokens[p])
                && seen_u[qi] != s
            {
                seen_u[qi] = s;
                df_u[qi] += 1;
                su.push(qi);
            }
            if p + 1 < p1
                && let Some(&qi) = b_idx.get(&pack_bigram(tokens[p], tokens[p + 1]))
                && seen_b[qi] != s
            {
                seen_b[qi] = s;
                df_b[qi] += 1;
                sb.push(qi);
            }
        }
    }

    // 3. Segment-level IDF^2 weights (boilerplate in >90% of segments gets weight 0).
    let mut w_u = vec![0.0f32; qu];
    let mut w_b = vec![0.0f32; qb];
    let s1 = n_segs as f32 + 1.0;
    let max_df_keep = ((0.90 * n_segs as f32) as usize).max(1);
    let mut total_q_w = 0.0f64;

    for i in 0..qu {
        if df_u[i] > 0 && df_u[i] <= max_df_keep {
            let idf = (s1 / (df_u[i] as f32 + 0.5)).ln();
            let hdr_m = if u_in_intent[i] { cfg.intent_boost } else { 1.0 };
            let needle = if u_in_intent[i] && df_u[i] <= 2 { 4.0 } else { 1.0 };
            let w = idf * idf * hdr_m * needle;
            w_u[i] = w;
            total_q_w += f64::from(w);
        }
    }
    for i in 0..qb {
        if df_b[i] > 0 && df_b[i] <= max_df_keep {
            let idf = (s1 / (df_b[i] as f32 + 0.5)).ln();
            let hdr_m = if b_in_intent[i] { cfg.intent_boost } else { 1.0 };
            let needle = if b_in_intent[i] && df_b[i] <= 2 { 4.0 } else { 1.0 };
            let w = 2.5 * idf * idf * hdr_m * needle;
            w_b[i] = w;
            total_q_w += f64::from(w);
        }
    }
    if total_q_w <= 1e-6 {
        return Vec::new();
    }

    // 4. Phrase coherence per segment (normalized bigram overlap).
    let mut coh = vec![0.0f32; n_segs];
    let mut max_coh = 0.0f32;
    for s in 0..n_segs {
        let mut c = 0.0f32;
        for &qi in &seg_b[s] {
            c += w_b[qi];
        }
        coh[s] = c;
        if c > max_coh {
            max_coh = c;
        }
    }
    let has_bigram_coh = max_coh > 1e-6;
    let ncoh: Vec<f32> = if has_bigram_coh {
        coh.iter().map(|&c| c / max_coh).collect()
    } else {
        vec![1.0f32; n_segs]
    };

    // 5. Submodular greedy weighted set cover over structural segments.
    let mut rem_u = w_u;
    let mut rem_b = w_b;
    let mut seg_done = vec![false; n_segs];
    let mut picked_tile = vec![false; n_tiles];
    let mut out: Vec<usize> = Vec::with_capacity(cfg.budget_tiles + 8);
    let mut chosen_count = 0usize;
    let min_gain = 0.008f64;
    let denom_segs = (n_segs.saturating_sub(1)).max(1) as f64;

    while out.len() < cfg.budget_tiles {
        let mut best_s: Option<usize> = None;
        let mut best_sc = -1.0f64;
        let mut best_raw_gain = 0.0f64;

        for s in 0..n_segs {
            if seg_done[s] {
                continue;
            }
            if has_bigram_coh && ncoh[s] < 0.35 {
                continue;
            }
            let new_cnt = (segs[s].t_lo..segs[s].t_hi).filter(|&t| !picked_tile[t]).count();
            if new_cnt == 0 {
                seg_done[s] = true;
                continue;
            }
            if chosen_count > 0 && out.len() + new_cnt > cfg.budget_tiles + 8 {
                continue;
            }
            let mut mg = 0.0f64;
            for &qi in &seg_u[s] {
                mg += f64::from(rem_u[qi]);
            }
            for &qi in &seg_b[s] {
                mg += f64::from(rem_b[qi]);
            }
            let nc = f64::from(ncoh[s]);
            let mult = if has_bigram_coh { 0.15 + 2.85 * nc * nc } else { 1.0 };
            let rec = 1.0 + 0.15 * (s as f64 / denom_segs);
            let sc = (mg * mult * rec) / (new_cnt as f64).max(8.0);
            if sc > best_sc {
                best_sc = sc;
                best_s = Some(s);
                best_raw_gain = mg;
            }
        }
        let Some(s) = best_s else {
            break;
        };
        if chosen_count > 0 && (best_raw_gain / total_q_w) < min_gain {
            break;
        }
        seg_done[s] = true;
        chosen_count += 1;
        for (t, picked) in picked_tile.iter_mut().enumerate().take(segs[s].t_hi).skip(segs[s].t_lo) {
            if out.len() >= cfg.budget_tiles + 8 {
                break;
            }
            if !*picked {
                *picked = true;
                out.push(t);
            }
        }
        for &qi in &seg_u[s] {
            rem_u[qi] *= cfg.gamma_decay;
        }
        for &qi in &seg_b[s] {
            rem_b[qi] *= cfg.gamma_decay;
        }
    }

    out.sort_unstable();
    out
}

/// Computes sorted, coalesced exact-resolution half-open token intervals `[start, end)` for a cold
/// prefill of `tokens` with `cached_prefix` tokens already resident in KV.
///
/// Returns `None` when the fresh token count is below `cfg.min_prompt_tokens` or when front anchor
/// plus exact tail already cover the entire prompt (caller stays on the unmodified full 3-branch
/// NSA prefill path).
#[must_use]
pub fn select_exact_spans(tokens: &[i32], cached_prefix: usize, cfg: &PhotonDsaConfig) -> Option<Arc<[(u32, u32)]>> {
    let n = tokens.len();
    let fresh = n.saturating_sub(cached_prefix);
    if fresh < cfg.min_prompt_tokens {
        return None;
    }
    let comp_start = cfg.front_exact.max(cached_prefix);
    let comp_end = n.saturating_sub(cfg.min_tail);
    if comp_end <= comp_start + TILE_TOKENS {
        return None;
    }
    let n_pre = ((comp_end - comp_start) / TILE_TOKENS) * TILE_TOKENS;
    if n_pre < TILE_TOKENS {
        return None;
    }
    let query_tokens = &tokens[comp_end..];
    let tiles = select_tiles(tokens, comp_start, n_pre, query_tokens, cfg);

    // Merge front anchor [0, comp_start), selected tiles, and exact tail [comp_end, n).
    let mut spans: Vec<(u32, u32)> = Vec::with_capacity(tiles.len() + 2);
    let push_merged = |spans: &mut Vec<(u32, u32)>, lo: u32, hi: u32| {
        if hi <= lo {
            return;
        }
        if let Some(last) = spans.last_mut()
            && lo <= last.1
        {
            last.1 = last.1.max(hi);
            return;
        }
        spans.push((lo, hi));
    };

    push_merged(&mut spans, 0, comp_start as u32);
    for t in tiles {
        let lo = (comp_start + t * TILE_TOKENS) as u32;
        let hi = (comp_start + (t + 1) * TILE_TOKENS).min(comp_end) as u32;
        push_merged(&mut spans, lo, hi);
    }
    push_merged(&mut spans, comp_end as u32, n as u32);

    Some(Arc::from(spans))
}

/// Maximum non-recycled logical `1,024`-token host pages pinned by PHOTON-DSA per slot in Bounded AsymKV.
pub const MAX_PIN_PAGES: usize = 4;
/// Maximum exact chunk IDs pinned by PHOTON-DSA per slot in Bounded AsymKV (`48 x 16 = 768` tok at `C=16`).
pub const MAX_PIN_CHUNKS: usize = 48;

/// Sorted non-recycled logical host pages (`>= 1`) and exact chunk IDs (`[sink_g .. evict_g)`)
/// selected by PHOTON-DSA v2 to survive Bounded AsymKV Tier-2 gist eviction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DsaPinPlan {
    /// Sorted unique logical `1,024`-token page indices (`>= 1`, `len <= MAX_PIN_PAGES`) that must
    /// stay mapped to dedicated non-recycled physical host pages (page `0` is always non-recycled).
    pub pages: Arc<[u32]>,
    /// Sorted unique chunk IDs (`[sink_g .. evict_g)`, `len <= MAX_PIN_CHUNKS`) exempt from gist
    /// eviction and kept exact in Branch B attention alongside sink chunks.
    pub chunks: Arc<[i32]>,
}

/// Returns `true` iff half-open token interval `[lo, hi)` overlaps any sorted disjoint span in
/// `spans` (`O(log K)` binary search).
#[must_use]
pub fn span_overlaps(spans: &[(u32, u32)], lo: u32, hi: u32) -> bool {
    if hi <= lo || spans.is_empty() {
        return false;
    }
    let idx = spans.partition_point(|&(_, end)| end <= lo);
    idx < spans.len() && spans[idx].0 < hi
}

/// Selects up to `max_pin_chunks` (`<= MAX_PIN_CHUNKS`) exact chunks across at most `max_pin_pages`
/// (`<= MAX_PIN_PAGES`) non-recycled logical `1,024`-token host pages inside `[sink_tokens .. evict_end_tok)`
/// so query-relevant needles, turns, and system-prompt rules survive Bounded AsymKV gist eviction.
///
/// Each chosen hot chunk `c` automatically expands by `[c - 1 ..= c + 2]` (staying inside
/// `[sink_g .. evict_g)`) so values/numbers immediately following a matched query keyphrase are
/// preserved verbatim even when the answer tokens themselves do not appear in the query.
#[must_use]
pub fn select_pin_plan(
    tokens: &[i32],
    evict_end_tok: usize,
    sink_tokens: usize,
    chunk_size: usize,
    max_pin_pages: usize,
    max_pin_chunks: usize,
    cfg: &PhotonDsaConfig,
) -> Option<DsaPinPlan> {
    if chunk_size == 0 || max_pin_pages == 0 || max_pin_chunks == 0 || evict_end_tok > tokens.len() {
        return None;
    }
    let sink_g = sink_tokens / chunk_size;
    let evict_g = evict_end_tok / chunk_size;
    if evict_g <= sink_g {
        return None;
    }
    let query_tokens = &tokens[evict_end_tok..];
    if query_tokens.is_empty() {
        return None;
    }

    let n_pre = (evict_g - sink_g) * chunk_size;
    let comp_start = sink_g * chunk_size;
    let max_seg_tiles = cfg.max_seg_tiles.max(8);
    let (segs, boundary) = build_segments_inner(tokens, comp_start, n_pre, max_seg_tiles, cfg.special_id_min);

    // 1. Isolate active query tail (up to 1536 tokens, snapped to last initiating turn boundary).
    let q_len = query_tokens.len();
    let mut q_start = q_len.saturating_sub(1536);
    const MIN_TURN_TOKS: usize = 64;
    match boundary {
        TurnBoundary::SingleToken(init_tok) => {
            for i in (q_start..q_len.saturating_sub(1)).rev() {
                if query_tokens[i] == init_tok && q_len - i >= MIN_TURN_TOKS {
                    q_start = i;
                    break;
                }
            }
        }
        TurnBoundary::DelimRole {
            delim,
            role: Some(role),
        } => {
            for i in (q_start..q_len.saturating_sub(3)).rev() {
                if query_tokens[i] == delim && query_tokens[i + 1] == role {
                    let is_spec_sub =
                        query_tokens[i + 2] >= cfg.special_id_min || query_tokens[i + 3] >= cfg.special_id_min;
                    if !is_spec_sub && q_len - i >= MIN_TURN_TOKS {
                        q_start = i;
                        break;
                    }
                }
            }
        }
        TurnBoundary::DelimRole { role: None, .. } | TurnBoundary::Unstructured => {
            for i in (q_start..q_len.saturating_sub(1)).rev() {
                if query_tokens[i] == INKLING_MSG_USER && q_len - i >= MIN_TURN_TOKS {
                    q_start = i;
                    break;
                }
            }
        }
    }

    let q_slice = &query_tokens[q_start..];
    let q_win = q_slice.len();
    let tail_sal_start = q_win.saturating_sub(128);

    let mut u_idx: HashMap<i32, usize> = HashMap::with_capacity(q_win * 2);
    let mut b_idx: HashMap<u64, usize> = HashMap::with_capacity(q_win * 2);
    let mut u_in_intent: Vec<bool> = Vec::with_capacity(q_win);
    let mut b_in_intent: Vec<bool> = Vec::with_capacity(q_win);

    for (i, &tok) in q_slice.iter().enumerate() {
        let in_sal = i >= tail_sal_start;
        match u_idx.get(&tok) {
            Some(&id) => {
                if in_sal {
                    u_in_intent[id] = true;
                }
            }
            None => {
                let id = u_in_intent.len();
                u_idx.insert(tok, id);
                u_in_intent.push(in_sal);
            }
        }
        if i + 1 < q_win {
            let bk = pack_bigram(tok, q_slice[i + 1]);
            match b_idx.get(&bk) {
                Some(&id) => {
                    if in_sal {
                        b_in_intent[id] = true;
                    }
                }
                None => {
                    let id = b_in_intent.len();
                    b_idx.insert(bk, id);
                    b_in_intent.push(in_sal);
                }
            }
        }
    }
    let qu = u_in_intent.len();
    let qb = b_in_intent.len();
    if qu == 0 {
        return None;
    }

    // 2. Compute document frequencies at segment granularity (or 1,024-tok blocks if segs empty)
    // so repeated mentions within one relevant turn stay rare while global boilerplate is dropped.
    let n_docs = segs.len().max((evict_g - sink_g).div_ceil(1024 / chunk_size)).max(1);
    let mut df_u = vec![0usize; qu];
    let mut seen_u = vec![usize::MAX; qu];
    let mut df_b = vec![0usize; qb];
    let mut seen_b = vec![usize::MAX; qb];

    if !segs.is_empty() {
        for (s, seg) in segs.iter().enumerate() {
            let p0 = comp_start + seg.t_lo * TILE_TOKENS;
            let p1 = (comp_start + seg.t_hi * TILE_TOKENS).min(evict_end_tok);
            for p in p0..p1 {
                if let Some(&qi) = u_idx.get(&tokens[p])
                    && seen_u[qi] != s
                {
                    seen_u[qi] = s;
                    df_u[qi] += 1;
                }
                if p + 1 < p1
                    && let Some(&qi) = b_idx.get(&pack_bigram(tokens[p], tokens[p + 1]))
                    && seen_b[qi] != s
                {
                    seen_b[qi] = s;
                    df_b[qi] += 1;
                }
            }
        }
    } else {
        for (doc, pos0) in (comp_start..evict_end_tok).step_by(1024).enumerate() {
            let pos1 = (pos0 + 1024).min(evict_end_tok);
            for p in pos0..pos1 {
                if let Some(&qi) = u_idx.get(&tokens[p])
                    && seen_u[qi] != doc
                {
                    seen_u[qi] = doc;
                    df_u[qi] += 1;
                }
                if p + 1 < pos1
                    && let Some(&qi) = b_idx.get(&pack_bigram(tokens[p], tokens[p + 1]))
                    && seen_b[qi] != doc
                {
                    seen_b[qi] = doc;
                    df_b[qi] += 1;
                }
            }
        }
    }

    let mut w_u = vec![0.0f32; qu];
    let mut w_b = vec![0.0f32; qb];
    let s1 = n_docs as f32 + 1.0;
    let max_df_keep = ((0.85 * n_docs as f32) as usize).max(1);
    let mut total_q_w = 0.0f64;

    for i in 0..qu {
        if df_u[i] > 0 && df_u[i] <= max_df_keep {
            let idf = (s1 / (df_u[i] as f32 + 0.5)).ln();
            let hdr_m = if u_in_intent[i] { cfg.intent_boost } else { 1.0 };
            let needle = if u_in_intent[i] && df_u[i] <= 2 { 4.0 } else { 1.0 };
            let w = idf * idf * hdr_m * needle;
            w_u[i] = w;
            total_q_w += f64::from(w);
        }
    }
    for i in 0..qb {
        if df_b[i] > 0 && df_b[i] <= max_df_keep {
            let idf = (s1 / (df_b[i] as f32 + 0.5)).ln();
            let hdr_m = if b_in_intent[i] { cfg.intent_boost } else { 1.0 };
            let needle = if b_in_intent[i] && df_b[i] <= 2 { 4.0 } else { 1.0 };
            let w = 2.5 * idf * idf * hdr_m * needle;
            w_b[i] = w;
            total_q_w += f64::from(w);
        }
    }
    if total_q_w <= 1e-6 {
        return None;
    }

    // 3. Build sparse per-chunk postings for chunks with at least one weighted query feature.
    let n_chunks = evict_g - sink_g;
    let mut cand_chunks: Vec<(usize, Vec<usize>, Vec<usize>)> = Vec::new();
    let mut c_seen_u = vec![usize::MAX; qu];
    let mut c_seen_b = vec![usize::MAX; qb];

    for rel_c in 0..n_chunks {
        let cid = sink_g + rel_c;
        let p0 = cid * chunk_size;
        let p1 = (p0 + chunk_size).min(evict_end_tok);
        let mut cu = Vec::new();
        let mut cb = Vec::new();
        for p in p0..p1 {
            if let Some(&qi) = u_idx.get(&tokens[p])
                && w_u[qi] > 0.0
                && c_seen_u[qi] != cid
            {
                c_seen_u[qi] = cid;
                cu.push(qi);
            }
            if p + 1 < evict_end_tok
                && let Some(&qi) = b_idx.get(&pack_bigram(tokens[p], tokens[p + 1]))
                && w_b[qi] > 0.0
                && c_seen_b[qi] != cid
            {
                c_seen_b[qi] = cid;
                cb.push(qi);
            }
        }
        if !cu.is_empty() || !cb.is_empty() {
            cand_chunks.push((cid, cu, cb));
        }
    }
    if cand_chunks.is_empty() {
        return None;
    }

    // 4. Submodular greedy chunk selection with [c-1 ..= c+2] context halo, bounded by
    // `max_pin_pages` distinct logical pages >= 1 (page 0 is already non-recycled sink page)
    // and `max_pin_chunks` total pinned chunk IDs.
    let cap_pages = max_pin_pages.min(MAX_PIN_PAGES);
    let cap_chunks = max_pin_chunks.min(MAX_PIN_CHUNKS);
    let mut rem_u = w_u;
    let mut rem_b = w_b;
    let mut picked_chunk = vec![false; n_chunks];
    let mut cand_done = vec![false; cand_chunks.len()];
    let mut pin_pages: Vec<u32> = Vec::with_capacity(cap_pages);
    let mut pin_chunks: Vec<i32> = Vec::with_capacity(cap_chunks);

    let page_of = |cid: usize| ((cid * chunk_size) / 1024) as u32;
    let can_use_page = |pg: u32, pages: &[u32]| pg == 0 || pages.contains(&pg) || pages.len() < cap_pages;

    while pin_chunks.len() < cap_chunks {
        let mut best_idx: Option<usize> = None;
        let mut best_gain = 0.0f64;

        for (idx, &(cid, ref cu, ref cb)) in cand_chunks.iter().enumerate() {
            if cand_done[idx] || picked_chunk[cid - sink_g] {
                continue;
            }
            if !can_use_page(page_of(cid), &pin_pages) {
                continue;
            }
            let mut gain = 0.0f64;
            for &qi in cu {
                gain += f64::from(rem_u[qi]);
            }
            for &qi in cb {
                gain += f64::from(rem_b[qi]);
            }
            if gain > best_gain {
                best_gain = gain;
                best_idx = Some(idx);
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        if !pin_chunks.is_empty() && (best_gain / total_q_w) < 0.008 {
            break;
        }
        cand_done[idx] = true;
        let (center_cid, ref cu, ref cb) = cand_chunks[idx];
        let back = (16 / chunk_size).max(1);
        let fwd = (32 / chunk_size).max(2);
        let lo = center_cid.saturating_sub(back).max(sink_g);
        let hi = (center_cid + fwd + 1).min(evict_g);
        for cid in lo..hi {
            if pin_chunks.len() >= cap_chunks {
                break;
            }
            let pg = page_of(cid);
            if !can_use_page(pg, &pin_pages) {
                continue;
            }
            if !picked_chunk[cid - sink_g] {
                picked_chunk[cid - sink_g] = true;
                if pg != 0 && !pin_pages.contains(&pg) {
                    pin_pages.push(pg);
                }
                pin_chunks.push(cid as i32);
            }
        }
        for &qi in cu {
            rem_u[qi] *= cfg.gamma_decay;
        }
        for &qi in cb {
            rem_b[qi] *= cfg.gamma_decay;
        }
    }

    if pin_chunks.is_empty() {
        return None;
    }
    pin_pages.sort_unstable();
    pin_chunks.sort_unstable();
    Some(DsaPinPlan {
        pages: Arc::from(pin_pages),
        chunks: Arc::from(pin_chunks),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn below_threshold_or_warm_delta_returns_none() {
        let cfg = PhotonDsaConfig::default();
        let short = vec![10i32; 4096];
        assert!(select_exact_spans(&short, 0, &cfg).is_none());

        let long = vec![10i32; 24_000];
        // Cached 20,000 -> only 4,000 fresh (< 8,192) -> stays full exact.
        assert!(select_exact_spans(&long, 20_000, &cfg).is_none());

        // Front + tail cover entire 8,192 prompt -> nothing left to compress.
        let exact_fit = vec![10i32; 8192];
        assert!(select_exact_spans(&exact_fit, 0, &cfg).is_none());
    }

    #[test]
    fn finds_buried_needle_in_unstructured_64k_prompt() {
        // Fill 64K tokens with periodic boilerplate, plant a rare needle phrase at token 18,000,
        // and ask about it in the closing query tail.
        let n = 65_536usize;
        let mut tokens: Vec<i32> = (0..n).map(|i| 100 + (i % 50) as i32).collect();
        let needle_pos = 18_000usize;
        let needle = [77_001, 77_002, 77_003, 77_004, 77_005];
        tokens[needle_pos..needle_pos + needle.len()].copy_from_slice(&needle);
        // Query at the tail references the exact needle tokens.
        let q_pos = n - 40;
        tokens[q_pos..q_pos + 3].copy_from_slice(&[77_001, 77_002, 77_003]);

        let cfg = PhotonDsaConfig::default();
        let spans = select_exact_spans(&tokens, 0, &cfg).expect("should activate at 64K");
        assert!(span_overlaps(&spans, 0, 4096), "front anchor must be exact");
        assert!(span_overlaps(&spans, (n - 4096) as u32, n as u32), "tail must be exact");
        assert!(
            span_overlaps(&spans, needle_pos as u32, (needle_pos + 5) as u32),
            "buried needle span must be selected exact: {spans:?}"
        );
        // Unrelated middle region must stay compressed.
        assert!(
            !span_overlaps(&spans, 40_000, 40_048),
            "unrelated filler should not be selected exact: {spans:?}"
        );
    }

    #[test]
    fn detects_inkling_native_user_turns_and_keeps_tool_responses_grouped() {
        let mut tokens = Vec::new();
        // Front anchor (4096 tok)
        tokens.extend(std::iter::repeat_n(11i32, 4096));
        // 12 multi-turn user + tool + model cycles of ~1,200 tokens each
        let mut target_turn_start = 0usize;
        for turn in 0..12 {
            let start = tokens.len();
            tokens.push(INKLING_MSG_USER);
            tokens.push(200_004); // <|content_text|>
            if turn == 4 {
                target_turn_start = start;
                tokens.extend_from_slice(&[88_101, 88_102, 88_103, 88_104]);
            }
            tokens.extend((0..500).map(|i| 200 + (i % 40)));
            tokens.push(INKLING_MSG_TOOL);
            tokens.push(200_004);
            if turn == 4 {
                tokens.extend_from_slice(&[88_201, 88_202, 88_203]);
            }
            tokens.extend((0..400).map(|i| 300 + (i % 40)));
            tokens.push(INKLING_MSG_MODEL);
            tokens.push(200_004);
            tokens.extend((0..300).map(|i| 400 + (i % 40)));
        }
        // Final user query asking about turn 4's topic & tool output
        tokens.extend(std::iter::repeat_n(12i32, 3900));
        tokens.push(INKLING_MSG_USER);
        tokens.push(200_004);
        tokens.extend((0..100).map(|i| 200 + (i % 40)));
        tokens.extend_from_slice(&[88_101, 88_102, 88_201, 88_202]);

        let cfg = PhotonDsaConfig::default();
        let spans = select_exact_spans(&tokens, 0, &cfg).expect("should activate");
        assert!(
            span_overlaps(&spans, target_turn_start as u32, (target_turn_start + 900) as u32),
            "relevant Inkling turn + its tool response must be upgraded exact: {spans:?}"
        );
    }

    #[test]
    fn unigram_only_rare_needle_still_selected() {
        let n = 32_768usize;
        let mut tokens: Vec<i32> = (0..n).map(|i| 50 + (i % 30) as i32).collect();
        tokens[12_345] = 99_999; // isolated single-token needle (no shared bigram)
        tokens[n - 10] = 99_999;

        let cfg = PhotonDsaConfig::default();
        let spans = select_exact_spans(&tokens, 0, &cfg).expect("should activate");
        assert!(
            span_overlaps(&spans, 12_345, 12_346),
            "single-token rare needle must still be selected when max_coh == 0"
        );
    }

    #[test]
    fn span_overlaps_handles_boundaries() {
        let spans = [(0, 100), (200, 300), (500, 600)];
        assert!(span_overlaps(&spans, 0, 1));
        assert!(span_overlaps(&spans, 99, 150));
        assert!(!span_overlaps(&spans, 100, 200));
        assert!(span_overlaps(&spans, 150, 201));
        assert!(!span_overlaps(&spans, 300, 500));
        assert!(!span_overlaps(&spans, 600, 700));
        assert!(!span_overlaps(&spans, 50, 50));
    }

    #[test]
    fn select_pin_plan_captures_needle_and_following_answer_chunk() {
        // 64K prompt with active_pages=16 -> evict_end_tok ~= 48,128.
        // Plant keyphrase at chunk boundary (pos 6,396..6,400) and answer code right after (6,401..6,408).
        let n = 65_536usize;
        let evict_end = 48_128usize;
        let mut tokens: Vec<i32> = (0..n).map(|i| 100 + (i % 50) as i32).collect();
        // Keyphrase in chunk 399 (6384..6400), answer tokens in chunk 400 (6400..6416).
        tokens[6395..6400].copy_from_slice(&[71_001, 71_002, 71_003, 71_004, 71_005]);
        tokens[6401..6406].copy_from_slice(&[90_001, 90_002, 90_003, 90_004, 90_005]); // NOT in query!
        // Second needle far away at chunk 1800 (pos 28,800).
        tokens[28_802..28_806].copy_from_slice(&[72_001, 72_002, 72_003, 72_004]);
        // Query at tail asks about both keyphrases (never containing answer tokens 90_001..).
        tokens[n - 30..n - 25].copy_from_slice(&[71_001, 71_002, 71_003, 71_004, 71_005]);
        tokens[n - 20..n - 16].copy_from_slice(&[72_001, 72_002, 72_003, 72_004]);

        let cfg = PhotonDsaConfig::default();
        let plan = select_pin_plan(&tokens, evict_end, 64, 16, 4, 48, &cfg).expect("must produce pin plan");
        assert!(plan.chunks.contains(&399), "keyphrase chunk 399 must be pinned: {plan:?}");
        assert!(
            plan.chunks.contains(&400),
            "following answer chunk 400 must be pinned by +2 halo: {plan:?}"
        );
        assert!(plan.chunks.contains(&1800), "second needle chunk 1800 must be pinned: {plan:?}");
        assert!(plan.pages.contains(&6), "logical page 6 must be pinned: {plan:?}");
        assert!(plan.pages.contains(&28), "logical page 28 must be pinned: {plan:?}");
        assert!(plan.pages.len() <= 4);
        assert!(plan.chunks.len() <= 48);
    }
}
