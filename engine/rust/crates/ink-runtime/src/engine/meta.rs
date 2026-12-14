// Ported from engine/native/src/engine.cu @ 1c7ac46 (Engine::forward host part, reset_slot, decode_gx, attention's
// decode bounds, pick_workers / pick_workers_warp / chunk_shift_for). Own code of this project.
//! Host-side state and per-call metadata: slots and the KV page free list, the segments of one forward call, row
//! groups, page tables (global pages and the 3-page sliding-window rings), decode-attention metadata and the
//! prefill-attention work items with their key splits. No device access: everything here is tested without a GPU.

use std::fmt;
use std::sync::Arc;

/// Segments of at most this many rows use decode attention, longer ones prefill attention.
pub use ink_model::dims::MAX_DEC_ROWS;
use ink_model::dims::{DECODE_SHIFT12_CTX, MAX_SESSION_TOKENS};
use ink_model::nsa_kv::NsaKvSpec;
use ink_model::plan::{FULL_VISITS, KPT, RING_VISITS};
use ink_model::target_photon::TargetPhotonSpec;
/// Tokens per KV page.
pub const PAGE: usize = 1024;
/// Sliding window (keys visible to a query: distance < WINDOW).
pub const WINDOW: usize = 1024;
/// decode_attn K/V heads (workers per session are counted per head).
const HKV: f64 = 8.0;
/// decode_attn warps per CTA of design A.
#[cfg(test)]
const DA_NW: f64 = 4.0;

/// Refusal of a call or a slot operation (the C++ `INK_REQUIRE` messages).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetaError(pub String);

impl fmt::Display for MetaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A host-side refusal: the runtime stays usable.
impl crate::error::Classify for MetaError {}

fn require(ok: bool, what: &str) -> Result<(), MetaError> {
    if ok { Ok(()) } else { Err(MetaError(what.to_owned())) }
}

/// Sorted, disjoint half-open exact-resolution token intervals `[lo, hi)` for PHOTON-DSA prefill.
type DsaSpans = Arc<[(u32, u32)]>;

/// Sessions with state on the card and the global KV page pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slots {
    length: Vec<usize>,
    pages: Vec<Vec<i32>>,
    /// Free pages; taken from the back (`num_pages - 1` pushed first, so page 0 is taken first).
    free: Vec<i32>,
    /// Monotonic generation incremented whenever any slot's global page list changes (`reserve`, `reset`, `truncate`).
    page_gen: u64,
    /// Optional Target-PHOTON KV compression state (empty when disabled).
    tph: Option<TargetPhotonSpec>,
    /// Optional 3-branch NSA Paged-KV state (mutually exclusive with `tph`).
    nsa: Option<NsaKvSpec>,
    crs_pages: Vec<Vec<i32>>,
    crs_free: Vec<i32>,
    crs_page_gen: u64,
    tph_done_g: Vec<u32>,
    nsa_evict_g: Vec<u32>,
    /// Logical scheduler KV page budget (`config.num_pages`) and per-slot high-water logical page counts for Bounded
    /// AsymKV, where physical host pages are ring-capped below `logical_num_pages`.
    logical_num_pages: usize,
    logical_pages: Vec<usize>,
    /// Optional PHOTON-DSA v2 sorted disjoint exact-resolution token intervals per slot (`None` = full 3-branch).
    dsa_exact_spans: Vec<Option<DsaSpans>>,
    /// Optional PHOTON-DSA v2 sorted logical host pages (`>= 1`) pinned against Bounded AsymKV eviction per slot.
    dsa_pin_pages: Vec<Option<Arc<[u32]>>>,
    /// Optional PHOTON-DSA v2 sorted exact chunk IDs pinned against Bounded AsymKV eviction per slot.
    dsa_pin_chunks: Vec<Option<Arc<[i32]>>>,
    /// Monotonic generation incremented whenever any slot's pinned chunk list changes.
    pin_gen: u64,
}

impl Slots {
    /// `max_slots` empty slots over `num_pages` pages.
    pub fn new(max_slots: usize, num_pages: usize) -> Slots {
        Slots {
            length: vec![0; max_slots],
            pages: vec![Vec::new(); max_slots],
            free: (0..num_pages as i32).rev().collect(),
            page_gen: 0,
            tph: None,
            nsa: None,
            crs_pages: Vec::new(),
            crs_free: Vec::new(),
            crs_page_gen: 0,
            tph_done_g: Vec::new(),
            nsa_evict_g: Vec::new(),
            logical_num_pages: num_pages,
            logical_pages: vec![0; max_slots],
            dsa_exact_spans: vec![None; max_slots],
            dsa_pin_pages: vec![None; max_slots],
            dsa_pin_chunks: vec![None; max_slots],
            pin_gen: 0,
        }
    }

    /// `max_slots` empty slots over `num_pages` global pages plus `num_crs_pages` Target-PHOTON coarse KV pages.
    pub fn new_with_tph(max_slots: usize, num_pages: usize, spec: TargetPhotonSpec, num_crs_pages: usize) -> Slots {
        Slots {
            length: vec![0; max_slots],
            pages: vec![Vec::new(); max_slots],
            free: (0..num_pages as i32).rev().collect(),
            page_gen: 0,
            tph: Some(spec),
            nsa: None,
            crs_pages: vec![Vec::new(); max_slots],
            crs_free: (0..num_crs_pages as i32).rev().collect(),
            crs_page_gen: 0,
            tph_done_g: vec![0; max_slots],
            nsa_evict_g: Vec::new(),
            logical_num_pages: num_pages,
            logical_pages: vec![0; max_slots],
            dsa_exact_spans: vec![None; max_slots],
            dsa_pin_pages: vec![None; max_slots],
            dsa_pin_chunks: vec![None; max_slots],
            pin_gen: 0,
        }
    }

    /// `max_slots` empty slots over `num_pages` host-backed global pages plus `num_crs_pages` NSA coarse HBM pages.
    #[cfg(test)]
    pub fn new_with_nsa(max_slots: usize, num_pages: usize, spec: NsaKvSpec, num_crs_pages: usize) -> Slots {
        Self::new_with_nsa_logical(max_slots, num_pages, num_pages, spec, num_crs_pages)
    }

    /// Like [`Self::new_with_nsa`], separating physical ring-capped host pages (`phys_pages`) from the scheduler's
    /// logical KV pool budget (`logical_num_pages`) when Bounded AsymKV gist eviction is active.
    pub fn new_with_nsa_logical(
        max_slots: usize,
        phys_pages: usize,
        logical_num_pages: usize,
        spec: NsaKvSpec,
        num_crs_pages: usize,
    ) -> Slots {
        Slots {
            length: vec![0; max_slots],
            pages: vec![Vec::new(); max_slots],
            free: (0..phys_pages as i32).rev().collect(),
            page_gen: 0,
            tph: None,
            nsa: Some(spec),
            crs_pages: vec![Vec::new(); max_slots],
            crs_free: (0..num_crs_pages as i32).rev().collect(),
            crs_page_gen: 0,
            tph_done_g: vec![0; max_slots],
            nsa_evict_g: vec![spec.sink_g() as u32; max_slots],
            logical_num_pages,
            logical_pages: vec![0; max_slots],
            dsa_exact_spans: vec![None; max_slots],
            dsa_pin_pages: vec![None; max_slots],
            dsa_pin_chunks: vec![None; max_slots],
            pin_gen: 0,
        }
    }

    /// Sets PHOTON-DSA v2 exact-resolution token intervals for `slot` (`None` restores full 3-branch NSA prefill).
    pub fn set_dsa_exact_spans(&mut self, slot: usize, spans: Option<Arc<[(u32, u32)]>>) {
        if slot < self.dsa_exact_spans.len() {
            self.dsa_exact_spans[slot] = spans;
        }
    }

    /// Active PHOTON-DSA v2 exact-resolution token intervals for `slot`, if any.
    #[must_use]
    pub fn dsa_exact_spans(&self, slot: usize) -> Option<&[(u32, u32)]> {
        self.dsa_exact_spans.get(slot).and_then(|s| s.as_deref())
    }

    /// Sets PHOTON-DSA v2 pinned logical host pages (`>= 1`) and exact chunk IDs for `slot`.
    pub fn set_dsa_pin_plan(&mut self, slot: usize, pages: Option<Arc<[u32]>>, chunks: Option<Arc<[i32]>>) {
        if slot >= self.dsa_pin_pages.len() {
            return;
        }
        if self.dsa_pin_pages[slot] != pages {
            self.dsa_pin_pages[slot] = pages;
            self.page_gen += 1;
        }
        if self.dsa_pin_chunks[slot] != chunks {
            self.dsa_pin_chunks[slot] = chunks;
            self.pin_gen += 1;
        }
    }

    /// Active PHOTON-DSA v2 pinned logical host pages for `slot`.
    #[must_use]
    pub fn dsa_pin_pages(&self, slot: usize) -> &[u32] {
        self.dsa_pin_pages
            .get(slot)
            .and_then(|p| p.as_deref())
            .unwrap_or(&[])
    }

    /// Active PHOTON-DSA v2 pinned exact chunk IDs for `slot`.
    #[must_use]
    pub fn dsa_pin_chunks(&self, slot: usize) -> &[i32] {
        self.dsa_pin_chunks
            .get(slot)
            .and_then(|c| c.as_deref())
            .unwrap_or(&[])
    }

    /// Monotonic generation of the pinned chunk lists across all slots.
    #[must_use]
    pub fn pin_gen(&self) -> u64 {
        self.pin_gen
    }

    /// Target-PHOTON spec if active.
    pub fn tph(&self) -> Option<TargetPhotonSpec> {
        self.tph
    }

    /// NSA Paged-KV spec if active.
    pub fn nsa(&self) -> Option<NsaKvSpec> {
        self.nsa
    }

    /// Monotonic generation of the global page lists (unchanged while no page is added or removed).
    pub fn page_gen(&self) -> u64 {
        self.page_gen
    }

    /// Monotonic generation of the Target-PHOTON coarse page lists.
    pub fn crs_page_gen(&self) -> u64 {
        self.crs_page_gen
    }

    /// Coarse KV pages of `slot`, in logical order (empty when Target-PHOTON is disabled).
    pub fn crs_pages(&self, slot: usize) -> &[i32] {
        self.crs_pages.get(slot).map_or(&[], Vec::as_slice)
    }

    /// Per-slot pooled chunk watermarks (empty when Target-PHOTON is disabled).
    pub fn tph_done_g(&self) -> &[u32] {
        &self.tph_done_g
    }

    /// Updates `slot`'s pooled chunk watermark after a committed call.
    pub fn set_tph_done_g(&mut self, slot: usize, done_g: u32) {
        if let Some(d) = self.tph_done_g.get_mut(slot) {
            *d = done_g;
        }
    }

    /// Per-slot evicted chunk watermarks (empty when NSA is disabled).
    pub fn nsa_evict_g(&self) -> &[u32] {
        &self.nsa_evict_g
    }

    /// Updates `slot`'s evicted chunk watermark after a committed call.
    pub fn set_nsa_evict_g(&mut self, slot: usize, evict_g: u32) {
        if let Some(d) = self.nsa_evict_g.get_mut(slot) {
            *d = evict_g;
        }
    }

    /// Number of slots.
    pub fn count(&self) -> usize {
        self.length.len()
    }

    /// Committed tokens of `slot`.
    pub fn length(&self, slot: usize) -> usize {
        self.length[slot]
    }

    /// Pages of `slot`, in logical order.
    pub fn pages(&self, slot: usize) -> &[i32] {
        &self.pages[slot]
    }

    /// Free pages (logical scheduler accounting when Bounded AsymKV ring-caps physical host pages).
    pub fn free_pages(&self) -> usize {
        if self.nsa.is_some_and(NsaKvSpec::gist_enabled) {
            let held: usize = self.logical_pages.iter().sum();
            self.logical_num_pages.saturating_sub(held)
        } else {
            self.free.len()
        }
    }

    /// Free physical backing pages in the free list.
    pub fn phys_free_pages(&self) -> usize {
        self.free.len()
    }

    /// Free coarse pages (0 when Target-PHOTON is disabled).
    pub fn free_crs_pages(&self) -> usize {
        self.crs_free.len()
    }

    /// Empties `slot`: its pages go back to the free list in their order, length 0.
    pub fn reset(&mut self, slot: usize) {
        let pages = std::mem::take(&mut self.pages[slot]);
        if !pages.is_empty() {
            self.page_gen += 1;
        }
        self.free.extend(pages);
        if self.tph.is_some() || self.nsa.is_some() {
            let cp = std::mem::take(&mut self.crs_pages[slot]);
            if !cp.is_empty() {
                self.crs_page_gen += 1;
            }
            self.crs_free.extend(cp);
            self.tph_done_g[slot] = 0;
            if let Some(spec) = self.nsa {
                self.nsa_evict_g[slot] = spec.sink_g() as u32;
            }
        }
        self.length[slot] = 0;
        self.logical_pages[slot] = 0;
        self.dsa_exact_spans[slot] = None;
        if self.dsa_pin_pages[slot].take().is_some() {
            self.page_gen += 1;
        }
        if self.dsa_pin_chunks[slot].take().is_some() {
            self.pin_gen += 1;
        }
    }

    /// Shortens `slot` to `len` committed tokens (at most its length): the pages past `ceil(len / PAGE)` go back to the
    /// free list in their order.
    pub fn truncate(&mut self, slot: usize, len: usize) -> Result<(), MetaError> {
        require(len <= self.length[slot], "truncate past the slot's length")?;
        if let Some(spec) = self.nsa
            && spec.gist_enabled()
        {
            if len == 0 {
                self.reset(slot);
                return Ok(());
            }
            let evicted = self.nsa_evict_g[slot] as usize;
            if evicted > spec.sink_g() {
                require(
                    spec.end_g(len) >= evicted,
                    "cannot truncate into evicted NSA gist history",
                )?;
                // Once the ring has wrapped, retain its physical ring pages intact; only clamp pooled watermark.
                let max_done = spec.end_g(len) as u32;
                self.tph_done_g[slot] = self.tph_done_g[slot].min(max_done);
                self.length[slot] = len;
                self.logical_pages[slot] = self.logical_pages[slot].min(len.div_ceil(PAGE));
                return Ok(());
            }
        }
        let keep_logical = len.div_ceil(PAGE);
        let keep = if let Some(spec) = self.nsa
            && spec.gist_enabled()
            && spec.pin_pages > 0
            && keep_logical > 1
        {
            (keep_logical + spec.pin_pages).min(self.pages[slot].len())
        } else {
            keep_logical.min(self.pages[slot].len())
        };
        let extra = self.pages[slot].split_off(keep);
        if !extra.is_empty() {
            self.page_gen += 1;
        }
        self.free.extend(extra);
        if let Some(spec) = self.tph {
            let keep_crs = spec.coarse_count(len).div_ceil(PAGE).min(self.crs_pages[slot].len());
            let extra_crs = self.crs_pages[slot].split_off(keep_crs);
            if !extra_crs.is_empty() {
                self.crs_page_gen += 1;
            }
            self.crs_free.extend(extra_crs);
            let max_done = spec.end_g(len) as u32;
            self.tph_done_g[slot] = self.tph_done_g[slot].min(max_done);
        } else if let Some(spec) = self.nsa {
            let keep_crs = spec.coarse_count(len).div_ceil(PAGE).min(self.crs_pages[slot].len());
            let extra_crs = self.crs_pages[slot].split_off(keep_crs);
            if !extra_crs.is_empty() {
                self.crs_page_gen += 1;
            }
            self.crs_free.extend(extra_crs);
            let max_done = spec.end_g(len) as u32;
            self.tph_done_g[slot] = self.tph_done_g[slot].min(max_done);
            self.nsa_evict_g[slot] = self.nsa_evict_g[slot].min(spec.evict_g(len) as u32);
        }
        self.length[slot] = len;
        self.logical_pages[slot] = self.logical_pages[slot].min(len.div_ceil(PAGE));
        Ok(())
    }

    /// Adds `n` committed tokens to `slot`.
    pub fn advance(&mut self, slot: usize, n: usize) {
        self.length[slot] += n;
    }

    /// Takes pages until `slot` holds `need`.
    fn reserve(&mut self, slot: usize, need: usize) -> Result<(), MetaError> {
        while self.pages[slot].len() < need {
            let p = self
                .free
                .pop()
                .ok_or_else(|| MetaError("KV page pool exhausted".into()))?;
            self.pages[slot].push(p);
            self.page_gen += 1;
        }
        Ok(())
    }

    /// Takes coarse pages until `slot` holds `need`.
    fn reserve_crs(&mut self, slot: usize, need: usize) -> Result<(), MetaError> {
        while self.crs_pages[slot].len() < need {
            let p = self
                .crs_free
                .pop()
                .ok_or_else(|| MetaError("Target-PHOTON coarse KV page pool exhausted".into()))?;
            self.crs_pages[slot].push(p);
            self.crs_page_gen += 1;
        }
        Ok(())
    }
}

/// One segment of a forward call (the C++ `CallSeg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallSeg {
    /// Slot.
    pub slot: usize,
    /// First row of the segment in the call.
    pub row0: usize,
    /// Rows.
    pub m: usize,
    /// Position of the first row (the slot's length before the call).
    pub pos0: usize,
    /// Logit rows (the last `nlog` rows).
    pub nlog: usize,
}

impl CallSeg {
    /// Decode segment (decode attention).
    pub fn dec(&self) -> bool {
        self.m <= MAX_DEC_ROWS
    }
}

/// Consecutive call rows (or logit rows) of one segment kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowGroup {
    /// First row.
    pub r0: usize,
    /// Rows.
    pub n: usize,
    /// Decode rows.
    pub dec: bool,
}

/// One segment as the caller gives it: slot, rows, logit rows wanted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegReq {
    /// Slot.
    pub slot: usize,
    /// Rows.
    pub m: usize,
    /// Logit rows wanted (the last ones; capped at `m`).
    pub logits: usize,
}

/// Engine limits a call is checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Rows per prefill segment.
    pub max_chunk: usize,
    /// Rows per call.
    pub t_max: usize,
    /// Logit rows per call.
    pub logit_rows_max: usize,
    /// Persistent pages of a sliding-window ring per slot and visit (2).
    pub ring: usize,
    /// Shared per-visit sliding-window scratch pages for prefill chunks.
    pub swa_scratch_pages: usize,
    /// Capacity of the prefill-attention item arrays per kind.
    pub pa_items_cap: usize,
    /// Capacity of the prefill-attention tile counters per kind.
    pub pa_tiles_cap: usize,
    /// Split partials the prefill-attention workspace holds.
    pub pa_partials_cap: usize,
}

/// One trailing-window slice to copy from shared SWA scratch into a slot's persistent 2-page ring after each SWA visit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwaCopyPiece {
    /// Source scratch page index (`0..swa_scratch_pages`).
    pub src_scratch: usize,
    /// Destination persistent ring page index within a visit (`slot * ring + logical_page % ring`).
    pub dst_ring_page: usize,
    /// First token offset within the 1,024-token page (inclusive).
    pub tok_lo: usize,
    /// End token offset within the 1,024-token page (exclusive).
    pub tok_hi: usize,
}

/// Everything the host builds for one forward call, in the order the C++ copies it to the device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallMeta {
    /// Segments.
    pub call: Vec<CallSeg>,
    /// Rows.
    pub t: usize,
    /// Token id per row (0 for rows whose ids come from the device).
    pub ids: Vec<i32>,
    /// Position per row.
    pub pos: Vec<i32>,
    /// Segment per row.
    pub seg: Vec<i32>,
    /// First row per segment.
    pub row0: Vec<i32>,
    /// Slot per segment.
    pub slot: Vec<i32>,
    /// Rows per segment.
    pub len: Vec<i32>,
    /// Call row of every logit row.
    pub lrows: Vec<i32>,
    /// Call rows grouped by kind.
    pub rgroups: Vec<RowGroup>,
    /// Logit rows grouped by kind (`r0` is the first logit row).
    pub lgroups: Vec<RowGroup>,
    /// Rows of the decode segments.
    pub dec_rows: usize,
    /// Global page table: call-order rows `[0, S)`, decode-order rows `[max_slots, max_slots + n_dec)`, `[2 max_slots][KPT]`.
    pub pt_g: Vec<i32>,
    /// Ring page table, same rows (used directly for decode-only calls and decode segments in mixed calls).
    pub pt_r: Vec<i32>,
    /// Per-visit SWA page table for prefill-carrying calls (`[RING_VISITS][nseg][KPT]`), empty on decode-only calls.
    pub pt_r_pf: Vec<i32>,
    /// Trailing-window pieces to copy from shared SWA scratch into persistent rings after each SWA visit.
    pub swa_copies: Vec<SwaCopyPiece>,
    /// Decode segments: context, first row, chunk shift (global, sliding), rows.
    pub dctx: Vec<i32>,
    /// See `dctx`.
    pub drow0: Vec<i32>,
    /// See `dctx`.
    pub dcs_g: Vec<i32>,
    /// See `dctx`.
    pub dcs_r: Vec<i32>,
    /// See `dctx`.
    pub dnr: Vec<i32>,
    /// `pfa::Seg` per segment: q0, len, past, pt_off.
    pub pa_segs: Vec<[i32; 4]>,
    /// Prefill-attention items per kind (0 global, 1 sliding): `(segment, row, first key block, end key block)`.
    /// Global items are partitioned with pure-FAR items first (`[0..pa_g_far)`) and NEAR items second.
    pub pa_items: [Vec<[i32; 4]>; 2],
    /// `(split index, splits of the tile, first workspace partial, tile id)`.
    pub pa_items2: [Vec<[i32; 4]>; 2],
    /// Count of pure-FAR global items (`qmin >= b_end * 64 + WINDOW - 1`) at the front of `pa_items[0]`.
    pub pa_g_far: usize,
    /// Target-PHOTON coarse page table (`[2 max_slots][KPT]`), empty when disabled.
    pub pt_crs: Vec<i32>,
    /// Per-compressed-visit local page table for prefill-carrying calls (`[n_comp][nseg][KPT]`), empty on decode-only or disabled.
    pub pt_tph_pf: Vec<i32>,
    /// Trailing local-window copies (`[loc_lo(end) .. end)`) from shared scratch into compressed-visit persistent rings.
    pub tph_copies: Vec<SwaCopyPiece>,
    /// Call-order segment start (`pos0`) and end (`pos0 + m`) positions (Target-PHOTON pooling).
    pub tph_seg_pos0: Vec<i32>,
    pub tph_seg_end: Vec<i32>,
    /// Decode-order slot indices (aligned with `dctx`).
    pub da_slot: Vec<i32>,
    /// Target-PHOTON / NSA prefill-attention items (coarse `[0..pa_tph_coarse)` + local `[pa_tph_coarse..)`).
    pub pa_tph_items: Vec<[i32; 4]>,
    pub pa_tph_items2: Vec<[i32; 4]>,
    pub pa_tph_coarse: usize,
    /// NSA Paged-KV sparse prefill-attention items (1 per tile that has far chunks).
    pub pa_nsa_sparse_items: Vec<[i32; 4]>,
    pub pa_nsa_sparse_items2: Vec<[i32; 4]>,
    /// NSA Paged-KV Bounded AsymKV Tier-2 gist prefill-attention items (1 per tile with evicted gists).
    pub pa_nsa_gist_items: Vec<[i32; 4]>,
    pub pa_nsa_gist_items2: Vec<[i32; 4]>,
}

/// Target-PHOTON decode chunks `(max_coarse_chunks, max_total_chunks)` over the call's decode segments.
pub fn decode_tph_chunks(call: &[CallSeg], spec: TargetPhotonSpec) -> (usize, usize) {
    let (mut max_c, mut max_tot) = (0usize, 0usize);
    for c in call.iter().filter(|c| c.dec()) {
        let n_coarse = spec.coarse_count(c.pos0);
        let cs_c = if n_coarse < 65_536 { 10 } else { 12 };
        let nch_c = if n_coarse > 0 { ((n_coarse - 1) >> cs_c) + 1 } else { 0 };
        let loc_lo = spec.loc_lo(c.pos0);
        let qlast = c.pos0 + c.m - 1;
        let cs_l = if c.pos0 < spec.w_loc { 10 } else { 7 };
        let nch_l = (qlast >> cs_l) - (loc_lo >> cs_l) + 1;
        max_c = max_c.max(nch_c);
        max_tot = max_tot.max(nch_c + nch_l);
    }
    (max_c, max_tot)
}

/// NSA Paged-KV decode chunks `(max_coarse_chunks, max_sparse_chunks, max_gist_chunks, max_total_chunks)` over decode segments.
pub fn decode_nsa_chunks(call: &[CallSeg], spec: NsaKvSpec) -> (usize, usize, usize, usize) {
    let (mut max_c, mut max_s, mut max_g, mut max_tot) = (0usize, 0usize, 0usize, 0usize);
    for c in call.iter().filter(|c| c.dec()) {
        // `tph::decode_local_kernel` starts writing at `nch_c_tph`, and `nch_c_act <= nch_c_tph` always holds.
        let n_coarse_tph = spec.tph_coarse_count(c.pos0);
        let cs_c = if n_coarse_tph < 65_536 { 10 } else { 12 };
        let nch_c = if n_coarse_tph > 0 {
            ((n_coarse_tph - 1) >> cs_c) + 1
        } else {
            0
        };
        let loc_lo = spec.loc_lo(c.pos0);
        let qlast = c.pos0 + c.m - 1;
        let cs_l = if c.pos0 < spec.w_loc { 10 } else { 7 };
        let nch_l = (qlast >> cs_l) - (loc_lo >> cs_l) + 1;
        let nch_s = spec.sparse_partials_at(c.pos0);
        let nch_g = spec.gist_partials_at(c.pos0);
        max_c = max_c.max(nch_c);
        max_s = max_s.max(nch_s);
        max_g = max_g.max(nch_g);
        max_tot = max_tot.max(nch_c + nch_l + nch_s + nch_g);
    }
    (max_c, max_s, max_g, max_tot)
}

/// Key chunk shift of decode attention: own context only (batch-invariant); sliding window 128 keys.
pub fn chunk_shift_for(global: bool, ctx: usize) -> u32 {
    if !global {
        7
    } else if ctx < DECODE_SHIFT12_CTX {
        10
    } else {
        12
    }
}

/// Key chunks of decode attention over the call's decode segments (`decode_gx`).
pub fn decode_gx(call: &[CallSeg], global: bool) -> usize {
    let mut gx = 0;
    for c in call.iter().filter(|c| c.dec()) {
        let cs = chunk_shift_for(global, c.pos0);
        let qlast = c.pos0 + c.m - 1;
        let klo = if global { 0 } else { c.pos0.saturating_sub(WINDOW - 1) };
        gx = gx.max((qlast >> cs) - (klo >> cs) + 1);
    }
    gx
}

/// Design B (sliding window) workers per (session, head), `pick_workers` (copied from the decode_attn bench).
pub fn pick_workers(n: usize, nch: usize, slots: usize) -> usize {
    let mut best = 1;
    let mut bt = 1e30f64;
    for w in 1..=nch {
        let t = ((n as f64) * HKV * (w as f64) / (slots as f64)).ceil() * ((nch as f64) / (w as f64)).ceil();
        if t < bt - 1e-9 {
            bt = t;
            best = w;
        }
    }
    best
}

/// Design A (global) workers per (session, head), `pick_workers_warp` (`da_nw` = concurrent chunks per CTA: 4 for
/// `R <= 8`, 2 for `9 <= R <= 16`).
pub fn pick_workers_warp_n(n: usize, nch: usize, slots: usize, da_nw: f64) -> usize {
    let mut best = 1;
    let mut bt = 1e30f64;
    for w in 1..=nch {
        let t = ((n as f64) * HKV * (w as f64) / (slots as f64)).ceil()
            * (((nch as f64) / (w as f64)).ceil() / da_nw).ceil();
        if t < bt - 1e-9 {
            bt = t;
            best = w;
        }
    }
    best
}

/// Design A (global) workers per (session, head), `pick_workers_warp` (`DA_NW = 4` chunks per CTA).
#[cfg(test)]
pub fn pick_workers_warp(n: usize, nch: usize, slots: usize) -> usize {
    pick_workers_warp_n(n, nch, slots, DA_NW)
}

/// The C++ engine's graph key of a call (`glue|gx_full/gx_swa:m,nlog;...`), written into launch traces.
pub fn graph_key(glue: i32, call: &[CallSeg]) -> String {
    let mut k = format!("{glue}|{}/{}:", decode_gx(call, true), decode_gx(call, false));
    for c in call {
        k.push_str(&format!("{},{};", c.m, c.nlog));
    }
    k
}

/// Rows of the widest decode segment of a call: decode attention's row bound `Params::R` (1 without decode rows).
pub fn decode_r(call: &[CallSeg]) -> usize {
    call.iter().filter(|c| c.dec()).map(|c| c.m).max().unwrap_or(1)
}

/// The decode-attention kernel variant of row bound `r`: warps per block of the sliding-window kernel
/// (`ceil(3 r / 8)`: 1 for R 1-2, 2 for R 3-5, 3 for R 6-8), which also picks the global kernel (Q staged in shared
/// memory when `3 r > 8`). Within one variant `R` changes only the launch parameter and grids.
pub fn da_variant(r: usize) -> usize {
    (3 * r).div_ceil(8)
}

/// The graph-cache key of a call: the glue version, the segment count, the call's rows and the decode-attention
/// kernel variant of its widest segment (`glue|S,T,v`). Everything else a decode or verify call launches depends on
/// these alone (one row group of `T` rows; per-segment rows, positions and pages are device data written before the
/// replay), except decode attention's row bound `R` and key chunks: a held graph's decode-attention nodes are set to
/// the call's before a replay (`Engine::forward`), so calls of one key with different per-segment widths share a
/// graph.
pub fn cache_key(glue: i32, call: &[CallSeg]) -> String {
    let t: usize = call.iter().map(|c| c.m).sum();
    format!("{glue}|{},{t},{}", call.len(), da_variant(decode_r(call)))
}

/// Whether a call runs as a captured graph (when graphs are on): decode segments that return logits for every row
/// (one-row decode, verify rows). Calls with a prefill segment, including a short prompt tail of up to 8 rows
/// (logits for its last row only), run eagerly and capture nothing, so the graph set stays the segment counts of
/// decode and verify calls (prompt tails made 2 of 479 captures of the M1 replay with context-length keys, but
/// with each width and position among the decode rows they would make about 150 more keys).
pub fn graphable(call: &[CallSeg]) -> bool {
    call.iter().all(|c| c.dec() && c.nlog == c.m)
}

/// Refuses a host token id outside `[0, vocab)`: the embedding kernel reads row `ids[t]` of the embedding without a
/// bound (`glue::embed_norm_kernel`), so an id from a caller must be checked before it reaches the device.
pub fn check_ids(ids: &[i32], vocab: usize) -> Result<(), MetaError> {
    match ids.iter().find(|&&id| usize::try_from(id).map_or(true, |i| i >= vocab)) {
        None => Ok(()),
        Some(id) => Err(MetaError(format!("token id {id} outside the vocabulary of {vocab}"))),
    }
}

/// Builds the call: validates the segments, takes the KV pages each slot needs (segment order), and builds every
/// host array of `Engine::forward`. On error nothing is taken.
pub fn build_call(slots: &mut Slots, segs: &[SegReq], lim: &Limits) -> Result<CallMeta, MetaError> {
    let max_slots = slots.count();
    let tph = slots.tph();
    let nsa = slots.nsa();
    require(!segs.is_empty() && segs.len() <= max_slots, "segments")?;
    let mut need_pages = 0usize;
    let mut need_logical = 0usize;
    let mut need_crs_pages = 0usize;
    let mut t = 0usize;
    let mut nlog = 0usize;
    for (i, s) in segs.iter().enumerate() {
        require(s.slot < max_slots, "slot")?;
        require(s.m > 0 && s.m <= lim.max_chunk, "segment rows")?;
        require(segs[..i].iter().all(|o| o.slot != s.slot), "one segment per slot")?;
        let end = slots.length(s.slot) + s.m;
        require(end <= MAX_SESSION_TOKENS, "context too long")?;
        let logical_need = end.div_ceil(PAGE);
        need_logical += logical_need.saturating_sub(slots.logical_pages[s.slot]);
        let need = if let Some(spec) = nsa
            && spec.gist_enabled()
        {
            let extra = if spec.pin_pages > 0 && logical_need > 1 {
                spec.pin_pages
            } else {
                0
            };
            (logical_need + extra).min(spec.host_pages_per_slot())
        } else {
            logical_need
        };
        need_pages += need.saturating_sub(slots.pages(s.slot).len());
        if let Some(spec) = tph {
            let need_crs = spec.coarse_count(end).div_ceil(PAGE);
            need_crs_pages += need_crs.saturating_sub(slots.crs_pages(s.slot).len());
        } else if let Some(spec) = nsa {
            let need_crs = if spec.gist_enabled() {
                spec.coarse_count(end).div_ceil(PAGE).min(spec.crs_ring_len())
            } else {
                spec.coarse_count(end).div_ceil(PAGE)
            };
            need_crs_pages += need_crs.saturating_sub(slots.crs_pages(s.slot).len());
        }
        t += s.m;
        nlog += s.logits.min(s.m);
    }
    require(need_pages <= slots.phys_free_pages(), "KV page pool exhausted")?;
    require(need_logical <= slots.free_pages(), "KV page pool exhausted")?;
    if tph.is_some() || nsa.is_some() {
        require(
            need_crs_pages <= slots.free_crs_pages(),
            "coarse KV page pool exhausted",
        )?;
    }
    require(t <= lim.t_max, "rows per call")?;
    require(nlog <= lim.logit_rows_max, "logit rows")?;
    // the segments as the call will hold them: the prefill-attention work items depend on rows and positions only,
    // so they are built (and their capacity checked) before any page is taken
    let mut call = Vec::with_capacity(segs.len());
    let mut row = 0usize;
    for s in segs {
        call.push(CallSeg {
            slot: s.slot,
            row0: row,
            m: s.m,
            pos0: slots.length(s.slot),
            nlog: s.logits.min(s.m),
        });
        row += s.m;
    }
    let (pa_g, pa_g2, pa_g_far) = pa_items(&call, false, lim)?;
    let (pa_s, pa_s2, _) = pa_items(&call, true, lim)?;
    let (
        pa_tph_items,
        pa_tph_items2,
        pa_tph_coarse,
        pa_nsa_sparse_items,
        pa_nsa_sparse_items2,
        pa_nsa_gist_items,
        pa_nsa_gist_items2,
    ) = if let Some(spec) = tph {
        let (a, b, nc) = pa_tph_items(&call, spec, lim)?;
        (a, b, nc, Vec::new(), Vec::new(), Vec::new(), Vec::new())
    } else if let Some(spec) = nsa {
        pa_nsa_items(&call, slots, spec, lim)?
    } else {
        (
            Vec::new(),
            Vec::new(),
            0,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    };
    // Plan shared SWA scratch pages for any prefill segments before taking global KV pages.
    let any_pre = call.iter().any(|c| !c.dec());
    let mut seg_scr: Vec<Option<(usize, usize, usize)>> = Vec::with_capacity(call.len());
    let mut swa_copies: Vec<SwaCopyPiece> = Vec::new();
    let mut tph_copies: Vec<SwaCopyPiece> = Vec::new();
    if any_pre {
        let mut next_scratch = 0usize;
        for c in &call {
            if c.dec() {
                seg_scr.push(None);
                continue;
            }
            let pos0 = c.pos0;
            let end = pos0 + c.m;
            let p_wr_lo = pos0 / PAGE;
            let p_wr_hi = (end - 1) / PAGE;
            let p_scr_lo = if pos0.is_multiple_of(PAGE) {
                p_wr_lo
            } else {
                p_wr_lo + 1
            };
            if p_scr_lo > p_wr_hi {
                seg_scr.push(None);
                continue;
            }
            let n_scr = p_wr_hi - p_scr_lo + 1;
            require(next_scratch + n_scr <= lim.swa_scratch_pages, "SWA scratch pages")?;
            let base = next_scratch;
            next_scratch += n_scr;
            seg_scr.push(Some((p_scr_lo, p_wr_hi, base)));
            let copy_lo = (p_scr_lo * PAGE).max(end.saturating_sub(WINDOW - 1));
            let mut q = copy_lo;
            while q < end {
                let j = q / PAGE;
                let q_end = end.min((j + 1) * PAGE);
                swa_copies.push(SwaCopyPiece {
                    src_scratch: base + (j - p_scr_lo),
                    dst_ring_page: c.slot * lim.ring + (j % lim.ring),
                    tok_lo: q % PAGE,
                    tok_hi: q_end - j * PAGE,
                });
                q = q_end;
            }
            if let Some(loc_lo_end) = tph.map(|s| s.loc_lo(end)).or_else(|| nsa.map(|s| s.loc_lo(end))) {
                let tph_copy_lo = (p_scr_lo * PAGE).max(loc_lo_end);
                let mut q = tph_copy_lo;
                while q < end {
                    let j = q / PAGE;
                    let q_end = end.min((j + 1) * PAGE);
                    tph_copies.push(SwaCopyPiece {
                        src_scratch: base + (j - p_scr_lo),
                        dst_ring_page: c.slot * lim.ring + (j % lim.ring),
                        tok_lo: q % PAGE,
                        tok_hi: q_end - j * PAGE,
                    });
                    q = q_end;
                }
            }
        }
    }

    let mut m = CallMeta {
        call: Vec::new(),
        t,
        ids: Vec::with_capacity(t),
        pos: Vec::with_capacity(t),
        seg: Vec::with_capacity(t),
        row0: Vec::new(),
        slot: Vec::new(),
        len: Vec::new(),
        lrows: Vec::new(),
        rgroups: Vec::new(),
        lgroups: Vec::new(),
        dec_rows: 0,
        pt_g: vec![0; 2 * max_slots * KPT],
        pt_r: vec![0; 2 * max_slots * KPT],
        pt_r_pf: Vec::new(),
        swa_copies,
        dctx: Vec::new(),
        drow0: Vec::new(),
        dcs_g: Vec::new(),
        dcs_r: Vec::new(),
        dnr: Vec::new(),
        pa_segs: Vec::new(),
        pa_items: [Vec::new(), Vec::new()],
        pa_items2: [Vec::new(), Vec::new()],
        pa_g_far,
        pt_crs: if tph.is_some() || nsa.is_some() {
            vec![0; 2 * max_slots * KPT]
        } else {
            Vec::new()
        },
        pt_tph_pf: Vec::new(),
        tph_copies,
        tph_seg_pos0: Vec::new(),
        tph_seg_end: Vec::new(),
        da_slot: Vec::new(),
        pa_tph_items,
        pa_tph_items2,
        pa_tph_coarse,
        pa_nsa_sparse_items,
        pa_nsa_sparse_items2,
        pa_nsa_gist_items,
        pa_nsa_gist_items2,
    };
    for (i, (s, &c)) in segs.iter().zip(&call).enumerate() {
        let (len0, row) = (c.pos0, c.row0);
        m.call.push(c);
        for j in 0..s.m {
            m.ids.push(0);
            m.pos.push((len0 + j) as i32);
            m.seg.push(i as i32);
        }
        for j in s.m - c.nlog..s.m {
            m.lrows.push((row + j) as i32);
        }
        m.row0.push(row as i32);
        m.slot.push(s.slot as i32);
        m.len.push(s.m as i32);
        m.tph_seg_pos0.push(len0 as i32);
        m.tph_seg_end.push((if c.dec() { len0 } else { len0 + s.m }) as i32);
        let logical_need = (len0 + s.m).div_ceil(PAGE);
        let need_host = if let Some(spec) = nsa
            && spec.gist_enabled()
        {
            let extra = if spec.pin_pages > 0 && logical_need > 1 {
                spec.pin_pages
            } else {
                0
            };
            (logical_need + extra).min(spec.host_pages_per_slot())
        } else {
            logical_need
        };
        slots.reserve(s.slot, need_host)?;
        slots.logical_pages[s.slot] = slots.logical_pages[s.slot].max(logical_need);
        if let Some(spec) = tph {
            slots.reserve_crs(s.slot, spec.coarse_count(len0 + s.m).div_ceil(PAGE))?;
        } else if let Some(spec) = nsa {
            let need_crs = if spec.gist_enabled() {
                spec.coarse_count(len0 + s.m).div_ceil(PAGE).min(spec.crs_ring_len())
            } else {
                spec.coarse_count(len0 + s.m).div_ceil(PAGE)
            };
            slots.reserve_crs(s.slot, need_crs)?;
        }
    }
    // row groups by segment kind (consecutive segments of one kind merged): call rows and logit rows
    let mut l = 0;
    for c in &m.call {
        let dec = c.dec();
        if dec {
            m.dec_rows += c.m;
        }
        match m.rgroups.last_mut() {
            Some(g) if g.dec == dec => g.n += c.m,
            _ => m.rgroups.push(RowGroup {
                r0: c.row0,
                n: c.m,
                dec,
            }),
        }
        if c.nlog > 0 {
            match m.lgroups.last_mut() {
                Some(g) if g.dec == dec => g.n += c.nlog,
                _ => m.lgroups.push(RowGroup { r0: l, n: c.nlog, dec }),
            }
        }
        l += c.nlog;
    }
    // page tables: call order rows [0, S), decode order rows [max_slots, max_slots + n_dec)
    let mut nd = 0;
    for (s, c) in m.call.iter().enumerate() {
        let pages = slots.pages(c.slot);
        let crs_pages = slots.crs_pages(c.slot);
        let pin_pages = slots.dsa_pin_pages(c.slot);
        let mut fill = |r: usize| {
            if let Some(spec) = nsa
                && spec.gist_enabled()
            {
                let hring = spec.host_ring_len();
                let npin = spec.pin_pages;
                let active_pins = &pin_pages[..pin_pages.len().min(npin)];
                if let Some(&p0) = pages.first() {
                    m.pt_g[r * KPT] = p0;
                }
                if pages.len() > 1 {
                    for j in 1..KPT {
                        let idx = if let Some(k) = active_pins.iter().position(|&p| p as usize == j) {
                            1 + k
                        } else {
                            1 + npin + ((j - 1) % hring)
                        };
                        if idx < pages.len() {
                            m.pt_g[r * KPT + j] = pages[idx];
                        }
                    }
                }
            } else {
                for (j, &p) in pages.iter().enumerate() {
                    m.pt_g[r * KPT + j] = p;
                }
            }
            for j in 0..KPT {
                m.pt_r[r * KPT + j] = (c.slot * lim.ring + j % lim.ring) as i32;
            }
            if !m.pt_crs.is_empty() {
                if let Some(spec) = nsa
                    && spec.gist_enabled()
                {
                    let cring = spec.crs_ring_len();
                    for j in 0..KPT {
                        let idx = j % cring;
                        if idx < crs_pages.len() {
                            m.pt_crs[r * KPT + j] = crs_pages[idx];
                        }
                    }
                } else {
                    for (j, &p) in crs_pages.iter().enumerate() {
                        m.pt_crs[r * KPT + j] = p;
                    }
                }
            }
        };
        fill(s);
        if c.dec() {
            fill(max_slots + nd);
            nd += 1;
            m.dctx.push(c.pos0 as i32);
            m.drow0.push(c.row0 as i32);
            m.dcs_g.push(chunk_shift_for(true, c.pos0) as i32);
            m.dcs_r.push(chunk_shift_for(false, c.pos0) as i32);
            m.dnr.push(c.m as i32);
            m.da_slot.push(c.slot as i32);
        }
    }
    // prefill attention: one Seg per segment; work items per kind
    if any_pre {
        let nseg = m.call.len();
        let visit_pages = max_slots * lim.ring;
        m.pt_r_pf = vec![0; RING_VISITS * nseg * KPT];
        for ri in 0..RING_VISITS {
            let scratch_base = (RING_VISITS - ri) * visit_pages;
            for (s, c) in m.call.iter().enumerate() {
                let dst = &mut m.pt_r_pf[(ri * nseg + s) * KPT..(ri * nseg + s + 1) * KPT];
                for (j, entry) in dst.iter_mut().enumerate() {
                    *entry = (c.slot * lim.ring + j % lim.ring) as i32;
                }
                if let Some((p_scr_lo, p_wr_hi, base)) = seg_scr[s] {
                    for (off, entry) in dst[p_scr_lo..=p_wr_hi].iter_mut().enumerate() {
                        *entry = (scratch_base + base + off) as i32;
                    }
                }
            }
        }
        if let Some(n_comp) = tph
            .map(TargetPhotonSpec::n_compressed)
            .or_else(|| nsa.map(|_| FULL_VISITS))
        {
            m.pt_tph_pf = vec![0; n_comp * nseg * KPT];
            for ci in 0..n_comp {
                let scratch_base = (n_comp - ci) * visit_pages;
                for (s, c) in m.call.iter().enumerate() {
                    let dst = &mut m.pt_tph_pf[(ci * nseg + s) * KPT..(ci * nseg + s + 1) * KPT];
                    for (j, entry) in dst.iter_mut().enumerate() {
                        *entry = (c.slot * lim.ring + j % lim.ring) as i32;
                    }
                    if let Some((p_scr_lo, p_wr_hi, base)) = seg_scr[s] {
                        for (off, entry) in dst[p_scr_lo..=p_wr_hi].iter_mut().enumerate() {
                            *entry = (scratch_base + base + off) as i32;
                        }
                    }
                }
            }
        }
    }
    for (s, c) in m.call.iter().enumerate() {
        m.pa_segs
            .push([c.row0 as i32, c.m as i32, c.pos0 as i32, (s * KPT) as i32]);
    }
    m.pa_items = [pa_g, pa_s];
    m.pa_items2 = [pa_g2, pa_s2];
    Ok(m)
}

/// Prefill-attention work items of one kind (`engine/kernels/prefill_attn/bench.cu` build_tiles rule): row tiles of
/// 128 packed rows; global: key splits at 8,192 below 64K, 16,384 below 128K, 32,768 beyond, partitioned with
/// pure-FAR items (`qmin >= cuts[k + 1] * 64 + WINDOW - 1`, no bias/mask) first and NEAR items second, each sorted by
/// first key block descending then weight descending (stable); sliding window unsplit, heaviest first (stable).
type Items = (Vec<[i32; 4]>, Vec<[i32; 4]>, usize);
fn pa_items(call: &[CallSeg], swa: bool, lim: &Limits) -> Result<Items, MetaError> {
    struct It {
        a: [i32; 4],
        b: [i32; 4],
        w: i64,
        far: bool,
    }
    let mut it: Vec<It> = Vec::new();
    let (mut tile, mut parts) = (0usize, 0usize);
    for (s, c) in call.iter().enumerate() {
        if c.dec() {
            continue;
        }
        let mut r0 = 0;
        while r0 < 3 * c.m {
            let qmax = c.pos0 + (r0 + 127).min(3 * c.m - 1) / 3;
            let qmin = c.pos0 + r0 / 3;
            let b0 = (if swa { qmin.saturating_sub(1023) } else { 0 }) / 64;
            let b1 = qmax / 64 + 1;
            let mut cuts = vec![b0];
            if !swa {
                let sb = 8192 / 64;
                let step = |x: usize| {
                    if x < 8 * sb {
                        sb
                    } else if x < 16 * sb {
                        2 * sb
                    } else {
                        4 * sb
                    }
                };
                let mut x = 0;
                while x < b1 {
                    if x > b0 {
                        cuts.push(x);
                    }
                    x += step(x);
                }
            }
            cuts.push(b1);
            let n = cuts.len() - 1;
            for k in 0..n {
                let far = !swa && qmin >= cuts[k + 1] * 64 + (WINDOW - 1);
                it.push(It {
                    a: [s as i32, r0 as i32, cuts[k] as i32, cuts[k + 1] as i32],
                    b: [k as i32, n as i32, parts as i32, tile as i32],
                    w: (cuts[k + 1] - cuts[k]) as i64,
                    far,
                });
            }
            if n > 1 {
                parts += n;
            }
            r0 += 128;
            tile += 1;
        }
    }
    if swa {
        it.sort_by_key(|x| std::cmp::Reverse(x.w));
    } else {
        // pure-FAR items first, then a.z descending (first key block), then weight descending; stable
        it.sort_by(|x, y| y.far.cmp(&x.far).then(y.a[2].cmp(&x.a[2])).then(y.w.cmp(&x.w)));
    }
    let n_far = if swa {
        0
    } else {
        it.iter().take_while(|x| x.far).count()
    };
    require(
        it.len() <= lim.pa_items_cap && tile <= lim.pa_tiles_cap,
        "prefill attention items",
    )?;
    require(parts.max(1) <= lim.pa_partials_cap, "prefill ws")?;
    Ok((
        it.iter().map(|x| x.a).collect(),
        it.iter().map(|x| x.b).collect(),
        n_far,
    ))
}

/// Target-PHOTON prefill-attention work items: coarse splits (`[0..n_coarse_items)`) + local splits (`[n_coarse_items..)`)
/// sharing the same tile IDs, split counts, and workspace partials so both merge seamlessly in `p.ws` / `p.cnt`.
fn pa_tph_items(call: &[CallSeg], spec: TargetPhotonSpec, lim: &Limits) -> Result<Items, MetaError> {
    struct It {
        a: [i32; 4],
        b: [i32; 4],
        w: i64,
        coarse: bool,
    }
    let split_range = |b0: usize, b1: usize| -> Vec<usize> {
        let sb = 8192 / 64;
        let step = |x: usize| {
            if x < 8 * sb {
                sb
            } else if x < 16 * sb {
                2 * sb
            } else {
                4 * sb
            }
        };
        let mut cuts = vec![b0];
        let mut x = 0;
        while x < b1 {
            if x > b0 {
                cuts.push(x);
            }
            x += step(x);
        }
        cuts.push(b1);
        cuts
    };

    let mut it: Vec<It> = Vec::new();
    let (mut tile, mut parts) = (0usize, 0usize);
    for (s, c) in call.iter().enumerate() {
        if c.dec() {
            continue;
        }
        let n_coarse = spec.coarse_count(c.pos0);
        let loc_lo = spec.loc_lo(c.pos0);
        let cb1 = n_coarse.div_ceil(64);
        let coarse_cuts = if cb1 > 0 { split_range(0, cb1) } else { Vec::new() };
        let n_crs = coarse_cuts.len().saturating_sub(1);
        let mut r0 = 0;
        while r0 < 3 * c.m {
            let qmax = c.pos0 + (r0 + 127).min(3 * c.m - 1) / 3;
            let lb0 = loc_lo / 64;
            let lb1 = qmax / 64 + 1;
            let loc_cuts = split_range(lb0, lb1);
            let n_loc = loc_cuts.len() - 1;
            let n_tot = n_crs + n_loc;
            for k in 0..n_crs {
                it.push(It {
                    a: [s as i32, r0 as i32, coarse_cuts[k] as i32, coarse_cuts[k + 1] as i32],
                    b: [k as i32, n_tot as i32, parts as i32, tile as i32],
                    w: (coarse_cuts[k + 1] - coarse_cuts[k]) as i64,
                    coarse: true,
                });
            }
            for k in 0..n_loc {
                it.push(It {
                    a: [s as i32, r0 as i32, loc_cuts[k] as i32, loc_cuts[k + 1] as i32],
                    b: [(n_crs + k) as i32, n_tot as i32, parts as i32, tile as i32],
                    w: (loc_cuts[k + 1] - loc_cuts[k]) as i64,
                    coarse: false,
                });
            }
            if n_tot > 1 {
                parts += n_tot;
            }
            r0 += 128;
            tile += 1;
        }
    }
    it.sort_by(|x, y| y.coarse.cmp(&x.coarse).then(y.a[2].cmp(&x.a[2])).then(y.w.cmp(&x.w)));
    let n_coarse_items = it.iter().take_while(|x| x.coarse).count();
    require(
        it.len() <= lim.pa_items_cap && tile <= lim.pa_tiles_cap,
        "target-photon prefill attention items",
    )?;
    require(parts.max(1) <= lim.pa_partials_cap, "target-photon prefill ws")?;
    Ok((
        it.iter().map(|x| x.a).collect(),
        it.iter().map(|x| x.b).collect(),
        n_coarse_items,
    ))
}

/// 3-branch (+ optional Bounded AsymKV Tier-2 gist) NSA Paged-KV prefill-attention work items: coarse splits
/// (`[0..n_coarse_items)`), local splits (`[n_coarse_items..)`), sparse exact splits (`pa_nsa_sparse_items`), and
/// gist splits (`pa_nsa_gist_items`) all sharing the exact same tile IDs, split counts, and workspace partials.
type NsaItems = (
    Vec<[i32; 4]>,
    Vec<[i32; 4]>,
    usize,
    Vec<[i32; 4]>,
    Vec<[i32; 4]>,
    Vec<[i32; 4]>,
    Vec<[i32; 4]>,
);
fn pa_nsa_items(call: &[CallSeg], slots: &Slots, spec: NsaKvSpec, lim: &Limits) -> Result<NsaItems, MetaError> {
    struct It {
        a: [i32; 4],
        b: [i32; 4],
        w: i64,
        coarse: bool,
    }
    let split_range = |b0: usize, b1: usize| -> Vec<usize> {
        let sb = 8192 / 64;
        let step = |x: usize| {
            if x < 8 * sb {
                sb
            } else if x < 16 * sb {
                2 * sb
            } else {
                4 * sb
            }
        };
        let mut cuts = vec![b0];
        let mut x = 0;
        while x < b1 {
            if x > b0 {
                cuts.push(x);
            }
            x += step(x);
        }
        cuts.push(b1);
        cuts
    };

    let mut it: Vec<It> = Vec::new();
    let mut sp_a: Vec<[i32; 4]> = Vec::new();
    let mut sp_b: Vec<[i32; 4]> = Vec::new();
    let mut g_a: Vec<[i32; 4]> = Vec::new();
    let mut g_b: Vec<[i32; 4]> = Vec::new();
    let (mut tile, mut parts) = (0usize, 0usize);
    for (s, c) in call.iter().enumerate() {
        if c.dec() {
            continue;
        }
        let end_g = spec.end_g(c.pos0);
        let n_far = spec.active_far_chunks(c.pos0);
        let has_sparse = end_g > 0;
        let has_coarse = spec.coarse_fallback && n_far > spec.k_far();
        let has_gist = spec.gist_count(c.pos0) > 0;
        let loc_lo = spec.loc_lo(c.pos0);
        let cb1 = if has_coarse { n_far.div_ceil(64) } else { 0 };
        let coarse_cuts = if cb1 > 0 { split_range(0, cb1) } else { Vec::new() };
        let n_crs = coarse_cuts.len().saturating_sub(1);
        let n_sp = usize::from(has_sparse);
        let n_g = usize::from(has_gist);
        let mut r0 = 0;
        let dsa_spans = slots.dsa_exact_spans(c.slot);
        while r0 < 3 * c.m {
            let q_lo = c.pos0 + r0 / 3;
            let qmax = c.pos0 + (r0 + 127).min(3 * c.m - 1) / 3;
            let q_hi = qmax + 1;
            let dsa_sink_only = has_coarse
                && dsa_spans
                    .is_some_and(|spans| !ink_backend::photon_dsa::span_overlaps(spans, q_lo as u32, q_hi as u32));
            let lb0 = loc_lo / 64;
            let lb1 = qmax / 64 + 1;
            let loc_cuts = split_range(lb0, lb1);
            let n_loc = loc_cuts.len() - 1;
            let n_tot = n_crs + n_sp + n_g + n_loc;
            for k in 0..n_crs {
                it.push(It {
                    a: [s as i32, r0 as i32, coarse_cuts[k] as i32, coarse_cuts[k + 1] as i32],
                    b: [k as i32, n_tot as i32, parts as i32, tile as i32],
                    w: (coarse_cuts[k + 1] - coarse_cuts[k]) as i64,
                    coarse: true,
                });
            }
            if has_sparse {
                sp_a.push([s as i32, r0 as i32, i32::from(dsa_sink_only), 0]);
                sp_b.push([n_crs as i32, n_tot as i32, parts as i32, tile as i32]);
            }
            if has_gist {
                g_a.push([s as i32, r0 as i32, 0, 0]);
                g_b.push([(n_crs + n_sp) as i32, n_tot as i32, parts as i32, tile as i32]);
            }
            for k in 0..n_loc {
                it.push(It {
                    a: [s as i32, r0 as i32, loc_cuts[k] as i32, loc_cuts[k + 1] as i32],
                    b: [(n_crs + n_sp + n_g + k) as i32, n_tot as i32, parts as i32, tile as i32],
                    w: (loc_cuts[k + 1] - loc_cuts[k]) as i64,
                    coarse: false,
                });
            }
            if n_tot > 1 {
                parts += n_tot;
            }
            r0 += 128;
            tile += 1;
        }
    }
    it.sort_by(|x, y| y.coarse.cmp(&x.coarse).then(y.a[2].cmp(&x.a[2])).then(y.w.cmp(&x.w)));
    let n_coarse_items = it.iter().take_while(|x| x.coarse).count();
    require(
        it.len() <= lim.pa_items_cap
            && tile <= lim.pa_tiles_cap
            && sp_a.len() <= lim.pa_tiles_cap
            && g_a.len() <= lim.pa_tiles_cap,
        "nsa prefill attention items",
    )?;
    require(parts.max(1) <= lim.pa_partials_cap, "nsa prefill ws")?;
    Ok((
        it.iter().map(|x| x.a).collect(),
        it.iter().map(|x| x.b).collect(),
        n_coarse_items,
        sp_a,
        sp_b,
        g_a,
        g_b,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lim() -> Limits {
        Limits {
            max_chunk: 2048,
            t_max: 2112,
            logit_rows_max: 64,
            ring: 2,
            swa_scratch_pages: 10,
            pa_items_cap: 9792,
            pa_tiles_cap: 408,
            pa_partials_cap: 51 * 17,
        }
    }

    #[test]
    fn free_list_takes_page_zero_first_and_returns_in_order() {
        let mut s = Slots::new(2, 4);
        let m = build_call(
            &mut s,
            &[SegReq {
                slot: 1,
                m: 1500,
                logits: 1,
            }],
            &lim(),
        )
        .unwrap();
        assert_eq!(s.pages(1), [0, 1]);
        assert_eq!(s.free_pages(), 2);
        assert_eq!(&m.pt_g[..2], [0, 1]);
        s.reset(1);
        // pages pushed back in order: [3, 2, 0, 1] -> next take is 1, then 0
        let _ = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 2048,
                logits: 0,
            }],
            &lim(),
        )
        .unwrap();
        assert_eq!(s.pages(0), [1, 0]);
    }

    #[test]
    fn truncate_returns_the_pages_past_the_new_length() {
        let mut s = Slots::new(1, 8);
        let _ = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 2048,
                logits: 0,
            }],
            &lim(),
        )
        .unwrap();
        s.advance(0, 2048);
        let _ = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 1100,
                logits: 0,
            }],
            &lim(),
        )
        .unwrap();
        s.advance(0, 1000); // 100 rows not committed: page 3 holds no committed row
        assert_eq!((s.pages(0), s.free_pages()), (&[0, 1, 2, 3][..], 4));
        s.truncate(0, 1025).unwrap();
        assert_eq!((s.length(0), s.pages(0), s.free_pages()), (1025, &[0, 1][..], 6));
        s.truncate(0, 1024).unwrap();
        assert_eq!(s.pages(0), [0]);
        assert!(s.truncate(0, 1025).is_err());
        s.truncate(0, 0).unwrap();
        assert_eq!(s.free_pages(), 8);
    }

    #[test]
    fn exhausted_pool_takes_nothing() {
        let mut s = Slots::new(2, 2);
        let e = build_call(
            &mut s,
            &[
                SegReq {
                    slot: 0,
                    m: 1025,
                    logits: 0,
                },
                SegReq {
                    slot: 1,
                    m: 1,
                    logits: 0,
                },
            ],
            &lim(),
        );
        assert!(e.is_err());
        assert_eq!(s.free_pages(), 2);
        assert!(s.pages(0).is_empty());
    }

    #[test]
    fn context_too_long_only_above_the_ceiling() {
        // The page tables carry the ceiling's pages (1,032) without an extra refusal: a session ending at
        // exactly the model ceiling (1,048,576) builds; one token past it refuses.
        let mut s = Slots::new(1, MAX_SESSION_TOKENS / 1024);
        s.advance(0, MAX_SESSION_TOKENS - 1);
        let m = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 1,
                logits: 1,
            }],
            &lim(),
        )
        .expect("a session ending at the ceiling builds");
        assert_eq!(m.t, 1);
        let mut s = Slots::new(1, MAX_SESSION_TOKENS / 1024);
        s.advance(0, MAX_SESSION_TOKENS);
        let err = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 1,
                logits: 0,
            }],
            &lim(),
        )
        .unwrap_err();
        assert_eq!(err, MetaError("context too long".into()));
    }

    #[test]
    fn refused_prefill_items_take_no_page() {
        // the item checks run after the page check passed (review finding): a workspace of one partial refuses a
        // prefill segment whose key range splits in two (10,000 + 100 keys: key blocks [0, 128), [128, 157))
        let small = Limits {
            pa_partials_cap: 1,
            ..lim()
        };
        let mut s = Slots::new(2, 16);
        s.advance(1, 10_000);
        let seg = [SegReq {
            slot: 1,
            m: 100,
            logits: 1,
        }];
        assert_eq!(build_call(&mut s, &seg, &small), Err(MetaError("prefill ws".into())));
        assert_eq!(s.free_pages(), 16);
        assert!(s.pages(1).is_empty());
        // with the engine's workspace the same call takes its 10 pages
        assert!(build_call(&mut s, &seg, &lim()).is_ok());
        assert_eq!(s.pages(1).len(), 10);
        assert_eq!(s.free_pages(), 6);
    }

    #[test]
    fn host_token_ids_must_be_in_the_vocabulary() {
        assert!(check_ids(&[0, 5, 200_057], 200_058).is_ok());
        assert!(check_ids(&[], 200_058).is_ok());
        assert!(check_ids(&[200_058], 200_058).is_err());
        assert!(check_ids(&[3, -1], 200_058).is_err());
        assert!(check_ids(&[i32::MAX], 200_058).is_err());
    }

    #[test]
    fn rows_groups_and_logit_rows_of_a_mixed_call() {
        // slot 2 decode (3 rows, 3 logits), slot 0 prefill 200 rows (1 logit), slot 1 decode 1 row (1 logit)
        let mut s = Slots::new(4, 16);
        s.advance(2, 500);
        s.advance(1, 70);
        let segs = [
            SegReq {
                slot: 2,
                m: 3,
                logits: 5,
            },
            SegReq {
                slot: 0,
                m: 200,
                logits: 1,
            },
            SegReq {
                slot: 1,
                m: 1,
                logits: 1,
            },
        ];
        let m = build_call(&mut s, &segs, &lim()).unwrap();
        assert_eq!(m.t, 204);
        assert_eq!(m.lrows, [0, 1, 2, 202, 203]);
        assert_eq!(
            m.rgroups,
            [
                RowGroup { r0: 0, n: 3, dec: true },
                RowGroup {
                    r0: 3,
                    n: 200,
                    dec: false
                },
                RowGroup {
                    r0: 203,
                    n: 1,
                    dec: true
                }
            ]
        );
        assert_eq!(
            m.lgroups,
            [
                RowGroup { r0: 0, n: 3, dec: true },
                RowGroup {
                    r0: 3,
                    n: 1,
                    dec: false
                },
                RowGroup { r0: 4, n: 1, dec: true }
            ]
        );
        assert_eq!(m.dec_rows, 4);
        assert_eq!(&m.pos[..4], [500, 501, 502, 0]);
        // pages: slot 2 first (1 page: 0), then slot 0 (page 1), slot 1 (page 2)
        assert_eq!((s.pages(2), s.pages(0), s.pages(1)), (&[0][..], &[1][..], &[2][..]));
        // ring table of segment 0 (slot 2): slot * 2 + j % 2
        assert_eq!(&m.pt_r[..4], [4, 5, 4, 5]);
        // decode order rows start at max_slots = 4: segment 0 then segment 2 (slot 1)
        assert_eq!(m.pt_g[4 * KPT], 0);
        assert_eq!(m.pt_g[5 * KPT], 2);
        assert_eq!(m.pt_r[5 * KPT + 1], 3);
        assert_eq!(
            (m.dctx.clone(), m.drow0.clone(), m.dnr.clone()),
            (vec![500, 70], vec![0, 203], vec![3, 1])
        );
        assert_eq!((m.dcs_g.clone(), m.dcs_r.clone()), (vec![10, 10], vec![7, 7]));
        assert_eq!(m.pa_segs[1], [3, 200, 0, KPT as i32]);
    }

    #[test]
    fn decode_partials_not_refused_at_segment_boundaries() {
        use ink_cuda::ArenaPlan;
        use ink_model::plan::{Activations, MemConfig};

        fn assert_shape(cap: usize, slot0_pos: usize, pages: usize, gx_full: usize) {
            let c = MemConfig::default();
            let mut p = ArenaPlan::new(usize::MAX);
            let act = Activations::alloc_with_cap(&mut p, &c, cap).expect("unbounded");
            let mut slots = Slots::new(8, pages);
            slots.advance(0, slot0_pos);
            let segs: Vec<SegReq> = (0..8)
                .map(|i| SegReq {
                    slot: i,
                    m: 16,
                    logits: 0,
                })
                .collect();
            let m = build_call(&mut slots, &segs, &lim()).expect("build");
            let n = m.call.iter().filter(|c| c.dec()).count();
            let r = decode_r(&m.call);
            let gx = decode_gx(&m.call, true);
            let gx_r = decode_gx(&m.call, false);
            assert_eq!(gx, gx_full, "global chunk count at cap {cap}");
            for (g, label) in [(gx, "full"), (gx_r, "sliding")] {
                let need = n * 8 * g * 3 * r * 128;
                assert!(
                    need <= act.da_opart_floats,
                    "{label} decode partials refused at cap {cap}: {need} > {}",
                    act.da_opart_floats
                );
            }
        }

        // The regression: a segment of 16 rows starting just below the 98,304 shift boundary (pos0 98,296),
        // ending at or above it: gx 97, which the 96-chunk arena had refused.
        assert_shape(262_144, 98_296, 97 + 7, 97);
        // ...ending at the configured maximum at 524,288 and 1,048,576.
        assert_shape(524_288, 524_288 - 16, 512 + 7, 128);
        assert_shape(1_048_576, 1_048_576 - 16, 1024 + 7, 256);
    }

    #[test]
    fn decode_bounds_and_workers() {
        let c = |pos0, m| CallSeg {
            slot: 0,
            row0: 0,
            m,
            pos0,
            nlog: 0,
        };
        // global chunk 1,024 keys below 98,304: qlast 2000 -> chunks 0..=1
        assert_eq!(decode_gx(&[c(2000, 1)], true), 2);
        // sliding: klo = 2000 - 1023 = 977 -> 977 >> 7 = 7, 2007 >> 7 = 15 -> 9 chunks
        assert_eq!(decode_gx(&[c(2000, 8)], false), 9);
        // 100,000 context: shift 12 -> 100,000 >> 12 = 24 -> 25 chunks
        assert_eq!(decode_gx(&[c(100_000, 1)], true), 25);
        // prefill segments are ignored
        assert_eq!(decode_gx(&[c(5, 100)], true), 0);
        // n = 4, 9 chunks, 74 x 2 = 148 slots: W=1: ceil(32/148)=1 * 9 = 9; W=9: ceil(288/148)=2 * 1 = 2;
        // W=5: 1 * 2 = 2 (first minimum below 2 - 1e-9 wins: W=5 gives ceil(160/148)=2 * 2 = 4) -> W=4: ceil(128/148)=1*3=3,
        // W=9 -> 2 * 1 = 2; W=8: ceil(256/148)=2 * 2 = 4; so best is 9 (t = 2)
        assert_eq!(pick_workers(4, 9, 148), 9);
        // design A: n = 4, 2 chunks: W=1: 1 * ceil(2/4)=1 -> 1; W=2: 1 * ceil(1/4) = 1, not better -> 1
        assert_eq!(pick_workers_warp(4, 2, 148), 1);
        assert_eq!(graph_key(6, &[c(2000, 1), c(10, 8)]), "6|2/9:1,0;8,0;");
        assert_eq!(cache_key(6, &[c(2000, 1), c(10, 8)]), "6|2,9,3");
        assert_eq!(cache_key(6, &[c(90_000, 1), c(10, 8)]), "6|2,9,3");
        // the same rows over the sessions in another layout, and the widest segment's variant
        assert_eq!(cache_key(6, &[c(10, 4), c(90_000, 5)]), "6|2,9,2");
        assert_eq!(cache_key(6, &[c(10, 3), c(90_000, 5)]), "6|2,8,2");
        assert_eq!(cache_key(1, &[c(10, 1), c(10, 1)]), "1|2,2,1");
        assert_eq!(
            [1, 2, 3, 5, 6, 8, 9, 10, 11, 13, 14, 16].map(da_variant),
            [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
        );
        assert_eq!(decode_r(&[c(10, 3), c(90_000, 5)]), 5);
    }

    #[test]
    fn only_decode_only_calls_are_graphed() {
        let c = |m, nlog| CallSeg {
            slot: 0,
            row0: 0,
            m,
            pos0: 100,
            nlog,
        };
        assert!(graphable(&[c(1, 1), c(8, 8), c(MAX_DEC_ROWS, MAX_DEC_ROWS)]));
        // a prefill chunk alone, or riding along with decode rows (mixed call), runs eagerly
        assert!(!graphable(&[c(MAX_DEC_ROWS + 1, 1)]));
        assert!(!graphable(&[c(1, 1), c(8, 8), c(2048, 1)]));
        // a prompt tail of a few rows (logits of its last row) or without logits, too
        assert!(!graphable(&[c(1, 1), c(6, 1)]));
        assert!(!graphable(&[c(3, 0)]));
    }

    #[test]
    fn prefill_items_split_global_keys_and_sort_like_the_cpp() {
        // one prefill segment of 200 rows at position 70,000: 3 * 200 = 600 packed rows -> tiles at 0,128,..,512 (5)
        let call = [CallSeg {
            slot: 0,
            row0: 0,
            m: 200,
            pos0: 70_000,
            nlog: 0,
        }];
        let (a, b, n_far) = pa_items(&call, false, &lim()).unwrap();
        // tile 0: qmax = 70,000 + 127 / 3 = 70,042, b1 = 70,042 / 64 + 1 = 1095; cuts 0,128,..,1024 (step 128 below
        // 1024), then 1024 + 256 = 1280 > b1 -> pieces: 8 of 128 blocks (all pure-FAR: 1024*64+1023 = 66559 <= 70000),
        // then [1024, 1095) (NEAR)
        let t0: Vec<_> = a.iter().zip(&b).filter(|(_, y)| y[3] == 0).collect();
        assert_eq!(t0.len(), 9);
        assert_eq!(n_far, 40);
        // pure-FAR items come first (sorted by first key block descending: [896, 1024) first), NEAR [1024, 1095) after
        assert_eq!(a[0][2], 896);
        assert_eq!(a[n_far][2], 1024);
        assert_eq!(b.iter().filter(|y| y[3] == 4).count(), 9);
        // workspace partial bases: every tile has 9 pieces -> tile k starts at 9 k
        assert!(b.iter().all(|y| y[2] == 9 * y[3] && y[1] == 9));
        // exact FAR/NEAR boundary around first split 8192 (block 128 -> last key 8191, boundary qmin = 8191 + 1024 = 9215)
        let near_edge = [CallSeg {
            slot: 0,
            row0: 0,
            m: 20,
            pos0: 9214,
            nlog: 0,
        }];
        let (_, _, nf0) = pa_items(&near_edge, false, &lim()).unwrap();
        assert_eq!(nf0, 0);
        let far_edge = [CallSeg {
            slot: 0,
            row0: 0,
            m: 20,
            pos0: 9215,
            nlog: 0,
        }];
        let (_, _, nf1) = pa_items(&far_edge, false, &lim()).unwrap();
        assert_eq!(nf1, 1);
        // sliding window: unsplit, one item per tile, heaviest first; b0 = (70,000 - 1023) / 64 = 1077
        let (a, b, nf_swa) = pa_items(&call, true, &lim()).unwrap();
        assert_eq!(nf_swa, 0);
        assert_eq!(a.len(), 5);
        assert!(b.iter().all(|y| y[0] == 0 && y[1] == 1));
        assert_eq!(a.iter().find(|x| x[1] == 0).unwrap()[2], 1077);
    }

    #[test]
    fn swa_scratch_mapping_and_copy_pieces() {
        // 1. Page-aligned prefill (pos0 = 0, m = 4096): 4 scratch pages 0..4; trailing window [3073, 4096) spans
        //    logical pages 3 (tok 1..1024 -> ring page 1) and 4? No: 4096 - 1023 = 3073 -> page 3 offsets 1..1024!
        let mut s = Slots::new(4, 16);
        let lim4 = Limits {
            max_chunk: 4096,
            t_max: 4224,
            swa_scratch_pages: 8,
            ..lim()
        };
        let m = build_call(
            &mut s,
            &[SegReq {
                slot: 2,
                m: 4096,
                logits: 1,
            }],
            &lim4,
        )
        .unwrap();
        assert_eq!(m.pt_r_pf.len(), RING_VISITS * KPT);
        // Visit 0: visit_pages = 4 * 2 = 8, scratch_base = 40 * 8 = 320; logical pages 0..4 -> 320..324
        assert_eq!(&m.pt_r_pf[0..5], [320, 321, 322, 323, 4]);
        // Visit 39: scratch_base = 1 * 8 = 8; logical pages 0..4 -> 8..12
        let v39 = 39 * KPT;
        assert_eq!(&m.pt_r_pf[v39..v39 + 5], [8, 9, 10, 11, 4]);
        // Trailing window [3073, 4096) -> single piece from scratch page 3 into slot 2 ring page 1 (2*2 + 3%2 = 5)
        assert_eq!(
            m.swa_copies,
            [SwaCopyPiece {
                src_scratch: 3,
                dst_ring_page: 5,
                tok_lo: 1,
                tok_hi: 1024,
            }]
        );

        // 2. Unaligned prefill (pos0 = 700, m = 2500 -> end = 3200):
        //    logical page 0 stays on persistent ring (slot 1 -> page 2), scratch pages cover logical pages 1, 2, 3.
        //    Trailing window [2177, 3200) spans logical pages 2 (129..1024 -> ring 2) and 3 (0..128 -> ring 3).
        s.advance(1, 700);
        let m2 = build_call(
            &mut s,
            &[SegReq {
                slot: 1,
                m: 2500,
                logits: 1,
            }],
            &lim4,
        )
        .unwrap();
        assert_eq!(&m2.pt_r_pf[0..5], [2, 320, 321, 322, 2]);
        assert_eq!(
            m2.swa_copies,
            [
                SwaCopyPiece {
                    src_scratch: 1,
                    dst_ring_page: 2,
                    tok_lo: 129,
                    tok_hi: 1024,
                },
                SwaCopyPiece {
                    src_scratch: 2,
                    dst_ring_page: 3,
                    tok_lo: 0,
                    tok_hi: 128,
                },
            ]
        );

        // 3. Unaligned short prefill inside single page (pos0 = 700, m = 300 -> end = 1000): 0 scratch pages, 0 copies!
        let m3 = build_call(
            &mut s,
            &[SegReq {
                slot: 1,
                m: 300,
                logits: 1,
            }],
            &lim4,
        )
        .unwrap();
        assert!(m3.swa_copies.is_empty());
        assert_eq!(&m3.pt_r_pf[0..3], [2, 3, 2]);

        // 4. Decode-only call: pt_r_pf and swa_copies are both empty.
        let m4 = build_call(
            &mut s,
            &[SegReq {
                slot: 1,
                m: 8,
                logits: 8,
            }],
            &lim4,
        )
        .unwrap();
        assert!(m4.pt_r_pf.is_empty());
        assert!(m4.swa_copies.is_empty());
    }

    #[test]
    fn target_photon_coarse_pages_copies_and_truncation() {
        use ink_model::target_photon::{LOSSLESS_VISIT_MASK, Profile, TargetPhotonSpec};
        let spec = TargetPhotonSpec {
            profile: Profile::Lossless,
            visit_mask: LOSSLESS_VISIT_MASK,
            chunk_size: 8,
            w_loc: 1024,
            sink_tokens: 64,
        };
        let mut s = Slots::new_with_tph(4, 32, spec, spec.coarse_pages_cap(32, 4));
        let lim4 = Limits {
            max_chunk: 4096,
            t_max: 4224,
            swa_scratch_pages: 8,
            ..lim()
        };
        // Short prefill (< 1024): 0 coarse pages needed, 0 coarse prefill items
        let m0 = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 500,
                logits: 1,
            }],
            &lim4,
        )
        .unwrap();
        assert_eq!(s.crs_pages(0).len(), 0);
        assert_eq!(m0.pa_tph_coarse, 0);
        assert!(!m0.pa_tph_items.is_empty());
        s.advance(0, 500);

        // Prefill crossing to 4596: end_g(4596) = 446, loc_lo = 3568, coarse_count = 64 + 438 = 502 -> 1 coarse page
        let m1 = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 4096,
                logits: 1,
            }],
            &lim4,
        )
        .unwrap();
        assert_eq!(s.crs_pages(0), [0]);
        assert_eq!(m1.pa_tph_coarse, 0); // pos0 = 500 < 1024 -> 0 coarse items during this chunk's attention
        assert_eq!(m1.pt_tph_pf.len(), 3 * KPT);
        // tph_copies preserves [3568, 4596): page 3 [496..1024) + page 4 [0..500)
        assert_eq!(
            m1.tph_copies,
            [
                SwaCopyPiece {
                    src_scratch: 2,
                    dst_ring_page: 1,
                    tok_lo: 496,
                    tok_hi: 1024,
                },
                SwaCopyPiece {
                    src_scratch: 3,
                    dst_ring_page: 0,
                    tok_lo: 0,
                    tok_hi: 500,
                },
            ]
        );
        s.advance(0, 4096);
        s.set_tph_done_g(0, spec.end_g(4596) as u32);

        // Next prefill at pos0 = 4596 sees coarse items + local items sharing the same tile IDs
        let m2 = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 2048,
                logits: 1,
            }],
            &lim4,
        )
        .unwrap();
        assert!(m2.pa_tph_coarse > 0);
        assert!(m2.pa_tph_items.len() > m2.pa_tph_coarse);

        // Decode chunks calculation
        let (mc, mt) = decode_tph_chunks(
            &[CallSeg {
                slot: 0,
                row0: 0,
                m: 16,
                pos0: 1_048_500,
                nlog: 16,
            }],
            spec,
        );
        assert_eq!(mc, 32); // 130,998 coarse slots -> shift 12 -> 32 chunks
        assert!((40..=42).contains(&mt));

        // Truncate back to 500 releases coarse page and clamps done_g to 0
        s.truncate(0, 500).unwrap();
        assert_eq!(s.crs_pages(0).len(), 0);
        assert_eq!(s.tph_done_g()[0], 0);
    }

    #[test]
    fn nsa_paged_kv_slots_prefill_splits_and_decode_chunks() {
        use ink_model::nsa_kv::NsaKvSpec;
        let spec = NsaKvSpec::try_new(16, 32, 128, 512, true).expect("valid nsa spec");
        let mut s = Slots::new_with_nsa(4, 32, spec, spec.coarse_pages_cap(32, 4));
        let lim4 = Limits {
            max_chunk: 4096,
            t_max: 4224,
            swa_scratch_pages: 8,
            ..lim()
        };
        // Short prefill (< 1024): zero coarse, zero sparse, exact local only.
        let m0 = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 1040,
                logits: 1,
            }],
            &lim4,
        )
        .unwrap();
        assert_eq!(m0.pa_tph_coarse, 0);
        assert!(m0.pa_nsa_sparse_items.is_empty());
        assert_eq!(m0.pt_tph_pf.len(), FULL_VISITS * KPT);
        s.advance(0, 1040);
        s.set_tph_done_g(0, spec.end_g(1040) as u32);

        // Sink-only boundary (pos0 = 1040): end_g=1 <= sink_g=4 -> exact BF16 sparse items > 0, coarse items == 0!
        let m1 = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 2048,
                logits: 1,
            }],
            &lim4,
        )
        .unwrap();
        assert_eq!(m1.pa_tph_coarse, 0);
        assert!(!m1.pa_nsa_sparse_items.is_empty());
        s.advance(0, 2048);
        s.set_tph_done_g(0, spec.end_g(3088) as u32);

        // Far-chunk regime (pos0 = 3088, n_far = 125 > k_far = 32): coarse + sparse + local all share tile IDs.
        let m2 = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 2048,
                logits: 1,
            }],
            &lim4,
        )
        .unwrap();
        assert!(m2.pa_tph_coarse > 0);
        assert!(!m2.pa_nsa_sparse_items.is_empty());
        assert_eq!(m2.pa_nsa_sparse_items.len(), m2.pa_nsa_sparse_items2.len());
        // Every sparse item has split_idx == n_crs and splits >= 3 (coarse + sparse + local).
        for sp2 in &m2.pa_nsa_sparse_items2 {
            assert!(sp2[0] >= 1);
            assert!(sp2[1] >= 3);
        }

        // Decode chunks at 1M tokens: coarse (65,527 < 65,536 -> shift 10 -> 64 chunks) + local (9) + sparse (6 for 4+32 anc + 128 supp)
        let (mc, ms, mg, mt) = decode_nsa_chunks(
            &[CallSeg {
                slot: 0,
                row0: 0,
                m: 16,
                pos0: 1_048_500,
                nlog: 16,
            }],
            spec,
        );
        assert_eq!(mg, 0);
        assert_eq!(mc, 64);
        assert_eq!(ms, 6);
        assert_eq!(mt, mc + ms + 9);

        // Truncate releases coarse pages and resets done_g cleanly.
        s.truncate(0, 500).unwrap();
        assert_eq!(s.crs_pages(0).len(), 0);
        assert_eq!(s.tph_done_g()[0], 0);
    }

    #[test]
    fn nsa_bounded_asymkv_ring_bounds_host_and_coarse_pages_to_1m() {
        use ink_model::nsa_kv::NsaKvSpec;
        let spec = NsaKvSpec::try_new_with_gist(16, 64, 128, 512, true, 512, 16).expect("valid bounded gist spec");
        let max_slots = 2;
        let phys_pages = max_slots * spec.host_pages_per_slot();
        let logical_pages = 260;
        let phys_crs = spec.coarse_pages_cap(phys_pages, max_slots);
        let mut s = Slots::new_with_nsa_logical(max_slots, phys_pages, logical_pages, spec, phys_crs);
        let lim4 = Limits {
            max_chunk: 2048,
            t_max: 2112,
            swa_scratch_pages: 8,
            pa_items_cap: 16_384,
            pa_partials_cap: 16_384,
            pa_tiles_cap: 512,
            ..lim()
        };

        // Prefill 64K tokens in 2K chunks on slot 0 using only `host_pages_per_slot = 23` physical host pages!
        let mut pos = 0usize;
        let mut saw_gist_items = false;
        while pos < 65_536 {
            let m = build_call(
                &mut s,
                &[SegReq {
                    slot: 0,
                    m: 2048,
                    logits: 1,
                }],
                &lim4,
            )
            .expect("bounded ring prefill must never exhaust pages");
            if spec.gist_count(pos) > 0 {
                assert!(
                    !m.pa_nsa_gist_items.is_empty(),
                    "expected gist prefill items at pos={pos}"
                );
                assert_eq!(m.pa_nsa_gist_items.len(), m.pa_nsa_gist_items2.len());
                saw_gist_items = true;
            } else {
                assert!(
                    m.pa_nsa_gist_items.is_empty(),
                    "expected no gist items before eviction at pos={pos}"
                );
            }
            // Host page table never touches page 0 (exact BF16 sink) when wrapping!
            let p0 = s.pages(0)[0];
            assert_eq!(m.pt_g[0], p0);
            if s.pages(0).len() == spec.host_pages_per_slot() {
                for j in 1..64 {
                    assert_ne!(m.pt_g[j], p0, "ring must never recycle dedicated sink page 0 at j={j}");
                }
            }
            pos += 2048;
            s.advance(0, 2048);
            s.set_tph_done_g(0, spec.end_g(pos) as u32);
            s.set_nsa_evict_g(0, spec.evict_g(pos) as u32);
        }
        assert!(saw_gist_items);
        // Physical host pages and coarse pages stay strictly capped at ring sizes!
        assert_eq!(s.pages(0).len(), spec.host_pages_per_slot());
        assert_eq!(s.crs_pages(0).len(), spec.crs_ring_len());
        // Slot 1 still has its full independent physical page budget free, while logical `free_pages()` tracks
        // `logical_pages - ceil(pos / PAGE)` so `adapter::check_pages()` stays in exact lockstep with `ink-sched`.
        assert_eq!(s.phys_free_pages(), spec.host_pages_per_slot());
        assert_eq!(s.free_pages(), logical_pages - 64);
        assert_eq!(s.free_crs_pages(), spec.crs_ring_len());

        // Decode chunks at 1M include `mg = 2` gist partials (512 / 256).
        let (mc, ms, mg, mt) = decode_nsa_chunks(
            &[CallSeg {
                slot: 0,
                row0: 0,
                m: 16,
                pos0: 1_048_500,
                nlog: 16,
            }],
            spec,
        );
        assert_eq!(mg, 2);
        assert_eq!(mt, mc + ms + mg + 9);

        // Truncating into evicted gist history is rejected, while truncating within active window or to 0 succeeds.
        assert!(s.truncate(0, 1024).is_err());
        assert!(s.truncate(0, pos - 64).is_ok());
        assert_eq!(s.free_pages(), logical_pages - 64);
        assert!(s.truncate(0, 0).is_ok());
        assert_eq!(s.nsa_evict_g()[0], spec.sink_g() as u32);
        assert_eq!(s.phys_free_pages(), phys_pages);
        assert_eq!(s.free_pages(), logical_pages);
    }

    #[test]
    fn nsa_dsa_exact_spans_mark_only_off_task_coarse_tiles_sink_only() {
        let spec = NsaKvSpec::try_new(8, 120, 64, 512, true).expect("valid nsa spec");
        let mut s = Slots::new_with_nsa(2, 64, spec, 16);
        let lim4 = Limits {
            max_chunk: 4096,
            t_max: 4224,
            swa_scratch_pages: 8,
            pa_items_cap: 16_384,
            pa_partials_cap: 16_384,
            pa_tiles_cap: 512,
            ..lim()
        };
        // Advance slot 0 to pos0 = 8,192 so `has_coarse` is true (`n_far = 888 > k_far = 120`).
        let m0 = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 4096,
                logits: 1,
            }],
            &lim4,
        )
        .expect("chunk 0");
        assert!(m0.pa_nsa_sparse_items.iter().all(|it| it[2] == 0));
        s.advance(0, 4096);
        let _ = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 4096,
                logits: 1,
            }],
            &lim4,
        )
        .expect("chunk 1");
        s.advance(0, 4096);

        // Exact spans cover front [0, 4096), one middle needle [9000, 9200), and tail [12000, 16384).
        s.set_dsa_exact_spans(0, Some(Arc::from([(0, 4096), (9000, 9200), (12_000, 16_384)])));
        let m2 = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 4096,
                logits: 1,
            }],
            &lim4,
        )
        .expect("chunk 2");
        assert!(!m2.pa_nsa_sparse_items.is_empty());
        let exact_cnt = m2.pa_nsa_sparse_items.iter().filter(|it| it[2] == 0).count();
        let fast_cnt = m2.pa_nsa_sparse_items.iter().filter(|it| it[2] == 1).count();
        assert!(
            exact_cnt > 0,
            "needle [9000, 9200) and tail [12000, 12288) must stay exact"
        );
        assert!(fast_cnt > exact_cnt, "off-task middle tiles must be marked sink_only=1");
        for it in &m2.pa_nsa_sparse_items {
            let r0 = it[1] as usize;
            let q_lo = 8192 + r0 / 3;
            let q_hi = 8192 + (r0 + 127).min(3 * 4096 - 1) / 3 + 1;
            let overlaps = (q_lo < 9200 && q_hi > 9000) || q_hi > 12_000;
            assert_eq!(it[2] == 0, overlaps, "mismatch at tile [{q_lo}, {q_hi})");
        }

        // Clearing or resetting restores all tiles to sink_only=0.
        s.reset(0);
        assert!(s.dsa_exact_spans(0).is_none());
    }

    #[test]
    fn nsa_dsa_pin_pages_never_collide_with_host_ring_up_to_1m() {
        let spec = NsaKvSpec::try_new_with_gist_pin(16, 64, 64, 512, true, 512, 16, 4).expect("valid pinned spec");
        assert_eq!(spec.host_pages_per_slot(), 1 + 4 + (16 + 6)); // 27 physical pages/slot
        let phys_pages = 2 * spec.host_pages_per_slot();
        let logical_pages = 1024;
        let mut s = Slots::new_with_nsa_logical(2, phys_pages, logical_pages, spec, 2 * spec.crs_ring_len());
        let lim4 = Limits {
            max_chunk: 4096,
            t_max: 4224,
            swa_scratch_pages: 8,
            pa_items_cap: 16_384,
            pa_partials_cap: 16_384,
            pa_tiles_cap: 512,
            ..lim()
        };
        let pinned_logical = [3u32, 19, 64, 511];
        s.set_dsa_pin_plan(0, Some(Arc::from(pinned_logical)), Some(Arc::from([192i32, 1216, 4096, 32704])));
        // Advance past ring wrap (64K tokens -> 64 logical pages > 22-page ring).
        s.advance(0, 64 * 1024);
        let m = build_call(
            &mut s,
            &[SegReq {
                slot: 0,
                m: 1,
                logits: 1,
            }],
            &lim4,
        )
        .expect("decode at 64K");
        assert_eq!(s.pages(0).len(), spec.host_pages_per_slot());
        let sink_phys = m.pt_g[0];
        let pin_phys: Vec<i32> = pinned_logical.iter().map(|&j| m.pt_g[j as usize]).collect();
        // Every pinned logical page maps to a distinct physical page, disjoint from sink page 0.
        for (i, &pp) in pin_phys.iter().enumerate() {
            assert_ne!(pp, sink_phys, "pinned page {i} collided with sink page 0");
            for (k, &pp2) in pin_phys.iter().enumerate() {
                if i != k {
                    assert_ne!(pp, pp2, "pinned pages {i} and {k} collided");
                }
            }
        }
        // Check EVERY non-pinned logical page across the full 1M context [1..KPT): zero collisions with sink or pins.
        for j in 1..KPT {
            if pinned_logical.contains(&(j as u32)) {
                continue;
            }
            let p = m.pt_g[j];
            assert_ne!(p, sink_phys, "logical page {j} collided with sink page 0");
            assert!(!pin_phys.contains(&p), "logical page {j} collided with a pinned page");
        }
        // Resetting clears pins and frees all physical pages.
        s.reset(0);
        assert!(s.dsa_pin_pages(0).is_empty());
        assert!(s.dsa_pin_chunks(0).is_empty());
        assert_eq!(s.phys_free_pages(), phys_pages);
        assert_eq!(s.free_pages(), logical_pages);
    }
}
