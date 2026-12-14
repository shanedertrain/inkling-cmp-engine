//! Opt-in 3-branch NSA Paged-KV v2 specification (per-KV-head Quest `{k_mid, k_rad}` HBM index + exact BF16 sink +
//! zero-copy PCIe exact BF16 gather + masked FP8 coarse fallback) for frozen Inkling-2-Mini.
//!
//! All 8 global visits (`g0..g7`) store a `1/C` FP8 E4M3 `{k_mean, v_mean, k_mid, k_rad}` coarse+Quest index in GPU
//! HBM (`~2.0 GiB / 1M` tokens at `C = 16`, a `16x` HBM reduction), an exact BF16 2-page local ring (`w_loc = 1,024`,
//! bit-exact below `1,024` tokens), a per-`(slot, head)` 4-way set-associative HBM hot-chunk cache (`8 KiB` per line at
//! `C = 16`), and a per-head contiguous exact BF16 backing store in NUMA-pinned `CU_MEMHOSTALLOC_DEVICEMAP` host memory
//! for zero-copy GPU gather.

use crate::error::{Result, invalid};
use crate::plan::{FULL_VISITS, PAGE_ELEMS};

/// Exact local window length (`1,024` tokens, matching Inkling-2-Mini's `REL_EXT = 1,024` relative bias extent).
pub const W_LOC: usize = 1024;
/// Initial exact BF16 sink tokens always included in Branch B (`[0..SINK_TOKENS)`).
pub const SINK_TOKENS: usize = 64;
/// Maximum total anchor-row exact BF16 chunks per KV head (sink + far) in decode and prefill.
pub const MAX_ANCHOR_TOPK: usize = 128;
/// Disjoint speculative supplementary exact BF16 far chunks selected for verify rows `1..R-1` (`R > 1`).
pub const SPEC_SUPP_TOPK: usize = 128;
/// Maximum total selected exact BF16 chunks per KV head in decode (`sink + anchor_far + spec_supp <= 256`).
pub const MAX_DECODE_TOPK: usize = MAX_ANCHOR_TOPK + SPEC_SUPP_TOPK;
/// Maximum total selected exact BF16 chunks per `(tile, KV head)` in prefill (matches decode `128`).
pub const PREFILL_TOPK: usize = 128;
/// Associativity of the per-`(slot, head)` GPU HBM hot-chunk cache.
pub const CACHE_WAYS: usize = 4;
/// Chunks processed per sparse decode attention partial.
pub const SPARSE_CHUNKS_PER_PARTIAL: usize = 32;
/// Maximum bounded AsymKV Tier-2 gist centroids per `(slot, visit, KV head)`.
pub const MAX_GIST_BUDGET: usize = 2048;
/// Staging slack appended to `gist_budget` so GPU `evict_to_gist_kernel` merges `B + 64 -> B` strictly in-place.
pub const GIST_BATCH_SLOTS: usize = 64;
/// Gist centroids processed per decode attention partial (`256` -> `2` partials at `B = 512`, `4` at `B = 1024`).
pub const GIST_PER_PARTIAL: usize = 256;
/// Extra ring pages reserved in the pinned host ring beyond `active_pages` to cover alignment + prefill write-ahead.
pub const HOST_RING_SLACK_PAGES: usize = 6;
/// Maximum dedicated non-recycled logical `1,024`-token host pages pinned by PHOTON-DSA per slot in Bounded AsymKV.
pub const MAX_PIN_PAGES: usize = 4;
/// Maximum exact chunk IDs pinned by PHOTON-DSA per slot in Bounded AsymKV (`48 x 16 = 768` tok at `C=16`).
pub const MAX_PIN_CHUNKS: usize = 48;

/// Verified NSA Paged-KV configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NsaKvSpec {
    /// Tokens per coarse chunk (`8` or `16`; default `16`).
    pub chunk_size: usize,
    /// Far exact BF16 chunks selected per KV head per step (`1..=128`, clamped to `128 - sink_g`; default `64`).
    pub topk: usize,
    /// Exact local window length (`1,024`).
    pub w_loc: usize,
    /// Exact initial BF16 sink tokens (`64`).
    pub sink_tokens: usize,
    /// Maximum pinned host backing RAM budget in GiB (safety ceiling on `--kv-pages`).
    pub host_gib: usize,
    /// Persistent GPU HBM hot-chunk cache budget in MiB.
    pub hbm_cache_mib: usize,
    /// Whether unselected far chunks contribute via the FP8 `{k_mean, v_mean}` fallback branch (recommended true).
    pub coarse_fallback: bool,
    /// Bounded AsymKV Tier-2 BF16 gist centroids per `(slot, visit, KV head)` (`0` = disabled; `64..=2048`, mult of 64).
    pub gist_budget: usize,
    /// Active `1,024`-token exact Quest/host pages retained before eviction into Tier-2 gist (`0` = immediate eviction
    /// when `gist_budget > 0`, or unbounded when `gist_budget == 0`).
    pub active_pages: usize,
    /// Dedicated non-recycled `1,024`-token host pages per slot for PHOTON-DSA eviction pinning (`0` = disabled,
    /// `1..=MAX_PIN_PAGES` when `gist_budget > 0`).
    pub pin_pages: usize,
}

impl NsaKvSpec {
    /// Validates and constructs an [`NsaKvSpec`] without Tier-2 gist eviction (`gist_budget = 0`, `active_pages = 0`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Invalid`] if any parameter is out of its supported range.
    pub fn try_new(
        chunk_size: usize,
        topk: usize,
        host_gib: usize,
        hbm_cache_mib: usize,
        coarse_fallback: bool,
    ) -> Result<Self> {
        Self::try_new_with_gist(chunk_size, topk, host_gib, hbm_cache_mib, coarse_fallback, 0, 0)
    }

    /// Validates and constructs an [`NsaKvSpec`] with optional Bounded AsymKV Tier-2 gist eviction.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Invalid`] if any parameter is out of its supported range.
    pub fn try_new_with_gist(
        chunk_size: usize,
        topk: usize,
        host_gib: usize,
        hbm_cache_mib: usize,
        coarse_fallback: bool,
        gist_budget: usize,
        active_pages: usize,
    ) -> Result<Self> {
        Self::try_new_with_gist_pin(
            chunk_size,
            topk,
            host_gib,
            hbm_cache_mib,
            coarse_fallback,
            gist_budget,
            active_pages,
            0,
        )
    }

    /// Validates and constructs an [`NsaKvSpec`] with optional Bounded AsymKV Tier-2 gist eviction and
    /// PHOTON-DSA exact-page pinning (`pin_pages` in `0..=MAX_PIN_PAGES`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelError::Invalid`] if any parameter is out of its supported range.
    #[expect(clippy::too_many_arguments, reason = "explicit spec constructor")]
    pub fn try_new_with_gist_pin(
        chunk_size: usize,
        topk: usize,
        host_gib: usize,
        hbm_cache_mib: usize,
        coarse_fallback: bool,
        gist_budget: usize,
        active_pages: usize,
        pin_pages: usize,
    ) -> Result<Self> {
        if chunk_size != 8 && chunk_size != 16 {
            return Err(invalid(
                "nsa-paged-kv",
                format!("chunk_size must be 8 or 16, got {chunk_size}"),
            ));
        }
        if topk == 0 || topk > MAX_ANCHOR_TOPK {
            return Err(invalid(
                "nsa-paged-kv",
                format!("topk must be in 1..={MAX_ANCHOR_TOPK}, got {topk}"),
            ));
        }
        if host_gib == 0 {
            return Err(invalid("nsa-paged-kv", "host_gib must be >= 1"));
        }
        if hbm_cache_mib < 16 {
            return Err(invalid(
                "nsa-paged-kv",
                format!("hbm_cache_mib must be >= 16, got {hbm_cache_mib}"),
            ));
        }
        if gist_budget > 0 {
            if !(64..=MAX_GIST_BUDGET).contains(&gist_budget) || !gist_budget.is_multiple_of(64) {
                return Err(invalid(
                    "nsa-paged-kv",
                    format!("gist_budget must be 0 or a multiple of 64 in 64..={MAX_GIST_BUDGET}, got {gist_budget}"),
                ));
            }
            if pin_pages > MAX_PIN_PAGES {
                return Err(invalid(
                    "nsa-paged-kv",
                    format!("pin_pages must be in 0..={MAX_PIN_PAGES}, got {pin_pages}"),
                ));
            }
            if pin_pages > 0 && active_pages > 0 {
                let cpp = 1024 / chunk_size;
                let kf = topk.min(MAX_ANCHOR_TOPK - SINK_TOKENS / chunk_size);
                if active_pages * cpp <= kf {
                    return Err(invalid(
                        "nsa-paged-kv",
                        format!(
                            "pin_pages ({pin_pages}) with active_pages={active_pages} needs active_pages*(1024/C) > topk ({kf}), or active_pages=0"
                        ),
                    ));
                }
            }
        } else if active_pages > 0 || pin_pages > 0 {
            return Err(invalid(
                "nsa-paged-kv",
                format!("active_pages ({active_pages}) / pin_pages ({pin_pages}) require gist_budget > 0"),
            ));
        }
        Ok(Self {
            chunk_size,
            topk,
            w_loc: W_LOC,
            sink_tokens: SINK_TOKENS,
            host_gib,
            hbm_cache_mib,
            coarse_fallback,
            gist_budget,
            active_pages,
            pin_pages,
        })
    }

    /// Whether Bounded AsymKV Tier-2 gist eviction is active.
    #[must_use]
    pub const fn gist_enabled(self) -> bool {
        self.gist_budget > 0
    }

    /// Per-`(slot, visit, head)` stride of the gist buffers (`gist_budget + GIST_BATCH_SLOTS` when enabled, else `0`).
    #[must_use]
    pub const fn gist_stride(self) -> usize {
        if self.gist_budget > 0 {
            self.gist_budget + GIST_BATCH_SLOTS
        } else {
            0
        }
    }

    /// Physical host ring length (excluding dedicated sink page `0`) when Tier-2 gist eviction is active (`0` when disabled).
    #[must_use]
    pub const fn host_ring_len(self) -> usize {
        if self.gist_budget == 0 {
            0
        } else if self.active_pages == 0 {
            4
        } else {
            self.active_pages + HOST_RING_SLACK_PAGES
        }
    }

    /// Maximum physical host pages needed per slot when Tier-2 gist eviction is active (`1` sink page + `pin_pages` + `host_ring_len`).
    #[must_use]
    pub const fn host_pages_per_slot(self) -> usize {
        if self.gist_budget == 0 {
            0
        } else {
            1 + self.pin_pages + self.host_ring_len()
        }
    }

    /// Maximum physical coarse HBM pages needed per slot when Tier-2 gist eviction is active (`0` when disabled).
    #[must_use]
    pub const fn crs_ring_len(self) -> usize {
        if self.gist_budget == 0 {
            0
        } else {
            let cpp = self.chunks_per_page();
            ((self.active_pages + 5) * cpp).div_ceil(1024) + 2
        }
    }

    /// Number of chunk groups `[0 .. end_g)` aged out of the exact local window before position `pos`.
    #[must_use]
    pub const fn end_g(self, pos: usize) -> usize {
        if pos >= self.w_loc {
            (pos - self.w_loc) / self.chunk_size
        } else {
            0
        }
    }

    /// Number of initial exact BF16 sink chunk groups (`sink_tokens / chunk_size`: `4` at `C=16`, `8` at `C=8`).
    #[must_use]
    pub const fn sink_g(self) -> usize {
        self.sink_tokens / self.chunk_size
    }

    /// Exclusive upper bound on chunk groups `[sink_g .. evict_g)` evicted into the Tier-2 Bounded AsymKV gist bank.
    ///
    /// When `gist_budget == 0`, always returns `sink_g()` (zero eviction). When `active_pages > 0`, `evict_g - sink_g`
    /// advances in multiples of `chunks_per_page()` (`64` at `C=16`, `128` at `C=8`) so active far scans stay aligned
    /// to `BK = 64` and `16`-row MMA tiles and never straddle a `1,024`-chunk coarse page boundary.
    #[must_use]
    pub const fn evict_g(self, pos: usize) -> usize {
        let sg = self.sink_g();
        if self.gist_budget == 0 {
            return sg;
        }
        let eg = self.end_g(pos);
        if eg <= sg {
            return sg;
        }
        if self.active_pages == 0 {
            return eg;
        }
        let cpp = self.chunks_per_page();
        let keep = self.active_pages * cpp;
        let far = eg - sg;
        if far <= keep {
            sg
        } else {
            let evict_far = ((far - keep) / cpp) * cpp;
            sg + evict_far
        }
    }

    /// Zero-based coarse-pool start index of active (non-evicted) far chunks (`evict_g(pos) - sink_g`).
    #[must_use]
    pub const fn start_far(self, pos: usize) -> usize {
        self.evict_g(pos).saturating_sub(self.sink_g())
    }

    /// Number of active (non-evicted) far chunks `[evict_g(pos) .. end_g(pos))` eligible for Branch B Quest & Branch C-Active.
    #[must_use]
    pub const fn active_far_chunks(self, pos: usize) -> usize {
        self.end_g(pos).saturating_sub(self.evict_g(pos))
    }

    /// Number of live BF16 centroids in the Tier-2 Bounded AsymKV gist bank at position `pos` (`min(B, start_far(pos))`).
    #[must_use]
    pub const fn gist_count(self, pos: usize) -> usize {
        if self.gist_budget == 0 {
            0
        } else {
            let evicted = self.start_far(pos);
            if evicted < self.gist_budget {
                evicted
            } else {
                self.gist_budget
            }
        }
    }

    /// Number of decode attention partials for the Tier-2 Bounded AsymKV gist bank at position `pos`.
    #[must_use]
    pub const fn gist_partials_at(self, pos: usize) -> usize {
        let ng = self.gist_count(pos);
        if ng == 0 { 0 } else { ng.div_ceil(GIST_PER_PARTIAL) }
    }

    /// Maximum decode attention partials for the Tier-2 Bounded AsymKV gist bank.
    #[must_use]
    pub const fn gist_partials_cap(self) -> usize {
        if self.gist_budget == 0 {
            0
        } else {
            self.gist_budget.div_ceil(GIST_PER_PARTIAL)
        }
    }

    /// Effective anchor far-chunk top-K cap (`min(topk, MAX_ANCHOR_TOPK - sink_g)`).
    #[must_use]
    pub const fn k_far(self) -> usize {
        let cap = MAX_ANCHOR_TOPK - self.sink_g();
        if self.topk < cap { self.topk } else { cap }
    }

    /// Maximum total exact BF16 chunks selected per KV head (`sink_g + k_far + SPEC_SUPP_TOPK <= 256`).
    #[must_use]
    pub const fn max_sel(self) -> usize {
        self.sink_g() + self.k_far() + SPEC_SUPP_TOPK
    }

    /// Effective selected exact BF16 chunk count per KV head at position `pos` (sink + active far).
    #[must_use]
    pub const fn k_eff(self, pos: usize) -> usize {
        let eg = self.end_g(pos);
        let sg = self.sink_g();
        if eg <= sg {
            return eg;
        }
        let avail = sg + self.active_far_chunks(pos);
        let ms = self.max_sel();
        if avail < ms { avail } else { ms }
    }

    /// Number of sparse decode attention partials at position `pos` (anchor partials + dedicated spec-supp partials).
    #[must_use]
    pub const fn sparse_partials_at(self, pos: usize) -> usize {
        let eg = self.end_g(pos);
        if eg == 0 {
            return 0;
        }
        let sg = self.sink_g();
        if eg <= sg {
            return eg.div_ceil(SPARSE_CHUNKS_PER_PARTIAL);
        }
        let n_act = self.active_far_chunks(pos);
        let kf = self.k_far();
        let n_pin_cap = if self.pin_pages > 0 && self.evict_g(pos) > sg {
            MAX_PIN_CHUNKS
        } else {
            0
        };
        let n_eff = n_act + n_pin_cap;
        let k_anc = sg + if n_eff < kf { n_eff } else { kf };
        let n_anc = k_anc.div_ceil(SPARSE_CHUNKS_PER_PARTIAL);
        let rem = n_act.saturating_sub(kf);
        let k_supp = if rem < SPEC_SUPP_TOPK { rem } else { SPEC_SUPP_TOPK };
        let n_supp = if k_supp > 0 {
            k_supp.div_ceil(SPARSE_CHUNKS_PER_PARTIAL)
        } else {
            0
        };
        n_anc + n_supp
    }

    /// Number of compressed far chunks `[sink_g .. end_g)` stored 0-based in FP8 coarse+Quest pools at position `pos`.
    #[must_use]
    pub const fn num_far_chunks(self, pos: usize) -> usize {
        self.end_g(pos).saturating_sub(self.sink_g())
    }

    /// Number of FP8 coarse+Quest slots populated for `end_g` chunk groups (0-based far chunks only; sink is BF16).
    #[must_use]
    pub const fn coarse_count_from_end_g(self, end_g: usize) -> usize {
        end_g.saturating_sub(self.sink_g())
    }

    /// Number of FP8 coarse+Quest slots populated at position `pos`.
    #[must_use]
    pub const fn coarse_count(self, pos: usize) -> usize {
        self.coarse_count_from_end_g(self.end_g(pos))
    }

    /// Target-PHOTON-equivalent coarse count (`tph::calc_coarse_count`) matching unmodified `tph::decode_local_kernel`'s
    /// partial base offset `nch_c`.
    #[must_use]
    pub const fn tph_coarse_count(self, pos: usize) -> usize {
        let eg = self.end_g(pos);
        let sg = self.sink_g();
        if eg <= sg {
            eg * self.chunk_size
        } else {
            self.sink_tokens + (eg - sg)
        }
    }

    /// First exact local key position retained uncompressed at position `pos`.
    #[must_use]
    pub const fn loc_lo(self, pos: usize) -> usize {
        self.end_g(pos) * self.chunk_size
    }

    /// Chunks per `1,024`-token logical global page (`64` at `C = 16`, `128` at `C = 8`).
    #[must_use]
    pub const fn chunks_per_page(self) -> usize {
        1024 / self.chunk_size
    }

    /// Contiguous bytes of one per-head exact BF16 chunk (`[2 (K,V)][C][128]` bf16 = `8 KiB` at `C = 16`).
    #[must_use]
    pub const fn head_chunk_bytes(self) -> usize {
        2 * self.chunk_size * 128 * 2
    }

    /// Coarse HBM page count guaranteed never to exhaust before `num_pages` logical pages across `max_slots`.
    ///
    /// When Bounded AsymKV Tier-2 gist eviction is active (`gist_budget > 0`), each slot recycles a fixed ring of
    /// `crs_ring_len()` coarse HBM pages, so total HBM coarse pages stays strictly `O(max_slots * crs_ring_len())`.
    #[must_use]
    pub const fn coarse_pages_cap(self, num_pages: usize, max_slots: usize) -> usize {
        if self.gist_budget > 0 {
            max_slots * self.crs_ring_len()
        } else {
            num_pages.div_ceil(self.chunk_size) + max_slots
        }
    }

    /// Total GPU HBM bytes required by the Bounded AsymKV Tier-2 gist bank across `max_slots` (`0` when disabled).
    #[must_use]
    pub const fn gist_hbm_bytes(self, max_slots: usize) -> u64 {
        if self.gist_budget == 0 {
            return 0;
        }
        let stride = self.gist_stride() as u64;
        let slots = max_slots as u64;
        let visits = FULL_VISITS as u64;
        let kv_bf16 = visits * slots * 8 * stride * 128 * 2 * 2;
        let mass_f32 = visits * slots * 8 * stride * 4 * 2;
        let knorm_f16 = slots * 8 * stride * 128 * 2;
        kv_bf16 + mass_f32 + knorm_f16
    }

    /// Power-of-two number of 4-way sets per `(slot, KV head)` in the persistent GPU HBM hot-chunk cache (`4..=2048`).
    #[must_use]
    pub fn cache_sets_per_head(self, max_slots: usize) -> usize {
        let heads = max_slots.max(1) * 8;
        let budget_bytes = self.hbm_cache_mib * (1 << 20);
        let max_lines_per_head = budget_bytes / (heads * self.head_chunk_bytes());
        let raw_sets = (max_lines_per_head / CACHE_WAYS).clamp(4, 2048);
        1usize << raw_sets.ilog2()
    }

    /// Persistent 4-way cache lines per `(slot, KV head)` (`cache_sets_per_head * CACHE_WAYS`).
    #[must_use]
    pub fn cache_lines_per_head(self, max_slots: usize) -> usize {
        self.cache_sets_per_head(max_slots) * CACHE_WAYS
    }

    /// Exact pinned host backing bytes required for `num_pages` logical global pages (all 8 visits, BF16 K+V).
    #[must_use]
    pub const fn host_pool_bytes(self, num_pages: usize) -> u64 {
        (num_pages as u64) * (FULL_VISITS as u64) * 2 * (PAGE_ELEMS as u64) * 2
    }

    /// Configured host RAM cap in bytes.
    #[must_use]
    pub const fn host_cap_bytes(self) -> u64 {
        (self.host_gib as u64) << 30
    }

    /// Maximum sparse decode attention partials per KV head (`ceil((sink_g + k_far) / 32) + ceil(SPEC_SUPP_TOPK / 32)`).
    #[must_use]
    pub const fn sparse_partials(self) -> usize {
        (self.sink_g() + self.k_far()).div_ceil(SPARSE_CHUNKS_PER_PARTIAL)
            + SPEC_SUPP_TOPK.div_ceil(SPARSE_CHUNKS_PER_PARTIAL)
    }

    /// `log2(C)` logit weight added to pooled coarse keys in log2 softmax space.
    #[must_use]
    pub fn log2_c(self) -> f32 {
        (self.chunk_size as f32).log2()
    }

    /// Effective GPU HBM bytes per logical global page (`4` FP8 coarse arrays across `8` visits / `C` = `2 MiB` at `C=16`).
    #[must_use]
    pub const fn effective_hbm_page_bytes(self) -> u64 {
        let four_fp8_visit_pages = 4u64 * (PAGE_ELEMS as u64);
        ((FULL_VISITS as u64) * four_fp8_visit_pages).div_ceil(self.chunk_size as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_parameters_and_geometry() {
        let s = NsaKvSpec::try_new(16, 64, 128, 512, true).expect("valid NSA spec");
        assert_eq!(s.head_chunk_bytes(), 8_192);
        assert_eq!(s.chunks_per_page(), 64);
        assert_eq!(s.sink_g(), 4);
        assert_eq!(s.k_far(), 64);
        assert_eq!(s.max_sel(), 196);
        assert_eq!(s.log2_c(), 4.0);
        assert_eq!(s.sparse_partials(), 7);
        assert_eq!(s.effective_hbm_page_bytes(), 2 << 20);
        assert_eq!(s.host_pool_bytes(1024), 32 << 30);
        assert_eq!(s.cache_sets_per_head(16), 128);
        assert_eq!(s.cache_lines_per_head(16), 512);
        assert_eq!(s.cache_sets_per_head(2), 1024);

        let s128 = NsaKvSpec::try_new(16, 128, 128, 512, true).expect("valid K=128 spec");
        assert_eq!(s128.k_far(), 124);
        assert_eq!(s128.max_sel(), 256);

        assert!(NsaKvSpec::try_new(12, 64, 128, 512, true).is_err());
        assert!(NsaKvSpec::try_new(16, 0, 128, 512, true).is_err());
        assert!(NsaKvSpec::try_new(16, 129, 128, 512, true).is_err());
        assert!(NsaKvSpec::try_new(16, 64, 0, 512, true).is_err());
        assert!(NsaKvSpec::try_new(16, 64, 128, 8, true).is_err());
    }

    #[test]
    fn exact_short_window_and_1m_counts() {
        let s = NsaKvSpec::try_new(16, 64, 128, 512, true).expect("valid NSA spec");
        assert_eq!(s.end_g(0), 0);
        assert_eq!(s.end_g(1023), 0);
        assert_eq!(s.end_g(1039), 0);
        assert_eq!(s.coarse_count(1023), 0);
        assert_eq!(s.k_eff(1023), 0);
        assert_eq!(s.loc_lo(1023), 0);
        assert_eq!(s.num_far_chunks(1088), 0);
        assert_eq!(s.coarse_count(1088), 0);
        assert_eq!(s.tph_coarse_count(1088), 64);
        assert_eq!(s.k_eff(1088), 4);
        assert_eq!(s.end_g(1104), 5);
        assert_eq!(s.num_far_chunks(1104), 1);
        assert_eq!(s.coarse_count(1104), 1);
        assert_eq!(s.k_eff(1104), 5);
        assert_eq!(s.num_far_chunks(1_048_576), 65_468);
        assert_eq!(s.coarse_count(1_048_576), 65_468);
        assert_eq!(s.k_eff(1_048_576), 196);
        assert_eq!(s.evict_g(1_048_576), s.sink_g());
        assert_eq!(s.gist_count(1_048_576), 0);
        assert_eq!(s.gist_hbm_bytes(16), 0);
    }

    #[test]
    fn bounded_asymkv_gist_geometry_and_alignment() {
        // Hybrid NSA + Bounded AsymKV: C=16, active_pages=16 (16K exact Quest window), B=512 BF16 gists.
        let s = NsaKvSpec::try_new_with_gist(16, 64, 128, 512, true, 512, 16).expect("valid bounded gist spec");
        assert!(s.gist_enabled());
        assert_eq!(s.gist_stride(), 576);
        assert_eq!(s.host_ring_len(), 22);
        assert_eq!(s.host_pages_per_slot(), 23);
        assert_eq!(s.crs_ring_len(), 4);
        assert_eq!(s.coarse_pages_cap(16_384, 4), 16);
        assert_eq!(s.gist_partials_cap(), 2);

        // Below 16K + 1024 + 64 + 1024 -> zero evictions, bit-exact parity with unbounded NSA v2.
        assert_eq!(s.evict_g(16_384), 4);
        assert_eq!(s.start_far(16_384), 0);
        assert_eq!(s.gist_count(16_384), 0);

        // First aligned eviction step: far >= keep (1024) + cpp (64) => far = 1088 => end_g = 1092 => pos = 1024 + 1092*16 = 18_496.
        assert_eq!(s.evict_g(18_495), 4);
        assert_eq!(s.evict_g(18_496), 68);
        assert_eq!(s.start_far(18_496), 64);
        assert_eq!(s.start_far(18_496) % 64, 0);
        assert_eq!(s.active_far_chunks(18_496), 1024);
        assert_eq!(s.gist_count(18_496), 64);
        assert_eq!(s.gist_partials_at(18_496), 1);

        // At 1M tokens: active far stays strictly bounded in [1024..1088), gist_count saturates at 512, alignment holds.
        let sf = s.start_far(1_048_576);
        assert_eq!(sf % 64, 0);
        assert!((1024..1088).contains(&s.active_far_chunks(1_048_576)));
        assert_eq!(s.gist_count(1_048_576), 512);
        assert_eq!(s.gist_partials_at(1_048_576), 2);
        assert_eq!(
            s.start_far(1_048_576) + s.active_far_chunks(1_048_576),
            s.num_far_chunks(1_048_576)
        );

        // Pure Bounded AsymKV (active_pages = 0): every far chunk evicted immediately, active_far = 0.
        let pure = NsaKvSpec::try_new_with_gist(16, 64, 128, 512, true, 512, 0).expect("valid pure gist spec");
        assert_eq!(pure.active_far_chunks(65_536), 0);
        assert_eq!(pure.evict_g(65_536), pure.end_g(65_536));
        assert_eq!(pure.gist_count(65_536), 512);
        assert_eq!(pure.k_eff(65_536), pure.sink_g());
        assert_eq!(pure.host_pages_per_slot(), 5);

        // Invalid gist parameters rejected cleanly.
        assert!(NsaKvSpec::try_new_with_gist(16, 64, 128, 512, true, 32, 0).is_err());
        assert!(NsaKvSpec::try_new_with_gist(16, 64, 128, 512, true, 100, 0).is_err());
        assert!(NsaKvSpec::try_new_with_gist(16, 64, 128, 512, true, 4096, 0).is_err());
        assert!(NsaKvSpec::try_new_with_gist(16, 64, 128, 512, true, 0, 16).is_err());
    }
}
