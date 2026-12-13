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
}

impl NsaKvSpec {
    /// Validates and constructs an [`NsaKvSpec`].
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
        Ok(Self {
            chunk_size,
            topk,
            w_loc: W_LOC,
            sink_tokens: SINK_TOKENS,
            host_gib,
            hbm_cache_mib,
            coarse_fallback,
        })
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

    /// Effective selected exact BF16 chunk count per KV head at position `pos` (sink + far).
    #[must_use]
    pub const fn k_eff(self, pos: usize) -> usize {
        let eg = self.end_g(pos);
        let ms = self.max_sel();
        if eg < ms { eg } else { ms }
    }

    /// Number of sparse decode attention partials at position `pos` (anchor partials + dedicated spec-supp partials).
    #[must_use]
    pub const fn sparse_partials_at(self, pos: usize) -> usize {
        let eg = self.end_g(pos);
        if eg == 0 {
            return 0;
        }
        let anc_cap = self.sink_g() + self.k_far();
        let k_anc = if eg < anc_cap { eg } else { anc_cap };
        let n_anc = k_anc.div_ceil(SPARSE_CHUNKS_PER_PARTIAL);
        let rem = eg.saturating_sub(anc_cap);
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
    #[must_use]
    pub const fn coarse_pages_cap(self, num_pages: usize, max_slots: usize) -> usize {
        num_pages.div_ceil(self.chunk_size) + max_slots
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
    }
}
