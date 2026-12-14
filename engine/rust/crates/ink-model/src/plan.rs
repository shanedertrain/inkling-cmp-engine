//! The device memory plan: exact arena sizing and the activation, KV and workspace buffers of [`Activations`].
//!
//! [`Activations`] is generic over [`Alloc`] so that one function makes the plan both on the device ([`Arena`],
//! typed [`DevBuf`]s) and on the host ([`ArenaPlan`], offsets only: exact `arena_bytes()`, tests and the arena map
//! without a GPU).
//!
//! Lifetime-disjoint per-visit scratch buffers share a single `scratch_pool` allocation (overlays A/B/C/D):
//! - Overlay A (Phase 1 `attn_in` / Phase 4 `glue_mid` / Head): `ar_out`, `mg_out`, `mg_tmp`, `gin`, `gd`, `gd32`,
//!   `y`, `h32`, `ax_work`.
//! - Overlay B (Phase 2 `proj`+`qkv_post`+`rel_logits`, then Phase 3a `decode_attn`): `rel_logits` at offset 0,
//!   followed by Phase 2 (`qkvf_pf`, `qproj`, `rproj`, `kdyn`, `vdyn`, `k`, `v`, `kx_work`, `vx_work`) aliased with
//!   Phase 3a (`da_opart`, `da_ml`).
//! - Overlay C (Phase 3b `prefill_attn`): `pa_ws`.
//! - Overlay D (Phase 5 `moe`+`glue_end`): `rlog`, `mh`, `my`, `mx_work`.

use bytemuck::Pod;
use ink_cuda::{Arena, ArenaPlan, Bf16, CudaError, DevBuf};

use crate::dims::{
    DECODE_SHIFT12_CTX, DREL, GATE_RANK, H, HD, INTER, KD, KVH, LOOP_END, LOOP_START, MAX_DEC_ROWS, MAX_SESSION_TOKENS,
    NEXP, NH, NLAYERS, NVISITS, QD, REL_EXT, TOPK, VOCAB, VOCAB_PAD,
};
use crate::weights::WEIGHTS_BYTES_ESTIMATE;

/// Alignment of every arena region and overlay sub-buffer, in bytes.
const ALIGN: usize = 256;
/// Pages of slack the page-table stride carries over the ceiling: the same 8 pages the old 264 stride had over
/// its 256 pages for the 262,144-token default.
pub const KPT_SLACK_PAGES: usize = 8;
/// The one page-table row stride: the ceiling's pages (1,048,576 tokens = 1,024 pages of 1,024) plus the same 8
/// pages of slack the old 264 stride carried over its 256, i.e. 1,032. Every page-table user (the arena plan,
/// Meta's page-table building, the forward engine and the kernel call sites) takes this one derived value.
pub const KPT: usize = MAX_SESSION_TOKENS / 1024 + KPT_SLACK_PAGES;
/// Conv-state row stride: k 1024 | v 1024 | attn 2304 | mlp 2304 (`glue::SLD`).
pub const SLD: usize = 6656;
/// Elements of one KV page: 8 heads x 1,024 tokens x 128.
pub const PAGE_ELEMS: usize = KVH * 1024 * HD;
/// Sliding-window visits (rings per slot).
pub const RING_VISITS: usize = 40;
/// Persistent sliding-window ring pages per slot and visit (2,048 tokens >= WINDOW 1,024 + MAX_DEC_ROWS 16).
pub const PERSIST_RING_PAGES: usize = 2;
/// Compact `convx` commit-tail rows reserved per slot (`MAX_DEC_ROWS` = 16; prefill segments only save their last 3).
pub const CONV_TAIL_ROWS_PER_SLOT: usize = 16;
/// Full-attention visits (global pool layers).
pub const FULL_VISITS: usize = 8;
/// Feature tiles per expert item (`moedev::FT`: 2,304 / 64 / 4).
pub const MOE_FT: usize = 9;
/// Token rows per prefill_moe CTA tile (`pmoe::BN`).
pub const MOE_BN: usize = 128;
/// Feature tiles per expert item for decode (`moedev::FT_DEC`: 2,304 / 64 / 2, WARPS = 4 decode).
pub const MOE_DEC_FT: usize = 18;
/// Token rows per decode MoE CTA tile (`pmoe::BN_DEC`).
pub const MOE_DEC_BN: usize = 16;
/// Decode rows per call projected through the fused weight (`kFusedRows`: rows of `qkvf`).
pub const FUSED_ROWS: usize = 128;
/// Columns of the fused projection output (`kFusedCols`): q | gate | r | sink | k + k_dyn | v + v_dyn.
pub const FUSED_COLS: usize = 2 * QD + NH * DREL + NH + 2 * (KD + 32);
/// Routed rows per block of the prefill routing build (`pglue::kBuildRows`).
pub const MOE_BUILD_ROWS: usize = 128;
/// `kLtWorkspace`: the cuBLASLt workspace of split-K GEMM plans (G1: the decode gate-down shape), 16 MB.
pub const LT_WORKSPACE: usize = 16 << 20;
/// Global prefill-attention key splits per row tile for a session of `max_session_tokens` tokens, mirroring the
/// cut rule of `engine::meta::pa_items` (an 8,192-key step below 64K, 16,384 below 128K, 32,768 beyond): 16 pieces
/// at 262,144 keys, 24 at 524,288, 40 at the 1,048,576 ceiling.
pub fn pa_pieces_cap(max_session_tokens: usize) -> usize {
    const SB: usize = 8192 / 64;
    let step = |x: usize| {
        if x < 8 * SB {
            SB
        } else if x < 16 * SB {
            2 * SB
        } else {
            4 * SB
        }
    };
    let b1 = (max_session_tokens.max(1) - 1) / 64 + 1;
    let mut pushes = 0usize;
    let mut x = 0usize;
    while x < b1 {
        if x > 0 {
            pushes += 1;
        }
        x += step(x);
    }
    pushes + 1
}
/// Cap on global prefill-attention splits per row tile at a configured maximum session length (one extra split
/// over the derived maximum, the 17 over 16 the current plan carries at 262,144).
pub fn pa_max_splits_cap(max_session_tokens: usize) -> usize {
    pa_pieces_cap(max_session_tokens) + 1
}
/// Cap on prefill-attention items per row tile at a configured maximum session length (the derived pieces plus
/// 8, the 24 the current plan carries at 262,144).
pub fn pa_items_per_tile_cap(max_session_tokens: usize) -> usize {
    pa_pieces_cap(max_session_tokens) + 8
}
/// Key chunks of decode attention over every segment `chunk_shift_for` and `MAX_DEC_ROWS` allow at or below the
/// configured maximum session length, including the segment's rows: the shift-10 range (segment first position
/// below 98,304, ending at most at `98_303 + MAX_DEC_ROWS - 1`) and the shift-12 range (ending at the configured
/// maximum). 100 is the pre-change size kept so the default arena does not shrink.
pub fn decode_chunks_cap(max_session_tokens: usize) -> usize {
    let shift10_end = (DECODE_SHIFT12_CTX - 1 + MAX_DEC_ROWS - 1).min(max_session_tokens.saturating_sub(1));
    let shift10 = (shift10_end >> 10) + 1;
    let shift12 = if max_session_tokens > DECODE_SHIFT12_CTX {
        ((max_session_tokens - 1) >> 12) + 1
    } else {
        0
    };
    // 100 is the pre-change size kept so the default arena does not shrink.
    shift10.max(shift12).max(100)
}
/// Prefill-attention split-partial floats of the engine's variant: `pfa::ws_floats_per_partial<4, 2>()` = 8 KV
/// heads x 4 warps x 32 x (64 x 2 + 4 x 2).
pub const PA_WS_FLOATS_PER_PARTIAL: usize = 8 * 4 * 32 * (64 * 2 + 4 * 2);
/// `sizeof(pmoe::Item)`, `sizeof(pfa::Seg)`, `sizeof(int4)`: four ints each.
pub const INT4_BYTES: usize = 16;
/// Slack added to exact `ArenaPlan::used()` for weight alignment / rounding (actual alignment gaps < 256 KiB).
pub const ARENA_SLACK_BYTES: usize = 16 << 20;

/// The effective maximum session length when a start-up configures none: the production default.
pub const DEFAULT_MAX_SESSION_TOKENS: usize = 262_144;

/// Target-PHOTON KV pool parameters for [`MemConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetPhotonPlan {
    /// Number of compressed global visits (`1..=8`).
    pub n_comp: usize,
    /// Coarse KV pool pages allocated per compressed visit.
    pub num_crs_pages: usize,
}

/// NSA Paged-KV pool parameters for [`MemConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NsaKvPlan {
    /// Tokens per chunk (`8` or `16`).
    pub chunk_size: usize,
    /// Far exact BF16 chunks selected per KV head per step (`1..=128`, clamped to `128 - sink_g`).
    pub topk: usize,
    /// Maximum total exact BF16 chunks selected per KV head (`sink_g + k_far <= 128`).
    pub max_sel: usize,
    /// Coarse FP8 HBM pages allocated per global visit (`8` visits total).
    pub num_crs_pages: usize,
    /// Number of 4-way sets per `(slot, KV head)` in the GPU HBM hot-chunk cache (power of two).
    pub cache_sets_per_head: usize,
    /// Total persistent 4-way cache lines per `(slot, KV head)` (`cache_sets_per_head * 4`).
    pub cache_lines_per_head: usize,
    /// Bounded AsymKV Tier-2 BF16 gist centroids per `(slot, visit, KV head)` (`0` = disabled).
    pub gist_budget: usize,
    /// Per-`(slot, visit, KV head)` buffer stride (`gist_budget + 64` when enabled, else `0`).
    pub gist_stride: usize,
    /// Active `1,024`-token exact Quest/host pages retained before eviction into Tier-2 gist (`0` when disabled or pure gist).
    pub active_pages: usize,
}

/// Sizes that shape the plan (`EngineConfig`; defaults as in `ink_rt.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemConfig {
    /// Sessions with state on the card.
    pub max_slots: usize,
    /// Global KV pages of 1,024 tokens.
    pub num_pages: usize,
    /// Rows per forward call.
    pub t_max: usize,
    /// Rows per prefill segment (`max_chunk`).
    pub max_chunk: usize,
    /// Rows whose logits one call can return.
    pub logit_rows_max: usize,
    /// Store global-layer K/V cache in FP8 E4M3 (1 byte/elem instead of 2; SWA rings stay bf16).
    pub kv_fp8: bool,
    /// MoE routed experts per token (`8` or `16`; default `8`).
    pub moe_topk: usize,
    /// Opt-in Frozen-Backbone Target-PHOTON KV compression plan (`None` = disabled).
    pub tph: Option<TargetPhotonPlan>,
    /// Opt-in 3-branch NSA Paged-KV plan (`None` = disabled; mutually exclusive with `tph`).
    pub nsa: Option<NsaKvPlan>,
}

impl Default for MemConfig {
    fn default() -> Self {
        MemConfig {
            max_slots: 8,
            num_pages: 256,
            t_max: 2048 + 64,
            max_chunk: 2048,
            logit_rows_max: 128,
            kv_fp8: false,
            moe_topk: TOPK,
            tph: None,
            nsa: None,
        }
    }
}

/// `moedev::items_bound`.
pub fn moe_items_bound(rows: usize) -> usize {
    MOE_FT * (rows / MOE_BN + 1 + NEXP.min(rows))
}

/// `moedev::dec_items_bound`: tight upper bound on decode MoE items (`FT_DEC` x `ceil(cnt[e] / BN_DEC)`).
pub fn moe_dec_items_bound(rows: usize) -> usize {
    let k = NEXP.min(rows);
    MOE_DEC_FT * (k + (rows - k) / MOE_DEC_BN)
}

impl MemConfig {
    /// Exact arena bytes from a dry-run [`ArenaPlan`] over weights estimate, [`Activations`], [`GateTailW`],
    /// `rel_proj_t`, plus [`ARENA_SLACK_BYTES`].
    pub fn arena_bytes(&self) -> usize {
        self.arena_bytes_capped(DEFAULT_MAX_SESSION_TOKENS)
    }

    /// As [`MemConfig::arena_bytes`], over `max_session_tokens`-sized page tables, decode-partials buffers and
    /// prefill-attention workspace (the >16 MiB buffers must scale with the configured cap, not the model ceiling).
    pub fn arena_bytes_capped(&self, max_session_tokens: usize) -> usize {
        let mut plan = ArenaPlan::new(usize::MAX);
        plan.take(WEIGHTS_BYTES_ESTIMATE, "weights")
            .expect("unbounded ArenaPlan cannot exhaust");
        Activations::alloc_with_cap(&mut plan, self, max_session_tokens).expect("unbounded ArenaPlan cannot exhaust");
        let looped: Vec<bool> = (0..NLAYERS).map(|l| (LOOP_START..LOOP_END).contains(&l)).collect();
        GateTailW::alloc(&mut plan, &looped).expect("unbounded ArenaPlan cannot exhaust");
        for _ in 0..NLAYERS {
            plan.take(REL_EXT * DREL * 2, "rel_proj_t")
                .expect("unbounded ArenaPlan cannot exhaust");
        }
        plan.used() + ARENA_SLACK_BYTES
    }

    /// Persistent sliding-window ring pages per slot and visit (fixed at 2 pages = 2,048 tokens, independent of
    /// `max_chunk`).
    pub fn ring_pages(&self) -> usize {
        PERSIST_RING_PAGES
    }

    /// Shared per-visit sliding-window scratch pages for prefill chunks (reused across all 40 SWA visits).
    /// Each prefill segment of `m` rows needs at most `ceil(m / 1,024)` scratch pages; across up to `max_slots`
    /// segments totaling at most `t_max` rows, total scratch pages <= `t_max / 1,024 + max_slots`.
    pub fn swa_scratch_pages(&self) -> usize {
        self.t_max / 1024 + self.max_slots
    }

    /// Rows per visit stored in the compact `convx` commit-tail buffer (`max_slots * 16`).
    pub fn conv_tail_rows(&self) -> usize {
        self.max_slots * CONV_TAIL_ROWS_PER_SLOT
    }

    /// Prefill-attention split workspace (`pa_ws_bytes_for(t_max)`), at the production default of 262,144 keys.
    pub fn pa_ws_bytes(&self) -> usize {
        self.pa_ws_bytes_capped(DEFAULT_MAX_SESSION_TOKENS)
    }

    /// Prefill-attention split workspace for a configured maximum session length (tiles x the derived per-tile
    /// split cap; the derived cap is one over the max pieces, the 17 over 16 at 262,144).
    pub fn pa_ws_bytes_capped(&self, max_session_tokens: usize) -> usize {
        (3 * self.t_max / 128 + 2) * pa_max_splits_cap(max_session_tokens) * PA_WS_FLOATS_PER_PARTIAL * 4
    }

    /// Prefill-attention tile bound (`pa_tiles_cap_`).
    pub fn pa_tiles_cap(&self) -> usize {
        self.max_slots * (3 * self.t_max / 128 + 2)
    }

    /// Prefill-attention item bound (`pa_items_cap_`), at the production default of 262,144 keys.
    pub fn pa_items_cap(&self) -> usize {
        self.pa_items_cap_capped(DEFAULT_MAX_SESSION_TOKENS)
    }

    /// Prefill-attention item bound for a configured maximum session length (tiles x the derived per-tile cap).
    pub fn pa_items_cap_capped(&self, max_session_tokens: usize) -> usize {
        self.pa_tiles_cap() * pa_items_per_tile_cap(max_session_tokens)
    }
}

/// Where the plan's buffers come from: the device arena or host bookkeeping.
pub trait Alloc {
    /// A region of `T` elements.
    type Buf<T: Pod>;
    /// Takes `n` elements of `T` at the next 256-byte boundary, named `name` in the arena map.
    ///
    /// # Errors
    ///
    /// [`CudaError::ArenaExhausted`] when it does not fit.
    fn take<T: Pod>(&mut self, n: usize, name: &str) -> Result<Self::Buf<T>, CudaError>;

    /// Typed sub-region of `n` elements of `T` at `byte_off` inside an already-allocated byte pool.
    ///
    /// # Errors
    ///
    /// [`CudaError::Bounds`] when the range overflows `base` or violates alignment.
    fn sub<T: Pod>(&self, base: &Self::Buf<u8>, byte_off: usize, n: usize) -> Result<Self::Buf<T>, CudaError>;
}

impl Alloc for Arena {
    type Buf<T: Pod> = DevBuf<T>;
    fn take<T: Pod>(&mut self, n: usize, name: &str) -> Result<DevBuf<T>, CudaError> {
        Arena::take(self, n, name)
    }
    fn sub<T: Pod>(&self, base: &DevBuf<u8>, byte_off: usize, n: usize) -> Result<DevBuf<T>, CudaError> {
        let bytes = n.checked_mul(size_of::<T>()).ok_or_else(|| CudaError::Bounds {
            what: "scratch sub",
            detail: "byte size overflow".into(),
        })?;
        let end = byte_off.checked_add(bytes).ok_or_else(|| CudaError::Bounds {
            what: "scratch sub",
            detail: "byte offset overflow".into(),
        })?;
        base.slice(byte_off..end)?.cast::<T>()
    }
}

impl Alloc for ArenaPlan {
    /// The byte offset.
    type Buf<T: Pod> = usize;
    fn take<T: Pod>(&mut self, n: usize, name: &str) -> Result<usize, CudaError> {
        let bytes = n.checked_mul(size_of::<T>()).ok_or_else(|| CudaError::ArenaExhausted {
            what: name.to_owned(),
            need: usize::MAX,
            cap: self.cap(),
        })?;
        ArenaPlan::take(self, bytes, name)
    }
    fn sub<T: Pod>(&self, base: &usize, byte_off: usize, n: usize) -> Result<usize, CudaError> {
        let _bytes = n.checked_mul(size_of::<T>()).ok_or_else(|| CudaError::Bounds {
            what: "scratch sub",
            detail: "byte size overflow".into(),
        })?;
        base.checked_add(byte_off).ok_or_else(|| CudaError::Bounds {
            what: "scratch sub",
            detail: "offset overflow".into(),
        })
    }
}

/// Bump helper for laying out non-overlapping buffers within one lifetime overlay of `scratch_pool`.
#[derive(Clone, Copy)]
struct Overlay {
    off: usize,
}

impl Overlay {
    fn new() -> Self {
        Self { off: 0 }
    }

    fn alloc<T: Pod>(&mut self, n: usize) -> usize {
        let start = self.off.next_multiple_of(ALIGN);
        self.off = start + n * size_of::<T>();
        start
    }

    fn bytes(self) -> usize {
        self.off
    }
}

/// Device buffers allocated only when opt-in Target-PHOTON KV compression is enabled.
#[allow(missing_docs)]
pub struct TargetPhotonBuffers<A: Alloc> {
    /// Distilled `TFINKPH1` MlpPooler payload (`6.13 MiB`, all 64 global heads).
    pub weights: A::Buf<u8>,
    /// Paged coarse K/V pools `[n_comp][num_crs_pages][PAGE_ELEMS * elem]`.
    pub crs_kpool: A::Buf<u8>,
    pub crs_vpool: A::Buf<u8>,
    /// Persistent local rings `[n_comp][max_slots][2]` + shared `[swa_scratch_pages]` K/V (`PAGE_ELEMS * elem`).
    pub loc_kring: A::Buf<u8>,
    pub loc_vring: A::Buf<u8>,
    /// Coarse page table: call-order rows `[0, S)`, decode-order rows `[max_slots, max_slots + n_dec)`, `[2 max_slots][KPT]`.
    pub pt_crs: A::Buf<i32>,
    /// Per-compressed-visit local page table for prefill-carrying calls (`[n_comp][max_slots][KPT]`).
    pub pt_loc_pf: A::Buf<i32>,
    /// Per-slot pooled chunk watermarks (`[2 * max_slots]`): `[0..max_slots)` pre-call watermark, `[max_slots..2*max_slots)`
    /// post-pre-pool watermark (`end_g(pos0)` for active segments) for post-attention prefill pooling.
    pub done_g: A::Buf<u32>,
    /// Per-call-segment start position (`pos0`, `[max_slots]`) and end position (`pos0 + m`, `[max_slots]`).
    pub seg_pos0: A::Buf<i32>,
    pub seg_end: A::Buf<i32>,
    /// Decode-order slot indices (`[max_slots]`), aligned with `da_ctx`.
    pub da_slot: A::Buf<i32>,
    /// Prefill-attention work items and arrival counters for compressed global visits.
    pub pa_cnt: A::Buf<i32>,
    pub pa_items: A::Buf<u8>,
    pub pa_items2: A::Buf<u8>,
}

/// Device buffers allocated only when Bounded AsymKV Tier-2 gist eviction is enabled (`gist_budget > 0`).
#[allow(missing_docs)]
pub struct NsaGistBuffers<A: Alloc> {
    /// Per-`(visit, slot, KV head)` BF16 gist keys `[8][max_slots][8][gist_stride][128]`.
    pub gist_k: A::Buf<Bf16>,
    /// Per-`(visit, slot, KV head)` BF16 gist values `[8][max_slots][8][gist_stride][128]`.
    pub gist_v: A::Buf<Bf16>,
    /// Per-`(visit, slot, KV head)` FP32 token mass `[8][max_slots][8][gist_stride]`.
    pub gist_m: A::Buf<f32>,
    /// Per-`(visit, slot, KV head)` FP32 `log2(mass)` attention bias `[8][max_slots][8][gist_stride]`.
    pub gist_log2m: A::Buf<f32>,
    /// Shared per-visit scratch of unit-normalized FP16 keys `[max_slots][8][gist_stride][128]` for GPU cosine merges.
    pub gist_knorm: A::Buf<u16>,
    /// Dual-watermark evicted chunk counts `[2 * max_slots]` (mirrors `done_g`).
    pub evict_done_g: A::Buf<u32>,
    /// Prefill gist split work items (`[pa_tiles_cap]` int4 pairs).
    pub pa_gist_items: A::Buf<u8>,
    pub pa_gist_items2: A::Buf<u8>,
    /// PHOTON-DSA pinned chunk IDs per slot (`[max_slots][MAX_PIN_CHUNKS]`, sorted ascending).
    pub pin_cid: A::Buf<i32>,
    /// PHOTON-DSA pinned chunk count per slot (`[max_slots]`, `0` when disabled/unused).
    pub pin_cnt: A::Buf<i32>,
}

/// Device buffers allocated only when opt-in 3-branch NSA Paged-KV is enabled (`0` arena bytes when disabled).
#[allow(missing_docs)]
pub struct NsaKvBuffers<A: Alloc> {
    /// Paged FP8 E4M3 coarse+Quest index `[8][num_crs_pages][PAGE_ELEMS]` (`k_mean`, `v_mean`, `k_mid`, `k_rad`).
    pub crs_kpool: A::Buf<u8>,
    pub crs_vpool: A::Buf<u8>,
    pub crs_kmin: A::Buf<u8>,
    pub crs_kmax: A::Buf<u8>,
    /// Persistent exact BF16 local rings `[8][max_slots][2]` + shared `[swa_scratch_pages]` K/V.
    pub loc_kring: A::Buf<Bf16>,
    pub loc_vring: A::Buf<Bf16>,
    /// Per-`(slot, head)` 4-way HBM hot-chunk cache + `max_sel` overflow lines `[max_slots][8][lines+max_sel][head_chunk_bytes]`.
    pub hbm_cache: A::Buf<u8>,
    /// Per-`(slot, head)` persistent cache tags `[max_slots][8][cache_lines_per_head]` (`u64::MAX` = empty).
    pub cache_tags: A::Buf<u64>,
    /// Per-`(slot, head)` 4-way LRU rotation state `[max_slots][8][cache_sets_per_head]`.
    pub cache_lru: A::Buf<u32>,
    /// Coarse page table `[2 * max_slots][KPT]` (call-order + decode-order).
    pub pt_crs: A::Buf<i32>,
    /// Per-global-visit local page table for prefill-carrying calls `[8][max_slots][KPT]`.
    pub pt_loc_pf: A::Buf<i32>,
    /// Dual-watermark pooled chunk counts `[2 * max_slots]`.
    pub done_g: A::Buf<u32>,
    /// Call-order segment start (`pos0`) and end (`pos0 + m`) positions (`[max_slots]`).
    pub seg_pos0: A::Buf<i32>,
    pub seg_end: A::Buf<i32>,
    /// Decode-order slot indices (`[max_slots]`), aligned with `da_ctx`.
    pub da_slot: A::Buf<i32>,
    /// Decode Quest per-`(slot, head, r*3+gh)` ordered u32 max score `[max_slots][8][48]` (zeroed between steps).
    pub row_max: A::Buf<u32>,
    /// Decode per-`(slot, head)` selected sorted chunk IDs `[max_slots][8][128]`.
    pub sel_cid: A::Buf<i32>,
    /// Decode per-`(slot, head)` selected HBM cache/overflow line index | `NEED_COPY_BIT` `[max_slots][8][128]`.
    pub sel_loc: A::Buf<u32>,
    /// Decode per-`(slot, head)` effective selected chunk count `[max_slots][8]`.
    pub sel_cnt: A::Buf<i32>,
    /// Prefill per-`(tile, head)` selected sorted chunk IDs `[pa_tiles_cap][8][128]`.
    pub pf_sel_cid: A::Buf<i32>,
    /// Prefill per-`(tile, head)` effective selected chunk count `[pa_tiles_cap][8]`.
    pub pf_sel_cnt: A::Buf<i32>,
    /// Prefill-attention work items, sparse items, and arrival counters.
    pub pa_cnt: A::Buf<i32>,
    pub pa_items: A::Buf<u8>,
    pub pa_items2: A::Buf<u8>,
    pub pa_sparse_items: A::Buf<u8>,
    pub pa_sparse_items2: A::Buf<u8>,
    /// Maximum far-chunk capacity per slot for aliasing `score_buf` (`ordered u16 [max_slots][8][max_chunks]`) in `da_opart`.
    pub max_chunks_per_slot: usize,
    /// Optional Bounded AsymKV Tier-2 gist bank (`None` when `gist_budget == 0`: zero arena bytes).
    pub gist: Option<NsaGistBuffers<A>>,
}

/// Every buffer of `Engine::alloc`. Persistent buffers are taken directly from `ar`; lifetime-disjoint per-visit
/// scratch buffers are typed views into `scratch_pool`.
#[allow(missing_docs)]
pub struct Activations<A: Alloc> {
    pub kpool: A::Buf<u8>,
    pub vpool: A::Buf<u8>,
    /// Persistent SWA rings `[RING_VISITS][max_slots][2]` followed contiguously by `[swa_scratch_pages]` K pages.
    pub kring: A::Buf<Bf16>,
    /// Persistent SWA rings `[RING_VISITS][max_slots][2]` followed contiguously by `[swa_scratch_pages]` V pages.
    pub vring: A::Buf<Bf16>,
    pub conv: A::Buf<Bf16>,
    /// Compact per-visit commit-tail buffer: `[NVISITS][conv_tail_rows * SLD]` bf16 (SLD-packed by kind).
    pub convx: A::Buf<Bf16>,
    pub ids: A::Buf<i32>,
    pub pos: A::Buf<i32>,
    pub seg: A::Buf<i32>,
    pub row0: A::Buf<i32>,
    pub slot: A::Buf<i32>,
    pub len: A::Buf<i32>,
    pub cnt: A::Buf<i32>,
    pub logit_rows: A::Buf<i32>,
    pub pt_g: A::Buf<i32>,
    pub pt_r: A::Buf<i32>,
    /// Per-visit SWA page table for prefill-carrying calls (`[RING_VISITS][nseg][stride]`).
    pub pt_r_pf: A::Buf<i32>,
    pub hid: [A::Buf<Bf16>; 2],
    pub blk: [A::Buf<Bf16>; 4],
    pub msrc: [A::Buf<Bf16>; 2],
    pub msgs: A::Buf<f32>,
    pub lt_ws: A::Buf<u8>,
    pub xq: A::Buf<Bf16>,
    pub xk: A::Buf<Bf16>,
    pub xv: A::Buf<Bf16>,
    pub xm: A::Buf<Bf16>,
    pub qkvf: A::Buf<Bf16>,
    pub q: A::Buf<Bf16>,
    pub rel: A::Buf<Bf16>,
    pub sink: A::Buf<Bf16>,
    pub gate: A::Buf<Bf16>,
    pub attn: A::Buf<Bf16>,
    pub partial: A::Buf<f32>,
    /// Current-visit router indices and weights (`[t_max][TOPK]`).
    pub ridx: A::Buf<i32>,
    pub rw: A::Buf<f32>,
    pub m_arow13: A::Buf<i32>,
    pub m_arow2: A::Buf<i32>,
    pub m_orow: A::Buf<i32>,
    pub m_gamma: A::Buf<f32>,
    pub m_items_cap: usize,
    pub m_nitems: A::Buf<i32>,
    pub m_cntb: A::Buf<i32>,
    pub m_baseb: A::Buf<i32>,
    /// `pmoe::Item` x `m_items_cap` (raw bytes).
    pub m_items13: A::Buf<u8>,
    pub m_items2: A::Buf<u8>,
    pub pa_tiles_cap: usize,
    pub pa_items_cap: usize,
    pub pa_cnt: A::Buf<i32>,
    /// `pfa::Seg` x slots (raw bytes).
    pub pa_segs: A::Buf<u8>,
    /// `int4` x 2 x `pa_items_cap` (raw bytes).
    pub pa_items: A::Buf<u8>,
    pub pa_items2: A::Buf<u8>,
    pub da_ctx: A::Buf<i32>,
    pub da_row0: A::Buf<i32>,
    pub da_cs: A::Buf<i32>,
    pub da_nrows: A::Buf<i32>,
    pub hrows: A::Buf<Bf16>,
    pub feats: A::Buf<Bf16>,
    pub amax: A::Buf<i32>,
    /// The allow-masks of a call's constrained rows, back to back, `VOCAB.div_ceil(32)` words each: bit `v % 32` of
    /// word `v / 32` (`mask_rows_kernel`); at most one mask per logit row.
    pub allow: A::Buf<u32>,
    /// `mask_rows_kernel`'s row list: `logit_rows_max` logit rows, then the mask index of each.
    pub allow_rows: A::Buf<i32>,
    pub logits: A::Buf<f32>,
    /// Shared pool backing the lifetime-disjoint per-visit scratch overlays below.
    pub scratch_pool: A::Buf<u8>,
    // --- Overlay A: attn_in / glue_mid / head ---
    pub ar_out: A::Buf<f32>,
    pub mg_out: A::Buf<f32>,
    pub mg_tmp: [A::Buf<f32>; 2],
    pub gin: A::Buf<Bf16>,
    pub gd: A::Buf<Bf16>,
    pub gd32: A::Buf<f32>,
    pub y: A::Buf<Bf16>,
    pub h32: A::Buf<f32>,
    pub ax_work: A::Buf<Bf16>,
    // --- Overlay B: proj + qkv_post + rel_logits (B1) / decode_attn (B2) ---
    pub rel_logits: A::Buf<Bf16>,
    /// Fused prefill QKV projection output (`[t_max][FUSED_COLS]` bf16).
    pub qkvf_pf: A::Buf<Bf16>,
    pub qproj: A::Buf<Bf16>,
    pub rproj: A::Buf<Bf16>,
    pub kdyn: A::Buf<Bf16>,
    pub vdyn: A::Buf<Bf16>,
    pub k: A::Buf<Bf16>,
    pub v: A::Buf<Bf16>,
    pub kx_work: A::Buf<Bf16>,
    pub vx_work: A::Buf<Bf16>,
    pub da_opart_floats: usize,
    pub da_opart: A::Buf<f32>,
    /// `float2` pairs.
    pub da_ml: A::Buf<[f32; 2]>,
    // --- Overlay C: prefill_attn ---
    pub pa_ws_floats: usize,
    pub pa_ws: A::Buf<f32>,
    // --- Overlay D: moe + glue_end ---
    pub rlog: A::Buf<f32>,
    pub mh: A::Buf<Bf16>,
    pub my: A::Buf<Bf16>,
    pub mx_work: A::Buf<Bf16>,
    /// Optional Target-PHOTON KV compression pools & metadata (`None` when disabled: zero arena bytes).
    pub tph: Option<TargetPhotonBuffers<A>>,
    /// Optional 3-branch NSA Paged-KV pools & metadata (`None` when disabled: zero arena bytes).
    pub nsa: Option<NsaKvBuffers<A>>,
}

impl<A: Alloc> Activations<A> {
    /// Takes every buffer of `Engine::alloc` from `ar`, at the production default of 262,144 tokens per session.
    ///
    /// # Errors
    ///
    /// [`CudaError::ArenaExhausted`] naming the first buffer that does not fit.
    pub fn alloc(ar: &mut A, c: &MemConfig) -> Result<Self, CudaError> {
        Self::alloc_with_cap(ar, c, DEFAULT_MAX_SESSION_TOKENS)
    }

    /// Takes every buffer of `Engine::alloc` from `ar`. Page tables follow the one derived stride (small, and
    /// shared with Meta's page-table building); the buffers that grow by more than 16 MiB with the ceiling
    /// (decode-attention partials, the prefill-attention workspace and items) are sized from the configured
    /// maximum session length, not the compile-time ceiling.
    ///
    /// # Errors
    ///
    /// [`CudaError::ArenaExhausted`] naming the first buffer that does not fit.
    pub fn alloc_with_cap(ar: &mut A, c: &MemConfig, max_session_tokens: usize) -> Result<Self, CudaError> {
        let (t, s) = (c.t_max, c.max_slots);
        let da_chunks = decode_chunks_cap(max_session_tokens)
            + c.nsa
                .map_or(0, |np| np.gist_budget.div_ceil(crate::nsa_kv::GIST_PER_PARTIAL));
        let kv_elem = if c.kv_fp8 { 1 } else { 2 };
        let full_visits = if c.nsa.is_some() {
            0
        } else {
            FULL_VISITS - c.tph.map_or(0, |tp| tp.n_comp)
        };
        let kv_bytes = (full_visits * c.num_pages * PAGE_ELEMS * kv_elem).max(if full_visits == 0 { 1 } else { 0 });
        let kpool = ar.take::<u8>(kv_bytes, "kpool")?;
        let vpool = ar.take::<u8>(kv_bytes, "vpool")?;
        let ring_total_pages = RING_VISITS * s * c.ring_pages() + c.swa_scratch_pages();
        let kring = ar.take::<Bf16>(ring_total_pages * PAGE_ELEMS, "kring")?;
        let vring = ar.take::<Bf16>(ring_total_pages * PAGE_ELEMS, "vring")?;
        let conv = ar.take::<Bf16>(s * NVISITS * 3 * SLD, "conv")?;
        let convx = ar.take::<Bf16>(NVISITS * c.conv_tail_rows() * SLD, "convx")?;
        let ids = ar.take::<i32>(t, "ids")?;
        let pos = ar.take::<i32>(t, "pos")?;
        let seg = ar.take::<i32>(t, "seg")?;
        let row0 = ar.take::<i32>(s, "row0")?;
        let slot = ar.take::<i32>(s, "slot")?;
        let len = ar.take::<i32>(s, "len")?;
        let cnt = ar.take::<i32>(s, "cnt")?;
        let logit_rows = ar.take::<i32>(c.logit_rows_max, "logit rows")?;
        let pt_g = ar.take::<i32>(s * KPT * 2, "pt g")?;
        let pt_r = ar.take::<i32>(s * KPT * 2, "pt r")?;
        let pt_r_pf = ar.take::<i32>(RING_VISITS * s * KPT, "pt r pf")?;
        let hid = [ar.take::<Bf16>(t * H, "hid")?, ar.take::<Bf16>(t * H, "hid")?];
        let blk = [
            ar.take::<Bf16>(t * H, "blk")?,
            ar.take::<Bf16>(t * H, "blk")?,
            ar.take::<Bf16>(t * H, "blk")?,
            ar.take::<Bf16>(t * H, "blk")?,
        ];
        let msrc = [ar.take::<Bf16>(t * H, "msrc")?, ar.take::<Bf16>(t * H, "msrc")?];
        let msgs = ar.take::<f32>(t * 4 * H, "msgs")?;
        let lt_ws = ar.take::<u8>(LT_WORKSPACE, "lt workspace")?;
        let xq = ar.take::<Bf16>(t * H, "xq")?;
        let xk = ar.take::<Bf16>(t * H, "xk")?;
        let xv = ar.take::<Bf16>(t * H, "xv")?;
        let xm = ar.take::<Bf16>(t * H, "xm")?;
        let qkvf = ar.take::<Bf16>(FUSED_ROWS * FUSED_COLS, "qkv fused")?;
        let q = ar.take::<Bf16>(t * QD, "q")?;
        let rel = ar.take::<Bf16>(t * NH * DREL, "rel")?;
        let sink = ar.take::<Bf16>(t * NH + 64, "sink")?;
        let gate = ar.take::<Bf16>(t * QD, "gate")?;
        let attn = ar.take::<Bf16>(t * QD, "attn")?;
        let partial = ar.take::<f32>(t * H, "partial")?;
        let topk = c.moe_topk;
        if topk != 8 && topk != 16 {
            return Err(CudaError::Bounds {
                what: "moe_topk",
                detail: format!("expected 8 or 16, got {topk}"),
            });
        }
        let ridx = ar.take::<i32>(t * topk, "ridx")?;
        let rw = ar.take::<f32>(t * topk, "rw")?;
        let m_arow13 = ar.take::<i32>(t * topk, "arow13")?;
        let m_arow2 = ar.take::<i32>(t * topk, "arow2")?;
        let m_orow = ar.take::<i32>(t * topk, "orow")?;
        let m_gamma = ar.take::<f32>(t * topk, "gamma")?;
        let m_items_cap = moe_items_bound(t * topk).max(moe_dec_items_bound(64 * topk));
        let m_nitems = ar.take::<i32>(4, "moe n_items")?;
        let build_blocks = (t * topk).div_ceil(MOE_BUILD_ROWS);
        let m_cntb = ar.take::<i32>(build_blocks * NEXP, "moe cntb")?;
        let m_baseb = ar.take::<i32>(build_blocks * NEXP, "moe baseb")?;
        let m_items13 = ar.take::<u8>(m_items_cap * INT4_BYTES, "items13")?;
        let m_items2 = ar.take::<u8>(m_items_cap * INT4_BYTES, "items2")?;
        let (pa_tiles_cap, pa_items_cap) = (c.pa_tiles_cap(), c.pa_items_cap_capped(max_session_tokens));
        let pa_cnt = ar.take::<i32>(2 * pa_tiles_cap * 8, "pa cnt")?;
        let pa_segs = ar.take::<u8>(s * INT4_BYTES, "pa segs")?;
        let pa_items = ar.take::<u8>(2 * pa_items_cap * INT4_BYTES, "pa items")?;
        let pa_items2 = ar.take::<u8>(2 * pa_items_cap * INT4_BYTES, "pa items2")?;
        let da_ctx = ar.take::<i32>(s, "da ctx")?;
        let da_row0 = ar.take::<i32>(s, "da row0")?;
        let da_cs = ar.take::<i32>(2 * s, "da cs")?;
        let da_nrows = ar.take::<i32>(s, "da nrows")?;
        let hrows = ar.take::<Bf16>(c.logit_rows_max * H, "hrows")?;
        let feats = ar.take::<Bf16>(t * 4 * H, "dspark feats")?;
        let amax = ar.take::<i32>(c.logit_rows_max, "argmax rows")?;
        let allow = ar.take::<u32>(c.logit_rows_max * VOCAB.div_ceil(32), "allow masks")?;
        let allow_rows = ar.take::<i32>(2 * c.logit_rows_max, "allow rows")?;
        let logits = ar.take::<f32>(c.logit_rows_max * VOCAB_PAD, "logits")?;

        // --- Shared lifetime-disjoint per-visit scratch overlays ---
        // Overlay A: attn_in / glue_mid / head
        let mut ov_a = Overlay::new();
        let off_ar_out = ov_a.alloc::<f32>(t * 3 * H);
        let off_mg_out = ov_a.alloc::<f32>(t * 3 * H);
        let off_mg_tmp0 = ov_a.alloc::<f32>(t * H);
        let off_mg_tmp1 = ov_a.alloc::<f32>(t * H);
        let off_gin = ov_a.alloc::<Bf16>(3 * t * 2 * H);
        let off_gd = ov_a.alloc::<Bf16>(3 * t * GATE_RANK);
        let off_gd32 = ov_a.alloc::<f32>(t * GATE_RANK);
        let off_y = ov_a.alloc::<Bf16>(t * H);
        let off_h32 = ov_a.alloc::<f32>(t * H);
        let off_ax_work = ov_a.alloc::<Bf16>(t * H);

        // Overlay B: rel_logits (live Phase 2 -> 3a) + disjoint B1 (Phase 2) / B2 (Phase 3a decode_attn)
        let mut ov_b = Overlay::new();
        let off_rel_logits = ov_b.alloc::<Bf16>(t * NH * REL_EXT);
        let mut ov_b1 = ov_b;
        let off_qkvf_pf = ov_b1.alloc::<Bf16>(t * FUSED_COLS);
        let off_qproj = ov_b1.alloc::<Bf16>(t * QD);
        let off_rproj = ov_b1.alloc::<Bf16>(t * NH * DREL);
        let off_kdyn = ov_b1.alloc::<Bf16>(t * 32);
        let off_vdyn = ov_b1.alloc::<Bf16>(t * 32);
        let off_k = ov_b1.alloc::<Bf16>(t * KD);
        let off_v = ov_b1.alloc::<Bf16>(t * KD);
        let off_kx_work = ov_b1.alloc::<Bf16>(t * KD);
        let off_vx_work = ov_b1.alloc::<Bf16>(t * KD);

        let nsa_score_floats = c.nsa.map_or(0, |np| {
            let max_ch = max_session_tokens.div_ceil(np.chunk_size);
            s * KVH * max_ch
        });
        let da_opart_floats = (s * 8 * da_chunks * 48 * 128).max(nsa_score_floats);
        let da_ml_pairs = s * 8 * da_chunks * 48;
        let mut ov_b2 = ov_b;
        let off_da_opart = ov_b2.alloc::<f32>(da_opart_floats);
        let off_da_ml = ov_b2.alloc::<[f32; 2]>(da_ml_pairs);

        // Overlay C: prefill_attn
        let pa_ws_floats = c.pa_ws_bytes_capped(max_session_tokens) / 4;
        let mut ov_c = Overlay::new();
        let off_pa_ws = ov_c.alloc::<f32>(pa_ws_floats);

        // Overlay D: moe + glue_end
        let rlog_elems = (3 * t * NEXP).max(9 * 128 * NEXP);
        let mut ov_d = Overlay::new();
        let off_rlog = ov_d.alloc::<f32>(rlog_elems);
        let off_mh = ov_d.alloc::<Bf16>(t * topk * INTER);
        let off_my = ov_d.alloc::<Bf16>(t * topk * H);
        let off_mx_work = ov_d.alloc::<Bf16>(t * H);

        let scratch_bytes = ov_a
            .bytes()
            .max(ov_b1.bytes())
            .max(ov_b2.bytes())
            .max(ov_c.bytes())
            .max(ov_d.bytes());
        let scratch_pool = ar.take::<u8>(scratch_bytes, "scratch pool")?;

        let ar_out = ar.sub::<f32>(&scratch_pool, off_ar_out, t * 3 * H)?;
        let mg_out = ar.sub::<f32>(&scratch_pool, off_mg_out, t * 3 * H)?;
        let mg_tmp = [
            ar.sub::<f32>(&scratch_pool, off_mg_tmp0, t * H)?,
            ar.sub::<f32>(&scratch_pool, off_mg_tmp1, t * H)?,
        ];
        let gin = ar.sub::<Bf16>(&scratch_pool, off_gin, 3 * t * 2 * H)?;
        let gd = ar.sub::<Bf16>(&scratch_pool, off_gd, 3 * t * GATE_RANK)?;
        let gd32 = ar.sub::<f32>(&scratch_pool, off_gd32, t * GATE_RANK)?;
        let y = ar.sub::<Bf16>(&scratch_pool, off_y, t * H)?;
        let h32 = ar.sub::<f32>(&scratch_pool, off_h32, t * H)?;
        let ax_work = ar.sub::<Bf16>(&scratch_pool, off_ax_work, t * H)?;

        let rel_logits = ar.sub::<Bf16>(&scratch_pool, off_rel_logits, t * NH * REL_EXT)?;
        let qkvf_pf = ar.sub::<Bf16>(&scratch_pool, off_qkvf_pf, t * FUSED_COLS)?;
        let qproj = ar.sub::<Bf16>(&scratch_pool, off_qproj, t * QD)?;
        let rproj = ar.sub::<Bf16>(&scratch_pool, off_rproj, t * NH * DREL)?;
        let kdyn = ar.sub::<Bf16>(&scratch_pool, off_kdyn, t * 32)?;
        let vdyn = ar.sub::<Bf16>(&scratch_pool, off_vdyn, t * 32)?;
        let k = ar.sub::<Bf16>(&scratch_pool, off_k, t * KD)?;
        let v = ar.sub::<Bf16>(&scratch_pool, off_v, t * KD)?;
        let kx_work = ar.sub::<Bf16>(&scratch_pool, off_kx_work, t * KD)?;
        let vx_work = ar.sub::<Bf16>(&scratch_pool, off_vx_work, t * KD)?;
        let da_opart = ar.sub::<f32>(&scratch_pool, off_da_opart, da_opart_floats)?;
        let da_ml = ar.sub::<[f32; 2]>(&scratch_pool, off_da_ml, da_ml_pairs)?;

        let pa_ws = ar.sub::<f32>(&scratch_pool, off_pa_ws, pa_ws_floats)?;

        let rlog = ar.sub::<f32>(&scratch_pool, off_rlog, rlog_elems)?;
        let mh = ar.sub::<Bf16>(&scratch_pool, off_mh, t * topk * INTER)?;
        let my = ar.sub::<Bf16>(&scratch_pool, off_my, t * topk * H)?;
        let mx_work = ar.sub::<Bf16>(&scratch_pool, off_mx_work, t * H)?;

        let tph = if let Some(tp) = c.tph {
            let weights = ar.take::<u8>(crate::target_photon::PAYLOAD_BYTES, "tph weights")?;
            let crs_bytes = tp.n_comp * tp.num_crs_pages * PAGE_ELEMS * kv_elem;
            let crs_kpool = ar.take::<u8>(crs_bytes, "tph crs kpool")?;
            let crs_vpool = ar.take::<u8>(crs_bytes, "tph crs vpool")?;
            let loc_pages = tp.n_comp * s * c.ring_pages() + c.swa_scratch_pages();
            let loc_bytes = loc_pages * PAGE_ELEMS * kv_elem;
            let loc_kring = ar.take::<u8>(loc_bytes, "tph loc kring")?;
            let loc_vring = ar.take::<u8>(loc_bytes, "tph loc vring")?;
            let pt_crs = ar.take::<i32>(s * KPT * 2, "tph pt crs")?;
            let pt_loc_pf = ar.take::<i32>(tp.n_comp * s * KPT, "tph pt loc pf")?;
            let done_g = ar.take::<u32>(2 * s, "tph done_g")?;
            let seg_pos0 = ar.take::<i32>(s, "tph seg_pos0")?;
            let seg_end = ar.take::<i32>(s, "tph seg_end")?;
            let da_slot = ar.take::<i32>(s, "tph da_slot")?;
            let pa_cnt = ar.take::<i32>(pa_tiles_cap * 8, "tph pa cnt")?;
            let pa_items = ar.take::<u8>(pa_items_cap * INT4_BYTES, "tph pa items")?;
            let pa_items2 = ar.take::<u8>(pa_items_cap * INT4_BYTES, "tph pa items2")?;
            Some(TargetPhotonBuffers {
                weights,
                crs_kpool,
                crs_vpool,
                loc_kring,
                loc_vring,
                pt_crs,
                pt_loc_pf,
                done_g,
                seg_pos0,
                seg_end,
                da_slot,
                pa_cnt,
                pa_items,
                pa_items2,
            })
        } else {
            None
        };

        let nsa = if let Some(np) = c.nsa {
            let crs_bytes = FULL_VISITS * np.num_crs_pages * PAGE_ELEMS;
            let crs_kpool = ar.take::<u8>(crs_bytes, "nsa crs kpool")?;
            let crs_vpool = ar.take::<u8>(crs_bytes, "nsa crs vpool")?;
            let crs_kmin = ar.take::<u8>(crs_bytes, "nsa crs kmin")?;
            let crs_kmax = ar.take::<u8>(crs_bytes, "nsa crs kmax")?;
            let loc_pages = FULL_VISITS * s * c.ring_pages() + c.swa_scratch_pages();
            let loc_kring = ar.take::<Bf16>(loc_pages * PAGE_ELEMS, "nsa loc kring")?;
            let loc_vring = ar.take::<Bf16>(loc_pages * PAGE_ELEMS, "nsa loc vring")?;
            let head_chunk_bytes = 2 * np.chunk_size * HD * 2;
            let head_total_lines = np.cache_lines_per_head + np.max_sel;
            let hbm_cache = ar.take::<u8>(s * KVH * head_total_lines * head_chunk_bytes, "nsa hbm cache")?;
            let cache_tags = ar.take::<u64>(s * KVH * np.cache_lines_per_head, "nsa cache tags")?;
            let cache_lru = ar.take::<u32>(s * KVH * np.cache_sets_per_head, "nsa cache lru")?;
            let pt_crs = ar.take::<i32>(s * KPT * 2, "nsa pt crs")?;
            let pt_loc_pf = ar.take::<i32>(FULL_VISITS * s * KPT, "nsa pt loc pf")?;
            let done_g = ar.take::<u32>(2 * s, "nsa done_g")?;
            let seg_pos0 = ar.take::<i32>(s, "nsa seg_pos0")?;
            let seg_end = ar.take::<i32>(s, "nsa seg_end")?;
            let da_slot = ar.take::<i32>(s, "nsa da_slot")?;
            let row_max = ar.take::<u32>(s * KVH * 48, "nsa row_max")?;
            let sel_cid = ar.take::<i32>(s * KVH * crate::nsa_kv::MAX_DECODE_TOPK, "nsa sel_cid")?;
            let sel_loc = ar.take::<u32>(s * KVH * crate::nsa_kv::MAX_DECODE_TOPK, "nsa sel_loc")?;
            let sel_cnt = ar.take::<i32>(s * KVH, "nsa sel_cnt")?;
            let pf_sel_cid = ar.take::<i32>(pa_tiles_cap * KVH * crate::nsa_kv::PREFILL_TOPK, "nsa pf_sel_cid")?;
            let pf_sel_cnt = ar.take::<i32>(pa_tiles_cap * KVH, "nsa pf_sel_cnt")?;
            let pa_cnt = ar.take::<i32>(pa_tiles_cap * 8, "nsa pa cnt")?;
            let pa_items = ar.take::<u8>(pa_items_cap * INT4_BYTES, "nsa pa items")?;
            let pa_items2 = ar.take::<u8>(pa_items_cap * INT4_BYTES, "nsa pa items2")?;
            let pa_sparse_items = ar.take::<u8>(pa_tiles_cap * INT4_BYTES, "nsa pa sparse items")?;
            let pa_sparse_items2 = ar.take::<u8>(pa_tiles_cap * INT4_BYTES, "nsa pa sparse items2")?;
            let gist = if np.gist_budget > 0 {
                let gs = np.gist_stride;
                let g_vecs = FULL_VISITS * s * KVH * gs * HD;
                let g_scalars = FULL_VISITS * s * KVH * gs;
                let gist_k = ar.take::<Bf16>(g_vecs, "nsa gist k")?;
                let gist_v = ar.take::<Bf16>(g_vecs, "nsa gist v")?;
                let gist_m = ar.take::<f32>(g_scalars, "nsa gist m")?;
                let gist_log2m = ar.take::<f32>(g_scalars, "nsa gist log2m")?;
                let gist_knorm = ar.take::<u16>(s * KVH * gs * HD, "nsa gist knorm")?;
                let evict_done_g = ar.take::<u32>(2 * s, "nsa evict_done_g")?;
                let pa_gist_items = ar.take::<u8>(pa_tiles_cap * INT4_BYTES, "nsa pa gist items")?;
                let pa_gist_items2 = ar.take::<u8>(pa_tiles_cap * INT4_BYTES, "nsa pa gist items2")?;
                let pin_cid = ar.take::<i32>(s * crate::nsa_kv::MAX_PIN_CHUNKS, "nsa dsa pin cid")?;
                let pin_cnt = ar.take::<i32>(s, "nsa dsa pin cnt")?;
                Some(NsaGistBuffers {
                    gist_k,
                    gist_v,
                    gist_m,
                    gist_log2m,
                    gist_knorm,
                    evict_done_g,
                    pa_gist_items,
                    pa_gist_items2,
                    pin_cid,
                    pin_cnt,
                })
            } else {
                None
            };
            Some(NsaKvBuffers {
                crs_kpool,
                crs_vpool,
                crs_kmin,
                crs_kmax,
                loc_kring,
                loc_vring,
                hbm_cache,
                cache_tags,
                cache_lru,
                pt_crs,
                pt_loc_pf,
                done_g,
                seg_pos0,
                seg_end,
                da_slot,
                row_max,
                sel_cid,
                sel_loc,
                sel_cnt,
                pf_sel_cid,
                pf_sel_cnt,
                pa_cnt,
                pa_items,
                pa_items2,
                pa_sparse_items,
                pa_sparse_items2,
                max_chunks_per_slot: max_session_tokens.div_ceil(np.chunk_size),
                gist,
            })
        } else {
            None
        };

        Ok(Activations {
            kpool,
            vpool,
            kring,
            vring,
            conv,
            convx,
            ids,
            pos,
            seg,
            row0,
            slot,
            len,
            cnt,
            logit_rows,
            pt_g,
            pt_r,
            pt_r_pf,
            hid,
            blk,
            msrc,
            msgs,
            lt_ws,
            xq,
            xk,
            xv,
            xm,
            qkvf,
            q,
            rel,
            sink,
            gate,
            attn,
            partial,
            ridx,
            rw,
            m_arow13,
            m_arow2,
            m_orow,
            m_gamma,
            m_items_cap,
            m_nitems,
            m_cntb,
            m_baseb,
            m_items13,
            m_items2,
            pa_tiles_cap,
            pa_items_cap,
            pa_cnt,
            pa_segs,
            pa_items,
            pa_items2,
            da_ctx,
            da_row0,
            da_cs,
            da_nrows,
            hrows,
            feats,
            amax,
            allow,
            allow_rows,
            logits,
            scratch_pool,
            ar_out,
            mg_out,
            mg_tmp,
            gin,
            gd,
            gd32,
            y,
            h32,
            ax_work,
            rel_logits,
            qkvf_pf,
            qproj,
            rproj,
            kdyn,
            vdyn,
            k,
            v,
            kx_work,
            vx_work,
            da_opart_floats,
            da_opart,
            da_ml,
            pa_ws_floats,
            pa_ws,
            rlog,
            mh,
            my,
            mx_work,
            tph,
            nsa,
        })
    }
}

/// The tensor-core message-gate tail's bf16 controller weights (G7, the C++ `tc_w_`): `[2][H][64]` per gate (forget
/// rows, then gain rows), four gates per layer with loop controllers, taken right after [`Activations`] in layer
/// order, gates 0..4, as "gate tail tc W". Filled on the device from the fp32 transposed controllers.
pub struct GateTailW<A: Alloc> {
    /// Indexed by layer; `None` for a layer without loop controllers.
    pub w: Vec<Option<[A::Buf<Bf16>; 4]>>,
}

impl<A: Alloc> GateTailW<A> {
    /// Elements of one gate's weights.
    pub const GATE_ELEMS: usize = 2 * H * GATE_RANK;

    /// Takes the weights of every layer whose entry of `looped` is true (one entry per layer).
    ///
    /// # Errors
    ///
    /// [`CudaError::ArenaExhausted`] when a take does not fit.
    pub fn alloc(ar: &mut A, looped: &[bool]) -> Result<Self, CudaError> {
        let mut w = Vec::with_capacity(looped.len());
        for &l in looped {
            w.push(if l {
                Some([
                    ar.take::<Bf16>(Self::GATE_ELEMS, "gate tail tc W")?,
                    ar.take::<Bf16>(Self::GATE_ELEMS, "gate tail tc W")?,
                    ar.take::<Bf16>(Self::GATE_ELEMS, "gate tail tc W")?,
                    ar.take::<Bf16>(Self::GATE_ELEMS, "gate tail tc W")?,
                ])
            } else {
                None
            });
        }
        Ok(GateTailW { w })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;

    #[test]
    fn arena_capped_by_the_configured_maximum() {
        // The >16 MiB buffers (decode-attention partials, prefill-attention workspace and items) are sized from the
        // configured maximum session length, never from the ceiling; the page tables stay one derived constant.
        let c = MemConfig::default(); // 8 slots, t_max 2112 (production default 2048 + 64)
        let capped = |cap: usize| {
            let mut p = ArenaPlan::new(usize::MAX);
            Activations::alloc_with_cap(&mut p, &c, cap).expect("unbounded")
        };
        // page tables: every page-table user takes the one derived stride (1,032 = ceiling pages + 8 slack)
        let default = capped(262_144);
        assert_eq!(default.da_opart_floats, 8 * 8 * 100 * 48 * 128);
        assert_eq!(default.pa_items_cap, 408 * 24);
        assert_eq!(default.pa_ws_floats, 51 * 17 * PA_WS_FLOATS_PER_PARTIAL);
        let ceiling = capped(1_048_576);
        assert_eq!(ceiling.da_opart_floats, 8 * 8 * 256 * 48 * 128);
        assert_eq!(ceiling.pa_items_cap, 408 * 48);
        assert_eq!(ceiling.pa_ws_floats, 51 * 41 * PA_WS_FLOATS_PER_PARTIAL);
        assert!(c.arena_bytes_capped(1_048_576) > c.arena_bytes());
        assert_eq!(c.arena_bytes_capped(262_144), c.arena_bytes());
    }

    #[test]
    fn one_derived_stride_and_its_caps() {
        // the one derived constant: the ceiling's pages plus the same 8 pages of slack the old 264 carried over 256
        assert_eq!(MAX_SESSION_TOKENS, 1_048_576);
        assert_eq!(KPT_SLACK_PAGES, 8);
        assert_eq!(KPT, 1_048_576 / 1024 + KPT_SLACK_PAGES);
        assert_eq!(KPT, 1_032);
        // the prefill-attention split rule: pieces for the ceiling, one extra split in the workspace cap
        assert_eq!(pa_pieces_cap(262_144), 16);
        assert_eq!(pa_pieces_cap(524_288), 24);
        assert_eq!(pa_pieces_cap(1_048_576), 40);
        assert_eq!(pa_max_splits_cap(262_144), 17);
        assert_eq!(pa_max_splits_cap(524_288), 25);
        assert_eq!(pa_max_splits_cap(1_048_576), 41);
        assert_eq!(pa_items_per_tile_cap(262_144), 24);
        assert_eq!(pa_items_per_tile_cap(1_048_576), 48);
        // decode key chunks: the derived maximum over every segment chunk_shift_for and MAX_DEC_ROWS allow at or
        // below the configured cap (97 at the production default, 128 at 524,288, 256 at the ceiling), floored at
        // 100 (the pre-change size) so the default arena does not shrink
        assert_eq!(decode_chunks_cap(262_144), 100);
        assert_eq!(decode_chunks_cap(524_288), 128);
        assert_eq!(decode_chunks_cap(1_048_576), 256);
        // the production default stays exactly the pre-change values
        let c = MemConfig::default();
        assert_eq!((c.pa_tiles_cap(), c.pa_items_cap()), (408, 9792));
        assert_eq!(c.pa_ws_bytes(), 482_967_552);
    }

    #[test]
    fn arena_bytes_matches_exact_plan_plus_slack() {
        for chunk in [2048, 3072, 4096, 6144, 8192, 12288] {
            let c = MemConfig {
                max_chunk: chunk,
                t_max: chunk + 128,
                ..MemConfig::default()
            };
            let cap = c.arena_bytes();
            let mut p = ArenaPlan::new(cap);
            p.take(WEIGHTS_BYTES_ESTIMATE, "weights").unwrap();
            let _a = Activations::alloc(&mut p, &c).unwrap();
            let looped: Vec<bool> = (0..NLAYERS).map(|l| (LOOP_START..LOOP_END).contains(&l)).collect();
            let _tc = GateTailW::alloc(&mut p, &looped).unwrap();
            for i in 0..NLAYERS {
                p.take(REL_EXT * DREL * 2, &format!("rel_proj_t[{i}]")).unwrap();
            }
            assert_eq!(cap - p.used(), ARENA_SLACK_BYTES);
        }
    }

    #[test]
    fn bounds_and_decoupled_rings() {
        assert_eq!(moe_items_bound(2112 * 8), 2349);
        assert_eq!(moe_items_bound(5), 54);
        assert_eq!(moe_dec_items_bound(32), 18 * 32);
        assert_eq!(moe_dec_items_bound(256), 18 * 136);
        assert_eq!(moe_dec_items_bound(512), 18 * 152);
        let c = MemConfig::default();
        assert_eq!((c.pa_tiles_cap(), c.pa_items_cap()), (408, 9792));
        // Persistent SWA ring is always 2 pages regardless of max_chunk.
        assert_eq!(c.ring_pages(), 2);
        assert_eq!(MemConfig { max_chunk: 4096, ..c }.ring_pages(), 2);
        assert_eq!(MemConfig { max_chunk: 12288, ..c }.ring_pages(), 2);
        // Shared SWA scratch scales with t_max / 1024 + max_slots.
        assert_eq!(c.swa_scratch_pages(), 2 + 8);
        assert_eq!(
            MemConfig {
                t_max: 12416,
                max_chunk: 12288,
                ..c
            }
            .swa_scratch_pages(),
            12 + 8
        );
        assert_eq!(c.conv_tail_rows(), 8 * 16);
    }

    #[test]
    fn plan_offsets_and_overlays() {
        let c = MemConfig::default();
        let mut p = ArenaPlan::new(c.arena_bytes());
        let a = Activations::alloc(&mut p, &c).unwrap();
        // kpool / vpool: 8 * 256 * 1,048,576 bf16 = 4 GiB each.
        assert_eq!((a.kpool, a.vpool, a.kring), (0, 4 * GIB, 8 * GIB));
        // kring / vring: (40 * 8 * 2 + 10) = 650 pages of 2 MiB each = 1,363,148,800 bytes.
        let ring_bytes = (40 * 8 * 2 + 10) * PAGE_ELEMS * 2;
        assert_eq!(a.vring, 8 * GIB + ring_bytes);
        assert_eq!(a.conv, 8 * GIB + 2 * ring_bytes);
        // conv: 8 * 48 * 3 * 6656 * 2 = 15,335,424
        assert_eq!(a.convx, a.conv + 15_335_424);
        // convx: 48 * 128 * 6656 * 2 = 81,788,928 (78.0 MiB, independent of t_max)
        assert_eq!(a.ids, a.convx + 48 * 128 * 6656 * 2);
        // xk and xv must remain byte-adjacent for batched k/v projections.
        assert_eq!(a.xv, a.xk + c.t_max * H * 2);
        // Overlay start offsets equal scratch_pool base.
        assert_eq!(a.ar_out, a.scratch_pool);
        assert_eq!(a.rel_logits, a.scratch_pool);
        assert_eq!(a.pa_ws, a.scratch_pool);
        assert_eq!(a.rlog, a.scratch_pool);
        // Within Overlay A, ax_work does not overlap ar_out..h32.
        assert!(a.ax_work >= a.h32 + c.t_max * H * 4);
        // Within Overlay B, B1 (qkvf_pf..vx_work) and B2 (da_opart..da_ml) start after rel_logits.
        let after_rl = (a.rel_logits + c.t_max * NH * REL_EXT * 2).next_multiple_of(ALIGN);
        assert_eq!(a.qkvf_pf, after_rl);
        assert_eq!(a.da_opart, after_rl);
        // Within Overlay D, mx_work does not overlap mh/my.
        assert!(a.mx_work >= a.my + c.t_max * TOPK * H * 2);
        // Verify compact arena size vs old 37.98 GB default:
        assert!(c.arena_bytes() < 32_000_000_000, "got {}", c.arena_bytes());
    }

    #[test]
    fn kv_fp8_halves_global_pool_bytes() {
        let bf = MemConfig::default();
        let fp8 = MemConfig { kv_fp8: true, ..bf };
        assert_eq!(bf.arena_bytes() - fp8.arena_bytes(), 4 * GIB);
        let mut p = ArenaPlan::new(fp8.arena_bytes());
        let a = Activations::alloc(&mut p, &fp8).unwrap();
        assert_eq!((a.kpool, a.vpool, a.kring), (0, 2 * GIB, 4 * GIB));
    }

    #[test]
    fn target_photon_lossless_cuts_1m_global_kv_pool() {
        let base = MemConfig {
            max_slots: 8,
            num_pages: 1024,
            ..MemConfig::default()
        };
        let tph = MemConfig {
            tph: Some(TargetPhotonPlan {
                n_comp: 3,
                num_crs_pages: 1024usize.div_ceil(8) + 16,
            }),
            ..base
        };
        let saved = base.arena_bytes_capped(1_048_576) - tph.arena_bytes_capped(1_048_576);
        // Saves ~10 GiB on 1,024 BF16 pages (32 GiB -> ~22 GiB net after local rings + weights)
        assert!(
            saved > 9 * GIB,
            "expected >9 GiB savings on 1024 BF16 pages, got {saved}"
        );
    }

    #[test]
    fn nsa_paged_kv_enables_16x_1m_single_card_hbm_budget() {
        use crate::nsa_kv::NsaKvSpec;
        let spec = NsaKvSpec::try_new(16, 64, 512, 512, true).expect("valid nsa spec");
        // 16 x 1M = 16,384 logical global pages -> ~32 GiB HBM coarse+Quest (vs 512 GiB dense BF16!)
        let np = NsaKvPlan {
            chunk_size: spec.chunk_size,
            topk: spec.topk,
            max_sel: spec.max_sel(),
            num_crs_pages: spec.coarse_pages_cap(16_384, 16),
            cache_sets_per_head: spec.cache_sets_per_head(16),
            cache_lines_per_head: spec.cache_lines_per_head(16),
            gist_budget: 0,
            gist_stride: 0,
            active_pages: 0,
        };
        let cfg = MemConfig {
            max_slots: 16,
            num_pages: 16_384,
            t_max: 4352,
            max_chunk: 4096,
            logit_rows_max: 256,
            kv_fp8: false,
            moe_topk: TOPK,
            tph: None,
            nsa: Some(np),
        };
        let cap = cfg.arena_bytes_capped(1_048_576);
        let mut p = ArenaPlan::new(cap);
        let a = Activations::alloc_with_cap(&mut p, &cfg, 1_048_576).expect("nsa arena alloc");
        let nb = a.nsa.expect("nsa buffers allocated");
        // Dense global pool is 0 bytes (only alignment placeholders) when NSA is active.
        assert!(
            a.kring <= 512,
            "expected empty dense global pool, got kring offset {}",
            a.kring
        );
        // Score buffer fits inside da_opart alias: 16 slots * 8 heads * 65536 chunks * 2 bytes = 16 MiB <= da_opart.
        assert!(a.da_opart_floats * 4 >= 16 * 8 * nb.max_chunks_per_slot * 2);
        // Entire 16 x 1M engine arena (weights + 40 SWA rings + 8 NSA coarse+Quest + HBM cache + scratch) fits in 76 GiB!
        assert!(
            cap < 68 * GIB,
            "expected 16x1M NSA arena < 68 GiB, got {:.2} GiB",
            cap as f64 / GIB as f64
        );
        assert!(nb.gist.is_none(), "gist buffers must be None when gist_budget == 0");

        // Bounded AsymKV (P=64 active pages = 64K exact Quest + B=512 BF16 gists): 16 x 1M fits in < 40 GiB HBM and ~35 GiB host RAM!
        let gspec = NsaKvSpec::try_new_with_gist(16, 64, 64, 512, true, 512, 64).expect("valid gist spec");
        let gnp = NsaKvPlan {
            chunk_size: gspec.chunk_size,
            topk: gspec.topk,
            max_sel: gspec.max_sel(),
            num_crs_pages: gspec.coarse_pages_cap(16 * gspec.host_pages_per_slot(), 16),
            cache_sets_per_head: gspec.cache_sets_per_head(16),
            cache_lines_per_head: gspec.cache_lines_per_head(16),
            gist_budget: gspec.gist_budget,
            gist_stride: gspec.gist_stride(),
            active_pages: gspec.active_pages,
        };
        let gcfg = MemConfig {
            num_pages: 16 * gspec.host_pages_per_slot(),
            nsa: Some(gnp),
            ..cfg
        };
        let gcap = gcfg.arena_bytes_capped(1_048_576);
        let mut gp = ArenaPlan::new(gcap);
        let ga = Activations::alloc_with_cap(&mut gp, &gcfg, 1_048_576).expect("bounded gist arena alloc");
        assert!(ga.nsa.expect("nsa bufs").gist.is_some());
        assert!(
            gcap + 25 * GIB < cap,
            "expected bounded gist to save >25 GiB HBM on 16x1M: bounded={:.2} GiB vs unbounded={:.2} GiB",
            gcap as f64 / GIB as f64,
            cap as f64 / GIB as f64
        );
    }

    #[test]
    fn moe_topk_16_sizes_buffers_and_rejects_invalid() {
        let c8 = MemConfig::default();
        assert_eq!(c8.moe_topk, 8);
        let c16 = MemConfig { moe_topk: 16, ..c8 };
        assert!(c16.arena_bytes() > c8.arena_bytes());
        let mut p16 = ArenaPlan::new(c16.arena_bytes());
        let a16 = Activations::alloc(&mut p16, &c16).expect("moe_topk=16 alloc");
        assert!(a16.mx_work >= a16.my + c16.t_max * 16 * H * 2);

        let bad = MemConfig { moe_topk: 12, ..c8 };
        let mut pbad = ArenaPlan::new(usize::MAX);
        assert!(Activations::alloc(&mut pbad, &bad).is_err());
    }
}
