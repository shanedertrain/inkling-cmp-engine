// Ported from engine/native/src/engine.cu @ 1c7ac46 (Engine::Engine, forward, commit, reset_slot, argmax,
// logits_host) and engine/native/capi/dumps.cpp (launch-trace header). Own code of this project.
//! The Rust forward engine (packages R5, R6 of docs/RUST-PLAN.md): the C++ `ink::Engine` forward pass over the
//! kernel pack, bit for bit, with decode calls captured and replayed as CUDA graphs as the C++ engine does
//! (`graphs`); device-side speculation (`specrt`, package R9) with the Rust drafter on the engine's context and
//! stream.
//!
//! Captured graphs stay within `EngineConfig::graph_mem` (`graphs`); the engine refuses to start when its allocations
//! (and later its drafter's) leave less than that plus [`HEADROOM`] free, so the KV page count it was given cannot
//! run the card out of memory later.
//!
//! Field order is drop order: the captured graphs first, then the cuBLASLt handle, the activation and weight buffers
//! and the kernels drop before the arena they point into, the stream before its context.
//! Every owner that frees device resources synchronises the context first (ink-cuda, review R3 item 8).

#[cfg(feature = "fault-inject")]
mod fault;
mod forward;
mod graphs;
mod meta;
mod ops;
mod resume;
mod specrt;

use std::cell::RefCell;
use std::fs;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use ink_cuda::{
    AlgoPins, Arena, Bf16, Capture, Context, DevBuf, Dtype, Event, GemmShape, LtGemm, PinnedHostBuf, PlanClass, Stream,
};
use ink_kernels::{KernelId, Kernels, glue};
use ink_model::dims::{
    DREL, GATE_RANK, H, KD, MAX_SESSION_TOKENS, NEXP, NH, NVISITS, QD, REL_EXT, VOCAB, VOCAB_PAD, Visit, is_full_layer,
    visit_plan,
};
use ink_model::dump::{arena_map_text, weight_sums, weight_sums_text};
use ink_model::nsa_kv::NsaKvSpec;
use ink_model::plan::{FULL_VISITS, FUSED_COLS, NsaKvPlan, TargetPhotonPlan};
use ink_model::target_photon::{Profile as TphProfile, TargetPhotonSpec};
use ink_model::{Activations, DEFAULT_MAX_SESSION_TOKENS, GateTailW, MemConfig, Weights};
use ink_record::Source;
use ink_rt_api::{
    DeviceSampling, Dump, EngineConfig, Glue, Graphs, LOGIT_ROW, Runtime, RuntimeError, RuntimeStats, SamplerProbe,
    SegIn, SlotCheckpoints, SpecRuntime, TapFn, TargetPhotonProfile,
};

use graphs::GraphCache;
use meta::{CallMeta, Limits, SegReq, Slots, build_call};

use self::forward::Fwd;
use self::ops::{
    DA_SMEM, DA_SMEM16, Dev, MOE_DEC_SMEM_MXFP8, MOE_DEC_SMEM_N1S1, MOE_SMEM_MXFP8, MOE_SMEM_NVFP4,
    MOE_SMEM_NVFP4_N1S1, NSA_PF_QUEST_SMEM, PFA_FAR_SMEM, PFA_FP8_FAR_SMEM, PFA_FP8_SMEM, PFA_SMEM, SLD, da_ring_smem,
};
use crate::error::Classify;

type Res<T> = Result<T, RuntimeError>;

/// Device memory left free beyond the graph reserve at start-up, for what the driver allocates later outside the
/// arena and the graphs (measured: `bench/raw/2026-11-23-graph-cache/`).
pub const HEADROOM: u64 = 256 << 20;

/// Bytes of one global KV page (K and V of every full-attention layer visit) in bf16.
const PAGE_BYTES_BF16: u64 = (2 * ink_model::plan::FULL_VISITS * ink_model::plan::PAGE_ELEMS * 2) as u64;

fn page_bytes(kv_fp8: bool, tph: Option<TargetPhotonSpec>, nsa: Option<NsaKvSpec>) -> u64 {
    if let Some(spec) = nsa {
        spec.effective_hbm_page_bytes()
    } else if let Some(spec) = tph {
        spec.effective_page_bytes(kv_fp8)
    } else if kv_fp8 {
        PAGE_BYTES_BF16 / 2
    } else {
        PAGE_BYTES_BF16
    }
}

/// Sets the decode-attention nodes of a held graph to key chunks `chunks` (global, sliding window), Target-PHOTON
/// chunks `tph_chunks` `(coarse, total)`, NSA chunks `nsa_chunks` `(coarse, sparse, total)`, and row bound `r` of a
/// call of `n` decode segments, using cached driver parameter structs (`update_cached_kernel_node`).
#[expect(clippy::too_many_arguments, reason = "graph retarget inputs")]
fn retarget(
    e: &mut graphs::Entry,
    chunks: (usize, usize),
    tph_chunks: (usize, usize),
    nsa_chunks: (usize, usize, usize, usize),
    r: usize,
    n: usize,
    sm_count: usize,
    ring_slots: &[usize; 17],
    opart: usize,
) -> Res<()> {
    let swa_chunks = e.chunks.1.max(chunks.1);
    let r_try = e.r.max(r);
    let max_ch = chunks.0.max(swa_chunks).max(tph_chunks.1).max(nsa_chunks.3);
    let r_eff = if n * 8 * max_ch * ops::DA_G * r_try * 128 <= opart {
        r_try
    } else {
        r
    };
    let upd_global = !e.da_global.is_empty() && (chunks.0 != e.chunks.0 || r_eff != e.r);
    let upd_swa = swa_chunks != e.chunks.1 || r_eff != e.r;
    let upd_nsa = !e.da_nsa.is_empty() && (nsa_chunks != e.nsa_chunks || r_eff != e.r);
    let upd_tph = e.da_nsa.is_empty() && !e.da_tph.is_empty() && (tph_chunks != e.tph_chunks || r_eff != e.r);
    if !upd_global && !upd_swa && !upd_nsa && !upd_tph {
        return Ok(());
    }
    let r_i32 = i32::try_from(r_eff).rt()?;
    let combine_gx = u32::try_from(ops::DA_G * r_eff).rt()?;
    if upd_global {
        let gx = chunks.0;
        if n * 8 * gx * ops::DA_G * r_eff * 128 > opart {
            return Err(RuntimeError::request("decode partials"));
        }
        let gx_i32 = i32::try_from(gx).rt()?;
        let w = u32::try_from(meta::pick_workers_warp_n(
            n,
            gx,
            sm_count * 2,
            if r_eff > 8 { 2.0 } else { 4.0 },
        ))
        .rt()?;
        for dn in &mut e.da_global {
            dn.params.max_chunks = gx_i32;
            dn.params.R = r_i32;
            dn.grid[0] = if dn.is_combine { combine_gx } else { w };
            e.graph
                .update_cached_kernel_node(&mut dn.cached, dn.grid, &dn.params)
                .rt()?;
        }
    }
    if upd_swa {
        let gx = swa_chunks;
        if n * 8 * gx * ops::DA_G * r_eff * 128 > opart {
            return Err(RuntimeError::request("decode partials"));
        }
        let gx_i32 = i32::try_from(gx).rt()?;
        let w = u32::try_from(meta::pick_workers(n, gx, ring_slots[r_eff])).rt()?;
        for dn in &mut e.da_swa {
            dn.params.max_chunks = gx_i32;
            dn.params.R = r_i32;
            dn.grid[0] = if dn.is_combine { combine_gx } else { w };
            e.graph
                .update_cached_kernel_node(&mut dn.cached, dn.grid, &dn.params)
                .rt()?;
        }
    }
    if upd_nsa {
        let (gx_c, gx_s, gx_g, gx_tot) = nsa_chunks;
        if n * 8 * gx_tot * ops::DA_G * r_eff * 128 > opart {
            return Err(RuntimeError::request("nsa decode partials"));
        }
        let gx_tot_i32 = i32::try_from(gx_tot).rt()?;
        let da_nw = if r_eff > 8 { 2.0 } else { 4.0 };
        let w_c = u32::try_from(meta::pick_workers_warp_n(n, gx_c.max(1), sm_count * 2, da_nw)).rt()?;
        let w_l = u32::try_from(meta::pick_workers_warp_n(n, 10, sm_count * 2, da_nw)).rt()?;
        let w_s = u32::try_from(meta::pick_workers_warp_n(n, gx_s.max(1), sm_count * 2, da_nw)).rt()?;
        let w_g = u32::try_from(meta::pick_workers_warp_n(n, gx_g.max(1), sm_count * 2, da_nw)).rt()?;
        for dn in &mut e.da_nsa {
            dn.params.da.max_chunks = gx_tot_i32;
            dn.params.da.R = r_i32;
            dn.grid[0] = match dn.kind {
                graphs::NsaNodeKind::Coarse => w_c,
                graphs::NsaNodeKind::Sparse => w_s,
                graphs::NsaNodeKind::Gist => w_g,
                graphs::NsaNodeKind::Combine => combine_gx,
            };
            e.graph
                .update_cached_kernel_node(&mut dn.cached, dn.grid, &dn.params)
                .rt()?;
        }
        for dn in &mut e.da_tph {
            dn.params.da.max_chunks = gx_tot_i32;
            dn.params.da.R = r_i32;
            dn.grid[0] = w_l;
            e.graph
                .update_cached_kernel_node(&mut dn.cached, dn.grid, &dn.params)
                .rt()?;
        }
        e.nsa_chunks = nsa_chunks;
    }
    if upd_tph {
        let (gx_c, gx_tot) = tph_chunks;
        if n * 8 * gx_tot * ops::DA_G * r_eff * 128 > opart {
            return Err(RuntimeError::request("target-photon decode partials"));
        }
        let gx_tot_i32 = i32::try_from(gx_tot).rt()?;
        let da_nw = if r_eff > 8 { 2.0 } else { 4.0 };
        let w_c = u32::try_from(meta::pick_workers_warp_n(n, gx_c.max(1), sm_count * 2, da_nw)).rt()?;
        let w_l = u32::try_from(meta::pick_workers_warp_n(n, 10, sm_count * 2, da_nw)).rt()?;
        for dn in &mut e.da_tph {
            dn.params.da.max_chunks = gx_tot_i32;
            dn.params.da.R = r_i32;
            dn.grid[0] = match dn.kind {
                graphs::TphNodeKind::Coarse => w_c,
                graphs::TphNodeKind::Local => w_l,
                graphs::TphNodeKind::Combine => combine_gx,
            };
            e.graph
                .update_cached_kernel_node(&mut dn.cached, dn.grid, &dn.params)
                .rt()?;
        }
        e.tph_chunks = tph_chunks;
    }
    e.chunks = (chunks.0, swa_chunks);
    e.r = r_eff;
    Ok(())
}

/// Refuses a configuration whose allocations left less than `need` bytes of device memory free.
fn check_free(
    ctx: &Context,
    need: u64,
    kv_fp8: bool,
    tph: Option<TargetPhotonSpec>,
    nsa: Option<NsaKvSpec>,
    what: &str,
) -> Res<()> {
    let free = ctx.mem_info().rt()?.0 as u64;
    if free >= need {
        return Ok(());
    }
    Err(RuntimeError::request(format!(
        "{what} leaves {:.2} GiB of device memory free; the graph reserve and headroom need {:.2} GiB: use {} fewer KV \
         pages or a smaller graph reserve",
        free as f64 / 1_073_741_824.0,
        need as f64 / 1_073_741_824.0,
        (need - free).div_ceil(page_bytes(kv_fp8, tph, nsa))
    )))
}

/// Error conversion into the runtime's error type, keeping the error's kind (`crate::error`).
trait Rt<T> {
    fn rt(self) -> Res<T>;
}

impl<T, E: Classify> Rt<T> for Result<T, E> {
    fn rt(self) -> Res<T> {
        crate::error::rt(self)
    }
}

/// Where the last launch trace comes from.
#[derive(Debug)]
enum TraceSrc {
    /// An armed eager call: its key and node lines.
    Eager(String, Vec<String>),
    /// The graph of `key`, newly captured (the C ABI's `last_graph_key`), and the segments (`m,nlog;...`) of the call
    /// it was captured from (the C++ key of its launch trace).
    Graph { key: String, segs: String },
}

/// Shared handle to the engine's global KV page allocator (`Slots`) and pool capacity, borrowed by pooled drafters
/// (`RustDFlash2` global E4M3 layers and `RustDrafter` global L1) so drafter global pages track `Engine`'s exact
/// physical page indices across `forward`, `reset_slot`, and `rollback`.
#[derive(Clone)]
pub(crate) struct SharedGlobalPages {
    pub slots: Rc<RefCell<Slots>>,
    pub num_pages: usize,
}

/// The Rust forward engine; implements [`Runtime`].
pub struct Engine {
    graphs: GraphCache,
    /// Device bytes of the graph reserve (forward graphs and the drafter's).
    graph_mem: usize,
    lt: LtGemm,
    /// `xk` and `xv` as one buffer (D1's k / v batch).
    xkv: DevBuf<Bf16>,
    /// Resume checkpoints per slot, with their own arena (`resume`).
    ckpt: resume::Checkpoints,
    a: Activations<Arena>,
    /// The tensor-core gate tail's bf16 controller weights (G7), taken after the activations as the C++ `tc_w_`.
    tc: GateTailW<Arena>,
    /// Transposed per-layer relative projections (`[1024][16]` bf16) for in-kernel TC bias in `prefill_attn`.
    rel_proj_t: Vec<DevBuf<Bf16>>,
    w: Weights,
    k: Kernels,
    arena: Arena,
    /// Optional NUMA-pinned `DEVICEMAP` host BF16 KV pool for NSA Paged-KV; drops AFTER graphs and arena, BEFORE ctx.
    nsa_host: Option<PinnedHostBuf>,
    st: Rc<Stream>,
    ctx: Rc<Context>,
    /// Device-side speculation (package R9): device buffers, pending device token ids, the drafter flag.
    spec: specrt::SpecState,
    mem: MemConfig,
    plan: Vec<Visit>,
    full_index: Vec<Option<usize>>,
    full_slot_index: Vec<Option<usize>>,
    tph_comp_index: Vec<Option<usize>>,
    tph: Option<TargetPhotonSpec>,
    nsa: Option<NsaKvSpec>,
    ring_index: Vec<Option<usize>>,
    sm_count: usize,
    da_ring_slots: [usize; 17],
    slots: Rc<RefCell<Slots>>,
    last: Option<CallMeta>,
    committed: bool,
    glue: Glue,
    tap: Option<TapFn>,
    trace_armed: bool,
    last_trace: Option<TraceSrc>,
    profile: bool,
    /// With `profile`: the sub-component marks too (the C++ `profile_fine`).
    profile_fine: bool,
    marks: Vec<(String, Event)>,
    graphs_on: bool,
    /// Cached `(call_slot_order, page_gen)` for `pt_g`, `pt_crs`, and `call_slot_order` for `pt_r`, to skip unchanged H2D uploads.
    pt_g_sig: Option<(Vec<(usize, bool)>, u64)>,
    pt_crs_sig: Option<(Vec<(usize, bool)>, u64)>,
    pt_r_sig: Option<Vec<(usize, bool)>>,
    pin_sig: Option<u64>,
    /// Host copy of a call's allow-masks for `mask_rows`.
    mask_words: Vec<u32>,
    /// The served fail-fast test's device fault (`fault.rs`).
    #[cfg(feature = "fault-inject")]
    fault: fault::Fault,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("mem", &self.mem)
            .field("slots", &self.slots)
            .finish_non_exhaustive()
    }
}

/// The 25 dense GEMM shapes the C++ constructor plans (and the pin file holds): 11 per plan class, and the three
/// decode-class shapes of the fused input projections (D1: N = 8600, 6552, 1056; the fourth, 1024, is planned
/// anyway). The C++ gives those four the algorithm of N = 8600 (`LtGemm::adopt`) before the pin file overrides them.
pub fn planned_shapes() -> Vec<GemmShape> {
    let mut out = Vec::new();
    for class in [PlanClass::Decode, PlanClass::Mixed] {
        let s = |n: usize, k: usize, ldw: usize, output: Dtype| GemmShape {
            n: n as u32,
            k: k as u32,
            ldw: ldw as u32,
            input: if output == Dtype::F32 && k == GATE_RANK {
                Dtype::F32
            } else {
                Dtype::Bf16
            },
            output,
            class,
        };
        out.extend([
            s(QD, H, H, Dtype::Bf16),
            s(NH * DREL, H, H, Dtype::Bf16),
            s(KD, H, H, Dtype::Bf16),
            s(NH, H, H, Dtype::Bf16),
            s(32, H, H, Dtype::Bf16),
            s(H, QD, QD, Dtype::Bf16),
            s(GATE_RANK, 2 * H, 2 * H, Dtype::Bf16),
            s(H, GATE_RANK, GATE_RANK, Dtype::F32), // fp32 in and out: the reference path's gate GEMMs
            s(NEXP, 1024, H, Dtype::F32),
            s(NEXP, H - 2048, H, Dtype::F32),
            s(VOCAB_PAD, H, H, Dtype::F32),
        ]);
    }
    for n in [FUSED_COLS - 64, 2 * QD + NH * DREL + NH, KD + 32] {
        out.push(GemmShape {
            n: n as u32,
            k: H as u32,
            ldw: H as u32,
            input: Dtype::Bf16,
            output: Dtype::Bf16,
            class: PlanClass::Decode,
        });
    }
    out
}

impl Engine {
    /// Loads the model and plans the memory, as `ink::Engine::Engine`. Refuses a missing pin file (the algorithms
    /// must be pinned).
    ///
    /// # Errors
    ///
    /// [`RuntimeError`] for a refused configuration or any load or device failure.
    pub fn new(config: &EngineConfig) -> Res<Engine> {
        if config.max_chunk == 0 || config.max_chunk > config.t_max {
            return Err(RuntimeError::request("max_chunk"));
        }
        if config.moe_topk != 8 && config.moe_topk != 16 {
            return Err(RuntimeError::request(format!(
                "moe_topk must be 8 or 16, got {}",
                config.moe_topk
            )));
        }
        let pins_text = fs::read_to_string(&config.gemm_algos).map_err(|e| {
            RuntimeError::request(format!(
                "pin file {}: {e} (the Rust engine needs pinned algorithms; ink-tune writes them)",
                config.gemm_algos.display()
            ))
        })?;
        let mut pins = AlgoPins::from_json(&pins_text).rt()?;
        let shapes = planned_shapes();
        if pins.len() != shapes.len() {
            return Err(RuntimeError::request(format!(
                "pin file has {} shapes, the engine plans {}",
                pins.len(),
                shapes.len()
            )));
        }
        // Fused prefill projections reuse the pinned Mixed QD x H (for N = 8600, 6552) and KD x H (for N = 1056)
        // bf16 algorithms, so gemm-algos.json stays unchanged and large-N shapes keep their tuned tile.
        let mixed_q_algo = *pins
            .get(&GemmShape {
                n: QD as u32,
                k: H as u32,
                ldw: H as u32,
                input: Dtype::Bf16,
                output: Dtype::Bf16,
                class: PlanClass::Mixed,
            })
            .ok_or_else(|| RuntimeError::request("pin file missing mixed QD x H bf16 shape"))?;
        let mixed_k_algo = *pins
            .get(&GemmShape {
                n: KD as u32,
                k: H as u32,
                ldw: H as u32,
                input: Dtype::Bf16,
                output: Dtype::Bf16,
                class: PlanClass::Mixed,
            })
            .ok_or_else(|| RuntimeError::request("pin file missing mixed KD x H bf16 shape"))?;
        let mut mixed_fused_shapes = Vec::with_capacity(3);
        for (n, algo) in [
            (FUSED_COLS - 64, mixed_q_algo),
            (2 * QD + NH * DREL + NH, mixed_q_algo),
            (KD + 32, mixed_k_algo),
        ] {
            let s = GemmShape {
                n: n as u32,
                k: H as u32,
                ldw: H as u32,
                input: Dtype::Bf16,
                output: Dtype::Bf16,
                class: PlanClass::Mixed,
            };
            pins.insert(s, algo).rt()?;
            mixed_fused_shapes.push(s);
        }
        let max_session_tokens = if config.max_session_tokens == 0 {
            DEFAULT_MAX_SESSION_TOKENS
        } else {
            config.max_session_tokens as usize
        };
        if max_session_tokens > MAX_SESSION_TOKENS {
            return Err(RuntimeError::request(format!(
                "max_session_tokens {max_session_tokens} exceeds the model ceiling {MAX_SESSION_TOKENS}"
            )));
        }
        if config.target_photon.is_some() && config.nsa_kv.is_some() {
            return Err(RuntimeError::request(
                "target_photon and nsa_kv are mutually exclusive; enable at most one",
            ));
        }
        let tph_loaded = match &config.target_photon {
            Some(cfg) => {
                let prof = match cfg.profile {
                    TargetPhotonProfile::Lossless => TphProfile::Lossless,
                    TargetPhotonProfile::Balanced => TphProfile::Balanced,
                    TargetPhotonProfile::All8 => TphProfile::All8,
                    TargetPhotonProfile::File => TphProfile::File,
                };
                Some(TargetPhotonSpec::load_file(&cfg.path, prof).rt()?)
            }
            None => None,
        };
        let tph = tph_loaded.as_ref().map(|(s, _)| *s);
        let nsa = match config.nsa_kv {
            Some(cfg) => Some(
                NsaKvSpec::try_new_with_gist_pin(
                    cfg.chunk_size as usize,
                    cfg.topk as usize,
                    cfg.host_gib as usize,
                    cfg.hbm_cache_mib as usize,
                    cfg.coarse_fallback,
                    cfg.gist_budget as usize,
                    cfg.active_pages as usize,
                    cfg.pin_pages as usize,
                )
                .rt()?,
            ),
            None => None,
        };
        let phys_num_pages = if let Some(spec) = nsa
            && spec.gist_enabled()
        {
            (config.num_pages as usize).min((config.max_slots as usize) * spec.host_pages_per_slot())
        } else {
            config.num_pages as usize
        };
        if let Some(spec) = nsa {
            let need_host = spec.host_pool_bytes(phys_num_pages);
            let cap_host = spec.host_cap_bytes();
            if need_host > cap_host {
                return Err(RuntimeError::request(format!(
                    "nsa_kv host backing store for {} pages needs {:.2} GiB, exceeding --nsa-host-gib {} GiB \
                     (reduce --kv-pages or increase --nsa-host-gib)",
                    phys_num_pages,
                    need_host as f64 / 1_073_741_824.0,
                    spec.host_gib,
                )));
            }
        }
        let plan = visit_plan();
        let (mut nf, mut nf_u, mut nc, mut nr) = (0, 0, 0, 0);
        let mut full_index = Vec::new();
        let mut full_slot_index = Vec::new();
        let mut tph_comp_index = Vec::new();
        let mut ring_index = Vec::new();
        for v in &plan {
            if is_full_layer(v.layer) {
                full_index.push(Some(nf));
                if tph.is_some_and(|s| s.is_compressed_global(nf)) {
                    full_slot_index.push(None);
                    tph_comp_index.push(Some(nc));
                    nc += 1;
                } else if nsa.is_some() {
                    full_slot_index.push(None);
                    tph_comp_index.push(None);
                } else {
                    full_slot_index.push(Some(nf_u));
                    tph_comp_index.push(None);
                    nf_u += 1;
                }
                ring_index.push(None);
                nf += 1;
            } else {
                full_index.push(None);
                full_slot_index.push(None);
                tph_comp_index.push(None);
                ring_index.push(Some(nr));
                nr += 1;
            }
        }
        let tph_plan = tph.map(|spec| TargetPhotonPlan {
            n_comp: spec.n_compressed(),
            num_crs_pages: spec.coarse_pages_cap(config.num_pages as usize, config.max_slots as usize),
        });
        let nsa_plan = nsa.map(|spec| {
            let max_slots = config.max_slots as usize;
            NsaKvPlan {
                chunk_size: spec.chunk_size,
                topk: spec.topk,
                max_sel: spec.max_sel(),
                num_crs_pages: spec.coarse_pages_cap(phys_num_pages, max_slots),
                cache_sets_per_head: spec.cache_sets_per_head(max_slots),
                cache_lines_per_head: spec.cache_lines_per_head(max_slots),
                gist_budget: spec.gist_budget,
                gist_stride: spec.gist_stride(),
                active_pages: spec.active_pages,
            }
        });
        let mem = MemConfig {
            max_slots: config.max_slots as usize,
            num_pages: phys_num_pages,
            t_max: config.t_max as usize,
            max_chunk: config.max_chunk as usize,
            logit_rows_max: config.logit_rows_max as usize,
            kv_fp8: config.kv_fp8,
            moe_topk: config.moe_topk as usize,
            tph: tph_plan,
            nsa: nsa_plan,
        };
        // shared with the drafter this engine creates (one context, one stream: specrt.rs)
        let ctx = Rc::new(Context::new(0).rt()?);
        let dev_info = ctx.device().rt()?;
        let sm_count = usize::try_from(dev_info.sm_count).unwrap_or(74).max(1);
        eprintln!(
            "[engine] device {} sm_count={} vram={:.2} GiB",
            dev_info.name,
            sm_count,
            dev_info.mem_free_total.1 as f64 / 1_073_741_824.0
        );
        let st = Rc::new(ctx.new_stream().rt()?);
        let arena_bytes = mem.arena_bytes_capped(max_session_tokens);
        let mut arena = Arena::new(&ctx, &st, arena_bytes).rt()?;
        eprintln!(
            "[engine] arena {:.2} GiB (global_kv={}, moe_topk={})",
            arena_bytes as f64 / 1_073_741_824.0,
            if mem.kv_fp8 { "e4m3" } else { "bf16" },
            mem.moe_topk,
        );
        let w = Weights::load(&mut arena, &st, &config.model_dir, config.load_threads as usize).rt()?;
        let a = Activations::alloc_with_cap(&mut arena, &mem, max_session_tokens).rt()?;
        let looped: Vec<bool> = w.layers.iter().map(|l| l.controllers.is_some()).collect();
        let tc = GateTailW::alloc(&mut arena, &looped).rt()?;
        let mut rel_proj_t = Vec::with_capacity(w.layers.len());
        for i in 0..w.layers.len() {
            rel_proj_t.push(arena.take::<Bf16>(REL_EXT * DREL, &format!("rel_proj_t[{i}]")).rt()?);
        }
        eprintln!(
            "[engine] arena used {:.2} GiB (weights {:.2} GB)",
            arena.plan().used() as f64 / 1_073_741_824.0,
            w.bytes as f64 / 1e9
        );
        let k = Kernels::load(&ctx).rt()?;
        // kernel attributes the C++ sets (engine.cu: moe_attr_dev, da::prepare, da::ring_prepare; pfa::launch's
        // static attribute)
        for (id, smem) in [
            (KernelId::PmoeMoeGemm220380, MOE_SMEM_NVFP4),
            (KernelId::PmoeMoeGemm222380, MOE_SMEM_NVFP4),
            (KernelId::PmoeMoeGemm230380, MOE_SMEM_NVFP4_N1S1),
            (KernelId::PmoeMoeGemm232380, MOE_SMEM_NVFP4_N1S1),
            (KernelId::PmoeMoeGemm210380, MOE_SMEM_MXFP8),
            (KernelId::PmoeMoeGemm212380, MOE_SMEM_MXFP8),
            (KernelId::PmoeMoeGemmDec3054, MOE_DEC_SMEM_N1S1),
            (KernelId::PmoeMoeGemmDec3254, MOE_DEC_SMEM_N1S1),
            (KernelId::PmoeMoeGemmDec1054, MOE_DEC_SMEM_MXFP8),
            (KernelId::PmoeMoeGemmDec1254, MOE_DEC_SMEM_MXFP8),
            (KernelId::DaDecodeAttnKernel0False, DA_SMEM),
            (KernelId::DaDecodeAttnKernel0True, DA_SMEM),
            (KernelId::DaDecodeAttnKernel160, DA_SMEM16),
            (KernelId::DaDecodeAttnKernel161, DA_SMEM16),
            (KernelId::DaDecodeAttnKernel1False, DA_SMEM),
            (KernelId::DaDecodeAttnKernel1True, DA_SMEM),
            (KernelId::DaDecodeAttnRingKernel013, da_ring_smem(1)),
            (KernelId::DaDecodeAttnRingKernel023, da_ring_smem(2)),
            (KernelId::DaDecodeAttnRingKernel033, da_ring_smem(3)),
            (KernelId::DaDecodeAttnRingKernel043, da_ring_smem(4)),
            (KernelId::DaDecodeAttnRingKernel053, da_ring_smem(5)),
            (KernelId::DaDecodeAttnRingKernel063, da_ring_smem(6)),
            (KernelId::PfaPrefillAttnKernel42112False, PFA_SMEM),
            (KernelId::PfaPrefillAttnFarKernel42112, PFA_FAR_SMEM),
            (KernelId::PfaPrefillAttnFp8Kernel42112False, PFA_FP8_SMEM),
            (KernelId::PfaPrefillAttnFp8FarKernel422, PFA_FP8_FAR_SMEM),
            (KernelId::TphDecodeCoarseKernel0False, DA_SMEM),
            (KernelId::TphDecodeCoarseKernel0True, DA_SMEM),
            (KernelId::TphDecodeCoarseKernel1False, DA_SMEM),
            (KernelId::TphDecodeCoarseKernel1True, DA_SMEM),
            (KernelId::TphDecodeCoarseKernel160, DA_SMEM16),
            (KernelId::TphDecodeCoarseKernel161, DA_SMEM16),
            (KernelId::TphDecodeLocalKernel0False, DA_SMEM),
            (KernelId::TphDecodeLocalKernel0True, DA_SMEM),
            (KernelId::TphDecodeLocalKernel1False, DA_SMEM),
            (KernelId::TphDecodeLocalKernel1True, DA_SMEM),
            (KernelId::TphDecodeLocalKernel160, DA_SMEM16),
            (KernelId::TphDecodeLocalKernel161, DA_SMEM16),
            (KernelId::TphPrefillCoarseKernel0, PFA_FAR_SMEM),
            (KernelId::TphPrefillCoarseKernel1, PFA_FP8_FAR_SMEM),
            (KernelId::TphPrefillLocalKernel0, PFA_SMEM),
            (KernelId::TphPrefillLocalKernel1, PFA_FP8_SMEM),
            (KernelId::NsaDecodeCoarseMaskedKernelFalse, DA_SMEM),
            (KernelId::NsaDecodeCoarseMaskedKernelTrue, DA_SMEM),
            (KernelId::NsaDecodeCoarseMaskedKernel16, DA_SMEM16),
            (KernelId::NsaDecodeSparseKernelFalse, DA_SMEM),
            (KernelId::NsaDecodeSparseKernelTrue, DA_SMEM),
            (KernelId::NsaDecodeSparseKernel16, DA_SMEM16),
            (KernelId::NsaDecodeGistKernelFalse, DA_SMEM),
            (KernelId::NsaDecodeGistKernelTrue, DA_SMEM),
            (KernelId::NsaDecodeGistKernel16, DA_SMEM16),
            (KernelId::NsaPrefillQuestTopkKernel, NSA_PF_QUEST_SMEM),
            (KernelId::NsaPrefillCoarseMaskedKernel, PFA_FP8_FAR_SMEM),
            (KernelId::NsaPrefillSparseKernel, PFA_FAR_SMEM),
            (KernelId::NsaPrefillGistKernel, PFA_FAR_SMEM),
        ] {
            k.function(id).set_max_dynamic_smem(smem).rt()?;
        }
        if let (Some((spec, payload)), Some(tb)) = (&tph_loaded, &a.tph) {
            st.htod(&tb.weights, payload).rt()?;
            st.memset_zero(&tb.done_g).rt()?;
            st.memset_zero(&tb.pa_cnt).rt()?;
            eprintln!(
                "[engine] target-photon profile={} mask=0x{:02x} C={} w_loc={} sink={} ({}/8 global visits, {} coarse pages/visit)",
                spec.profile.name(),
                spec.visit_mask,
                spec.chunk_size,
                spec.w_loc,
                spec.sink_tokens,
                spec.n_compressed(),
                tph_plan.expect("tph plan").num_crs_pages,
            );
        }
        let nsa_host = if let (Some(spec), Some(np), Some(nb)) = (nsa, nsa_plan, &a.nsa) {
            let host_bytes = usize::try_from(spec.host_pool_bytes(mem.num_pages)).rt()?;
            let host = PinnedHostBuf::new_mapped(&ctx, host_bytes).rt()?;
            st.memset_byte(&nb.cache_tags, 0xff).rt()?;
            st.memset_zero(&nb.cache_lru).rt()?;
            st.memset_zero(&nb.row_max).rt()?;
            st.memset_zero(&nb.done_g).rt()?;
            st.memset_zero(&nb.pa_cnt).rt()?;
            st.memset_zero(&nb.sel_cnt).rt()?;
            st.memset_zero(&nb.pf_sel_cnt).rt()?;
            if let Some(gb) = &nb.gist {
                st.memset_zero(&gb.evict_done_g).rt()?;
                st.memset_zero(&gb.pin_cid).rt()?;
                st.memset_zero(&gb.pin_cnt).rt()?;
            }
            let hbm_crs_bytes = 4 * FULL_VISITS * np.num_crs_pages * ink_model::plan::PAGE_ELEMS;
            let hbm_cache_bytes = nb.hbm_cache.bytes();
            let hbm_gist_bytes = spec.gist_hbm_bytes(mem.max_slots);
            eprintln!(
                "[engine] nsa_paged_kv v2 C={} K_far={} (max_sel={}) coarse_fallback={} gist_budget={} active_pages={} pin_pages={} host_pool={:.2} GiB ({} pages, NUMA node={:?}, bound={}) hbm_coarse={:.2} GiB ({} crs_pages/visit) hbm_gist={:.1} MiB hbm_cache={:.1} MiB ({} sets x 4 ways + {} overflow/(slot,head))",
                spec.chunk_size,
                spec.k_far(),
                np.max_sel,
                spec.coarse_fallback,
                spec.gist_budget,
                spec.active_pages,
                spec.pin_pages,
                host.bytes() as f64 / 1_073_741_824.0,
                mem.num_pages,
                host.numa_node(),
                host.numa_bound(),
                hbm_crs_bytes as f64 / 1_073_741_824.0,
                np.num_crs_pages,
                hbm_gist_bytes as f64 / 1_048_576.0,
                hbm_cache_bytes as f64 / 1_048_576.0,
                np.cache_sets_per_head,
                np.max_sel,
            );
            Some(host)
        } else {
            None
        };
        // the tensor-core gate tail's weights from the fp32 transposed controllers (engine.cu: mg_tc_weights_kernel)
        let dev = Dev {
            k: &k,
            st: &st,
            sm_count,
        };
        for (l, tw) in w.layers.iter().zip(&tc.w) {
            if let (Some(cs), Some(tw)) = (&l.controllers, tw) {
                for (c, t) in cs.iter().zip(tw) {
                    dev.mg_tc_weights(&c.forget_t, &c.gain_t, t).rt()?;
                }
            }
        }
        for (l, rt) in w.layers.iter().zip(&rel_proj_t) {
            dev.rel_proj_t(&l.rel_proj, rt).rt()?;
        }
        let mut da_ring_slots = [0usize; 17];
        for (r, slot) in da_ring_slots.iter_mut().enumerate().skip(1) {
            let nw = (3 * r).div_ceil(8);
            let id = match nw {
                1 => KernelId::DaDecodeAttnRingKernel013,
                2 => KernelId::DaDecodeAttnRingKernel023,
                3 => KernelId::DaDecodeAttnRingKernel033,
                4 => KernelId::DaDecodeAttnRingKernel043,
                5 => KernelId::DaDecodeAttnRingKernel053,
                _ => KernelId::DaDecodeAttnRingKernel063,
            };
            let occ = k
                .function(id)
                .max_active_blocks_per_sm((nw * 32) as u32, da_ring_smem(nw))
                .rt()?;
            *slot = sm_count * usize::try_from(occ.max(1)).unwrap_or(1);
        }
        let mut lt = LtGemm::new(&st, pins).rt()?;
        lt.set_workspace(a.lt_ws.clone());
        for s in shapes.into_iter().chain(mixed_fused_shapes) {
            lt.pinned_opaque(s).rt()?;
        }
        // xk, xv adjacent: the k / v batch of the decode projections reads them as one strided buffer (D1)
        let xs = mem.t_max * H * 2;
        if a.xv.offset() != a.xk.offset() + xs {
            return Err(RuntimeError::request("k / v inputs not adjacent"));
        }
        let xkv = arena
            .span(a.xk.offset()..a.xk.offset() + 2 * xs)
            .rt()?
            .cast::<Bf16>()
            .rt()?;
        let (n_comp, ckpt_fp8) = if let Some(spec) = tph {
            (spec.n_compressed(), mem.kv_fp8)
        } else if nsa.is_some() {
            (FULL_VISITS, false)
        } else {
            (0, false)
        };
        let ckpt = resume::Checkpoints::new(&ctx, &st, mem.max_slots, n_comp, mem.ring_pages(), ckpt_fp8)?;
        eprintln!(
            "[engine] checkpoints {:.2} GiB",
            resume::Checkpoints::bytes_with_tph(mem.max_slots, n_comp, mem.ring_pages(), ckpt_fp8) as f64
                / 1_073_741_824.0
        );
        st.synchronize().rt()?;
        let graph_mem = usize::try_from(config.graph_mem).rt()?;
        check_free(&ctx, config.graph_mem + HEADROOM, config.kv_fp8, tph, nsa, "the engine")?;
        let slots = match (tph, tph_plan, nsa, nsa_plan) {
            (Some(spec), Some(tp), _, _) => Slots::new_with_tph(mem.max_slots, mem.num_pages, spec, tp.num_crs_pages),
            (_, _, Some(spec), Some(np)) => Slots::new_with_nsa_logical(
                mem.max_slots,
                mem.num_pages,
                config.num_pages as usize,
                spec,
                np.num_crs_pages,
            ),
            _ => Slots::new(mem.max_slots, mem.num_pages),
        };
        Ok(Engine {
            graphs: GraphCache::new(graph_mem),
            graph_mem,
            lt,
            xkv,
            ckpt,
            a,
            tc,
            rel_proj_t,
            w,
            k,
            arena,
            nsa_host,
            st,
            ctx,
            spec: specrt::SpecState::default(),
            slots: Rc::new(RefCell::new(slots)),
            mem,
            plan,
            full_index,
            full_slot_index,
            tph_comp_index,
            tph,
            nsa,
            ring_index,
            sm_count,
            da_ring_slots,
            last: None,
            committed: true,
            glue: Glue::Production,
            tap: None,
            trace_armed: false,
            last_trace: None,
            profile: false,
            profile_fine: false,
            marks: Vec::new(),
            graphs_on: config.graphs == Graphs::On,
            pt_g_sig: None,
            pt_crs_sig: None,
            pt_r_sig: None,
            pin_sig: None,
            mask_words: Vec::new(),
            #[cfg(feature = "fault-inject")]
            fault: fault::Fault::from_env(),
        })
    }

    /// Profile marks (a timing event at every C++ `mark`) for the following calls; [`Runtime::marks`] reads them.
    /// Profiled calls run eagerly, as in the C++ engine.
    pub fn set_profile(&mut self, on: bool) {
        self.profile = on;
    }

    /// Nodes per region over every captured graph (the C++ `graph_region_counts`).
    pub fn graph_region_counts(&self) -> std::collections::BTreeMap<String, usize> {
        self.graphs.region_counts()
    }

    fn limits(&self) -> Limits {
        let m = &self.mem;
        Limits {
            max_chunk: m.max_chunk,
            t_max: m.t_max,
            logit_rows_max: m.logit_rows_max,
            ring: m.ring_pages(),
            swa_scratch_pages: m.swa_scratch_pages(),
            pa_items_cap: self.a.pa_items_cap,
            pa_tiles_cap: m.pa_tiles_cap(),
            pa_partials_cap: self.a.pa_ws_floats / ink_model::plan::PA_WS_FLOATS_PER_PARTIAL,
        }
    }

    /// The host-to-device copies of `Engine::forward`.
    fn upload(&mut self, m: &CallMeta) -> Res<()> {
        let (a, st) = (&self.a, &self.st);
        let (t, s) = (m.t, m.call.len());
        if !self.spec.all_dev_ids(s) {
            st.htod(&a.ids.slice(0..t).rt()?, &m.ids).rt()?;
        }
        self.spec.copy_dev_ids(st, &a.ids, m)?;
        st.htod(&a.pos.slice(0..t).rt()?, &m.pos).rt()?;
        st.htod(&a.seg.slice(0..t).rt()?, &m.seg).rt()?;
        st.htod(&a.row0.slice(0..s).rt()?, &m.row0).rt()?;
        st.htod(&a.slot.slice(0..s).rt()?, &m.slot).rt()?;
        st.htod(&a.len.slice(0..s).rt()?, &m.len).rt()?;
        if !m.lrows.is_empty() {
            st.htod(&a.logit_rows.slice(0..m.lrows.len()).rt()?, &m.lrows).rt()?;
        }
        let slot_sig: Vec<(usize, bool)> = m.call.iter().map(|c| (c.slot, c.dec())).collect();
        let page_gen = self.slots.borrow().page_gen();
        if self
            .pt_g_sig
            .as_ref()
            .is_none_or(|(sig, g)| *g != page_gen || *sig != slot_sig)
        {
            st.htod(&a.pt_g, &m.pt_g).rt()?;
            self.pt_g_sig = Some((slot_sig.clone(), page_gen));
        }
        if self.pt_r_sig.as_ref().is_none_or(|sig| *sig != slot_sig) {
            st.htod(&a.pt_r, &m.pt_r).rt()?;
            self.pt_r_sig = Some(slot_sig.clone());
        }
        if !m.pt_r_pf.is_empty() {
            st.htod(&a.pt_r_pf.slice(0..m.pt_r_pf.len()).rt()?, &m.pt_r_pf).rt()?;
        }
        if let (Some(tb), Some(spec)) = (&a.tph, self.tph) {
            let ms = self.mem.max_slots;
            let (crs_gen, mut done_g_host) = {
                let slots = self.slots.borrow();
                (slots.crs_page_gen(), slots.tph_done_g().to_vec())
            };
            done_g_host.extend_from_within(0..ms);
            for c in &m.call {
                done_g_host[ms + c.slot] = spec.end_g(c.pos0) as u32;
            }
            if self
                .pt_crs_sig
                .as_ref()
                .is_none_or(|(sig, g)| *g != crs_gen || *sig != slot_sig)
            {
                st.htod(&tb.pt_crs, &m.pt_crs).rt()?;
                self.pt_crs_sig = Some((slot_sig, crs_gen));
            }
            if !m.pt_tph_pf.is_empty() {
                st.htod(&tb.pt_loc_pf.slice(0..m.pt_tph_pf.len()).rt()?, &m.pt_tph_pf)
                    .rt()?;
            }
            st.htod(&tb.done_g, &done_g_host).rt()?;
            st.htod(&tb.seg_pos0.slice(0..s).rt()?, &m.tph_seg_pos0).rt()?;
            st.htod(&tb.seg_end.slice(0..s).rt()?, &m.tph_seg_end).rt()?;
            let nd = m.da_slot.len();
            if nd > 0 {
                st.htod(&tb.da_slot.slice(0..nd).rt()?, &m.da_slot).rt()?;
            }
            let nt = m.pa_tph_items.len();
            if nt > 0 {
                let ti1 = tb.pa_items.cast::<[i32; 4]>().rt()?;
                let ti2 = tb.pa_items2.cast::<[i32; 4]>().rt()?;
                st.htod(&ti1.slice(0..nt).rt()?, &m.pa_tph_items).rt()?;
                st.htod(&ti2.slice(0..nt).rt()?, &m.pa_tph_items2).rt()?;
            }
        } else if let (Some(nb), Some(spec)) = (&a.nsa, self.nsa) {
            let ms = self.mem.max_slots;
            let (crs_gen, mut done_g_host, mut evict_g_host) = {
                let slots = self.slots.borrow();
                (
                    slots.crs_page_gen(),
                    slots.tph_done_g().to_vec(),
                    slots.nsa_evict_g().to_vec(),
                )
            };
            done_g_host.extend_from_within(0..ms);
            for c in &m.call {
                done_g_host[ms + c.slot] = spec.end_g(c.pos0) as u32;
            }
            if let Some(gb) = &nb.gist {
                evict_g_host.extend_from_within(0..ms);
                for c in &m.call {
                    evict_g_host[ms + c.slot] = spec.evict_g(c.pos0) as u32;
                }
                st.htod(&gb.evict_done_g, &evict_g_host).rt()?;
                if spec.pin_pages > 0 {
                    let pin_gen = self.slots.borrow().pin_gen();
                    if self.pin_sig != Some(pin_gen) {
                        let cap = ink_model::nsa_kv::MAX_PIN_CHUNKS;
                        let mut pin_cid_host = vec![0i32; ms * cap];
                        let mut pin_cnt_host = vec![0i32; ms];
                        {
                            let slots = self.slots.borrow();
                            for slot in 0..ms {
                                let chunks = slots.dsa_pin_chunks(slot);
                                let n = chunks.len().min(cap);
                                pin_cnt_host[slot] = n as i32;
                                pin_cid_host[slot * cap..slot * cap + n].copy_from_slice(&chunks[..n]);
                            }
                        }
                        st.htod(&gb.pin_cid, &pin_cid_host).rt()?;
                        st.htod(&gb.pin_cnt, &pin_cnt_host).rt()?;
                        self.pin_sig = Some(pin_gen);
                    }
                }
            }
            if self
                .pt_crs_sig
                .as_ref()
                .is_none_or(|(sig, g)| *g != crs_gen || *sig != slot_sig)
            {
                st.htod(&nb.pt_crs, &m.pt_crs).rt()?;
                self.pt_crs_sig = Some((slot_sig, crs_gen));
            }
            if !m.pt_tph_pf.is_empty() {
                st.htod(&nb.pt_loc_pf.slice(0..m.pt_tph_pf.len()).rt()?, &m.pt_tph_pf)
                    .rt()?;
            }
            st.htod(&nb.done_g, &done_g_host).rt()?;
            st.htod(&nb.seg_pos0.slice(0..s).rt()?, &m.tph_seg_pos0).rt()?;
            st.htod(&nb.seg_end.slice(0..s).rt()?, &m.tph_seg_end).rt()?;
            let nd = m.da_slot.len();
            if nd > 0 {
                st.htod(&nb.da_slot.slice(0..nd).rt()?, &m.da_slot).rt()?;
            }
            let nt = m.pa_tph_items.len();
            if nt > 0 {
                let ti1 = nb.pa_items.cast::<[i32; 4]>().rt()?;
                let ti2 = nb.pa_items2.cast::<[i32; 4]>().rt()?;
                st.htod(&ti1.slice(0..nt).rt()?, &m.pa_tph_items).rt()?;
                st.htod(&ti2.slice(0..nt).rt()?, &m.pa_tph_items2).rt()?;
            }
            let nsp = m.pa_nsa_sparse_items.len();
            if nsp > 0 {
                let si1 = nb.pa_sparse_items.cast::<[i32; 4]>().rt()?;
                let si2 = nb.pa_sparse_items2.cast::<[i32; 4]>().rt()?;
                st.htod(&si1.slice(0..nsp).rt()?, &m.pa_nsa_sparse_items).rt()?;
                st.htod(&si2.slice(0..nsp).rt()?, &m.pa_nsa_sparse_items2).rt()?;
            }
            let ngi = m.pa_nsa_gist_items.len();
            if ngi > 0
                && let Some(gb) = &nb.gist
            {
                let gi1 = gb.pa_gist_items.cast::<[i32; 4]>().rt()?;
                let gi2 = gb.pa_gist_items2.cast::<[i32; 4]>().rt()?;
                st.htod(&gi1.slice(0..ngi).rt()?, &m.pa_nsa_gist_items).rt()?;
                st.htod(&gi2.slice(0..ngi).rt()?, &m.pa_nsa_gist_items2).rt()?;
            }
        }
        let nd = m.dctx.len();
        if nd > 0 {
            let ms = self.mem.max_slots;
            st.htod(&a.da_ctx.slice(0..nd).rt()?, &m.dctx).rt()?;
            st.htod(&a.da_row0.slice(0..nd).rt()?, &m.drow0).rt()?;
            st.htod(&a.da_cs.slice(0..nd).rt()?, &m.dcs_g).rt()?;
            st.htod(&a.da_cs.slice(ms..ms + nd).rt()?, &m.dcs_r).rt()?;
            st.htod(&a.da_nrows.slice(0..nd).rt()?, &m.dnr).rt()?;
        }
        let has_pa = !m.pa_items[0].is_empty() || !m.pa_items[1].is_empty();
        if has_pa {
            let segs = a.pa_segs.cast::<[i32; 4]>().rt()?;
            st.htod(&segs.slice(0..s).rt()?, &m.pa_segs).rt()?;
            let (i1, i2) = (
                a.pa_items.cast::<[i32; 4]>().rt()?,
                a.pa_items2.cast::<[i32; 4]>().rt()?,
            );
            for kind in 0..2 {
                let n = m.pa_items[kind].len();
                if n > 0 {
                    let off = kind * a.pa_items_cap;
                    st.htod(&i1.slice(off..off + n).rt()?, &m.pa_items[kind]).rt()?;
                    st.htod(&i2.slice(off..off + n).rt()?, &m.pa_items2[kind]).rt()?;
                }
            }
        }
        Ok(())
    }

    fn check_slot(&self, slot: usize) -> Res<()> {
        let count = self.slots.borrow().count();
        if slot < count {
            Ok(())
        } else {
            Err(RuntimeError::request(format!("slot {slot} of {count}")))
        }
    }

    fn last_rows(&self) -> usize {
        self.last.as_ref().map_or(0, |m| m.lrows.len())
    }
}

impl Runtime for Engine {
    fn identity(&self) -> Source {
        Source::this_build()
    }

    fn pa_partials_cap(&self) -> Option<usize> {
        // the same number the prefill-attention workspace is sized with (`limits()`)
        Some(self.a.pa_ws_floats / ink_model::plan::PA_WS_FLOATS_PER_PARTIAL)
    }

    fn reset_slot(&mut self, slot: usize) -> Res<()> {
        self.check_slot(slot)?;
        // a commit after the reset would advance the emptied slot over rows whose K/V went with its pages
        if !self.committed
            && let Some(m) = &self.last
            && m.call.iter().any(|c| c.slot == slot)
        {
            return Err(RuntimeError::request(format!(
                "reset_slot: slot {slot} is in the uncommitted last forward call (commit it first; 0 rows drops it)"
            )));
        }
        self.slots.borrow_mut().reset(slot);
        self.ckpt.clear(slot);
        if let (Some(nb), Some(np)) = (&self.a.nsa, self.mem.nsa) {
            let lines_per_slot = 8 * np.cache_lines_per_head;
            let off = slot * lines_per_slot;
            let tags = nb.cache_tags.slice(off..off + lines_per_slot).rt()?;
            self.st.memset_byte(&tags, 0xff).rt()?;
        }
        let n = NVISITS * 3 * SLD;
        self.st
            .memset_zero(&self.a.conv.slice(slot * n..(slot + 1) * n).rt()?)
            .rt()
    }

    fn length(&self, slot: usize) -> Res<usize> {
        self.check_slot(slot)?;
        Ok(self.slots.borrow().length(slot))
    }

    fn free_pages(&self) -> Res<usize> {
        Ok(self.slots.borrow().free_pages())
    }

    fn set_dsa_exact_spans(&mut self, slot: usize, spans: Option<std::sync::Arc<[(u32, u32)]>>) {
        self.slots.borrow_mut().set_dsa_exact_spans(slot, spans);
    }

    fn set_dsa_pin_plan(
        &mut self,
        slot: usize,
        pages: Option<std::sync::Arc<[u32]>>,
        chunks: Option<std::sync::Arc<[i32]>>,
    ) {
        self.slots.borrow_mut().set_dsa_pin_plan(slot, pages, chunks);
    }

    fn forward(&mut self, segs: &[SegIn<'_>]) -> Res<usize> {
        // a call that fails leaves nothing to commit, sample or accept (not the call before it)
        self.last = None;
        // before any page is taken: an id outside the vocabulary would make the embedding read out of bounds
        for s in segs {
            meta::check_ids(s.ids, VOCAB).rt()?;
        }
        let reqs: Vec<SegReq> = segs
            .iter()
            .map(|s| SegReq {
                slot: s.slot,
                m: s.ids.len(),
                logits: s.logits,
            })
            .collect();
        let lim = self.limits();
        let mut m = build_call(&mut self.slots.borrow_mut(), &reqs, &lim).rt()?;
        for (s, c) in segs.iter().zip(&m.call) {
            m.ids[c.row0..c.row0 + c.m].copy_from_slice(s.ids);
        }
        self.save_windows(&m.call)?;
        Engine::upload(self, &m)?; // the inherent method (SpecRuntime has an `upload` too)
        #[cfg(feature = "fault-inject")]
        self.fault.after_upload(&self.st, &self.a.ids)?;
        self.marks.clear();
        let glue = if self.glue == Glue::Reference { 1 } else { 6 };
        let tree_armed = self.spec.tree_armed.take();
        let tree_active =
            tree_armed.is_some() && self.tph.is_none() && self.nsa.is_none() && m.call.iter().all(|c| c.dec());
        let mut key = meta::cache_key(glue, &m.call);
        if tree_active {
            key.push_str(":tree");
        }
        // the C++ `graphable`: graphs on, no tap, no profile, decode segments only; an armed launch trace runs the
        // call eagerly (the trace of an eager call)
        let graphable =
            self.graphs_on && self.tap.is_none() && !self.profile && !self.trace_armed && meta::graphable(&m.call);
        // a held graph is replayed; a new key is captured while the reserve has room, else it runs eagerly
        self.graphs
            .set_reserve(self.graph_mem.saturating_sub(self.spec.draft_graph_bytes()));
        let graphed = graphable && (self.graphs.get(&key).is_some() || self.graphs.admits(&key));
        let trace = self.trace_armed;
        if trace {
            self.st.start_trace(&self.arena).rt()?;
        }
        let reference = self.glue == Glue::Reference || self.tap.is_some();
        let tree_slot_bufs = if let Some(tb) = tree_armed.filter(|_| tree_active) {
            let b = self.spec.bufs.borrow();
            let ms = self.mem.max_slots;
            Some((
                b.typed::<u16>(tb.mask, ms * 16, "tree mask")?,
                b.typed::<u8>(tb.depth, ms * 16, "tree depth")?,
                b.typed::<i8>(tb.prev3, ms * 16 * 3, "tree prev3")?,
            ))
        } else {
            None
        };
        let mut run = |capture: Option<&Capture<'_>>| {
            let tree = match (&tree_slot_bufs, &self.spec.tree_scratch) {
                (Some((sm, sd, sp)), Some(ts)) => Some(forward::TreeFwd {
                    slot_mask: sm,
                    slot_depth: sd,
                    slot_prev3: sp,
                    seg_mask: &ts.seg_mask,
                    seg_depth: &ts.seg_depth,
                    seg_prev3: &ts.seg_prev3,
                    log_pos: &ts.log_pos,
                }),
                _ => None,
            };
            Fwd {
                dev: Dev {
                    k: &self.k,
                    st: &self.st,
                    sm_count: self.sm_count,
                },
                st: &self.st,
                ctx: &self.ctx,
                lt: &mut self.lt,
                a: &self.a,
                tc: &self.tc,
                rel_proj_t: &self.rel_proj_t,
                w: &self.w,
                m: &m,
                mem: &self.mem,
                plan: &self.plan,
                full_index: &self.full_index,
                full_slot_index: &self.full_slot_index,
                tph_comp_index: &self.tph_comp_index,
                tph: self.tph,
                nsa: self.nsa,
                nsa_host: self.nsa_host.as_ref(),
                ring_index: &self.ring_index,
                sm_count: self.sm_count,
                da_ring_slots: &self.da_ring_slots,
                xkv: &self.xkv,
                reference,
                tap: self.tap.as_mut(),
                marks: self.profile.then_some(&mut self.marks),
                fine: self.profile && self.profile_fine,
                capture,
                tree,
            }
            .run_model()
        };
        let chunks = (meta::decode_gx(&m.call, true), meta::decode_gx(&m.call, false));
        let tph_chunks = self.tph.map_or((0, 0), |spec| meta::decode_tph_chunks(&m.call, spec));
        let nsa_chunks = self
            .nsa
            .map_or((0, 0, 0, 0), |spec| meta::decode_nsa_chunks(&m.call, spec));
        let r = meta::decode_r(&m.call);
        if graphed {
            if let Some(e) = self.graphs.entry_mut(&key) {
                retarget(
                    e,
                    chunks,
                    tph_chunks,
                    nsa_chunks,
                    r,
                    m.call.len(),
                    self.sm_count,
                    &self.da_ring_slots,
                    self.a.da_opart_floats,
                )?;
                e.graph.launch().rt()?;
            } else {
                // capture at first use; a failure inside drops the capture, which ends it. Sticky CUDA device errors
                // propagate immediately (review V1: fail fast on a poisoned context); non-sticky capture refusals mark
                // the key refused so later calls run eagerly instead of retrying (review V8), and this call runs
                // eagerly. A successful capture is charged the free memory it took up to its first replay.
                let t0 = Instant::now();
                self.st.synchronize().rt()?;
                let free0 = self.ctx.mem_info().rt()?.0;
                let captured = (|| {
                    let cap = self.st.begin_capture().rt()?;
                    run(Some(&cap))?;
                    let mut graph = cap.end().rt()?;
                    self.graphs.ablate(&mut graph)?;
                    Ok::<_, RuntimeError>(graph)
                })();
                match captured {
                    Ok(graph) => {
                        graph.launch().rt()?;
                        self.st.synchronize().rt()?;
                        let free1 = self.ctx.mem_info().rt()?.0;
                        let bytes = free0.saturating_sub(free1);
                        let nodes = graph.nodes().len();
                        self.graphs
                            .insert(key.clone(), graph, bytes, chunks, tph_chunks, nsa_chunks, r)?;
                        tracing::debug!(
                            target: "ink_step",
                            phase = "graph",
                            event = "capture",
                            key = %key,
                            nodes,
                            bytes,
                            free = free1,
                            held = self.graphs.held(),
                            live = self.graphs.live(),
                            captures = self.graphs.captures(),
                            refused = self.graphs.refused(),
                            capture_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX),
                        );
                        self.last_trace = Some(TraceSrc::Graph {
                            key: key.clone(),
                            segs: meta::graph_key(glue, &m.call)
                                .split_once(':')
                                .map_or_else(String::new, |k| k.1.to_owned()),
                        });
                    }
                    Err(err) if err.kind() == ink_rt_api::ErrorKind::Device => return Err(err),
                    Err(err) => {
                        self.graphs.refuse(&key);
                        tracing::warn!(
                            key = %key,
                            error = %err,
                            refused = self.graphs.refused(),
                            "graph capture failed; running eagerly"
                        );
                        run(None)?;
                    }
                }
            }
        } else {
            let res = run(None);
            if trace {
                let lines = self.st.finish_trace().unwrap_or_default();
                self.last_trace = Some(TraceSrc::Eager(meta::graph_key(glue, &m.call), lines));
            }
            res?;
        }
        let n = m.lrows.len();
        self.last = Some(m);
        self.committed = false;
        self.spec.last_tree = tree_active;
        self.spec.tree_path_ready = false;
        Ok(n)
    }

    fn commit(&mut self, kept: &[u32]) -> Res<()> {
        let Some(m) = self.last.as_ref() else {
            return Err(RuntimeError::request("commit without a forward call"));
        };
        if self.committed {
            return Err(RuntimeError::request("the last forward call was committed already"));
        }
        let s = m.call.len();
        if kept.len() != s {
            return Err(RuntimeError::request("commit counts"));
        }
        let decode_only = m.call.iter().all(|c| c.dec());
        let mut cnt = Vec::with_capacity(s);
        let mut tail_row0 = Vec::with_capacity(s);
        for (idx, (k, c)) in kept.iter().zip(&m.call).enumerate() {
            let k_usize = *k as usize;
            if k_usize > c.m {
                return Err(RuntimeError::request("commit count range"));
            }
            if !c.dec() && k_usize != 0 && k_usize != c.m {
                return Err(RuntimeError::request("prefill segment commit must be 0 or full length"));
            }
            if decode_only {
                cnt.push(*k as i32);
            } else {
                tail_row0.push((idx * meta::MAX_DEC_ROWS) as i32);
                cnt.push(if !c.dec() && k_usize == c.m { 3 } else { *k as i32 });
            }
        }
        let a = &self.a;
        if !decode_only {
            self.st.htod(&a.row0.slice(0..s).rt()?, &tail_row0).rt()?;
        }
        self.st.htod(&a.cnt.slice(0..s).rt()?, &cnt).rt()?;
        let tail_rows = self.mem.conv_tail_rows();
        let tree_path_buf = if self.spec.tree_path_ready {
            self.spec.tree_scratch.as_ref().map(|ts| ts.seg_path.clone())
        } else {
            None
        };
        let dev = Dev {
            k: &self.k,
            st: &self.st,
            sm_count: self.sm_count,
        };
        if let Some(ref path_buf) = tree_path_buf {
            let ms = self.mem.max_slots;
            let pt_g_dec = a.pt_g.slice(ms * ink_model::plan::KPT..a.pt_g.len()).rt()?;
            let pt_r_dec = a.pt_r.slice(ms * ink_model::plan::KPT..a.pt_r.len()).rt()?;
            let g_elem = if self.mem.kv_fp8 { 1usize } else { 2usize };
            let g_bytes = self.mem.num_pages * ink_model::plan::PAGE_ELEMS * g_elem;
            for fi in 0..ink_model::plan::FULL_VISITS {
                let kp = a.kpool.slice(fi * g_bytes..(fi + 1) * g_bytes).rt()?;
                let vp = a.vpool.slice(fi * g_bytes..(fi + 1) * g_bytes).rt()?;
                dev.kv_compact_tree(
                    s,
                    self.mem.kv_fp8,
                    &kp,
                    &vp,
                    &pt_g_dec,
                    ink_model::plan::KPT,
                    &a.da_ctx,
                    &a.cnt,
                    path_buf,
                )
                .rt()?;
            }
            let r_elems = ms * self.mem.ring_pages() * ink_model::plan::PAGE_ELEMS;
            for ri in 0..ink_model::plan::RING_VISITS {
                let kp = a
                    .kring
                    .slice(ri * r_elems..(ri + 1) * r_elems)
                    .rt()?
                    .cast::<u8>()
                    .rt()?;
                let vp = a
                    .vring
                    .slice(ri * r_elems..(ri + 1) * r_elems)
                    .rt()?
                    .cast::<u8>()
                    .rt()?;
                dev.kv_compact_tree(
                    s,
                    false,
                    &kp,
                    &vp,
                    &pt_r_dec,
                    ink_model::plan::KPT,
                    &a.da_ctx,
                    &a.cnt,
                    path_buf,
                )
                .rt()?;
            }
        }
        let args = glue::CommitArgs {
            convx: a.convx.ptr(),
            convx_kstride: tail_rows as i64,
            convx_vstride: (tail_rows * SLD) as i64,
            state: a.conv.ptr(),
            st_slot_stride: (NVISITS * 3 * SLD) as i64,
            st_visit_stride: (3 * SLD) as i64,
            row0: a.row0.ptr(),
            slot: a.slot.ptr(),
            cnt: a.cnt.ptr(),
            path: tree_path_buf.as_ref().map_or(bytemuck::Zeroable::zeroed(), DevBuf::ptr),
            nseg: s as i32,
            nvisits: NVISITS as i32,
        };
        dev.conv_commit(s, &args).rt()?;
        self.spec.last_tree = false;
        self.spec.tree_path_ready = false;
        let calls: Vec<(usize, usize, usize, bool, usize)> = m
            .call
            .iter()
            .zip(kept)
            .map(|(c, &k)| (c.slot, c.pos0, c.m, c.dec(), k as usize))
            .collect();
        let tph_spec = self.tph;
        let nsa_spec = self.nsa;
        {
            let mut slots = self.slots.borrow_mut();
            for (slot, pos0, cm, is_dec, k) in calls {
                slots.advance(slot, k);
                if let Some(spec) = tph_spec {
                    if is_dec {
                        if k > 0 {
                            slots.set_tph_done_g(slot, spec.end_g(pos0) as u32);
                        }
                    } else if k == cm {
                        slots.set_tph_done_g(slot, spec.end_g(pos0 + cm) as u32);
                    }
                } else if let Some(spec) = nsa_spec {
                    if is_dec {
                        if k > 0 {
                            slots.set_tph_done_g(slot, spec.end_g(pos0) as u32);
                            slots.set_nsa_evict_g(slot, spec.evict_g(pos0) as u32);
                        }
                    } else if k == cm {
                        slots.set_tph_done_g(slot, spec.end_g(pos0 + cm) as u32);
                        slots.set_nsa_evict_g(slot, spec.evict_g(pos0 + cm) as u32);
                    }
                }
            }
        }
        self.committed = true;
        Ok(())
    }

    fn logits_host(&self, rows: usize, out: &mut Vec<f32>) -> Res<()> {
        if rows > self.last_rows() {
            return Err(RuntimeError::request(format!(
                "{rows} logit rows requested, the last call returned {}",
                self.last_rows()
            )));
        }
        out.clear();
        out.resize(rows * LOGIT_ROW, 0.0);
        self.st.dtoh(out, &self.a.logits.slice(0..rows * VOCAB_PAD).rt()?).rt()
    }

    fn samples_on_device(&self) -> bool {
        true
    }

    fn sample_host(&mut self, params: &[DeviceSampling], rows: usize, out: &mut Vec<i32>) -> Res<()> {
        let nlog = self.last_rows();
        if rows > nlog {
            return Err(RuntimeError::request(format!(
                "{rows} sampled rows requested, the last call returned {nlog}"
            )));
        }
        self.sample_rows(params, "ink_rt_sample_host")?;
        out.clear();
        out.resize(rows, 0);
        self.st.dtoh(out, &self.a.amax.slice(0..rows).rt()?).rt()
    }

    fn argmax_host(&self, rows: usize, out: &mut Vec<i32>) -> Res<()> {
        let nlog = self.last_rows();
        if rows > nlog {
            return Err(RuntimeError::request(format!(
                "{rows} argmax rows requested, the last call returned {nlog}"
            )));
        }
        if nlog > 0 {
            Dev {
                k: &self.k,
                st: &self.st,
                sm_count: self.sm_count,
            }
            .argmax(nlog, &self.a.logits, &self.a.amax)
            .rt()?;
        }
        out.clear();
        out.resize(rows, 0);
        self.st.dtoh(out, &self.a.amax.slice(0..rows).rt()?).rt()
    }

    fn mask_logits(&mut self, first: usize, rows: usize, ids: &[i32]) -> Res<()> {
        let nlog = self.last_rows();
        if first + rows > nlog {
            return Err(RuntimeError::request(format!(
                "mask of logit rows {first}..{} requested, the last call returned {nlog}",
                first + rows
            )));
        }
        for &id in ids {
            let id = usize::try_from(id)
                .ok()
                .filter(|&i| i < ink_rt_api::VOCAB)
                .ok_or_else(|| RuntimeError::request(format!("mask of token id {id} outside the vocabulary")))?;
            self.st
                .fill_strided(
                    &self.a.logits,
                    first * VOCAB_PAD + id,
                    VOCAB_PAD,
                    rows,
                    f32::NEG_INFINITY,
                )
                .rt()?;
        }
        Ok(())
    }

    fn mask_allowed(&mut self, row: usize, allowed: &[u32]) -> Res<()> {
        self.mask_rows(&[(row, 0)], &[allowed])
    }

    /// On the device, in stream order after the forward call: the distinct masks back to back (padded with zero
    /// words to the vocabulary's word count) and the row list in two uploads, then one `mask_rows_kernel` launch for
    /// every row. Words beyond the vocabulary are not uploaded.
    fn mask_rows(&mut self, rows: &[(usize, usize)], masks: &[&[u32]]) -> Res<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let nlog = self.last_rows();
        let words = ink_rt_api::VOCAB.div_ceil(32);
        let n = rows.len();
        if 2 * n > self.a.allow_rows.len() || masks.len() * words > self.a.allow.len() {
            return Err(RuntimeError::request(format!(
                "{n} masked rows with {} allow-masks requested, the runtime holds {}",
                masks.len(),
                self.a.allow_rows.len() / 2
            )));
        }
        // the rows, then the mask index of each
        let mut meta = vec![0i32; 2 * n];
        for (k, &(row, m)) in rows.iter().enumerate() {
            if row >= nlog || m >= masks.len() {
                return Err(RuntimeError::request(format!(
                    "allow-mask {m} of {} on logit row {row} requested, the last call returned {nlog}",
                    masks.len()
                )));
            }
            meta[k] = i32::try_from(row).map_err(|_| RuntimeError::request("logit row beyond i32"))?;
            meta[n + k] = i32::try_from(m).map_err(|_| RuntimeError::request("mask index beyond i32"))?;
        }
        let host = &mut self.mask_words;
        host.clear();
        host.resize(masks.len() * words, 0);
        for (m, mask) in masks.iter().enumerate() {
            let n = mask.len().min(words);
            host[m * words..m * words + n].copy_from_slice(&mask[..n]);
        }
        self.st.htod(&self.a.allow.slice(0..host.len()).rt()?, host).rt()?;
        self.st.htod(&self.a.allow_rows.slice(0..2 * n).rt()?, &meta).rt()?;
        Dev {
            k: &self.k,
            st: &self.st,
            sm_count: self.sm_count,
        }
        .mask_rows(
            &self.a.logits,
            nlog,
            &self.a.allow,
            words,
            masks.len(),
            &self.a.allow_rows,
            n,
        )
        .rt()
    }

    fn set_graphs(&mut self, graphs: Graphs) -> Res<()> {
        // as the C++ `set_graphs`: the cache stays; graphs off runs every call eagerly
        self.graphs_on = graphs == Graphs::On;
        Ok(())
    }

    fn set_glue(&mut self, glue: Glue) -> Res<()> {
        self.glue = glue;
        Ok(())
    }

    fn set_tap(&mut self, tap: Option<TapFn>) -> Res<()> {
        self.tap = tap;
        Ok(())
    }

    fn stats(&self) -> Res<RuntimeStats> {
        Ok(RuntimeStats {
            arena_used: self.arena.plan().used() as u64,
            weight_bytes: self.w.bytes as u64,
            graph_captures: self.graphs.captures(),
            graphs_live: self.graphs.live() as u64,
            graph_bytes: self.graphs.held() as u64,
            graphs_refused: self.graphs.refused() as u64,
            gemm_fallbacks: 0,
        })
    }

    fn sync(&mut self) -> Res<()> {
        self.st.synchronize().rt()
    }

    fn set_profile_fine(&mut self, on: bool) -> Res<()> {
        self.profile_fine = on;
        Ok(())
    }

    fn set_profile(&mut self, on: bool) -> Res<()> {
        Engine::set_profile(self, on);
        Ok(())
    }

    fn marks(&mut self) -> Res<Vec<(String, f32)>> {
        let mut out: Vec<(String, f32)> = Vec::new();
        for pair in self.marks.windows(2) {
            let ms = pair[0].1.elapsed_ms(&pair[1].1).rt()?;
            match out.iter_mut().find(|(n, _)| *n == pair[0].0) {
                Some(e) => e.1 += ms,
                None => out.push((pair[0].0.clone(), ms)),
            }
        }
        Ok(out)
    }

    fn dump(&mut self, what: Dump, path: &Path) -> Res<()> {
        let text = match what {
            Dump::WeightSums => {
                let end = self.a.kpool.offset();
                let sums = weight_sums(&self.arena, &self.st, &self.w, end).rt()?;
                weight_sums_text(&sums, end)
            }
            Dump::ArenaMap => arena_map_text(self.arena.plan()),
            Dump::LaunchTrace => {
                let (key, lines, edges) = match &self.last_trace {
                    None => {
                        return Err(RuntimeError::request(
                            "no launch trace: no graph captured yet and no armed eager call",
                        ));
                    }
                    Some(TraceSrc::Eager(key, lines)) => (key, lines.clone(), lines.len().saturating_sub(1)),
                    Some(TraceSrc::Graph { key, segs }) => {
                        let e = self
                            .graphs
                            .entry(key)
                            .ok_or_else(|| RuntimeError::request(format!("graph {key} not in the cache")))?;
                        let (lines, edges) = e.graph.launch_trace(&self.arena).rt()?;
                        // the C++ key format: glue|gx_full/gx_swa:segments, with the graph's chunks now
                        let glue = key.split_once('|').map_or(key.as_str(), |k| k.0);
                        (&format!("{glue}|{}/{}:{segs}", e.chunks.0, e.chunks.1), lines, edges)
                    }
                };
                let mut s = format!(
                    "{{\"format\":\"ink-launch-trace/1\",\"key\":\"{}\",\"nodes\":{},\"edges\":{edges},\"arena_cap\":{}}}\n",
                    key.replace(['"', '\\'], "_"),
                    lines.len(),
                    self.arena.plan().cap()
                );
                for l in &lines {
                    s.push_str(l);
                    s.push('\n');
                }
                s
            }
        };
        fs::write(path, text).map_err(|e| RuntimeError::request(format!("writing {}: {e}", path.display())))
    }

    fn set_launch_trace(&mut self, on: bool) -> Res<()> {
        self.trace_armed = on;
        Ok(())
    }

    fn set_ablation(&mut self, regions: &[&str]) -> Res<()> {
        self.graphs.set_ablation(regions)
    }

    fn spec(&mut self) -> Option<&mut dyn SpecRuntime> {
        Some(self)
    }

    fn checkpoints(&mut self) -> Option<&mut dyn SlotCheckpoints> {
        Some(self)
    }

    fn sampler_probe(&mut self) -> Option<&mut dyn SamplerProbe> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planned_shapes_are_the_cpp_constructors_22() {
        let s = planned_shapes();
        assert_eq!(s.len(), 25);
        let uniq: std::collections::BTreeSet<_> = s.iter().collect();
        assert_eq!(uniq.len(), 25);
        // the four fused-projection shapes of D1 (pin entries of the production pin file)
        for n in [8600, 6552, 1056, 1024] {
            assert!(
                s.iter()
                    .any(|x| x.n == n && x.k == 2304 && x.class == PlanClass::Decode)
            );
        }
        // router K groups use the full row stride of the router weights
        assert!(
            s.iter()
                .any(|x| x.n == 128 && x.k == 256 && x.ldw == 2304 && x.output == Dtype::F32)
        );
    }
}
