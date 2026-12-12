//! [`RustPhoton`]: native Rust + `sm_80` CUDA runtime for Target-Anchored PHOTON DFlash2
//! (`arXiv:2512.20687v2` Section 2.1).
//!
//! Architecture summary (5 untied DFlash2 layers, configurable coarse chunk size `C = 8` or `C = 16`):
//! - SWA layers (`{0, 2, 4}`): standard `SWA-2048` (`RING = 4096` BF16 ring, `rope_theta = 10_000`).
//! - PHOTON layers (`{1, 3}`): `1/C`-rate Target-Anchored `CoarseDraftKvPool` (FP8 E4M3 paged KV,
//!   `global_rope_theta = 1_000_000`) + L2-resident `LocalChunkRingBuffer` (`LOC_WIN = 64` BF16) +
//!   `R = 4` `ContextConverter` virtual prefix slots fused via exact online-softmax reduction.
//!
//! Field order is drop order: graphs, cuBLASLt handle, buffers, kernels, arena, stream, context.

mod ops;

use std::cell::{Cell, RefCell};
use std::fs;
use std::path::Path;
use std::rc::Rc;

use ink_cuda::{AlgoPins, Arena, Bf16, Context, CudaError, DevBuf, Dtype, GemmShape, Graph, LtGemm, PlanClass, Stream};
use ink_kernels::{F16, KernelId, Kernels};
use ink_model::Checkpoint;
use ink_model::dflash2::{
    self as m, ATTN_SMEM, ATTN_SPLITS, BLK, CONV_PROJ_N, COS_SIN_POS, DFlash2Checkpoints, DRAFTS, GLOBAL_ATTN_SMEM,
    GLOBAL_ATTN_SPLITS, GLOBAL_KPT, GLOBAL_PAGE, H, HD, HEAD_N, INTER, KVH, MASK_TOKEN_ID, NH, NLAYERS, RING, SEL_RANK,
    TOP_K, TOPK_CHUNKS, VOCAB_PAD,
};
use ink_model::photon::{self as pm, CONV_R, LOC_WIN, PhotonConfig};
use ink_rt_api::{DevBuf as ApiBuf, DraftConfig, Drafter, FEAT_ROW_BYTES, ProposalBufs, RuntimeError, VerifyWidth};

use self::ops::PhotonDev;
use crate::devbufs::DevBufs;
use crate::dflash2::SharedTargetBufs;
use crate::dflash2::ops::{Dev, head_gemm_ids, head_gemm_smem};
use crate::engine::SharedGlobalPages;
use crate::error::rt;

type Res<T> = Result<T, RuntimeError>;

/// Maximum rows processed per chunk in `commit_rows`.
const COMMIT_CHUNK: usize = 2048;

struct LayerW {
    in_norm: DevBuf<Bf16>,
    post_norm: DevBuf<Bf16>,
    attn_conv_base: DevBuf<Bf16>,
    attn_conv_proj: DevBuf<Bf16>,
    mlp_conv_base: DevBuf<Bf16>,
    mlp_conv_proj: DevBuf<Bf16>,
    /// Fused `[Q(4096), K(1024), V(1024)]` x H = `[6144, 2304]`. `kv_proj` slices rows `4096..6144`.
    qkv_proj: DevBuf<Bf16>,
    o_proj: DevBuf<Bf16>,
    q_norm: DevBuf<Bf16>,
    k_norm: DevBuf<Bf16>,
    /// Fused `[Gate(6912), Up(6912)]` x H = `[13824, 2304]`.
    gate_up_proj: DevBuf<Bf16>,
    down_proj: DevBuf<Bf16>,
}

struct PhotonW {
    pool_norm_in_w: DevBuf<Bf16>,  // [H]
    pool_q: DevBuf<Bf16>,          // [H]
    pool_pos_bias: DevBuf<f32>,    // [chunk_size]
    pool_proj: DevBuf<Bf16>,       // [H, H]
    pool_norm_out_w: DevBuf<Bf16>, // [H]
    z_start: DevBuf<Bf16>,         // [H]
    conv_expand: DevBuf<Bf16>,     // [CONV_R * H, H]
    conv_slot_norm: DevBuf<Bf16>,  // [CONV_R * H]
}

struct Weights {
    fc: DevBuf<Bf16>,
    hidden_norm: DevBuf<Bf16>,
    norm: DevBuf<Bf16>,
    sel_proj: DevBuf<Bf16>,
    pred_cb: DevBuf<Bf16>,
    succ_cb: DevBuf<Bf16>,
    layers: Vec<LayerW>,
    photon: PhotonW,
    embed: DevBuf<Bf16>,
    embed_norm: DevBuf<Bf16>,
    head: DevBuf<Bf16>,
    head_i8: Option<(DevBuf<i8>, DevBuf<f32>)>,
    mask_emb: DevBuf<Bf16>,
    cos_sin: DevBuf<Bf16>,
    cos_sin_global: DevBuf<Bf16>,
    cos_sin_coarse: DevBuf<Bf16>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerAttnKind {
    /// Standard SWA-2048 (`RING = 4096` BF16 ring, `rope_theta = 10_000`).
    Swa,
    /// `1/C`-rate `CoarseDraftKvPool` E4M3 + bounded L2-resident local chunk ring + `R=4` `ContextConverter`.
    CoarsePlusLocal,
}

enum LayerKv {
    Swa {
        k_ring: DevBuf<Bf16>,
        v_ring: DevBuf<Bf16>,
    },
    CoarsePlusLocal {
        k_loc: DevBuf<Bf16>,
        v_loc: DevBuf<Bf16>,
        k_coarse: DevBuf<u8>,
        v_coarse: DevBuf<u8>,
        ks_coarse: DevBuf<f32>,
        vs_coarse: DevBuf<f32>,
    },
}

/// Host-side lazy physical page allocator for the `1/C`-rate `CoarseDraftKvPool`.
struct CoarsePageTable {
    free_pages: Vec<i32>,
    /// Per session: logical coarse page (`g / 1024`) -> physical coarse page index.
    sess_pages: Vec<Vec<i32>>,
    /// Last committed verified token position per session (`-1` = unset).
    last_pos: Vec<i32>,
    host_pt: Vec<i32>,
    dirty: bool,
}

impl CoarsePageTable {
    fn new(sessions: usize, num_coarse_pages: usize) -> Self {
        let free_pages: Vec<i32> = (0..num_coarse_pages).rev().map(|p| p as i32).collect();
        Self {
            free_pages,
            sess_pages: vec![Vec::new(); sessions],
            last_pos: vec![-1; sessions],
            host_pt: vec![-1; sessions * GLOBAL_KPT],
            dirty: true,
        }
    }

    fn reset_session(&mut self, s: usize) {
        for phys in self.sess_pages[s].drain(..) {
            self.free_pages.push(phys);
        }
        let base = s * GLOBAL_KPT;
        self.host_pt[base..base + GLOBAL_KPT].fill(-1);
        self.last_pos[s] = -1;
        self.dirty = true;
    }

    fn ensure_chunk_page(&mut self, s: usize, g: usize) -> Result<(), CudaError> {
        let lp = g / GLOBAL_PAGE;
        if lp >= GLOBAL_KPT {
            return Err(CudaError::Bounds {
                what: "coarse page table",
                detail: format!("logical coarse page {lp} >= GLOBAL_KPT {GLOBAL_KPT}"),
            });
        }
        while self.sess_pages[s].len() <= lp {
            let phys = self.free_pages.pop().ok_or_else(|| CudaError::Bounds {
                what: "CoarseDraftKvPool",
                detail: format!("exhausted coarse KV pages for session {s} chunk {g}"),
            })?;
            let idx = self.sess_pages[s].len();
            self.sess_pages[s].push(phys);
            self.host_pt[s * GLOBAL_KPT + idx] = phys;
            self.dirty = true;
        }
        Ok(())
    }

    fn upload_if_dirty(&mut self, st: &Stream, dev_pt: &DevBuf<i32>) -> Result<(), CudaError> {
        if self.dirty {
            st.htod(dev_pt, &self.host_pt)?;
            self.dirty = false;
        }
        Ok(())
    }
}

struct State {
    kv: Vec<LayerKv>,
    /// `1/C`-rate coarse global page table `[sessions, GLOBAL_KPT]`.
    pt_coarse: DevBuf<i32>,
    // Commit scratch (up to COMMIT_CHUNK rows)
    ctx_h: DevBuf<Bf16>,
    ctx_norm: DevBuf<Bf16>,
    kv_tmp: DevBuf<Bf16>,
    // PHOTON commit & runtime buffers
    chunk_buf: DevBuf<Bf16>,     // [sessions, chunk_size, H]
    chunk_staging: DevBuf<Bf16>, // [sessions, chunk_size, H]
    pooled_tmp: DevBuf<Bf16>,    // [max_chunks_per_commit, H]
    z_proj_tmp: DevBuf<Bf16>,    // [max_chunks_per_commit, H]
    z_out_tmp: DevBuf<Bf16>,     // [max_chunks_per_commit, H]
    coarse_kv_tmp: DevBuf<Bf16>, // [max_chunks_per_commit, 2 * KVH * HD]
    coarse_pos_c: DevBuf<i32>,   // [max_chunks_per_commit]
    coarse_sess_c: DevBuf<i32>,  // [max_chunks_per_commit]
    z_last_sess: DevBuf<Bf16>,   // [sessions, H]
    coarse_pos_s: DevBuf<i32>,   // [sessions]
    z_parent: DevBuf<Bf16>,      // [sessions, H]
    conv_raw: DevBuf<Bf16>,      // [sessions * CONV_R, H]
    u_prefix: DevBuf<Bf16>,      // [sessions * CONV_R, H]
    conv_kv_tmp: DevBuf<Bf16>,   // [sessions * CONV_R, 2 * KVH * HD]
    k_conv: DevBuf<Bf16>,        // [sessions * CONV_R, KVH * HD]
    v_conv: DevBuf<Bf16>,        // [sessions * CONV_R, KVH * HD]
    loc_ml: DevBuf<f32>,         // [sessions * KVH * 32 * 2]
    loc_o: DevBuf<f32>,          // [sessions * KVH * 32 * HD]
    // Block scratch (sized for max batch `sessions`)
    x: DevBuf<Bf16>,
    h: DevBuf<Bf16>,
    h_c: DevBuf<Bf16>,
    sub: DevBuf<Bf16>,
    dyn_buf: DevBuf<Bf16>,
    qkv: DevBuf<Bf16>,
    q_blk: DevBuf<Bf16>,
    k_blk: DevBuf<Bf16>,
    v_blk: DevBuf<Bf16>,
    part_ml: DevBuf<f32>,
    part_o: DevBuf<f32>,
    attn_out: DevBuf<Bf16>,
    gate_up: DevBuf<Bf16>,
    mlp_act: DevBuf<Bf16>,
    pred_h: DevBuf<Bf16>,
    pred_h_f16: DevBuf<F16>,
    logits: DevBuf<f32>,
    hp: DevBuf<f32>,
    chunk_max: DevBuf<f32>,
    chunk_z: DevBuf<f32>,
    cand_count: DevBuf<i32>,
    s1_vals: DevBuf<f32>,
    s1_ids: DevBuf<i32>,
    unary: DevBuf<f32>,
    cand_ids: DevBuf<i32>,
    row_z: DevBuf<f32>,
    // Session state + outputs
    anchor: DevBuf<i32>,
    pos: DevBuf<i32>,
    sel: DevBuf<i32>,
    samp_temp: DevBuf<f32>,
    samp_top_p: DevBuf<f32>,
    samp_seed: DevBuf<u64>,
    drafts: DevBuf<i32>,
    prop_ids: DevBuf<i32>,
    prop_w: DevBuf<u32>,
    conf: DevBuf<f32>,
}

fn shape(n: usize, k: usize, output: Dtype, class: PlanClass) -> GemmShape {
    GemmShape {
        n: u32::try_from(n).expect("gemm n fits u32"),
        k: u32::try_from(k).expect("gemm k fits u32"),
        ldw: u32::try_from(k).expect("gemm k fits u32"),
        input: Dtype::Bf16,
        output,
        class,
    }
}

fn photon_shapes() -> Vec<(GemmShape, u32)> {
    vec![
        (shape(H, 4 * H, Dtype::Bf16, PlanClass::Decode), 8),
        (shape(H, 4 * H, Dtype::Bf16, PlanClass::Mixed), 1024),
        (shape(2 * KVH * HD, H, Dtype::Bf16, PlanClass::Decode), 8),
        (shape(2 * KVH * HD, H, Dtype::Bf16, PlanClass::Mixed), 1024),
        (shape(CONV_PROJ_N, H, Dtype::Bf16, PlanClass::Decode), 32),
        (shape((NH + 2 * KVH) * HD, H, Dtype::Bf16, PlanClass::Decode), 32),
        (shape(H, NH * HD, Dtype::Bf16, PlanClass::Decode), 32),
        (shape(2 * INTER, H, Dtype::Bf16, PlanClass::Decode), 32),
        (shape(H, INTER, Dtype::Bf16, PlanClass::Decode), 32),
        (shape(HEAD_N, H, Dtype::F32, PlanClass::Decode), 28),
        (shape(SEL_RANK, H, Dtype::F32, PlanClass::Decode), 28),
        // ChunkPooler proj (H -> H) & ContextConverter expand (H -> 4*H)
        (shape(H, H, Dtype::Bf16, PlanClass::Decode), 16),
        (shape(H, H, Dtype::Bf16, PlanClass::Mixed), 128),
        (shape(CONV_R * H, H, Dtype::Bf16, PlanClass::Decode), 8),
    ]
}

fn layer_kinds(cfg: &PhotonConfig) -> Vec<LayerAttnKind> {
    (0..NLAYERS)
        .map(|li| {
            if cfg.is_photon_layer(li) {
                LayerAttnKind::CoarsePlusLocal
            } else {
                LayerAttnKind::Swa
            }
        })
        .collect()
}

fn part_slots_for(sessions: usize) -> usize {
    (sessions * ATTN_SPLITS).max(GLOBAL_ATTN_SPLITS).max(sessions * 8)
}

fn splits_for(k: usize) -> usize {
    (256 / (k * KVH)).clamp(4, ATTN_SPLITS)
}

fn global_splits_for(k: usize, sm_count: usize, part_slots: usize) -> usize {
    let max_ctas = (GLOBAL_ATTN_SPLITS / 2).min(part_slots / (2 * k.max(1))).max(4);
    let ctas = ((4 * sm_count.max(1)) / (k.max(1) * KVH)).clamp(4, max_ctas);
    ctas * 2
}

#[expect(clippy::too_many_arguments, reason = "arena sizing calculation")]
fn arena_bytes(
    sessions: usize,
    num_coarse_pages: usize,
    max_coarse_chunks: usize,
    max_chunks_per_commit: usize,
    kinds: &[LayerAttnKind],
    cfg: &PhotonConfig,
    shared_target: bool,
    use_i8_head: bool,
) -> usize {
    let nlayers = kinds.len();
    let w_layers = nlayers
        * ((2 * H
            + 4 * H
            + CONV_PROJ_N * H
            + 4 * H
            + CONV_PROJ_N * H
            + (NH + 2 * KVH) * HD * H
            + H * NH * HD
            + 2 * HD
            + 2 * INTER * H
            + H * INTER)
            * 2);
    let w_photon = (4 * H + H * H + CONV_R * H * H + CONV_R * H) * 2 + cfg.chunk_size * 4;
    let cos_sin_bytes = (COS_SIN_POS * HD * 2 + max_coarse_chunks * HD) * 2;
    let w_other = (H * 4 * H + 2 * H + SEL_RANK * H + 2 * VOCAB_PAD * SEL_RANK + 2 * H) * 2 + cos_sin_bytes;
    let w_target = if shared_target { 0 } else { 2 * VOCAB_PAD * H * 2 };
    let w_head_i8 = if use_i8_head { HEAD_N * H * 2 + HEAD_N * 4 } else { 0 };
    let mut kv_bytes = 0usize;
    for kind in kinds {
        match kind {
            LayerAttnKind::Swa => {
                kv_bytes += 2 * sessions * KVH * RING * HD * 2;
            }
            LayerAttnKind::CoarsePlusLocal => {
                kv_bytes += 2 * sessions * KVH * LOC_WIN * HD * 2;
                kv_bytes += 2 * num_coarse_pages * KVH * GLOBAL_PAGE * HD;
                kv_bytes += 2 * num_coarse_pages * KVH * GLOBAL_PAGE * 4;
            }
        }
    }
    let pt_bytes = sessions * GLOBAL_KPT * 4;
    let commit_s = COMMIT_CHUNK * (2 * H + 2 * KVH * HD) * 2;
    let photon_s = (2 * sessions * cfg.chunk_size * H
        + max_chunks_per_commit * (3 * H + 2 * KVH * HD)
        + sessions * (2 * H + CONV_R * (2 * H + 4 * KVH * HD)))
        * 2
        + (max_chunks_per_commit * 2 + sessions) * 4
        + sessions * KVH * 32 * (2 + HD) * 4;
    let rows = sessions * BLK;
    let drows = sessions * DRAFTS;
    let part_slots = part_slots_for(sessions);
    let blk_s = rows * (4 * H + CONV_PROJ_N + (NH + 2 * KVH) * HD + (NH + 2 * KVH) * HD + NH * HD + 3 * INTER) * 2
        + part_slots * KVH * 32 * (2 + HD) * 4
        + drows * H * 4
        + drows * (HEAD_N + SEL_RANK + TOPK_CHUNKS + 1 + 2 * TOPK_CHUNKS * TOP_K + 2 * TOP_K) * 4
        + sessions * (3 + DRAFTS + DRAFTS * TOP_K * 2 + DRAFTS) * 4;
    w_layers
        + w_photon
        + w_other
        + w_target
        + w_head_i8
        + kv_bytes
        + pt_bytes
        + commit_s
        + photon_s
        + blk_s
        + (64 << 20)
}

fn load_bf16(arena: &mut Arena, st: &Stream, ck: &Checkpoint, name: &str, elems: usize) -> Res<DevBuf<Bf16>> {
    let bytes = rt(pm::tensor_as_bf16_bytes(ck, name, elems))?;
    let buf = rt(arena.take::<Bf16>(elems, "photon weight bf16"))?;
    rt(st.htod_bytes(&buf, &bytes))?;
    Ok(buf)
}

fn load_f32(arena: &mut Arena, st: &Stream, ck: &Checkpoint, name: &str, elems: usize) -> Res<DevBuf<f32>> {
    let vals = rt(pm::tensor_as_f32(ck, name, elems))?;
    let buf = rt(arena.take::<f32>(elems, "photon weight f32"))?;
    rt(st.htod(&buf, &vals))?;
    Ok(buf)
}

fn load_layer(arena: &mut Arena, st: &Stream, ck: &Checkpoint, prefix: &str) -> Res<LayerW> {
    let in_norm = load_bf16(arena, st, ck, &format!("{prefix}input_layernorm_weight"), H)?;
    let post_norm = load_bf16(arena, st, ck, &format!("{prefix}post_attention_layernorm_weight"), H)?;
    let attn_conv_base = load_bf16(arena, st, ck, &format!("{prefix}attn_conv_base"), 4 * H)?;
    let attn_conv_proj = load_bf16(
        arena,
        st,
        ck,
        &format!("{prefix}attn_conv_proj.weight"),
        CONV_PROJ_N * H,
    )?;
    let mlp_conv_base = load_bf16(arena, st, ck, &format!("{prefix}mlp_conv_base"), 4 * H)?;
    let mlp_conv_proj = load_bf16(arena, st, ck, &format!("{prefix}mlp_conv_proj.weight"), CONV_PROJ_N * H)?;

    let mut qkv_bytes = Vec::with_capacity((NH + 2 * KVH) * HD * H * 2);
    qkv_bytes.extend_from_slice(&rt(pm::tensor_as_bf16_bytes(
        ck,
        &format!("{prefix}q_proj.weight"),
        NH * HD * H,
    ))?);
    qkv_bytes.extend_from_slice(&rt(pm::tensor_as_bf16_bytes(
        ck,
        &format!("{prefix}k_proj.weight"),
        KVH * HD * H,
    ))?);
    qkv_bytes.extend_from_slice(&rt(pm::tensor_as_bf16_bytes(
        ck,
        &format!("{prefix}v_proj.weight"),
        KVH * HD * H,
    ))?);
    let qkv_proj = rt(arena.take::<Bf16>((NH + 2 * KVH) * HD * H, "photon qkv_proj"))?;
    rt(st.htod_bytes(&qkv_proj, &qkv_bytes))?;

    let o_proj = load_bf16(arena, st, ck, &format!("{prefix}o_proj.weight"), H * NH * HD)?;
    let q_norm = load_bf16(arena, st, ck, &format!("{prefix}q_norm_weight"), HD)?;
    let k_norm = load_bf16(arena, st, ck, &format!("{prefix}k_norm_weight"), HD)?;

    let mut gu_bytes = Vec::with_capacity(2 * INTER * H * 2);
    gu_bytes.extend_from_slice(&rt(pm::tensor_as_bf16_bytes(
        ck,
        &format!("{prefix}gate_proj.weight"),
        INTER * H,
    ))?);
    gu_bytes.extend_from_slice(&rt(pm::tensor_as_bf16_bytes(
        ck,
        &format!("{prefix}up_proj.weight"),
        INTER * H,
    ))?);
    let gate_up_proj = rt(arena.take::<Bf16>(2 * INTER * H, "photon gate_up_proj"))?;
    rt(st.htod_bytes(&gate_up_proj, &gu_bytes))?;

    let down_proj = load_bf16(arena, st, ck, &format!("{prefix}down_proj.weight"), H * INTER)?;
    Ok(LayerW {
        in_norm,
        post_norm,
        attn_conv_base,
        attn_conv_proj,
        mlp_conv_base,
        mlp_conv_proj,
        qkv_proj,
        o_proj,
        q_norm,
        k_norm,
        gate_up_proj,
        down_proj,
    })
}

/// Native Rust + `sm_80` CUDA speculative drafter for Target-Anchored PHOTON DFlash2 (`C = 8` / `C = 16`).
pub struct RustPhoton {
    graphs: Vec<Option<Graph>>,
    graph_bytes: Rc<Cell<usize>>,
    lt: RefCell<LtGemm>,
    cfg: PhotonConfig,
    w: Weights,
    s: State,
    sessions: usize,
    max_ctx: usize,
    max_coarse_chunks: usize,
    max_chunks_per_commit: usize,
    num_coarse_pages: usize,
    sm_count: usize,
    part_slots: usize,
    coarse_pt: RefCell<CoarsePageTable>,
    host_pos_tmp: RefCell<Vec<i32>>,
    host_sess_tmp: RefCell<Vec<i32>>,
    last_sel: Vec<i32>,
    last_eff_temps: Vec<u32>,
    last_eff_top_ps: Vec<u32>,
    last_seeds: Vec<u64>,
    drafts_api: ApiBuf,
    conf_api: Option<ApiBuf>,
    prop_api: Option<ProposalBufs>,
    use_top_p: bool,
    draft_temp_scale: f32,
    draft_top_p: Option<f32>,
    conf_mode: i32,
    bufs: Rc<RefCell<DevBufs>>,
    k: Kernels,
    _arena: Arena,
    st: Rc<Stream>,
    ctx: Rc<Context>,
}

impl std::fmt::Debug for RustPhoton {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RustPhoton")
            .field("chunk_size", &self.cfg.chunk_size)
            .field("sessions", &self.sessions)
            .field("max_ctx", &self.max_ctx)
            .finish_non_exhaustive()
    }
}

impl RustPhoton {
    /// Standalone constructor (loads target `embed`, `embed_norm`, `unembed` from `config.model_dir`).
    ///
    /// # Errors
    ///
    /// [`RuntimeError`] on invalid configuration, missing checkpoint, or CUDA failure.
    pub fn new(config: &DraftConfig, cfg: PhotonConfig) -> Res<Self> {
        let ctx = Rc::new(rt(Context::new(0))?);
        let st = Rc::new(rt(ctx.new_stream())?);
        Self::on(
            ctx,
            st,
            Rc::new(RefCell::new(DevBufs::default())),
            Rc::new(Cell::new(0)),
            config,
            cfg,
            None,
            None,
        )
    }

    /// Creates a `RustPhoton` drafter sharing an engine's context, stream, buffer registry, and optional
    /// target embeddings/page pool.
    ///
    /// # Errors
    ///
    /// [`RuntimeError`] on invalid configuration, missing checkpoint, or CUDA failure.
    #[expect(clippy::too_many_arguments, reason = "engine-shared constructor")]
    pub(crate) fn on(
        ctx: Rc<Context>,
        st: Rc<Stream>,
        bufs: Rc<RefCell<DevBufs>>,
        graph_bytes: Rc<Cell<usize>>,
        config: &DraftConfig,
        cfg: PhotonConfig,
        shared_target: Option<SharedTargetBufs>,
        shared_pages: Option<SharedGlobalPages>,
    ) -> Res<Self> {
        let dflash_dir = config
            .dflash2_dir
            .as_deref()
            .ok_or_else(|| RuntimeError::request("RustPhoton requires DraftConfig::dflash2_dir"))?;
        let sessions = config.sessions as usize;
        let max_ctx = config.max_ctx as usize;
        if sessions == 0 || max_ctx == 0 {
            return Err(RuntimeError::request("photon: sessions and max_ctx must be > 0"));
        }
        if max_ctx + BLK > COS_SIN_POS {
            return Err(RuntimeError::request(format!(
                "photon: max_ctx {max_ctx} + {BLK} exceeds RoPE table {COS_SIN_POS}"
            )));
        }
        let kinds = layer_kinds(&cfg);
        let chunk_size = cfg.chunk_size;
        let max_coarse_chunks = max_ctx.div_ceil(chunk_size).max(1);
        let max_chunks_per_commit = COMMIT_CHUNK.div_ceil(chunk_size).max(sessions);
        let coarse_pages_per_sess = cfg.coarse_pages_per_session(max_ctx);
        let max_sess_bound = sessions * coarse_pages_per_sess;
        let num_coarse_pages = match &shared_pages {
            Some(sp) => (sp.num_pages.div_ceil(chunk_size) + sessions)
                .min(max_sess_bound)
                .max(sessions),
            None => max_sess_bound,
        };

        let k = rt(Kernels::load(&ctx))?;
        rt(k.function(KernelId::Df2SwaAttnSplitKernel)
            .set_max_dynamic_smem(ATTN_SMEM as u32))?;
        rt(k.function(KernelId::Df2GlobalAttnE4m3SplitKernel)
            .set_max_dynamic_smem(GLOBAL_ATTN_SMEM as u32))?;
        for (id, mt) in head_gemm_ids() {
            rt(k.function(id).set_max_dynamic_smem(head_gemm_smem(mt) as u32))?;
        }

        let is_shared = shared_target.is_some();
        let use_i8_head = !std::env::var("INK_DF2_BF16_HEAD").is_ok_and(|v| v != "0");
        let total = arena_bytes(
            sessions,
            num_coarse_pages,
            max_coarse_chunks,
            max_chunks_per_commit,
            &kinds,
            &cfg,
            is_shared,
            use_i8_head,
        );
        let mut arena = rt(Arena::new(&ctx, &st, total))?;

        let ck = rt(DFlash2Checkpoints::open(dflash_dir, Some(config.model_dir.as_path())))?;
        let df = &ck.dflash;
        let tgt = ck.target.as_ref().expect("target checkpoint opened");

        let fc = load_bf16(&mut arena, &st, df, "fc.weight", H * 4 * H)?;
        let hidden_norm = load_bf16(&mut arena, &st, df, "hidden_norm_weight", H)?;
        let norm = load_bf16(&mut arena, &st, df, "norm_weight", H)?;
        let sel_proj = load_bf16(&mut arena, &st, df, "sel_hidden_proj.weight", SEL_RANK * H)?;
        let pred_cb = load_bf16(&mut arena, &st, df, "sel_pred_cb", VOCAB_PAD * SEL_RANK)?;
        let succ_cb = load_bf16(&mut arena, &st, df, "sel_succ_cb", VOCAB_PAD * SEL_RANK)?;

        let mut layers = Vec::with_capacity(NLAYERS);
        for i in 0..NLAYERS {
            layers.push(load_layer(&mut arena, &st, df, &format!("layers.{i}."))?);
        }

        let photon = PhotonW {
            pool_norm_in_w: load_bf16(&mut arena, &st, df, "photon.chunk_pooler.norm_in_w", H)?,
            pool_q: load_bf16(&mut arena, &st, df, "photon.chunk_pooler.pool_q", H)?,
            pool_pos_bias: load_f32(&mut arena, &st, df, "photon.chunk_pooler.pos_bias", chunk_size)?,
            pool_proj: load_bf16(&mut arena, &st, df, "photon.chunk_pooler.proj.weight", H * H)?,
            pool_norm_out_w: load_bf16(&mut arena, &st, df, "photon.chunk_pooler.norm_out_w", H)?,
            z_start: load_bf16(&mut arena, &st, df, "photon.context_converter.z_start", H)?,
            conv_expand: load_bf16(
                &mut arena,
                &st,
                df,
                "photon.context_converter.expand.weight",
                CONV_R * H * H,
            )?,
            conv_slot_norm: load_bf16(&mut arena, &st, df, "photon.context_converter.slot_norm_w", CONV_R * H)?,
        };

        // Target embeddings + LM head (shared with engine when available)
        let embed_norm = rt(arena.take::<Bf16>(H, "photon embed_norm"))?;
        rt(st.htod_bytes(&embed_norm, rt(m::bf16_bytes(tgt, "model.llm.embed_norm.weight", H))?))?;
        let (embed, head) = match shared_target {
            Some(sh) => {
                let head = rt(sh.unembed.slice(0..HEAD_N * H))?;
                (sh.embed, head)
            }
            None => {
                let e = rt(arena.take::<Bf16>(VOCAB_PAD * H, "photon embed"))?;
                rt(st.htod_bytes(&e, rt(m::bf16_bytes(tgt, "model.llm.embed.weight", VOCAB_PAD * H))?))?;
                let h = rt(arena.take::<Bf16>(HEAD_N * H, "photon head"))?;
                let unembed_all = rt(m::bf16_bytes(tgt, "model.llm.unembed.weight", VOCAB_PAD * H))?;
                rt(st.htod_bytes(&h, &unembed_all[..HEAD_N * H * 2]))?;
                (e, h)
            }
        };

        let dev = Dev { k: &k, st: &st };
        let pdev = PhotonDev { k: &k, st: &st };

        let head_i8 = if use_i8_head {
            let head_q8f = rt(arena.take::<i8>(HEAD_N * H, "photon head_q8f"))?;
            let head_scale = rt(arena.take::<f32>(HEAD_N, "photon head_scale"))?;
            let mut tmp = rt(Arena::new(&ctx, &st, HEAD_N * H + HEAD_N * 4 + (8 << 20)))?;
            let q_tmp = rt(tmp.take::<i8>(HEAD_N * H, "photon q_tmp"))?;
            let enorm_tmp = rt(tmp.take::<f32>(HEAD_N, "photon enorm_tmp"))?;
            rt(dev.quant_rows_i8(&head, &q_tmp, &head_scale, &enorm_tmp, HEAD_N, H))?;
            rt(dev.permute_frag_i8(&q_tmp, &head_q8f, HEAD_N, H))?;
            rt(st.synchronize())?;
            Some((head_q8f, head_scale))
        } else {
            None
        };

        let mask_emb = rt(arena.take::<Bf16>(H, "photon mask_emb"))?;
        let cos_sin = rt(arena.take::<Bf16>(COS_SIN_POS * HD, "photon cos_sin"))?;
        let cos_sin_global = rt(arena.take::<Bf16>(COS_SIN_POS * HD, "photon cos_sin_global"))?;
        let cos_sin_coarse = rt(arena.take::<Bf16>(max_coarse_chunks * HD, "photon cos_sin_coarse"))?;

        // Per-layer KV allocations
        let mut kv = Vec::with_capacity(NLAYERS);
        for kind in &kinds {
            match kind {
                LayerAttnKind::Swa => {
                    let k_ring = rt(arena.take::<Bf16>(sessions * KVH * RING * HD, "photon swa k_ring"))?;
                    let v_ring = rt(arena.take::<Bf16>(sessions * KVH * RING * HD, "photon swa v_ring"))?;
                    rt(st.memset_zero(&k_ring))?;
                    rt(st.memset_zero(&v_ring))?;
                    kv.push(LayerKv::Swa { k_ring, v_ring });
                }
                LayerAttnKind::CoarsePlusLocal => {
                    let k_loc = rt(arena.take::<Bf16>(sessions * KVH * LOC_WIN * HD, "photon k_loc"))?;
                    let v_loc = rt(arena.take::<Bf16>(sessions * KVH * LOC_WIN * HD, "photon v_loc"))?;
                    let k_coarse = rt(arena.take::<u8>(num_coarse_pages * KVH * GLOBAL_PAGE * HD, "photon k_coarse"))?;
                    let v_coarse = rt(arena.take::<u8>(num_coarse_pages * KVH * GLOBAL_PAGE * HD, "photon v_coarse"))?;
                    let ks_coarse = rt(arena.take::<f32>(num_coarse_pages * KVH * GLOBAL_PAGE, "photon ks_coarse"))?;
                    let vs_coarse = rt(arena.take::<f32>(num_coarse_pages * KVH * GLOBAL_PAGE, "photon vs_coarse"))?;
                    rt(st.memset_zero(&k_loc))?;
                    rt(st.memset_zero(&v_loc))?;
                    rt(st.memset_zero(&k_coarse))?;
                    rt(st.memset_zero(&v_coarse))?;
                    rt(st.memset_zero(&ks_coarse))?;
                    rt(st.memset_zero(&vs_coarse))?;
                    kv.push(LayerKv::CoarsePlusLocal {
                        k_loc,
                        v_loc,
                        k_coarse,
                        v_coarse,
                        ks_coarse,
                        vs_coarse,
                    });
                }
            }
        }

        let pt_coarse = rt(arena.take::<i32>(sessions * GLOBAL_KPT, "photon pt_coarse"))?;
        let mut coarse_pt = CoarsePageTable::new(sessions, num_coarse_pages);
        rt(coarse_pt.upload_if_dirty(&st, &pt_coarse))?;

        let rows = sessions * BLK;
        let drows = sessions * DRAFTS;
        let part_slots = part_slots_for(sessions);

        let s = State {
            kv,
            pt_coarse,
            ctx_h: rt(arena.take::<Bf16>(COMMIT_CHUNK * H, "photon ctx_h"))?,
            ctx_norm: rt(arena.take::<Bf16>(COMMIT_CHUNK * H, "photon ctx_norm"))?,
            kv_tmp: rt(arena.take::<Bf16>(COMMIT_CHUNK * 2 * KVH * HD, "photon kv_tmp"))?,
            chunk_buf: rt(arena.take::<Bf16>(sessions * chunk_size * H, "photon chunk_buf"))?,
            chunk_staging: rt(arena.take::<Bf16>(sessions * chunk_size * H, "photon chunk_staging"))?,
            pooled_tmp: rt(arena.take::<Bf16>(max_chunks_per_commit * H, "photon pooled_tmp"))?,
            z_proj_tmp: rt(arena.take::<Bf16>(max_chunks_per_commit * H, "photon z_proj_tmp"))?,
            z_out_tmp: rt(arena.take::<Bf16>(max_chunks_per_commit * H, "photon z_out_tmp"))?,
            coarse_kv_tmp: rt(arena.take::<Bf16>(max_chunks_per_commit * 2 * KVH * HD, "photon coarse_kv_tmp"))?,
            coarse_pos_c: rt(arena.take::<i32>(max_chunks_per_commit, "photon coarse_pos_c"))?,
            coarse_sess_c: rt(arena.take::<i32>(max_chunks_per_commit, "photon coarse_sess_c"))?,
            z_last_sess: rt(arena.take::<Bf16>(sessions * H, "photon z_last_sess"))?,
            coarse_pos_s: rt(arena.take::<i32>(sessions, "photon coarse_pos_s"))?,
            z_parent: rt(arena.take::<Bf16>(sessions * H, "photon z_parent"))?,
            conv_raw: rt(arena.take::<Bf16>(sessions * CONV_R * H, "photon conv_raw"))?,
            u_prefix: rt(arena.take::<Bf16>(sessions * CONV_R * H, "photon u_prefix"))?,
            conv_kv_tmp: rt(arena.take::<Bf16>(sessions * CONV_R * 2 * KVH * HD, "photon conv_kv_tmp"))?,
            k_conv: rt(arena.take::<Bf16>(sessions * CONV_R * KVH * HD, "photon k_conv"))?,
            v_conv: rt(arena.take::<Bf16>(sessions * CONV_R * KVH * HD, "photon v_conv"))?,
            loc_ml: rt(arena.take::<f32>(sessions * KVH * 32 * 2, "photon loc_ml"))?,
            loc_o: rt(arena.take::<f32>(sessions * KVH * 32 * HD, "photon loc_o"))?,
            x: rt(arena.take::<Bf16>(rows * H, "photon x"))?,
            h: rt(arena.take::<Bf16>(rows * H, "photon h"))?,
            h_c: rt(arena.take::<Bf16>(rows * H, "photon h_c"))?,
            sub: rt(arena.take::<Bf16>(rows * H, "photon sub"))?,
            dyn_buf: rt(arena.take::<Bf16>(rows * CONV_PROJ_N, "photon dyn_buf"))?,
            qkv: rt(arena.take::<Bf16>(rows * (NH + 2 * KVH) * HD, "photon qkv"))?,
            q_blk: rt(arena.take::<Bf16>(rows * NH * HD, "photon q_blk"))?,
            k_blk: rt(arena.take::<Bf16>(rows * KVH * HD, "photon k_blk"))?,
            v_blk: rt(arena.take::<Bf16>(rows * KVH * HD, "photon v_blk"))?,
            part_ml: rt(arena.take::<f32>(part_slots * KVH * 32 * 2, "photon part_ml"))?,
            part_o: rt(arena.take::<f32>(part_slots * KVH * 32 * HD, "photon part_o"))?,
            attn_out: rt(arena.take::<Bf16>(rows * NH * HD, "photon attn_out"))?,
            gate_up: rt(arena.take::<Bf16>(rows * 2 * INTER, "photon gate_up"))?,
            mlp_act: rt(arena.take::<Bf16>(rows * INTER, "photon mlp_act"))?,
            pred_h: rt(arena.take::<Bf16>(drows * H, "photon pred_h"))?,
            pred_h_f16: rt(arena.take::<F16>(drows * H, "photon pred_h_f16"))?,
            logits: rt(arena.take::<f32>(drows * HEAD_N, "photon logits"))?,
            hp: rt(arena.take::<f32>(drows * SEL_RANK, "photon hp"))?,
            chunk_max: rt(arena.take::<f32>(drows * TOPK_CHUNKS, "photon chunk_max"))?,
            chunk_z: rt(arena.take::<f32>(drows * TOPK_CHUNKS, "photon chunk_z"))?,
            cand_count: rt(arena.take::<i32>(drows, "photon cand_count"))?,
            s1_vals: rt(arena.take::<f32>(drows * TOPK_CHUNKS * TOP_K, "photon s1_vals"))?,
            s1_ids: rt(arena.take::<i32>(drows * TOPK_CHUNKS * TOP_K, "photon s1_ids"))?,
            unary: rt(arena.take::<f32>(drows * TOP_K, "photon unary"))?,
            cand_ids: rt(arena.take::<i32>(drows * TOP_K, "photon cand_ids"))?,
            row_z: rt(arena.take::<f32>(drows, "photon row_z"))?,
            anchor: rt(arena.take::<i32>(sessions, "photon anchor"))?,
            pos: rt(arena.take::<i32>(sessions, "photon pos"))?,
            sel: rt(arena.take::<i32>(sessions, "photon sel"))?,
            samp_temp: rt(arena.take::<f32>(sessions, "photon samp_temp"))?,
            samp_top_p: rt(arena.take::<f32>(sessions, "photon samp_top_p"))?,
            samp_seed: rt(arena.take::<u64>(sessions, "photon samp_seed"))?,
            drafts: rt(arena.take::<i32>(sessions * DRAFTS, "photon drafts"))?,
            prop_ids: rt(arena.take::<i32>(sessions * DRAFTS * TOP_K, "photon prop_ids"))?,
            prop_w: rt(arena.take::<u32>(sessions * DRAFTS * TOP_K, "photon prop_w"))?,
            conf: rt(arena.take::<f32>(sessions * DRAFTS, "photon conf"))?,
        };

        rt(st.memset_zero(&s.anchor))?;
        rt(st.memset_zero(&s.pos))?;
        rt(st.memset_zero(&s.sel))?;
        rt(st.memset_zero(&s.samp_temp))?;
        rt(st.htod(&s.samp_top_p, &vec![1.0f32; sessions]))?;
        rt(st.memset_zero(&s.samp_seed))?;
        rt(st.memset_zero(&s.drafts))?;
        rt(st.memset_zero(&s.prop_ids))?;
        rt(st.memset_zero(&s.prop_w))?;
        rt(st.memset_zero(&s.conf))?;
        rt(st.memset_zero(&s.chunk_buf))?;
        rt(st.memset_zero(&s.z_last_sess))?;
        rt(st.memset_zero(&s.coarse_pos_s))?;

        // Precompute RoPE tables and normalized mask embedding
        rt(dev.rope_table(&cos_sin, COS_SIN_POS, cfg.rope_theta))?;
        rt(dev.rope_table(&cos_sin_global, COS_SIN_POS, cfg.global_rope_theta))?;
        rt(pdev.coarse_rope_table(&cos_sin_coarse, max_coarse_chunks, chunk_size, cfg.global_rope_theta))?;
        let mask_raw = rt(embed.slice(MASK_TOKEN_ID * H..(MASK_TOKEN_ID + 1) * H))?;
        rt(dev.rms_norm(&mask_raw, &embed_norm, &mask_emb, 1, false, BLK))?;
        rt(st.synchronize())?;

        // Select cuBLASLt algorithms for all PHOTON GEMM shapes
        let mut selector = rt(LtGemm::new(&st, AlgoPins::new(0)))?;
        let mut pins = AlgoPins::new(ctx.startup().cublaslt_version);
        for (sh, m_tune) in photon_shapes() {
            let sel_pin = rt(selector.select(sh, m_tune))?;
            rt(pins.insert(sh, sel_pin.pin))?;
        }
        let lt = rt(LtGemm::new(&st, pins))?;

        let drafts_api = bufs.borrow_mut().register(rt(s.drafts.cast::<u8>())?);
        let conf_api = if config.verify != VerifyWidth::Full {
            Some(bufs.borrow_mut().register(rt(s.conf.cast::<u8>())?))
        } else {
            None
        };
        let prop_ids_api = bufs.borrow_mut().register(rt(s.prop_ids.cast::<u8>())?);
        let prop_w_api = bufs.borrow_mut().register(rt(s.prop_w.cast::<u8>())?);
        let use_leviathan = std::env::var("INK_DF2_NO_LEVIATHAN").is_err_and(|_| true)
            || std::env::var("INK_DF2_NO_LEVIATHAN").is_ok_and(|v| v == "0");
        let use_top_p = std::env::var("INK_DF2_TOPP").is_ok_and(|v| v == "1");
        let draft_temp_scale = std::env::var("INK_DRAFT_TEMP")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|&v| v > 0.0 && v.is_finite())
            .unwrap_or(1.0);
        let draft_top_p = std::env::var("INK_DRAFT_TOPP")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|&v| v > 0.0 && v <= 1.0);
        let conf_mode = std::env::var("INK_DRAFT_CONF_MODE")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .filter(|&v| (0..=2).contains(&v))
            .unwrap_or(0);
        let prop_api = use_leviathan.then_some(ProposalBufs {
            drafts: drafts_api,
            ids: prop_ids_api,
            weights: prop_w_api,
        });

        let num_coarse_layers = cfg.photon_layers.len();
        let coarse_kv_gib = PhotonConfig::coarse_kv_bytes(num_coarse_pages, num_coarse_layers) as f64 / 1_073_741_824.0;
        eprintln!(
            "[photon] C={chunk_size} arena={:.2} GiB (sessions {sessions}, max_ctx {max_ctx}, coarse_pages={num_coarse_pages} [{coarse_kv_gib:.3} GiB], layers={:?}, shared_target={is_shared}, head={})",
            arena.plan().used() as f64 / 1_073_741_824.0,
            cfg.photon_layers,
            if use_i8_head { "int8" } else { "bf16" },
        );

        let w = Weights {
            fc,
            hidden_norm,
            norm,
            sel_proj,
            pred_cb,
            succ_cb,
            layers,
            photon,
            embed,
            embed_norm,
            head,
            head_i8,
            mask_emb,
            cos_sin,
            cos_sin_global,
            cos_sin_coarse,
        };
        let sm_count = usize::try_from(rt(ctx.device())?.sm_count).unwrap_or(74).max(1);
        Ok(Self {
            graphs: (0..sessions).map(|_| None).collect(),
            graph_bytes,
            lt: RefCell::new(lt),
            cfg,
            w,
            s,
            sessions,
            max_ctx,
            max_coarse_chunks,
            max_chunks_per_commit,
            num_coarse_pages,
            sm_count,
            part_slots,
            coarse_pt: RefCell::new(coarse_pt),
            host_pos_tmp: RefCell::new(Vec::with_capacity(COMMIT_CHUNK)),
            host_sess_tmp: RefCell::new(Vec::with_capacity(COMMIT_CHUNK)),
            last_sel: Vec::new(),
            last_eff_temps: Vec::new(),
            last_eff_top_ps: Vec::new(),
            last_seeds: Vec::new(),
            drafts_api,
            conf_api,
            prop_api,
            use_top_p,
            draft_temp_scale,
            draft_top_p,
            conf_mode,
            bufs,
            k,
            _arena: arena,
            st,
            ctx,
        })
    }

    fn dev(&self) -> Dev<'_> {
        Dev {
            k: &self.k,
            st: &self.st,
        }
    }

    fn pdev(&self) -> PhotonDev<'_> {
        PhotonDev {
            k: &self.k,
            st: &self.st,
        }
    }

    #[expect(clippy::too_many_arguments, reason = "GEMM shape and operands")]
    fn gemm_bf16(
        &self,
        n: usize,
        k: usize,
        class: PlanClass,
        x: &DevBuf<Bf16>,
        w: &DevBuf<Bf16>,
        out: &DevBuf<Bf16>,
        m: usize,
    ) -> Result<(), CudaError> {
        self.lt.borrow_mut().run(
            &self.st,
            shape(n, k, Dtype::Bf16, class),
            x,
            k as u32,
            w,
            out,
            n as u32,
            m as u32,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "GEMM shape and operands")]
    fn gemm_f32(
        &self,
        n: usize,
        k: usize,
        class: PlanClass,
        x: &DevBuf<Bf16>,
        w: &DevBuf<Bf16>,
        out: &DevBuf<f32>,
        m: usize,
    ) -> Result<(), CudaError> {
        self.lt.borrow_mut().run(
            &self.st,
            shape(n, k, Dtype::F32, class),
            x,
            k as u32,
            w,
            out,
            n as u32,
            m as u32,
        )
    }

    /// Pool `nc` completed `chunk_size`-token verified chunks (`chunks_src [nc, chunk_size, H]`) through
    /// `ChunkPooler`, update `z_last_sess[s]`, and write coarse E4M3 KV into every `CoarsePlusLocal` layer.
    fn pool_and_store_coarse_chunks(
        &self,
        chunks_src: &DevBuf<Bf16>,
        chunk_meta: &[(usize, usize)],
    ) -> Result<(), CudaError> {
        let nc = chunk_meta.len();
        if nc == 0 {
            return Ok(());
        }
        let pw = &self.w.photon;
        let dev = self.dev();
        let pdev = self.pdev();

        let mut cpos_host = Vec::with_capacity(nc);
        let mut csess_host = Vec::with_capacity(nc);
        {
            let mut cpt = self.coarse_pt.borrow_mut();
            for &(s_idx, g) in chunk_meta {
                cpt.ensure_chunk_page(s_idx, g)?;
                cpos_host.push(g as i32);
                csess_host.push(s_idx as i32);
            }
            cpt.upload_if_dirty(&self.st, &self.s.pt_coarse)?;
        }

        let pooled = self.s.pooled_tmp.slice(0..nc * H)?;
        let z_proj = self.s.z_proj_tmp.slice(0..nc * H)?;
        let z_out = self.s.z_out_tmp.slice(0..nc * H)?;
        let kv_c = self.s.coarse_kv_tmp.slice(0..nc * 2 * KVH * HD)?;
        let cpos_dev = self.s.coarse_pos_c.slice(0..nc)?;
        let csess_dev = self.s.coarse_sess_c.slice(0..nc)?;

        self.st.htod(&cpos_dev, &cpos_host)?;
        self.st.htod(&csess_dev, &csess_host)?;

        let cls = if nc <= 16 { PlanClass::Decode } else { PlanClass::Mixed };
        pdev.commit_coarse_chunk(
            chunks_src,
            &pw.pool_norm_in_w,
            &pw.pool_q,
            &pw.pool_pos_bias,
            &pooled,
            nc,
            self.cfg.chunk_size,
        )?;
        self.gemm_bf16(H, H, cls, &pooled, &pw.pool_proj, &z_proj, nc)?;
        dev.rms_norm(&z_proj, &pw.pool_norm_out_w, &z_out, nc, false, BLK)?;

        // Update `z_last_sess[s]` with the highest chunk g completed for each session in this batch
        let mut best_for_sess: Vec<Option<(usize, usize)>> = vec![None; self.sessions];
        for (i, &(s_idx, g)) in chunk_meta.iter().enumerate() {
            if best_for_sess[s_idx].is_none_or(|(prev_g, _)| g >= prev_g) {
                best_for_sess[s_idx] = Some((g, i));
            }
        }
        for (s_idx, entry) in best_for_sess.into_iter().enumerate() {
            if let Some((_, i)) = entry {
                let src_row = z_out.slice(i * H..(i + 1) * H)?;
                let dst_row = self.s.z_last_sess.slice(s_idx * H..(s_idx + 1) * H)?;
                self.st.dtod(&dst_row, &src_row)?;
            }
        }

        // Project and store E4M3 coarse KV for every CoarsePlusLocal layer
        let kv_off = NH * HD * H;
        let kv_elems = 2 * KVH * HD * H;
        for (li, ly) in self.w.layers.iter().enumerate() {
            if let LayerKv::CoarsePlusLocal {
                k_coarse,
                v_coarse,
                ks_coarse,
                vs_coarse,
                ..
            } = &self.s.kv[li]
            {
                let w_kv = ly.qkv_proj.slice(kv_off..kv_off + kv_elems)?;
                self.gemm_bf16(2 * KVH * HD, H, cls, &z_out, &w_kv, &kv_c, nc)?;
                dev.kv_norm_rope_store_global_e4m3(
                    &kv_c,
                    &ly.k_norm,
                    &self.w.cos_sin_coarse,
                    &cpos_dev,
                    &csess_dev,
                    &self.s.pt_coarse,
                    k_coarse,
                    v_coarse,
                    ks_coarse,
                    vs_coarse,
                    nc,
                    self.sessions,
                    self.max_coarse_chunks,
                    self.num_coarse_pages,
                )?;
            }
        }
        Ok(())
    }

    fn commit_photon_chunks(
        &self,
        cn: &DevBuf<Bf16>,
        p_dev: &DevBuf<i32>,
        q_dev: &DevBuf<i32>,
        rc: usize,
    ) -> Result<(), CudaError> {
        let mut h_pos = self.host_pos_tmp.borrow_mut();
        let mut h_sess = self.host_sess_tmp.borrow_mut();
        h_pos.resize(rc, 0);
        h_sess.resize(rc, 0);
        self.st.dtoh(&mut h_pos, p_dev)?;
        self.st.dtoh(&mut h_sess, q_dev)?;

        // Check for session resets (pos == 0 or pos < last_pos)
        {
            let mut cpt = self.coarse_pt.borrow_mut();
            for r in 0..rc {
                let s_idx = h_sess[r] as usize;
                let pos_r = h_pos[r];
                if pos_r == 0 || (cpt.last_pos[s_idx] >= 0 && pos_r < cpt.last_pos[s_idx]) {
                    cpt.reset_session(s_idx);
                }
                if pos_r > cpt.last_pos[s_idx] {
                    cpt.last_pos[s_idx] = pos_r;
                }
            }
        }

        let pdev = self.pdev();
        let c = self.cfg.chunk_size;
        let c_i32 = i32::try_from(c).expect("chunk_size fits i32");

        // Process rows sequentially, batching contiguous full C-token chunks directly from `cn` (prefill fast path)
        // and using `chunk_buf` for partial/cross-call chunks (decode & prefill tail).
        let mut i = 0usize;
        while i < rc {
            let p0 = h_pos[i];
            if (p0 % c_i32) == 0 && i + c <= rc {
                let mut contig_chunks: Vec<(usize, usize)> = Vec::new();
                let mut j = i;
                while j + c <= rc && contig_chunks.len() < self.max_chunks_per_commit {
                    let sj = h_sess[j];
                    let pj = h_pos[j];
                    if (pj % c_i32) != 0 {
                        break;
                    }
                    let mut ok = true;
                    for t in 1..c {
                        if h_sess[j + t] != sj || h_pos[j + t] != pj + t as i32 {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    contig_chunks.push((sj as usize, (pj / c_i32) as usize));
                    j += c;
                }
                if !contig_chunks.is_empty() {
                    let src_slice = cn.slice(i * H..j * H)?;
                    self.pool_and_store_coarse_chunks(&src_slice, &contig_chunks)?;
                    i = j;
                    continue;
                }
            }

            // General / decode path: accumulate maximal sub-run where no session completes two chunks
            let run_start = i;
            let mut completed: Vec<(usize, usize)> = Vec::new();
            let mut completed_sess = vec![false; self.sessions];
            while i < rc {
                let si = h_sess[i] as usize;
                let pi = h_pos[i];
                if completed_sess[si] {
                    break;
                }
                if i > run_start && (pi % c_i32) == 0 && i + c <= rc {
                    let mut aligned = true;
                    for t in 1..c {
                        if h_sess[i + t] != h_sess[i] || h_pos[i + t] != pi + t as i32 {
                            aligned = false;
                            break;
                        }
                    }
                    if aligned {
                        break;
                    }
                }
                if (pi % c_i32) == (c_i32 - 1) {
                    completed.push((si, (pi / c_i32) as usize));
                    completed_sess[si] = true;
                }
                i += 1;
            }
            let run_len = i - run_start;
            let cn_sub = cn.slice(run_start * H..i * H)?;
            let p_sub = p_dev.slice(run_start..i)?;
            let q_sub = q_dev.slice(run_start..i)?;
            pdev.scatter_chunk_ctx(&cn_sub, &p_sub, &q_sub, &self.s.chunk_buf, run_len, self.sessions, c)?;

            if !completed.is_empty() {
                for (ci, &(si, _)) in completed.iter().enumerate() {
                    let src = self.s.chunk_buf.slice(si * c * H..(si + 1) * c * H)?;
                    let dst = self.s.chunk_staging.slice(ci * c * H..(ci + 1) * c * H)?;
                    self.st.dtod(&dst, &src)?;
                }
                let staged = self.s.chunk_staging.slice(0..completed.len() * c * H)?;
                self.pool_and_store_coarse_chunks(&staged, &completed)?;
            }
        }
        Ok(())
    }

    fn commit_impl(
        &self,
        feats: &DevBuf<Bf16>,
        pos: &DevBuf<i32>,
        sess: &DevBuf<i32>,
        rows: usize,
    ) -> Result<(), CudaError> {
        let dev = self.dev();
        let pdev = self.pdev();
        let (w, s) = (&self.w, &self.s);
        let kv_off = NH * HD * H;
        let kv_elems = 2 * KVH * HD * H;

        for r0 in (0..rows).step_by(COMMIT_CHUNK) {
            let rc = COMMIT_CHUNK.min(rows - r0);
            let cls = if rc <= 64 { PlanClass::Decode } else { PlanClass::Mixed };
            let f = feats.slice(r0 * 4 * H..(r0 + rc) * 4 * H)?;
            let p = pos.slice(r0..r0 + rc)?;
            let q = sess.slice(r0..r0 + rc)?;
            let ch = s.ctx_h.slice(0..rc * H)?;
            let cn = s.ctx_norm.slice(0..rc * H)?;
            let kv = s.kv_tmp.slice(0..rc * 2 * KVH * HD)?;

            self.gemm_bf16(H, 4 * H, cls, &f, &w.fc, &ch, rc)?;
            dev.rms_norm(&ch, &w.hidden_norm, &cn, rc, false, BLK)?;

            for (li, ly) in w.layers.iter().enumerate() {
                let w_kv = ly.qkv_proj.slice(kv_off..kv_off + kv_elems)?;
                self.gemm_bf16(2 * KVH * HD, H, cls, &cn, &w_kv, &kv, rc)?;
                match &s.kv[li] {
                    LayerKv::Swa { k_ring, v_ring } => {
                        dev.kv_norm_rope_store(&kv, &ly.k_norm, &w.cos_sin, &p, &q, k_ring, v_ring, rc, self.sessions)?;
                    }
                    LayerKv::CoarsePlusLocal { k_loc, v_loc, .. } => {
                        pdev.store_local_chunk_kv(
                            &kv,
                            &ly.k_norm,
                            &w.cos_sin_global,
                            &p,
                            &q,
                            k_loc,
                            v_loc,
                            rc,
                            self.sessions,
                        )?;
                    }
                }
            }

            self.commit_photon_chunks(&cn, &p, &q, rc)?;
        }
        Ok(())
    }

    fn run_layer_attention(&self, li: usize, k: usize) -> Result<(), CudaError> {
        let dev = self.dev();
        let pdev = self.pdev();
        let (w, s) = (&self.w, &self.s);
        let ly = &w.layers[li];
        let rows = k * BLK;

        let cos_sin = match &s.kv[li] {
            LayerKv::Swa { .. } => &w.cos_sin,
            LayerKv::CoarsePlusLocal { .. } => &w.cos_sin_global,
        };

        self.gemm_bf16(
            (NH + 2 * KVH) * HD,
            H,
            PlanClass::Decode,
            &s.h_c,
            &ly.qkv_proj,
            &s.qkv,
            rows,
        )?;
        dev.qkv_norm_rope_blk(
            &s.qkv, &ly.q_norm, &ly.k_norm, cos_sin, &s.pos, &s.sel, &s.q_blk, &s.k_blk, &s.v_blk, k, BLK,
        )?;

        match &s.kv[li] {
            LayerKv::Swa { k_ring, v_ring } => {
                let splits = splits_for(k);
                dev.swa_attn(
                    &s.q_blk,
                    &s.k_blk,
                    &s.v_blk,
                    k_ring,
                    v_ring,
                    &s.pos,
                    &s.sel,
                    &s.part_ml,
                    &s.part_o,
                    &s.attn_out,
                    k,
                    self.sessions,
                    splits,
                    BLK,
                )?;
            }
            LayerKv::CoarsePlusLocal {
                k_loc,
                v_loc,
                k_coarse,
                v_coarse,
                ks_coarse,
                vs_coarse,
            } => {
                let kv_off = NH * HD * H;
                let kv_elems = 2 * KVH * HD * H;
                let w_kv = ly.qkv_proj.slice(kv_off..kv_off + kv_elems)?;
                self.gemm_bf16(
                    2 * KVH * HD,
                    H,
                    PlanClass::Decode,
                    &s.u_prefix,
                    &w_kv,
                    &s.conv_kv_tmp,
                    k * CONV_R,
                )?;
                pdev.conv_kv_norm_rope(
                    &s.conv_kv_tmp,
                    &ly.k_norm,
                    cos_sin,
                    &s.pos,
                    &s.sel,
                    &s.k_conv,
                    &s.v_conv,
                    k,
                    self.sessions,
                    self.cfg.chunk_size,
                )?;
                let g_splits = global_splits_for(k, self.sm_count, self.part_slots);
                pdev.coarse_plus_local_attn(
                    &s.q_blk,
                    &s.k_blk,
                    &s.v_blk,
                    &s.pt_coarse,
                    k_coarse,
                    v_coarse,
                    ks_coarse,
                    vs_coarse,
                    &s.coarse_pos_s,
                    k_loc,
                    v_loc,
                    &s.k_conv,
                    &s.v_conv,
                    &s.pos,
                    &s.sel,
                    &s.part_ml,
                    &s.part_o,
                    &s.loc_ml,
                    &s.loc_o,
                    &s.attn_out,
                    k,
                    self.sessions,
                    self.cfg.chunk_size,
                    self.max_coarse_chunks,
                    self.num_coarse_pages,
                    g_splits,
                )?;
            }
        }
        Ok(())
    }

    fn draft_batch(&self, k: usize, dump_dir: Option<&Path>) -> Result<(), CudaError> {
        let dev = self.dev();
        let pdev = self.pdev();
        let (w, s) = (&self.w, &self.s);
        let rows = k * BLK;
        let drows = k * DRAFTS;

        // 1. PHOTON ContextConverter expansion (once per draft step, shared by all PHOTON layers)
        pdev.prepare_coarse_parent(
            &s.pos,
            &s.sel,
            &s.z_last_sess,
            &w.photon.z_start,
            &s.coarse_pos_s,
            &s.z_parent,
            k,
            self.sessions,
            self.cfg.chunk_size,
        )?;
        self.gemm_bf16(
            CONV_R * H,
            H,
            PlanClass::Decode,
            &s.z_parent,
            &w.photon.conv_expand,
            &s.conv_raw,
            k,
        )?;
        pdev.converter_silu_res_norm(&s.conv_raw, &s.z_parent, &w.photon.conv_slot_norm, &s.u_prefix, k)?;

        // 2. 5-layer DFlash2 backbone (SWA-2048 on L0/L2/L4 + PHOTON Coarse+Local on L1/L3)
        dev.embed_block(&w.embed, &w.embed_norm, &w.mask_emb, &s.anchor, &s.sel, &s.x, k, BLK)?;
        dev.rms_norm(&s.x, &w.layers[0].in_norm, &s.h, rows, false, BLK)?;

        let nlayers = w.layers.len();
        for (li, ly) in w.layers.iter().enumerate() {
            self.gemm_bf16(
                CONV_PROJ_N,
                H,
                PlanClass::Decode,
                &s.h,
                &ly.attn_conv_proj,
                &s.dyn_buf,
                rows,
            )?;
            dev.grouped_conv_in(&s.h, &s.dyn_buf, &ly.attn_conv_base, &s.h_c, k, BLK)?;
            self.run_layer_attention(li, k)?;
            self.gemm_bf16(H, NH * HD, PlanClass::Decode, &s.attn_out, &ly.o_proj, &s.sub, rows)?;
            dev.grouped_conv_out_res_norm(
                &s.sub,
                &s.dyn_buf,
                &ly.attn_conv_base,
                &s.x,
                Some(&ly.post_norm),
                Some(&s.h),
                None,
                k,
                false,
                BLK,
            )?;

            self.gemm_bf16(
                CONV_PROJ_N,
                H,
                PlanClass::Decode,
                &s.h,
                &ly.mlp_conv_proj,
                &s.dyn_buf,
                rows,
            )?;
            dev.grouped_conv_in(&s.h, &s.dyn_buf, &ly.mlp_conv_base, &s.h_c, k, BLK)?;
            self.gemm_bf16(
                2 * INTER,
                H,
                PlanClass::Decode,
                &s.h_c,
                &ly.gate_up_proj,
                &s.gate_up,
                rows,
            )?;
            dev.silu_mul(&s.gate_up, &s.mlp_act, rows)?;
            self.gemm_bf16(H, INTER, PlanClass::Decode, &s.mlp_act, &ly.down_proj, &s.sub, rows)?;

            if li + 1 < nlayers {
                dev.grouped_conv_out_res_norm(
                    &s.sub,
                    &s.dyn_buf,
                    &ly.mlp_conv_base,
                    &s.x,
                    Some(&w.layers[li + 1].in_norm),
                    Some(&s.h),
                    None,
                    k,
                    false,
                    BLK,
                )?;
            } else {
                let f16_dst = w.head_i8.is_some().then_some(&s.pred_h_f16);
                dev.grouped_conv_out_res_norm(
                    &s.sub,
                    &s.dyn_buf,
                    &ly.mlp_conv_base,
                    &s.x,
                    Some(&w.norm),
                    Some(&s.pred_h),
                    f16_dst,
                    k,
                    true,
                    BLK,
                )?;
            }
        }

        // 3. Shared LM head (W8A16 gemm_frag2 for M <= 64, else BF16 cuBLASLt) -> top-16 -> bilinear selector walk
        if let Some((ref w_q8f, ref scale)) = w.head_i8
            && drows <= 64
        {
            dev.head_gemm_i8(w_q8f, scale, &s.pred_h_f16, &s.logits, drows, HEAD_N)?;
        } else {
            self.gemm_f32(HEAD_N, H, PlanClass::Decode, &s.pred_h, &w.head, &s.logits, drows)?;
        }
        dev.topk16(
            &s.logits,
            HEAD_N,
            &s.chunk_max,
            &s.chunk_z,
            &s.cand_count,
            &s.samp_temp,
            &s.sel,
            &s.s1_vals,
            &s.s1_ids,
            &s.unary,
            &s.cand_ids,
            &s.row_z,
            drows,
            BLK,
        )?;
        self.gemm_f32(SEL_RANK, H, PlanClass::Decode, &s.pred_h, &w.sel_proj, &s.hp, drows)?;
        dev.selector_walk(
            &s.cand_ids,
            &s.unary,
            &s.row_z,
            &s.hp,
            &w.pred_cb,
            &w.succ_cb,
            &s.anchor,
            &s.pos,
            &s.sel,
            &s.samp_temp,
            &s.samp_top_p,
            &s.samp_seed,
            &s.drafts,
            &s.prop_ids,
            &s.prop_w,
            &s.conf,
            self.conf_mode,
            k,
            self.sessions,
            BLK,
        )?;

        if let Some(dir) = dump_dir {
            let ph_sl = s.pred_h.slice(0..drows * H)?;
            let mut ph_host = vec![0u8; drows * H * 2];
            self.st.dtoh(&mut ph_host, &ph_sl.cast::<u8>()?)?;
            let _ = fs::write(dir.join("pred_h.bin"), &ph_host);

            let l_sl = s.logits.slice(0..drows * HEAD_N)?;
            let mut l_host = vec![0u8; drows * HEAD_N * 4];
            self.st.dtoh(&mut l_host, &l_sl.cast::<u8>()?)?;
            let _ = fs::write(dir.join("logits.bin"), &l_host);

            let d_sl = s.drafts.slice(0..self.sessions * DRAFTS)?;
            let mut d_host = vec![0u8; self.sessions * DRAFTS * 4];
            self.st.dtoh(&mut d_host, &d_sl.cast::<u8>()?)?;
            let _ = fs::write(dir.join("drafts.bin"), &d_host);
        }
        Ok(())
    }

    /// Runs one eager (non-graphed) draft batch and dumps `pred_h.bin`, `logits.bin`, `drafts.bin` for parity checks.
    ///
    /// # Errors
    ///
    /// [`RuntimeError`] on invalid session indices or CUDA failure.
    pub fn draft_with_dump(&mut self, sessions: &[usize], dump_dir: &Path) -> Res<()> {
        let n = self.sessions;
        let k = sessions.len();
        if k == 0 || k > n {
            return Err(RuntimeError::request(format!("draft_with_dump: 1..{n} sessions")));
        }
        let sel: Vec<i32> = sessions
            .iter()
            .map(|&r| i32::try_from(r).expect("session fits i32"))
            .collect();
        rt(self.st.htod(&rt(self.s.sel.slice(0..k))?, &sel))?;
        self.last_sel = sel;
        rt(self.draft_batch(k, Some(dump_dir)))
    }

    fn run_batch(&mut self, sessions: &[usize]) -> Res<()> {
        let n = self.sessions;
        let k = sessions.len();
        if k == 0 || k > n {
            return Err(RuntimeError::request(format!("draft_sessions: 1..{n} sessions")));
        }
        let mut seen = vec![false; n];
        let mut sel = Vec::with_capacity(k);
        for &r in sessions {
            if r >= n || seen[r] {
                return Err(RuntimeError::request(format!(
                    "draft_sessions: sessions must be distinct, 0..{n}"
                )));
            }
            seen[r] = true;
            sel.push(i32::try_from(r).expect("session fits i32"));
        }
        if self.last_sel != sel {
            rt(self.st.htod(&rt(self.s.sel.slice(0..k))?, &sel))?;
            self.last_sel = sel;
        }
        if self.graphs[k - 1].is_none() {
            rt(self.draft_batch(k, None))?;
            rt(self.st.synchronize())?;
            let free0 = rt(self.ctx.mem_info())?.0;
            let cap = rt(self.st.begin_capture())?;
            let g = rt(self.draft_batch(k, None))
                .and_then(|()| rt(cap.end()))
                .map_err(RuntimeError::into_device)?;
            rt(g.launch())?;
            rt(self.st.synchronize())?;
            let free1 = rt(self.ctx.mem_info())?.0;
            let took = free0.saturating_sub(free1);
            self.graph_bytes.set(self.graph_bytes.get().saturating_add(took));
            self.graphs[k - 1] = Some(g);
            return Ok(());
        }
        rt(self.graphs[k - 1].as_ref().expect("captured above").launch())
    }
}

impl Drafter for RustPhoton {
    #[allow(unsafe_code)] // implements the trait's bounds-contract method
    unsafe fn commit_rows(&mut self, feats: ApiBuf, pos: ApiBuf, sess: ApiBuf, n: usize) -> Res<()> {
        if n == 0 {
            return Ok(());
        }
        let b = self.bufs.borrow();
        let f = b.typed::<Bf16>(feats, n * FEAT_ROW_BYTES / 2, "photon commit feats")?;
        let p = b.typed::<i32>(pos, n, "photon commit pos")?;
        let q = b.typed::<i32>(sess, n, "photon commit sess")?;
        rt(self.commit_impl(&f, &p, &q, n))
    }

    fn frnn(&mut self, feats: ApiBuf) -> Res<()> {
        let b = self.bufs.borrow();
        let _ = b.typed::<Bf16>(feats, self.sessions * FEAT_ROW_BYTES / 2, "photon frnn feats")?;
        Ok(())
    }

    #[allow(unsafe_code)] // implements the trait's bounds-contract method
    unsafe fn set_state(&mut self, anchor: ApiBuf, pos: ApiBuf) -> Res<()> {
        let b = self.bufs.borrow();
        let a = b.typed::<i32>(anchor, self.sessions, "photon state anchor")?;
        let p = b.typed::<i32>(pos, self.sessions, "photon state pos")?;
        rt(self.st.dtod(&self.s.anchor, &a))?;
        rt(self.st.dtod(&self.s.pos, &p))
    }

    fn draft(&mut self) -> Res<()> {
        let all: Vec<usize> = (0..self.sessions).collect();
        self.run_batch(&all)
    }

    fn draft_sessions(&mut self, sessions: &[usize]) -> Res<()> {
        self.run_batch(sessions)
    }

    fn drafts(&self) -> ApiBuf {
        self.drafts_api
    }

    fn conf(&self) -> Option<ApiBuf> {
        self.conf_api
    }

    fn default_verify_tau(&self) -> f32 {
        0.25
    }

    fn is_swa_only(&self) -> bool {
        false
    }

    fn set_sampling(&mut self, temps: &[f32], top_ps: &[f32], seeds: &[u64]) -> Res<()> {
        if temps.len() != self.sessions || top_ps.len() != self.sessions || seeds.len() != self.sessions {
            return Err(RuntimeError::request(format!(
                "photon set_sampling: expected {} sessions, got {}/{}/{}",
                self.sessions,
                temps.len(),
                top_ps.len(),
                seeds.len()
            )));
        }
        let eff_temps: Vec<f32> = temps
            .iter()
            .map(|&t| if t >= 1e-5 { t * self.draft_temp_scale } else { t })
            .collect();
        let temp_bits: Vec<u32> = eff_temps.iter().map(|&x| x.to_bits()).collect();
        if self.last_eff_temps != temp_bits {
            rt(self.st.htod(&self.s.samp_temp, &eff_temps))?;
            self.last_eff_temps = temp_bits;
        }
        if let Some(p) = self.draft_top_p {
            let eff_top_ps: Vec<f32> = temps.iter().map(|&t| if t >= 1e-5 { p } else { 1.0 }).collect();
            let topp_bits: Vec<u32> = eff_top_ps.iter().map(|&x| x.to_bits()).collect();
            if self.last_eff_top_ps != topp_bits {
                rt(self.st.htod(&self.s.samp_top_p, &eff_top_ps))?;
                self.last_eff_top_ps = topp_bits;
            }
        } else if self.use_top_p {
            let topp_bits: Vec<u32> = top_ps.iter().map(|&x| x.to_bits()).collect();
            if self.last_eff_top_ps != topp_bits {
                rt(self.st.htod(&self.s.samp_top_p, top_ps))?;
                self.last_eff_top_ps = topp_bits;
            }
        }
        if self.last_seeds != seeds {
            rt(self.st.htod(&self.s.samp_seed, seeds))?;
            self.last_seeds.clear();
            self.last_seeds.extend_from_slice(seeds);
        }
        Ok(())
    }

    fn proposal(&self) -> Option<ProposalBufs> {
        self.prop_api
    }
}
