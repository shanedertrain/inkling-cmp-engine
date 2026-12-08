//! Typed CUDA kernel wrappers for Target-Anchored PHOTON DFlash2 (`photon_kernels.cuh`).
//!
//! Every `unsafe` kernel launch checks buffer lengths against the launch's access bounds first.
#![allow(unsafe_code)]

use bytemuck::Pod;
use ink_cuda::{Bf16, CudaError, DevBuf, LaunchCfg, Result, Stream};
use ink_kernels::{
    Df2GlobalAttnE4m3SplitKernelArgs, Kernels, PhotonBoundedLocalAttnKernelArgs, PhotonCoarseRopeTableKernelArgs,
    PhotonCommitCoarseChunkKernelArgs, PhotonConvKvNormRopeKernelArgs, PhotonConverterSiluResNormKernelArgs,
    PhotonMergeCoarseAndLocalAttnKernelArgs, PhotonPrepareCoarseParentKernelArgs, PhotonScatterChunkCtxKernelArgs,
    PhotonStoreLocalChunkKvKernelArgs, Ptr,
};
use ink_model::dflash2::{BLK, GLOBAL_ATTN_SMEM, GLOBAL_KPT, GLOBAL_PAGE, H, HD, KVH, NH};
use ink_model::photon::{CONV_R, LOC_WIN};

fn need<T: Pod>(b: &DevBuf<T>, n: usize, what: &'static str) -> Result<()> {
    if b.len() < n {
        return Err(CudaError::Bounds {
            what,
            detail: format!("buf len {} < {n}", b.len()),
        });
    }
    Ok(())
}

fn u(v: usize) -> u32 {
    u32::try_from(v).expect("kernel grid/block fits u32")
}

fn i(v: usize) -> i32 {
    i32::try_from(v).expect("kernel dim fits i32")
}

fn cfg(grid: [usize; 3], block: usize) -> LaunchCfg {
    LaunchCfg {
        grid: [u(grid[0]), u(grid[1]), u(grid[2])],
        block: [u(block), 1, 1],
        smem: 0,
    }
}

pub(super) struct PhotonDev<'a> {
    pub k: &'a Kernels,
    pub st: &'a Stream,
}

impl PhotonDev<'_> {
    /// Precomputes Coarse RoPE cos/sin table `[max_chunks, HD]` where row `g` holds
    /// NeoX RoPE at physical position `g * chunk_size + (chunk_size - 1)`.
    pub(super) fn coarse_rope_table(
        &self,
        cos_sin_coarse: &DevBuf<Bf16>,
        max_chunks: usize,
        chunk_size: usize,
        theta: f32,
    ) -> Result<()> {
        need(cos_sin_coarse, max_chunks * HD, "photon coarse cos_sin")?;
        let blocks = (max_chunks * (HD / 2)).div_ceil(256);
        // SAFETY: extents verified above; each thread writes 2 bf16 values within `max_chunks * HD`.
        unsafe {
            self.k.photon_coarse_rope_table_kernel(
                self.st,
                cfg([blocks, 1, 1], 256),
                PhotonCoarseRopeTableKernelArgs {
                    cos_sin_coarse: Ptr::Buf(cos_sin_coarse),
                    max_chunks: i(max_chunks),
                    chunk_size: i(chunk_size),
                    theta,
                },
            )
        }
    }

    /// Coarse Global E4M3 (`1/C` rate) + Bounded Local (`LOC_WIN=64` + `R=4` converter) attention fused via
    /// exact online-softmax reduction (`photon_merge_coarse_and_local_attn_kernel`).
    #[expect(clippy::too_many_arguments, reason = "coarse + bounded local merged attention")]
    pub(super) fn coarse_plus_local_attn(
        &self,
        q_blk: &DevBuf<Bf16>,
        k_blk: &DevBuf<Bf16>,
        v_blk: &DevBuf<Bf16>,
        pt_coarse: &DevBuf<i32>,
        k_coarse: &DevBuf<u8>,
        v_coarse: &DevBuf<u8>,
        ks_coarse: &DevBuf<f32>,
        vs_coarse: &DevBuf<f32>,
        coarse_pos: &DevBuf<i32>,
        k_loc_ring: &DevBuf<Bf16>,
        v_loc_ring: &DevBuf<Bf16>,
        k_conv: &DevBuf<Bf16>,
        v_conv: &DevBuf<Bf16>,
        pos: &DevBuf<i32>,
        sel: &DevBuf<i32>,
        part_ml: &DevBuf<f32>,
        part_o: &DevBuf<f32>,
        loc_ml: &DevBuf<f32>,
        loc_o: &DevBuf<f32>,
        attn_out: &DevBuf<Bf16>,
        k: usize,
        sessions: usize,
        chunk_size: usize,
        max_coarse_ctx: usize,
        num_coarse_pages: usize,
        g_splits: usize,
    ) -> Result<()> {
        let rows = k * BLK;
        need(q_blk, rows * NH * HD, "photon cl q_blk")?;
        need(k_blk, rows * KVH * HD, "photon cl k_blk")?;
        need(v_blk, rows * KVH * HD, "photon cl v_blk")?;
        need(pt_coarse, sessions * GLOBAL_KPT, "photon cl pt_coarse")?;
        need(
            k_coarse,
            num_coarse_pages * KVH * GLOBAL_PAGE * HD,
            "photon cl k_coarse",
        )?;
        need(
            v_coarse,
            num_coarse_pages * KVH * GLOBAL_PAGE * HD,
            "photon cl v_coarse",
        )?;
        need(ks_coarse, num_coarse_pages * KVH * GLOBAL_PAGE, "photon cl ks_coarse")?;
        need(vs_coarse, num_coarse_pages * KVH * GLOBAL_PAGE, "photon cl vs_coarse")?;
        need(coarse_pos, sessions, "photon cl coarse_pos")?;
        need(k_loc_ring, sessions * KVH * LOC_WIN * HD, "photon cl k_loc_ring")?;
        need(v_loc_ring, sessions * KVH * LOC_WIN * HD, "photon cl v_loc_ring")?;
        need(k_conv, k * CONV_R * KVH * HD, "photon cl k_conv")?;
        need(v_conv, k * CONV_R * KVH * HD, "photon cl v_conv")?;
        need(pos, sessions, "photon cl pos")?;
        need(sel, k, "photon cl sel")?;
        need(part_ml, k * KVH * g_splits * 32 * 2, "photon cl part_ml")?;
        need(part_o, k * KVH * g_splits * 32 * HD, "photon cl part_o")?;
        need(loc_ml, k * KVH * 32 * 2, "photon cl loc_ml")?;
        need(loc_o, k * KVH * 32 * HD, "photon cl loc_o")?;
        need(attn_out, rows * NH * HD, "photon cl attn_out")?;
        let ctas = g_splits / 2;
        debug_assert!(ctas > 0 && g_splits.is_multiple_of(2));
        // SAFETY: extents verified above; `global_attn_e4m3_split_kernel` covers coarse chunks + k_blk into `part_*`,
        // `bounded_local_attn_kernel` (null k_blk) covers converter + local ring into `loc_*`,
        // then `merge_coarse_and_local_attn_kernel` merges both with exact online softmax LSE.
        unsafe {
            self.k.df2_global_attn_e4m3_split_kernel(
                self.st,
                LaunchCfg {
                    grid: [u(ctas), u(KVH), u(k)],
                    block: [64, 1, 1],
                    smem: u(GLOBAL_ATTN_SMEM),
                },
                Df2GlobalAttnE4m3SplitKernelArgs {
                    q_blk: Ptr::Buf(q_blk),
                    k_blk: Ptr::Buf(k_blk),
                    v_blk: Ptr::Buf(v_blk),
                    pt_glob: Ptr::Buf(pt_coarse),
                    k_glob: Ptr::Buf(k_coarse),
                    v_glob: Ptr::Buf(v_coarse),
                    ks_glob: Ptr::Buf(ks_coarse),
                    vs_glob: Ptr::Buf(vs_coarse),
                    pos: Ptr::Buf(coarse_pos),
                    sel: Ptr::Buf(sel),
                    part_ml: Ptr::Buf(part_ml),
                    part_o: Ptr::Buf(part_o),
                    k: i(k),
                    max_ctx: i(max_coarse_ctx),
                    splits: i(g_splits),
                },
            )?;
            self.k.photon_bounded_local_attn_kernel(
                self.st,
                cfg([KVH, k, 1], 256),
                PhotonBoundedLocalAttnKernelArgs {
                    q_blk: Ptr::Buf(q_blk),
                    k_blk: Ptr::Null,
                    v_blk: Ptr::Null,
                    k_conv: Ptr::Buf(k_conv),
                    v_conv: Ptr::Buf(v_conv),
                    k_loc_ring: Ptr::Buf(k_loc_ring),
                    v_loc_ring: Ptr::Buf(v_loc_ring),
                    pos: Ptr::Buf(pos),
                    sel: Ptr::Buf(sel),
                    attn_out: Ptr::Null,
                    part_ml: Ptr::Buf(loc_ml),
                    part_o: Ptr::Buf(loc_o),
                    k: i(k),
                    chunk_size: i(chunk_size),
                    out_split: 0,
                    total_splits: 1,
                },
            )?;
            self.k.photon_merge_coarse_and_local_attn_kernel(
                self.st,
                cfg([k * KVH * 32, 1, 1], HD),
                PhotonMergeCoarseAndLocalAttnKernelArgs {
                    part_ml: Ptr::Buf(part_ml),
                    part_o: Ptr::Buf(part_o),
                    loc_ml: Ptr::Buf(loc_ml),
                    loc_o: Ptr::Buf(loc_o),
                    out: Ptr::Buf(attn_out),
                    k: i(k),
                    g_splits: i(g_splits),
                },
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "chunk pooler commit kernel")]
    pub(super) fn commit_coarse_chunk(
        &self,
        chunks_ctx: &DevBuf<Bf16>,
        norm_in_w: &DevBuf<Bf16>,
        pool_q: &DevBuf<Bf16>,
        pos_bias: &DevBuf<f32>,
        pooled_out: &DevBuf<Bf16>,
        num_chunks: usize,
        chunk_size: usize,
    ) -> Result<()> {
        if num_chunks == 0 {
            return Ok(());
        }
        need(chunks_ctx, num_chunks * chunk_size * H, "photon pool chunks_ctx")?;
        need(norm_in_w, H, "photon pool norm_in_w")?;
        need(pool_q, H, "photon pool pool_q")?;
        need(pos_bias, chunk_size, "photon pool pos_bias")?;
        need(pooled_out, num_chunks * H, "photon pool pooled_out")?;
        // SAFETY: extents verified above; `chunk_size <= MAX_CHUNK_C` validated on config load.
        unsafe {
            self.k.photon_commit_coarse_chunk_kernel(
                self.st,
                cfg([num_chunks, 1, 1], 256),
                PhotonCommitCoarseChunkKernelArgs {
                    chunks_ctx: Ptr::Buf(chunks_ctx),
                    norm_in_w: Ptr::Buf(norm_in_w),
                    pool_q: Ptr::Buf(pool_q),
                    pos_bias: Ptr::Buf(pos_bias),
                    pooled_out: Ptr::Buf(pooled_out),
                    num_chunks: i(num_chunks),
                    chunk_size: i(chunk_size),
                },
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "local chunk ring KV store")]
    pub(super) fn store_local_chunk_kv(
        &self,
        kv: &DevBuf<Bf16>,
        k_norm: &DevBuf<Bf16>,
        cos_sin: &DevBuf<Bf16>,
        pos: &DevBuf<i32>,
        sess: &DevBuf<i32>,
        k_loc_ring: &DevBuf<Bf16>,
        v_loc_ring: &DevBuf<Bf16>,
        n: usize,
        sessions: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        need(kv, n * 2 * KVH * HD, "photon loc kv")?;
        need(k_norm, HD, "photon loc k_norm")?;
        need(pos, n, "photon loc pos")?;
        need(sess, n, "photon loc sess")?;
        need(k_loc_ring, sessions * KVH * LOC_WIN * HD, "photon loc k_ring")?;
        need(v_loc_ring, sessions * KVH * LOC_WIN * HD, "photon loc v_ring")?;
        // SAFETY: extents verified above.
        unsafe {
            self.k.photon_store_local_chunk_kv_kernel(
                self.st,
                cfg([n, KVH, 1], HD),
                PhotonStoreLocalChunkKvKernelArgs {
                    kv: Ptr::Buf(kv),
                    k_norm: Ptr::Buf(k_norm),
                    cos_sin: Ptr::Buf(cos_sin),
                    pos: Ptr::Buf(pos),
                    sess: Ptr::Buf(sess),
                    k_loc_ring: Ptr::Buf(k_loc_ring),
                    v_loc_ring: Ptr::Buf(v_loc_ring),
                    n: i(n),
                },
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "prepare coarse parent")]
    pub(super) fn prepare_coarse_parent(
        &self,
        pos: &DevBuf<i32>,
        sel: &DevBuf<i32>,
        z_last_per_sess: &DevBuf<Bf16>,
        z_start: &DevBuf<Bf16>,
        coarse_pos_out: &DevBuf<i32>,
        z_parent_out: &DevBuf<Bf16>,
        k: usize,
        sessions: usize,
        chunk_size: usize,
    ) -> Result<()> {
        need(pos, sessions, "photon prep pos")?;
        need(sel, k, "photon prep sel")?;
        need(z_last_per_sess, sessions * H, "photon prep z_last")?;
        need(z_start, H, "photon prep z_start")?;
        need(coarse_pos_out, sessions, "photon prep coarse_pos")?;
        need(z_parent_out, k * H, "photon prep z_parent")?;
        // SAFETY: extents verified above.
        unsafe {
            self.k.photon_prepare_coarse_parent_kernel(
                self.st,
                cfg([k, 1, 1], 256),
                PhotonPrepareCoarseParentKernelArgs {
                    pos: Ptr::Buf(pos),
                    sel: Ptr::Buf(sel),
                    z_last_per_sess: Ptr::Buf(z_last_per_sess),
                    z_start: Ptr::Buf(z_start),
                    coarse_pos_out: Ptr::Buf(coarse_pos_out),
                    z_parent_out: Ptr::Buf(z_parent_out),
                    k: i(k),
                    chunk_size: i(chunk_size),
                },
            )
        }
    }

    pub(super) fn converter_silu_res_norm(
        &self,
        raw: &DevBuf<Bf16>,
        z_parent: &DevBuf<Bf16>,
        slot_norm_w: &DevBuf<Bf16>,
        u_out: &DevBuf<Bf16>,
        k: usize,
    ) -> Result<()> {
        need(raw, k * CONV_R * H, "photon conv raw")?;
        need(z_parent, k * H, "photon conv z_parent")?;
        need(slot_norm_w, CONV_R * H, "photon conv slot_norm_w")?;
        need(u_out, k * CONV_R * H, "photon conv u_out")?;
        // SAFETY: extents verified above.
        unsafe {
            self.k.photon_converter_silu_res_norm_kernel(
                self.st,
                cfg([k * CONV_R, 1, 1], 256),
                PhotonConverterSiluResNormKernelArgs {
                    raw: Ptr::Buf(raw),
                    z_parent: Ptr::Buf(z_parent),
                    slot_norm_w: Ptr::Buf(slot_norm_w),
                    u_out: Ptr::Buf(u_out),
                    k: i(k),
                },
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "converter kv norm rope")]
    pub(super) fn conv_kv_norm_rope(
        &self,
        kv: &DevBuf<Bf16>,
        k_norm: &DevBuf<Bf16>,
        cos_sin: &DevBuf<Bf16>,
        pos: &DevBuf<i32>,
        sel: &DevBuf<i32>,
        k_conv: &DevBuf<Bf16>,
        v_conv: &DevBuf<Bf16>,
        k: usize,
        sessions: usize,
        chunk_size: usize,
    ) -> Result<()> {
        need(kv, k * CONV_R * 2 * KVH * HD, "photon conv kv")?;
        need(k_norm, HD, "photon conv k_norm")?;
        need(pos, sessions, "photon conv pos")?;
        need(sel, k, "photon conv sel")?;
        need(k_conv, k * CONV_R * KVH * HD, "photon conv k_conv")?;
        need(v_conv, k * CONV_R * KVH * HD, "photon conv v_conv")?;
        // SAFETY: extents verified above.
        unsafe {
            self.k.photon_conv_kv_norm_rope_kernel(
                self.st,
                cfg([k * CONV_R, KVH, 1], HD),
                PhotonConvKvNormRopeKernelArgs {
                    kv: Ptr::Buf(kv),
                    k_norm: Ptr::Buf(k_norm),
                    cos_sin: Ptr::Buf(cos_sin),
                    pos: Ptr::Buf(pos),
                    sel: Ptr::Buf(sel),
                    k_conv: Ptr::Buf(k_conv),
                    v_conv: Ptr::Buf(v_conv),
                    k: i(k),
                    chunk_size: i(chunk_size),
                },
            )
        }
    }

    #[expect(clippy::too_many_arguments, reason = "scatter chunk ctx kernel")]
    pub(super) fn scatter_chunk_ctx(
        &self,
        ctx_norm: &DevBuf<Bf16>,
        pos: &DevBuf<i32>,
        sess: &DevBuf<i32>,
        chunk_buf: &DevBuf<Bf16>,
        n: usize,
        sessions: usize,
        chunk_size: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        need(ctx_norm, n * H, "photon scatter ctx_norm")?;
        need(pos, n, "photon scatter pos")?;
        need(sess, n, "photon scatter sess")?;
        need(chunk_buf, sessions * chunk_size * H, "photon scatter chunk_buf")?;
        // SAFETY: extents verified above.
        unsafe {
            self.k.photon_scatter_chunk_ctx_kernel(
                self.st,
                cfg([n, 1, 1], 256),
                PhotonScatterChunkCtxKernelArgs {
                    ctx_norm: Ptr::Buf(ctx_norm),
                    pos: Ptr::Buf(pos),
                    sess: Ptr::Buf(sess),
                    chunk_buf: Ptr::Buf(chunk_buf),
                    n: i(n),
                    chunk_size: i(chunk_size),
                },
            )
        }
    }
}
