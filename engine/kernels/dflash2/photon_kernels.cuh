// Clean-room sm_80 CUDA kernels for Target-Anchored PHOTON DFlash2 (arXiv:2512.20687v2 Section 2.1).
// Supports configurable coarse chunk size `chunk_size` (e.g. C = 8 or C = 16, up to MAX_CHUNK_C = 32).
// Own code of this project; zero third-party kernel code.
#pragma once

#include "dflash2_kernels.cuh"

namespace photon {

constexpr int H = df2::H;            // 2304
constexpr int NH = df2::NH;          // 32
constexpr int KVH = df2::KVH;        // 8
constexpr int HD = df2::HD;          // 128
constexpr int GQA = df2::GQA;        // 4
constexpr int BLK = df2::BLK;        // 8
constexpr int MAX_CHUNK_C = 32;      // Max supported PHOTON chunk size (C=8, C=16, ...)
constexpr int CONV_R = 4;            // ContextConverter virtual prefix slots
constexpr int LOC_WIN = 64;          // Power-of-2 LocalChunkRingBuffer capacity (>= 2*C - 1 + BLK)
constexpr int LOC_MASK = LOC_WIN - 1;
constexpr float RMS_EPS = df2::RMS_EPS;
constexpr float LOG2E = 1.4426950408889634f;

// 1. Bounded Local + ContextConverter Flash-style attention kernel (zero HBM page-table walks!).
//    Attends each block's 8 queries over:
//      (a) R = 4 ContextConverter prefix K/V slots (`k_conv`, `v_conv`, optional),
//      (b) Verified local tokens `[loc_start .. p0)` in L2-resident LocalChunkRingBuffer
//          where `g_cur = p0 / chunk_size`, `loc_start = max(0, (g_cur - 1) * chunk_size)`,
//      (c) Bidirectional BLK = 8 self-block K/V (`k_blk`, `v_blk`, optional — nullptr when
//          merged with `df2::global_attn_e4m3_split_kernel` which already attends self-block).
//    When `part_ml != nullptr`, writes exact log2-base online-softmax partition `(m, l, o)`
//    for `merge_coarse_and_local_attn_kernel`.
// Grid: (KVH=8, k), Block: 256 (8 warps = 1 warp per query position j=0..7; 32 lanes = 4 dims/lane).
__global__ void bounded_local_attn_kernel(
    const __nv_bfloat16* __restrict__ q_blk,       // [k*8, NH, HD]
    const __nv_bfloat16* __restrict__ k_blk,       // optional [k*8, KVH, HD]
    const __nv_bfloat16* __restrict__ v_blk,       // optional [k*8, KVH, HD]
    const __nv_bfloat16* __restrict__ k_conv,      // optional [k*CONV_R, KVH, HD]
    const __nv_bfloat16* __restrict__ v_conv,      // optional [k*CONV_R, KVH, HD]
    const __nv_bfloat16* __restrict__ k_loc_ring,  // [sessions, KVH, LOC_WIN, HD]
    const __nv_bfloat16* __restrict__ v_loc_ring,  // [sessions, KVH, LOC_WIN, HD]
    const int* __restrict__ pos,                   // [sessions]
    const int* __restrict__ sel,                   // [k]
    __nv_bfloat16* __restrict__ attn_out,          // [k*8, NH, HD] (used when part_ml == nullptr)
    float* __restrict__ part_ml,                   // optional [k, KVH, total_splits, 32, 2]
    float* __restrict__ part_o,                    // optional [k, KVH, total_splits, 32, HD]
    int k,
    int chunk_size,
    int out_split,
    int total_splits) {
  const int kvh = blockIdx.x;
  const int bi = blockIdx.y;
  if (bi >= k) return;

  const int j = threadIdx.x >> 5;     // 0..7 (query position in block)
  const int lane = threadIdx.x & 31;  // 0..31 -> dims [lane*4 .. lane*4+3]
  const int c0 = lane * 4;

  const int s = sel[bi];
  const int p0 = pos[s];
  const int g_cur = p0 / chunk_size;
  const int loc_start = (g_cur > 0) ? ((g_cur - 1) * chunk_size) : 0;
  const int loc_len = (p0 > loc_start) ? min(p0 - loc_start, 2 * chunk_size - 1) : 0;

  float q_reg[GQA][4];
  const __nv_bfloat16* qbase = q_blk + ((size_t)(bi * BLK + j) * NH + (size_t)(kvh * GQA)) * HD + c0;
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    const __nv_bfloat16* qp = qbase + (size_t)g * HD;
    q_reg[g][0] = __bfloat162float(qp[0]);
    q_reg[g][1] = __bfloat162float(qp[1]);
    q_reg[g][2] = __bfloat162float(qp[2]);
    q_reg[g][3] = __bfloat162float(qp[3]);
  }

  float m_run[GQA];
  float l_run[GQA];
  float o_run[GQA][4];
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    m_run[g] = -INFINITY;
    l_run[g] = 0.0f;
    o_run[g][0] = o_run[g][1] = o_run[g][2] = o_run[g][3] = 0.0f;
  }

  auto attend_one = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
    const float k0 = __bfloat162float(kp[0]);
    const float k1 = __bfloat162float(kp[1]);
    const float k2 = __bfloat162float(kp[2]);
    const float k3 = __bfloat162float(kp[3]);
    const float v0 = __bfloat162float(vp[0]);
    const float v1 = __bfloat162float(vp[1]);
    const float v2 = __bfloat162float(vp[2]);
    const float v3 = __bfloat162float(vp[3]);
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      float dot = q_reg[g][0] * k0 + q_reg[g][1] * k1 + q_reg[g][2] * k2 + q_reg[g][3] * k3;
      dot = df2::warp_sum(dot) * df2::ATTN_SCALE;
      const float mn = fmaxf(m_run[g], dot);
      const float alpha = (m_run[g] == -INFINITY) ? 0.0f : expf(m_run[g] - mn);
      const float w = expf(dot - mn);
      m_run[g] = mn;
      l_run[g] = l_run[g] * alpha + w;
      o_run[g][0] = o_run[g][0] * alpha + w * v0;
      o_run[g][1] = o_run[g][1] * alpha + w * v1;
      o_run[g][2] = o_run[g][2] * alpha + w * v2;
      o_run[g][3] = o_run[g][3] * alpha + w * v3;
    }
  };

  // A. R=4 ContextConverter virtual prefix slots
  if (k_conv && v_conv) {
    for (int r = 0; r < CONV_R; ++r) {
      const size_t off = ((size_t)(bi * CONV_R + r) * KVH + (size_t)kvh) * HD + c0;
      attend_one(k_conv + off, v_conv + off);
    }
  }

  // B. Verified local tokens [loc_start .. p0) in L2-resident LocalChunkRingBuffer
  const size_t ring_base = ((size_t)s * KVH + (size_t)kvh) * LOC_WIN;
  for (int t = 0; t < loc_len; ++t) {
    const int slot = (loc_start + t) & LOC_MASK;
    const size_t off = (ring_base + (size_t)slot) * HD + c0;
    attend_one(k_loc_ring + off, v_loc_ring + off);
  }

  // C. Optional bidirectional BLK=8 self-block tokens
  if (k_blk && v_blk) {
    for (int b = 0; b < BLK; ++b) {
      const size_t off = ((size_t)(bi * BLK + b) * KVH + (size_t)kvh) * HD + c0;
      attend_one(k_blk + off, v_blk + off);
    }
  }

  if (part_ml == nullptr) {
    __nv_bfloat16* obase = attn_out + ((size_t)(bi * BLK + j) * NH + (size_t)(kvh * GQA)) * HD + c0;
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      const float inv = (l_run[g] > 0.0f) ? (1.0f / l_run[g]) : 0.0f;
      __nv_bfloat16* op = obase + (size_t)g * HD;
      op[0] = __float2bfloat16(o_run[g][0] * inv);
      op[1] = __float2bfloat16(o_run[g][1] * inv);
      op[2] = __float2bfloat16(o_run[g][2] * inv);
      op[3] = __float2bfloat16(o_run[g][3] * inv);
    }
  } else {
    const size_t pbase = (((size_t)bi * KVH + (size_t)kvh) * (size_t)total_splits + (size_t)out_split) * 32;
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      const int qrow = j * GQA + g;
      const float inv = (l_run[g] > 0.0f) ? (1.0f / l_run[g]) : 0.0f;
      float* op = part_o + (pbase + (size_t)qrow) * HD + c0;
      op[0] = o_run[g][0] * inv;
      op[1] = o_run[g][1] * inv;
      op[2] = o_run[g][2] * inv;
      op[3] = o_run[g][3] * inv;
      if (lane == 0) {
        part_ml[(pbase + (size_t)qrow) * 2 + 0] = (m_run[g] == -INFINITY) ? -INFINITY : (m_run[g] * LOG2E);
        part_ml[(pbase + (size_t)qrow) * 2 + 1] = l_run[g];
      }
    }
  }
}

// 2. Target-Anchored PHOTON ChunkPooler kernel (invoked per completed `chunk_size`-token verified chunk):
//    Pools `chunks_ctx [num_chunks, chunk_size, H]` via learned attention-pooling (`norm_in_w`, `pool_q`, `pos_bias`)
//    into `pooled_out [num_chunks, H]` ready for `pool_proj` + `norm_out_w` -> `CoarseDraftKvPool`.
// Grid: (num_chunks), Block: 256.
__global__ void commit_coarse_chunk_kernel(const __nv_bfloat16* __restrict__ chunks_ctx,
                                           const __nv_bfloat16* __restrict__ norm_in_w,
                                           const __nv_bfloat16* __restrict__ pool_q,
                                           const float* __restrict__ pos_bias,
                                           __nv_bfloat16* __restrict__ pooled_out,
                                           int num_chunks,
                                           int chunk_size) {
  const int cg = blockIdx.x;
  if (cg >= num_chunks) return;

  __shared__ float smem[8];
  __shared__ float scores[MAX_CHUNK_C];
  const float inv_sqrt_h = 0.020833333333333332f;  // 1 / sqrt(2304) = 1 / 48

  const __nv_bfloat16* cbase = chunks_ctx + ((size_t)cg * (size_t)chunk_size) * H;

  // Step 1: compute attention score for each position in the chunk
  for (int t = 0; t < chunk_size; ++t) {
    const __nv_bfloat16* row = cbase + (size_t)t * H;
    float sq = 0.0f;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = threadIdx.x + i * 256;
      const float rv = __bfloat162float(row[c]);
      sq += rv * rv;
    }
    const float inv = rsqrtf(df2::block_sum_256(sq, smem) / (float)H + RMS_EPS);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = threadIdx.x + i * 256;
      const float nv = __bfloat162float(__float2bfloat16(__bfloat162float(row[c]) * inv) * norm_in_w[c]);
      dot += nv * __bfloat162float(pool_q[c]);
    }
    const float s_tot = df2::block_sum_256(dot, smem) * inv_sqrt_h + pos_bias[t];
    if (threadIdx.x == 0) scores[t] = s_tot;
    __syncthreads();
  }

  // Step 2: chunk_size-way softmax in thread 0
  if (threadIdx.x == 0) {
    float mx = scores[0];
    for (int t = 1; t < chunk_size; ++t) mx = fmaxf(mx, scores[t]);
    float sum_e = 0.0f;
    for (int t = 0; t < chunk_size; ++t) {
      scores[t] = expf(scores[t] - mx);
      sum_e += scores[t];
    }
    const float inv_s = 1.0f / sum_e;
    for (int t = 0; t < chunk_size; ++t) scores[t] *= inv_s;
  }
  __syncthreads();

  // Step 3: weighted sum across chunk tokens
  float acc[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int t = 0; t < chunk_size; ++t) {
    const float w = scores[t];
    const __nv_bfloat16* row = cbase + (size_t)t * H;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = threadIdx.x + i * 256;
      acc[i] += w * __bfloat162float(row[c]);
    }
  }
  __nv_bfloat16* dst = pooled_out + (size_t)cg * H;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int c = threadIdx.x + i * 256;
    dst[c] = __float2bfloat16(acc[i]);
  }
}

// 3. Store committed verified (K, V) into LocalChunkRingBuffer [sessions, KVH, LOC_WIN=64, HD] with k_norm + NeoX RoPE.
// Grid: (n, KVH=8), Block: 128 (= HD).
__global__ void store_local_chunk_kv_kernel(const __nv_bfloat16* __restrict__ kv,
                                            const __nv_bfloat16* __restrict__ k_norm,
                                            const __nv_bfloat16* __restrict__ cos_sin,
                                            const int* __restrict__ pos,
                                            const int* __restrict__ sess,
                                            __nv_bfloat16* __restrict__ k_loc_ring,
                                            __nv_bfloat16* __restrict__ v_loc_ring,
                                            int n) {
  const int r = blockIdx.x;
  const int kvh = blockIdx.y;
  const int d = threadIdx.x;  // 0..127
  if (r >= n) return;

  __shared__ float smem[4];
  __shared__ float k_sh[HD];

  const int p = pos[r];
  const int s = sess[r];
  const int slot = p & LOC_MASK;

  const __nv_bfloat16* k_in = kv + ((size_t)r * 2 * KVH + (size_t)kvh) * HD;
  const __nv_bfloat16* v_in = kv + ((size_t)r * 2 * KVH + (size_t)(KVH + kvh)) * HD;

  const float kv_val = __bfloat162float(k_in[d]);
  float sq = df2::warp_sum(kv_val * kv_val);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  const float inv = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / (float)HD + RMS_EPS);
  k_sh[d] = __bfloat162float(__float2bfloat16(kv_val * inv) * k_norm[d]);
  __syncthreads();

  const int half = HD / 2;
  const int idx_cs = (d < half) ? d : (d - half);
  const float cs = __bfloat162float(cos_sin[(size_t)p * HD + idx_cs]);
  const float sn = __bfloat162float(cos_sin[(size_t)p * HD + half + idx_cs]);
  const float k_rot = (d < half) ? (k_sh[d] * cs - k_sh[d + half] * sn) : (k_sh[d] * cs + k_sh[d - half] * sn);

  const size_t dst_off = (((size_t)s * KVH + (size_t)kvh) * LOC_WIN + (size_t)slot) * HD + d;
  k_loc_ring[dst_off] = __float2bfloat16(k_rot);
  v_loc_ring[dst_off] = v_in[d];
}

// 4. Compute per-session `coarse_pos[s] = pos[s] / chunk_size` and gather parent coarse latent `z_parent[bi]`
//    (`z_last_per_sess[s]` when `g_cur > 0`, else `z_start`) inside the CUDA graph.
// Grid: (k), Block: 256.
__global__ void prepare_coarse_parent_kernel(const int* __restrict__ pos,
                                             const int* __restrict__ sel,
                                             const __nv_bfloat16* __restrict__ z_last_per_sess,
                                             const __nv_bfloat16* __restrict__ z_start,
                                             int* __restrict__ coarse_pos_out,
                                             __nv_bfloat16* __restrict__ z_parent_out,
                                             int k,
                                             int chunk_size) {
  const int bi = blockIdx.x;
  if (bi >= k) return;
  const int s = sel[bi];
  const int p0 = pos[s];
  const int g_cur = p0 / chunk_size;
  if (threadIdx.x == 0) coarse_pos_out[s] = g_cur;
  const __nv_bfloat16* src = (g_cur > 0) ? (z_last_per_sess + (size_t)s * H) : z_start;
  __nv_bfloat16* dst = z_parent_out + (size_t)bi * H;
  for (int c = threadIdx.x; c < H; c += 256) dst[c] = src[c];
}

// 5. ContextConverter post-op: `U[bi, r, c] = RMSNorm(SiLU(raw[bi, r, c]) + z_parent[bi, c], slot_norm_w[r, c])`.
// Grid: (k * CONV_R), Block: 256.
__global__ void converter_silu_res_norm_kernel(const __nv_bfloat16* __restrict__ raw,
                                               const __nv_bfloat16* __restrict__ z_parent,
                                               const __nv_bfloat16* __restrict__ slot_norm_w,
                                               __nv_bfloat16* __restrict__ u_out,
                                               int k) {
  const int row = blockIdx.x;
  if (row >= k * CONV_R) return;
  const int bi = row >> 2;
  const int r = row & 3;
  __shared__ float smem[8];

  const __nv_bfloat16* rr = raw + (size_t)row * H;
  const __nv_bfloat16* zp = z_parent + (size_t)bi * H;
  const __nv_bfloat16* sw = slot_norm_w + (size_t)r * H;
  __nv_bfloat16* dst = u_out + (size_t)row * H;

  float vals[9];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int c = threadIdx.x + i * 256;
    const float x = __bfloat162float(rr[c]);
    const float silu = x / (1.0f + expf(-x));
    const float v = silu + __bfloat162float(zp[c]);
    vals[i] = v;
    sq += v * v;
  }
  const float inv = rsqrtf(df2::block_sum_256(sq, smem) / (float)H + RMS_EPS);
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int c = threadIdx.x + i * 256;
    dst[c] = __float2bfloat16(vals[i] * inv) * sw[c];
  }
}

// 6. Apply k_norm + NeoX RoPE to ContextConverter K/V `[k * CONV_R, 2 * KVH * HD]` -> `k_conv, v_conv [k, CONV_R, KVH, HD]`.
// Grid: (k * CONV_R, KVH), Block: 128 (= HD).
__global__ void conv_kv_norm_rope_kernel(const __nv_bfloat16* __restrict__ kv,
                                         const __nv_bfloat16* __restrict__ k_norm,
                                         const __nv_bfloat16* __restrict__ cos_sin,
                                         const int* __restrict__ pos,
                                         const int* __restrict__ sel,
                                         __nv_bfloat16* __restrict__ k_conv,
                                         __nv_bfloat16* __restrict__ v_conv,
                                         int k,
                                         int chunk_size) {
  const int row = blockIdx.x;
  const int kvh = blockIdx.y;
  const int d = threadIdx.x;
  if (row >= k * CONV_R) return;
  const int bi = row >> 2;
  const int r = row & 3;

  __shared__ float smem[4];
  __shared__ float k_sh[HD];

  const int g_cur = pos[sel[bi]] / chunk_size;
  const int base_p = max(0, g_cur * chunk_size - CONV_R);
  const int u_pos = base_p + r;

  const __nv_bfloat16* k_in = kv + ((size_t)row * 2 * KVH + (size_t)kvh) * HD;
  const __nv_bfloat16* v_in = kv + ((size_t)row * 2 * KVH + (size_t)(KVH + kvh)) * HD;

  const float kv_val = __bfloat162float(k_in[d]);
  float sq = df2::warp_sum(kv_val * kv_val);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  const float inv = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) / (float)HD + RMS_EPS);
  k_sh[d] = __bfloat162float(__float2bfloat16(kv_val * inv) * k_norm[d]);
  __syncthreads();

  const int half = HD / 2;
  const int idx_cs = (d < half) ? d : (d - half);
  const float cs = __bfloat162float(cos_sin[(size_t)u_pos * HD + idx_cs]);
  const float sn = __bfloat162float(cos_sin[(size_t)u_pos * HD + half + idx_cs]);
  const float k_rot = (d < half) ? (k_sh[d] * cs - k_sh[d + half] * sn) : (k_sh[d] * cs + k_sh[d - half] * sn);

  const size_t dst = ((size_t)row * KVH + (size_t)kvh) * HD + d;
  k_conv[dst] = __float2bfloat16(k_rot);
  v_conv[dst] = v_in[d];
}

// 7. Copy committed verified `ctx_norm [n, H]` rows into per-session `chunk_size`-slot accumulator `chunk_buf [sessions, chunk_size, H]`.
// Grid: (n), Block: 256.
__global__ void scatter_chunk_ctx_kernel(const __nv_bfloat16* __restrict__ ctx_norm,
                                         const int* __restrict__ pos,
                                         const int* __restrict__ sess,
                                         __nv_bfloat16* __restrict__ chunk_buf,
                                         int n,
                                         int chunk_size) {
  const int r = blockIdx.x;
  if (r >= n) return;
  const int s = sess[r];
  const int slot = pos[r] % chunk_size;
  const __nv_bfloat16* src = ctx_norm + (size_t)r * H;
  __nv_bfloat16* dst = chunk_buf + ((size_t)s * (size_t)chunk_size + (size_t)slot) * H;
  for (int c = threadIdx.x; c < H; c += 256) dst[c] = src[c];
}

// 8. Precompute Coarse RoPE cos/sin table [max_chunks, HD]: row g holds NeoX RoPE at physical pos = g * chunk_size + (chunk_size - 1).
//    Allows reusing `df2::kv_norm_rope_store_global_e4m3_kernel` directly at `pos = g`.
// Grid: ((max_chunks * 64 + 255) / 256), Block: 256.
__global__ void coarse_rope_table_kernel(__nv_bfloat16* __restrict__ cos_sin_coarse,
                                         int max_chunks,
                                         int chunk_size,
                                         float theta) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = max_chunks * 64;
  if (tid >= total) return;
  const int g = tid >> 6;
  const int i = tid & 63;
  const double pos = (double)(g * chunk_size + (chunk_size - 1));
  const double inv_freq = 1.0 / pow((double)theta, (double)(2 * i) / (double)HD);
  const double ang = pos * inv_freq;
  cos_sin_coarse[(size_t)g * HD + i] = __float2bfloat16((float)cos(ang));
  cos_sin_coarse[(size_t)g * HD + 64 + i] = __float2bfloat16((float)sin(ang));
}

// 9. Exact online-softmax reduction merging `g_splits` Coarse+Block E4M3 partitions (`part_ml`, `part_o`)
//    with 1 Bounded Local+Converter partition (`loc_ml`, `loc_o`) directly into `out [k*8, NH, HD]` BF16.
// Grid: (k * KVH * 32), Block: 128 (= HD).
__global__ void merge_coarse_and_local_attn_kernel(const float* __restrict__ part_ml,
                                                   const float* __restrict__ part_o,
                                                   const float* __restrict__ loc_ml,
                                                   const float* __restrict__ loc_o,
                                                   __nv_bfloat16* __restrict__ out,
                                                   int k,
                                                   int g_splits) {
  const int idx = blockIdx.x;
  const int total = k * KVH * 32;
  if (idx >= total) return;
  const int d = threadIdx.x;  // 0..127
  const int bi = idx / (KVH * 32);
  const int rem = idx - bi * (KVH * 32);
  const int kvh = rem >> 5;
  const int qrow = rem & 31;  // j * 4 + g
  const int j = qrow >> 2;
  const int g4 = qrow & 3;

  const size_t base = ((size_t)bi * KVH + (size_t)kvh) * (size_t)g_splits;
  const size_t lbase = ((size_t)bi * KVH + (size_t)kvh) * 32 + (size_t)qrow;

  float m_max = loc_ml[lbase * 2];
  for (int sp = 0; sp < g_splits; ++sp) {
    const size_t p = (base + (size_t)sp) * 32 + (size_t)qrow;
    m_max = fmaxf(m_max, part_ml[p * 2]);
  }

  float l_tot = 0.0f;
  float o_acc = 0.0f;
  {
    const float ml = loc_ml[lbase * 2];
    const float ll = loc_ml[lbase * 2 + 1];
    if (ll > 0.0f && ml > -INFINITY) {
      const float w = ll * exp2f(ml - m_max);
      l_tot += w;
      o_acc += w * loc_o[lbase * HD + d];
    }
  }
  for (int sp = 0; sp < g_splits; ++sp) {
    const size_t p = (base + (size_t)sp) * 32 + (size_t)qrow;
    const float mp = part_ml[p * 2];
    const float lp = part_ml[p * 2 + 1];
    if (lp > 0.0f && mp > -INFINITY) {
      const float w = lp * exp2f(mp - m_max);
      l_tot += w;
      o_acc += w * part_o[p * HD + d];
    }
  }

  const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  out[((size_t)(bi * BLK + j) * NH + (size_t)(kvh * GQA + g4)) * HD + d] = __float2bfloat16(o_acc * inv);
}

}  // namespace photon
