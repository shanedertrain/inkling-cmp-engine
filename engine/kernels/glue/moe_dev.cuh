// inkling-cmp-engine native runtime: device-side routing layout for prefill_moe (own code).
//
// moe_build_kernel (one CTA of 1024 threads) turns the router output (idx, wts [T * 8]) into exactly what the host
// path built (engine/kernels/prefill_moe/bench.cu build_chunk + make_items, v2 kernel with 8 warps): per expert the
// flat rows in ascending order (perm), a_row (w13: token, w2: sorted position), out_row, gamma, and the item list
// (experts by row count descending, ties to the lower expert; per expert FT = 9 feature tiles x 128-row tiles). w13
// and w2 have the same NWT (36) and so the same list. n_items goes to device memory (Params::n_items_dev): moe_gemm2's
// CTAs at or past it exit, so the launch grid can be a fixed upper bound (CUDA-graph friendly) and no host round trip
// is needed.
#pragma once
#include "../prefill_moe/prefill_moe.cuh"

namespace moedev {

constexpr int FT = 9;       // (2 * 1152 / 64) / 4 = 2304 / 64 / 4 (WARPS=8)
constexpr int FT_DEC = 18;  // (2 * 1152 / 64) / 2 = 2304 / 64 / 2 (WARPS=4 decode)

inline int items_bound(int R) { return FT * (R / pmoe::BN + 1 + std::min(pmoe::E, R)); }
inline int dec_items_bound(int R) {
  const int k = std::min(pmoe::E, R);
  return FT_DEC * (k + (R - k) / pmoe::BN_DEC);
}

// exclusive prefix sum of in[0..128) into out[0..129) by warp 0 (lane l: elements 4l .. 4l + 3); integers, so the
// result equals the serial loop's
__device__ __forceinline__ void scan128(const int* in, int* out) {
  static_assert(pmoe::E == 128, "scan128 assumes 128 experts");
  const int lane = threadIdx.x & 31;
  if (threadIdx.x >= 32) return;
  int a[4], s = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) { a[j] = in[4 * lane + j]; s += a[j]; }
  int inc = s;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += y;
  }
  int base = inc - s;
#pragma unroll
  for (int j = 0; j < 4; ++j) { out[4 * lane + j] = base; base += a[j]; }
  if (lane == 31) out[128] = inc;
}

// Fast single-CTA decode routing build (R <= 512, block = 256 = 8 warps):
// reads idx/wts ONCE into registers, uses hardware __match_any_sync per 32-row chunk for exact ascending
// per-expert ranks, overlaps scan128 (warp 0) with descending expert rank-sort (warps 4..7), and scatters
// all R entries in parallel. Bit-identical outputs to the original 1024-thread kernel.
template <int K = pmoe::TOPK>
__global__ void __launch_bounds__(256) moe_build_kernel(const int* __restrict__ idx, const float* __restrict__ wts,
                                                        int R, int* __restrict__ a13, int* __restrict__ a2,
                                                        int* __restrict__ orow, float* __restrict__ gamma,
                                                        pmoe::Item* __restrict__ items, int* __restrict__ n_items) {
  static_assert(pmoe::E == 128 && (K == 8 || K == 16) && pmoe::BN == 128, "moe_build assumptions");
  constexpr int MAX_W = (K == 16) ? 32 : 16;
  constexpr int PASSES = MAX_W / 8;
  constexpr int SHIFT = (K == 16) ? 4 : 3;
  __shared__ uint16_t wcnt[MAX_W][pmoe::E];
  __shared__ int cnt[pmoe::E], eoff[pmoe::E + 1], order[pmoe::E], ioff[pmoe::E + 1], tiles[pmoe::E];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nw = (R + 31) >> 5;  // 1..16 (K=8, R <= 512) or 1..32 (K=16, R <= 1024)

  // Zero only the nw active rows of wcnt (32-bit stores: 64 uint32 per chunk)
  uint32_t* wcnt32 = reinterpret_cast<uint32_t*>(wcnt);
  for (int i = tid; i < nw * (pmoe::E / 2); i += 256) wcnt32[i] = 0u;
  __syncthreads();

  int e_reg[PASSES];
  float w_reg[PASSES];
  int rnk_reg[PASSES];
#pragma unroll
  for (int pass = 0; pass < PASSES; ++pass) {
    e_reg[pass] = -1;
    w_reg[pass] = 0.f;
    rnk_reg[pass] = 0;
    const int w = warp + pass * 8;
    if (w < nw) {
      const int r = (w << 5) + lane;
      const bool ok = r < R;
      const int e = ok ? idx[r] : -1;
      if (ok) {
        e_reg[pass] = e;
        w_reg[pass] = wts[r];
      }
      const unsigned active = __ballot_sync(0xffffffffu, ok);
      if (ok) {
        const unsigned m = __match_any_sync(active, e);
        const unsigned lower = m & ((1u << lane) - 1u);
        rnk_reg[pass] = __popc(lower);
        if (lower == 0u) wcnt[w][e] = static_cast<uint16_t>(__popc(m));
      }
    }
  }
  __syncthreads();

  if (tid < pmoe::E) {
    int s = 0;
    for (int w = 0; w < nw; ++w) {
      const int c = wcnt[w][tid];
      wcnt[w][tid] = static_cast<uint16_t>(s);
      s += c;
    }
    cnt[tid] = s;
  }
  __syncthreads();

  // Overlap eoff prefix sum (warp 0) with stable descending expert rank-sort (warps 4..7)
  if (tid < 32) {
    scan128(cnt, eoff);
  } else if (tid >= 128) {
    const int e = tid - 128;
    const int ce = cnt[e];
    int rk = 0;
#pragma unroll 8
    for (int f = 0; f < pmoe::E; ++f) {
      const int cf = cnt[f];
      rk += (cf > ce) || (cf == ce && f < e);
    }
    order[rk] = e;
  }
  __syncthreads();

  // Parallel scatter of all R rows in exact ascending order per expert
#pragma unroll
  for (int pass = 0; pass < PASSES; ++pass) {
    const int e = e_reg[pass];
    if (e >= 0) {
      const int w = warp + pass * 8;
      const int r = (w << 5) + lane;
      const int p = eoff[e] + static_cast<int>(wcnt[w][e]) + rnk_reg[pass];
      a13[p] = r >> SHIFT;
      a2[p] = p;
      orow[p] = r;
      gamma[p] = w_reg[pass];
    }
  }
  if (tid < pmoe::E) tiles[tid] = FT * ((cnt[order[tid]] + pmoe::BN - 1) >> 7);
  __syncthreads();

  scan128(tiles, ioff);
  __syncthreads();

  if (tid == 0) *n_items = ioff[pmoe::E];
  if (tid < pmoe::E) {
    const int e = order[tid], c = cnt[e], nt = (c + pmoe::BN - 1) >> 7;
    int o = ioff[tid];
    for (int ft = 0; ft < FT; ++ft)
      for (int t = 0; t < nt; ++t) items[o++] = {e, ft, eoff[e] + t * pmoe::BN, min(pmoe::BN, c - t * pmoe::BN)};
  }
}

// Decode routing build (R <= 512, i.e., T <= 64): 512 threads (16 warps), single-pass __match_any_sync
// per 32-row chunk (zero atomicAdd, zero shared idx/wts buffer), overlapped scan128 + 2-thread-per-expert
// rank sort, parallel scatter, and 4-thread-per-expert FT_DEC=18 x BN_DEC=16 item emission.
// Bit-identical outputs to the previous moe_build_dec_kernel.
template <int K = pmoe::TOPK>
__global__ void __launch_bounds__(512) moe_build_dec_kernel(const int* __restrict__ idx, const float* __restrict__ wts,
                                                            int R, int* __restrict__ a13, int* __restrict__ a2,
                                                            int* __restrict__ orow, float* __restrict__ gamma,
                                                            pmoe::Item* __restrict__ items, int* __restrict__ n_items) {
  static_assert(pmoe::E == 128 && (K == 8 || K == 16) && pmoe::BN_DEC == 16, "moe_build_dec assumptions");
  constexpr int MAX_R = 64 * K;
  constexpr int MAX_W = (K == 16) ? 32 : 16;
  constexpr int PASSES = MAX_W / 16;
  constexpr int SHIFT = (K == 16) ? 4 : 3;
  __shared__ uint16_t wcnt[MAX_W][pmoe::E];
  __shared__ int cnt[pmoe::E], eoff[pmoe::E + 1], order[pmoe::E], ioff[pmoe::E + 1], tiles[pmoe::E];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (R > MAX_R) __trap();
  const int nw = (R + 31) >> 5;  // 0..16 (K=8) or 0..32 (K=16)

  uint32_t* wcnt32 = reinterpret_cast<uint32_t*>(wcnt);
  for (int i = tid; i < nw * (pmoe::E / 2); i += 512) wcnt32[i] = 0u;
  __syncthreads();

  int e_reg[PASSES];
  float w_reg[PASSES];
  int rnk_reg[PASSES];
#pragma unroll
  for (int pass = 0; pass < PASSES; ++pass) {
    e_reg[pass] = -1;
    w_reg[pass] = 0.f;
    rnk_reg[pass] = 0;
    const int w = warp + pass * 16;
    if (w < nw) {
      const int r = (w << 5) + lane;
      const bool ok = r < R;
      const int e = ok ? idx[r] : -1;
      if (ok) {
        e_reg[pass] = e;
        w_reg[pass] = wts[r];
      }
      const unsigned active = __ballot_sync(0xffffffffu, ok);
      if (ok) {
        const unsigned m = __match_any_sync(active, e);
        const unsigned lower = m & ((1u << lane) - 1u);
        rnk_reg[pass] = __popc(lower);
        if (lower == 0u) wcnt[w][e] = static_cast<uint16_t>(__popc(m));
      }
    }
  }
  __syncthreads();

  if (tid < pmoe::E) {
    int s = 0;
    for (int w = 0; w < nw; ++w) {
      const int c = wcnt[w][tid];
      wcnt[w][tid] = static_cast<uint16_t>(s);
      s += c;
    }
    cnt[tid] = s;
  }
  __syncthreads();

  // Overlap eoff prefix sum (warp 0) with 2-thread-per-expert stable descending rank sort (warps 8..15)
  if (tid < 32) {
    scan128(cnt, eoff);
  } else if (tid >= 256) {
    const int e = (tid - 256) >> 1;
    const int half = tid & 1;
    const int ce = cnt[e];
    int rk = 0;
    const int f0 = half * 64;
#pragma unroll 8
    for (int j = 0; j < 64; ++j) {
      const int f = f0 + j;
      const int cf = cnt[f];
      rk += (cf > ce) || (cf == ce && f < e);
    }
    rk += __shfl_xor_sync(0xffffffffu, rk, 1);
    if (half == 0) order[rk] = e;
  }
  __syncthreads();

  // Parallel scatter of all R rows in exact ascending order per expert
#pragma unroll
  for (int pass = 0; pass < PASSES; ++pass) {
    const int e = e_reg[pass];
    if (e >= 0) {
      const int w = warp + pass * 16;
      const int r = (w << 5) + lane;
      const int p = eoff[e] + static_cast<int>(wcnt[w][e]) + rnk_reg[pass];
      a13[p] = r >> SHIFT;
      a2[p] = p;
      orow[p] = r;
      gamma[p] = w_reg[pass];
    }
  }
  if (tid < pmoe::E) tiles[tid] = FT_DEC * ((cnt[order[tid]] + pmoe::BN_DEC - 1) >> 4);
  __syncthreads();

  scan128(tiles, ioff);
  __syncthreads();

  if (tid == 0) *n_items = ioff[pmoe::E];
  // 4 threads per expert emit FT_DEC = 18 feature tiles x nt row tiles in exact order
  {
    const int e_idx = tid >> 2, q = tid & 3;
    const int e = order[e_idx], c = cnt[e];
    if (c > 0) {
      const int nt = (c + pmoe::BN_DEC - 1) >> 4;
      const int base_o = ioff[e_idx];
      const int base_p = eoff[e];
      for (int ft = q; ft < FT_DEC; ft += 4) {
        int o = base_o + ft * nt;
        for (int t = 0; t < nt; ++t) {
          items[o++] = {e, ft, base_p + (t << 4), min(pmoe::BN_DEC, c - (t << 4))};
        }
      }
    }
  }
}

}  // namespace moedev
