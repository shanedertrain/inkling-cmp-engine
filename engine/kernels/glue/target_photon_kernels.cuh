// Target-PHOTON frozen-backbone KV compression kernels for inkling-cmp-engine (sm_80, 0 register spills).
//
// Compresses selected global visits (e.g. lossless L11_c8 = 0x2a: g1, g3, g5; balanced v4_c8 = 0x6c: g2, g3, g5, g6)
// beyond the exact local window `w_loc = 1024` into `C:1` pooled coarse KV slots (preserving `sink_tokens = 64` exact
// sink tokens at slots [0..sink_tokens)), using the distilled `TFINKPH1` MlpPooler sidecar (`6.13 MiB`, all 64 global
// KV heads). Supports both BF16 (`KV = 0`) and FP8 E4M3 (`KV = 1`) paged KV pools (`PAGE = 1024`, head-major).
//
// Invariants:
// - Below `w_loc` (`pos0 < w_loc`): `n_coarse == 0`, `loc_lo == 0`, `cs_l == 10` -> bit-exact with stock attention.
// - Never modifies existing `da::` or `pfa::` kernels (all stock cubin SASS stays bit-identical).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../decode_attn/decode_attn.cuh"
#include "../glue/glue.cuh"
#include "../prefill_attn/prefill_attn.cuh"

namespace tph {

constexpr int kHeadWeightStride = 100352;
constexpr int kPageTokens = 1024;
constexpr int kPageShift = 10;
constexpr int kPageMask = kPageTokens - 1;
constexpr int kHkv = 8;
constexpr int kDim = 128;

struct DecodeParams {
  da::Params da;
  int chunk_size;
  int w_loc;
  int sink_tokens;
  float log2_c;
};

struct PrefillParams {
  pfa::Params pfa;
  int chunk_size;
  int w_loc;
  int sink_tokens;
  float log2_c;
};

__host__ __device__ __forceinline__ int calc_end_g(int pos, int w_loc, int chunk_size) {
  return (pos >= w_loc) ? ((pos - w_loc) / chunk_size) : 0;
}

__host__ __device__ __forceinline__ int calc_coarse_count(int end_g, int chunk_size, int sink_tokens) {
  const int sink_g = sink_tokens / chunk_size;
  return (end_g <= sink_g) ? (end_g * chunk_size) : (sink_tokens + (end_g - sink_g));
}

__host__ __device__ __forceinline__ int coarse_chunk_shift(int n_coarse) {
  return (n_coarse < 65536) ? 10 : 12;
}

__host__ __device__ __forceinline__ int coarse_chunks(int n_coarse) {
  if (n_coarse <= 0) return 0;
  const int cs = coarse_chunk_shift(n_coarse);
  return ((n_coarse - 1) >> cs) + 1;
}

__host__ __device__ __forceinline__ int local_chunk_shift(int pos0, int w_loc) {
  return (pos0 < w_loc) ? 10 : 7;
}

__host__ __device__ __forceinline__ int local_chunks(int pos0, int qlast, int w_loc, int chunk_size) {
  const int end_g = calc_end_g(pos0, w_loc, chunk_size);
  const int loc_lo = end_g * chunk_size;
  const int cs = local_chunk_shift(pos0, w_loc);
  return (qlast >> cs) - (loc_lo >> cs) + 1;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
  return __half2float(__half(h));
}

// ------------------------------------------------------------------------------------------- 1. MlpPooler chunk pooler
// Pools newly eligible chunks [done_g[slot] .. end_g(seg_pos[s])) from paged local KV (`loc_k/loc_v`, via `pt_loc`)
// into paged coarse KV (`crs_k/crs_v`, via `pt_crs`). Read-only on `done_g` (race-free across gridDim.x and KV heads).
// Grid: (n_chunk_ctas, 8, nseg), Block: (128, 1, 1).
template <int KV>
__global__ void __launch_bounds__(128, 2) pool_chunks_kernel(
    const uint8_t* __restrict__ loc_k, const uint8_t* __restrict__ loc_v,
    const int* __restrict__ pt_loc, int pt_loc_stride,
    uint8_t* __restrict__ crs_k, uint8_t* __restrict__ crs_v,
    const int* __restrict__ pt_crs, int pt_crs_stride,
    const int* __restrict__ seg_slot, const int* __restrict__ seg_pos,
    const uint32_t* __restrict__ done_g, const uint8_t* __restrict__ weights,
    int g_idx, int chunk_size, int w_loc, int sink_tokens) {
  constexpr bool F8 = (KV == da::KV_E4M3);
  constexpr size_t kElemBytes = F8 ? 1 : 2;
  constexpr size_t kPageBytes = (size_t)kHkv * kPageTokens * kDim * kElemBytes;
  constexpr size_t kHeadBytes = (size_t)kPageTokens * kDim * kElemBytes;
  constexpr size_t kRowBytes = (size_t)kDim * kElemBytes;

  const int s = static_cast<int>(blockIdx.z);
  const int h = static_cast<int>(blockIdx.y);
  const int slot = seg_slot[s];
  const int target_pos = seg_pos[s];
  const int end_g = calc_end_g(target_pos, w_loc, chunk_size);
  int start_g = static_cast<int>(done_g[slot]);
  if (end_g < start_g) start_g = 0;
  if (end_g <= start_g || chunk_size < 2 || chunk_size > 16) return;

  const int d = static_cast<int>(threadIdx.x);  // 0..127
  const int sink_g = sink_tokens / chunk_size;
  const int* ptl = pt_loc + (size_t)s * pt_loc_stride;
  const int* ptc = pt_crs + (size_t)s * pt_crs_stride;

  const uint8_t* hb = weights + (size_t)(g_idx * kHkv + h) * kHeadWeightStride;
  const __half* fc1_w_T = reinterpret_cast<const __half*>(hb + 0);
  const float* fc1_b = reinterpret_cast<const float*>(hb + 32768);
  const float* fc2_w = reinterpret_cast<const float*>(hb + 33024);
  const float* fc2_b = reinterpret_cast<const float*>(hb + 33536);
  const float* pos_b = reinterpret_cast<const float*>(hb + 33544);
  const __half* wk_m = reinterpret_cast<const __half*>(hb + 33792);
  const float* bk_v = reinterpret_cast<const float*>(hb + 66560);
  const __half* wv_m = reinterpret_cast<const __half*>(hb + 67072);
  const float* bv_v = reinterpret_cast<const float*>(hb + 99840);

  __shared__ float ks[16][kDim];
  __shared__ float vs[16][kDim];
  __shared__ float h_act[64];
  __shared__ float sk[16];
  __shared__ float sv[16];
  __shared__ float kp_s[kDim];
  __shared__ float vp_s[kDim];

  for (int g = start_g + static_cast<int>(blockIdx.x); g < end_g; g += static_cast<int>(gridDim.x)) {
    if (g < sink_g) {
      // Exact byte-for-byte copy of initial sink tokens [0 .. sink_tokens - 1]
      for (int j = 0; j < chunk_size; ++j) {
        const int tok = g * chunk_size + j;
        const int src_p = ptl[tok >> kPageShift];
        const int dst_p = ptc[tok >> kPageShift];
        const size_t src_off = (size_t)src_p * kPageBytes + (size_t)h * kHeadBytes + (size_t)(tok & kPageMask) * kRowBytes;
        const size_t dst_off = (size_t)dst_p * kPageBytes + (size_t)h * kHeadBytes + (size_t)(tok & kPageMask) * kRowBytes;
        if constexpr (F8) {
          crs_k[dst_off + d] = loc_k[src_off + d];
          crs_v[dst_off + d] = loc_v[src_off + d];
        } else {
          reinterpret_cast<uint16_t*>(crs_k + dst_off)[d] = reinterpret_cast<const uint16_t*>(loc_k + src_off)[d];
          reinterpret_cast<uint16_t*>(crs_v + dst_off)[d] = reinterpret_cast<const uint16_t*>(loc_v + src_off)[d];
        }
      }
      continue;
    }

    for (int j = 0; j < chunk_size; ++j) {
      const int tok = g * chunk_size + j;
      const int src_p = ptl[tok >> kPageShift];
      const size_t src_off = (size_t)src_p * kPageBytes + (size_t)h * kHeadBytes + (size_t)(tok & kPageMask) * kRowBytes;
      if constexpr (F8) {
        ks[j][d] = e4m3_to_f32(loc_k[src_off + d]);
        vs[j][d] = e4m3_to_f32(loc_v[src_off + d]);
      } else {
        ks[j][d] = da::bf2f(reinterpret_cast<const uint16_t*>(loc_k + src_off)[d]);
        vs[j][d] = da::bf2f(reinterpret_cast<const uint16_t*>(loc_v + src_off)[d]);
      }
    }
    __syncthreads();

    for (int j = 0; j < chunk_size; ++j) {
      if (d < 64) {
        float acc = fc1_b[d];
        for (int i = 0; i < kDim; ++i) acc += ks[j][i] * __half2float(fc1_w_T[i * 64 + d]);
        for (int i = 0; i < kDim; ++i) acc += vs[j][i] * __half2float(fc1_w_T[(kDim + i) * 64 + d]);
        h_act[d] = acc / (1.0f + expf(-acc));
      }
      __syncthreads();
      if (d < 2) {
        float sv_out = fc2_b[d] + pos_b[j * 2 + d];
        const float* wrow = fc2_w + d * 64;
        for (int m = 0; m < 64; ++m) sv_out += h_act[m] * wrow[m];
        if (d == 0) sk[j] = sv_out;
        else sv[j] = sv_out;
      }
      __syncthreads();
    }

    if (d == 0) {
      float mx = sk[0];
      for (int j = 1; j < chunk_size; ++j) mx = fmaxf(mx, sk[j]);
      float sm = 0.0f;
      for (int j = 0; j < chunk_size; ++j) {
        sk[j] = expf(sk[j] - mx);
        sm += sk[j];
      }
      const float inv = 1.0f / sm;
      for (int j = 0; j < chunk_size; ++j) sk[j] *= inv;
    } else if (d == 1) {
      float mx = sv[0];
      for (int j = 1; j < chunk_size; ++j) mx = fmaxf(mx, sv[j]);
      float sm = 0.0f;
      for (int j = 0; j < chunk_size; ++j) {
        sv[j] = expf(sv[j] - mx);
        sm += sv[j];
      }
      const float inv = 1.0f / sm;
      for (int j = 0; j < chunk_size; ++j) sv[j] *= inv;
    }
    __syncthreads();

    float k_sum = 0.0f, v_sum = 0.0f;
    for (int j = 0; j < chunk_size; ++j) {
      k_sum += sk[j] * ks[j][d];
      v_sum += sv[j] * vs[j][d];
    }
    kp_s[d] = k_sum;
    vp_s[d] = v_sum;
    __syncthreads();

    float ko = kp_s[d] + bk_v[d];
    float vo = vp_s[d] + bv_v[d];
    for (int i = 0; i < kDim; ++i) {
      ko += kp_s[i] * __half2float(wk_m[i * kDim + d]);
      vo += vp_s[i] * __half2float(wv_m[i * kDim + d]);
    }

    const int dst_slot = sink_tokens + (g - sink_g);
    const int dst_p = ptc[dst_slot >> kPageShift];
    const size_t dst_off =
        (size_t)dst_p * kPageBytes + (size_t)h * kHeadBytes + (size_t)(dst_slot & kPageMask) * kRowBytes;
    if constexpr (F8) {
      crs_k[dst_off + d] = glue::f2e4m3(ko);
      crs_v[dst_off + d] = glue::f2e4m3(vo);
    } else {
      reinterpret_cast<uint16_t*>(crs_k + dst_off)[d] = da::f2bf(ko);
      reinterpret_cast<uint16_t*>(crs_v + dst_off)[d] = da::f2bf(vo);
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------------------- 2. FP8 local ring copy
// Copies trailing local-window tokens [tok_lo .. tok_lo + ntok) across all 8 KV heads (K and V) from a shared
// prefill scratch page into a slot's persistent 2-page local ring (E4M3 twin of pglue::swa_ring_copy_kernel).
// Grid: (ceil(ntok / 16), 8, 2), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) ring_copy_fp8_kernel(
    const uint8_t* __restrict__ k_src_page, const uint8_t* __restrict__ v_src_page,
    uint8_t* __restrict__ k_dst_page, uint8_t* __restrict__ v_dst_page,
    int tok_lo, int ntok) {
  const int tid = threadIdx.x;
  const int tok_rel = blockIdx.x * 16 + (tid >> 3);  // 16 tokens/CTA, 8 threads/token (16 B each = 128 B)
  if (tok_rel >= ntok) return;
  const int h = blockIdx.y;
  const int is_v = blockIdx.z;
  const int c = tid & 7;
  const size_t off = ((size_t)h * kPageTokens + (size_t)(tok_lo + tok_rel)) * (kDim / 16) + c;
  const uint4* src = reinterpret_cast<const uint4*>(is_v ? v_src_page : k_src_page);
  uint4* dst = reinterpret_cast<uint4*>(is_v ? v_dst_page : k_dst_page);
  dst[off] = src[off];
}

// ------------------------------------------------------------------------------------------- 3. Decode/Verify Attention
// Coarse phase (1 <= R <= 8): attends to paged coarse keys [0 .. n_coarse - 1], adding +log2_c for k >= sink_tokens,
// writing partials at indices [0 .. nch_c - 1]. Returns immediately when n_coarse == 0 (< w_loc).
template <int KV, bool WIDE>
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_coarse_kernel(DecodeParams tp) {
  using namespace da;
  constexpr bool QS = WIDE;
  constexpr int NT = WIDE ? 3 : 1;
  constexpr bool F8 = (KV == KV_E4M3);
  constexpr bool BF = !F8;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = tp.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const int pos0 = p.ctx[s];
  const int end_g = calc_end_g(pos0, tp.w_loc, tp.chunk_size);
  const int n_coarse = calc_coarse_count(end_g, tp.chunk_size, tp.sink_tokens);
  if (n_coarse <= 0) return;

  const int cs = coarse_chunk_shift(n_coarse);
  const int nch = ((n_coarse - 1) >> cs) + 1;
  const int i0 = (int)((long long)blockIdx.x * nch / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * nch / gridDim.x);
  if (i0 >= i1) return;

  const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3, w = threadIdx.x >> 5;
  const int R = p.nrows ? p.nrows[s] : p.R, NC = kG * R, NCs = kG * p.R;
  bool dt[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) dt[u] = 8 * u < NC;
  const int row0 = p.row0[s];
  const int rs = p.row_stride;
  const int pmask = (1 << p.page_shift) - 1;

  auto wsteps = [&](int ci, int& st, int& n) {
    const int clo = ci << cs;
    const int a_hi = min(clo + (1 << cs) - 1, n_coarse - 1);
    st = clo;
    n = a_hi >= clo ? ((a_hi - st) >> 4) + 1 : 0;
  };
  auto ptr_for = [&](int st, const uint8_t*& kq, const uint8_t*& vq) {
    const int page = p.page_table[(size_t)s * p.pt_stride + (st >> p.page_shift)];
    const long long off = (long long)page * p.page_stride + (long long)g * p.head_stride + (long long)(st & pmask) * rs;
    kq = p.k + off + gr * rs + (F8 ? tq * 32 : tq * 16);
    vq = p.v + off + 2 * tq * rs + gr * 16;
  };
  const uint8_t* kp = nullptr;
  const uint8_t* vp = nullptr;

  const uint16_t* qbase = p.q + ((size_t)row0 * kHq + g * kG) * kD;
  auto qrow = [&](int col) -> const uint16_t* {
    const int cc = col < NC ? col : 0;
    return qbase + ((size_t)(cc / kG) * kHq + cc % kG) * kD;
  };
  uint32_t qn[NT][8][2];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
    const uint16_t* r = qrow(8 * u + gr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (!F8) {
        const uint4 v = *reinterpret_cast<const uint4*>(r + j * 32 + tq * 8);
        qn[u][2 * j][0] = v.x, qn[u][2 * j][1] = v.y, qn[u][2 * j + 1][0] = v.z, qn[u][2 * j + 1][1] = v.w;
      } else {
        const uint4 v = *reinterpret_cast<const uint4*>(r + tq * 32 + j * 8);
        qn[u][2 * j][0] = bf2_to_h2(v.x), qn[u][2 * j][1] = bf2_to_h2(v.y);
        qn[u][2 * j + 1][0] = bf2_to_h2(v.z), qn[u][2 * j + 1][1] = bf2_to_h2(v.w);
      }
    }
  }
  uint2* qs_n = reinterpret_cast<uint2*>(smem);
  if constexpr (QS) {
#pragma unroll
    for (int u = 0; u < NT; ++u)
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        if ((kk & 3) == w) qs_n[(u * 8 + kk) * 32 + lane] = make_uint2(qn[u][kk][0], qn[u][kk][1]);
    __syncthreads();
  }
  const int ca = 2 * tq, cb = ca + 1;
  const float sc = p.sc;
  const float log2_c = tp.log2_c;
  const int sink_tok = tp.sink_tokens;

  float on[NT][8][4];
  float ma[NT], mb[NT], la[NT], lb[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
    ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
  }
  const int src = tq * 8 + (gr >> 1);
  const uint32_t psl = (gr & 1) ? 0x7632u : 0x5410u;

  uint4 kr[2][F8 ? 2 : 4];
  uint4 vr[4][F8 ? 1 : 2];
  auto load_k = [&]() {
#pragma unroll
    for (int j = 0; j < (F8 ? 2 : 4); ++j) {
      kr[0][j] = ldg16(kp + j * (F8 ? 16 : 64));
      kr[1][j] = ldg16(kp + 8 * rs + j * (F8 ? 16 : 64));
    }
  };
  auto load_v = [&]() {
#pragma unroll
    for (int i = 0; i < (F8 ? 1 : 2); ++i) {
      vr[0][i] = ldg16(vp + i * 128);
      vr[1][i] = ldg16(vp + rs + i * 128);
      vr[2][i] = ldg16(vp + 8 * rs + i * 128);
      vr[3][i] = ldg16(vp + 9 * rs + i * 128);
    }
  };
  int lci = i0 + w, lj = 0, lnst = 0, lst = 0;
  auto seek = [&](int ci) {
    for (lci = ci; lci < i1; lci += kNW) {
      wsteps(lci, lst, lnst);
      if (lnst > 0) break;
    }
    lj = 0;
    if (lci < i1) ptr_for(lst, kp, vp);
  };
  auto advance = [&]() {
    if (++lj < lnst) {
      const int key = lst + 16 * lj;
      if ((key & pmask) == 0) ptr_for(key, kp, vp);
      else kp += 16 * rs, vp += 16 * rs;
    } else {
      seek(lci + kNW);
    }
  };
  auto dimn = [&](int b, int rowg) { return F8 ? rowg * 16 + 2 * b : (b >> 2) * 64 + rowg * 8 + 2 * (b & 3); };
  float sn[NT][4];
  auto qk = [&]() {
#pragma unroll
    for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      uint32_t a0, a1, a2, a3;
      if constexpr (!F8) {
        const uint4& x = kr[0][kk >> 1];
        const uint4& y = kr[1][kk >> 1];
        a0 = (kk & 1) ? x.z : x.x, a2 = (kk & 1) ? x.w : x.y;
        a1 = (kk & 1) ? y.z : y.x, a3 = (kk & 1) ? y.w : y.y;
      } else {
        const uint4& x = kr[0][kk >> 2];
        const uint4& y = kr[1][kk >> 2];
        const uint32_t wx = (kk & 3) == 0 ? x.x : (kk & 3) == 1 ? x.y : (kk & 3) == 2 ? x.z : x.w;
        const uint32_t wy = (kk & 3) == 0 ? y.x : (kk & 3) == 1 ? y.y : (kk & 3) == 2 ? y.z : y.w;
        a0 = place2(wx, wx, psel(0, 1)), a2 = place2(wx, wx, psel(2, 3));
        a1 = place2(wy, wy, psel(0, 1)), a3 = place2(wy, wy, psel(2, 3));
      }
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        uint32_t b0 = qn[u][kk][0], b1 = qn[u][kk][1];
        if constexpr (QS)
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1)
                       : "r"((unsigned)__cvta_generic_to_shared(qs_n + (u * 8 + kk) * 32 + lane)));
        mma<BF>(sn[u], a0, a1, a2, a3, b0, b1);
      }
    }
  };
  auto rest = [&](int kt, auto edge_c) {
    constexpr bool EDGE = decltype(edge_c)::value;
    const bool all_pooled = !EDGE && (kt >= sink_tok);
    const float add = all_pooled ? log2_c : 0.f;
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (!dt[u]) continue;
      const float ua = ma[u] == -INFINITY ? 0.f : ma[u];
      const float ub = mb[u] == -INFINITY ? 0.f : mb[u];
      sn[u][0] = fmaf(sn[u][0], sc, add - ua), sn[u][1] = fmaf(sn[u][1], sc, add - ub);
      sn[u][2] = fmaf(sn[u][2], sc, add - ua), sn[u][3] = fmaf(sn[u][3], sc, add - ub);
    }
    if (!all_pooled) {
      const int k0 = kt + gr, k1 = k0 + 8;
      auto fix = [&](float& v, int col, int key) {
        if (col >= NC || key >= n_coarse) v = -INFINITY;
        else if (key >= sink_tok) v += log2_c;
      };
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        const int c0 = 8 * u;
        fix(sn[u][0], c0 + ca, k0), fix(sn[u][1], c0 + cb, k0);
        fix(sn[u][2], c0 + ca, k1), fix(sn[u][3], c0 + cb, k1);
      }
    }
    {
      float ta[NT], tb[NT];
      bool trig = false;
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        ta[u] = ma[u] == -INFINITY ? -INFINITY : kTau, tb[u] = mb[u] == -INFINITY ? -INFINITY : kTau;
        trig = trig || (dt[u] && (sn[u][0] > ta[u] || sn[u][2] > ta[u] || sn[u][1] > tb[u] || sn[u][3] > tb[u]));
      }
      if (__any_sync(0xffffffffu, trig)) {
#pragma unroll
        for (int u = 0; u < NT; ++u) {
          if (!dt[u]) continue;
          float xa = fmaxf(sn[u][0], sn[u][2]), xb = fmaxf(sn[u][1], sn[u][3]);
#pragma unroll
          for (int sh = 4; sh < 32; sh <<= 1) {
            xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, sh));
            xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, sh));
          }
          if (xa > ta[u]) {
            const float f = ma[u] == -INFINITY ? 0.f : ex2(-xa);
            ma[u] = (ma[u] == -INFINITY ? 0.f : ma[u]) + xa, la[u] *= f, sn[u][0] -= xa, sn[u][2] -= xa;
#pragma unroll
            for (int i = 0; i < 8; ++i) on[u][i][0] *= f, on[u][i][2] *= f;
          }
          if (xb > tb[u]) {
            const float f = mb[u] == -INFINITY ? 0.f : ex2(-xb);
            mb[u] = (mb[u] == -INFINITY ? 0.f : mb[u]) + xb, lb[u] *= f, sn[u][1] -= xb, sn[u][3] -= xb;
#pragma unroll
            for (int i = 0; i < 8; ++i) on[u][i][1] *= f, on[u][i][3] *= f;
          }
        }
      }
    }
    uint32_t pb0[NT], pb1[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      pb0[u] = pb1[u] = 0;
      if (!dt[u]) continue;
      const float pn0 = ex2(sn[u][0]), pn1 = ex2(sn[u][1]), pn2 = ex2(sn[u][2]), pn3 = ex2(sn[u][3]);
      la[u] += pn0 + pn2, lb[u] += pn1 + pn3;
      const uint32_t plo = pack2<BF>(pn0, pn1), phi = pack2<BF>(pn2, pn3);
      const uint32_t alo = __shfl_sync(0xffffffffu, plo, src), blo = __shfl_sync(0xffffffffu, plo, src + 4);
      const uint32_t ahi = __shfl_sync(0xffffffffu, phi, src), bhi = __shfl_sync(0xffffffffu, phi, src + 4);
      pb0[u] = __byte_perm(alo, blo, psl), pb1[u] = __byte_perm(ahi, bhi, psl);
    }
    if constexpr (EDGE) {
      const int kv0 = kt + 2 * tq;
      const bool z0 = kv0 >= n_coarse, z1 = kv0 + 1 >= n_coarse;
      const bool z8 = kv0 + 8 >= n_coarse, z9 = kv0 + 9 >= n_coarse;
      const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int i = 0; i < (F8 ? 1 : 2); ++i) {
        if (z0) vr[0][i] = zz;
        if (z1) vr[1][i] = zz;
        if (z8) vr[2][i] = zz;
        if (z9) vr[3][i] = zz;
      }
    }
    if constexpr (!F8) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t x0[4] = {vr[0][i].x, vr[0][i].y, vr[0][i].z, vr[0][i].w};
        const uint32_t x1[4] = {vr[1][i].x, vr[1][i].y, vr[1][i].z, vr[1][i].w};
        const uint32_t x8[4] = {vr[2][i].x, vr[2][i].y, vr[2][i].z, vr[2][i].w};
        const uint32_t x9[4] = {vr[3][i].x, vr[3][i].y, vr[3][i].z, vr[3][i].w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int b = 4 * i + jj;
          const uint32_t lo01 = __byte_perm(x0[jj], x1[jj], 0x5410u), hi01 = __byte_perm(x0[jj], x1[jj], 0x7632u);
          const uint32_t lo89 = __byte_perm(x8[jj], x9[jj], 0x5410u), hi89 = __byte_perm(x8[jj], x9[jj], 0x7632u);
#pragma unroll
          for (int u = 0; u < NT; ++u)
            if (dt[u]) mma<BF>(on[u][b], lo01, hi01, lo89, hi89, pb0[u], pb1[u]);
        }
      }
    } else {
      const uint32_t x0[4] = {vr[0][0].x, vr[0][0].y, vr[0][0].z, vr[0][0].w};
      const uint32_t x1[4] = {vr[1][0].x, vr[1][0].y, vr[1][0].z, vr[1][0].w};
      const uint32_t x8[4] = {vr[2][0].x, vr[2][0].y, vr[2][0].z, vr[2][0].w};
      const uint32_t x9[4] = {vr[3][0].x, vr[3][0].y, vr[3][0].z, vr[3][0].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int b = 2 * i + hh;
          const uint32_t lo01 = place2(x0[i], x1[i], psel(2 * hh, 4 + 2 * hh));
          const uint32_t hi01 = place2(x0[i], x1[i], psel(2 * hh + 1, 5 + 2 * hh));
          const uint32_t lo89 = place2(x8[i], x9[i], psel(2 * hh, 4 + 2 * hh));
          const uint32_t hi89 = place2(x8[i], x9[i], psel(2 * hh + 1, 5 + 2 * hh));
#pragma unroll
          for (int u = 0; u < NT; ++u)
            if (dt[u]) mma<BF>(on[u][b], lo01, hi01, lo89, hi89, pb0[u], pb1[u]);
        }
      }
    }
  };
  auto flush = [&](int ci) {
    float sa[NT], sb[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      sa[u] = la[u], sb[u] = lb[u];
      if (!dt[u]) continue;
#pragma unroll
      for (int sh = 4; sh < 32; sh <<= 1) {
        sa[u] += __shfl_xor_sync(0xffffffffu, sa[u], sh);
        sb[u] += __shfl_xor_sync(0xffffffffu, sb[u], sh);
      }
    }
    const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks + ci;
    float* st = reinterpret_cast<float*>(smem + kQsBytes + w * kStageBytes);
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (!dt[u]) continue;
      const int cu = 8 * u + ca, cv = 8 * u + cb;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        st[cu * kD + dimn(b, gr)] = on[u][b][0], st[cu * kD + dimn(b, gr) + 1] = on[u][b][2];
        st[cv * kD + dimn(b, gr)] = on[u][b][1], st[cv * kD + dimn(b, gr) + 1] = on[u][b][3];
      }
    }
    __syncwarp();
    float4* dst = reinterpret_cast<float4*>(p.o_part + pbase * NCs * kD);
    const float4* sv = reinterpret_cast<const float4*>(st);
    for (int i = lane; i < NC * (kD / 4); i += 32) dst[i] = sv[i];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (gr == 0 && 8 * u + ca < NC) p.ml_part[pbase * NCs + 8 * u + ca] = make_float2(ma[u], sa[u]);
      if (gr == 0 && 8 * u + cb < NC) p.ml_part[pbase * NCs + 8 * u + cb] = make_float2(mb[u], sb[u]);
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < NT; ++u) {
#pragma unroll
      for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
      ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
    }
  };
  seek(i0 + w);
  if (lci < i1) {
    load_k();
    load_v();
    advance();
  }
  for (int ci = i0 + w; ci < i1; ci += kNW) {
    int st_lo, nst;
    wsteps(ci, st_lo, nst);
    for (int it = 0; it < nst; ++it) {
      qk();
      if (lci < i1) load_k();
      const int kt = st_lo + it * 16;
      if (kt + 15 < n_coarse) rest(kt, std::false_type{});
      else rest(kt, std::true_type{});
      if (lci < i1) {
        load_v();
        advance();
      }
    }
    flush(ci);
  }
}

// Coarse phase (9 <= R <= 16, single-pass 2-warp-pair smem pipe matching da::decode_attn_kernel16).
template <int KV>
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_coarse_kernel16(DecodeParams tp) {
  using namespace da;
  constexpr int NT = 3;
  constexpr bool F8 = (KV == KV_E4M3);
  constexpr bool BF = !F8;
  constexpr int kPrefN = F8 ? 4 : 8;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = tp.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const int pos0 = p.ctx[s];
  const int end_g = calc_end_g(pos0, tp.w_loc, tp.chunk_size);
  const int n_coarse = calc_coarse_count(end_g, tp.chunk_size, tp.sink_tokens);
  if (n_coarse <= 0) return;

  const int cs = coarse_chunk_shift(n_coarse);
  const int nch = ((n_coarse - 1) >> cs) + 1;
  const int i0 = (int)((long long)blockIdx.x * nch / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * nch / gridDim.x);
  if (i0 >= i1) return;

  const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3, w = threadIdx.x >> 5;
  const int pair = w >> 1, half = w & 1;
  const int col_base = half * 24;
  const int R = p.nrows ? p.nrows[s] : p.R, NC = kG * R, NCs = kG * p.R;
  bool dt[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) dt[u] = (col_base + 8 * u) < NC;
  const int row0 = p.row0[s];
  const int rs = p.row_stride;
  const int pmask = (1 << p.page_shift) - 1;

  auto wsteps = [&](int ci, int& st, int& n) {
    const int clo = ci << cs;
    const int a_hi = min(clo + (1 << cs) - 1, n_coarse - 1);
    st = clo;
    n = a_hi >= clo ? ((a_hi - st) >> 4) + 1 : 0;
  };
  auto ptr_for = [&](int st, const uint8_t*& kq, const uint8_t*& vq) {
    const int page = p.page_table[(size_t)s * p.pt_stride + (st >> p.page_shift)];
    const long long off = (long long)page * p.page_stride + (long long)g * p.head_stride + (long long)(st & pmask) * rs;
    kq = p.k + off + gr * rs + (F8 ? tq * 32 : tq * 16);
    vq = p.v + off + 2 * tq * rs + gr * 16;
  };
  auto bar_pair = [&](int pr) { asm volatile("bar.sync %0, 64;" ::"r"(pr + 1) : "memory"); };

  const uint16_t* qbase = p.q + ((size_t)row0 * kHq + g * kG) * kD;
  auto qrow = [&](int col) -> const uint16_t* {
    const int cc = col < NC ? col : 0;
    return qbase + ((size_t)(cc / kG) * kHq + cc % kG) * kD;
  };
  uint2* qs_n = reinterpret_cast<uint2*>(smem);
#pragma unroll
  for (int u = 0; u < NT; ++u) {
    const uint16_t* r = qrow(col_base + 8 * u + gr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t b00, b01, b10, b11;
      if constexpr (!F8) {
        const uint4 v = *reinterpret_cast<const uint4*>(r + j * 32 + tq * 8);
        b00 = v.x, b01 = v.y, b10 = v.z, b11 = v.w;
      } else {
        const uint4 v = *reinterpret_cast<const uint4*>(r + tq * 32 + j * 8);
        b00 = bf2_to_h2(v.x), b01 = bf2_to_h2(v.y);
        b10 = bf2_to_h2(v.z), b11 = bf2_to_h2(v.w);
      }
      const int tu = 3 * half + u;
      if (pair == 0) qs_n[(tu * 8 + 2 * j) * 32 + lane] = make_uint2(b00, b01);
      else qs_n[(tu * 8 + 2 * j + 1) * 32 + lane] = make_uint2(b10, b11);
    }
  }
  __syncthreads();

  uint4* kv_sm = reinterpret_cast<uint4*>(smem + kQsBytes16);
  const int ca = 2 * tq, cb = ca + 1;
  const float sc = p.sc;
  const float log2_c = tp.log2_c;
  const int sink_tok = tp.sink_tokens;
  const int src = tq * 8 + (gr >> 1);
  const uint32_t psl = (gr & 1) ? 0x7632u : 0x5410u;

  float on[NT][8][4];
  float ma[NT], mb[NT], la[NT], lb[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
    ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
  }

  const uint8_t* kp = nullptr;
  const uint8_t* vp = nullptr;
  uint4 pref[kPrefN];
  auto load_half = [&]() {
    if (half == 0) {
#pragma unroll
      for (int j = 0; j < (F8 ? 2 : 4); ++j) {
        pref[j] = ldg16(kp + j * (F8 ? 16 : 64));
        pref[(F8 ? 2 : 4) + j] = ldg16(kp + 8 * rs + j * (F8 ? 16 : 64));
      }
    } else {
#pragma unroll
      for (int i = 0; i < (F8 ? 1 : 2); ++i) {
        pref[i] = ldg16(vp + i * 128);
        pref[(F8 ? 1 : 2) + i] = ldg16(vp + rs + i * 128);
        pref[(F8 ? 2 : 4) + i] = ldg16(vp + 8 * rs + i * 128);
        pref[(F8 ? 3 : 6) + i] = ldg16(vp + 9 * rs + i * 128);
      }
    }
  };
  auto store_half = [&](int stg) {
    uint4* dst = kv_sm + (((pair * 2 + stg) * 2 + half) * 8) * 32;
#pragma unroll
    for (int m = 0; m < kPrefN; ++m) dst[m * 32 + lane] = pref[m];
  };

  int lci = i0 + pair, lj = 0, lnst = 0, lst = 0;
  auto seek = [&](int ci) {
    for (lci = ci; lci < i1; lci += kNP16) {
      wsteps(lci, lst, lnst);
      if (lnst > 0) break;
    }
    lj = 0;
    if (lci < i1) ptr_for(lst, kp, vp);
  };
  auto advance = [&]() {
    if (++lj < lnst) {
      const int key = lst + 16 * lj;
      if ((key & pmask) == 0) ptr_for(key, kp, vp);
      else kp += 16 * rs, vp += 16 * rs;
    } else {
      seek(lci + kNP16);
    }
  };
  auto dimn = [&](int b, int rowg) { return F8 ? rowg * 16 + 2 * b : (b >> 2) * 64 + rowg * 8 + 2 * (b & 3); };

  float sn[NT][4];
  auto qk = [&](int cur) {
    const uint4* ks = kv_sm + (((pair * 2 + cur) * 2 + 0) * 8) * 32;
#pragma unroll
    for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
    if constexpr (!F8) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 x = ks[j * 32 + lane];
        const uint4 y = ks[(4 + j) * 32 + lane];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int kk = 2 * j + sub;
          const uint32_t a0 = sub ? x.z : x.x, a2 = sub ? x.w : x.y;
          const uint32_t a1 = sub ? y.z : y.x, a3 = sub ? y.w : y.y;
#pragma unroll
          for (int u = 0; u < NT; ++u) {
            if (!dt[u]) continue;
            uint32_t b0, b1;
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1)
                         : "r"((unsigned)__cvta_generic_to_shared(qs_n + ((3 * half + u) * 8 + kk) * 32 + lane)));
            mma<BF>(sn[u], a0, a1, a2, a3, b0, b1);
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint4 x = ks[j * 32 + lane];
        const uint4 y = ks[(2 + j) * 32 + lane];
        const uint32_t xs[4] = {x.x, x.y, x.z, x.w};
        const uint32_t ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int kk = 4 * j + sub;
          const uint32_t a0 = place2(xs[sub], xs[sub], psel(0, 1)), a2 = place2(xs[sub], xs[sub], psel(2, 3));
          const uint32_t a1 = place2(ys[sub], ys[sub], psel(0, 1)), a3 = place2(ys[sub], ys[sub], psel(2, 3));
#pragma unroll
          for (int u = 0; u < NT; ++u) {
            if (!dt[u]) continue;
            uint32_t b0, b1;
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1)
                         : "r"((unsigned)__cvta_generic_to_shared(qs_n + ((3 * half + u) * 8 + kk) * 32 + lane)));
            mma<BF>(sn[u], a0, a1, a2, a3, b0, b1);
          }
        }
      }
    }
  };
  auto rest = [&](int kt, int cur, auto edge_c) {
    constexpr bool EDGE = decltype(edge_c)::value;
    if (!dt[0]) return;
    const bool all_pooled = !EDGE && (kt >= sink_tok);
    const float add = all_pooled ? log2_c : 0.f;
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (!dt[u]) continue;
      const float ua = ma[u] == -INFINITY ? 0.f : ma[u];
      const float ub = mb[u] == -INFINITY ? 0.f : mb[u];
      sn[u][0] = fmaf(sn[u][0], sc, add - ua), sn[u][1] = fmaf(sn[u][1], sc, add - ub);
      sn[u][2] = fmaf(sn[u][2], sc, add - ua), sn[u][3] = fmaf(sn[u][3], sc, add - ub);
    }
    if (!all_pooled) {
      const int k0 = kt + gr, k1 = k0 + 8;
      auto fix = [&](float& v, int col, int key) {
        if (col >= NC || key >= n_coarse) v = -INFINITY;
        else if (key >= sink_tok) v += log2_c;
      };
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        const int c0 = col_base + 8 * u;
        fix(sn[u][0], c0 + ca, k0), fix(sn[u][1], c0 + cb, k0);
        fix(sn[u][2], c0 + ca, k1), fix(sn[u][3], c0 + cb, k1);
      }
    }
    {
      float ta[NT], tb[NT];
      bool trig = false;
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        ta[u] = ma[u] == -INFINITY ? -INFINITY : kTau, tb[u] = mb[u] == -INFINITY ? -INFINITY : kTau;
        trig = trig || (dt[u] && (sn[u][0] > ta[u] || sn[u][2] > ta[u] || sn[u][1] > tb[u] || sn[u][3] > tb[u]));
      }
      if (__any_sync(0xffffffffu, trig)) {
#pragma unroll
        for (int u = 0; u < NT; ++u) {
          if (!dt[u]) continue;
          float xa = fmaxf(sn[u][0], sn[u][2]), xb = fmaxf(sn[u][1], sn[u][3]);
#pragma unroll
          for (int sh = 4; sh < 32; sh <<= 1) {
            xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, sh));
            xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, sh));
          }
          if (xa > ta[u]) {
            const float f = ma[u] == -INFINITY ? 0.f : ex2(-xa);
            ma[u] = (ma[u] == -INFINITY ? 0.f : ma[u]) + xa, la[u] *= f, sn[u][0] -= xa, sn[u][2] -= xa;
#pragma unroll
            for (int i = 0; i < 8; ++i) on[u][i][0] *= f, on[u][i][2] *= f;
          }
          if (xb > tb[u]) {
            const float f = mb[u] == -INFINITY ? 0.f : ex2(-xb);
            mb[u] = (mb[u] == -INFINITY ? 0.f : mb[u]) + xb, lb[u] *= f, sn[u][1] -= xb, sn[u][3] -= xb;
#pragma unroll
            for (int i = 0; i < 8; ++i) on[u][i][1] *= f, on[u][i][3] *= f;
          }
        }
      }
    }
    uint32_t pb0[NT], pb1[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      pb0[u] = pb1[u] = 0;
      if (!dt[u]) continue;
      const float pn0 = ex2(sn[u][0]), pn1 = ex2(sn[u][1]), pn2 = ex2(sn[u][2]), pn3 = ex2(sn[u][3]);
      la[u] += pn0 + pn2, lb[u] += pn1 + pn3;
      const uint32_t plo = pack2<BF>(pn0, pn1), phi = pack2<BF>(pn2, pn3);
      const uint32_t alo = __shfl_sync(0xffffffffu, plo, src), blo = __shfl_sync(0xffffffffu, plo, src + 4);
      const uint32_t ahi = __shfl_sync(0xffffffffu, phi, src), bhi = __shfl_sync(0xffffffffu, phi, src + 4);
      pb0[u] = __byte_perm(alo, blo, psl), pb1[u] = __byte_perm(ahi, bhi, psl);
    }
    const uint4* vs = kv_sm + (((pair * 2 + cur) * 2 + 1) * 8) * 32;
    const int kv0 = kt + 2 * tq;
    const bool z0 = EDGE && (kv0 >= n_coarse), z1 = EDGE && (kv0 + 1 >= n_coarse);
    const bool z8 = EDGE && (kv0 + 8 >= n_coarse), z9 = EDGE && (kv0 + 9 >= n_coarse);
    const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (!F8) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 r0 = z0 ? zz : vs[(0 + i) * 32 + lane];
        const uint4 r1 = z1 ? zz : vs[(2 + i) * 32 + lane];
        const uint4 r8 = z8 ? zz : vs[(4 + i) * 32 + lane];
        const uint4 r9 = z9 ? zz : vs[(6 + i) * 32 + lane];
        const uint32_t x0[4] = {r0.x, r0.y, r0.z, r0.w};
        const uint32_t x1[4] = {r1.x, r1.y, r1.z, r1.w};
        const uint32_t x8[4] = {r8.x, r8.y, r8.z, r8.w};
        const uint32_t x9[4] = {r9.x, r9.y, r9.z, r9.w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int b = 4 * i + jj;
          const uint32_t lo01 = __byte_perm(x0[jj], x1[jj], 0x5410u), hi01 = __byte_perm(x0[jj], x1[jj], 0x7632u);
          const uint32_t lo89 = __byte_perm(x8[jj], x9[jj], 0x5410u), hi89 = __byte_perm(x8[jj], x9[jj], 0x7632u);
#pragma unroll
          for (int u = 0; u < NT; ++u)
            if (dt[u]) mma<BF>(on[u][b], lo01, hi01, lo89, hi89, pb0[u], pb1[u]);
        }
      }
    } else {
      const uint4 r0 = z0 ? zz : vs[0 * 32 + lane];
      const uint4 r1 = z1 ? zz : vs[1 * 32 + lane];
      const uint4 r8 = z8 ? zz : vs[2 * 32 + lane];
      const uint4 r9 = z9 ? zz : vs[3 * 32 + lane];
      const uint32_t x0[4] = {r0.x, r0.y, r0.z, r0.w};
      const uint32_t x1[4] = {r1.x, r1.y, r1.z, r1.w};
      const uint32_t x8[4] = {r8.x, r8.y, r8.z, r8.w};
      const uint32_t x9[4] = {r9.x, r9.y, r9.z, r9.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int b = 2 * i + hh;
          const uint32_t lo01 = place2(x0[i], x1[i], psel(2 * hh, 4 + 2 * hh));
          const uint32_t hi01 = place2(x0[i], x1[i], psel(2 * hh + 1, 5 + 2 * hh));
          const uint32_t lo89 = place2(x8[i], x9[i], psel(2 * hh, 4 + 2 * hh));
          const uint32_t hi89 = place2(x8[i], x9[i], psel(2 * hh + 1, 5 + 2 * hh));
#pragma unroll
          for (int u = 0; u < NT; ++u)
            if (dt[u]) mma<BF>(on[u][b], lo01, hi01, lo89, hi89, pb0[u], pb1[u]);
        }
      }
    }
  };
  auto flush = [&](int ci) {
    float sa[NT], sb[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      sa[u] = la[u], sb[u] = lb[u];
      if (!dt[u]) continue;
#pragma unroll
      for (int sh = 4; sh < 32; sh <<= 1) {
        sa[u] += __shfl_xor_sync(0xffffffffu, sa[u], sh);
        sb[u] += __shfl_xor_sync(0xffffffffu, sb[u], sh);
      }
    }
    const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks + ci;
    float* st = reinterpret_cast<float*>(smem + kQsBytes16 + kKvPipeBytes16 + pair * kStageBytes);
    const int nc_half = min(24, max(0, NC - col_base));
    auto write_half = [&]() {
      if (nc_half <= 0) return;
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        const int cu = 8 * u + ca, cv = 8 * u + cb;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          st[cu * kD + dimn(b, gr)] = on[u][b][0], st[cu * kD + dimn(b, gr) + 1] = on[u][b][2];
          st[cv * kD + dimn(b, gr)] = on[u][b][1], st[cv * kD + dimn(b, gr) + 1] = on[u][b][3];
        }
      }
      __syncwarp();
      float4* dst = reinterpret_cast<float4*>(p.o_part + (pbase * NCs + col_base) * kD);
      const float4* sv = reinterpret_cast<const float4*>(st);
      for (int i = lane; i < nc_half * (kD / 4); i += 32) dst[i] = sv[i];
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        const int gca = col_base + 8 * u + ca, gcb = col_base + 8 * u + cb;
        if (gr == 0 && gca < NC) p.ml_part[pbase * NCs + gca] = make_float2(ma[u], sa[u]);
        if (gr == 0 && gcb < NC) p.ml_part[pbase * NCs + gcb] = make_float2(mb[u], sb[u]);
      }
      __syncwarp();
    };
    if (half == 0) write_half();
    bar_pair(pair);
    if (half == 1) write_half();
    bar_pair(pair);
#pragma unroll
    for (int u = 0; u < NT; ++u) {
#pragma unroll
      for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
      ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
    }
  };

  int stage = 0;
  bool have_pref = false;
  seek(i0 + pair);
  if (lci < i1) {
    load_half();
    advance();
    store_half(stage);
    bar_pair(pair);
    if (lci < i1) {
      load_half();
      advance();
      have_pref = true;
    }
  }
  for (int ci = i0 + pair; ci < i1; ci += kNP16) {
    int st_lo, nst;
    wsteps(ci, st_lo, nst);
    for (int it = 0; it < nst; ++it) {
      const int cur = stage;
      const int nxt = stage ^ 1;
      qk(cur);
      const int kt = st_lo + it * 16;
      if (kt + 15 < n_coarse) rest(kt, cur, std::false_type{});
      else rest(kt, cur, std::true_type{});
      if (have_pref) {
        store_half(nxt);
        bar_pair(pair);
        if (lci < i1) {
          load_half();
          advance();
        } else {
          have_pref = false;
        }
        stage = nxt;
      }
    }
    flush(ci);
  }
}

// Local phase (1 <= R <= 8): attends to exact local keys [loc_lo .. pos] in persistent 2-page ring, writing partials
// at indices [nch_c .. nch_c + nch_l - 1]. Below `w_loc`: `nch_c == 0, loc_lo == 0, cs == 10` (bit-exact with stock).
template <int KV, bool WIDE>
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_local_kernel(DecodeParams tp) {
  using namespace da;
  constexpr bool QS = WIDE;
  constexpr int NT = WIDE ? 3 : 1;
  constexpr bool F8 = (KV == KV_E4M3);
  constexpr bool BF = !F8;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = tp.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3, w = threadIdx.x >> 5;
  const int R = p.nrows ? p.nrows[s] : p.R, NC = kG * R, NCs = kG * p.R;
  bool dt[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) dt[u] = 8 * u < NC;
  const int pos0 = p.ctx[s], qlast = pos0 + R - 1;
  const int end_g = calc_end_g(pos0, tp.w_loc, tp.chunk_size);
  const int n_coarse = calc_coarse_count(end_g, tp.chunk_size, tp.sink_tokens);
  const int nch_c = coarse_chunks(n_coarse);
  const int k_lo = end_g * tp.chunk_size;
  const int cs = local_chunk_shift(pos0, tp.w_loc);
  const int c_first = k_lo >> cs, nch = (qlast >> cs) - c_first + 1;
  const int i0 = (int)((long long)blockIdx.x * nch / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * nch / gridDim.x);
  if (i0 >= i1) return;

  const int row0 = p.row0[s];
  const int rs = p.row_stride;
  const int pmask = (1 << p.page_shift) - 1;
  auto wsteps = [&](int ci, int& st, int& n) {
    const int clo = (c_first + ci) << cs;
    const int a_lo = max(clo, k_lo), a_hi = min(clo + (1 << cs) - 1, qlast);
    st = a_lo & ~15;
    n = a_hi >= a_lo ? ((a_hi - st) >> 4) + 1 : 0;
  };
  auto ptr_for = [&](int st, const uint8_t*& kq, const uint8_t*& vq) {
    const int page = p.page_table[(size_t)s * p.pt_stride + (st >> p.page_shift)];
    const long long off = (long long)page * p.page_stride + (long long)g * p.head_stride + (long long)(st & pmask) * rs;
    kq = p.k + off + gr * rs + (F8 ? tq * 32 : tq * 16);
    vq = p.v + off + 2 * tq * rs + gr * 16;
  };
  const uint8_t* kp = nullptr;
  const uint8_t* vp = nullptr;

  const uint16_t* qbase = p.q + ((size_t)row0 * kHq + g * kG) * kD;
  auto qrow = [&](int col) -> const uint16_t* {
    const int cc = col < NC ? col : 0;
    return qbase + ((size_t)(cc / kG) * kHq + cc % kG) * kD;
  };
  uint32_t qn[NT][8][2];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
    const uint16_t* r = qrow(8 * u + gr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if constexpr (!F8) {
        const uint4 v = *reinterpret_cast<const uint4*>(r + j * 32 + tq * 8);
        qn[u][2 * j][0] = v.x, qn[u][2 * j][1] = v.y, qn[u][2 * j + 1][0] = v.z, qn[u][2 * j + 1][1] = v.w;
      } else {
        const uint4 v = *reinterpret_cast<const uint4*>(r + tq * 32 + j * 8);
        qn[u][2 * j][0] = bf2_to_h2(v.x), qn[u][2 * j][1] = bf2_to_h2(v.y);
        qn[u][2 * j + 1][0] = bf2_to_h2(v.z), qn[u][2 * j + 1][1] = bf2_to_h2(v.w);
      }
    }
  }
  uint2* qs_n = reinterpret_cast<uint2*>(smem);
  if constexpr (QS) {
#pragma unroll
    for (int u = 0; u < NT; ++u)
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        if ((kk & 3) == w) qs_n[(u * 8 + kk) * 32 + lane] = make_uint2(qn[u][kk][0], qn[u][kk][1]);
    __syncthreads();
  }
  const int ca = 2 * tq, cb = ca + 1;
  const int extent = p.extent;
  const float sc = p.sc;

  float on[NT][8][4];
  float ma[NT], mb[NT], la[NT], lb[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
    ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
  }
  const int src = tq * 8 + (gr >> 1);
  const uint32_t psl = (gr & 1) ? 0x7632u : 0x5410u;

  uint4 kr[2][F8 ? 2 : 4];
  uint4 vr[4][F8 ? 1 : 2];
  auto load_k = [&]() {
#pragma unroll
    for (int j = 0; j < (F8 ? 2 : 4); ++j) {
      kr[0][j] = ldg16(kp + j * (F8 ? 16 : 64));
      kr[1][j] = ldg16(kp + 8 * rs + j * (F8 ? 16 : 64));
    }
  };
  auto load_v = [&]() {
#pragma unroll
    for (int i = 0; i < (F8 ? 1 : 2); ++i) {
      vr[0][i] = ldg16(vp + i * 128);
      vr[1][i] = ldg16(vp + rs + i * 128);
      vr[2][i] = ldg16(vp + 8 * rs + i * 128);
      vr[3][i] = ldg16(vp + 9 * rs + i * 128);
    }
  };
  int lci = i0 + w, lj = 0, lnst = 0, lst = 0;
  auto seek = [&](int ci) {
    for (lci = ci; lci < i1; lci += kNW) {
      wsteps(lci, lst, lnst);
      if (lnst > 0) break;
    }
    lj = 0;
    if (lci < i1) ptr_for(lst, kp, vp);
  };
  auto advance = [&]() {
    if (++lj < lnst) {
      const int key = lst + 16 * lj;
      if ((key & pmask) == 0) ptr_for(key, kp, vp);
      else kp += 16 * rs, vp += 16 * rs;
    } else {
      seek(lci + kNW);
    }
  };
  auto dimn = [&](int b, int rowg) { return F8 ? rowg * 16 + 2 * b : (b >> 2) * 64 + rowg * 8 + 2 * (b & 3); };
  float sn[NT][4];
  auto qk = [&]() {
#pragma unroll
    for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      uint32_t a0, a1, a2, a3;
      if constexpr (!F8) {
        const uint4& x = kr[0][kk >> 1];
        const uint4& y = kr[1][kk >> 1];
        a0 = (kk & 1) ? x.z : x.x, a2 = (kk & 1) ? x.w : x.y;
        a1 = (kk & 1) ? y.z : y.x, a3 = (kk & 1) ? y.w : y.y;
      } else {
        const uint4& x = kr[0][kk >> 2];
        const uint4& y = kr[1][kk >> 2];
        const uint32_t wx = (kk & 3) == 0 ? x.x : (kk & 3) == 1 ? x.y : (kk & 3) == 2 ? x.z : x.w;
        const uint32_t wy = (kk & 3) == 0 ? y.x : (kk & 3) == 1 ? y.y : (kk & 3) == 2 ? y.z : y.w;
        a0 = place2(wx, wx, psel(0, 1)), a2 = place2(wx, wx, psel(2, 3));
        a1 = place2(wy, wy, psel(0, 1)), a3 = place2(wy, wy, psel(2, 3));
      }
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        uint32_t b0 = qn[u][kk][0], b1 = qn[u][kk][1];
        if constexpr (QS)
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1)
                       : "r"((unsigned)__cvta_generic_to_shared(qs_n + (u * 8 + kk) * 32 + lane)));
        mma<BF>(sn[u], a0, a1, a2, a3, b0, b1);
      }
    }
  };
  auto rest = [&](int kt, auto edge_c) {
    constexpr bool EDGE = decltype(edge_c)::value;
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (!dt[u]) continue;
      const float ua = ma[u] == -INFINITY ? 0.f : ma[u], ub = mb[u] == -INFINITY ? 0.f : mb[u];
      sn[u][0] = fmaf(sn[u][0], sc, -ua), sn[u][1] = fmaf(sn[u][1], sc, -ub);
      sn[u][2] = fmaf(sn[u][2], sc, -ua), sn[u][3] = fmaf(sn[u][3], sc, -ub);
    }
    const bool near = pos0 - kt < extent + 15;
    const bool full = (kt >= k_lo) && (kt + 15 <= pos0);
    if (near || !full) {
      auto cpos = [&](int col) { return col < NC ? pos0 + col / kG : -1; };
      auto reloff = [&](int col) -> int {
        const int cc = col < NC ? col : 0;
        return (int)((((size_t)row0 + cc / kG) * kHq + g * kG + cc % kG) * extent);
      };
      auto fix = [&](float& v, int pc, int key, int roff) {
        const int d = pc - key;
        if (pc >= 0 && d >= 0 && d < extent && key >= k_lo) v = fmaf(bf2f(__ldg(p.rel + roff + d)), kLog2e, v);
        const bool vis = pc >= 0 && d >= 0 && key >= k_lo;
        v = vis ? v : -INFINITY;
      };
      const int k0 = kt + gr, k1 = k0 + 8;
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        const int pa = cpos(8 * u + ca), pb = cpos(8 * u + cb), ra = reloff(8 * u + ca), rb = reloff(8 * u + cb);
        fix(sn[u][0], pa, k0, ra), fix(sn[u][1], pb, k0, rb), fix(sn[u][2], pa, k1, ra), fix(sn[u][3], pb, k1, rb);
      }
    }
    {
      float ta[NT], tb[NT];
      bool trig = false;
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        ta[u] = ma[u] == -INFINITY ? -INFINITY : kTau, tb[u] = mb[u] == -INFINITY ? -INFINITY : kTau;
        trig = trig || (dt[u] && (sn[u][0] > ta[u] || sn[u][2] > ta[u] || sn[u][1] > tb[u] || sn[u][3] > tb[u]));
      }
      if (__any_sync(0xffffffffu, trig)) {
#pragma unroll
        for (int u = 0; u < NT; ++u) {
          if (!dt[u]) continue;
          float xa = fmaxf(sn[u][0], sn[u][2]), xb = fmaxf(sn[u][1], sn[u][3]);
#pragma unroll
          for (int sh = 4; sh < 32; sh <<= 1) {
            xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, sh));
            xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, sh));
          }
          if (xa > ta[u]) {
            const float f = ma[u] == -INFINITY ? 0.f : ex2(-xa);
            ma[u] = (ma[u] == -INFINITY ? 0.f : ma[u]) + xa, la[u] *= f, sn[u][0] -= xa, sn[u][2] -= xa;
#pragma unroll
            for (int i = 0; i < 8; ++i) on[u][i][0] *= f, on[u][i][2] *= f;
          }
          if (xb > tb[u]) {
            const float f = mb[u] == -INFINITY ? 0.f : ex2(-xb);
            mb[u] = (mb[u] == -INFINITY ? 0.f : mb[u]) + xb, lb[u] *= f, sn[u][1] -= xb, sn[u][3] -= xb;
#pragma unroll
            for (int i = 0; i < 8; ++i) on[u][i][1] *= f, on[u][i][3] *= f;
          }
        }
      }
    }
    uint32_t pb0[NT], pb1[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      pb0[u] = pb1[u] = 0;
      if (!dt[u]) continue;
      const float pn0 = ex2(sn[u][0]), pn1 = ex2(sn[u][1]), pn2 = ex2(sn[u][2]), pn3 = ex2(sn[u][3]);
      la[u] += pn0 + pn2, lb[u] += pn1 + pn3;
      const uint32_t plo = pack2<BF>(pn0, pn1), phi = pack2<BF>(pn2, pn3);
      const uint32_t alo = __shfl_sync(0xffffffffu, plo, src), blo = __shfl_sync(0xffffffffu, plo, src + 4);
      const uint32_t ahi = __shfl_sync(0xffffffffu, phi, src), bhi = __shfl_sync(0xffffffffu, phi, src + 4);
      pb0[u] = __byte_perm(alo, blo, psl), pb1[u] = __byte_perm(ahi, bhi, psl);
    }
    if constexpr (EDGE) {
      const int kv0 = kt + 2 * tq;
      const bool z0 = kv0 < k_lo || kv0 > qlast, z1 = kv0 + 1 < k_lo || kv0 + 1 > qlast;
      const bool z8 = kv0 + 8 < k_lo || kv0 + 8 > qlast, z9 = kv0 + 9 < k_lo || kv0 + 9 > qlast;
      const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int i = 0; i < (F8 ? 1 : 2); ++i) {
        if (z0) vr[0][i] = zz;
        if (z1) vr[1][i] = zz;
        if (z8) vr[2][i] = zz;
        if (z9) vr[3][i] = zz;
      }
    }
    if constexpr (!F8) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t x0[4] = {vr[0][i].x, vr[0][i].y, vr[0][i].z, vr[0][i].w};
        const uint32_t x1[4] = {vr[1][i].x, vr[1][i].y, vr[1][i].z, vr[1][i].w};
        const uint32_t x8[4] = {vr[2][i].x, vr[2][i].y, vr[2][i].z, vr[2][i].w};
        const uint32_t x9[4] = {vr[3][i].x, vr[3][i].y, vr[3][i].z, vr[3][i].w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int b = 4 * i + jj;
          const uint32_t lo01 = __byte_perm(x0[jj], x1[jj], 0x5410u), hi01 = __byte_perm(x0[jj], x1[jj], 0x7632u);
          const uint32_t lo89 = __byte_perm(x8[jj], x9[jj], 0x5410u), hi89 = __byte_perm(x8[jj], x9[jj], 0x7632u);
#pragma unroll
          for (int u = 0; u < NT; ++u)
            if (dt[u]) mma<BF>(on[u][b], lo01, hi01, lo89, hi89, pb0[u], pb1[u]);
        }
      }
    } else {
      const uint32_t x0[4] = {vr[0][0].x, vr[0][0].y, vr[0][0].z, vr[0][0].w};
      const uint32_t x1[4] = {vr[1][0].x, vr[1][0].y, vr[1][0].z, vr[1][0].w};
      const uint32_t x8[4] = {vr[2][0].x, vr[2][0].y, vr[2][0].z, vr[2][0].w};
      const uint32_t x9[4] = {vr[3][0].x, vr[3][0].y, vr[3][0].z, vr[3][0].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int b = 2 * i + hh;
          const uint32_t lo01 = place2(x0[i], x1[i], psel(2 * hh, 4 + 2 * hh));
          const uint32_t hi01 = place2(x0[i], x1[i], psel(2 * hh + 1, 5 + 2 * hh));
          const uint32_t lo89 = place2(x8[i], x9[i], psel(2 * hh, 4 + 2 * hh));
          const uint32_t hi89 = place2(x8[i], x9[i], psel(2 * hh + 1, 5 + 2 * hh));
#pragma unroll
          for (int u = 0; u < NT; ++u)
            if (dt[u]) mma<BF>(on[u][b], lo01, hi01, lo89, hi89, pb0[u], pb1[u]);
        }
      }
    }
  };
  auto flush = [&](int ci) {
    float sa[NT], sb[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      sa[u] = la[u], sb[u] = lb[u];
      if (!dt[u]) continue;
#pragma unroll
      for (int sh = 4; sh < 32; sh <<= 1) {
        sa[u] += __shfl_xor_sync(0xffffffffu, sa[u], sh);
        sb[u] += __shfl_xor_sync(0xffffffffu, sb[u], sh);
      }
    }
    const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks + (nch_c + ci);
    float* st = reinterpret_cast<float*>(smem + kQsBytes + w * kStageBytes);
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (!dt[u]) continue;
      const int cu = 8 * u + ca, cv = 8 * u + cb;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        st[cu * kD + dimn(b, gr)] = on[u][b][0], st[cu * kD + dimn(b, gr) + 1] = on[u][b][2];
        st[cv * kD + dimn(b, gr)] = on[u][b][1], st[cv * kD + dimn(b, gr) + 1] = on[u][b][3];
      }
    }
    __syncwarp();
    float4* dst = reinterpret_cast<float4*>(p.o_part + pbase * NCs * kD);
    const float4* sv = reinterpret_cast<const float4*>(st);
    for (int i = lane; i < NC * (kD / 4); i += 32) dst[i] = sv[i];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (gr == 0 && 8 * u + ca < NC) p.ml_part[pbase * NCs + 8 * u + ca] = make_float2(ma[u], sa[u]);
      if (gr == 0 && 8 * u + cb < NC) p.ml_part[pbase * NCs + 8 * u + cb] = make_float2(mb[u], sb[u]);
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < NT; ++u) {
#pragma unroll
      for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
      ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
    }
  };
  seek(i0 + w);
  if (lci < i1) {
    load_k();
    load_v();
    advance();
  }
  for (int ci = i0 + w; ci < i1; ci += kNW) {
    int st_lo, nst;
    wsteps(ci, st_lo, nst);
    for (int it = 0; it < nst; ++it) {
      qk();
      if (lci < i1) load_k();
      const int kt = st_lo + it * 16;
      if (kt >= k_lo && kt + 15 <= pos0) rest(kt, std::false_type{});
      else rest(kt, std::true_type{});
      if (lci < i1) {
        load_v();
        advance();
      }
    }
    flush(ci);
  }
}

// Local phase (9 <= R <= 16, single-pass 2-warp-pair smem pipe matching da::decode_attn_kernel16).
template <int KV>
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_local_kernel16(DecodeParams tp) {
  using namespace da;
  constexpr int NT = 3;
  constexpr bool F8 = (KV == KV_E4M3);
  constexpr bool BF = !F8;
  constexpr int kPrefN = F8 ? 4 : 8;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = tp.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3, w = threadIdx.x >> 5;
  const int pair = w >> 1, half = w & 1;
  const int col_base = half * 24;
  const int R = p.nrows ? p.nrows[s] : p.R, NC = kG * R, NCs = kG * p.R;
  bool dt[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) dt[u] = (col_base + 8 * u) < NC;
  const int pos0 = p.ctx[s], qlast = pos0 + R - 1;
  const int end_g = calc_end_g(pos0, tp.w_loc, tp.chunk_size);
  const int n_coarse = calc_coarse_count(end_g, tp.chunk_size, tp.sink_tokens);
  const int nch_c = coarse_chunks(n_coarse);
  const int k_lo = end_g * tp.chunk_size;
  const int cs = local_chunk_shift(pos0, tp.w_loc);
  const int c_first = k_lo >> cs, nch = (qlast >> cs) - c_first + 1;
  const int i0 = (int)((long long)blockIdx.x * nch / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * nch / gridDim.x);
  if (i0 >= i1) return;

  const int row0 = p.row0[s];
  const int rs = p.row_stride;
  const int pmask = (1 << p.page_shift) - 1;
  auto wsteps = [&](int ci, int& st, int& n) {
    const int clo = (c_first + ci) << cs;
    const int a_lo = max(clo, k_lo), a_hi = min(clo + (1 << cs) - 1, qlast);
    st = a_lo & ~15;
    n = a_hi >= a_lo ? ((a_hi - st) >> 4) + 1 : 0;
  };
  auto ptr_for = [&](int st, const uint8_t*& kq, const uint8_t*& vq) {
    const int page = p.page_table[(size_t)s * p.pt_stride + (st >> p.page_shift)];
    const long long off = (long long)page * p.page_stride + (long long)g * p.head_stride + (long long)(st & pmask) * rs;
    kq = p.k + off + gr * rs + (F8 ? tq * 32 : tq * 16);
    vq = p.v + off + 2 * tq * rs + gr * 16;
  };
  auto bar_pair = [&](int pr) { asm volatile("bar.sync %0, 64;" ::"r"(pr + 1) : "memory"); };

  const uint16_t* qbase = p.q + ((size_t)row0 * kHq + g * kG) * kD;
  auto qrow = [&](int col) -> const uint16_t* {
    const int cc = col < NC ? col : 0;
    return qbase + ((size_t)(cc / kG) * kHq + cc % kG) * kD;
  };
  uint2* qs_n = reinterpret_cast<uint2*>(smem);
#pragma unroll
  for (int u = 0; u < NT; ++u) {
    const uint16_t* r = qrow(col_base + 8 * u + gr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t b00, b01, b10, b11;
      if constexpr (!F8) {
        const uint4 v = *reinterpret_cast<const uint4*>(r + j * 32 + tq * 8);
        b00 = v.x, b01 = v.y, b10 = v.z, b11 = v.w;
      } else {
        const uint4 v = *reinterpret_cast<const uint4*>(r + tq * 32 + j * 8);
        b00 = bf2_to_h2(v.x), b01 = bf2_to_h2(v.y);
        b10 = bf2_to_h2(v.z), b11 = bf2_to_h2(v.w);
      }
      const int tu = 3 * half + u;
      if (pair == 0) qs_n[(tu * 8 + 2 * j) * 32 + lane] = make_uint2(b00, b01);
      else qs_n[(tu * 8 + 2 * j + 1) * 32 + lane] = make_uint2(b10, b11);
    }
  }
  __syncthreads();

  uint4* kv_sm = reinterpret_cast<uint4*>(smem + kQsBytes16);
  const int ca = 2 * tq, cb = ca + 1;
  const int extent = p.extent;
  const float sc = p.sc;
  const int src = tq * 8 + (gr >> 1);
  const uint32_t psl = (gr & 1) ? 0x7632u : 0x5410u;

  float on[NT][8][4];
  float ma[NT], mb[NT], la[NT], lb[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
    ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
  }

  const uint8_t* kp = nullptr;
  const uint8_t* vp = nullptr;
  uint4 pref[kPrefN];
  auto load_half = [&]() {
    if (half == 0) {
#pragma unroll
      for (int j = 0; j < (F8 ? 2 : 4); ++j) {
        pref[j] = ldg16(kp + j * (F8 ? 16 : 64));
        pref[(F8 ? 2 : 4) + j] = ldg16(kp + 8 * rs + j * (F8 ? 16 : 64));
      }
    } else {
#pragma unroll
      for (int i = 0; i < (F8 ? 1 : 2); ++i) {
        pref[i] = ldg16(vp + i * 128);
        pref[(F8 ? 1 : 2) + i] = ldg16(vp + rs + i * 128);
        pref[(F8 ? 2 : 4) + i] = ldg16(vp + 8 * rs + i * 128);
        pref[(F8 ? 3 : 6) + i] = ldg16(vp + 9 * rs + i * 128);
      }
    }
  };
  auto store_half = [&](int stg) {
    uint4* dst = kv_sm + (((pair * 2 + stg) * 2 + half) * 8) * 32;
#pragma unroll
    for (int m = 0; m < kPrefN; ++m) dst[m * 32 + lane] = pref[m];
  };

  int lci = i0 + pair, lj = 0, lnst = 0, lst = 0;
  auto seek = [&](int ci) {
    for (lci = ci; lci < i1; lci += kNP16) {
      wsteps(lci, lst, lnst);
      if (lnst > 0) break;
    }
    lj = 0;
    if (lci < i1) ptr_for(lst, kp, vp);
  };
  auto advance = [&]() {
    if (++lj < lnst) {
      const int key = lst + 16 * lj;
      if ((key & pmask) == 0) ptr_for(key, kp, vp);
      else kp += 16 * rs, vp += 16 * rs;
    } else {
      seek(lci + kNP16);
    }
  };
  auto dimn = [&](int b, int rowg) { return F8 ? rowg * 16 + 2 * b : (b >> 2) * 64 + rowg * 8 + 2 * (b & 3); };

  float sn[NT][4];
  auto qk = [&](int cur) {
    const uint4* ks = kv_sm + (((pair * 2 + cur) * 2 + 0) * 8) * 32;
#pragma unroll
    for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
    if constexpr (!F8) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 x = ks[j * 32 + lane];
        const uint4 y = ks[(4 + j) * 32 + lane];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int kk = 2 * j + sub;
          const uint32_t a0 = sub ? x.z : x.x, a2 = sub ? x.w : x.y;
          const uint32_t a1 = sub ? y.z : y.x, a3 = sub ? y.w : y.y;
#pragma unroll
          for (int u = 0; u < NT; ++u) {
            if (!dt[u]) continue;
            uint32_t b0, b1;
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1)
                         : "r"((unsigned)__cvta_generic_to_shared(qs_n + ((3 * half + u) * 8 + kk) * 32 + lane)));
            mma<BF>(sn[u], a0, a1, a2, a3, b0, b1);
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint4 x = ks[j * 32 + lane];
        const uint4 y = ks[(2 + j) * 32 + lane];
        const uint32_t xs[4] = {x.x, x.y, x.z, x.w};
        const uint32_t ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int kk = 4 * j + sub;
          const uint32_t a0 = place2(xs[sub], xs[sub], psel(0, 1)), a2 = place2(xs[sub], xs[sub], psel(2, 3));
          const uint32_t a1 = place2(ys[sub], ys[sub], psel(0, 1)), a3 = place2(ys[sub], ys[sub], psel(2, 3));
#pragma unroll
          for (int u = 0; u < NT; ++u) {
            if (!dt[u]) continue;
            uint32_t b0, b1;
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1)
                         : "r"((unsigned)__cvta_generic_to_shared(qs_n + ((3 * half + u) * 8 + kk) * 32 + lane)));
            mma<BF>(sn[u], a0, a1, a2, a3, b0, b1);
          }
        }
      }
    }
  };
  auto rest = [&](int kt, int cur, auto edge_c) {
    constexpr bool EDGE = decltype(edge_c)::value;
    if (!dt[0]) return;
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (!dt[u]) continue;
      const float ua = ma[u] == -INFINITY ? 0.f : ma[u], ub = mb[u] == -INFINITY ? 0.f : mb[u];
      sn[u][0] = fmaf(sn[u][0], sc, -ua), sn[u][1] = fmaf(sn[u][1], sc, -ub);
      sn[u][2] = fmaf(sn[u][2], sc, -ua), sn[u][3] = fmaf(sn[u][3], sc, -ub);
    }
    const bool near = pos0 - kt < extent + 15;
    const bool full = (kt >= k_lo) && (kt + 15 <= pos0);
    if (near || !full) {
      auto cpos = [&](int col) { return col < NC ? pos0 + col / kG : -1; };
      auto reloff = [&](int col) -> int {
        const int cc = col < NC ? col : 0;
        return (int)((((size_t)row0 + cc / kG) * kHq + g * kG + cc % kG) * extent);
      };
      auto fix = [&](float& v, int pc, int key, int roff) {
        const int d = pc - key;
        if (pc >= 0 && d >= 0 && d < extent && key >= k_lo) v = fmaf(bf2f(__ldg(p.rel + roff + d)), kLog2e, v);
        const bool vis = pc >= 0 && d >= 0 && key >= k_lo;
        v = vis ? v : -INFINITY;
      };
      const int k0 = kt + gr, k1 = k0 + 8;
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        const int c0 = col_base + 8 * u;
        const int pa = cpos(c0 + ca), pb = cpos(c0 + cb), ra = reloff(c0 + ca), rb = reloff(c0 + cb);
        fix(sn[u][0], pa, k0, ra), fix(sn[u][1], pb, k0, rb), fix(sn[u][2], pa, k1, ra), fix(sn[u][3], pb, k1, rb);
      }
    }
    {
      float ta[NT], tb[NT];
      bool trig = false;
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        ta[u] = ma[u] == -INFINITY ? -INFINITY : kTau, tb[u] = mb[u] == -INFINITY ? -INFINITY : kTau;
        trig = trig || (dt[u] && (sn[u][0] > ta[u] || sn[u][2] > ta[u] || sn[u][1] > tb[u] || sn[u][3] > tb[u]));
      }
      if (__any_sync(0xffffffffu, trig)) {
#pragma unroll
        for (int u = 0; u < NT; ++u) {
          if (!dt[u]) continue;
          float xa = fmaxf(sn[u][0], sn[u][2]), xb = fmaxf(sn[u][1], sn[u][3]);
#pragma unroll
          for (int sh = 4; sh < 32; sh <<= 1) {
            xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, sh));
            xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, sh));
          }
          if (xa > ta[u]) {
            const float f = ma[u] == -INFINITY ? 0.f : ex2(-xa);
            ma[u] = (ma[u] == -INFINITY ? 0.f : ma[u]) + xa, la[u] *= f, sn[u][0] -= xa, sn[u][2] -= xa;
#pragma unroll
            for (int i = 0; i < 8; ++i) on[u][i][0] *= f, on[u][i][2] *= f;
          }
          if (xb > tb[u]) {
            const float f = mb[u] == -INFINITY ? 0.f : ex2(-xb);
            mb[u] = (mb[u] == -INFINITY ? 0.f : mb[u]) + xb, lb[u] *= f, sn[u][1] -= xb, sn[u][3] -= xb;
#pragma unroll
            for (int i = 0; i < 8; ++i) on[u][i][1] *= f, on[u][i][3] *= f;
          }
        }
      }
    }
    uint32_t pb0[NT], pb1[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      pb0[u] = pb1[u] = 0;
      if (!dt[u]) continue;
      const float pn0 = ex2(sn[u][0]), pn1 = ex2(sn[u][1]), pn2 = ex2(sn[u][2]), pn3 = ex2(sn[u][3]);
      la[u] += pn0 + pn2, lb[u] += pn1 + pn3;
      const uint32_t plo = pack2<BF>(pn0, pn1), phi = pack2<BF>(pn2, pn3);
      const uint32_t alo = __shfl_sync(0xffffffffu, plo, src), blo = __shfl_sync(0xffffffffu, plo, src + 4);
      const uint32_t ahi = __shfl_sync(0xffffffffu, phi, src), bhi = __shfl_sync(0xffffffffu, phi, src + 4);
      pb0[u] = __byte_perm(alo, blo, psl), pb1[u] = __byte_perm(ahi, bhi, psl);
    }
    const uint4* vs = kv_sm + (((pair * 2 + cur) * 2 + 1) * 8) * 32;
    const int kv0 = kt + 2 * tq;
    const bool z0 = EDGE && (kv0 < k_lo || kv0 > qlast), z1 = EDGE && (kv0 + 1 < k_lo || kv0 + 1 > qlast);
    const bool z8 = EDGE && (kv0 + 8 < k_lo || kv0 + 8 > qlast), z9 = EDGE && (kv0 + 9 < k_lo || kv0 + 9 > qlast);
    const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (!F8) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 r0 = z0 ? zz : vs[(0 + i) * 32 + lane];
        const uint4 r1 = z1 ? zz : vs[(2 + i) * 32 + lane];
        const uint4 r8 = z8 ? zz : vs[(4 + i) * 32 + lane];
        const uint4 r9 = z9 ? zz : vs[(6 + i) * 32 + lane];
        const uint32_t x0[4] = {r0.x, r0.y, r0.z, r0.w};
        const uint32_t x1[4] = {r1.x, r1.y, r1.z, r1.w};
        const uint32_t x8[4] = {r8.x, r8.y, r8.z, r8.w};
        const uint32_t x9[4] = {r9.x, r9.y, r9.z, r9.w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int b = 4 * i + jj;
          const uint32_t lo01 = __byte_perm(x0[jj], x1[jj], 0x5410u), hi01 = __byte_perm(x0[jj], x1[jj], 0x7632u);
          const uint32_t lo89 = __byte_perm(x8[jj], x9[jj], 0x5410u), hi89 = __byte_perm(x8[jj], x9[jj], 0x7632u);
#pragma unroll
          for (int u = 0; u < NT; ++u)
            if (dt[u]) mma<BF>(on[u][b], lo01, hi01, lo89, hi89, pb0[u], pb1[u]);
        }
      }
    } else {
      const uint4 r0 = z0 ? zz : vs[0 * 32 + lane];
      const uint4 r1 = z1 ? zz : vs[1 * 32 + lane];
      const uint4 r8 = z8 ? zz : vs[2 * 32 + lane];
      const uint4 r9 = z9 ? zz : vs[3 * 32 + lane];
      const uint32_t x0[4] = {r0.x, r0.y, r0.z, r0.w};
      const uint32_t x1[4] = {r1.x, r1.y, r1.z, r1.w};
      const uint32_t x8[4] = {r8.x, r8.y, r8.z, r8.w};
      const uint32_t x9[4] = {r9.x, r9.y, r9.z, r9.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int b = 2 * i + hh;
          const uint32_t lo01 = place2(x0[i], x1[i], psel(2 * hh, 4 + 2 * hh));
          const uint32_t hi01 = place2(x0[i], x1[i], psel(2 * hh + 1, 5 + 2 * hh));
          const uint32_t lo89 = place2(x8[i], x9[i], psel(2 * hh, 4 + 2 * hh));
          const uint32_t hi89 = place2(x8[i], x9[i], psel(2 * hh + 1, 5 + 2 * hh));
#pragma unroll
          for (int u = 0; u < NT; ++u)
            if (dt[u]) mma<BF>(on[u][b], lo01, hi01, lo89, hi89, pb0[u], pb1[u]);
        }
      }
    }
  };
  auto flush = [&](int ci) {
    float sa[NT], sb[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      sa[u] = la[u], sb[u] = lb[u];
      if (!dt[u]) continue;
#pragma unroll
      for (int sh = 4; sh < 32; sh <<= 1) {
        sa[u] += __shfl_xor_sync(0xffffffffu, sa[u], sh);
        sb[u] += __shfl_xor_sync(0xffffffffu, sb[u], sh);
      }
    }
    const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks + (nch_c + ci);
    float* st = reinterpret_cast<float*>(smem + kQsBytes16 + kKvPipeBytes16 + pair * kStageBytes);
    const int nc_half = min(24, max(0, NC - col_base));
    auto write_half = [&]() {
      if (nc_half <= 0) return;
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        const int cu = 8 * u + ca, cv = 8 * u + cb;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          st[cu * kD + dimn(b, gr)] = on[u][b][0], st[cu * kD + dimn(b, gr) + 1] = on[u][b][2];
          st[cv * kD + dimn(b, gr)] = on[u][b][1], st[cv * kD + dimn(b, gr) + 1] = on[u][b][3];
        }
      }
      __syncwarp();
      float4* dst = reinterpret_cast<float4*>(p.o_part + (pbase * NCs + col_base) * kD);
      const float4* sv = reinterpret_cast<const float4*>(st);
      for (int i = lane; i < nc_half * (kD / 4); i += 32) dst[i] = sv[i];
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        const int gca = col_base + 8 * u + ca, gcb = col_base + 8 * u + cb;
        if (gr == 0 && gca < NC) p.ml_part[pbase * NCs + gca] = make_float2(ma[u], sa[u]);
        if (gr == 0 && gcb < NC) p.ml_part[pbase * NCs + gcb] = make_float2(mb[u], sb[u]);
      }
      __syncwarp();
    };
    if (half == 0) write_half();
    bar_pair(pair);
    if (half == 1) write_half();
    bar_pair(pair);
#pragma unroll
    for (int u = 0; u < NT; ++u) {
#pragma unroll
      for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
      ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
    }
  };

  int stage = 0;
  bool have_pref = false;
  seek(i0 + pair);
  if (lci < i1) {
    load_half();
    advance();
    store_half(stage);
    bar_pair(pair);
    if (lci < i1) {
      load_half();
      advance();
      have_pref = true;
    }
  }
  for (int ci = i0 + pair; ci < i1; ci += kNP16) {
    int st_lo, nst;
    wsteps(ci, st_lo, nst);
    for (int it = 0; it < nst; ++it) {
      const int cur = stage;
      const int nxt = stage ^ 1;
      qk(cur);
      const int kt = st_lo + it * 16;
      if (kt >= k_lo && kt + 15 <= pos0) rest(kt, cur, std::false_type{});
      else rest(kt, cur, std::true_type{});
      if (have_pref) {
        store_half(nxt);
        bar_pair(pair);
        if (lci < i1) {
          load_half();
          advance();
        } else {
          have_pref = false;
        }
        stage = nxt;
      }
    }
    flush(ci);
  }
}

// Combine coarse [0..nch_c) + local [nch_c..nch_c+nch_l) partials in exact config B gate-then-sink epilogue.
// Grid: (3 * R, 8, n), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) combine_kernel(DecodeParams tp) {
  using namespace da;
  const Params& p = tp.da;
  const int col = blockIdx.x, g = blockIdx.y, s = blockIdx.z;
  const int R = p.nrows ? p.nrows[s] : p.R;
  if (col >= kG * R) return;
  const int d = threadIdx.x;
  const int NCs = kG * p.R;
  const int pos0 = p.ctx[s], qlast = pos0 + R - 1;
  const int end_g = calc_end_g(pos0, tp.w_loc, tp.chunk_size);
  const int n_coarse = calc_coarse_count(end_g, tp.chunk_size, tp.sink_tokens);
  const int nch = coarse_chunks(n_coarse) + local_chunks(pos0, qlast, tp.w_loc, tp.chunk_size);
  const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks;
  float M = -INFINITY;
  for (int i = 0; i < nch; ++i) M = fmaxf(M, __ldcg(&p.ml_part[(pbase + i) * NCs + col]).x);
  float L = 0.f, O = 0.f;
  for (int i = 0; i < nch; ++i) {
    const float2 ml = __ldcg(&p.ml_part[(pbase + i) * NCs + col]);
    const float f = ml.x == -INFINITY ? 0.f : ex2(ml.x - M);
    L = fmaf(ml.y, f, L);
    O = fmaf(__ldcg(&p.o_part[((pbase + i) * NCs + col) * kD + d]), f, O);
  }
  const int t = col / kG, h = g * kG + col % kG;
  const size_t row = (size_t)p.row0[s] + t;
  const float o = L > 0.f ? O / L * p.vscale : 0.f;
  const float lse = L > 0.f ? (M + __log2f(L)) * kLn2 : -INFINITY;
  const size_t oi = row * (kHq * kD) + (size_t)h * kD + d;
  float r = o * sigmoid_cfgb(bf2f(p.gate[oi]));
  r = r * sigmoid_cfgb(lse - bf2f(p.sink[row * kHq + h]));
  p.out[oi] = f2bf(r);
  if (p.out32) p.out32[oi] = o;
}

// ------------------------------------------------------------------------------------------- 4. Prefill Attention
// Coarse BF16 FAR prefill: attends to paged coarse keys [0..n_coarse-1] with +log2_c for k >= sink_tokens,
// merging into the shared pfa::Params ws/cnt workspace alongside prefill_local_kernel<0>.
template <int KV>
__global__ void __launch_bounds__(128, 2) prefill_coarse_kernel(const PrefillParams tp) {
  using namespace pfa;
  constexpr bool F8 = (KV == da::KV_E4M3);
  constexpr int NW = 4, MT = 2, NT = NW * 32, BR = NW * 16 * MT, BK = 64, DCH8 = kD / 16;
  const Params& p = tp.pfa;
  extern __shared__ __align__(128) unsigned char smem_raw[];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g_lane = lane >> 2, t4 = lane & 3;
  const int g = blockIdx.y;
  const int4 it = p.items[blockIdx.x];
  const Seg sg = p.segs[it.x];
  const int rows = kGqa * sg.len;
  const int R0 = it.y;
  const int* pt = p.page_table + sg.pt_off;

  const int end_g = calc_end_g(sg.past, tp.w_loc, tp.chunk_size);
  const int n_coarse = calc_coarse_count(end_g, tp.chunk_size, tp.sink_tokens);
  const int sink_tok = tp.sink_tokens;
  const float log2_c = tp.log2_c;

  const int first = it.z;
  const int ntiles = it.w - first;

  float o[MT][kD / 8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int i = 0; i < kD / 8; ++i) o[mt][i][0] = o[mt][i][1] = o[mt][i][2] = o[mt][i][3] = 0.f;
  float m[MT][2], l[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) m[mt][0] = m[mt][1] = -INFINITY, l[mt][0] = l[mt][1] = 0.f;

  if constexpr (!F8) {
    using C = CfgFar<NW, MT, 1, 1>;
    uint16_t* sm = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* kbuf0 = sm;
    uint16_t* vbuf0 = sm + C::TILE;
    uint16_t* qs = sm + C::Q_OFF;
#pragma unroll
    for (int i = 0; i < (BR * DCH) / NT; ++i) {
      const int id = tid + i * NT, r = id >> 4, c = id & 15;
      const int R = min(R0 + r, rows - 1);
      const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
      cp_async16(qs + swz(r, c), p.q + (size_t(t) * kHeads + h) * kD + c * 8);
    }
    pfa::cp_commit();

    const long long kv_thread = (long long)(tid >> 4) * p.s_slot + (long long)g * p.s_head + (tid & 15) * 8;
    auto load_kv = [&](int i, uint16_t* dst, const __nv_bfloat16* src) {
      const int k0 = (first + i) * BK;
      const __nv_bfloat16* base = src + (long long)__ldg(pt + (k0 >> p.page_shift)) * p.s_page +
                                  (long long)(k0 & ((1 << p.page_shift) - 1)) * p.s_slot + kv_thread;
#pragma unroll
      for (int j = 0; j < (BK * DCH) / NT; ++j) {
        const int row = (tid >> 4) + j * (NT / 16);
        const bool ok = k0 + row < n_coarse;
        cp_async16(dst + swz(row, tid & 15), ok ? base + (long long)j * (NT / 16) * p.s_slot : src, ok ? 16 : 0);
      }
    };
    if (ntiles > 0) load_kv(0, kbuf0, p.k);
    pfa::cp_commit();

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
      pfa::cp_wait<0>();
      __syncthreads();
      load_kv(i, vbuf0, p.v);
      pfa::cp_commit();

      const int kmin = (first + i) * BK;
      const bool all_pooled = (kmin >= sink_tok) && (kmin + BK <= n_coarse);

      float sc[MT][BK / 8][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) sc[mt][nt][0] = sc[mt][nt][1] = sc[mt][nt][2] = sc[mt][nt][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < DCH / 2; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                      smem_addr(qs + swz((warp * MT + mt) * 16 + (lane & 15), kk * 2 + (lane >> 4))));
#pragma unroll
        for (int np = 0; np < BK / 16; ++np) {
          unsigned b[4];
          ldmatrix_x4(b[0], b[1], b[2], b[3],
                      smem_addr(kbuf0 + swz(np * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1))));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(sc[mt][2 * np], a[mt], b[0], b[1]);
            mma_bf16(sc[mt][2 * np + 1], a[mt], b[2], b[3]);
          }
        }
      }

#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float rmax[2] = {m[mt][0], m[mt][1]};
        if (all_pooled) {
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float x = fmaf(sc[mt][nt][e], p.qk_scale, log2_c);
              sc[mt][nt][e] = x;
              rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
            }
        } else {
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jl0 = nt * 8 + t4 * 2;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int kp = kmin + jl0 + (e & 1);
              const float x = (kp < n_coarse)
                                  ? fmaf(sc[mt][nt][e], p.qk_scale, kp >= sink_tok ? log2_c : 0.f)
                                  : -INFINITY;
              sc[mt][nt][e] = x;
              rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
            }
          }
        }
        float mref[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
          rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
          mref[r] = rmax[r] == -INFINITY ? 0.f : rmax[r];
          alpha[r] = ex2(m[mt][r] - mref[r]);
          m[mt][r] = rmax[r];
          l[mt][r] *= alpha[r];
        }
        if (!SKIP_RESCALE || __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
          for (int dt = 0; dt < kD / 8; ++dt) {
            o[mt][dt][0] *= alpha[0];
            o[mt][dt][1] *= alpha[0];
            o[mt][dt][2] *= alpha[1];
            o[mt][dt][3] *= alpha[1];
          }
        }
        float ts[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float pv = ex2(sc[mt][nt][e] - mref[e >> 1]);
            ts[e >> 1] += pv;
            sc[mt][nt][e] = pv;
          }
        l[mt][0] += ts[0];
        l[mt][1] += ts[1];
      }

      pfa::cp_wait<0>();
      __syncthreads();
      if (i + 1 < ntiles) load_kv(i + 1, kbuf0, p.k);
      pfa::cp_commit();

#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          a[mt][0] = pack_bf16x2(sc[mt][2 * kk][0], sc[mt][2 * kk][1]);
          a[mt][1] = pack_bf16x2(sc[mt][2 * kk][2], sc[mt][2 * kk][3]);
          a[mt][2] = pack_bf16x2(sc[mt][2 * kk + 1][0], sc[mt][2 * kk + 1][1]);
          a[mt][3] = pack_bf16x2(sc[mt][2 * kk + 1][2], sc[mt][2 * kk + 1][3]);
        }
#pragma unroll
        for (int dq = 0; dq < kD / 32; ++dq) {
#pragma unroll
          for (int h0 = 0; h0 < 2; ++h0) {
            unsigned b[4];
            ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                          smem_addr(vbuf0 + swz(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, (2 * dq + h0) * 2 + (lane >> 4))));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_bf16(o[mt][2 * (2 * dq + h0)], a[mt], b[0], b[1]);
              mma_bf16(o[mt][2 * (2 * dq + h0) + 1], a[mt], b[2], b[3]);
            }
          }
        }
      }
    }
    pfa::cp_wait<0>();
  } else {
    using C = CfgFp8Far<NW, MT>;
    uint8_t* kbuf0 = smem_raw;
    uint8_t* vbuf0 = smem_raw + C::TILE_B;
    uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw + C::Q_OFF_B);
#pragma unroll
    for (int i = 0; i < (BR * DCH) / NT; ++i) {
      const int id = tid + i * NT, r = id >> 4, c = id & 15;
      const int R = min(R0 + r, rows - 1);
      const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
      cp_async16(qs + swz(r, c), p.q + (size_t(t) * kHeads + h) * kD + c * 8);
    }
    pfa::cp_commit();
    pfa::cp_wait<0>();
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < (BR * (DCH / 2)) / NT; ++j) {
      const int idx = tid + j * NT;
      const int r = idx >> 3, kk = idx & 7;
      uint4* p0 = reinterpret_cast<uint4*>(qs + swz(r, 2 * kk));
      uint4* p1 = reinterpret_cast<uint4*>(qs + swz(r, 2 * kk + 1));
      const uint4 u0 = *p0, u1 = *p1;
      const uint32_t h0 = bf2_to_h2(u0.x), h1 = bf2_to_h2(u0.y), h2 = bf2_to_h2(u0.z), h3 = bf2_to_h2(u0.w);
      const uint32_t h4 = bf2_to_h2(u1.x), h5 = bf2_to_h2(u1.y), h6 = bf2_to_h2(u1.z), h7 = bf2_to_h2(u1.w);
      *p0 = make_uint4(h0, h2, h4, h6);
      *p1 = make_uint4(h1, h3, h5, h7);
    }
    __syncthreads();

    const uint8_t* kbase = reinterpret_cast<const uint8_t*>(p.k);
    const uint8_t* vbase = reinterpret_cast<const uint8_t*>(p.v);
    const long long kv_thread = (long long)(tid >> 3) * p.s_slot + (long long)g * p.s_head + (tid & 7) * 16;
    auto load_kv8 = [&](int i, uint8_t* dst, const uint8_t* src) {
      const int k0 = (first + i) * BK;
      const uint8_t* base = src + (long long)__ldg(pt + (k0 >> p.page_shift)) * p.s_page +
                            (long long)(k0 & ((1 << p.page_shift) - 1)) * p.s_slot + kv_thread;
#pragma unroll
      for (int j = 0; j < (BK * DCH8) / NT; ++j) {
        const int row = (tid >> 3) + j * (NT / DCH8);
        const bool ok = k0 + row < n_coarse;
        cp_async16(dst + swz8(row, tid & 7), ok ? base + (long long)j * (NT / DCH8) * p.s_slot : src, ok ? 16 : 0);
      }
    };
    const uint32_t vsel = psel(g_lane & 3, 4 + (g_lane & 3));
    if (ntiles > 0) load_kv8(0, kbuf0, kbase);
    pfa::cp_commit();

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
      pfa::cp_wait<0>();
      __syncthreads();
      load_kv8(i, vbuf0, vbase);
      pfa::cp_commit();

      const int kmin = (first + i) * BK;
      const bool all_pooled = (kmin >= sink_tok) && (kmin + BK <= n_coarse);

      float sc[MT][BK / 8][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) sc[mt][nt][0] = sc[mt][nt][1] = sc[mt][nt][2] = sc[mt][nt][3] = 0.f;
#pragma unroll 1
      for (int kk = 0; kk < DCH / 2; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                      smem_addr(qs + swz((warp * MT + mt) * 16 + (lane & 15), kk * 2 + (lane >> 4))));
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          const uint32_t w = *reinterpret_cast<const uint32_t*>(kbuf0 + swz8(nt * 8 + g_lane, kk) + t4 * 4);
          const unsigned b0 = place2(w, w, psel(0, 1));
          const unsigned b1 = place2(w, w, psel(2, 3));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma_f16(sc[mt][nt], a[mt], b0, b1);
        }
      }

#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float rmax[2] = {m[mt][0], m[mt][1]};
        if (all_pooled) {
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float x = fmaf(sc[mt][nt][e], p.qk_scale, log2_c);
              sc[mt][nt][e] = x;
              rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
            }
        } else {
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jl0 = nt * 8 + t4 * 2;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int kp = kmin + jl0 + (e & 1);
              const float x = (kp < n_coarse)
                                  ? fmaf(sc[mt][nt][e], p.qk_scale, kp >= sink_tok ? log2_c : 0.f)
                                  : -INFINITY;
              sc[mt][nt][e] = x;
              rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
            }
          }
        }
        float mref[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
          rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
          mref[r] = rmax[r] == -INFINITY ? 0.f : rmax[r];
          alpha[r] = ex2(m[mt][r] - mref[r]);
          m[mt][r] = rmax[r];
          l[mt][r] *= alpha[r];
        }
        if (!SKIP_RESCALE || __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
          for (int dt = 0; dt < kD / 8; ++dt) {
            o[mt][dt][0] *= alpha[0];
            o[mt][dt][1] *= alpha[0];
            o[mt][dt][2] *= alpha[1];
            o[mt][dt][3] *= alpha[1];
          }
        }
        float ts[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float pv = ex2(sc[mt][nt][e] - mref[e >> 1]);
            ts[e >> 1] += pv;
            sc[mt][nt][e] = pv;
          }
        l[mt][0] += ts[0];
        l[mt][1] += ts[1];
      }

      pfa::cp_wait<0>();
      __syncthreads();
      if (i + 1 < ntiles) load_kv8(i + 1, kbuf0, kbase);
      pfa::cp_commit();

#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          a[mt][0] = pack_f16x2(sc[mt][2 * kk][0], sc[mt][2 * kk][1]);
          a[mt][1] = pack_f16x2(sc[mt][2 * kk][2], sc[mt][2 * kk][3]);
          a[mt][2] = pack_f16x2(sc[mt][2 * kk + 1][0], sc[mt][2 * kk + 1][1]);
          a[mt][3] = pack_f16x2(sc[mt][2 * kk + 1][2], sc[mt][2 * kk + 1][3]);
        }
        const int r0 = kk * 16 + 2 * t4;
#pragma unroll
        for (int dt = 0; dt < kD / 8; ++dt) {
          const int c16 = dt >> 1;
          const int woff = ((dt & 1) * 2 + (g_lane >> 2)) * 4;
          const uint32_t w0 = *reinterpret_cast<const uint32_t*>(vbuf0 + swz8(r0, c16) + woff);
          const uint32_t w1 = *reinterpret_cast<const uint32_t*>(vbuf0 + swz8(r0 + 1, c16) + woff);
          const uint32_t w8 = *reinterpret_cast<const uint32_t*>(vbuf0 + swz8(r0 + 8, c16) + woff);
          const uint32_t w9 = *reinterpret_cast<const uint32_t*>(vbuf0 + swz8(r0 + 9, c16) + woff);
          const unsigned b0 = place2(w0, w1, vsel);
          const unsigned b1 = place2(w8, w9, vsel);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma_f16(o[mt][dt], a[mt], b0, b1);
        }
      }
    }
    pfa::cp_wait<0>();
  }

  // Split merge + epilogue (identical workspace layout to prefill_local_kernel)
  const int4 it2 = p.items2[blockIdx.x];
  if (it2.y > 1) {
    constexpr int NO = 16 * MT;
    auto wsp = [&](int part) { return p.ws + (size_t)(part * kKvHeads + g) * NT * (NO * 4 + 4 * MT); };
    {
      float4* w4 = reinterpret_cast<float4*>(wsp(it2.z + it2.x));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int dt = 0; dt < kD / 8; ++dt)
          w4[(mt * 16 + dt) * NT + tid] = make_float4(o[mt][dt][0], o[mt][dt][1], o[mt][dt][2], o[mt][dt][3]);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) w4[(NO + mt) * NT + tid] = make_float4(m[mt][0], m[mt][1], l[mt][0], l[mt][1]);
    }
    __threadfence();
    __syncthreads();
    volatile int* s_last = reinterpret_cast<volatile int*>(smem_raw);
    if (tid == 0) {
      const int old = atomicAdd(p.cnt + it2.w * kKvHeads + g, 1);
      s_last[0] = old == it2.y - 1;
      if (old == it2.y - 1) p.cnt[it2.w * kKvHeads + g] = 0;
    }
    __syncthreads();
    if (!s_last[0]) return;
    __threadfence();
    float M[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) M[mt][0] = M[mt][1] = -INFINITY;
    for (int sp = 0; sp < it2.y; ++sp) {
      const float4* w4 = reinterpret_cast<const float4*>(wsp(it2.z + sp));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const float4 ml = __ldcg(w4 + (NO + mt) * NT + tid);
        M[mt][0] = fmaxf(M[mt][0], ml.x);
        M[mt][1] = fmaxf(M[mt][1], ml.y);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      l[mt][0] = l[mt][1] = 0.f;
      m[mt][0] = M[mt][0];
      m[mt][1] = M[mt][1];
#pragma unroll
      for (int dt = 0; dt < kD / 8; ++dt) o[mt][dt][0] = o[mt][dt][1] = o[mt][dt][2] = o[mt][dt][3] = 0.f;
    }
    for (int sp = 0; sp < it2.y; ++sp) {
      const float4* w4 = reinterpret_cast<const float4*>(wsp(it2.z + sp));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const float4 ml = __ldcg(w4 + (NO + mt) * NT + tid);
        const float w0 = ml.x == -INFINITY ? 0.f : ex2(ml.x - M[mt][0]);
        const float w1 = ml.y == -INFINITY ? 0.f : ex2(ml.y - M[mt][1]);
        l[mt][0] = fmaf(ml.z, w0, l[mt][0]);
        l[mt][1] = fmaf(ml.w, w1, l[mt][1]);
#pragma unroll
        for (int dt = 0; dt < kD / 8; ++dt) {
          const float4 v = __ldcg(w4 + (mt * 16 + dt) * NT + tid);
          o[mt][dt][0] = fmaf(v.x, w0, o[mt][dt][0]);
          o[mt][dt][1] = fmaf(v.y, w0, o[mt][dt][1]);
          o[mt][dt][2] = fmaf(v.z, w1, o[mt][dt][2]);
          o[mt][dt][3] = fmaf(v.w, w1, o[mt][dt][3]);
        }
      }
    }
  }

  const float vsc = F8 ? 256.0f : 1.0f;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float lr = l[mt][r];
      lr += __shfl_xor_sync(0xffffffffu, lr, 1);
      lr += __shfl_xor_sync(0xffffffffu, lr, 2);
      const int R = R0 + (warp * MT + mt) * 16 + g_lane + r * 8;
      if (R >= rows) continue;
      const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
      const bool empty = lr == 0.f;
      const float den = empty ? 1.f : lr;
      const float lse = (empty ? -INFINITY : m[mt][r] + lg2(lr)) * kLn2;
      const float fs = sigmoid_cfgb(lse - bf2f(reinterpret_cast<const uint16_t*>(p.sink)[size_t(t) * kHeads + h]));
      const uint16_t* grow = reinterpret_cast<const uint16_t*>(p.gate) + size_t(t) * (kHeads * kD) + h * kD;
      uint16_t* orow = reinterpret_cast<uint16_t*>(p.out) + size_t(t) * (kHeads * kD) + h * kD;
      if (p.lse && t4 == 0) p.lse[size_t(t) * kHeads + h] = lse;
#pragma unroll
      for (int dt = 0; dt < kD / 8; ++dt) {
        const int col = dt * 8 + t4 * 2;
        const float o0 = (o[mt][dt][2 * r] / den) * vsc, o1 = (o[mt][dt][2 * r + 1] / den) * vsc;
        if (p.o32) *reinterpret_cast<float2*>(p.o32 + (size_t(t) * kHeads + h) * kD + col) = make_float2(o0, o1);
        const uint32_t gw = *reinterpret_cast<const uint32_t*>(grow + col);
        const float y0 = (o0 * sigmoid_cfgb(bf_lo(gw))) * fs;
        const float y1 = (o1 * sigmoid_cfgb(bf_hi(gw))) * fs;
        *reinterpret_cast<uint32_t*>(orow + col) = pack_bf16x2(y0, y1);
      }
    }
}

// Local NEAR prefill: attends to exact local keys [loc_lo .. qpos] with exact TC relative bias and causal + lower-bound
// mask `kp >= loc_lo`, merging into the shared pfa::Params ws/cnt workspace with prefill_coarse_kernel<KV>.
template <int KV>
__global__ void __launch_bounds__(128, 2) prefill_local_kernel(const PrefillParams tp) {
  using namespace pfa;
  constexpr bool F8 = (KV == da::KV_E4M3);
  constexpr int NW = 4, MT = 2, NT = NW * 32, BR = NW * 16 * MT, BK = 64, DCH8 = kD / 16;
  const Params& p = tp.pfa;
  extern __shared__ __align__(128) unsigned char smem_raw[];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g_lane = lane >> 2, t4 = lane & 3;
  const int g = blockIdx.y;
  const int4 it = p.items[blockIdx.x];
  const Seg sg = p.segs[it.x];
  const int rows = kGqa * sg.len;
  const int R0 = it.y;
  const int klen = sg.past + sg.len;
  const int* pt = p.page_table + sg.pt_off;

  const int end_g = calc_end_g(sg.past, tp.w_loc, tp.chunk_size);
  const int loc_lo = end_g * tp.chunk_size;

  int qpos[MT][2], qmin_t[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    qmin_t[mt] = sg.past + min(R0 + (warp * MT + mt) * 16, rows - 1) / kGqa;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int R = min(R0 + (warp * MT + mt) * 16 + g_lane + r * 8, rows - 1);
      qpos[mt][r] = sg.past + R / kGqa;
    }
  }
  const int qmin = sg.past + R0 / kGqa;
  const int qmax = sg.past + min(R0 + BR - 1, rows - 1) / kGqa;
  const int first = max(loc_lo / BK, it.z);
  const int ntiles = min(qmax / BK + 1, it.w) - first;
  const bool has_rel = p.rel != nullptr && p.rel_proj_t != nullptr;

  float o[MT][kD / 8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int i = 0; i < kD / 8; ++i) o[mt][i][0] = o[mt][i][1] = o[mt][i][2] = o[mt][i][3] = 0.f;
  float m[MT][2], l[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) m[mt][0] = m[mt][1] = -INFINITY, l[mt][0] = l[mt][1] = 0.f;

  if constexpr (!F8) {
    using C = Cfg<NW, MT, 1, 1>;
    uint16_t* sm = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* kbuf0 = sm;
    uint16_t* vbuf0 = sm + C::TILE;
    uint16_t* pbuf0 = sm + 2 * C::TILE;
    uint16_t* qs = sm + C::Q_OFF;
    uint16_t* b_warp = sm + C::BSCRATCH_OFF + warp * (16 * kBscCols);
#pragma unroll
    for (int i = 0; i < (BR * DCH) / NT; ++i) {
      const int id = tid + i * NT, r = id >> 4, c = id & 15;
      const int R = min(R0 + r, rows - 1);
      const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
      cp_async16(qs + swz(r, c), p.q + (size_t(t) * kHeads + h) * kD + c * 8);
    }
    if (has_rel) {
#pragma unroll
      for (int i = 0; i < (BR * 2) / NT; ++i) {
        const int id = tid + i * NT, r = id >> 1, c = id & 1;
        const int R = min(R0 + r, rows - 1);
        const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
        cp_async16(kbuf0 + r * kDrel + ((c ^ (r & 1)) << 3), p.rel + (size_t(t) * kHeads + h) * kDrel + c * 8);
      }
    }
    pfa::cp_commit();
    unsigned rf[MT][4];
    if (has_rel) {
      pfa::cp_wait<0>();
      __syncthreads();
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int row = (warp * MT + mt) * 16 + (lane & 15);
        const int c = (lane >> 4) ^ (row & 1);
        ldmatrix_x4(rf[mt][0], rf[mt][1], rf[mt][2], rf[mt][3], smem_addr(kbuf0 + row * kDrel + (c << 3)));
      }
      __syncthreads();
    }

    const long long kv_thread = (long long)(tid >> 4) * p.s_slot + (long long)g * p.s_head + (tid & 15) * 8;
    auto load_kv = [&](int i, uint16_t* dst, const __nv_bfloat16* src) {
      const int k0 = (first + i) * BK;
      const __nv_bfloat16* base = src + (long long)__ldg(pt + (k0 >> p.page_shift)) * p.s_page +
                                  (long long)(k0 & ((1 << p.page_shift) - 1)) * p.s_slot + kv_thread;
#pragma unroll
      for (int j = 0; j < (BK * DCH) / NT; ++j) {
        const int row = (tid >> 4) + j * (NT / 16);
        const bool ok = (k0 + row >= loc_lo) && (k0 + row < klen);
        cp_async16(dst + swz(row, tid & 15), ok ? base + (long long)j * (NT / 16) * p.s_slot : src, ok ? 16 : 0);
      }
    };
    auto load_p = [&](int i, uint16_t* ps) {
      const int d_lo = qmin - ((first + i) * BK + BK - 1);
#pragma unroll
      for (int j = 0; j < (kPbufRows * 2 + NT - 1) / NT; ++j) {
        const int id = tid + j * NT;
        if (id < kPbufRows * 2) {
          const int r = id >> 1, c = id & 1;
          const int d = d_lo + r;
          const bool ok = d >= 0 && d < kRelExt;
          cp_async16(ps + r * kDrel + ((c ^ (r & 1)) << 3),
                     ok ? p.rel_proj_t + (size_t)d * kDrel + c * 8 : p.rel_proj_t,
                     ok ? 16 : 0);
        }
      }
    };
    auto tile_needs_bias = [&](int i) { return has_rel && qmin - ((first + i) * BK + BK - 1) < kRelExt; };

    if (ntiles > 0) {
      load_kv(0, kbuf0, p.k);
      if (tile_needs_bias(0)) load_p(0, pbuf0);
    }
    pfa::cp_commit();

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
      pfa::cp_wait<0>();
      __syncthreads();
      load_kv(i, vbuf0, p.v);
      pfa::cp_commit();

      const int kmin = (first + i) * BK, kmax = kmin + BK - 1;
      const bool need_mask = !((qmin - kmax >= 0) && (kmin >= loc_lo));
      const bool need_bias = tile_needs_bias(i);

      float sc[MT][BK / 8][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) sc[mt][nt][0] = sc[mt][nt][1] = sc[mt][nt][2] = sc[mt][nt][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < DCH / 2; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                      smem_addr(qs + swz((warp * MT + mt) * 16 + (lane & 15), kk * 2 + (lane >> 4))));
#pragma unroll
        for (int np = 0; np < BK / 16; ++np) {
          unsigned b[4];
          ldmatrix_x4(b[0], b[1], b[2], b[3],
                      smem_addr(kbuf0 + swz(np * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1))));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(sc[mt][2 * np], a[mt], b[0], b[1]);
            mma_bf16(sc[mt][2 * np + 1], a[mt], b[2], b[3]);
          }
        }
      }

#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float rmax[2] = {m[mt][0], m[mt][1]};
        if (!need_bias && !need_mask) {
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float x = sc[mt][nt][e] * p.qk_scale;
              sc[mt][nt][e] = x;
              rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
            }
        } else {
          if (need_bias) {
            const int off = qmin_t[mt] - qmin;
            const int r0_l = g_lane, r1_l = r0_l + 8, c_l = t4 * 2;
#pragma unroll
            for (int np = 0; np < 4; ++np) {
              const int pr = off + np * 16 + (lane & 7) + ((lane >> 4) << 3);
              const int pc = (lane >> 3) & 1;
              unsigned pb[4];
              ldmatrix_x4(pb[0], pb[1], pb[2], pb[3], smem_addr(pbuf0 + pr * kDrel + ((pc ^ (pr & 1)) << 3)));
              float bc0[4] = {0.f, 0.f, 0.f, 0.f}, bc1[4] = {0.f, 0.f, 0.f, 0.f};
              mma_bf16(bc0, rf[mt], pb[0], pb[1]);
              mma_bf16(bc1, rf[mt], pb[2], pb[3]);
              *reinterpret_cast<uint32_t*>(b_warp + r0_l * kBscCols + (2 * np) * 8 + c_l) = pack_bf16x2(bc0[0], bc0[1]);
              *reinterpret_cast<uint32_t*>(b_warp + r1_l * kBscCols + (2 * np) * 8 + c_l) = pack_bf16x2(bc0[2], bc0[3]);
              *reinterpret_cast<uint32_t*>(b_warp + r0_l * kBscCols + (2 * np + 1) * 8 + c_l) = pack_bf16x2(bc1[0], bc1[1]);
              *reinterpret_cast<uint32_t*>(b_warp + r1_l * kBscCols + (2 * np + 1) * 8 + c_l) = pack_bf16x2(bc1[2], bc1[3]);
            }
            {
              const int pr = min(off + 64 + (lane & 7) + ((lane >> 4) << 3), kPbufRows - 1);
              const int pc = (lane >> 3) & 1;
              unsigned pb[4];
              ldmatrix_x4(pb[0], pb[1], pb[2], pb[3], smem_addr(pbuf0 + pr * kDrel + ((pc ^ (pr & 1)) << 3)));
              float bc0[4] = {0.f, 0.f, 0.f, 0.f};
              mma_bf16(bc0, rf[mt], pb[0], pb[1]);
              *reinterpret_cast<uint32_t*>(b_warp + r0_l * kBscCols + 64 + c_l) = pack_bf16x2(bc0[0], bc0[1]);
              *reinterpret_cast<uint32_t*>(b_warp + r1_l * kBscCols + 64 + c_l) = pack_bf16x2(bc0[2], bc0[3]);
            }
            __syncwarp();
          }
          const int sh0 = qpos[mt][0] - qmin_t[mt];
          const int sh1 = qpos[mt][1] - qmin_t[mt];
          const int bo0 = g_lane * kBscCols + sh0 + 63;
          const int bo1 = (g_lane + 8) * kBscCols + sh1 + 63;
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jl0 = nt * 8 + t4 * 2;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int r = e >> 1, jl = jl0 + (e & 1);
              float x = sc[mt][nt][e] * p.qk_scale;
              if (need_bias) {
                const uint16_t bv = b_warp[(r ? bo1 : bo0) - jl];
                x = fmaf(bf2f(bv), kLog2e, x);
              }
              if (need_mask) {
                const int kp = kmin + jl;
                const int d = qpos[mt][r] - kp;
                x = (d >= 0 && kp >= loc_lo) ? x : -INFINITY;
              }
              sc[mt][nt][e] = x;
              rmax[r] = fmaxf(rmax[r], x);
            }
          }
        }
        float mref[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
          rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
          mref[r] = rmax[r] == -INFINITY ? 0.f : rmax[r];
          alpha[r] = ex2(m[mt][r] - mref[r]);
          m[mt][r] = rmax[r];
          l[mt][r] *= alpha[r];
        }
        if (!SKIP_RESCALE || __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
          for (int dt = 0; dt < kD / 8; ++dt) {
            o[mt][dt][0] *= alpha[0];
            o[mt][dt][1] *= alpha[0];
            o[mt][dt][2] *= alpha[1];
            o[mt][dt][3] *= alpha[1];
          }
        }
        float ts[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float pv = ex2(sc[mt][nt][e] - mref[e >> 1]);
            ts[e >> 1] += pv;
            sc[mt][nt][e] = pv;
          }
        l[mt][0] += ts[0];
        l[mt][1] += ts[1];
      }

      pfa::cp_wait<0>();
      __syncthreads();
      if (i + 1 < ntiles) {
        load_kv(i + 1, kbuf0, p.k);
        if (tile_needs_bias(i + 1)) load_p(i + 1, pbuf0);
      }
      pfa::cp_commit();

#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          a[mt][0] = pack_bf16x2(sc[mt][2 * kk][0], sc[mt][2 * kk][1]);
          a[mt][1] = pack_bf16x2(sc[mt][2 * kk][2], sc[mt][2 * kk][3]);
          a[mt][2] = pack_bf16x2(sc[mt][2 * kk + 1][0], sc[mt][2 * kk + 1][1]);
          a[mt][3] = pack_bf16x2(sc[mt][2 * kk + 1][2], sc[mt][2 * kk + 1][3]);
        }
#pragma unroll
        for (int dq = 0; dq < kD / 32; ++dq) {
#pragma unroll
          for (int h0 = 0; h0 < 2; ++h0) {
            unsigned b[4];
            ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                          smem_addr(vbuf0 + swz(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, (2 * dq + h0) * 2 + (lane >> 4))));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_bf16(o[mt][2 * (2 * dq + h0)], a[mt], b[0], b[1]);
              mma_bf16(o[mt][2 * (2 * dq + h0) + 1], a[mt], b[2], b[3]);
            }
          }
        }
      }
    }
    pfa::cp_wait<0>();
  } else {
    using C = CfgFp8<NW, MT, 1, 1>;
    uint8_t* kbuf0 = smem_raw;
    uint8_t* vbuf0 = smem_raw + C::TILE_B;
    uint16_t* pbuf0 = reinterpret_cast<uint16_t*>(smem_raw + 2 * C::TILE_B);
    uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw + C::Q_OFF_B);
    uint16_t* b_warp = reinterpret_cast<uint16_t*>(smem_raw + C::BSCRATCH_OFF_B) + warp * (16 * kBscCols);
#pragma unroll
    for (int i = 0; i < (BR * DCH) / NT; ++i) {
      const int id = tid + i * NT, r = id >> 4, c = id & 15;
      const int R = min(R0 + r, rows - 1);
      const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
      cp_async16(qs + swz(r, c), p.q + (size_t(t) * kHeads + h) * kD + c * 8);
    }
    if (has_rel) {
      uint16_t* rs = reinterpret_cast<uint16_t*>(kbuf0);
#pragma unroll
      for (int i = 0; i < (BR * 2) / NT; ++i) {
        const int id = tid + i * NT, r = id >> 1, c = id & 1;
        const int R = min(R0 + r, rows - 1);
        const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
        cp_async16(rs + r * kDrel + ((c ^ (r & 1)) << 3), p.rel + (size_t(t) * kHeads + h) * kDrel + c * 8);
      }
    }
    pfa::cp_commit();
    pfa::cp_wait<0>();
    __syncthreads();
    unsigned rf[MT][4];
    if (has_rel) {
      const uint16_t* rs = reinterpret_cast<const uint16_t*>(kbuf0);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int row = (warp * MT + mt) * 16 + (lane & 15);
        const int c = (lane >> 4) ^ (row & 1);
        ldmatrix_x4(rf[mt][0], rf[mt][1], rf[mt][2], rf[mt][3], smem_addr(rs + row * kDrel + (c << 3)));
      }
    }
#pragma unroll 1
    for (int j = 0; j < (BR * (DCH / 2)) / NT; ++j) {
      const int idx = tid + j * NT;
      const int r = idx >> 3, kk = idx & 7;
      uint4* p0 = reinterpret_cast<uint4*>(qs + swz(r, 2 * kk));
      uint4* p1 = reinterpret_cast<uint4*>(qs + swz(r, 2 * kk + 1));
      const uint4 u0 = *p0, u1 = *p1;
      const uint32_t h0 = bf2_to_h2(u0.x), h1 = bf2_to_h2(u0.y), h2 = bf2_to_h2(u0.z), h3 = bf2_to_h2(u0.w);
      const uint32_t h4 = bf2_to_h2(u1.x), h5 = bf2_to_h2(u1.y), h6 = bf2_to_h2(u1.z), h7 = bf2_to_h2(u1.w);
      *p0 = make_uint4(h0, h2, h4, h6);
      *p1 = make_uint4(h1, h3, h5, h7);
    }
    __syncthreads();

    const uint8_t* kbase = reinterpret_cast<const uint8_t*>(p.k);
    const uint8_t* vbase = reinterpret_cast<const uint8_t*>(p.v);
    const long long kv_thread = (long long)(tid >> 3) * p.s_slot + (long long)g * p.s_head + (tid & 7) * 16;
    auto load_kv8 = [&](int i, uint8_t* dst, const uint8_t* src) {
      const int k0 = (first + i) * BK;
      const uint8_t* base = src + (long long)__ldg(pt + (k0 >> p.page_shift)) * p.s_page +
                            (long long)(k0 & ((1 << p.page_shift) - 1)) * p.s_slot + kv_thread;
#pragma unroll
      for (int j = 0; j < (BK * DCH8) / NT; ++j) {
        const int row = (tid >> 3) + j * (NT / DCH8);
        const bool ok = (k0 + row >= loc_lo) && (k0 + row < klen);
        cp_async16(dst + swz8(row, tid & 7), ok ? base + (long long)j * (NT / DCH8) * p.s_slot : src, ok ? 16 : 0);
      }
    };
    auto load_p = [&](int i, uint16_t* ps) {
      const int d_lo = qmin - ((first + i) * BK + BK - 1);
#pragma unroll
      for (int j = 0; j < (kPbufRows * 2 + NT - 1) / NT; ++j) {
        const int id = tid + j * NT;
        if (id < kPbufRows * 2) {
          const int r = id >> 1, c = id & 1;
          const int d = d_lo + r;
          const bool ok = d >= 0 && d < kRelExt;
          cp_async16(ps + r * kDrel + ((c ^ (r & 1)) << 3),
                     ok ? p.rel_proj_t + (size_t)d * kDrel + c * 8 : p.rel_proj_t,
                     ok ? 16 : 0);
        }
      }
    };
    auto tile_needs_bias = [&](int i) { return has_rel && qmin - ((first + i) * BK + BK - 1) < kRelExt; };
    const uint32_t vsel = psel(g_lane & 3, 4 + (g_lane & 3));
    if (ntiles > 0) {
      load_kv8(0, kbuf0, kbase);
      if (tile_needs_bias(0)) load_p(0, pbuf0);
    }
    pfa::cp_commit();

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
      pfa::cp_wait<0>();
      __syncthreads();
      load_kv8(i, vbuf0, vbase);
      pfa::cp_commit();

      const int kmin = (first + i) * BK, kmax = kmin + BK - 1;
      const bool need_mask = !((qmin - kmax >= 0) && (kmin >= loc_lo));
      const bool need_bias = tile_needs_bias(i);

      float sc[MT][BK / 8][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) sc[mt][nt][0] = sc[mt][nt][1] = sc[mt][nt][2] = sc[mt][nt][3] = 0.f;
#pragma unroll 1
      for (int kk = 0; kk < DCH / 2; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                      smem_addr(qs + swz((warp * MT + mt) * 16 + (lane & 15), kk * 2 + (lane >> 4))));
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          const uint32_t w = *reinterpret_cast<const uint32_t*>(kbuf0 + swz8(nt * 8 + g_lane, kk) + t4 * 4);
          const unsigned b0 = place2(w, w, psel(0, 1));
          const unsigned b1 = place2(w, w, psel(2, 3));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma_f16(sc[mt][nt], a[mt], b0, b1);
        }
      }

#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float rmax[2] = {m[mt][0], m[mt][1]};
        if (!need_bias && !need_mask) {
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float x = sc[mt][nt][e] * p.qk_scale;
              sc[mt][nt][e] = x;
              rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
            }
        } else {
          if (need_bias) {
            const int off = qmin_t[mt] - qmin;
            const int r0_l = g_lane, r1_l = r0_l + 8, c_l = t4 * 2;
#pragma unroll
            for (int np = 0; np < 4; ++np) {
              const int pr = off + np * 16 + (lane & 7) + ((lane >> 4) << 3);
              const int pc = (lane >> 3) & 1;
              unsigned pb[4];
              ldmatrix_x4(pb[0], pb[1], pb[2], pb[3], smem_addr(pbuf0 + pr * kDrel + ((pc ^ (pr & 1)) << 3)));
              float bc0[4] = {0.f, 0.f, 0.f, 0.f}, bc1[4] = {0.f, 0.f, 0.f, 0.f};
              mma_bf16(bc0, rf[mt], pb[0], pb[1]);
              mma_bf16(bc1, rf[mt], pb[2], pb[3]);
              *reinterpret_cast<uint32_t*>(b_warp + r0_l * kBscCols + (2 * np) * 8 + c_l) = pack_bf16x2(bc0[0], bc0[1]);
              *reinterpret_cast<uint32_t*>(b_warp + r1_l * kBscCols + (2 * np) * 8 + c_l) = pack_bf16x2(bc0[2], bc0[3]);
              *reinterpret_cast<uint32_t*>(b_warp + r0_l * kBscCols + (2 * np + 1) * 8 + c_l) = pack_bf16x2(bc1[0], bc1[1]);
              *reinterpret_cast<uint32_t*>(b_warp + r1_l * kBscCols + (2 * np + 1) * 8 + c_l) = pack_bf16x2(bc1[2], bc1[3]);
            }
            {
              const int pr = min(off + 64 + (lane & 7) + ((lane >> 4) << 3), kPbufRows - 1);
              const int pc = (lane >> 3) & 1;
              unsigned pb[4];
              ldmatrix_x4(pb[0], pb[1], pb[2], pb[3], smem_addr(pbuf0 + pr * kDrel + ((pc ^ (pr & 1)) << 3)));
              float bc0[4] = {0.f, 0.f, 0.f, 0.f};
              mma_bf16(bc0, rf[mt], pb[0], pb[1]);
              *reinterpret_cast<uint32_t*>(b_warp + r0_l * kBscCols + 64 + c_l) = pack_bf16x2(bc0[0], bc0[1]);
              *reinterpret_cast<uint32_t*>(b_warp + r1_l * kBscCols + 64 + c_l) = pack_bf16x2(bc0[2], bc0[3]);
            }
            __syncwarp();
          }
          const int sh0 = qpos[mt][0] - qmin_t[mt];
          const int sh1 = qpos[mt][1] - qmin_t[mt];
          const int bo0 = g_lane * kBscCols + sh0 + 63;
          const int bo1 = (g_lane + 8) * kBscCols + sh1 + 63;
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jl0 = nt * 8 + t4 * 2;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int r = e >> 1, jl = jl0 + (e & 1);
              float x = sc[mt][nt][e] * p.qk_scale;
              if (need_bias) {
                const uint16_t bv = b_warp[(r ? bo1 : bo0) - jl];
                x = fmaf(bf2f(bv), kLog2e, x);
              }
              if (need_mask) {
                const int kp = kmin + jl;
                const int d = qpos[mt][r] - kp;
                x = (d >= 0 && kp >= loc_lo) ? x : -INFINITY;
              }
              sc[mt][nt][e] = x;
              rmax[r] = fmaxf(rmax[r], x);
            }
          }
        }
        float mref[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
          rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
          mref[r] = rmax[r] == -INFINITY ? 0.f : rmax[r];
          alpha[r] = ex2(m[mt][r] - mref[r]);
          m[mt][r] = rmax[r];
          l[mt][r] *= alpha[r];
        }
        if (!SKIP_RESCALE || __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
          for (int dt = 0; dt < kD / 8; ++dt) {
            o[mt][dt][0] *= alpha[0];
            o[mt][dt][1] *= alpha[0];
            o[mt][dt][2] *= alpha[1];
            o[mt][dt][3] *= alpha[1];
          }
        }
        float ts[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float pv = ex2(sc[mt][nt][e] - mref[e >> 1]);
            ts[e >> 1] += pv;
            sc[mt][nt][e] = pv;
          }
        l[mt][0] += ts[0];
        l[mt][1] += ts[1];
      }

      pfa::cp_wait<0>();
      __syncthreads();
      if (i + 1 < ntiles) {
        load_kv8(i + 1, kbuf0, kbase);
        if (tile_needs_bias(i + 1)) load_p(i + 1, pbuf0);
      }
      pfa::cp_commit();

#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          a[mt][0] = pack_f16x2(sc[mt][2 * kk][0], sc[mt][2 * kk][1]);
          a[mt][1] = pack_f16x2(sc[mt][2 * kk][2], sc[mt][2 * kk][3]);
          a[mt][2] = pack_f16x2(sc[mt][2 * kk + 1][0], sc[mt][2 * kk + 1][1]);
          a[mt][3] = pack_f16x2(sc[mt][2 * kk + 1][2], sc[mt][2 * kk + 1][3]);
        }
        const int r0 = kk * 16 + 2 * t4;
#pragma unroll
        for (int dt = 0; dt < kD / 8; ++dt) {
          const int c16 = dt >> 1;
          const int woff = ((dt & 1) * 2 + (g_lane >> 2)) * 4;
          const uint32_t w0 = *reinterpret_cast<const uint32_t*>(vbuf0 + swz8(r0, c16) + woff);
          const uint32_t w1 = *reinterpret_cast<const uint32_t*>(vbuf0 + swz8(r0 + 1, c16) + woff);
          const uint32_t w8 = *reinterpret_cast<const uint32_t*>(vbuf0 + swz8(r0 + 8, c16) + woff);
          const uint32_t w9 = *reinterpret_cast<const uint32_t*>(vbuf0 + swz8(r0 + 9, c16) + woff);
          const unsigned b0 = place2(w0, w1, vsel);
          const unsigned b1 = place2(w8, w9, vsel);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma_f16(o[mt][dt], a[mt], b0, b1);
        }
      }
    }
    pfa::cp_wait<0>();
  }

  // Split merge + epilogue (identical workspace layout to prefill_coarse_kernel)
  const int4 it2 = p.items2[blockIdx.x];
  if (it2.y > 1) {
    constexpr int NO = 16 * MT;
    auto wsp = [&](int part) { return p.ws + (size_t)(part * kKvHeads + g) * NT * (NO * 4 + 4 * MT); };
    {
      float4* w4 = reinterpret_cast<float4*>(wsp(it2.z + it2.x));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int dt = 0; dt < kD / 8; ++dt)
          w4[(mt * 16 + dt) * NT + tid] = make_float4(o[mt][dt][0], o[mt][dt][1], o[mt][dt][2], o[mt][dt][3]);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) w4[(NO + mt) * NT + tid] = make_float4(m[mt][0], m[mt][1], l[mt][0], l[mt][1]);
    }
    __threadfence();
    __syncthreads();
    volatile int* s_last = reinterpret_cast<volatile int*>(smem_raw);
    if (tid == 0) {
      const int old = atomicAdd(p.cnt + it2.w * kKvHeads + g, 1);
      s_last[0] = old == it2.y - 1;
      if (old == it2.y - 1) p.cnt[it2.w * kKvHeads + g] = 0;
    }
    __syncthreads();
    if (!s_last[0]) return;
    __threadfence();
    float M[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) M[mt][0] = M[mt][1] = -INFINITY;
    for (int sp = 0; sp < it2.y; ++sp) {
      const float4* w4 = reinterpret_cast<const float4*>(wsp(it2.z + sp));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const float4 ml = __ldcg(w4 + (NO + mt) * NT + tid);
        M[mt][0] = fmaxf(M[mt][0], ml.x);
        M[mt][1] = fmaxf(M[mt][1], ml.y);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      l[mt][0] = l[mt][1] = 0.f;
      m[mt][0] = M[mt][0];
      m[mt][1] = M[mt][1];
#pragma unroll
      for (int dt = 0; dt < kD / 8; ++dt) o[mt][dt][0] = o[mt][dt][1] = o[mt][dt][2] = o[mt][dt][3] = 0.f;
    }
    for (int sp = 0; sp < it2.y; ++sp) {
      const float4* w4 = reinterpret_cast<const float4*>(wsp(it2.z + sp));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const float4 ml = __ldcg(w4 + (NO + mt) * NT + tid);
        const float w0 = ml.x == -INFINITY ? 0.f : ex2(ml.x - M[mt][0]);
        const float w1 = ml.y == -INFINITY ? 0.f : ex2(ml.y - M[mt][1]);
        l[mt][0] = fmaf(ml.z, w0, l[mt][0]);
        l[mt][1] = fmaf(ml.w, w1, l[mt][1]);
#pragma unroll
        for (int dt = 0; dt < kD / 8; ++dt) {
          const float4 v = __ldcg(w4 + (mt * 16 + dt) * NT + tid);
          o[mt][dt][0] = fmaf(v.x, w0, o[mt][dt][0]);
          o[mt][dt][1] = fmaf(v.y, w0, o[mt][dt][1]);
          o[mt][dt][2] = fmaf(v.z, w1, o[mt][dt][2]);
          o[mt][dt][3] = fmaf(v.w, w1, o[mt][dt][3]);
        }
      }
    }
  }

  const float vsc = F8 ? 256.0f : 1.0f;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float lr = l[mt][r];
      lr += __shfl_xor_sync(0xffffffffu, lr, 1);
      lr += __shfl_xor_sync(0xffffffffu, lr, 2);
      const int R = R0 + (warp * MT + mt) * 16 + g_lane + r * 8;
      if (R >= rows) continue;
      const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
      const bool empty = lr == 0.f;
      const float den = empty ? 1.f : lr;
      const float lse = (empty ? -INFINITY : m[mt][r] + lg2(lr)) * kLn2;
      const float fs = sigmoid_cfgb(lse - bf2f(reinterpret_cast<const uint16_t*>(p.sink)[size_t(t) * kHeads + h]));
      const uint16_t* grow = reinterpret_cast<const uint16_t*>(p.gate) + size_t(t) * (kHeads * kD) + h * kD;
      uint16_t* orow = reinterpret_cast<uint16_t*>(p.out) + size_t(t) * (kHeads * kD) + h * kD;
      if (p.lse && t4 == 0) p.lse[size_t(t) * kHeads + h] = lse;
#pragma unroll
      for (int dt = 0; dt < kD / 8; ++dt) {
        const int col = dt * 8 + t4 * 2;
        const float o0 = (o[mt][dt][2 * r] / den) * vsc, o1 = (o[mt][dt][2 * r + 1] / den) * vsc;
        if (p.o32) *reinterpret_cast<float2*>(p.o32 + (size_t(t) * kHeads + h) * kD + col) = make_float2(o0, o1);
        const uint32_t gw = *reinterpret_cast<const uint32_t*>(grow + col);
        const float y0 = (o0 * sigmoid_cfgb(bf_lo(gw))) * fs;
        const float y1 = (o1 * sigmoid_cfgb(bf_hi(gw))) * fs;
        *reinterpret_cast<uint32_t*>(orow + col) = pack_bf16x2(y0, y1);
      }
    }
}

}  // namespace tph
