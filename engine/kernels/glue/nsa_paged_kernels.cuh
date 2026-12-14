// 3-Branch NSA Paged-KV v2 kernels for inkling-cmp-engine (sm_80, zero edits to stock kernels).
//
// All 8 global visits (g0..g7) use per-KV-head independent 3-branch exact-sink attention:
//   Branch A (Local exact BF16): persistent 2-page BF16 local ring [loc_lo .. qlast] via unmodified tph::decode_local
//                                and tph::prefill_local<0> -> 100% bit-exact below w_loc (1,024 tokens).
//   Branch B (Sparse exact BF16): exact BF16 sink [0..sink_tokens) ALWAYS included + per-KV-head Stage-1 Quest
//                                {k_mid, k_rad} upper-bound scorer (exact identity q*k_mid + |q|*k_rad = max(q*kmin, q*kmax))
//                                with exact per-(row, query-head) max normalization + deterministic top-K_far (K_tot <= 128
//                                per KV head in both decode and prefill) + per-(slot, head) race-free 4-way HBM hot-chunk
//                                cache & zero-copy PCIe Gen4 x16 UVA gather of contiguous 8 KiB (head, chunk) BF16 lines.
//   Branch C (Coarse fallback):  FP8 E4M3 {k_mean, v_mean} with uniform +log2(C) weight over unselected far chunks
//                                [sink_g .. end_g), masking out per-head sorted selected far chunk IDs so zero chunks
//                                are double-counted (skipped completely when n_far <= K_far or !coarse_fallback).
//
// Mixed FP8/BF16 partial-scale invariant:
//   Both decode_coarse_masked and prefill_coarse_masked multiply their FP8 MMA output accumulators by 256.0f before
//   writing into shared partials (`da_opart` / `p.ws`), so all 3 branches store unscaled float32 partials (`vscale = 1`).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../decode_attn/decode_attn.cuh"
#include "../glue/glue.cuh"
#include "../glue/target_photon_kernels.cuh"
#include "../prefill_attn/prefill_attn.cuh"

namespace nsa {

constexpr int kPageTokens = 1024;
constexpr int kPageShift = 10;
constexpr int kPageMask = kPageTokens - 1;
constexpr int kHkv = 8;
constexpr int kHq = 24;
constexpr int kGqa = 3;
constexpr int kDim = 128;
constexpr int kMaxAnchorTopK = 128;
constexpr int kSpecSuppTopK = 128;
constexpr int kMaxDecodeTopK = kMaxAnchorTopK + kSpecSuppTopK;  // 256 (<=128 anchor + <=128 spec supplementary)
constexpr int kPrefillTopK = 128;
constexpr int kCacheWays = 4;
constexpr int kMaxCacheSets = 2048;
constexpr int kSparseChunksPerPartial = 32;
constexpr int kMaxGistBudget = 2048;
constexpr int kGistBatchSlots = 64;
constexpr int kMaxGistWork = kMaxGistBudget + kGistBatchSlots;
constexpr int kGistPerPartial = 256;
constexpr int kMaxPinChunks = 48;
constexpr float kAsymKvMassAlpha = 0.35f;
constexpr uint32_t kNeedCopyBit = 0x80000000u;
constexpr uint64_t kInvalidTag = 0xffffffffffffffffULL;

struct GistEvictParams {
  const uint8_t* crs_k;
  const uint8_t* crs_v;
  const int* pt_crs;
  __nv_bfloat16* gist_k;      // visit-sliced [max_slots][8][gist_stride][128]
  __nv_bfloat16* gist_v;      // visit-sliced [max_slots][8][gist_stride][128]
  float* gist_m;              // visit-sliced [max_slots][8][gist_stride]
  float* gist_log2m;          // visit-sliced [max_slots][8][gist_stride]
  uint16_t* gist_knorm;       // shared scratch [max_slots][8][gist_stride][128] FP16
  const int* seg_slot;
  const int* seg_pos;
  const uint32_t* evict_done_g;
  const int* pin_cid;         // [max_slots * kMaxPinChunks] sorted pinned chunk IDs (nullptr when disabled)
  const int* pin_cnt;         // [max_slots] pinned chunk count <= kMaxPinChunks (nullptr when disabled)
  int pt_crs_stride;
  int chunk_size;
  int w_loc;
  int sink_tokens;
  int active_pages;
  int gist_budget;
  int gist_stride;
  float mass_alpha;
};

struct PoolParams {
  const __nv_bfloat16* loc_k;
  const __nv_bfloat16* loc_v;
  const int* pt_loc;
  uint8_t* crs_k;
  uint8_t* crs_v;
  uint8_t* crs_kmin;  // stores FP8 k_mid = 0.5 * (k_min + k_max) for far chunks [0..n_far)
  uint8_t* crs_kmax;  // stores FP8 k_rad = 0.5 * (k_max - k_min) >= 0 for far chunks [0..n_far)
  const int* pt_crs;
  uint8_t* host_kv;
  const int* pt_host;
  uint64_t* cache_tags;
  const int* seg_slot;
  const int* seg_pos;
  const uint32_t* done_g;
  int pt_loc_stride;
  int pt_crs_stride;
  int pt_host_stride;
  int num_host_pages;
  int cache_sets_per_head;
  int cache_lines_per_head;
  int g_visit;
  int chunk_size;
  int w_loc;
  int sink_tokens;
};

struct QuestParams {
  const uint16_t* q;
  const uint8_t* crs_kmin;  // FP8 k_mid
  const uint8_t* crs_kmax;  // FP8 k_rad
  const int* pt_crs;
  const int* pt_host;
  const int* ctx;
  const int* row0;
  const int* nrows;
  const int* da_slot;
  uint32_t* row_max;        // [max_slots * 8 * 48] ordered u32 per-(s, g, r*3+gh) max (reset to 0 by select)
  uint16_t* score_buf;      // [max_slots * 8 * score_stride] ordered u16 normalized chunk score
  int* sel_cid;             // [max_slots * 8 * 128] sorted selected chunk IDs (sink [0..sink_g) + far)
  uint32_t* sel_loc;        // [max_slots * 8 * 128] HBM cache line | kNeedCopyBit
  int* sel_cnt;             // [max_slots * 8] selected count K_tot <= 128
  uint64_t* cache_tags;     // [max_slots * 8 * cache_lines_per_head]
  uint32_t* cache_lru;      // [max_slots * 8 * cache_sets_per_head]
  const int* pin_cid;       // [max_slots * kMaxPinChunks] sorted pinned chunk IDs (nullptr when disabled)
  const int* pin_cnt;       // [max_slots] pinned chunk count <= kMaxPinChunks (nullptr when disabled)
  int pt_stride;
  int score_stride;
  int cache_sets_per_head;
  int cache_lines_per_head;
  int g_visit;
  int chunk_size;
  int w_loc;
  int sink_tokens;
  int topk;
  int R;
  int active_pages;
  int gist_budget;
};

struct GatherParams {
  const uint8_t* host_kv;
  uint8_t* hbm_cache;
  const int* pt_host;
  const int* da_slot;
  const int* sel_cid;
  const uint32_t* sel_loc;
  const int* sel_cnt;
  int pt_stride;
  int num_host_pages;
  int g_visit;
  int chunk_size;
  int head_total_lines;
};

struct DecodeParams {
  da::Params da;
  const int* da_slot;
  const int* sel_cid;
  const uint32_t* sel_loc;
  const int* sel_cnt;
  const uint8_t* hbm_cache;
  int head_total_lines;
  int chunk_size;
  int w_loc;
  int sink_tokens;
  int topk;
  int coarse_fallback;
  float log2_c;
  const __nv_bfloat16* gist_k;
  const __nv_bfloat16* gist_v;
  const float* gist_log2m;
  int active_pages;
  int gist_budget;
  int gist_stride;
};

struct PrefillParams {
  pfa::Params pfa;
  const uint8_t* crs_kmin;  // FP8 k_mid
  const uint8_t* crs_kmax;  // FP8 k_rad
  const uint8_t* host_kv;
  const int* pt_host;
  int* pf_sel_cid;          // [pa_tiles_cap * 8 * 128]
  int* pf_sel_cnt;          // [pa_tiles_cap * 8]
  const __nv_bfloat16* gist_k;
  const __nv_bfloat16* gist_v;
  const float* gist_log2m;
  const int* seg_slot;
  const int* pin_cid;         // [max_slots * kMaxPinChunks] sorted pinned chunk IDs (nullptr when disabled)
  const int* pin_cnt;         // [max_slots] pinned chunk count <= kMaxPinChunks (nullptr when disabled)
  int pt_host_stride;
  int num_host_pages;
  int g_visit;
  int chunk_size;
  int w_loc;
  int sink_tokens;
  int pf_topk;
  int coarse_fallback;
  float log2_c;
  int active_pages;
  int gist_budget;
  int gist_stride;
};

__host__ __device__ __forceinline__ int sparse_partials(int k_eff) {
  return k_eff > 0 ? ((k_eff + kSparseChunksPerPartial - 1) / kSparseChunksPerPartial) : 0;
}

__host__ __device__ __forceinline__ int calc_evict_g(
    int pos, int w_loc, int chunk_size, int sink_tokens, int active_pages, int gist_budget) {
  const int sg = sink_tokens / chunk_size;
  if (gist_budget <= 0) return sg;
  const int eg = tph::calc_end_g(pos, w_loc, chunk_size);
  if (eg <= sg) return sg;
  if (active_pages <= 0) return eg;
  const int cpp = kPageTokens / chunk_size;
  const int keep = active_pages * cpp;
  const int far = eg - sg;
  if (far <= keep) return sg;
  const int evict_far = ((far - keep) / cpp) * cpp;
  return sg + evict_far;
}

__host__ __device__ __forceinline__ int calc_gist_count(int evict_g, int sink_g, int gist_budget) {
  if (gist_budget <= 0) return 0;
  const int evicted = evict_g - sink_g;
  if (evicted <= 0) return 0;
  return evicted < gist_budget ? evicted : gist_budget;
}

__host__ __device__ __forceinline__ int gist_partials(int n_gist) {
  return n_gist > 0 ? ((n_gist + kGistPerPartial - 1) / kGistPerPartial) : 0;
}

__device__ __forceinline__ uint64_t make_cache_tag(int g_visit, int hp, int c_in_page) {
  return (static_cast<uint64_t>(g_visit & 0xff) << 40) | (static_cast<uint64_t>(hp & 0xffffff) << 16) |
         static_cast<uint64_t>(c_in_page & 0xffff);
}

__device__ __forceinline__ int cache_set_hash(int g_visit, int hp, int c_in_page, int sets_mask) {
  uint32_t x = static_cast<uint32_t>(hp) * 2654435761u ^ static_cast<uint32_t>(c_in_page) * 40503u ^
               static_cast<uint32_t>(g_visit) * 2246822519u;
  x ^= x >> 16;
  return static_cast<int>(x) & sets_mask;
}

__device__ __forceinline__ uint16_t f32_to_ordered_u16(float v) {
  const float clamped = fminf(fmaxf(v, -65000.f), 65000.f);
  const uint16_t bits = __half_as_ushort(__float2half_rn(clamped));
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000u);
}

// Monotonic order-preserving IEEE-754 float -> uint32 mapping where 0u is strictly smaller than -INFINITY (0x007fffff),
// making 0u an exact identity element for atomicMax across all finite floats and -INFINITY.
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t u) {
  const uint32_t bits = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
  return __uint_as_float(bits);
}

__device__ __forceinline__ bool cid_in_sorted(const int* __restrict__ arr, int n, int target) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    const int v = arr[mid];
    if (v < target) lo = mid + 1;
    else if (v > target) hi = mid;
    else return true;
  }
  return false;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  return tph::e4m3_to_f32(b);
}

// ------------------------------------------------------------------------------- 1. Pool FP8 Index + Spill BF16 to Host
// Pools newly eligible chunks [done_g[slot] .. end_g(seg_pos[s])) from BF16 local KV (`loc_k/loc_v`, via `pt_loc`)
// into per-head contiguous exact BF16 pinned DEVICEMAP host backing store (`host_kv`, `[g_visit][hp][h][c][2][C][128]`,
// 8 KiB at C=16), invalidates matching per-(slot, head) HBM cache tags, and for far chunks `g >= sink_g` writes FP8
// E4M3 `{k_mean, v_mean, k_mid, k_rad}` at 0-based coarse slot `idx = g - sink_g`.
// Grid: (n_chunk_ctas, 8, nseg), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 2) pool_and_spill_kernel(PoolParams p) {
  constexpr size_t kBfPageElems = (size_t)kHkv * kPageTokens * kDim;
  constexpr size_t kBfHeadElems = (size_t)kPageTokens * kDim;
  constexpr size_t kFp8PageBytes = (size_t)kHkv * kPageTokens * kDim;
  constexpr size_t kFp8HeadBytes = (size_t)kPageTokens * kDim;

  const int s = static_cast<int>(blockIdx.z);
  const int h = static_cast<int>(blockIdx.y);
  const int slot = p.seg_slot[s];
  const int target_pos = p.seg_pos[s];
  const int end_g = tph::calc_end_g(target_pos, p.w_loc, p.chunk_size);
  int start_g = static_cast<int>(p.done_g[slot]);
  if (end_g < start_g) start_g = 0;
  if (end_g <= start_g || (p.chunk_size != 8 && p.chunk_size != 16)) return;

  const int d = static_cast<int>(threadIdx.x);  // 0..127
  const int C = p.chunk_size;
  const int sink_g = p.sink_tokens / C;
  const int chunks_per_page = kPageTokens / C;
  const size_t half_head_chunk_elems = (size_t)C * kDim;
  const size_t head_chunk_elems = 2 * half_head_chunk_elems;
  const int* ptl = p.pt_loc + (size_t)s * p.pt_loc_stride;
  const int* ptc = p.pt_crs + (size_t)s * p.pt_crs_stride;
  const int* pth = p.pt_host + (size_t)s * p.pt_host_stride;
  const float inv_c = 1.0f / static_cast<float>(C);

  for (int g = start_g + static_cast<int>(blockIdx.x); g < end_g; g += static_cast<int>(gridDim.x)) {
    const int tok0 = g * C;
    const int hp = pth[tok0 >> kPageShift];
    const int c_in_page = (tok0 & kPageMask) / C;
    const size_t host_idx = (((size_t)p.g_visit * p.num_host_pages + hp) * kHkv + h) * chunks_per_page + c_in_page;
    __nv_bfloat16* hk_base = reinterpret_cast<__nv_bfloat16*>(p.host_kv) + host_idx * head_chunk_elems;
    __nv_bfloat16* hv_base = hk_base + half_head_chunk_elems;

    // Coherency: invalidate any matching per-(slot, head) HBM hot-chunk cache entry for this rewritten host chunk.
    if (d < kCacheWays && p.cache_tags != nullptr && p.cache_sets_per_head > 0) {
      const uint64_t key = make_cache_tag(p.g_visit, hp, c_in_page);
      const int set = cache_set_hash(p.g_visit, hp, c_in_page, p.cache_sets_per_head - 1);
      uint64_t* head_tags = p.cache_tags + ((size_t)slot * kHkv + h) * p.cache_lines_per_head + set * kCacheWays;
      if (head_tags[d] == key) head_tags[d] = kInvalidTag;
    }

    if (g < sink_g) {
      // Exact sink tokens [0..sink_tokens): spill BF16 to host_kv (always attended in exact BF16 via Branch B).
      for (int j = 0; j < C; ++j) {
        const int tok = tok0 + j;
        const int src_p = ptl[tok >> kPageShift];
        const size_t src_off = (size_t)src_p * kBfPageElems + (size_t)h * kBfHeadElems + (size_t)(tok & kPageMask) * kDim + d;
        hk_base[(size_t)j * kDim + d] = p.loc_k[src_off];
        hv_base[(size_t)j * kDim + d] = p.loc_v[src_off];
      }
      continue;
    }

    float k_min = 1e30f, k_max = -1e30f, k_sum = 0.f, v_sum = 0.f;
    for (int j = 0; j < C; ++j) {
      const int tok = tok0 + j;
      const int src_p = ptl[tok >> kPageShift];
      const size_t src_off = (size_t)src_p * kBfPageElems + (size_t)h * kBfHeadElems + (size_t)(tok & kPageMask) * kDim + d;
      const __nv_bfloat16 kb = p.loc_k[src_off];
      const __nv_bfloat16 vb = p.loc_v[src_off];
      hk_base[(size_t)j * kDim + d] = kb;
      hv_base[(size_t)j * kDim + d] = vb;
      const float kf = __bfloat162float(kb);
      const float vf = __bfloat162float(vb);
      k_min = fminf(k_min, kf);
      k_max = fmaxf(k_max, kf);
      k_sum += kf;
      v_sum += vf;
    }
    const int dst_slot = g - sink_g;
    const int dst_p = ptc[dst_slot >> kPageShift];
    const size_t dst_off =
        (size_t)dst_p * kFp8PageBytes + (size_t)h * kFp8HeadBytes + (size_t)(dst_slot & kPageMask) * kDim + d;
    p.crs_k[dst_off] = glue::f2e4m3(k_sum * inv_c);
    p.crs_v[dst_off] = glue::f2e4m3(v_sum * inv_c);
    p.crs_kmin[dst_off] = glue::f2e4m3(0.5f * (k_min + k_max));
    p.crs_kmax[dst_off] = glue::f2e4m3(0.5f * (k_max - k_min));
  }
}

// ------------------------------------------------------------------------------- 1b. Bounded AsymKV Eviction & Global Merge
// Evicts newly aged-out far chunks [evict_done_g[slot] .. evict_g(seg_pos[s])) from HBM FP8 `crs_k/crs_v` into the
// per-(g_visit, slot, KV head) Bounded AsymKV BF16 gist bank `(gist_k, gist_v, gist_m, gist_log2m)`.
// Fast-exits immediately whenever `new_evict <= old_evict` (99.9% of decode steps).
// When the bank overflows `gist_budget`, runs exact mass-penalized global cosine-similarity centroid merging
// (`asymkv_global`, FP32 accumulation -> BF16 storage, exact mass conservation `sum_i m_i = (evict_g - sink_g) * C`).
// Grid: (1, 8, nseg), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2) evict_to_gist_kernel(GistEvictParams p) {
  if (p.gist_budget <= 0) return;
  const int s = static_cast<int>(blockIdx.z);
  const int h = static_cast<int>(blockIdx.y);
  const int slot = p.seg_slot[s];
  const int target_pos = p.seg_pos[s];
  const int sink_g = p.sink_tokens / p.chunk_size;
  const int new_evict = calc_evict_g(target_pos, p.w_loc, p.chunk_size, p.sink_tokens, p.active_pages, p.gist_budget);
  int old_evict = static_cast<int>(p.evict_done_g[slot]);
  if (old_evict < sink_g) old_evict = sink_g;
  if (new_evict <= old_evict) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int B = p.gist_budget;
  const int stride = p.gist_stride;
  const size_t head_base = ((size_t)slot * kHkv + h) * stride;
  __nv_bfloat16* gk = p.gist_k + head_base * kDim;
  __nv_bfloat16* gv = p.gist_v + head_base * kDim;
  float* gm = p.gist_m + head_base;
  float* glog2 = p.gist_log2m + head_base;
  uint16_t* knorm = p.gist_knorm + head_base * kDim;
  const int* ptc = p.pt_crs + (size_t)s * p.pt_crs_stride;
  constexpr size_t kFp8PageBytes = (size_t)kHkv * kPageTokens * kDim;
  constexpr size_t kFp8HeadBytes = (size_t)kPageTokens * kDim;
  const float c_mass = static_cast<float>(p.chunk_size);
  const float alpha = p.mass_alpha;

  __shared__ int s_best_j[kMaxGistWork];
  __shared__ float s_best_cost[kMaxGistWork];
  __shared__ uint8_t s_used[kMaxGistWork];
  __shared__ uint8_t s_alive[kMaxGistWork];
  __shared__ int s_pair_a[kGistBatchSlots];
  __shared__ int s_pair_b[kGistBatchSlots];
  __shared__ int s_npairs;
  __shared__ float s_rval[8];
  __shared__ int s_ridx[8];

  const int n_pin_raw = (p.pin_cnt != nullptr && p.pin_cid != nullptr) ? min(p.pin_cnt[slot], kMaxPinChunks) : 0;
  const int* slot_pins = (n_pin_raw > 0) ? (p.pin_cid + (size_t)slot * kMaxPinChunks) : nullptr;
  int n_prev_pin = 0;
  for (int i = 0; i < n_pin_raw; ++i) {
    const int pc = slot_pins[i];
    if (pc >= sink_g && pc < old_evict) ++n_prev_pin;
  }
  const int prev_ingested = max(0, (old_evict - sink_g) - n_prev_pin);
  int cur_n = min(B, prev_ingested);
  int g_cursor = old_evict;

  while (g_cursor < new_evict) {
    // Stage up to `kGistBatchSlots` (or remaining free capacity below B) incoming non-pinned chunks into [cur_n ..).
    const int max_add = (cur_n < B) ? (B - cur_n) : kGistBatchSlots;
    int add_n = 0;
    while (g_cursor < new_evict && add_n < max_add) {
      const int g_id = g_cursor++;
      if (n_pin_raw > 0 && cid_in_sorted(slot_pins, n_pin_raw, g_id)) continue;
      const int idx = g_id - sink_g;
      const int page = ptc[idx >> kPageShift];
      const size_t src_off = (size_t)page * kFp8PageBytes + (size_t)h * kFp8HeadBytes + (size_t)(idx & kPageMask) * kDim;
      const int dst_slot = cur_n + add_n;
      if (tid < kDim) {
        gk[(size_t)dst_slot * kDim + tid] = __float2bfloat16_rn(e4m3_to_f32(p.crs_k[src_off + tid]));
      } else {
        const int d = tid - kDim;
        gv[(size_t)dst_slot * kDim + d] = __float2bfloat16_rn(e4m3_to_f32(p.crs_v[src_off + d]));
      }
      if (tid == 0) gm[dst_slot] = c_mass;
      ++add_n;
    }
    if (add_n == 0) break;
    cur_n += add_n;
    __syncthreads();

    // If within budget, continue ingesting remaining chunks (log2_m updated once at the end).
    if (cur_n <= B) continue;

    // Exact mass-penalized global nearest-key centroid merging until `cur_n == B`.
    while (cur_n > B) {
      const int excess = cur_n - B;
      // 1. Unit-normalize keys `[0 .. cur_n)` into L2-resident FP16 `knorm`.
      for (int i = w; i < cur_n; i += 8) {
        const __nv_bfloat16* kr = gk + (size_t)i * kDim + lane * 4;
        const float x0 = __bfloat162float(kr[0]);
        const float x1 = __bfloat162float(kr[1]);
        const float x2 = __bfloat162float(kr[2]);
        const float x3 = __bfloat162float(kr[3]);
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, sh);
        const float inv = rsqrtf(ss + 1e-12f);
        uint16_t* dst = knorm + (size_t)i * kDim + lane * 4;
        const __half2 h01 = __floats2half2_rn(x0 * inv, x1 * inv);
        const __half2 h23 = __floats2half2_rn(x2 * inv, x3 * inv);
        *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                    *reinterpret_cast<const uint32_t*>(&h23));
      }
      for (int i = tid; i < cur_n; i += 256) {
        s_used[i] = 0u;
        s_alive[i] = 1u;
      }
      __syncthreads();

      // 2. For every row `i < cur_n - 1`, find its cheapest partner `j > i` via mass-penalized cosine distance.
      for (int i = w; i < cur_n - 1; i += 8) {
        const uint2 vi = *reinterpret_cast<const uint2*>(knorm + (size_t)i * kDim + lane * 4);
        const float2 fi0 = __half22float2(*reinterpret_cast<const __half2*>(&vi.x));
        const float2 fi1 = __half22float2(*reinterpret_cast<const __half2*>(&vi.y));
        const float mi = gm[i];
        float best_c = 1e30f;
        int best_j = i + 1;
        for (int j = i + 1; j < cur_n; ++j) {
          const uint2 vj = *reinterpret_cast<const uint2*>(knorm + (size_t)j * kDim + lane * 4);
          const float2 fj0 = __half22float2(*reinterpret_cast<const __half2*>(&vj.x));
          const float2 fj1 = __half22float2(*reinterpret_cast<const __half2*>(&vj.y));
          float dot = fi0.x * fj0.x + fi0.y * fj0.y + fi1.x * fj1.x + fi1.y * fj1.y;
#pragma unroll
          for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);
          if (lane == 0) {
            const float dist = fmaxf(0.f, 1.f - dot);
            const float cost = dist * (1.f + alpha * log1pf(mi + gm[j]));
            if (cost < best_c) {
              best_c = cost;
              best_j = j;
            }
          }
        }
        if (lane == 0) {
          s_best_cost[i] = best_c;
          s_best_j[i] = best_j;
        }
      }
      if (tid == 0) s_npairs = 0;
      __syncthreads();

      // 3. Greedily select up to `excess` disjoint cheapest `(i, best_j[i])` pairs.
      const int max_pick = min(excess, kGistBatchSlots);
      for (int step = 0; step < max_pick; ++step) {
        float my_c = 1e30f;
        int my_i = -1;
        for (int i = tid; i < cur_n - 1; i += 256) {
          if (s_used[i] == 0u) {
            const int j = s_best_j[i];
            if (s_used[j] == 0u) {
              const float c = s_best_cost[i];
              if (c < my_c) {
                my_c = c;
                my_i = i;
              }
            }
          }
        }
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
          const float oc = __shfl_xor_sync(0xffffffffu, my_c, sh);
          const int oi = __shfl_xor_sync(0xffffffffu, my_i, sh);
          if (oc < my_c || (oc == my_c && oi >= 0 && (my_i < 0 || oi < my_i))) {
            my_c = oc;
            my_i = oi;
          }
        }
        if (lane == 0) {
          s_rval[w] = my_c;
          s_ridx[w] = my_i;
        }
        __syncthreads();
        if (tid == 0) {
          float bc = 1e30f;
          int bi = -1;
          for (int k = 0; k < 8; ++k) {
            if (s_ridx[k] >= 0 && (s_rval[k] < bc || (s_rval[k] == bc && (bi < 0 || s_ridx[k] < bi)))) {
              bc = s_rval[k];
              bi = s_ridx[k];
            }
          }
          if (bi >= 0) {
            const int bj = s_best_j[bi];
            s_used[bi] = 1u;
            s_used[bj] = 1u;
            s_pair_a[step] = bi;
            s_pair_b[step] = bj;
            s_npairs = step + 1;
          }
        }
        __syncthreads();
        if (s_npairs <= step) break;
      }

      // 4. Mass-weighted FP32 centroid merge for all selected disjoint pairs `(a, b)`.
      const int npairs = s_npairs;
      for (int p_i = 0; p_i < npairs; ++p_i) {
        const int a = s_pair_a[p_i];
        const int b = s_pair_b[p_i];
        const float ma = gm[a];
        const float mb = gm[b];
        const float mt = ma + mb;
        const float wa = ma / mt;
        const float wb = mb / mt;
        if (tid < kDim) {
          const float ka = __bfloat162float(gk[(size_t)a * kDim + tid]);
          const float kb = __bfloat162float(gk[(size_t)b * kDim + tid]);
          gk[(size_t)a * kDim + tid] = __float2bfloat16_rn(wa * ka + wb * kb);
        } else {
          const int d = tid - kDim;
          const float va = __bfloat162float(gv[(size_t)a * kDim + d]);
          const float vb = __bfloat162float(gv[(size_t)b * kDim + d]);
          gv[(size_t)a * kDim + d] = __float2bfloat16_rn(wa * va + wb * vb);
        }
        if (tid == 0) {
          gm[a] = mt;
          s_alive[b] = 0u;
        }
      }
      __syncthreads();

      // 5. O(npairs) permutation-invariant hole fill: move alive tail entries >= new_n into dead holes < new_n.
      const int new_n = cur_n - npairs;
      if (tid == 0) {
        int tail = cur_n - 1;
        int nswaps = 0;
        for (int p_i = 0; p_i < npairs; ++p_i) {
          const int hole = s_pair_b[p_i];
          if (hole < new_n) {
            while (tail >= new_n && s_alive[tail] == 0u) --tail;
            s_pair_a[nswaps] = hole;
            s_pair_b[nswaps] = tail;
            s_alive[tail] = 0u;
            ++nswaps;
            --tail;
          }
        }
        s_npairs = nswaps;
      }
      __syncthreads();
      const int nswaps = s_npairs;
      for (int sw = 0; sw < nswaps; ++sw) {
        const int dst_i = s_pair_a[sw];
        const int src_i = s_pair_b[sw];
        if (tid < kDim) {
          gk[(size_t)dst_i * kDim + tid] = gk[(size_t)src_i * kDim + tid];
        } else {
          const int d = tid - kDim;
          gv[(size_t)dst_i * kDim + d] = gv[(size_t)src_i * kDim + d];
        }
        if (tid == 0) gm[dst_i] = gm[src_i];
      }
      cur_n = new_n;
      __syncthreads();
    }
  }

  // Write exact `log2(m_i)` bias for live gist centroids `[0 .. cur_n)` and safe masked zeros
  // for any skipped-pin trailing slots `[cur_n .. calc_gist_count(new_evict, sink_g, B))`.
  const int nom_n = calc_gist_count(new_evict, sink_g, B);
  for (int i = tid; i < cur_n; i += 256) {
    glog2[i] = log2f(fmaxf(gm[i], 1.f));
  }
  for (int i = cur_n; i < nom_n; ++i) {
    if (tid < kDim) {
      gk[(size_t)i * kDim + tid] = __float2bfloat16_rn(0.f);
    } else {
      gv[(size_t)i * kDim + (tid - kDim)] = __float2bfloat16_rn(0.f);
    }
    if (tid == 0) {
      gm[i] = 0.f;
      glog2[i] = -INFINITY;
    }
  }
}

// ------------------------------------------------------------------------------- 2a. Stage-1a Tensor-Core Dual-Set Row Max
// Pass 1 of exact per-(KV-head g, row r, GQA-head gh) max-normalized Quest scoring using FP16 Tensor-Core MMA
// (`da::mma<false>`, m16n8k16, 16 chunks/warp/iter = 64 chunks/CTA/iter).
// Fast path (`R == 1`): Q held purely in registers (zero SMEM in inner loop).
// Speculative path (`R > 1`): Q staged in 12 KiB SMEM (`NT <= 6`) so anchor row 0 and speculative rows `1..R-1`
// are scored in one Tensor-Core sweep with zero scalar inner-loop overhead.
// Fast-exits immediately whenever `n_far <= k_far` (all far chunks fit in anchor top-K).
// Grid: (score_blks, 8, n_dec), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) quest_rmax_decode_kernel(QuestParams p) {
  using namespace da;
  const int s = static_cast<int>(blockIdx.z);
  const int g = static_cast<int>(blockIdx.y);
  const int pos0 = p.ctx[s];
  const int end_g = tph::calc_end_g(pos0, p.w_loc, p.chunk_size);
  const int sink_g = p.sink_tokens / p.chunk_size;
  const int evict_g = calc_evict_g(pos0, p.w_loc, p.chunk_size, p.sink_tokens, p.active_pages, p.gist_budget);
  const int start_far = max(0, evict_g - sink_g);
  const int n_far = max(0, end_g - evict_g);
  const int k_far = min(p.topk, kMaxAnchorTopK - sink_g);
  if (n_far <= k_far) return;

  const int R = p.nrows ? p.nrows[s] : p.R;
  const int nq = kGqa * R;  // 3..48
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int tq = lane & 3;
  const int ca = 2 * tq;
  const int cb = ca + 1;
  const int row0 = p.row0[s];
  const int* ptc = p.pt_crs + (size_t)s * p.pt_stride;
  constexpr size_t kFp8PageBytes = (size_t)kHkv * kPageTokens * kDim;
  constexpr size_t kFp8HeadBytes = (size_t)kPageTokens * kDim;
  constexpr float kQuestScale = 0.08838834764831845f * 256.0f;
  const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
  const int step = static_cast<int>(gridDim.x) * 64;

  __shared__ uint2 s_q[6 * 8 * 32];
  __shared__ float s_wmax[4][48];

  if (R == 1) {
    const uint16_t* qbase = p.q + ((size_t)row0 * kHq + g * kGqa) * kDim;
    const uint16_t* qrow = qbase + (size_t)(gr < kGqa ? gr : 0) * kDim;
    uint32_t qm[8][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 v = *reinterpret_cast<const uint4*>(qrow + tq * 32 + j * 8);
      qm[2 * j][0] = bf2_to_h2(v.x);
      qm[2 * j][1] = bf2_to_h2(v.y);
      qm[2 * j + 1][0] = bf2_to_h2(v.z);
      qm[2 * j + 1][1] = bf2_to_h2(v.w);
    }

    float lmax_a = -INFINITY;
    float lmax_b = -INFINITY;
    for (int idx0 = (static_cast<int>(blockIdx.x) * 4 + w) * 16; idx0 < n_far; idx0 += step) {
      const int abs_idx0 = start_far + idx0;
      const int page = ptc[abs_idx0 >> kPageShift];
      const size_t base_off = (size_t)page * kFp8PageBytes + (size_t)g * kFp8HeadBytes +
                              (size_t)(abs_idx0 & kPageMask) * kDim + (size_t)gr * kDim + tq * 32;
      const bool v0 = (idx0 + gr) < n_far;
      const bool v1 = (idx0 + gr + 8) < n_far;
      const uint8_t* pm = p.crs_kmin + base_off;
      const uint8_t* pr = p.crs_kmax + base_off;
      const uint4 km00 = v0 ? ldg16(pm) : zz;
      const uint4 km01 = v0 ? ldg16(pm + 16) : zz;
      const uint4 km10 = v1 ? ldg16(pm + 8 * kDim) : zz;
      const uint4 km11 = v1 ? ldg16(pm + 8 * kDim + 16) : zz;
      const uint4 kr00 = v0 ? ldg16(pr) : zz;
      const uint4 kr01 = v0 ? ldg16(pr + 16) : zz;
      const uint4 kr10 = v1 ? ldg16(pr + 8 * kDim) : zz;
      const uint4 kr11 = v1 ? ldg16(pr + 8 * kDim + 16) : zz;

      const uint32_t m0[8] = {km00.x, km00.y, km00.z, km00.w, km01.x, km01.y, km01.z, km01.w};
      const uint32_t m1[8] = {km10.x, km10.y, km10.z, km10.w, km11.x, km11.y, km11.z, km11.w};
      const uint32_t r0[8] = {kr00.x, kr00.y, kr00.z, kr00.w, kr01.x, kr01.y, kr01.z, kr01.w};
      const uint32_t r1[8] = {kr10.x, kr10.y, kr10.z, kr10.w, kr11.x, kr11.y, kr11.z, kr11.w};
      float sn[4] = {0.f, 0.f, 0.f, 0.f};
      // Match R > 1 FP32 accumulation order exactly (k_mid pass then k_rad pass) for bit-exact row-0 invariance.
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t b0 = qm[kk][0];
        const uint32_t b1 = qm[kk][1];
        const uint32_t am0 = place2(m0[kk], m0[kk], psel(0, 1));
        const uint32_t am2 = place2(m0[kk], m0[kk], psel(2, 3));
        const uint32_t am1 = place2(m1[kk], m1[kk], psel(0, 1));
        const uint32_t am3 = place2(m1[kk], m1[kk], psel(2, 3));
        mma<false>(sn, am0, am1, am2, am3, b0, b1);
      }
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t b0 = qm[kk][0];
        const uint32_t b1 = qm[kk][1];
        const uint32_t ar0 = place2(r0[kk], r0[kk], psel(0, 1));
        const uint32_t ar2 = place2(r0[kk], r0[kk], psel(2, 3));
        const uint32_t ar1 = place2(r1[kk], r1[kk], psel(0, 1));
        const uint32_t ar3 = place2(r1[kk], r1[kk], psel(2, 3));
        mma<false>(sn, ar0, ar1, ar2, ar3, b0 & 0x7fff7fffu, b1 & 0x7fff7fffu);
      }
      if (v0) {
        lmax_a = fmaxf(lmax_a, sn[0]);
        lmax_b = fmaxf(lmax_b, sn[1]);
      }
      if (v1) {
        lmax_a = fmaxf(lmax_a, sn[2]);
        lmax_b = fmaxf(lmax_b, sn[3]);
      }
    }
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
      lmax_a = fmaxf(lmax_a, __shfl_xor_sync(0xffffffffu, lmax_a, sh));
      lmax_b = fmaxf(lmax_b, __shfl_xor_sync(0xffffffffu, lmax_b, sh));
    }
    if (gr == 0) {
      if (ca < kGqa) s_wmax[w][ca] = lmax_a * kQuestScale;
      if (cb < kGqa) s_wmax[w][cb] = lmax_b * kQuestScale;
    }
    __syncthreads();
    if (tid < kGqa) {
      const float mx = fmaxf(fmaxf(s_wmax[0][tid], s_wmax[1][tid]), fmaxf(s_wmax[2][tid], s_wmax[3][tid]));
      if (mx > -INFINITY) {
        atomicMax(p.row_max + ((size_t)s * kHkv + g) * 48 + tid, f32_to_ordered_u32(mx));
      }
    }
    return;
  }

  // Speculative path (R = 2..16, nq = 6..48): cooperative Q staging into 12 KiB SMEM.
  const int nt_q = (nq + 7) >> 3;  // 1..6
  const uint16_t* qbase = p.q + ((size_t)row0 * kHq + g * kGqa) * kDim;
  auto qrow = [&](int col) -> const uint16_t* {
    const int cc = (col < nq) ? col : 0;
    return qbase + ((size_t)(cc / kGqa) * kHq + (cc % kGqa)) * kDim;
  };
  for (int u = 0; u < nt_q; ++u) {
    const uint16_t* rq = qrow(8 * u + gr);
    const uint4 v = *reinterpret_cast<const uint4*>(rq + tq * 32 + w * 8);
    s_q[(u * 8 + 2 * w) * 32 + lane] = make_uint2(bf2_to_h2(v.x), bf2_to_h2(v.y));
    s_q[(u * 8 + 2 * w + 1) * 32 + lane] = make_uint2(bf2_to_h2(v.z), bf2_to_h2(v.w));
  }
  __syncthreads();

  float lmax_a[6], lmax_b[6];
#pragma unroll
  for (int u = 0; u < 6; ++u) lmax_a[u] = lmax_b[u] = -INFINITY;

  for (int idx0 = (static_cast<int>(blockIdx.x) * 4 + w) * 16; idx0 < n_far; idx0 += step) {
    const int abs_idx0 = start_far + idx0;
    const int page = ptc[abs_idx0 >> kPageShift];
    const size_t base_off = (size_t)page * kFp8PageBytes + (size_t)g * kFp8HeadBytes +
                            (size_t)(abs_idx0 & kPageMask) * kDim + (size_t)gr * kDim + tq * 32;
    const bool v0 = (idx0 + gr) < n_far;
    const bool v1 = (idx0 + gr + 8) < n_far;
    float sn[6][4];
#pragma unroll
    for (int u = 0; u < 6; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;

    // k_mid pass (keeps live K registers at 16 instead of 32 -> zero spills).
    {
      const uint8_t* pm = p.crs_kmin + base_off;
      const uint4 k00 = v0 ? ldg16(pm) : zz;
      const uint4 k01 = v0 ? ldg16(pm + 16) : zz;
      const uint4 k10 = v1 ? ldg16(pm + 8 * kDim) : zz;
      const uint4 k11 = v1 ? ldg16(pm + 8 * kDim + 16) : zz;
      const uint32_t m0[8] = {k00.x, k00.y, k00.z, k00.w, k01.x, k01.y, k01.z, k01.w};
      const uint32_t m1[8] = {k10.x, k10.y, k10.z, k10.w, k11.x, k11.y, k11.z, k11.w};
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t am0 = place2(m0[kk], m0[kk], psel(0, 1));
        const uint32_t am2 = place2(m0[kk], m0[kk], psel(2, 3));
        const uint32_t am1 = place2(m1[kk], m1[kk], psel(0, 1));
        const uint32_t am3 = place2(m1[kk], m1[kk], psel(2, 3));
#pragma unroll
        for (int u = 0; u < 6; ++u) {
          if (u >= nt_q) break;
          const uint2 qb = s_q[(u * 8 + kk) * 32 + lane];
          mma<false>(sn[u], am0, am1, am2, am3, qb.x, qb.y);
        }
      }
    }
    // k_rad pass with |Q|.
    {
      const uint8_t* pr = p.crs_kmax + base_off;
      const uint4 k00 = v0 ? ldg16(pr) : zz;
      const uint4 k01 = v0 ? ldg16(pr + 16) : zz;
      const uint4 k10 = v1 ? ldg16(pr + 8 * kDim) : zz;
      const uint4 k11 = v1 ? ldg16(pr + 8 * kDim + 16) : zz;
      const uint32_t r0[8] = {k00.x, k00.y, k00.z, k00.w, k01.x, k01.y, k01.z, k01.w};
      const uint32_t r1[8] = {k10.x, k10.y, k10.z, k10.w, k11.x, k11.y, k11.z, k11.w};
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t ar0 = place2(r0[kk], r0[kk], psel(0, 1));
        const uint32_t ar2 = place2(r0[kk], r0[kk], psel(2, 3));
        const uint32_t ar1 = place2(r1[kk], r1[kk], psel(0, 1));
        const uint32_t ar3 = place2(r1[kk], r1[kk], psel(2, 3));
#pragma unroll
        for (int u = 0; u < 6; ++u) {
          if (u >= nt_q) break;
          const uint2 qb = s_q[(u * 8 + kk) * 32 + lane];
          mma<false>(sn[u], ar0, ar1, ar2, ar3, qb.x & 0x7fff7fffu, qb.y & 0x7fff7fffu);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < 6; ++u) {
      if (u >= nt_q) break;
      if (v0) {
        lmax_a[u] = fmaxf(lmax_a[u], sn[u][0]);
        lmax_b[u] = fmaxf(lmax_b[u], sn[u][1]);
      }
      if (v1) {
        lmax_a[u] = fmaxf(lmax_a[u], sn[u][2]);
        lmax_b[u] = fmaxf(lmax_b[u], sn[u][3]);
      }
    }
  }

#pragma unroll
  for (int u = 0; u < 6; ++u) {
    if (u >= nt_q) break;
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
      lmax_a[u] = fmaxf(lmax_a[u], __shfl_xor_sync(0xffffffffu, lmax_a[u], sh));
      lmax_b[u] = fmaxf(lmax_b[u], __shfl_xor_sync(0xffffffffu, lmax_b[u], sh));
    }
    if (gr == 0) {
      if (8 * u + ca < nq) s_wmax[w][8 * u + ca] = lmax_a[u] * kQuestScale;
      if (8 * u + cb < nq) s_wmax[w][8 * u + cb] = lmax_b[u] * kQuestScale;
    }
  }
  __syncthreads();

  if (tid < nq) {
    const float mx = fmaxf(fmaxf(s_wmax[0][tid], s_wmax[1][tid]), fmaxf(s_wmax[2][tid], s_wmax[3][tid]));
    if (mx > -INFINITY) {
      atomicMax(p.row_max + ((size_t)s * kHkv + g) * 48 + tid, f32_to_ordered_u32(mx));
    }
  }
}

// ------------------------------------------------------------------------------- 2b. Stage-1b Tensor-Core Dual-Set Scorer
// Pass 2: writes packed u32 `(spec_u16 << 16) | anchor_u16` per far chunk into `score_buf` (`da_opart` u32 alias):
//   - low 16 bits (`anchor_u16`): exact `max_{gh in 0..2} (quest_ub(row0, gh, idx) - rmax[gh])` — 100% bit-exact to
//     `R == 1` and strictly invariant to speculative draft tokens `d_1..d_{R-1}` (guarantees Leviathan `sdist` PASS).
//   - high 16 bits (`spec_u16`, written when `R > 1`): `max_{qi in 3..3*R-1} (quest_ub(qi, idx) - rmax[qi])` so
//     speculative verify rows `1..R-1` retrieve up to `kSpecSuppTopK` (128) supplementary exact BF16 chunks.
// Grid: (score_blks, 8, n_dec), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) quest_score_decode_kernel(QuestParams p) {
  using namespace da;
  const int s = static_cast<int>(blockIdx.z);
  const int g = static_cast<int>(blockIdx.y);
  const int pos0 = p.ctx[s];
  const int end_g = tph::calc_end_g(pos0, p.w_loc, p.chunk_size);
  const int sink_g = p.sink_tokens / p.chunk_size;
  const int evict_g = calc_evict_g(pos0, p.w_loc, p.chunk_size, p.sink_tokens, p.active_pages, p.gist_budget);
  const int start_far = max(0, evict_g - sink_g);
  const int n_far = max(0, end_g - evict_g);
  const int k_far = min(p.topk, kMaxAnchorTopK - sink_g);
  if (n_far <= k_far) return;

  const int R = p.nrows ? p.nrows[s] : p.R;
  const int nq = kGqa * R;
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int tq = lane & 3;
  const int ca = 2 * tq;
  const int cb = ca + 1;
  const int row0 = p.row0[s];
  const int* ptc = p.pt_crs + (size_t)s * p.pt_stride;
  constexpr size_t kFp8PageBytes = (size_t)kHkv * kPageTokens * kDim;
  constexpr size_t kFp8HeadBytes = (size_t)kPageTokens * kDim;
  constexpr float kQuestScale = 0.08838834764831845f * 256.0f;
  const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
  const int step = static_cast<int>(gridDim.x) * 64;
  uint32_t* out32 = reinterpret_cast<uint32_t*>(p.score_buf) + ((size_t)s * kHkv + g) * p.score_stride;

  if (R == 1) {
    const uint16_t* qbase = p.q + ((size_t)row0 * kHq + g * kGqa) * kDim;
    const uint16_t* qrow = qbase + (size_t)(gr < kGqa ? gr : 0) * kDim;
    uint32_t qm[8][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 v = *reinterpret_cast<const uint4*>(qrow + tq * 32 + j * 8);
      qm[2 * j][0] = bf2_to_h2(v.x);
      qm[2 * j][1] = bf2_to_h2(v.y);
      qm[2 * j + 1][0] = bf2_to_h2(v.z);
      qm[2 * j + 1][1] = bf2_to_h2(v.w);
    }
    const uint32_t* rm_ptr = p.row_max + ((size_t)s * kHkv + g) * 48;
    const float rmax_a = (ca < kGqa && rm_ptr[ca] > 0u) ? ordered_u32_to_f32(rm_ptr[ca]) : 0.f;
    const float rmax_b = (cb < kGqa && rm_ptr[cb] > 0u) ? ordered_u32_to_f32(rm_ptr[cb]) : 0.f;

    for (int idx0 = (static_cast<int>(blockIdx.x) * 4 + w) * 16; idx0 < n_far; idx0 += step) {
      const int abs_idx0 = start_far + idx0;
      const int page = ptc[abs_idx0 >> kPageShift];
      const size_t base_off = (size_t)page * kFp8PageBytes + (size_t)g * kFp8HeadBytes +
                              (size_t)(abs_idx0 & kPageMask) * kDim + (size_t)gr * kDim + tq * 32;
      const bool v0 = (idx0 + gr) < n_far;
      const bool v1 = (idx0 + gr + 8) < n_far;
      const uint8_t* pm = p.crs_kmin + base_off;
      const uint8_t* pr = p.crs_kmax + base_off;
      const uint4 km00 = v0 ? ldg16(pm) : zz;
      const uint4 km01 = v0 ? ldg16(pm + 16) : zz;
      const uint4 km10 = v1 ? ldg16(pm + 8 * kDim) : zz;
      const uint4 km11 = v1 ? ldg16(pm + 8 * kDim + 16) : zz;
      const uint4 kr00 = v0 ? ldg16(pr) : zz;
      const uint4 kr01 = v0 ? ldg16(pr + 16) : zz;
      const uint4 kr10 = v1 ? ldg16(pr + 8 * kDim) : zz;
      const uint4 kr11 = v1 ? ldg16(pr + 8 * kDim + 16) : zz;

      const uint32_t m0[8] = {km00.x, km00.y, km00.z, km00.w, km01.x, km01.y, km01.z, km01.w};
      const uint32_t m1[8] = {km10.x, km10.y, km10.z, km10.w, km11.x, km11.y, km11.z, km11.w};
      const uint32_t r0[8] = {kr00.x, kr00.y, kr00.z, kr00.w, kr01.x, kr01.y, kr01.z, kr01.w};
      const uint32_t r1[8] = {kr10.x, kr10.y, kr10.z, kr10.w, kr11.x, kr11.y, kr11.z, kr11.w};
      float sn[4] = {0.f, 0.f, 0.f, 0.f};
      // Match R > 1 FP32 accumulation order exactly (k_mid pass then k_rad pass) for bit-exact row-0 invariance.
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t b0 = qm[kk][0];
        const uint32_t b1 = qm[kk][1];
        const uint32_t am0 = place2(m0[kk], m0[kk], psel(0, 1));
        const uint32_t am2 = place2(m0[kk], m0[kk], psel(2, 3));
        const uint32_t am1 = place2(m1[kk], m1[kk], psel(0, 1));
        const uint32_t am3 = place2(m1[kk], m1[kk], psel(2, 3));
        mma<false>(sn, am0, am1, am2, am3, b0, b1);
      }
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t b0 = qm[kk][0];
        const uint32_t b1 = qm[kk][1];
        const uint32_t ar0 = place2(r0[kk], r0[kk], psel(0, 1));
        const uint32_t ar2 = place2(r0[kk], r0[kk], psel(2, 3));
        const uint32_t ar1 = place2(r1[kk], r1[kk], psel(0, 1));
        const uint32_t ar3 = place2(r1[kk], r1[kk], psel(2, 3));
        mma<false>(sn, ar0, ar1, ar2, ar3, b0 & 0x7fff7fffu, b1 & 0x7fff7fffu);
      }

      float b0 = -INFINITY;
      float b1 = -INFINITY;
      if (ca < kGqa) {
        b0 = fmaxf(b0, fmaf(sn[0], kQuestScale, -rmax_a));
        b1 = fmaxf(b1, fmaf(sn[2], kQuestScale, -rmax_a));
      }
      if (cb < kGqa) {
        b0 = fmaxf(b0, fmaf(sn[1], kQuestScale, -rmax_b));
        b1 = fmaxf(b1, fmaf(sn[3], kQuestScale, -rmax_b));
      }
      b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, 1));
      b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, 1));
      if (tq == 0) {
        if (v0) out32[idx0 + gr] = static_cast<uint32_t>(f32_to_ordered_u16(b0));
        if (v1) out32[idx0 + gr + 8] = static_cast<uint32_t>(f32_to_ordered_u16(b1));
      }
    }
    return;
  }

  // Speculative path (R = 2..16): compute both anchor_u16 (row 0) and spec_u16 (rows 1..R-1) in one TC sweep.
  __shared__ uint2 s_q[6 * 8 * 32];
  __shared__ float s_rmax[48];
  const int nt_q = (nq + 7) >> 3;
  const uint16_t* qbase = p.q + ((size_t)row0 * kHq + g * kGqa) * kDim;
  auto qrow = [&](int col) -> const uint16_t* {
    const int cc = (col < nq) ? col : 0;
    return qbase + ((size_t)(cc / kGqa) * kHq + (cc % kGqa)) * kDim;
  };
  for (int u = 0; u < nt_q; ++u) {
    const uint16_t* rq = qrow(8 * u + gr);
    const uint4 v = *reinterpret_cast<const uint4*>(rq + tq * 32 + w * 8);
    s_q[(u * 8 + 2 * w) * 32 + lane] = make_uint2(bf2_to_h2(v.x), bf2_to_h2(v.y));
    s_q[(u * 8 + 2 * w + 1) * 32 + lane] = make_uint2(bf2_to_h2(v.z), bf2_to_h2(v.w));
  }
  if (tid < nq) {
    const uint32_t u = p.row_max[((size_t)s * kHkv + g) * 48 + tid];
    s_rmax[tid] = (u > 0u) ? ordered_u32_to_f32(u) : 0.f;
  }
  __syncthreads();

  for (int idx0 = (static_cast<int>(blockIdx.x) * 4 + w) * 16; idx0 < n_far; idx0 += step) {
    const int abs_idx0 = start_far + idx0;
    const int page = ptc[abs_idx0 >> kPageShift];
    const size_t base_off = (size_t)page * kFp8PageBytes + (size_t)g * kFp8HeadBytes +
                            (size_t)(abs_idx0 & kPageMask) * kDim + (size_t)gr * kDim + tq * 32;
    const bool v0 = (idx0 + gr) < n_far;
    const bool v1 = (idx0 + gr + 8) < n_far;
    float sn[6][4];
#pragma unroll
    for (int u = 0; u < 6; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;

    {
      const uint8_t* pm = p.crs_kmin + base_off;
      const uint4 k00 = v0 ? ldg16(pm) : zz;
      const uint4 k01 = v0 ? ldg16(pm + 16) : zz;
      const uint4 k10 = v1 ? ldg16(pm + 8 * kDim) : zz;
      const uint4 k11 = v1 ? ldg16(pm + 8 * kDim + 16) : zz;
      const uint32_t m0[8] = {k00.x, k00.y, k00.z, k00.w, k01.x, k01.y, k01.z, k01.w};
      const uint32_t m1[8] = {k10.x, k10.y, k10.z, k10.w, k11.x, k11.y, k11.z, k11.w};
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t am0 = place2(m0[kk], m0[kk], psel(0, 1));
        const uint32_t am2 = place2(m0[kk], m0[kk], psel(2, 3));
        const uint32_t am1 = place2(m1[kk], m1[kk], psel(0, 1));
        const uint32_t am3 = place2(m1[kk], m1[kk], psel(2, 3));
#pragma unroll
        for (int u = 0; u < 6; ++u) {
          if (u >= nt_q) break;
          const uint2 qb = s_q[(u * 8 + kk) * 32 + lane];
          mma<false>(sn[u], am0, am1, am2, am3, qb.x, qb.y);
        }
      }
    }
    {
      const uint8_t* pr = p.crs_kmax + base_off;
      const uint4 k00 = v0 ? ldg16(pr) : zz;
      const uint4 k01 = v0 ? ldg16(pr + 16) : zz;
      const uint4 k10 = v1 ? ldg16(pr + 8 * kDim) : zz;
      const uint4 k11 = v1 ? ldg16(pr + 8 * kDim + 16) : zz;
      const uint32_t r0[8] = {k00.x, k00.y, k00.z, k00.w, k01.x, k01.y, k01.z, k01.w};
      const uint32_t r1[8] = {k10.x, k10.y, k10.z, k10.w, k11.x, k11.y, k11.z, k11.w};
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint32_t ar0 = place2(r0[kk], r0[kk], psel(0, 1));
        const uint32_t ar2 = place2(r0[kk], r0[kk], psel(2, 3));
        const uint32_t ar1 = place2(r1[kk], r1[kk], psel(0, 1));
        const uint32_t ar3 = place2(r1[kk], r1[kk], psel(2, 3));
#pragma unroll
        for (int u = 0; u < 6; ++u) {
          if (u >= nt_q) break;
          const uint2 qb = s_q[(u * 8 + kk) * 32 + lane];
          mma<false>(sn[u], ar0, ar1, ar2, ar3, qb.x & 0x7fff7fffu, qb.y & 0x7fff7fffu);
        }
      }
    }

    // Anchor score (row 0, cols 0..2 ONLY) — bit-exact to R == 1.
    float a0 = -INFINITY;
    float a1 = -INFINITY;
    if (ca < kGqa) {
      a0 = fmaxf(a0, fmaf(sn[0][0], kQuestScale, -s_rmax[ca]));
      a1 = fmaxf(a1, fmaf(sn[0][2], kQuestScale, -s_rmax[ca]));
    }
    if (cb < kGqa) {
      a0 = fmaxf(a0, fmaf(sn[0][1], kQuestScale, -s_rmax[cb]));
      a1 = fmaxf(a1, fmaf(sn[0][3], kQuestScale, -s_rmax[cb]));
    }
    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 1));
    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 1));

    // Speculative score (rows 1..R-1, cols 3..nq-1 ONLY).
    float sp0 = -INFINITY;
    float sp1 = -INFINITY;
#pragma unroll
    for (int u = 0; u < 6; ++u) {
      if (u >= nt_q) break;
      const int c_a = 8 * u + ca;
      const int c_b = 8 * u + cb;
      if (c_a >= kGqa && c_a < nq) {
        sp0 = fmaxf(sp0, fmaf(sn[u][0], kQuestScale, -s_rmax[c_a]));
        sp1 = fmaxf(sp1, fmaf(sn[u][2], kQuestScale, -s_rmax[c_a]));
      }
      if (c_b >= kGqa && c_b < nq) {
        sp0 = fmaxf(sp0, fmaf(sn[u][1], kQuestScale, -s_rmax[c_b]));
        sp1 = fmaxf(sp1, fmaf(sn[u][3], kQuestScale, -s_rmax[c_b]));
      }
    }
    sp0 = fmaxf(sp0, __shfl_xor_sync(0xffffffffu, sp0, 1));
    sp0 = fmaxf(sp0, __shfl_xor_sync(0xffffffffu, sp0, 2));
    sp1 = fmaxf(sp1, __shfl_xor_sync(0xffffffffu, sp1, 1));
    sp1 = fmaxf(sp1, __shfl_xor_sync(0xffffffffu, sp1, 2));

    if (tq == 0) {
      if (v0) {
        out32[idx0 + gr] =
            static_cast<uint32_t>(f32_to_ordered_u16(a0)) | (static_cast<uint32_t>(f32_to_ordered_u16(sp0)) << 16);
      }
      if (v1) {
        out32[idx0 + gr + 8] =
            static_cast<uint32_t>(f32_to_ordered_u16(a1)) | (static_cast<uint32_t>(f32_to_ordered_u16(sp1)) << 16);
      }
    }
  }
}

// ------------------------------------------------------------------------------- 3. Stage-1c Per-Head Dual-Set Top-K + HBM Cache
// Resets `row_max` to 0 for the next call, selects exact BF16 sink chunks [0..sink_g) + anchor row 0's deterministic
// radix Top-K_far far chunks + (when R > 1) up to `kSpecSuppTopK` (128) disjoint supplementary far chunks in a
// separate sorted tail partition, and runs race-free 4-way HBM cache lookup/allocation.
// Grid: (1, 8, n_dec), Block: (256, 1, 1).
__global__ void __launch_bounds__(256, 2) quest_select_decode_kernel(QuestParams p) {
  const int s = static_cast<int>(blockIdx.z);
  const int g = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t sg_idx = (size_t)s * kHkv + g;

  // Always reset row_max to 0u (strictly below -INFINITY) so the next call / graph replay starts clean.
  if (tid < 48) p.row_max[sg_idx * 48 + tid] = 0u;

  const int pos0 = p.ctx[s];
  const int end_g = tph::calc_end_g(pos0, p.w_loc, p.chunk_size);
  if (end_g <= 0) {
    if (tid == 0) p.sel_cnt[sg_idx] = 0;
    return;
  }

  const int R = p.nrows ? p.nrows[s] : p.R;
  const int sink_g = p.sink_tokens / p.chunk_size;
  const int evict_g = calc_evict_g(pos0, p.w_loc, p.chunk_size, p.sink_tokens, p.active_pages, p.gist_budget);
  const int n_far = max(0, end_g - evict_g);
  const int k_far = min(p.topk, kMaxAnchorTopK - sink_g);
  const int slot = p.da_slot[s];
  const int n_pin_raw = (p.pin_cnt != nullptr && p.pin_cid != nullptr) ? min(p.pin_cnt[slot], kMaxPinChunks) : 0;
  const int* slot_pins = (n_pin_raw > 0) ? (p.pin_cid + (size_t)slot * kMaxPinChunks) : nullptr;
  int pin_lo = 0;
  int n_pin_ev = 0;
  if (n_pin_raw > 0 && evict_g > sink_g) {
    while (pin_lo < n_pin_raw && slot_pins[pin_lo] < sink_g) ++pin_lo;
    for (int i = pin_lo; i < n_pin_raw; ++i) {
      if (slot_pins[i] < evict_g) ++n_pin_ev;
      else break;
    }
    if (n_pin_ev > k_far) n_pin_ev = k_far;
  }
  const int k_far_act = k_far - n_pin_ev;
  const int k_anc = (end_g <= sink_g)
                        ? end_g
                        : ((n_far <= k_far_act) ? (sink_g + n_pin_ev + n_far) : (sink_g + k_far));
  const int k_supp = (R > 1 && n_far > k_far) ? min(kSpecSuppTopK, n_far - k_far) : 0;
  const int K_tot = k_anc + k_supp;

  __shared__ uint32_t s_hist[256];
  // Partitioned layout: s_sel[0..k_anc) sorted ascending (bit-exact to R==1),
  // followed by s_sel[k_anc..k_anc+k_supp) sorted ascending (disjoint spec supplementary chunks).
  __shared__ int s_sel[kMaxDecodeTopK];
  __shared__ int s_supp[kSpecSuppTopK];
  __shared__ int s_cut[4];  // [0]=hi_cut, [1]=lo_cut, [2]=strict_cnt, [3]=tie_budget
  __shared__ uint32_t s_tcnt[256];
  __shared__ uint8_t s_used[kMaxCacheSets];

  if (n_far <= k_far_act) {
    // Fast path: exact BF16 sink + evicted pinned chunks + all active far [evict_g..end_g), already sorted ascending.
    for (int i = tid; i < K_tot; i += 256) {
      if (i < sink_g) s_sel[i] = i;
      else if (i < sink_g + n_pin_ev) s_sel[i] = slot_pins[pin_lo + (i - sink_g)];
      else s_sel[i] = evict_g + (i - sink_g - n_pin_ev);
    }
    __syncthreads();
  } else {
    uint32_t* sc32 = reinterpret_cast<uint32_t*>(p.score_buf) + sg_idx * p.score_stride;
    const int c_lo = (int)((long long)tid * n_far / 256);
    const int c_hi = (int)((long long)(tid + 1) * n_far / 256);

    // --- Step A: Anchor row 0's exact sink + evicted pinned chunks + Top-k_far_act active far (low 16 bits of sc32).
    if (k_far_act == 0) {
      if (tid < sink_g) s_sel[tid] = tid;
      else if (tid < sink_g + n_pin_ev) s_sel[tid] = slot_pins[pin_lo + (tid - sink_g)];
      __syncthreads();
    } else {
      s_hist[tid] = 0;
      __syncthreads();
      for (int idx = tid; idx < n_far; idx += 256) {
        atomicAdd(&s_hist[(sc32[idx] & 0xffffu) >> 8], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int acc = 0, hi_cut = 0;
        for (int b = 255; b >= 0; --b) {
          const int c = static_cast<int>(s_hist[b]);
          if (acc + c >= k_far_act) {
            hi_cut = b;
            s_cut[0] = hi_cut;
            s_cut[2] = acc;
            break;
          }
          acc += c;
        }
      }
      __syncthreads();
      const int hi_cut = s_cut[0];

      s_hist[tid] = 0;
      __syncthreads();
      for (int idx = tid; idx < n_far; idx += 256) {
        const uint16_t key = static_cast<uint16_t>(sc32[idx] & 0xffffu);
        if ((key >> 8) == hi_cut) atomicAdd(&s_hist[key & 0xffu], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int acc = s_cut[2], lo_cut = 0;
        for (int b = 255; b >= 0; --b) {
          const int c = static_cast<int>(s_hist[b]);
          if (acc + c >= k_far_act) {
            lo_cut = b;
            s_cut[1] = lo_cut;
            s_cut[2] = acc;
            s_cut[3] = k_far_act - acc;
            break;
          }
          acc += c;
        }
      }
      __syncthreads();
      const uint16_t full_cut = static_cast<uint16_t>((hi_cut << 8) | s_cut[1]);
      const int strict_total = s_cut[2];
      const int tie_budget = s_cut[3];

      uint32_t my_strict = 0, my_tie = 0;
      for (int idx = c_lo; idx < c_hi; ++idx) {
        const uint16_t key = static_cast<uint16_t>(sc32[idx] & 0xffffu);
        if (key > full_cut) ++my_strict;
        else if (key == full_cut) ++my_tie;
      }
      s_hist[tid] = my_strict;
      s_tcnt[tid] = my_tie;
      __syncthreads();
      if (tid == 0) {
        uint32_t ps = 0, pt = 0;
        for (int i = 0; i < 256; ++i) {
          const uint32_t cs = s_hist[i], ct = s_tcnt[i];
          s_hist[i] = ps;
          s_tcnt[i] = pt;
          ps += cs;
          pt += ct;
        }
      }
      __syncthreads();

      if (tid < sink_g) s_sel[tid] = tid;
      else if (tid < sink_g + n_pin_ev) s_sel[tid] = slot_pins[pin_lo + (tid - sink_g)];
      uint32_t out_s = s_hist[tid];
      uint32_t out_t = s_tcnt[tid];
      const int far_base = sink_g + n_pin_ev;
      for (int idx = c_lo; idx < c_hi; ++idx) {
        const uint16_t key = static_cast<uint16_t>(sc32[idx] & 0xffffu);
        if (key > full_cut) {
          s_sel[far_base + out_s++] = evict_g + idx;
          if (k_supp > 0) sc32[idx] = 0u;  // mark anchor-selected so Step B skips it (valid spec keys >= 0x040f)
        } else if (key == full_cut && out_t < static_cast<uint32_t>(tie_budget)) {
          s_sel[far_base + strict_total + out_t++] = evict_g + idx;
          if (k_supp > 0) sc32[idx] = 0u;
        }
      }
      if (tid >= k_anc && tid < kMaxAnchorTopK) s_sel[tid] = 0x7fffffff;
      __syncthreads();

      // Sort anchor partition s_sel[0..128) ascending — 100% bit-identical to R == 1.
      for (int size = 2; size <= kMaxAnchorTopK; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
          if (tid < kMaxAnchorTopK) {
            const int ixj = tid ^ stride;
            if (ixj > tid) {
              const bool asc = (tid & size) == 0;
              const int a = s_sel[tid], b = s_sel[ixj];
              if ((asc && a > b) || (!asc && a < b)) {
                s_sel[tid] = b;
                s_sel[ixj] = a;
              }
            }
          }
          __syncthreads();
        }
      }
    }

    // --- Step B: Disjoint speculative supplementary Top-k_supp (high 16 bits of sc32[idx], R > 1 only).
    if (k_supp > 0) {
      s_hist[tid] = 0;
      __syncthreads();
      for (int idx = tid; idx < n_far; idx += 256) {
        const uint16_t key = static_cast<uint16_t>(sc32[idx] >> 16);
        if (key != 0u) atomicAdd(&s_hist[key >> 8], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int acc = 0, s_hi = 0;
        for (int b = 255; b >= 0; --b) {
          const int c = static_cast<int>(s_hist[b]);
          if (acc + c >= k_supp) {
            s_hi = b;
            s_cut[0] = s_hi;
            s_cut[2] = acc;
            break;
          }
          acc += c;
        }
      }
      __syncthreads();
      const int s_hi = s_cut[0];

      s_hist[tid] = 0;
      __syncthreads();
      for (int idx = tid; idx < n_far; idx += 256) {
        const uint16_t key = static_cast<uint16_t>(sc32[idx] >> 16);
        if (key != 0u && (key >> 8) == s_hi) atomicAdd(&s_hist[key & 0xffu], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int acc = s_cut[2], s_lo = 0;
        for (int b = 255; b >= 0; --b) {
          const int c = static_cast<int>(s_hist[b]);
          if (acc + c >= k_supp) {
            s_lo = b;
            s_cut[1] = s_lo;
            s_cut[2] = acc;
            s_cut[3] = k_supp - acc;
            break;
          }
          acc += c;
        }
      }
      __syncthreads();
      const uint16_t s_full = static_cast<uint16_t>((s_hi << 8) | s_cut[1]);
      const int s_strict_tot = s_cut[2];
      const int s_tie_budget = s_cut[3];

      uint32_t ms = 0, mt = 0;
      for (int idx = c_lo; idx < c_hi; ++idx) {
        const uint16_t key = static_cast<uint16_t>(sc32[idx] >> 16);
        if (key == 0u) continue;
        if (key > s_full) ++ms;
        else if (key == s_full) ++mt;
      }
      s_hist[tid] = ms;
      s_tcnt[tid] = mt;
      __syncthreads();
      if (tid == 0) {
        uint32_t ps = 0, pt = 0;
        for (int i = 0; i < 256; ++i) {
          const uint32_t cs = s_hist[i], ct = s_tcnt[i];
          s_hist[i] = ps;
          s_tcnt[i] = pt;
          ps += cs;
          pt += ct;
        }
      }
      __syncthreads();

      uint32_t os = s_hist[tid];
      uint32_t ot = s_tcnt[tid];
      for (int idx = c_lo; idx < c_hi; ++idx) {
        const uint16_t key = static_cast<uint16_t>(sc32[idx] >> 16);
        if (key == 0u) continue;
        if (key > s_full) {
          s_supp[os++] = evict_g + idx;
        } else if (key == s_full && ot < static_cast<uint32_t>(s_tie_budget)) {
          s_supp[s_strict_tot + ot++] = evict_g + idx;
        }
      }
      if (tid >= k_supp && tid < kSpecSuppTopK) s_supp[tid] = 0x7fffffff;
      __syncthreads();

      // Sort supplementary partition s_supp[0..128) ascending, then append to s_sel[k_anc..k_anc+k_supp).
      for (int size = 2; size <= kSpecSuppTopK; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
          if (tid < kSpecSuppTopK) {
            const int ixj = tid ^ stride;
            if (ixj > tid) {
              const bool asc = (tid & size) == 0;
              const int a = s_supp[tid], b = s_supp[ixj];
              if ((asc && a > b) || (!asc && a < b)) {
                s_supp[tid] = b;
                s_supp[ixj] = a;
              }
            }
          }
          __syncthreads();
        }
      }
      if (tid < k_supp) s_sel[k_anc + tid] = s_supp[tid];
      __syncthreads();
    }
  }

  // Pass 5: Race-free 4-way set-associative HBM hot-chunk cache lookup & slot allocation for (slot, g).
  const int n_sets = p.cache_sets_per_head;
  for (int i = tid; i < n_sets; i += 256) s_used[i] = 0;
  __syncthreads();

  if (tid == 0) {
    const size_t sh_idx = (size_t)slot * kHkv + g;
    const int* pth = p.pt_host + (size_t)s * p.pt_stride;
    uint64_t* tags = p.cache_tags + sh_idx * p.cache_lines_per_head;
    uint32_t* lrus = p.cache_lru + sh_idx * n_sets;
    int* out_cid = p.sel_cid + sg_idx * kMaxDecodeTopK;
    uint32_t* out_loc = p.sel_loc + sg_idx * kMaxDecodeTopK;
    const int sets_mask = n_sets - 1;

    // 5a. Pin all HBM cache hits first so no miss in this step can evict an active hit (including sink chunks).
    for (int k = 0; k < K_tot; ++k) {
      const int cid = s_sel[k];
      out_cid[k] = cid;
      const int tok0 = cid * p.chunk_size;
      const int hp = pth[tok0 >> kPageShift];
      const int c_in_page = (tok0 & kPageMask) / p.chunk_size;
      const uint64_t key = make_cache_tag(p.g_visit, hp, c_in_page);
      const int set = cache_set_hash(p.g_visit, hp, c_in_page, sets_mask);
      int hit_w = -1;
#pragma unroll
      for (int w = 0; w < kCacheWays; ++w) {
        if (tags[set * kCacheWays + w] == key) {
          hit_w = w;
          break;
        }
      }
      if (hit_w >= 0) {
        s_used[set] |= static_cast<uint8_t>(1u << hit_w);
        out_loc[k] = static_cast<uint32_t>(set * kCacheWays + hit_w);
      } else {
        out_loc[k] = 0xffffffffu;
      }
    }

    // 5b. Allocate unpinned cache lines (round-robin) for misses, or collision-free overflow line `cache_lines + k`.
    for (int k = 0; k < K_tot; ++k) {
      if (out_loc[k] != 0xffffffffu) continue;
      const int cid = s_sel[k];
      const int tok0 = cid * p.chunk_size;
      const int hp = pth[tok0 >> kPageShift];
      const int c_in_page = (tok0 & kPageMask) / p.chunk_size;
      const uint64_t key = make_cache_tag(p.g_visit, hp, c_in_page);
      const int set = cache_set_hash(p.g_visit, hp, c_in_page, sets_mask);
      const uint8_t um = s_used[set];
      int chosen = -1;
      const int start_w = static_cast<int>(lrus[set] & 3u);
#pragma unroll
      for (int off = 0; off < kCacheWays; ++off) {
        const int w = (start_w + off) & 3;
        if ((um & (1u << w)) == 0) {
          chosen = w;
          break;
        }
      }
      if (chosen >= 0) {
        s_used[set] |= static_cast<uint8_t>(1u << chosen);
        const int line = set * kCacheWays + chosen;
        tags[line] = key;
        lrus[set] = static_cast<uint32_t>((chosen + 1) & 3);
        out_loc[k] = static_cast<uint32_t>(line) | kNeedCopyBit;
      } else {
        out_loc[k] = static_cast<uint32_t>(p.cache_lines_per_head + k) | kNeedCopyBit;
      }
    }
    p.sel_cnt[sg_idx] = K_tot;
  }
}

// ------------------------------------------------------------------------------- 4. Stage-2 Zero-Copy PCIe UVA Gather
// Streams missed 8 KiB (C=16) or 4 KiB (C=8) contiguous per-head exact BF16 chunks directly from pinned DEVICEMAP host
// RAM into the assigned `(slot, g)` HBM hot-chunk cache (or overflow) line via coalesced 16-byte uint4 loads.
// Grid: (max_sel_cfg, 8, n_dec), Block: (128, 1, 1).
__global__ void __launch_bounds__(128, 4) uva_gather_cached_kernel(GatherParams p) {
  const int k = static_cast<int>(blockIdx.x);
  const int g = static_cast<int>(blockIdx.y);
  const int s = static_cast<int>(blockIdx.z);
  const size_t sg_idx = (size_t)s * kHkv + g;
  if (k >= p.sel_cnt[sg_idx]) return;
  const uint32_t loc = p.sel_loc[sg_idx * kMaxDecodeTopK + k];
  if ((loc & kNeedCopyBit) == 0u) return;

  const int line = static_cast<int>(loc & ~kNeedCopyBit);
  const int cid = p.sel_cid[sg_idx * kMaxDecodeTopK + k];
  const int slot = p.da_slot[s];
  const int C = p.chunk_size;
  const int chunks_per_page = kPageTokens / C;
  const int tok0 = cid * C;
  const int hp = p.pt_host[(size_t)s * p.pt_stride + (tok0 >> kPageShift)];
  const int c_in_page = (tok0 & kPageMask) / C;
  const size_t head_chunk_u4 = ((size_t)2 * C * kDim * 2) / 16;  // 512 uint4s for C=16 (8 KiB)
  const size_t host_idx = (((size_t)p.g_visit * p.num_host_pages + hp) * kHkv + g) * chunks_per_page + c_in_page;
  const size_t dst_idx = ((size_t)slot * kHkv + g) * p.head_total_lines + line;

  const uint4* __restrict__ src = reinterpret_cast<const uint4*>(p.host_kv) + host_idx * head_chunk_u4;
  uint4* __restrict__ dst = reinterpret_cast<uint4*>(p.hbm_cache) + dst_idx * head_chunk_u4;
  for (size_t i = threadIdx.x; i < head_chunk_u4; i += 128) {
    dst[i] = src[i];
  }
}

// ------------------------------------------------------------------------------- 5. Branch C: Masked Coarse Decode (FP8)
// Attends to HBM FP8 coarse far slots [0 .. n_far) with uniform +log2(C) weight, masking out per-head sorted far chunk
// IDs sel_cid[s, g, sink_g..k_eff) so zero chunks are double-counted. Immediately exits when !coarse_fallback or
// n_far <= k_far (100% of tokens are in exact BF16). Pre-scales accumulators by 256.0f into da_opart (vscale = 1.0).
template <bool WIDE>
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_coarse_masked_kernel(DecodeParams np) {
  using namespace da;
  constexpr bool QS = WIDE;
  constexpr int NT = WIDE ? 3 : 1;
  constexpr bool BF = false;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = np.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const int pos0 = p.ctx[s];
  const int end_g = tph::calc_end_g(pos0, np.w_loc, np.chunk_size);
  const int sink_g = np.sink_tokens / np.chunk_size;
  const int evict_g = calc_evict_g(pos0, np.w_loc, np.chunk_size, np.sink_tokens, np.active_pages, np.gist_budget);
  const int start_far = max(0, evict_g - sink_g);
  const int n_far = max(0, end_g - evict_g);
  const int k_far = min(np.topk, kMaxAnchorTopK - sink_g);
  if (!np.coarse_fallback || n_far <= k_far) return;

  const int cs = tph::coarse_chunk_shift(n_far);
  const int nch = ((n_far - 1) >> cs) + 1;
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
  const size_t sg_idx = (size_t)s * kHkv + g;
  const int k_eff = np.sel_cnt[sg_idx];
  const int k_anc = min(k_eff, sink_g + k_far);
  const int n_anc_far = max(0, k_anc - sink_g);
  const int n_supp = max(0, k_eff - k_anc);

  // Load partitioned sorted far chunk IDs: anchor [sink_g..k_anc) + spec_supp [k_anc..k_eff).
  __shared__ int s_anc[kMaxAnchorTopK];
  __shared__ int s_supp[kSpecSuppTopK];
  if (threadIdx.x < n_anc_far) s_anc[threadIdx.x] = np.sel_cid[sg_idx * kMaxDecodeTopK + sink_g + threadIdx.x];
  if (threadIdx.x < n_supp) s_supp[threadIdx.x] = np.sel_cid[sg_idx * kMaxDecodeTopK + k_anc + threadIdx.x];
  __syncthreads();

  auto wsteps = [&](int ci, int& st, int& n) {
    const int clo = ci << cs;
    const int a_hi = min(clo + (1 << cs) - 1, n_far - 1);
    st = clo;
    n = a_hi >= clo ? ((a_hi - st) >> 4) + 1 : 0;
  };
  auto ptr_for = [&](int st, const uint8_t*& kq, const uint8_t*& vq) {
    const int abs_st = start_far + st;
    const int page = p.page_table[(size_t)s * p.pt_stride + (abs_st >> p.page_shift)];
    const long long off =
        (long long)page * p.page_stride + (long long)g * p.head_stride + (long long)(abs_st & pmask) * rs;
    kq = p.k + off + gr * rs + tq * 32;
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
      const uint4 v = *reinterpret_cast<const uint4*>(r + tq * 32 + j * 8);
      qn[u][2 * j][0] = bf2_to_h2(v.x), qn[u][2 * j][1] = bf2_to_h2(v.y);
      qn[u][2 * j + 1][0] = bf2_to_h2(v.z), qn[u][2 * j + 1][1] = bf2_to_h2(v.w);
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
  const float log2_c = np.log2_c;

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

  uint4 kr[2][2];
  uint4 vr[4][1];
  auto load_k = [&]() {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      kr[0][j] = ldg16(kp + j * 16);
      kr[1][j] = ldg16(kp + 8 * rs + j * 16);
    }
  };
  auto load_v = [&]() {
    vr[0][0] = ldg16(vp);
    vr[1][0] = ldg16(vp + rs);
    vr[2][0] = ldg16(vp + 8 * rs);
    vr[3][0] = ldg16(vp + 9 * rs);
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
      if (((start_far + key) & pmask) == 0) ptr_for(key, kp, vp);
      else kp += 16 * rs, vp += 16 * rs;
    } else {
      seek(lci + kNW);
    }
  };
  auto dimn = [&](int b, int rowg) { return rowg * 16 + 2 * b; };
  float sn[NT][4];
  auto qk = [&]() {
#pragma unroll
    for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const uint4& x = kr[0][kk >> 2];
      const uint4& y = kr[1][kk >> 2];
      const uint32_t wx = (kk & 3) == 0 ? x.x : (kk & 3) == 1 ? x.y : (kk & 3) == 2 ? x.z : x.w;
      const uint32_t wy = (kk & 3) == 0 ? y.x : (kk & 3) == 1 ? y.y : (kk & 3) == 2 ? y.z : y.w;
      const uint32_t a0 = place2(wx, wx, psel(0, 1)), a2 = place2(wx, wx, psel(2, 3));
      const uint32_t a1 = place2(wy, wy, psel(0, 1)), a3 = place2(wy, wy, psel(2, 3));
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
  auto rest = [&](int kt) {
    const int k0 = kt + gr, k1 = k0 + 8;
    const bool in_anc0 = (k0 < n_far) && cid_in_sorted(s_anc, n_anc_far, evict_g + k0);
    const bool in_anc1 = (k1 < n_far) && cid_in_sorted(s_anc, n_anc_far, evict_g + k1);
    const bool in_sup0 = (k0 < n_far) && !in_anc0 && (n_supp > 0) && cid_in_sorted(s_supp, n_supp, evict_g + k0);
    const bool in_sup1 = (k1 < n_far) && !in_anc1 && (n_supp > 0) && cid_in_sorted(s_supp, n_supp, evict_g + k1);
    const bool m0_r0 = (k0 < n_far) && !in_anc0;
    const bool m1_r0 = (k1 < n_far) && !in_anc1;
    const bool m0_sp = m0_r0 && !in_sup0;
    const bool m1_sp = m1_r0 && !in_sup1;
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (!dt[u]) continue;
      const float ua = ma[u] == -INFINITY ? 0.f : ma[u], ub = mb[u] == -INFINITY ? 0.f : mb[u];
      const int ca_g = 8 * u + ca, cb_g = 8 * u + cb;
      const bool va = ca_g < NC, vb = cb_g < NC;
      const bool m0a = (ca_g < kGqa) ? m0_r0 : m0_sp;
      const bool m0b = (cb_g < kGqa) ? m0_r0 : m0_sp;
      const bool m1a = (ca_g < kGqa) ? m1_r0 : m1_sp;
      const bool m1b = (cb_g < kGqa) ? m1_r0 : m1_sp;
      sn[u][0] = (va && m0a) ? fmaf(sn[u][0], sc, log2_c - ua) : -INFINITY;
      sn[u][1] = (vb && m0b) ? fmaf(sn[u][1], sc, log2_c - ub) : -INFINITY;
      sn[u][2] = (va && m1a) ? fmaf(sn[u][2], sc, log2_c - ua) : -INFINITY;
      sn[u][3] = (vb && m1b) ? fmaf(sn[u][3], sc, log2_c - ub) : -INFINITY;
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
    const int kv0 = kt + 2 * tq;
    const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
    const uint4 r0 = (kv0 >= n_far) ? zz : vr[0][0];
    const uint4 r1 = (kv0 + 1 >= n_far) ? zz : vr[1][0];
    const uint4 r8 = (kv0 + 8 >= n_far) ? zz : vr[2][0];
    const uint4 r9 = (kv0 + 9 >= n_far) ? zz : vr[3][0];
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
  };
  constexpr float kFp8VScale = 256.0f;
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
        st[cu * kD + dimn(b, gr)] = on[u][b][0] * kFp8VScale;
        st[cu * kD + dimn(b, gr) + 1] = on[u][b][2] * kFp8VScale;
        st[cv * kD + dimn(b, gr)] = on[u][b][1] * kFp8VScale;
        st[cv * kD + dimn(b, gr) + 1] = on[u][b][3] * kFp8VScale;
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
      rest(st_lo + it * 16);
      if (lci < i1) {
        load_v();
        advance();
      }
    }
    flush(ci);
  }
}

// Branch C (9 <= R <= 16, single-pass 2-warp-pair smem pipe).
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_coarse_masked_kernel16(DecodeParams np) {
  using namespace da;
  constexpr int NT = 3;
  constexpr bool BF = false;
  constexpr int kPrefN = 4;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = np.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const int pos0 = p.ctx[s];
  const int end_g = tph::calc_end_g(pos0, np.w_loc, np.chunk_size);
  const int sink_g = np.sink_tokens / np.chunk_size;
  const int evict_g = calc_evict_g(pos0, np.w_loc, np.chunk_size, np.sink_tokens, np.active_pages, np.gist_budget);
  const int start_far = max(0, evict_g - sink_g);
  const int n_far = max(0, end_g - evict_g);
  const int k_far = min(np.topk, kMaxAnchorTopK - sink_g);
  if (!np.coarse_fallback || n_far <= k_far) return;

  const int cs = tph::coarse_chunk_shift(n_far);
  const int nch = ((n_far - 1) >> cs) + 1;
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
  const size_t sg_idx = (size_t)s * kHkv + g;
  const int k_eff = np.sel_cnt[sg_idx];
  const int k_anc = min(k_eff, sink_g + k_far);
  const int n_anc_far = max(0, k_anc - sink_g);
  const int n_supp = max(0, k_eff - k_anc);

  __shared__ int s_anc[kMaxAnchorTopK];
  __shared__ int s_supp[kSpecSuppTopK];
  if (threadIdx.x < n_anc_far) s_anc[threadIdx.x] = np.sel_cid[sg_idx * kMaxDecodeTopK + sink_g + threadIdx.x];
  if (threadIdx.x < n_supp) s_supp[threadIdx.x] = np.sel_cid[sg_idx * kMaxDecodeTopK + k_anc + threadIdx.x];

  auto wsteps = [&](int ci, int& st, int& n) {
    const int clo = ci << cs;
    const int a_hi = min(clo + (1 << cs) - 1, n_far - 1);
    st = clo;
    n = a_hi >= clo ? ((a_hi - st) >> 4) + 1 : 0;
  };
  auto ptr_for = [&](int st, const uint8_t*& kq, const uint8_t*& vq) {
    const int abs_st = start_far + st;
    const int page = p.page_table[(size_t)s * p.pt_stride + (abs_st >> p.page_shift)];
    const long long off =
        (long long)page * p.page_stride + (long long)g * p.head_stride + (long long)(abs_st & pmask) * rs;
    kq = p.k + off + gr * rs + tq * 32;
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
      const uint4 v = *reinterpret_cast<const uint4*>(r + tq * 32 + j * 8);
      const uint32_t b00 = bf2_to_h2(v.x), b01 = bf2_to_h2(v.y);
      const uint32_t b10 = bf2_to_h2(v.z), b11 = bf2_to_h2(v.w);
      const int tu = 3 * half + u;
      if (pair == 0) qs_n[(tu * 8 + 2 * j) * 32 + lane] = make_uint2(b00, b01);
      else qs_n[(tu * 8 + 2 * j + 1) * 32 + lane] = make_uint2(b10, b11);
    }
  }
  __syncthreads();

  uint4* kv_sm = reinterpret_cast<uint4*>(smem + kQsBytes16);
  const int ca = 2 * tq, cb = ca + 1;
  const float sc = p.sc, log2_c = np.log2_c;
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
      pref[0] = ldg16(kp);
      pref[1] = ldg16(kp + 16);
      pref[2] = ldg16(kp + 8 * rs);
      pref[3] = ldg16(kp + 8 * rs + 16);
    } else {
      pref[0] = ldg16(vp);
      pref[1] = ldg16(vp + rs);
      pref[2] = ldg16(vp + 8 * rs);
      pref[3] = ldg16(vp + 9 * rs);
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
      if (((start_far + key) & pmask) == 0) ptr_for(key, kp, vp);
      else kp += 16 * rs, vp += 16 * rs;
    } else {
      seek(lci + kNP16);
    }
  };
  auto dimn = [&](int b, int rowg) { return rowg * 16 + 2 * b; };

  float sn[NT][4];
  auto qk = [&](int cur) {
    const uint4* ks = kv_sm + (((pair * 2 + cur) * 2 + 0) * 8) * 32;
#pragma unroll
    for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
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
  };
  auto rest = [&](int kt, int cur) {
    if (!dt[0]) return;
    const int k0 = kt + gr, k1 = k0 + 8;
    const bool in_anc0 = (k0 < n_far) && cid_in_sorted(s_anc, n_anc_far, evict_g + k0);
    const bool in_anc1 = (k1 < n_far) && cid_in_sorted(s_anc, n_anc_far, evict_g + k1);
    const bool in_sup0 = (k0 < n_far) && !in_anc0 && (n_supp > 0) && cid_in_sorted(s_supp, n_supp, evict_g + k0);
    const bool in_sup1 = (k1 < n_far) && !in_anc1 && (n_supp > 0) && cid_in_sorted(s_supp, n_supp, evict_g + k1);
    const bool m0_r0 = (k0 < n_far) && !in_anc0;
    const bool m1_r0 = (k1 < n_far) && !in_anc1;
    const bool m0_sp = m0_r0 && !in_sup0;
    const bool m1_sp = m1_r0 && !in_sup1;
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      if (!dt[u]) continue;
      const float ua = ma[u] == -INFINITY ? 0.f : ma[u], ub = mb[u] == -INFINITY ? 0.f : mb[u];
      const int c0 = col_base + 8 * u;
      const int ca_g = c0 + ca, cb_g = c0 + cb;
      const bool va = ca_g < NC, vb = cb_g < NC;
      const bool m0a = (ca_g < kGqa) ? m0_r0 : m0_sp;
      const bool m0b = (cb_g < kGqa) ? m0_r0 : m0_sp;
      const bool m1a = (ca_g < kGqa) ? m1_r0 : m1_sp;
      const bool m1b = (cb_g < kGqa) ? m1_r0 : m1_sp;
      sn[u][0] = (va && m0a) ? fmaf(sn[u][0], sc, log2_c - ua) : -INFINITY;
      sn[u][1] = (vb && m0b) ? fmaf(sn[u][1], sc, log2_c - ub) : -INFINITY;
      sn[u][2] = (va && m1a) ? fmaf(sn[u][2], sc, log2_c - ua) : -INFINITY;
      sn[u][3] = (vb && m1b) ? fmaf(sn[u][3], sc, log2_c - ub) : -INFINITY;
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
    const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
    const uint4 r0 = (kv0 >= n_far) ? zz : vs[0 * 32 + lane];
    const uint4 r1 = (kv0 + 1 >= n_far) ? zz : vs[1 * 32 + lane];
    const uint4 r8 = (kv0 + 8 >= n_far) ? zz : vs[2 * 32 + lane];
    const uint4 r9 = (kv0 + 9 >= n_far) ? zz : vs[3 * 32 + lane];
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
  };
  constexpr float kFp8VScale = 256.0f;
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
          st[cu * kD + dimn(b, gr)] = on[u][b][0] * kFp8VScale;
          st[cu * kD + dimn(b, gr) + 1] = on[u][b][2] * kFp8VScale;
          st[cv * kD + dimn(b, gr)] = on[u][b][1] * kFp8VScale;
          st[cv * kD + dimn(b, gr) + 1] = on[u][b][3] * kFp8VScale;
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
      rest(st_lo + it * 16, cur);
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

// ------------------------------------------------------------------------------- 6. Branch B: Exact BF16 Sparse Decode
// Attends to this KV head's K_tot * C exact BF16 tokens (exact sink [0..sink_g) + top-K_far far chunks) sitting in
// `(slot, g)`'s HBM hot-chunk cache (8 KiB per line at C=16), writing partials at [nch_c_tph + nch_l .. + nch_s).
template <bool WIDE>
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_sparse_kernel(DecodeParams np) {
  using namespace da;
  constexpr bool QS = WIDE;
  constexpr int NT = WIDE ? 3 : 1;
  constexpr bool BF = true;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = np.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const size_t sg_idx = (size_t)s * kHkv + g;
  const int k_eff = np.sel_cnt[sg_idx];
  if (k_eff <= 0) return;

  const int sink_g = np.sink_tokens / np.chunk_size;
  const int k_far = min(np.topk, kMaxAnchorTopK - sink_g);
  const int k_anc = min(k_eff, sink_g + k_far);
  const int nch_s_anc = sparse_partials(k_anc);
  const int nch_s_supp = sparse_partials(max(0, k_eff - k_anc));
  const int nch_s = nch_s_anc + nch_s_supp;
  const int i0 = (int)((long long)blockIdx.x * nch_s / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * nch_s / gridDim.x);
  if (i0 >= i1) return;

  const int pos0 = p.ctx[s];
  const int R = p.nrows ? p.nrows[s] : p.R, NC = kG * R, NCs = kG * p.R;
  const int qlast = pos0 + R - 1;
  const int end_g = tph::calc_end_g(pos0, np.w_loc, np.chunk_size);
  const int n_coarse_tph = tph::calc_coarse_count(end_g, np.chunk_size, np.sink_tokens);
  const int base_part = tph::coarse_chunks(n_coarse_tph) + tph::local_chunks(pos0, qlast, np.w_loc, np.chunk_size);

  const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3, w = threadIdx.x >> 5;
  bool dt[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) dt[u] = 8 * u < NC;
  const int row0 = p.row0[s];
  const int slot = np.da_slot[s];
  const int C = np.chunk_size;
  constexpr int rs = kDim * 2;  // 256 B per BF16 row
  const size_t half_head_chunk_bytes = (size_t)C * rs;
  const size_t head_chunk_bytes = 2 * half_head_chunk_bytes;
  const uint8_t* head_cache = np.hbm_cache + ((size_t)slot * kHkv + g) * np.head_total_lines * head_chunk_bytes;
  const uint32_t* loc_arr = np.sel_loc + sg_idx * kMaxDecodeTopK;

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
      const uint4 v = *reinterpret_cast<const uint4*>(r + j * 32 + tq * 8);
      qn[u][2 * j][0] = v.x, qn[u][2 * j][1] = v.y, qn[u][2 * j + 1][0] = v.z, qn[u][2 * j + 1][1] = v.w;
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
  const int src = tq * 8 + (gr >> 1);
  const uint32_t psl = (gr & 1) ? 0x7632u : 0x5410u;
  auto dimn = [&](int b, int rowg) { return (b >> 2) * 64 + rowg * 8 + 2 * (b & 3); };

  float on[NT][8][4];
  float ma[NT], mb[NT], la[NT], lb[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
    ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
  }

  const bool is_c16 = (C == 16);
  const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
  for (int ci = i0 + w; ci < i1; ci += kNW) {
    const bool is_supp = (ci >= nch_s_anc);
    const int k_beg = is_supp ? (k_anc + (ci - nch_s_anc) * kSparseChunksPerPartial) : (ci * kSparseChunksPerPartial);
    const int k_end = is_supp ? min(k_beg + kSparseChunksPerPartial, k_eff) : min(k_beg + kSparseChunksPerPartial, k_anc);
    for (int kc = k_beg; kc < k_end; ++kc) {
      const int line = static_cast<int>(loc_arr[kc] & ~kNeedCopyBit);
      const uint8_t* cbase = head_cache + (size_t)line * head_chunk_bytes;
      const uint8_t* kp = cbase + gr * rs + tq * 16;
      const uint8_t* vp = cbase + half_head_chunk_bytes + 2 * tq * rs + gr * 16;

      uint4 kr[2][4];
      uint4 vr[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        kr[0][j] = ldg16(kp + j * 64);
        kr[1][j] = is_c16 ? ldg16(kp + 8 * rs + j * 64) : zz;
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        vr[0][i] = ldg16(vp + i * 128);
        vr[1][i] = ldg16(vp + rs + i * 128);
        vr[2][i] = is_c16 ? ldg16(vp + 8 * rs + i * 128) : zz;
        vr[3][i] = is_c16 ? ldg16(vp + 9 * rs + i * 128) : zz;
      }

      float sn[NT][4];
#pragma unroll
      for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint4& x = kr[0][kk >> 1];
        const uint4& y = kr[1][kk >> 1];
        const uint32_t a0 = (kk & 1) ? x.z : x.x, a2 = (kk & 1) ? x.w : x.y;
        const uint32_t a1 = (kk & 1) ? y.z : y.x, a3 = (kk & 1) ? y.w : y.y;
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

#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        const float ua = ma[u] == -INFINITY ? 0.f : ma[u], ub = mb[u] == -INFINITY ? 0.f : mb[u];
        const int ca_g = 8 * u + ca, cb_g = 8 * u + cb;
        const bool va = ca_g < NC && (!is_supp || ca_g >= kGqa);
        const bool vb = cb_g < NC && (!is_supp || cb_g >= kGqa);
        sn[u][0] = va ? fmaf(sn[u][0], sc, -ua) : -INFINITY;
        sn[u][1] = vb ? fmaf(sn[u][1], sc, -ub) : -INFINITY;
        sn[u][2] = (va && is_c16) ? fmaf(sn[u][2], sc, -ua) : -INFINITY;
        sn[u][3] = (vb && is_c16) ? fmaf(sn[u][3], sc, -ub) : -INFINITY;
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
    }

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
    const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks + (base_part + ci);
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
  }
}

// Branch B (9 <= R <= 16, exact BF16 sparse decode using 2-warp-pair layout).
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_sparse_kernel16(DecodeParams np) {
  using namespace da;
  constexpr int NT = 3;
  constexpr bool BF = true;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = np.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const size_t sg_idx = (size_t)s * kHkv + g;
  const int k_eff = np.sel_cnt[sg_idx];
  if (k_eff <= 0) return;

  const int sink_g = np.sink_tokens / np.chunk_size;
  const int k_far = min(np.topk, kMaxAnchorTopK - sink_g);
  const int k_anc = min(k_eff, sink_g + k_far);
  const int nch_s_anc = sparse_partials(k_anc);
  const int nch_s_supp = sparse_partials(max(0, k_eff - k_anc));
  const int nch_s = nch_s_anc + nch_s_supp;
  const int i0 = (int)((long long)blockIdx.x * nch_s / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * nch_s / gridDim.x);
  if (i0 >= i1) return;

  const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3, w = threadIdx.x >> 5;
  const int pair = w >> 1, half = w & 1;
  const int col_base = half * 24;
  const int R = p.nrows ? p.nrows[s] : p.R, NC = kG * R, NCs = kG * p.R;
  bool dt[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) dt[u] = (col_base + 8 * u) < NC;
  const int pos0 = p.ctx[s], qlast = pos0 + R - 1;
  const int end_g = tph::calc_end_g(pos0, np.w_loc, np.chunk_size);
  const int n_coarse_tph = tph::calc_coarse_count(end_g, np.chunk_size, np.sink_tokens);
  const int base_part = tph::coarse_chunks(n_coarse_tph) + tph::local_chunks(pos0, qlast, np.w_loc, np.chunk_size);

  const int row0 = p.row0[s];
  const int slot = np.da_slot[s];
  const int C = np.chunk_size;
  constexpr int rs = kDim * 2;
  const size_t half_head_chunk_bytes = (size_t)C * rs;
  const size_t head_chunk_bytes = 2 * half_head_chunk_bytes;
  const uint8_t* head_cache = np.hbm_cache + ((size_t)slot * kHkv + g) * np.head_total_lines * head_chunk_bytes;
  const uint32_t* loc_arr = np.sel_loc + sg_idx * kMaxDecodeTopK;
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
      const uint4 v = *reinterpret_cast<const uint4*>(r + j * 32 + tq * 8);
      const int tu = 3 * half + u;
      if (pair == 0) qs_n[(tu * 8 + 2 * j) * 32 + lane] = make_uint2(v.x, v.y);
      else qs_n[(tu * 8 + 2 * j + 1) * 32 + lane] = make_uint2(v.z, v.w);
    }
  }
  __syncthreads();

  uint4* kv_sm = reinterpret_cast<uint4*>(smem + kQsBytes16);
  const int ca = 2 * tq, cb = ca + 1;
  const float sc = p.sc;
  const int src = tq * 8 + (gr >> 1);
  const uint32_t psl = (gr & 1) ? 0x7632u : 0x5410u;
  auto dimn = [&](int b, int rowg) { return (b >> 2) * 64 + rowg * 8 + 2 * (b & 3); };

  float on[NT][8][4];
  float ma[NT], mb[NT], la[NT], lb[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
    ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
  }

  const bool is_c16 = (C == 16);
  const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
  for (int ci = i0 + pair; ci < i1; ci += kNP16) {
    const bool is_supp = (ci >= nch_s_anc);
    const int k_beg = is_supp ? (k_anc + (ci - nch_s_anc) * kSparseChunksPerPartial) : (ci * kSparseChunksPerPartial);
    const int k_end = is_supp ? min(k_beg + kSparseChunksPerPartial, k_eff) : min(k_beg + kSparseChunksPerPartial, k_anc);
    for (int kc = k_beg; kc < k_end; ++kc) {
      const int line = static_cast<int>(loc_arr[kc] & ~kNeedCopyBit);
      const uint8_t* cbase = head_cache + (size_t)line * head_chunk_bytes;
      const uint8_t* kp = cbase + gr * rs + tq * 16;
      const uint8_t* vp = cbase + half_head_chunk_bytes + 2 * tq * rs + gr * 16;
      uint4* dst_sm = kv_sm + (((pair * 2) * 2 + half) * 8) * 32;
      if (half == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dst_sm[j * 32 + lane] = ldg16(kp + j * 64);
          dst_sm[(4 + j) * 32 + lane] = is_c16 ? ldg16(kp + 8 * rs + j * 64) : zz;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          dst_sm[i * 32 + lane] = ldg16(vp + i * 128);
          dst_sm[(2 + i) * 32 + lane] = ldg16(vp + rs + i * 128);
          dst_sm[(4 + i) * 32 + lane] = is_c16 ? ldg16(vp + 8 * rs + i * 128) : zz;
          dst_sm[(6 + i) * 32 + lane] = is_c16 ? ldg16(vp + 9 * rs + i * 128) : zz;
        }
      }
      bar_pair(pair);

      if (dt[0]) {
        const uint4* ks = kv_sm + (((pair * 2) * 2 + 0) * 8) * 32;
        const uint4* vs = kv_sm + (((pair * 2) * 2 + 1) * 8) * 32;
        float sn[NT][4];
#pragma unroll
        for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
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
#pragma unroll
        for (int u = 0; u < NT; ++u) {
          if (!dt[u]) continue;
          const float ua = ma[u] == -INFINITY ? 0.f : ma[u], ub = mb[u] == -INFINITY ? 0.f : mb[u];
          const int c0 = col_base + 8 * u;
          const int ca_g = c0 + ca, cb_g = c0 + cb;
          const bool va = ca_g < NC && (!is_supp || ca_g >= kGqa);
          const bool vb = cb_g < NC && (!is_supp || cb_g >= kGqa);
          sn[u][0] = va ? fmaf(sn[u][0], sc, -ua) : -INFINITY;
          sn[u][1] = vb ? fmaf(sn[u][1], sc, -ub) : -INFINITY;
          sn[u][2] = (va && is_c16) ? fmaf(sn[u][2], sc, -ua) : -INFINITY;
          sn[u][3] = (vb && is_c16) ? fmaf(sn[u][3], sc, -ub) : -INFINITY;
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
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint4 r0 = vs[i * 32 + lane];
          const uint4 r1 = vs[(2 + i) * 32 + lane];
          const uint4 r8 = vs[(4 + i) * 32 + lane];
          const uint4 r9 = vs[(6 + i) * 32 + lane];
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
      }
      bar_pair(pair);
    }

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
    const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks + (base_part + ci);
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
  }
}

// ------------------------------------------------------------------------------- 6b. Branch C-Gist: Bounded AsymKV (BF16)
// Attends to this (slot, KV head)'s `n_gist <= gist_budget` Bounded AsymKV BF16 centroids with exact per-centroid
// `+log2(m_i)` bias in log2 softmax space, writing unscaled float32 partials at `[gist_base .. gist_base + nch_g)`.
// Disjoint by construction from active far chunks `[evict_g .. end_g)`, so zero masking or host gather is needed.
template <bool WIDE>
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_gist_kernel(DecodeParams np) {
  using namespace da;
  constexpr bool QS = WIDE;
  constexpr int NT = WIDE ? 3 : 1;
  constexpr bool BF = true;
  if (np.gist_budget <= 0) return;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = np.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const int pos0 = p.ctx[s];
  const int sink_g = np.sink_tokens / np.chunk_size;
  const int evict_g = calc_evict_g(pos0, np.w_loc, np.chunk_size, np.sink_tokens, np.active_pages, np.gist_budget);
  const int n_gist = calc_gist_count(evict_g, sink_g, np.gist_budget);
  if (n_gist <= 0) return;

  const int nch_g = gist_partials(n_gist);
  const int i0 = (int)((long long)blockIdx.x * nch_g / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * nch_g / gridDim.x);
  if (i0 >= i1) return;

  const int R = p.nrows ? p.nrows[s] : p.R, NC = kG * R, NCs = kG * p.R;
  const int qlast = pos0 + R - 1;
  const int end_g = tph::calc_end_g(pos0, np.w_loc, np.chunk_size);
  const int k_far = min(np.topk, kMaxAnchorTopK - sink_g);
  const int n_coarse_tph = tph::calc_coarse_count(end_g, np.chunk_size, np.sink_tokens);
  const int k_eff = np.sel_cnt[(size_t)s * kHkv + g];
  const int k_anc = min(k_eff, sink_g + k_far);
  const int nch_s_tot = sparse_partials(k_anc) + sparse_partials(max(0, k_eff - k_anc));
  const int base_part =
      tph::coarse_chunks(n_coarse_tph) + tph::local_chunks(pos0, qlast, np.w_loc, np.chunk_size) + nch_s_tot;

  const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3, w = threadIdx.x >> 5;
  bool dt[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) dt[u] = 8 * u < NC;
  const int row0 = p.row0[s];
  const int slot = np.da_slot[s];
  constexpr int rs = kDim * 2;
  const size_t head_base = ((size_t)slot * kHkv + g) * np.gist_stride;
  const uint8_t* gk_base = reinterpret_cast<const uint8_t*>(np.gist_k + head_base * kDim);
  const uint8_t* gv_base = reinterpret_cast<const uint8_t*>(np.gist_v + head_base * kDim);
  const float* glog2_base = np.gist_log2m + head_base;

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
      const uint4 v = *reinterpret_cast<const uint4*>(r + j * 32 + tq * 8);
      qn[u][2 * j][0] = v.x, qn[u][2 * j][1] = v.y, qn[u][2 * j + 1][0] = v.z, qn[u][2 * j + 1][1] = v.w;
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
  const int src = tq * 8 + (gr >> 1);
  const uint32_t psl = (gr & 1) ? 0x7632u : 0x5410u;
  auto dimn = [&](int b, int rowg) { return (b >> 2) * 64 + rowg * 8 + 2 * (b & 3); };

  float on[NT][8][4];
  float ma[NT], mb[NT], la[NT], lb[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
    ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
  }

  const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
  for (int ci = i0 + w; ci < i1; ci += kNW) {
    const int g_beg = ci * kGistPerPartial;
    const int g_end = min(g_beg + kGistPerPartial, n_gist);
    for (int kt = g_beg; kt < g_end; kt += 16) {
      const int k0 = kt + gr, k1 = k0 + 8;
      const bool v0 = k0 < n_gist, v1 = k1 < n_gist;
      const uint8_t* kp0 = gk_base + (size_t)k0 * rs + tq * 16;
      const uint8_t* kp1 = gk_base + (size_t)k1 * rs + tq * 16;
      const int kv0 = kt + 2 * tq;
      const bool vv0 = kv0 < n_gist, vv1 = (kv0 + 1) < n_gist;
      const bool vv8 = (kv0 + 8) < n_gist, vv9 = (kv0 + 9) < n_gist;
      const uint8_t* vp = gv_base + (size_t)kv0 * rs + gr * 16;

      uint4 kr[2][4];
      uint4 vr[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        kr[0][j] = v0 ? ldg16(kp0 + j * 64) : zz;
        kr[1][j] = v1 ? ldg16(kp1 + j * 64) : zz;
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        vr[0][i] = vv0 ? ldg16(vp + i * 128) : zz;
        vr[1][i] = vv1 ? ldg16(vp + rs + i * 128) : zz;
        vr[2][i] = vv8 ? ldg16(vp + 8 * rs + i * 128) : zz;
        vr[3][i] = vv9 ? ldg16(vp + 9 * rs + i * 128) : zz;
      }

      float sn[NT][4];
#pragma unroll
      for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint4& x = kr[0][kk >> 1];
        const uint4& y = kr[1][kk >> 1];
        const uint32_t a0 = (kk & 1) ? x.z : x.x, a2 = (kk & 1) ? x.w : x.y;
        const uint32_t a1 = (kk & 1) ? y.z : y.x, a3 = (kk & 1) ? y.w : y.y;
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

      const float lm0 = v0 ? glog2_base[k0] : 0.f;
      const float lm1 = v1 ? glog2_base[k1] : 0.f;
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (!dt[u]) continue;
        const float ua = ma[u] == -INFINITY ? 0.f : ma[u], ub = mb[u] == -INFINITY ? 0.f : mb[u];
        const bool va = (8 * u + ca) < NC, vb = (8 * u + cb) < NC;
        sn[u][0] = (va && v0) ? fmaf(sn[u][0], sc, lm0 - ua) : -INFINITY;
        sn[u][1] = (vb && v0) ? fmaf(sn[u][1], sc, lm0 - ub) : -INFINITY;
        sn[u][2] = (va && v1) ? fmaf(sn[u][2], sc, lm1 - ua) : -INFINITY;
        sn[u][3] = (vb && v1) ? fmaf(sn[u][3], sc, lm1 - ub) : -INFINITY;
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
    }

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
    const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks + (base_part + ci);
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
  }
}

// Branch C-Gist (9 <= R <= 16, Bounded AsymKV BF16 using 2-warp-pair layout).
__global__ void __launch_bounds__(da::kNW * 32, 2) decode_gist_kernel16(DecodeParams np) {
  using namespace da;
  constexpr int NT = 3;
  constexpr bool BF = true;
  if (np.gist_budget <= 0) return;
  extern __shared__ __align__(16) uint8_t smem[];
  const Params& p = np.da;
  const int s = blockIdx.z, g = blockIdx.y;
  const int pos0 = p.ctx[s];
  const int sink_g = np.sink_tokens / np.chunk_size;
  const int evict_g = calc_evict_g(pos0, np.w_loc, np.chunk_size, np.sink_tokens, np.active_pages, np.gist_budget);
  const int n_gist = calc_gist_count(evict_g, sink_g, np.gist_budget);
  if (n_gist <= 0) return;

  const int nch_g = gist_partials(n_gist);
  const int i0 = (int)((long long)blockIdx.x * nch_g / gridDim.x);
  const int i1 = (int)((long long)(blockIdx.x + 1) * nch_g / gridDim.x);
  if (i0 >= i1) return;

  const int lane = threadIdx.x & 31, gr = lane >> 2, tq = lane & 3, w = threadIdx.x >> 5;
  const int pair = w >> 1, half = w & 1;
  const int col_base = half * 24;
  const int R = p.nrows ? p.nrows[s] : p.R, NC = kG * R, NCs = kG * p.R;
  bool dt[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) dt[u] = (col_base + 8 * u) < NC;
  const int qlast = pos0 + R - 1;
  const int end_g = tph::calc_end_g(pos0, np.w_loc, np.chunk_size);
  const int k_far = min(np.topk, kMaxAnchorTopK - sink_g);
  const int n_coarse_tph = tph::calc_coarse_count(end_g, np.chunk_size, np.sink_tokens);
  const int k_eff = np.sel_cnt[(size_t)s * kHkv + g];
  const int k_anc = min(k_eff, sink_g + k_far);
  const int nch_s_tot = sparse_partials(k_anc) + sparse_partials(max(0, k_eff - k_anc));
  const int base_part =
      tph::coarse_chunks(n_coarse_tph) + tph::local_chunks(pos0, qlast, np.w_loc, np.chunk_size) + nch_s_tot;

  const int row0 = p.row0[s];
  const int slot = np.da_slot[s];
  constexpr int rs = kDim * 2;
  const size_t head_base = ((size_t)slot * kHkv + g) * np.gist_stride;
  const uint8_t* gk_base = reinterpret_cast<const uint8_t*>(np.gist_k + head_base * kDim);
  const uint8_t* gv_base = reinterpret_cast<const uint8_t*>(np.gist_v + head_base * kDim);
  const float* glog2_base = np.gist_log2m + head_base;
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
      const uint4 v = *reinterpret_cast<const uint4*>(r + j * 32 + tq * 8);
      const int tu = 3 * half + u;
      if (pair == 0) qs_n[(tu * 8 + 2 * j) * 32 + lane] = make_uint2(v.x, v.y);
      else qs_n[(tu * 8 + 2 * j + 1) * 32 + lane] = make_uint2(v.z, v.w);
    }
  }
  __syncthreads();

  uint4* kv_sm = reinterpret_cast<uint4*>(smem + kQsBytes16);
  const int ca = 2 * tq, cb = ca + 1;
  const float sc = p.sc;
  const int src = tq * 8 + (gr >> 1);
  const uint32_t psl = (gr & 1) ? 0x7632u : 0x5410u;
  auto dimn = [&](int b, int rowg) { return (b >> 2) * 64 + rowg * 8 + 2 * (b & 3); };

  float on[NT][8][4];
  float ma[NT], mb[NT], la[NT], lb[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
#pragma unroll
    for (int i = 0; i < 8; ++i) on[u][i][0] = on[u][i][1] = on[u][i][2] = on[u][i][3] = 0.f;
    ma[u] = mb[u] = -INFINITY, la[u] = lb[u] = 0.f;
  }

  const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
  for (int ci = i0 + pair; ci < i1; ci += kNP16) {
    const int g_beg = ci * kGistPerPartial;
    const int g_end = min(g_beg + kGistPerPartial, n_gist);
    for (int kt = g_beg; kt < g_end; kt += 16) {
      const int k0 = kt + gr, k1 = k0 + 8;
      const bool v0 = k0 < n_gist, v1 = k1 < n_gist;
      const int kv0 = kt + 2 * tq;
      const bool vv0 = kv0 < n_gist, vv1 = (kv0 + 1) < n_gist;
      const bool vv8 = (kv0 + 8) < n_gist, vv9 = (kv0 + 9) < n_gist;
      uint4* dst_sm = kv_sm + (((pair * 2) * 2 + half) * 8) * 32;
      if (half == 0) {
        const uint8_t* kp0 = gk_base + (size_t)k0 * rs + tq * 16;
        const uint8_t* kp1 = gk_base + (size_t)k1 * rs + tq * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dst_sm[j * 32 + lane] = v0 ? ldg16(kp0 + j * 64) : zz;
          dst_sm[(4 + j) * 32 + lane] = v1 ? ldg16(kp1 + j * 64) : zz;
        }
      } else {
        const uint8_t* vp = gv_base + (size_t)kv0 * rs + gr * 16;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          dst_sm[i * 32 + lane] = vv0 ? ldg16(vp + i * 128) : zz;
          dst_sm[(2 + i) * 32 + lane] = vv1 ? ldg16(vp + rs + i * 128) : zz;
          dst_sm[(4 + i) * 32 + lane] = vv8 ? ldg16(vp + 8 * rs + i * 128) : zz;
          dst_sm[(6 + i) * 32 + lane] = vv9 ? ldg16(vp + 9 * rs + i * 128) : zz;
        }
      }
      bar_pair(pair);

      if (dt[0]) {
        const uint4* ks = kv_sm + (((pair * 2) * 2 + 0) * 8) * 32;
        const uint4* vs = kv_sm + (((pair * 2) * 2 + 1) * 8) * 32;
        float sn[NT][4];
#pragma unroll
        for (int u = 0; u < NT; ++u) sn[u][0] = sn[u][1] = sn[u][2] = sn[u][3] = 0.f;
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
        const float lm0 = v0 ? glog2_base[k0] : 0.f;
        const float lm1 = v1 ? glog2_base[k1] : 0.f;
#pragma unroll
        for (int u = 0; u < NT; ++u) {
          if (!dt[u]) continue;
          const float ua = ma[u] == -INFINITY ? 0.f : ma[u], ub = mb[u] == -INFINITY ? 0.f : mb[u];
          const int c0 = col_base + 8 * u;
          const bool va = (c0 + ca) < NC, vb = (c0 + cb) < NC;
          sn[u][0] = (va && v0) ? fmaf(sn[u][0], sc, lm0 - ua) : -INFINITY;
          sn[u][1] = (vb && v0) ? fmaf(sn[u][1], sc, lm0 - ub) : -INFINITY;
          sn[u][2] = (va && v1) ? fmaf(sn[u][2], sc, lm1 - ua) : -INFINITY;
          sn[u][3] = (vb && v1) ? fmaf(sn[u][3], sc, lm1 - ub) : -INFINITY;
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
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint4 r0 = vs[i * 32 + lane];
          const uint4 r1 = vs[(2 + i) * 32 + lane];
          const uint4 r8 = vs[(4 + i) * 32 + lane];
          const uint4 r9 = vs[(6 + i) * 32 + lane];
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
      }
      bar_pair(pair);
    }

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
    const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks + (base_part + ci);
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
  }
}

// ------------------------------------------------------------------------------- 7. 3-Branch Online Softmax Combine
// Merges Branch C-Active [0..nch_c_act), Branch A+B [nch_c_tph..nch_c_tph+nch_l+nch_s), and Branch C-Gist
// [gist_base..gist_base+nch_g) (all unscaled float32 partials) in exact config-B gate-then-sink epilogue.
// Grid: (3 * R, 8, n), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) combine_kernel(DecodeParams np) {
  using namespace da;
  const Params& p = np.da;
  const int col = blockIdx.x, g = blockIdx.y, s = blockIdx.z;
  const int R = p.nrows ? p.nrows[s] : p.R;
  if (col >= kG * R) return;
  const int d = threadIdx.x;
  const int NCs = kG * p.R;
  const int pos0 = p.ctx[s], qlast = pos0 + R - 1;
  const int end_g = tph::calc_end_g(pos0, np.w_loc, np.chunk_size);
  const int sink_g = np.sink_tokens / np.chunk_size;
  const int evict_g = calc_evict_g(pos0, np.w_loc, np.chunk_size, np.sink_tokens, np.active_pages, np.gist_budget);
  const int n_far = max(0, end_g - evict_g);
  const int k_far = min(np.topk, kMaxAnchorTopK - sink_g);
  const int n_coarse_tph = tph::calc_coarse_count(end_g, np.chunk_size, np.sink_tokens);
  const int nch_c_tph = tph::coarse_chunks(n_coarse_tph);
  const int nch_c_act = (np.coarse_fallback && n_far > k_far) ? tph::coarse_chunks(n_far) : 0;
  const int nch_l = tph::local_chunks(pos0, qlast, np.w_loc, np.chunk_size);
  const int k_eff = np.sel_cnt[(size_t)s * kHkv + g];
  const int k_anc = min(k_eff, sink_g + k_far);
  const int nch_s_anc = sparse_partials(k_anc);
  const int nch_s_supp = sparse_partials(max(0, k_eff - k_anc));
  const int nch_s = nch_s_anc + (col >= kGqa ? nch_s_supp : 0);
  const int ls_end = nch_c_tph + nch_l + nch_s;
  const int gist_base = nch_c_tph + nch_l + nch_s_anc + nch_s_supp;
  const int n_gist = calc_gist_count(evict_g, sink_g, np.gist_budget);
  const int nch_g = gist_partials(n_gist);
  const size_t pbase = ((size_t)s * kHkv + g) * p.max_chunks;

  float M = -INFINITY;
  for (int i = 0; i < nch_c_act; ++i) M = fmaxf(M, __ldcg(&p.ml_part[(pbase + i) * NCs + col]).x);
  for (int i = nch_c_tph; i < ls_end; ++i) M = fmaxf(M, __ldcg(&p.ml_part[(pbase + i) * NCs + col]).x);
  for (int i = gist_base; i < gist_base + nch_g; ++i) M = fmaxf(M, __ldcg(&p.ml_part[(pbase + i) * NCs + col]).x);

  float L = 0.f, O = 0.f;
  for (int i = 0; i < nch_c_act; ++i) {
    const float2 ml = __ldcg(&p.ml_part[(pbase + i) * NCs + col]);
    const float f = ml.x == -INFINITY ? 0.f : ex2(ml.x - M);
    L = fmaf(ml.y, f, L);
    O = fmaf(__ldcg(&p.o_part[((pbase + i) * NCs + col) * kD + d]), f, O);
  }
  for (int i = nch_c_tph; i < ls_end; ++i) {
    const float2 ml = __ldcg(&p.ml_part[(pbase + i) * NCs + col]);
    const float f = ml.x == -INFINITY ? 0.f : ex2(ml.x - M);
    L = fmaf(ml.y, f, L);
    O = fmaf(__ldcg(&p.o_part[((pbase + i) * NCs + col) * kD + d]), f, O);
  }
  for (int i = gist_base; i < gist_base + nch_g; ++i) {
    const float2 ml = __ldcg(&p.ml_part[(pbase + i) * NCs + col]);
    const float f = ml.x == -INFINITY ? 0.f : ex2(ml.x - M);
    L = fmaf(ml.y, f, L);
    O = fmaf(__ldcg(&p.o_part[((pbase + i) * NCs + col) * kD + d]), f, O);
  }
  const int t = col / kG, h = g * kG + col % kG;
  const size_t row = (size_t)p.row0[s] + t;
  const float o = L > 0.f ? O / L : 0.f;
  const float lse = L > 0.f ? (M + __log2f(L)) * kLn2 : -INFINITY;
  const size_t oi = row * (kHq * kD) + (size_t)h * kD + d;
  float r = o * sigmoid_cfgb(bf2f(p.gate[oi]));
  r = r * sigmoid_cfgb(lse - bf2f(p.sink[row * kHq + h]));
  p.out[oi] = f2bf(r);
  if (p.out32) p.out32[oi] = o;
}

// ------------------------------------------------------------------------------- 8. Prefill Stage-1 Tensor-Core Quest
// One CTA per (sparse-eligible prefill tile, KV head g).
// Uses exact Tensor Core MMA identity `Q @ K_mid^T + |Q| @ K_rad^T == sum_d max(q_d*kmin_d, q_d*kmax_d)` for EVERY ONE
// of the tile's 128 GQA rows (zero q_min/q_max token-group bounding-box dilution!).
// Pass 1 computes exact per-row max across all `n_far` chunks; Pass 2 normalizes every row by its own max, takes the
// tile max per chunk, and maintains exact global Top-K_far via 128-thread bitonic sort of 256 packed (score, ~cid) keys.
// Always prepends exact BF16 sink chunks [0..sink_g) and writes sorted ascending IDs to `pf_sel_cid[tile_id*8 + g]`.
// Grid: (n_sparse_tiles, 8, 1), Block: (128, 1, 1), Dynamic SMEM: 52 KiB (`NSA_PF_QUEST_SMEM`).
__global__ void __launch_bounds__(128, 2) prefill_quest_topk_kernel(const PrefillParams np) {
  using namespace pfa;
  constexpr int NW = 4, MT = 2, NT = NW * 32, BR = NW * 16 * MT, BK = 64, DCH8 = kD / 16;
  const Params& p = np.pfa;
  extern __shared__ __align__(128) unsigned char smem_raw[];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g_lane = lane >> 2, t4 = lane & 3;
  const int g = blockIdx.y;
  const int4 it = p.items[blockIdx.x];
  const int4 it2 = p.items2[blockIdx.x];
  const Seg sg = p.segs[it.x];
  const int rows = kGqa * sg.len;
  const int R0 = it.y;
  const int tile_id = it2.w;
  const size_t tg_idx = (size_t)tile_id * kHkv + g;

  const int end_g = tph::calc_end_g(sg.past, np.w_loc, np.chunk_size);
  if (end_g <= 0) {
    if (tid == 0) np.pf_sel_cnt[tg_idx] = 0;
    return;
  }
  const int sink_g = np.sink_tokens / np.chunk_size;
  const int evict_g = calc_evict_g(sg.past, np.w_loc, np.chunk_size, np.sink_tokens, np.active_pages, np.gist_budget);
  const int start_far = max(0, evict_g - sink_g);
  const int n_far = max(0, end_g - evict_g);
  const int k_far = min(np.pf_topk, kPrefillTopK - sink_g);
  int* out_cid = np.pf_sel_cid + tg_idx * kPrefillTopK;

  if (it.z != 0) {
    // PHOTON-DSA fast coarse+sink prefill tile: keep exact BF16 sink [0..min(end_g, sink_g)) only,
    // skipping O(n_far) Quest scan and host-RAM sparse far gathers while coarse_masked covers all far chunks.
    const int k_tot = min(end_g, sink_g);
    if (tid < k_tot) out_cid[tid] = tid;
    if (tid == 0) np.pf_sel_cnt[tg_idx] = k_tot;
    return;
  }

  int n_pin_ev = 0;
  {
    const int slot = np.seg_slot[it.x];
    const int n_pin_raw = (np.pin_cnt != nullptr && np.pin_cid != nullptr) ? min(np.pin_cnt[slot], kMaxPinChunks) : 0;
    if (n_pin_raw > 0 && evict_g > sink_g) {
      const int* slot_pins = np.pin_cid + (size_t)slot * kMaxPinChunks;
      for (int i = 0; i < n_pin_raw; ++i) {
        const int pc = slot_pins[i];
        if (pc >= sink_g && pc < evict_g) ++n_pin_ev;
      }
      if (n_pin_ev > k_far) n_pin_ev = k_far;
    }
  }
  const int k_far_act = k_far - n_pin_ev;

  if (n_far <= k_far_act || k_far_act == 0) {
    // Fast path: exact BF16 sink + evicted pinned chunks + all active far [evict_g..end_g), already sorted ascending.
    const int take_far = (n_far <= k_far_act) ? n_far : 0;
    const int k_tot = (end_g <= sink_g) ? end_g : (sink_g + n_pin_ev + take_far);
    if (tid < k_tot) {
      if (tid < sink_g) {
        out_cid[tid] = tid;
      } else if (tid < sink_g + n_pin_ev) {
        const int slot = np.seg_slot[it.x];
        const int n_pin_raw = min(np.pin_cnt[slot], kMaxPinChunks);
        const int* slot_pins = np.pin_cid + (size_t)slot * kMaxPinChunks;
        int pin_lo = 0;
        while (pin_lo < n_pin_raw && slot_pins[pin_lo] < sink_g) ++pin_lo;
        out_cid[tid] = slot_pins[pin_lo + (tid - sink_g)];
      } else {
        out_cid[tid] = evict_g + (tid - sink_g - n_pin_ev);
      }
    }
    if (tid == 0) np.pf_sel_cnt[tg_idx] = k_tot;
    return;
  }

  // Dynamic SMEM layout (51,456 B <= 52 KiB):
  //   kmid_buf: [64][128] u8   ( 8,192 B)
  //   krad_buf: [64][128] u8   ( 8,192 B)
  //   qs:       [128][128] f16 (32,768 B)
  //   s_tile:   [64] u32       (   256 B)
  //   s_cand:   [256] u64      ( 2,048 B)
  using C = CfgFp8Far<NW, MT>;
  uint8_t* kmid_buf = smem_raw;
  uint8_t* krad_buf = smem_raw + C::TILE_B;
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw + C::Q_OFF_B);
  uint32_t* s_tile = reinterpret_cast<uint32_t*>(smem_raw + C::Q_OFF_B + BR * kD * 2);
  uint64_t* s_cand = reinterpret_cast<uint64_t*>(s_tile + 64);

  // Load tile's exact Q [128][128] bf16 -> fp16 swizzled layout (identical to prefill_coarse_masked).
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

  const int* pt = p.page_table + sg.pt_off;
  const long long kv_thread8 = (long long)(tid >> 3) * p.s_slot + (long long)g * p.s_head + (tid & 7) * 16;
  auto load_tile8 = [&](int tile_i, uint8_t* dst, const uint8_t* src) {
    const int rel_k0 = tile_i * BK;
    const int abs_k0 = start_far + rel_k0;
    const uint8_t* base = src + (long long)__ldg(pt + (abs_k0 >> p.page_shift)) * p.s_page +
                          (long long)(abs_k0 & ((1 << p.page_shift) - 1)) * p.s_slot + kv_thread8;
#pragma unroll
    for (int j = 0; j < (BK * DCH8) / NT; ++j) {
      const int row = (tid >> 3) + j * (NT / DCH8);
      const bool ok = rel_k0 + row < n_far;
      cp_async16(dst + swz8(row, tid & 7), ok ? base + (long long)j * (NT / DCH8) * p.s_slot : src, ok ? 16 : 0);
    }
  };

  const int ntiles = (n_far + BK - 1) / BK;
  const float qk_sc = p.qk_scale;

  auto score_tile_tc = [&](float sc[MT][BK / 8][4]) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) sc[mt][nt][0] = sc[mt][nt][1] = sc[mt][nt][2] = sc[mt][nt][3] = 0.f;
#pragma unroll 1
    for (int kk = 0; kk < DCH / 2; ++kk) {
      unsigned a[MT][4], a_abs[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                    smem_addr(qs + swz((warp * MT + mt) * 16 + (lane & 15), kk * 2 + (lane >> 4))));
#pragma unroll
        for (int r = 0; r < 4; ++r) a_abs[mt][r] = a[mt][r] & 0x7fff7fffu;
      }
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const uint32_t wm = *reinterpret_cast<const uint32_t*>(kmid_buf + swz8(nt * 8 + g_lane, kk) + t4 * 4);
        const unsigned bm0 = place2(wm, wm, psel(0, 1));
        const unsigned bm1 = place2(wm, wm, psel(2, 3));
        const uint32_t wr = *reinterpret_cast<const uint32_t*>(krad_buf + swz8(nt * 8 + g_lane, kk) + t4 * 4);
        const unsigned br0 = place2(wr, wr, psel(0, 1));
        const unsigned br1 = place2(wr, wr, psel(2, 3));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma_f16(sc[mt][nt], a[mt], bm0, bm1);
          mma_f16(sc[mt][nt], a_abs[mt], br0, br1);
        }
      }
    }
  };

  // Pass 1: exact per-row max across all `n_far` chunks for every single one of the 128 GQA rows.
  float rmax[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) rmax[mt][0] = rmax[mt][1] = -INFINITY;

#pragma unroll 1
  for (int ti = 0; ti < ntiles; ++ti) {
    load_tile8(ti, kmid_buf, np.crs_kmin);
    load_tile8(ti, krad_buf, np.crs_kmax);
    pfa::cp_commit();
    pfa::cp_wait<0>();
    __syncthreads();

    float sc[MT][BK / 8][4];
    score_tile_tc(sc);
    const int kmin = ti * BK;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int jl0 = nt * 8 + t4 * 2;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (kmin + jl0 + (e & 1) < n_far) {
            rmax[mt][e >> 1] = fmaxf(rmax[mt][e >> 1], sc[mt][nt][e] * qk_sc);
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rmax[mt][r] = fmaxf(rmax[mt][r], __shfl_xor_sync(0xffffffffu, rmax[mt][r], 1));
      rmax[mt][r] = fmaxf(rmax[mt][r], __shfl_xor_sync(0xffffffffu, rmax[mt][r], 2));
    }
  }

  // Pass 2: normalize every row by its own rmax, reduce tile max per chunk, merge into exact running Top-K_far.
  s_cand[tid] = 0ULL;
  s_cand[tid + 128] = 0ULL;
  bool r_ok[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    r_ok[mt][0] = (R0 + (warp * MT + mt) * 16 + g_lane) < rows;
    r_ok[mt][1] = (R0 + (warp * MT + mt) * 16 + g_lane + 8) < rows;
  }

#pragma unroll 1
  for (int ti = 0; ti < ntiles; ++ti) {
    load_tile8(ti, kmid_buf, np.crs_kmin);
    load_tile8(ti, krad_buf, np.crs_kmax);
    pfa::cp_commit();
    if (tid < 64) s_tile[tid] = 0u;
    pfa::cp_wait<0>();
    __syncthreads();

    float sc[MT][BK / 8][4];
    score_tile_tc(sc);
    const int kmin = ti * BK;

#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt) {
      const int jl0 = nt * 8 + t4 * 2;
#pragma unroll
      for (int c_sub = 0; c_sub < 2; ++c_sub) {
        const int jl = jl0 + c_sub;
        float v = -INFINITY;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          if (r_ok[mt][0]) v = fmaxf(v, fmaf(sc[mt][nt][c_sub], qk_sc, -rmax[mt][0]));
          if (r_ok[mt][1]) v = fmaxf(v, fmaf(sc[mt][nt][2 + c_sub], qk_sc, -rmax[mt][1]));
        }
        // Reduce max across the 8 g_lanes (same t4 = same chunk column jl).
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
        if (g_lane == 0 && (kmin + jl) < n_far && v > -INFINITY) {
          atomicMax(&s_tile[jl], f32_to_ordered_u32(v));
        }
      }
    }
    __syncthreads();

    if (tid < 64) {
      const int kp = kmin + tid;
      const uint32_t u = s_tile[tid];
      s_cand[128 + tid] = (kp < n_far && u > 0u)
                              ? ((static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(evict_g + kp)))
                              : 0ULL;
    } else {
      s_cand[128 + tid] = 0ULL;
    }
    __syncthreads();

    // 256-element descending bitonic sort using all 128 threads -> s_cand[0..k_far) is exact running top-k_far.
    for (int size = 2; size <= 256; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        const int pos = 2 * tid - (tid & (stride - 1));
        const bool desc = (pos & size) == 0;
        const uint64_t a = s_cand[pos], b = s_cand[pos + stride];
        if ((desc && a < b) || (!desc && a > b)) {
          s_cand[pos] = b;
          s_cand[pos + stride] = a;
        }
        __syncthreads();
      }
    }
    if (tid >= k_far_act) s_cand[tid] = 0ULL;
    __syncthreads();
  }

  // Extract selected active far cids into s_sel_i[0..128) and bitonic-sort ascending.
  const int my_cid = (tid < k_far_act) ? static_cast<int>(~static_cast<uint32_t>(s_cand[tid] & 0xffffffffu)) : 0x7fffffff;
  __syncthreads();
  int* s_sel_i = reinterpret_cast<int*>(s_cand);
  s_sel_i[tid] = my_cid;
  __syncthreads();
  for (int size = 2; size <= 128; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      if (tid < 64) {
        const int pos = 2 * tid - (tid & (stride - 1));
        const bool asc = (pos & size) == 0;
        const int a = s_sel_i[pos], b = s_sel_i[pos + stride];
        if ((asc && a > b) || (!asc && a < b)) {
          s_sel_i[pos] = b;
          s_sel_i[pos + stride] = a;
        }
      }
      __syncthreads();
    }
  }

  const int k_tot = sink_g + n_pin_ev + k_far_act;
  if (tid < sink_g) {
    out_cid[tid] = tid;
  } else if (tid < sink_g + n_pin_ev) {
    const int slot = np.seg_slot[it.x];
    const int n_pin_raw = min(np.pin_cnt[slot], kMaxPinChunks);
    const int* slot_pins = np.pin_cid + (size_t)slot * kMaxPinChunks;
    int pin_lo = 0;
    while (pin_lo < n_pin_raw && slot_pins[pin_lo] < sink_g) ++pin_lo;
    out_cid[tid] = slot_pins[pin_lo + (tid - sink_g)];
  } else if (tid < k_tot) {
    out_cid[tid] = s_sel_i[tid - sink_g - n_pin_ev];
  }
  if (tid == 0) np.pf_sel_cnt[tg_idx] = k_tot;
}

// ------------------------------------------------------------------------------- 9. Prefill Branch C: Masked Coarse (FP8)
// Attends to HBM FP8 coarse far slots [0..n_far) with uniform +log2(C) weight, masking out this head's selected far
// chunks in `pf_sel_cid[tile_id*8 + g, sink_g..k_eff)` and scaling accumulators by 256.0f before writing to `p.ws`.
__global__ void __launch_bounds__(128, 2) prefill_coarse_masked_kernel(const PrefillParams np) {
  using namespace pfa;
  constexpr int NW = 4, MT = 2, NT = NW * 32, BR = NW * 16 * MT, BK = 64, DCH8 = kD / 16;
  const Params& p = np.pfa;
  extern __shared__ __align__(128) unsigned char smem_raw[];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g_lane = lane >> 2, t4 = lane & 3;
  const int g = blockIdx.y;
  const int4 it = p.items[blockIdx.x];
  const int4 it2 = p.items2[blockIdx.x];
  const Seg sg = p.segs[it.x];
  const int rows = kGqa * sg.len;
  const int R0 = it.y;
  const int tile_id = it2.w;
  const int* pt = p.page_table + sg.pt_off;

  const int end_g = tph::calc_end_g(sg.past, np.w_loc, np.chunk_size);
  const int sink_g = np.sink_tokens / np.chunk_size;
  const int evict_g = calc_evict_g(sg.past, np.w_loc, np.chunk_size, np.sink_tokens, np.active_pages, np.gist_budget);
  const int start_far = max(0, evict_g - sink_g);
  const int n_far = max(0, end_g - evict_g);
  const float log2_c = np.log2_c;

  const size_t tg_idx = (size_t)tile_id * kHkv + g;
  const int k_eff = np.pf_sel_cnt[tg_idx];
  const int n_sel_far = max(0, k_eff - sink_g);
  __shared__ int s_sel[kPrefillTopK];
  if (tid < n_sel_far) s_sel[tid] = np.pf_sel_cid[tg_idx * kPrefillTopK + sink_g + tid];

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
  const long long kv_thread8 = (long long)(tid >> 3) * p.s_slot + (long long)g * p.s_head + (tid & 7) * 16;
  auto load_kv8 = [&](int i, uint8_t* dst, const uint8_t* src) {
    const int rel_k0 = (first + i) * BK;
    const int abs_k0 = start_far + rel_k0;
    const uint8_t* base = src + (long long)__ldg(pt + (abs_k0 >> p.page_shift)) * p.s_page +
                          (long long)(abs_k0 & ((1 << p.page_shift) - 1)) * p.s_slot + kv_thread8;
#pragma unroll
    for (int j = 0; j < (BK * DCH8) / NT; ++j) {
      const int row = (tid >> 3) + j * (NT / DCH8);
      const bool ok = rel_k0 + row < n_far;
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
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int jl0 = nt * 8 + t4 * 2;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int kp = kmin + jl0 + (e & 1);
          const bool vis = (kp < n_far) && !cid_in_sorted(s_sel, n_sel_far, evict_g + kp);
          const float x = vis ? fmaf(sc[mt][nt][e], p.qk_scale, log2_c) : -INFINITY;
          sc[mt][nt][e] = x;
          rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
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
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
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

  // Scale FP8 output accumulator by 256.0f into exact unscaled float32 BEFORE writing to p.ws!
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int dt = 0; dt < kD / 8; ++dt) {
      o[mt][dt][0] *= 256.0f;
      o[mt][dt][1] *= 256.0f;
      o[mt][dt][2] *= 256.0f;
      o[mt][dt][3] *= 256.0f;
    }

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
        const float o0 = o[mt][dt][2 * r] / den, o1 = o[mt][dt][2 * r + 1] / den;
        if (p.o32) *reinterpret_cast<float2*>(p.o32 + (size_t(t) * kHeads + h) * kD + col) = make_float2(o0, o1);
        const uint32_t gw = *reinterpret_cast<const uint32_t*>(grow + col);
        const float y0 = (o0 * sigmoid_cfgb(bf_lo(gw))) * fs;
        const float y1 = (o1 * sigmoid_cfgb(bf_hi(gw))) * fs;
        *reinterpret_cast<uint32_t*>(orow + col) = pack_bf16x2(y0, y1);
      }
    }
}

// ------------------------------------------------------------------------------- 10. Prefill Branch B: Exact BF16 Sparse
// Reads this KV head's K_tot <= 128 exact BF16 chunks (sink [0..sink_g) + top-K_far far chunks) directly from pinned
// DEVICEMAP host RAM (`[g_visit][hp][g][c][2][C][128]`) via coalesced uint4 loads into swizzled BF16 SMEM, executes
// exact TC BF16 MMA, and merges its unscaled float32 partial into `p.ws + p.cnt`.
__global__ void __launch_bounds__(128, 2) prefill_sparse_kernel(const PrefillParams np) {
  using namespace pfa;
  constexpr int NW = 4, MT = 2, NT = NW * 32, BR = NW * 16 * MT, BK = 64;
  const Params& p = np.pfa;
  extern __shared__ __align__(128) unsigned char smem_raw[];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g_lane = lane >> 2, t4 = lane & 3;
  const int g = blockIdx.y;
  const int4 it = p.items[blockIdx.x];
  const int4 it2 = p.items2[blockIdx.x];
  const Seg sg = p.segs[it.x];
  const int rows = kGqa * sg.len;
  const int R0 = it.y;
  const int tile_id = it2.w;
  const size_t tg_idx = (size_t)tile_id * kHkv + g;

  const int k_eff = np.pf_sel_cnt[tg_idx];
  __shared__ int s_sel[kPrefillTopK];
  if (tid < k_eff) s_sel[tid] = np.pf_sel_cid[tg_idx * kPrefillTopK + tid];

  const int C = np.chunk_size;
  const int n_exact_tok = k_eff * C;
  const int ntiles = (n_exact_tok + BK - 1) / BK;
  const int chunks_per_page = kPageTokens / C;
  const size_t half_head_chunk_bytes = (size_t)C * kDim * 2;
  const size_t head_chunk_bytes = 2 * half_head_chunk_bytes;
  const int* pth = np.pt_host + (size_t)it.x * np.pt_host_stride;

  float o[MT][kD / 8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int i = 0; i < kD / 8; ++i) o[mt][i][0] = o[mt][i][1] = o[mt][i][2] = o[mt][i][3] = 0.f;
  float m[MT][2], l[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) m[mt][0] = m[mt][1] = -INFINITY, l[mt][0] = l[mt][1] = 0.f;

  using Cfg = CfgFar<NW, MT, 1, 1>;
  uint16_t* sm = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* kbuf0 = sm;
  uint16_t* vbuf0 = sm + Cfg::TILE;
  uint16_t* qs = sm + Cfg::Q_OFF;
#pragma unroll
  for (int i = 0; i < (BR * DCH) / NT; ++i) {
    const int id = tid + i * NT, r = id >> 4, c = id & 15;
    const int R = min(R0 + r, rows - 1);
    const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
    *reinterpret_cast<uint4*>(qs + swz(r, c)) = *reinterpret_cast<const uint4*>(p.q + (size_t(t) * kHeads + h) * kD + c * 8);
  }
  __syncthreads();

  const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
  auto load_host_kv = [&](int tile_i, uint16_t* dst, bool is_v) {
    const int base_tok = tile_i * BK;
    const int col16 = tid & 15;
#pragma unroll
    for (int j = 0; j < (BK * DCH) / NT; ++j) {
      const int row = (tid >> 4) + j * (NT / 16);
      const int k_idx = base_tok + row;
      uint4 val = zz;
      if (k_idx < n_exact_tok) {
        const int kc = k_idx / C;
        const int jc = k_idx - kc * C;
        const int cid = s_sel[kc];
        const int tok0 = cid * C;
        const int hp = pth[tok0 >> kPageShift];
        const int c_in_page = (tok0 & kPageMask) / C;
        const size_t host_idx = (((size_t)np.g_visit * np.num_host_pages + hp) * kHkv + g) * chunks_per_page + c_in_page;
        const uint8_t* ptr = np.host_kv + host_idx * head_chunk_bytes + (is_v ? half_head_chunk_bytes : 0) +
                             (size_t)jc * (kDim * 2) + col16 * 16;
        val = *reinterpret_cast<const uint4*>(ptr);
      }
      *reinterpret_cast<uint4*>(dst + swz(row, col16)) = val;
    }
  };

#pragma unroll 1
  for (int i = 0; i < ntiles; ++i) {
    load_host_kv(i, kbuf0, false);
    load_host_kv(i, vbuf0, true);
    __syncthreads();

    const int kmin = i * BK;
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
      for (int np_i = 0; np_i < BK / 16; ++np_i) {
        unsigned b[4];
        ldmatrix_x4(b[0], b[1], b[2], b[3],
                    smem_addr(kbuf0 + swz(np_i * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1))));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma_bf16(sc[mt][2 * np_i], a[mt], b[0], b[1]);
          mma_bf16(sc[mt][2 * np_i + 1], a[mt], b[2], b[3]);
        }
      }
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      float rmax[2] = {m[mt][0], m[mt][1]};
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int jl0 = nt * 8 + t4 * 2;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int kp = kmin + jl0 + (e & 1);
          const float x = (kp < n_exact_tok) ? (sc[mt][nt][e] * p.qk_scale) : -INFINITY;
          sc[mt][nt][e] = x;
          rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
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
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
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
                        smem_addr(vbuf0 + swz(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                              (2 * dq + h0) * 2 + (lane >> 4))));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(o[mt][2 * (2 * dq + h0)], a[mt], b[0], b[1]);
            mma_bf16(o[mt][2 * (2 * dq + h0) + 1], a[mt], b[2], b[3]);
          }
        }
      }
    }
    __syncthreads();
  }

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
        const float o0 = o[mt][dt][2 * r] / den, o1 = o[mt][dt][2 * r + 1] / den;
        if (p.o32) *reinterpret_cast<float2*>(p.o32 + (size_t(t) * kHeads + h) * kD + col) = make_float2(o0, o1);
        const uint32_t gw = *reinterpret_cast<const uint32_t*>(grow + col);
        const float y0 = (o0 * sigmoid_cfgb(bf_lo(gw))) * fs;
        const float y1 = (o1 * sigmoid_cfgb(bf_hi(gw))) * fs;
        *reinterpret_cast<uint32_t*>(orow + col) = pack_bf16x2(y0, y1);
      }
    }
}

// ------------------------------------------------------------------------------- 11. Prefill Branch C-Gist: Bounded AsymKV (BF16)
// Reads this (slot, KV head)'s `n_gist <= gist_budget` Bounded AsymKV BF16 centroids directly from contiguous HBM
// `gist_k/gist_v` with per-centroid `+log2(m_i)` bias in log2 softmax space, executes exact TC BF16 MMA, and merges
// its unscaled float32 partial into `p.ws + p.cnt` alongside Branch A, B, and C-Active.
__global__ void __launch_bounds__(128, 2) prefill_gist_kernel(const PrefillParams np) {
  using namespace pfa;
  constexpr int NW = 4, MT = 2, NT = NW * 32, BR = NW * 16 * MT, BK = 64;
  const Params& p = np.pfa;
  extern __shared__ __align__(128) unsigned char smem_raw[];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g_lane = lane >> 2, t4 = lane & 3;
  const int g = blockIdx.y;
  const int4 it = p.items[blockIdx.x];
  const int4 it2 = p.items2[blockIdx.x];
  const Seg sg = p.segs[it.x];
  const int rows = kGqa * sg.len;
  const int R0 = it.y;
  const int slot = np.seg_slot[it.x];

  const int sink_g = np.sink_tokens / np.chunk_size;
  const int evict_g = calc_evict_g(sg.past, np.w_loc, np.chunk_size, np.sink_tokens, np.active_pages, np.gist_budget);
  const int n_gist = calc_gist_count(evict_g, sink_g, np.gist_budget);
  const int ntiles = (n_gist + BK - 1) / BK;

  const size_t head_base = ((size_t)slot * kHkv + g) * np.gist_stride;
  const uint8_t* gk_base = reinterpret_cast<const uint8_t*>(np.gist_k + head_base * kDim);
  const uint8_t* gv_base = reinterpret_cast<const uint8_t*>(np.gist_v + head_base * kDim);
  const float* glog2_base = np.gist_log2m + head_base;

  float o[MT][kD / 8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int i = 0; i < kD / 8; ++i) o[mt][i][0] = o[mt][i][1] = o[mt][i][2] = o[mt][i][3] = 0.f;
  float m[MT][2], l[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) m[mt][0] = m[mt][1] = -INFINITY, l[mt][0] = l[mt][1] = 0.f;

  __shared__ float s_log2m[BK];
  using Cfg = CfgFar<NW, MT, 1, 1>;
  uint16_t* sm = reinterpret_cast<uint16_t*>(smem_raw);
  uint16_t* kbuf0 = sm;
  uint16_t* vbuf0 = sm + Cfg::TILE;
  uint16_t* qs = sm + Cfg::Q_OFF;
#pragma unroll
  for (int i = 0; i < (BR * DCH) / NT; ++i) {
    const int id = tid + i * NT, r = id >> 4, c = id & 15;
    const int R = min(R0 + r, rows - 1);
    const int t = sg.q0 + R / kGqa, h = g * kGqa + R % kGqa;
    *reinterpret_cast<uint4*>(qs + swz(r, c)) = *reinterpret_cast<const uint4*>(p.q + (size_t(t) * kHeads + h) * kD + c * 8);
  }
  __syncthreads();

  const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
  constexpr size_t kRowBytes = (size_t)kDim * 2;
  auto load_gist_kv = [&](int tile_i, uint16_t* dst, const uint8_t* src) {
    const int base_g = tile_i * BK;
    const int col16 = tid & 15;
#pragma unroll
    for (int j = 0; j < (BK * DCH) / NT; ++j) {
      const int row = (tid >> 4) + j * (NT / 16);
      const int k_idx = base_g + row;
      const uint4 val = (k_idx < n_gist) ? *reinterpret_cast<const uint4*>(src + (size_t)k_idx * kRowBytes + col16 * 16) : zz;
      *reinterpret_cast<uint4*>(dst + swz(row, col16)) = val;
    }
  };

#pragma unroll 1
  for (int i = 0; i < ntiles; ++i) {
    load_gist_kv(i, kbuf0, gk_base);
    load_gist_kv(i, vbuf0, gv_base);
    const int kmin = i * BK;
    if (tid < BK) {
      s_log2m[tid] = (kmin + tid < n_gist) ? glog2_base[kmin + tid] : 0.f;
    }
    __syncthreads();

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
      for (int np_i = 0; np_i < BK / 16; ++np_i) {
        unsigned b[4];
        ldmatrix_x4(b[0], b[1], b[2], b[3],
                    smem_addr(kbuf0 + swz(np_i * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1))));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma_bf16(sc[mt][2 * np_i], a[mt], b[0], b[1]);
          mma_bf16(sc[mt][2 * np_i + 1], a[mt], b[2], b[3]);
        }
      }
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      float rmax[2] = {m[mt][0], m[mt][1]};
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int jl0 = nt * 8 + t4 * 2;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int jl = jl0 + (e & 1);
          const int kp = kmin + jl;
          const float x = (kp < n_gist) ? fmaf(sc[mt][nt][e], p.qk_scale, s_log2m[jl]) : -INFINITY;
          sc[mt][nt][e] = x;
          rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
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
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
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
                        smem_addr(vbuf0 + swz(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                              (2 * dq + h0) * 2 + (lane >> 4))));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(o[mt][2 * (2 * dq + h0)], a[mt], b[0], b[1]);
            mma_bf16(o[mt][2 * (2 * dq + h0) + 1], a[mt], b[2], b[3]);
          }
        }
      }
    }
    __syncthreads();
  }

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
        const float o0 = o[mt][dt][2 * r] / den, o1 = o[mt][dt][2 * r + 1] / den;
        if (p.o32) *reinterpret_cast<float2*>(p.o32 + (size_t(t) * kHeads + h) * kD + col) = make_float2(o0, o1);
        const uint32_t gw = *reinterpret_cast<const uint32_t*>(grow + col);
        const float y0 = (o0 * sigmoid_cfgb(bf_lo(gw))) * fs;
        const float y1 = (o1 * sigmoid_cfgb(bf_hi(gw))) * fs;
        *reinterpret_cast<uint32_t*>(orow + col) = pack_bf16x2(y0, y1);
      }
    }
}

}  // namespace nsa
