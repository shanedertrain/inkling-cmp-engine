# 3-Branch NSA Paged-KV (`v2.4`, `--nsa-paged-kv`) Qualification & Benchmark Results (`2026-12-13`)

- **Hardware:** 8× FF-unlocked NVIDIA CMP 170HX (`2× 64 GiB` + `6× 80 GiB`, PCIe Gen4 ×16 `16.0 GT/s`, dual-socket EPYC, `180 W` GPU power cap, air-cooled; peak `67 °C` core / `75 °C` HBM)
- **Engine:** `inkling-cmp-engine` (`engine/kernels/glue/nsa_paged_kernels.cuh`, `450` total launchers = `225` engine + `225` drafter, `kpack_id 3dd5f29fb653d051f9d4f591d6142a74028a75c3ea15a5d44475fe527f409392`, CUDA `13.3.1` `sm_80`, Rust `1.98.0`)
- **Models Evaluated:** `Blackfrost-AI/Inkling-2-Mini-Derisked` and `thinkingmachines/Inkling-2-Mini` (Stock), paired with `Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16` (`B=16`, `--verify-width gated --lookup 8`, `--auto-think-landing --loop-guard`)

## 1. Architecture & Spill Audit

All 8 global attention visits (`g0..g7`) run per-KV-head 3-branch attention on frozen model weights (no sidecar or retraining):

- **Branch A (Exact BF16 Local):** Persistent 2-page BF16 local ring (`w_loc = 1,024`) via unmodified `tph::decode_local` / `tph::prefill_local<0>`. Below `1,024` tokens (`end_g == 0`), Branches B and C exit immediately for `100%` bit-exact equivalence to Dense BF16.
- **Branch B (Exact BF16 Sink + Sparse Gather):** Always includes exact BF16 sink `[0..64)` (`sink_g = 8` at `C=8`, `4` at `C=16`). Stage-1 Tensor-Core Quest scores all `n_far` chunks over FP8 E4M3 `{k_mid, k_rad}` (`q·k_mid + |q|·k_rad == sum_d max(q_d kmin_d, q_d kmax_d)`) with per-`(row, query-head)` max normalization and deterministic 2-pass radix top-K. Missed `4 KiB` (`C=8`) / `8 KiB` (`C=16`) per-head contiguous BF16 chunks stream over PCIe Gen4 ×16 from NUMA-pinned `CU_MEMHOSTALLOC_DEVICEMAP` host DRAM into a race-free 4-way set-associative HBM hot-chunk cache + overflow lines.
- **Branch C (Masked FP8 Coarse Fallback):** Attends to HBM FP8 `{k_mean, v_mean}` with `+log2(C)` weight over `[0..n_far)`, binary-search masking out selected IDs so zero chunks are double-counted (skipped when `n_far <= k_far`).
- **Partitioned Dual-Set Speculative Verify (`v2.4`, `K_anc <= 128` + `K_supp <= 128`):** At `R == 1`, selects only anchor `row 0`'s sorted `[0..k_anc)` (`0` overhead). At `R > 1` (speculative verify up to `B=16`), appends up to `128` disjoint sorted supplementary chunks scored strictly over `rows 1..R-1` into dedicated tail partials excluded by `row 0` in `combine_kernel` and `decode_coarse_masked_kernel{,16}`. This keeps `row 0` bit-exact to `R == 1` (`40/40` Leviathan `sdist`, `0` zero-prob draws) while giving verify rows `1..15` `256` total exact BF16 chunks (`2,048` far tokens at `C=8`, `4,096` at `C=16`).

Zero edits to stock kernels (`da::`, `pfa::`, `tph::`, `pmoe::`, `glue::`, `dflash2::`, `photon::`). All 15 `nsa::` kernels compile with **`LOCAL:0`** (`cuobjdump --dump-resource-usage pack_engine.cubin`):

| Kernel (`nsa::`) | `REG` | `STACK` | `SHARED` | `LOCAL` (spills) |
|---|---:|---:|---:|---:|
| `pool_and_spill_kernel` | `64` | `0` | `0 B` | **`0 B`** |
| `quest_rmax_decode_kernel` | `95` | `0` | `13,056 B` | **`0 B`** |
| `quest_score_decode_kernel` | `92` | `0` | `12,544 B` | **`0 B`** |
| `quest_select_decode_kernel` | `72` | `0` | `5,760 B` | **`0 B`** |
| `uva_gather_cached_kernel` | `78` | `0` | `0 B` | **`0 B`** |
| `decode_coarse_masked_kernel<false>` | `162` | `0` | `1,024 B` | **`0 B`** |
| `decode_coarse_masked_kernel<true>` | `228` | `0` | `1,024 B` | **`0 B`** |
| `decode_coarse_masked_kernel16` | `247` | `0` | `1,024 B` | **`0 B`** |
| `decode_sparse_kernel<false>` | `150` | `0` | `0 B` | **`0 B`** |
| `decode_sparse_kernel<true>` | `220` | `0` | `0 B` | **`0 B`** |
| `decode_sparse_kernel16` | `186` | `0` | `0 B` | **`0 B`** |
| `combine_kernel` | `38` | `0` | `0 B` | **`0 B`** |
| `prefill_quest_topk_kernel` | `122` | `0` | `0 B` (dyn `52 KiB`) | **`0 B`** |
| `prefill_coarse_masked_kernel` | `255` | `0` | `512 B` | **`0 B`** |
| `prefill_sparse_kernel` | `255` | `48` | `512 B` | **`0 B`** |

## 2. Qualification Gates (`180 W`, 1× CMP 170HX)

| Gate | Check | Config | Result |
|---|---|---|---|
| **Gate 1 (`ink-inv`)** | `graph_vs_eager`, `batch4/8`, `mixed_prefill_*`, `multi_prefill8_*`, `verify_layouts`, `step=0`, `reply_reuse` | `C=8 K=120` & `C=16 K=64` | **PASS** (`0` diffs on all invariant checks and `step=0`, `0` GEMM fallbacks, `0` reply-reuse failures, `KL <= 6.4e-4`) |
| **Gate 1 (`ink-spec`)** | `greedy --path 400` (`8,000` tok, 20 cases) | `C=8 K=120` / `C=16 K=64` | **PASS** (`10/8,000` = **`12.50/10k <= 15`** on both; `4.389` / `4.537 tok/rd`) |
| **Gate 1 (`ink-spec`)** | `sampled` (`T=1, top_p=0.95`, 20 cases) | `C=8 K=120` / `C=16 K=64` | **PASS** (`20/20`, `flags_or=0`, `4.025` / `3.938 tok/rd`) |
| **Gate 1 (`ink-spec`)** | Full `40/40` Leviathan `sdist` (`16,384` draws/ckpt = `655,360` draws) | `C=8 K=120` | **PASS** (**`40/40` PASS, `0` zero-prob draws**, `chi2_z ∈ [-1.094, +3.053]`, `mean_tpr=2.964`) |
| **Gate 2 (248K Zig)** | `gate_eval_200k_shared.py` (short, tools, 200K–248K needles, 86.7K & 163.8K multi-needles, 64K QA) | `C=8 K=120` (Derisked) | **PASS** (**`31/31` = `100%`**) |
| **Gate 2 (Suite 34)** | `eval_ink_server_suite.py` (`math 6`, `code 4`, `tool 3`, `needle 18` `4K..232K`, `multi 3`) | `C=8 K=120` (Derisked) | **PASS** (**`34/34` = `100%`**) |
| **Gate 2 (DUNNO & `<1024`)** | `verify_dunno_live.py` + `<1024` greedy exactness vs Dense BF16 | `C=8 K=120` (Stock) | **PASS** (**`5/5` DUNNO PASS** + **`5/5` bit-exact `<1024`** with DFlash2 enabled) |
| **Gate 3 (Coding)** | `Easy-54` (`conc=8`) & `Suite 12 medium` (`--auto-think-landing --loop-guard`) | `C=8 K=120` (Derisked) | **PASS** (**`54/54` in `101.1 s` = `32.03/min`**, **`9/12`** `56/61` subtests in `175,150` tok) |

## 3. Throughput, `1.00M` Warm Decode & `8 × 1.00M` Single-Card Residency (`180 W`)

- **Short-context throughput (`slots=16`, `1M` max-len, `80 GiB` `112 SM`, NUMA-local):**
  - `c=1`: **`521.7`** structured / **`342.3`** code / **`220.9`** prose tok/s (`16–18 ms` TTFT)
  - `c=8`: **`1,805.1`** structured / **`964.5`** code / **`862.4`** prose tok/s (`49–60 ms` TTFT)
  - `c=16`: **`2,555.1`** structured / **`1,375.6`** code / **`1,259.9`** prose tok/s (`59–80 ms` TTFT)
  - Cold prefill (`c=1`): `4K` **`8,918`** | `16K` **`8,241`** | `65K` **`6,816`** | `131K` **`5,599 tok/s`**
- **`240K ink-bench` decode step (`180 W`, CUDA Graphs On):**
  - `C=8 K=120` (`80G`, `112 SM`): `R=1` `13.21 ms` (`5.91 ms` attn, `72.0 r/s`), `R=8` `19.48 ms` (`10.06 ms` attn, `395.8 r/s`), `R=16` `22.10 ms` (`11.30 ms` attn, `696.2 r/s`)
  - `C=16 K=64` (`64G`, `128 SM`): `R=1` `13.74 ms` (`5.36 ms` attn, `69.1 r/s`), `R=8` `21.80 ms` (`10.66 ms` attn, `355.4 r/s`), `R=16` `23.97 ms` (`11.15 ms` attn, `647.7 r/s`)
- **`524K` & `1.00M` warm multi-turn decode (`80G`, `180 W`):**
  - `524K` (`521,040` tok): T1 **`186.3 tok/s`** (`PASS`, pf `2,790 tok/s`), T2 **`110.5 tok/s`** (`99.99%` hit, `0.765 s` TTFT, `key_ok=True`)
  - `1.00M` (`1,001,233` tok): T1 **`176.4 tok/s`** (`PASS`, **`+53.5%` vs Dense BF16 `114.9`**, pf `1,779 tok/s`), T2 **`83.9 tok/s`** (`99.995%` hit, `1.556 s` TTFT, `key_ok=True`, **`+17.2%` vs Dense BF16 `71.6`**)
- **Single-card `8 × 1.00M` concurrent residency (`80 GiB`, `C=8 K=120`, `--kv-pages 8200 --nsa-host-gib 280`):**
  - **`7,948,751` distinct tokens** (`8` unique ~994K sessions, `0` prefix sharing, unique needles at `10%, 22%, 35%, 50%, 62%, 74%, 85%, 92%` depths) simultaneously resident at **`61.3 GiB` HBM** (`61.6 GiB` peak during `c=8` decode, `63–65 °C` core / `69–71 °C` HBM).
  - Phase-2 simultaneous `c=8` recall: **`8/8` (`100%`) PASS in final content**, **`99.99%`** prefix cache hit across all 8 slots, **`212.3 tok/s` aggregate** (`7,941` tokens in `37.41 s`, `22.6–33.7 tok/s/user`).

## 4. Tradeoffs & Why Dense BF16 Stays Default

1. **Host RAM & PCIe link requirements:** NSA backs every logical page in pinned NUMA host RAM (`32 MiB/page`, e.g., `64 GiB` for `2,048` pages or `256 GiB` for `8,192` pages per card) and streams hot-cache misses over PCIe zero-copy UVA. On PCIe ×1 mining risers (`0.25–0.5 GB/s`) or low-RAM multi-GPU boxes, stay on HBM-only Dense BF16, `--kv-fp8`, or `--target-photon`.
2. **Cold prefill overhead (`-17%` to `-23%` vs Dense BF16, `-40%` vs Target-PHOTON at `1M`):** `4K` cold prefill is `8,918` vs `10,693 tok/s` Dense; `524K` is `2,790` vs `3,645` Dense / `4,622` Target-PHOTON; `1.00M` is `1,779` vs `2,213` Dense / `2,955` Target-PHOTON, due to PCIe BF16 host spill and 3-branch prefill scoring/gather. Warm multi-turn prefix hits (`99.99%`, `0.77–1.56 s` TTFT) amortize this on conversational/agentic workloads.
3. **Exactness past `1,024` tokens:** Below `1,024` tokens NSA is `100%` bit-exact (`5/5`); past `1,024` tokens it carries bounded `12.50/10k` greedy spec variance (PASS `<= 15/10k`, `40/40` Leviathan `sdist` PASS), whereas Dense BF16 remains `0 / 8,000` strictly lossless at all lengths and serves as the reference oracle.
