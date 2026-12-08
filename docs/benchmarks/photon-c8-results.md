# `DFlash2-PHOTON-L13` — Target-Anchored PHOTON Drafter Results & Verification

## 1. Summary

This release adds **Target-Anchored PHOTON** (`--drafter-arch auto|photon`) to the 5-layer DFlash2 speculative drafter in Rust + `sm_80` CUDA, parameterized by coarse chunk size (`C = 8` default, `C = 16` backwards-compatible).

An earlier ablation compared combining PHOTON (`arXiv:2512.20687`) with Recurloop's (`arXiv:2612.03907`) `T = 3, K = 2` looped 2-stream core. Target-Anchored PHOTON delivered large KV-memory and draft-latency savings, whereas Recurloop's extra layer passes added `~7 ms` of weight-read overhead per draft step and hurt end-to-end speculative `tok/s`. Accordingly, `main` ships the lean **PHOTON-only** runtime (`RustPhoton`).

Distilling **`DFlash2-PHOTON-L13 (C = 8)`** for 3,200 steps (4-GPU DDP, `164.5 min`, warm-started from `s3_l13_sel_anc`) closes the `C = 16` acceptance gap while preserving `8.0×` E4M3 coarse KV compression (`0.254 GiB` @ 504 pages) and `2.76×–3.21×` faster draft steps at high concurrency. On an 80 GiB CMP 170HX (`112 SMs`, `180 W`, `--lookup 0`, `--gate off`), **`PHOTON C = 8` beats both the full-global baseline `s3_l13_sel_anc` and `PHOTON C = 16` at every high-concurrency long-context operating point (`4×256K`, `8×256K`, `10×256K`, `12×256K`, `16×131K`)** with **`0 / 9,600`** greedy token diffs across 4K–261K.

---

## 2. Architecture

- **Backbone:** 5 untied DFlash2 layers (`H=2304, NH=32, KVH=8, HD=128, INTER=6912`; `526.85M` total params: `392.06M` backbone + `31.87M` PHOTON pooler/converter/summary + `102.92M` frozen selector codebooks).
  - Layers `0, 2, 4`: standard `SWA-2048` (`RING = 4096` BF16 ring, `rope_theta = 10,000`).
  - Layers `1, 3`: Target-Anchored PHOTON (`1/C`-rate FP8 E4M3 `CoarseDraftKvPool` with `global_rope_theta = 1,000,000`, L2-resident `LocalChunkRingBuffer` [`LOC_WIN = 64` BF16], and `R = 4` `ContextConverter` virtual prefix slots fused via exact log2 online softmax).
- **Clean-room `sm_80` CUDA kernels (`engine/kernels/dflash2/photon_kernels.cuh`):** 9 `photon::*` kernels, **zero register spills**, embedded in kpack `fa0ac41a61749f6d0963dd783a5406d81cca4267ffd23709896abb83f765d0c4` (E0 PASS).
- **Rust runtime (`engine/rust/crates/ink-runtime/src/photon/`):** CUDA-graphed per batch size `1..=sessions`, exposed via `--drafter-arch auto|dflash2|photon` in `ink-spec` and `ink-server`.

---

## 3. Distillation Curve (`DFlash2-PHOTON-L13`, `C = 8`, 3,200 Steps)

- **Setup:** 4-GPU DDP, warm-start from `s3_l13_sel_anc`; `blocks_per_seq=48`, `grad_accum=2` (`384` blocks/step), `max_ctx=65536`, `lr_new=3e-4`, `lr_backbone=1e-4` (80-step warmup, cosine to 0.1×), `sel_weight=0.50`, `rec_weight=0.30`, peak VRAM `20.4 GB`, `46–56°C`, total wall time `164.5 min`.

| Step | `val_med` (T0 / T1) | `val_ood` (T0 [lr] / T1) | `val_long` (T0 [lr] / T1) | `val_short` (T0 / T1) | Composite Score |
|---:|---:|---:|---:|---:|---:|
| 0 | 3.285 / 3.045 | 2.713 [2.297] / 2.497 | 3.853 [3.556] / 3.676 | 5.178 / 4.995 | 3.5586 |
| 400 | 4.734 / 4.520 | 3.180 [2.595] / 3.027 | 4.553 [4.338] / 4.417 | 5.874 / 6.022 | 4.4523 |
| 800 | 4.891 / 4.616 | 3.194 [2.615] / 2.972 | 4.620 [4.445] / 4.448 | 5.918 / 6.015 | 4.4892 |
| 1200 | 4.990 / 4.822 | 3.250 [2.661] / 3.114 | 4.674 [4.524] / 4.583 | 5.927 / 6.104 | 4.6036 |
| 1600 | 5.094 / 4.932 | 3.255 [2.684] / 3.110 | 4.696 [4.597] / 4.623 | 6.059 / 6.216 | 4.6642 |
| 2000 | 5.159 / 4.996 | 3.285 [2.701] / 3.140 | 4.731 [4.583] / 4.663 | 6.028 / 6.236 | 4.6996 |
| 2400 | 5.243 / 5.072 | 3.298 [2.727] / 3.157 | 4.742 [4.644] / 4.685 | 6.100 / 6.297 | 4.7416 |
| 2800 | 5.284 / 5.135 | 3.295 [2.727] / 3.172 | 4.774 [4.705] / 4.710 | 6.078 / 6.313 | 4.7662 |
| **3200** | **5.327 / 5.178** | **3.336 [2.783] / 3.194** | **4.791 [4.750] / 4.731** | **6.167 / 6.331** | **4.7988** |
| *PHOTON C=16 (1200)* | *4.796 / 4.651* | *3.179 [2.646] / 3.001* | *4.573 [4.382] / 4.442* | *6.027 / 6.233* | *4.4620* |
| *Baseline `s3_l13_sel_anc`* | *6.229 / 6.075* | *3.539 [3.081] / 3.382* | *4.923 [4.909] / 4.860* | *6.172 / 6.277* | *5.1043* |

---

## 4. Verification Matrix (`NVIDIA CMP 170HX`, 112 SMs, 80 GiB, `180 W`, `--lookup 0`, `--gate off`)

### 4.1 Gate 1 — Bit-Exact Losslessness (`T = 0`, 9,600 Tokens)

| Suite | Tokens | `s3_l13_sel_anc` (`diffs` / `tpr`) | `PHOTON C=16` (`diffs` / `tpr`) | **`PHOTON C=8` (`diffs` / `tpr`)** |
|---|---:|---:|---:|---:|
| `greedy_golden20` (`20 × 400`) | 8,000 | `0` / `3.945` | `0` / `3.571` | **`0` / `3.694`** |
| `greedy_depth_4k` (`gr-depth-4k`) | 400 | `0` / `7.125` | `0` / `6.879` | **`0` / `7.000`** |
| `greedy_depth_64k` (`gr-depth-64k`) | 400 | `0` / `5.250` | `0` / `4.750` | **`0` / `4.807`** |
| `greedy_depth_131k` (`gr-depth-131k`) | 400 | `0` / `5.115` | `0` / `4.290` | **`0` / `4.534`** |
| `greedy_depth_262k` (`gr-depth-261k`, fp8) | 400 | `0` / `4.807` | `0` / `4.694` | **`0` / `4.750`** |
| **Total** | **9,600** | **`0 / 9,600`** | **`0 / 9,600`** | **`0 / 9,600` (largest gap `0.0000`)** |

### 4.2 Gate 2 & Gate 3 — KV Memory, Draft Latency, and Throughput

| Point (`tf-agent-262k`, `38->61°C`) | Baseline `s3_l13_sel_anc` (`tok/s` / `draft` / `arena`) | `PHOTON C=16` (`tok/s` / `draft` / `arena`) | **`PHOTON C=8` (`tok/s` / `draft` / `arena` / `ckv`)** | **C=8 vs Baseline** |
|---|---:|---:|---:|---:|
| `1 × 4K` | `609.3` / `1.47ms` / `1.72G` | `590.8` / `1.53ms` / `1.63G` | `590.4` / `1.53ms` / `1.64G` / `0.012G` | `-3.1%` |
| `1 × 64K` | `435.0` / `1.73ms` / `1.95G` | `431.4` / `1.69ms` / `1.65G` | `432.3` / `1.73ms` / `1.67G` / `0.040G` | `-0.6%` |
| `1 × 131K` | `332.6` / `2.07ms` / `2.20G` | `303.7` / `1.72ms` / `1.67G` | `299.4` / `1.75ms` / `1.70G` / `0.073G` | `-10.0%` (`1.18×` faster draft) |
| `1 × 256K` | `309.4` / `2.65ms` / `2.63G` | `308.0` / `1.84ms` / `1.70G` | `303.3` / `1.90ms` / `1.76G` / `0.129G` | `-2.0%` (`1.40×` faster draft) |
| `8 × 4K` | `1585.3` / `2.70ms` / `2.74G` | `1446.6` / `2.86ms` / `2.04G` | `1455.6` / `2.89ms` / `2.10G` / `0.097G` | `-8.2%` |
| `8 × 64K` (fp8) | `866.9` / `4.64ms` / `4.54G` | `845.1` / `3.15ms` / `2.16G` | `854.0` / `3.31ms` / `2.33G` / `0.322G` | `-1.5%` (`1.40×` faster draft) |
| `8 × 131K` (fp8) | `758.3` / `7.24ms` / `6.61G` | `723.7` / `3.27ms` / `2.30G` | `732.2` / `3.51ms` / `2.59G` / `0.580G` | `-3.4%` (`2.06×` faster draft, `-4.02G` VRAM) |
| **`4 × 256K` (fp8)** | `555.4` / `6.14ms` / `5.86G` | `541.5` / `2.51ms` / `2.05G` | **`562.6` / `2.72ms` / `2.31G` / `0.516G`** | **`+1.3%` (`2.26×` faster draft, `-3.55G` VRAM)** |
| **`8 × 256K` (fp8)** | `527.5` / `12.33ms` / `10.22G` | `525.9` / `3.91ms` / `2.52G` | **`536.0` / `4.48ms` / `3.04G` / `1.031G`** | **`+1.6%` (`2.76×` faster draft, `-7.18G` VRAM)** |
| **`10 × 256K` (fp8)** | `570.2` / `15.52ms` / `12.40G` | `609.1` / `4.14ms` / `2.76G` | **`630.1` / `4.83ms` / `3.41G` / `1.289G`** | **`+10.5%` (`3.21×` faster draft, `-8.99G` VRAM)** |
| **`12 × 256K` (fp8)** | **OOM** (fails) | `536.8` / `4.44ms` / `3.00G` | **`546.1` / `5.52ms` / `3.78G` / `1.547G`** | **Unlocked vs OOM (`+1.7%` vs C=16)** |
| **`16 × 131K` (fp8)** | `885.2` / `15.46ms` / `11.69G` | `855.7` / `4.44ms` / `3.03G` | **`904.9` / `5.01ms` / `3.61G` / `1.160G`** | **`+2.2%` (`3.09×` faster draft, `-8.08G` VRAM)** |

- **Coarse KV at 504 target pages:** `0.254 GiB` at `C = 8` (`8.0×` E4M3 reduction vs `2.03 GiB` / `15.6×` vs `3.97 GiB` arena) and `0.129 GiB` at `C = 16` (`15.8×` E4M3 reduction).
