<h1 align="center">Inkling-2-Mini / NVIDIA CMP 170HX / inkling-cmp-engine</h1>

<p align="center">
  <sub>Hardware-adaptive pure-Rust + CUDA (<code>sm_80</code>) single-model inference engine for 1–8× CMP 170HX (40–96 GiB, 70–128+ SMs)</sub>
  <br><br>
  <img src="https://img.shields.io/badge/release-v1.4.0-2ea44f?style=for-the-badge" alt="v1.4.0" height="28" />
  <img src="https://img.shields.io/badge/engine-Rust%20%2B%20CUDA%20sm__80-1f6feb?style=for-the-badge" alt="Rust + CUDA sm_80" height="28" />
  <img src="https://img.shields.io/badge/model-Inkling--2--Mini-4b32c3?style=for-the-badge" alt="Inkling-2-Mini" height="28" />
  <img src="https://img.shields.io/badge/context-1%2C048%2C576%20tokens-181717?style=for-the-badge" alt="1,048,576 context" height="28" />
  <a href="https://github.com/shanedertrain/photon-forge"><img src="https://img.shields.io/badge/toolkit-photon--forge-D97706?style=for-the-badge" alt="photon-forge" height="28" /></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-000000?style=for-the-badge" alt="Apache-2.0" height="28" />
</p>

<img src=".github/banner.jpg" alt="inkling-cmp-engine: Pure-Rust + CUDA sm_80 Inference Engine for CMP 170HX" width="100%" />

Serve Thinking Machines Lab's **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** or drop-in **[`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked)** (looped MoE: 128 experts, top-8, native NVFP4/MXFP8 weights, GQA + SWA-1024 + 4 global layers, zero weight modification or re-quantization) on **NVIDIA CMP 170HX (GA100, `sm_80`, 40–96 GiB HBM2e, 70–128+ SMs)** through a pure-Rust OpenAI-compatible API: streaming tool calls, reasoning parsing, engine-native adaptive thinking & loop guard, prefix-checkpoint KV reuse, multi-prefill batching, up to **1,048,576-token** context (`SLOTS=16`), exact Leviathan speculative decoding (**DSpark**, **[`DFlash2 B=16 WiSE70-BF16`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16)**, **[`DFlash2-Global (s3_l13)`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-Global-L13)**, **Target-Anchored PHOTON `C=8`**) + lossless verbatim lookup drafts, and opt-in **`--kv-fp8`**. *(The engine does not enforce a power limit — benchmarks below show `140 W`, `180 W`, and stock `250 W`.)*

> [!TIP]
> **Latest Update: Opt-In 3-Branch NSA Paged-KV (`--nsa-paged-kv`, `8×–16×` HBM Compression, `8 × 1.00M` on 1 Card), Native `DFlash2 B=16`, `SLOTS=16`, `1.00M` Context & DUNNO Controls:**
> - **3-Branch NSA Paged-KV (`--nsa-paged-kv`, `v2.4`, `180 W`, frozen weights, zero sidecar):** Compresses **all 8/8 global visits (`g0..g7`)** by **`8×` (`C=8`, `4.0 MiB/page`) to `16×` (`C=16`, `2.0 MiB/page`)** in HBM with exact BF16 local window (`<1,024` bit-exact `5/5`), exact BF16 sink + Tensor-Core Dual-Set Quest + PCIe Gen4 ×16 zero-copy UVA host gather, and masked FP8 coarse fallback (`15` `nsa::` kernels, **`LOCAL:0` spills**, zero edits to stock kernels). Fits **`8 × 994K` (`7,948,751` distinct tokens, zero prefix sharing) on ONE 80 GiB CMP 170HX at `61.3 GiB` HBM** with **`8/8` (`100%`) concurrent needle recall**, **`99.99%`** cache hit, and **`212.3 tok/s`** aggregate `c=8` decode at `1M`! Passes every quality & invariance gate (`40/40` Leviathan `sdist` / `0` zero-prob, `12.50/10k` greedy spec parity, `31/31` `248K` Zig gate, `34/34` eval suite, `54/54` `Easy-54`, `9/12` `Suite 12`, `+53.5%` faster `1.00M` T1 decode, zero short-context regression). **Why it is opt-in (not default):** requires **`32 MiB/page` pinned NUMA host DRAM (`64–280 GiB/GPU`) + PCIe Gen3/4 ×16** (not for ×1 mining risers or low-RAM rigs) and trades **`-17%` to `-23%` cold prefill** vs Dense BF16 (`-40%` vs Target-PHOTON at `1M`) for `8×–16×` HBM residency — see [Choosing a KV mode](#choosing-a-kv-mode-tradeoffs--hardware-requirements).
> - **PHOTON-DSA v2 Selective Prefill & Eviction Pinning (`--nsa-dsa-prefill`, `--nsa-dsa-pin`, opt-in, `0` kernel spills):** Clean-room Rust + CUDA adaptation of MIT-licensed PHOTON-DSA v2 (`catonooka/nefon` v0.2.5 / `Strata#9651`) for `--nsa-paged-kv`:
>   - **`--nsa-dsa-prefill`:** Skips `O(n_far)` Quest scans + host gathers on off-task middle prefill tiles while keeping `< 8K` prompts (`3/3` SHA-256 bit-exact), front anchor, DSA-selected middle tiles, exact tail, and all decode full 3-branch exact. Lifts cold prefill **`+52.5%` @ `128K` (`9,206 tok/s`)**, **`2.19×` @ `480K` (`7,191 tok/s`, `1.95×` Dense BF16)**, and **`2.75×` @ `966K` (~1M: `5,710 tok/s`, TTFT `7m 39s -> 2m 49s`)** with `15/15` NIAH + `595K`/`966K` + `MT-64K` PASS.
>   - **`--nsa-dsa-pin`:** Pins up to `4` non-recycled exact host KV pages (`+128 MiB` O(1)/slot) inside Bounded AsymKV (`--nsa-gist-budget > 0`), rescuing verbatim needle recall past the active window from **`5/15` -> `15/15` (`100%`) NIAH**, **`MT-64K` FAIL -> PASS**, and **`240K` evicted FAIL -> PASS** (`0.84 GiB` O(1) host RAM @ `active=16`, or `0.28 GiB` total @ `active=0`) while boosting prefill **`+12–16%`** when paired with `--nsa-dsa-prefill`.
> - **Native `DFlash2 B=16` (`WiSE70-BF16`) + `SLOTS=16` (`180 W`, lossless BF16 KV):** Reaches **`560.9 / 343.9 / 245.7 tok/s`** at `c=1` (`122 SM`) and **`2,470.4 / 1,441.2 / 1,284.2 tok/s`** at `c=16` (`124 SM`; **`2,624.1` / `2,680.1` peak** with `s3_l13 B=8`; **`2,607.6` / `2,652.0` peak** on `Inkling-2-Mini-Derisked`) — **`+38%` to `+51%`** faster than TensorFold `FITQ v1.0.3` at `180 W` (and faster than FITQ at `250 W`!) with **`0 / 8,000`** greedy diffs and **`40/40` (`327,680` draws)** exact Leviathan `sdist` PASS.
> - **Native `1.00M` context (`100%` needle recall, `180 W`):** Supports `--max-model-len 1048576` with SWA-only speculation across both lossless BF16 KV (`80 GiB` `106 SM`: **`2,212.8 tok/s`** cold prefill at `916K`, **`1.26 s`** warm multi-turn TTFT = `330×` faster, `71.6 tok/s` warm decode; `524K` **`3,644.8 tok/s`** pf / `0.68 s` warm TTFT / `111.5 tok/s` dec) and `--kv-fp8` (`64 GiB`: `1×1M` at `1,923.5 tok/s` pf / `84.9 tok/s` warm dec; `80 GiB`: **`2×1.02M` concurrent** both PASS at `67 °C`).
> - **`Blackfrost-AI/Inkling-2-Mini-Derisked` drop-in support:** Zero-change NVFP4/MXFP8 swap (`0 / 8,000` greedy diffs with `WiSE70-BF16`, **`4.539 tok/round`** vs Stock's `4.473`), **`54/54` (`100%`)** `Easy-54` in `83 s` (`39.01 tasks/min`), and `2,607.6 tok/s` (`2,652.0` peak) at `c=16`.
> - **Engine-native DUNNO thinking controls (`--auto-think-landing`, `--loop-guard`, `reasoning_effort: "auto"`):** Clean-room Rust port inspired by [`lotar/dunno-engine`](https://github.com/lotar/dunno-engine) (`0055/0070/0078/0079/0081` & `loopCut`) with zero proxy hop: **`100%` KV prefix invariance** between `"auto"` and `"max"`, two-stage soft thinking landing (`warn1 -> warn2 -> close`), repeating-thought loop guard, adaptive multi-tier promotion driven by DFlash2 head acceptance EMA + uncertainty cues, and **`100%` clean pre-turn KV preservation** after forced intervention.
> - **Target-Anchored PHOTON `C=8` (`--drafter-arch photon`) & [`photon-forge`](https://github.com/shanedertrain/photon-forge):** Compresses drafter global KV `8×` (`2.03 -> 0.254 GiB` at 504 pages), lifts `10×256K` `+10.5%`, and unlocks `12×256K` (`546.1 tok/s`) where full-global OOMs (`0 / 9,600` greedy diffs).
> - **Opt-In Target-PHOTON KV Compression (`--target-photon`, BF16 & FP8, `180 W`):** `6.13 MiB` `TFINKPH1` sidecar compresses `3/8` global visits `8:1` past `1,024` tokens (`lossless` `0x2a`, bit-exact `<1024`, **`100%` on the entire `248K` needle/multi-needle/QA/tool gate in both BF16 and FP8**): cuts global KV `32.0 -> 21.5 MiB/page` BF16 (`1.49×`) / `10.75 MiB/page` FP8 (`2.98×`), accelerates `916K` (`1M`) prefill **`+33.5%`** BF16 (`2,955 tok/s`, `-104 s`) / **`+44.0%`** FP8 (`2,770 tok/s`, `-145 s`) and warm decode **`+29.2%`** (`92.5 tok/s` BF16) / **`+29.7%`** (`110.1 tok/s` FP8), and fits **`2×963K` (`1.93M` tok) lossless BF16**, **`8×237K` BF16**, **`3×868K` (`2.61M` tok) FP8 on `64 GiB`**, and **`16×237K` (`3.79M` tok) FP8 on `80 GiB`** on one card (`100%` needle recall; `Derisked` `Suite 12` **`10/12`**).

**Who wrote what.** This engine (`engine/rust/` + `engine/kernels/`) was built for batched multi-session `sm_80` serving, standing directly on ideas, kernels, protocols, benchmarks, and tooling from the open-source inference community: [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Inkling-2-Mini architecture, NVFP4/MXFP8 weights, DSpark drafter), **[Blackfrost-AI](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked)** (`Inkling-2-Mini-Derisked` drop-in NVFP4/MXFP8 checkpoint), [Inco AI](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (DFlash2 parallel drafter), **DeepSeek-AI** ([Native Sparse Attention / NSA, `arXiv:2502.11089`](https://arxiv.org/abs/2502.11089)) & **Tang et al.** ([Quest, `arXiv:2406.10774`](https://arxiv.org/abs/2406.10774), query-aware min/max chunk criticality inspiring our 3-branch NSA Paged-KV), **[`lotar`](https://github.com/lotar)** ([`dunno-engine`](https://github.com/lotar/dunno-engine) adaptive thinking / soft landing / loop guard / KV-invariance designs and [`inkling-2-mini-rtx`](https://github.com/lotar/inkling-2-mini-rtx) `Easy-54` & `CORE6` coding benchmarks), **Fujitsu Research** ([PHOTON, `arXiv:2512.20687`](https://arxiv.org/abs/2512.20687)), **[Morrowmake](https://github.com/Morrowmake)** (`fitq`, `Inkling-2-Mini-CMP-170HX-TensorFold`, `vllm-cmp170hx`), **Ash Hart (`ashhart`) & [TensorFold](https://github.com/ashhart/TensorFold)** contributors, **[Mia's AI Lab (`@MiaAI_lab`)](https://github.com/MiaAI-Lab)** (MiaAI-Lab decode/prefill benchmark protocol, setup UX, and recipe conventions), **[0xSero / Sybil Solutions](https://github.com/sybil-solutions/inference-optimisation-skill)** (`inference-optimisation-skill` ceiling-first hill-climbing methodology and qualification discipline), **Wortsman et al.** (`WiSE-FT`, `arXiv:2109.01903`), [satellitedown (`ingine` / `fngine` / `Cinference`)](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) & [Neroued (`NInfer`)](https://github.com/Neroued/ninfer), [alesha-pro (`maya-inkling-mini`)](https://github.com/alesha-pro/maya-inkling-mini), **[snailbrainx (`inkling-2-mini-sm80`)](https://github.com/snailbrainx/inkling-2-mini-sm80)** & the CMP 170HX unlock community (`amoghmunikote`, `kate-land`, `scrameta`, `it-still-boots`), and vLLM / Humming. Full list: [Credits](#credits) and [`NOTICE`](NOTICE).

- **Checkpoint:** `thinkingmachines/Inkling-2-Mini` @ `ed40e7da` or drop-in [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) (native NVFP4 layers 0–19, MXFP8 layers 20–23, `18.98 GB` on GPU; weights mounted read-only and never modified)
- **API:** OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`; model id `inkling-2-mini`; loopback ports `127.0.0.1:8400..8407`
- **Engine:** Pure-Rust host stack (`ink-server`, `ink-sched`, `ink-runtime`, `ink-kernels`, `ink-tools`) + embedded byte-reproducible CUDA `sm_80` kernel pack (`471` launchers including `20` `nsa::` kernels, `20` `tph::` kernels, and `B=16` DFlash2)
- **License:** [Apache License 2.0](LICENSE)

## Contents

- [Performance](#performance)
- [Hardware-adaptive recipe](#hardware-adaptive-recipe)
- [Lossless verification](#lossless-verification)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [`--kv-fp8` (opt-in)](#kv-fp8-opt-in)
- [`--draft-dflash2` (opt-in)](#draft-dflash2-opt-in)
- [`--drafter-arch photon` (Target-Anchored PHOTON)](#drafter-arch-photon-target-anchored-photon)
- [`--target-photon` (Frozen-Backbone Target KV Compression, opt-in)](#target-photon-frozen-backbone-target-kv-compression-opt-in)
- [`--nsa-paged-kv` (3-Branch NSA Paged-KV, opt-in)](#nsa-paged-kv-3-branch-nsa-paged-kv-opt-in)
  - [Bounded AsymKV Tier-2 Gist (`--nsa-gist-budget`, `--nsa-active-pages`, opt-in)](#bounded-asymkv-tier-2-gist---nsa-gist-budget---nsa-active-pages-opt-in)
  - [PHOTON-DSA v2 Selective Prefill & Eviction Pinning (`--nsa-dsa-prefill`, `--nsa-dsa-pin`, opt-in)](#photon-dsa-v2-selective-prefill--eviction-pinning---nsa-dsa-prefill---nsa-dsa-pin-opt-in)
  - [Choosing a KV mode (tradeoffs & hardware requirements)](#choosing-a-kv-mode-tradeoffs--hardware-requirements)
- [Engine-native thinking controls & loop guard](#engine-native-thinking-controls--loop-guard)
- [Ecosystem: `photon-forge` & companion `FITQ v1.0.3` stack](#ecosystem-photon-forge--companion-fitq-v103-stack)
- [Architecture & key optimizations](#architecture--key-optimizations)
- [Configuration](#configuration)
- [Building without Docker](#building-without-docker)
- [Repository layout](#repository-layout)
- [Credits](#credits)

## Performance

### 3-Branch NSA Paged-KV (`v2.4`, `8×–16×` HBM Compression, `8 × 1.00M` on 1 Card)

<img src="docs/diagrams/bench-nsa-paged-kv.png" alt="Inkling-2-Mini on 1x 80 GiB CMP 170HX (180 W): 3-Branch NSA Paged-KV v2.4 single-card 8x1M residency, 524K/1.00M decode speed, and full Gate 1-4 quality parity" width="100%" />

### Native `DFlash2 B=16`, `SLOTS=16`, `PHOTON C=8` & Companion `FITQ v1.0.3` (`180 W` vs `250 W`)

<img src="docs/diagrams/bench-speed-concurrency.png" alt="Inkling-2-Mini on 1x CMP 170HX (180 W vs 250 W): Native NVFP4 B=16 + SLOTS=16 vs FITQ v1.0.3 Decode Speed and Per-User Interactivity" width="100%" />

<img src="docs/diagrams/bench-v15-photon-fitq.png" alt="Inkling-2-Mini on 1x CMP 170HX (180 W): FITQ v1.0.3 decode progression, Easy-54 coding throughput, and Target-Anchored PHOTON C=8 long-context scaling" width="100%" />

Solo-chassis verified measurements on FF-unlocked NVIDIA CMP 170HX (`180 W`, air-cooled, `<= 78 °C` HBM):

| Configuration (`180 W`, 1× CMP 170HX, `T=0`, 400-tok cap) | `c=1` Struct / Code / Prose | `c=8` Struct / Code / Prose | `c=16` Struct / Code / Prose | `Easy-54` (`c=8`) |
|---|---:|---:|---:|---:|
| **`inkling-cmp-engine` + `WiSE70 B=16` (`122 SM 80G`, BF16 KV)** | **`560.9 / 343.9 / 245.7`** | `1,754.9 / 995.2 / 862.2` | `2,419.4 / 1,391.6 / 1,204.6` | **`53/54` (`77 s`, `41.5/m`)** |
| **`inkling-cmp-engine` + `WiSE70 B=16` (`124 SM 80G`, BF16 KV)** | `534.1 / 330.2 / 235.6` | `1,801.0 / 1,038.8 / 891.0` | `2,470.4 / 1,441.2 / 1,284.2` | — |
| **`inkling-cmp-engine` + `s3_l13 B=8` (`124 SM 80G`, BF16 KV)** | `459.4 / 307.8 / 232.2` | `1,779.6 / 1,035.9 / 903.0` | **`2,624.1`** (`2,680` pk) `/ 1,437.6 /` **`1,332.4`** | — |
| **`Inkling-2-Mini-Derisked` + `WiSE70 B=16` (`124 SM 80G`, BF16 KV)** | `523.7 / 345.6 / 225.1` | **`1,897.5`** `/ 957.2 / 862.4` | `2,607.6` (`2,652` pk) `/ 1,388.5 / 1,255.9` | **`54/54` (`83 s`, `39.0/m`)** |
| **`inkling-cmp-engine` + `WiSE70 B=16` (`128 SM 64G`, FP8 KV)** | `498.3 /` **`395.1`** `/ 220.9` | `1,684.9 / 957.8 / 853.5` | `2,432.6 /` **`1,444.1`** `/ 1,298.1` | — |
| *Companion TensorFold `FITQ v1.0.3` + `WiSE70` (`122 SM 80G`, `180 W`)* | *`421.7 / 296.6 / 256.1`* | *`1,337.2 / 753.3 / 800.1`* | *`1,785.1` (`1,875` pk) `/ 954.5 / 1,066.3`* | *`54/54` (`89.5 s`, `36.2/m`)* |
| *Companion TensorFold `FITQ v1.0.3` + `WiSE70` (`122 SM 80G`, `250 W`)* | *`445.3 / 320.7 / 292.4`* | *`1,505.6 / 806.9 / 790.6`* | *`1,830.2 / 1,090.1 / 1,140.3`* | — |

- **Native `PHOTON C=8` (`--drafter-arch photon`):** Cuts drafter global KV `8×` (`2.03 -> 0.254 GiB`), lifts `10×256K` **`+10.5%`** (`630.1` vs `570.2 tok/s`, `3.21×` faster draft), and unlocks **`12×256K`** (`546.1 tok/s`) where full-global OOMs (`0 / 9,600` greedy token diffs).
- **Companion `FITQ v1.0.3` stack ([`Morrowmake#4`](https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold/pull/4)):** Remains the go-to choice for `15.9 GB` checkpoints or `24–48 GiB` cards (`CORE6` `5/6`, `37/38` tests, `Easy-54` `54/54`).

### Decode scaling & 8-GPU heterogeneous fleet (`140 W` vs `180 W`)

Measured 2026-11-28 on an **8× FF-unlocked NVIDIA CMP 170HX cluster** (`6× 80 GiB` 10-FBP `106–124 SM` + `2× 64 GiB` 8-FBP `126–128 SM`, **`608 GiB` HBM2e**, **`940` live SMs**, PCIe Gen3 x16, ECC on) running **`v1.4.0`** (lossless BF16 KV + [`DFlash2-Global (s3_l13)`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-Global-L13) + `--lookup 8`, raw JSON in [`docs/benchmarks/2026-11-28-ff-unlock-adaptive.json`](docs/benchmarks/2026-11-28-ff-unlock-adaptive.json)), alongside prior 70-SM `140 W` baselines (`v1.0.0` DSpark and **vLLM Config B**).

<img src="docs/diagrams/bench-decode-scaling.png" alt="Inkling-2-Mini v1.4.0 decode scaling and 8-GPU heterogeneous fleet at 140 W vs 180 W" width="100%" />

| Workload (MiaAI-Lab `T=0`, 400-tok cap) | vLLM Config B (`70 SM`, `140 W`) | `v1.4.0` FF-Unlock (`140 W`) | `v1.4.0` FF-Unlock (`180 W`) | `180 W` vs Config B |
|---|---:|---:|---:|---:|
| **1 user (`n=1`)** · struct / code / prose (avg · peak) | `282 / 177 / 111` | `408 / 274 / 191` (`417` peak) | **`456 / 310 / 213`** (**`474`** peak) | **`1.62–1.93×`** |
| **8 users (`n=8`, 1 card)** · struct / code / prose (avg · peak) | `985 / 560 / 408` | `1,286 / 752 / 680` (`1,406` peak) | **`1,705 / 1,010 / 905`** (**`1,751`** peak) | **`1.73–2.22×`** |
| **64 streams (`8× n=8` cluster)** · struct / code / prose | `~7.88K / 4.48K / 3.26K` | `10,287 / 6,016 / 5,436` | **`13,638 / 8,076 / 7,242`** | **`1.73–2.22×`** |
| **Long-ctx `4×45K` spec-verify** (`rows=8`, GPU 7 `124 SM`) | — | `785 rows/s` (`40.8 ms`, `645 MHz`) | **`1,114 rows/s`** (`28.3 ms`, `930 MHz`) | **`+42.0%` vs `140 W`** |

- **Why `180 W` beats `140 W` on BOTH speed and energy efficiency (`tok/J`):** Unlocked `106–128 SM` / 10-FBP dies draw `~45–50 W` fixed static + HBM base power. At `140 W`, SMs are throttled to `615–645 MHz` below GA100's V/f knee; raising the cap by `+28.6%` to `180 W` lifts compute headroom by `~44%` (`855–930 MHz`), yielding **`+33–34%` decode** (`+3.1–4.4%` `tok/J`) and **`+40–44%` prefill** (`+8.5–11.6%` `tok/J`) at **`≤ 58 °C`**.
- **10-FBP (`80 GiB`) vs 8-FBP (`64 GiB`):** On bandwidth-bound `n=1`, all six `80 GiB` cards beat both `64 GiB` cards (`465` vs `428` avg at `180 W`). At `140 W` `n=8`, lower 8-FBP HBM power lets `128 SM / 64 GiB` lead (`1,406 tok/s`); once lifted to `180 W`, all six `80 GiB` cards pull ahead (`1,695–1,751` vs `1,637–1,685 tok/s`).

### Cold prefill scaling (`4K–1M`, `140–250 W`) & auto-sized KV capacity

<img src="docs/diagrams/bench-prefill-kv.png" alt="Cold prefill scaling 4K to 1M context at 140 to 250 W and hardware-adaptive auto-sized KV capacity across 40 to 96 GiB CMP 170HX cards" width="100%" />

- **Native NVFP4/MXFP8 cold prefill & `1.00M` context (`inkling-cmp-engine`, `180 W`, `0` prefix hits):**
  - `4K → 120K` (`124 SM / 80 GiB`, lossless BF16 KV, `chunk=8192`): **`11,827 → 7,657 tok/s`** (`0.35 s → 16.05 s` TTFT, **`2.06×–2.32×`** Config B); `64 GiB` `128 SM` FP8 KV hits **`11,289` (`4K`) / `9,866 tok/s` (`32K`)**.
  - **Native `524K → 1.02M` lossless BF16 KV (`106 SM / 80 GiB`, `180 W`, `100%` needle recall):** `524K` (`474K` tok) **`3,644.8 tok/s`** (`130.0 s`) -> warm `100%` cache hit TTFT **`0.676 s`** (`192×` faster) & **`111.5 tok/s`** 400-tok decode; `1.00M` (`916K–1.02M` tok) **`2,212.8 tok/s`** (`413.8 s`, `+25%` faster than FITQ `1M` BF16 on `122 SM`) -> warm `100%` cache hit TTFT **`1.255 s`** (`330×` faster) & **`71.6 tok/s`** decode (`68.3 GiB`, `64 °C`).
  - **Native `1.00M` & `2×1.02M` FP8 KV (`180 W`):** `64 GiB` `126 SM` fits `1×1.02M` (**`1,923.5 tok/s`** @ `916K`, warm TTFT **`1.425 s`**, **`84.9 tok/s`** warm decode, `46.6 GiB`); `80 GiB` `110 SM` fits **`2×1.02M` concurrent (`2.04M` total tokens)** with **100% needle recall on both streams** (`67 °C`).
- **Companion `FITQ v1.0.3` `4K → 1.00M` (`180 W` & `250 W` ref):** `80 GiB` `int8` KV runs **`8,590 → 2,476 (`524K`) → 1,432 (`1M`) tok/s`** at `180 W` (`10,984 / 10,501 / 2,957` at `250 W` and `170.6 tok/s` decode at `524K`).
- **Zero-config KV capacity (`PAGES=auto`):** On a mixed `6× 80 GiB + 2× 64 GiB` rig, `start.sh` automatically allocates **`1,408` pages** on every `80 GiB` card and **`960` pages** on every `64 GiB` card (`10,368` BF16 pages = **`10.62M` cached tokens**, `2.27–2.45 GiB` free headroom per card; **`19.07M` tokens** with `KV_FP8=1`). `PHOTON C=8` shrinks drafter global KV `8×` (`12×256K`).

<details>
<summary><b>70-SM `180 W` Apples-to-Apples Head-to-Head (`v1.3.0` vs <code>snailbrainx-sm80 v3</code>, Same Cards)</b></summary>

Measured on 70-SM `6D` (1,728 MHz HBM) and `67` (1,458 MHz HBM) CMP 170HX cards back-to-back against [`snailbrainx/inkling-2-mini-sm80 v3`](https://github.com/snailbrainx/inkling-2-mini-sm80) (`vLLM` + Humming + `CONV_TAIL=1`, `BATCH=12288`, `DSpark K=4`) at `180.00 W`:

| Axis | `v1.3.0` (`DSpark` out-of-the-box) | **`v1.3.0` (`DFlash2-Global s3_l13`)** | `snailbrainx-sm80 v3` (`vLLM`) |
|---|---|---|---|
| Max BF16 KV (64 GB, `8` slots) | **`1,039,360` tok** (`8K`) / `996,352` (`12K`) | **`1,019,904` tok** (`8K`) / `979,968` (`12K`) | `705,878` tok (`CONV_TAIL=1`) |
| Max `--kv-fp8` KV (64 GB) | — | **`1,831,936` tok** (`7.0×` @ `262K`) | N/A |
| Cold boot to `/health` | **`~15 s`** (`0` runtime JIT stalls) | **`~15 s`** (`0` runtime JIT stalls) | `172 s` (`4` runtime Triton/FlashInfer JIT stalls) |

With `DFlash2-Global (s3_l13)`, `v1.3.0` wins **`24/24` MiaAI-Lab throughput cells (`+6.3%` to `+40.7%`) AND `24/24` TTFT cells** across both `6D` and `67`:

| Cell (`T=0`, `400` tok/u) | **`v1.3.0 s3_l13` (`6D` / `67`)** | `v1.3.0 DSpark` (`6D` / `67`) | `sbx-v3` (`6D` / `67`) | `v1.3 s3_l13` Δ vs `sbx-v3` | TTFT `v1.3` vs `sbx-v3` (`6D`) |
|---|---:|---:|---:|---:|---:|
| **`1u` lists / code / prose** | **`396.0 / 250.0 / 214.7`** (`6D`) | `378.0 / 216.2 / 168.2` | `337.8 / 235.1 / 179.3` | **`+6.3%` to `+19.7%`** | **`56–62 ms`** vs `58–120 ms` |
| **`4u` lists / code / prose** | **`1,081.8 / 608.2 / 577.6`** (`6D`) | `925.6 / 470.5 / 411.4` | `768.9 / 479.1 / 445.5` | **`+26.9%` to `+40.7%`** | **`132–154 ms`** vs `180–268 ms` |
| **`8u` lists / code / prose** | **`1,559.5 / 852.9 / 835.7`** (`6D`) | `1,308.1 / 704.1 / 639.9` | `1,321.6 / 695.2 / 697.5` | **`+18.0%` to `+22.7%`** | **`169–203 ms`** vs `192–288 ms` |
| **`8K / 32K / 131K / 246K` pf (`6D`)** | **`8,905 / 8,242 / 6,163 / 4,723`** | `8,833 / 8,246 / 6,157 / 4,723` | `8,470 / 3,693* / 4,226* / 4,769` | **`0` JIT stalls** | `246K` dec **`135.5`** vs `132.6` |

`*` First-hit Triton/FlashInfer JIT stall in `sbx-v3` (`+4.9 s` at `32K`, `+10.0 s` at `131K`). Full table in [`docs/LEDGER.md`](docs/LEDGER.md).

</details>

<details>
<summary><b>70-SM Multi-Turn Agent Replay (M1, <code>~45K</code> median context, 343 requests) &amp; Stock <code>250 W</code> Reference</b></summary>

343 multi-turn agent requests (`118,056` output tokens, `~12.6M` prompt tokens, `~96%` prefix-cached, `0` errors) on `6D` (self-fed history) and `67` (recorded history) at `140 W` (`960` BF16 KV pages, `CHUNK=8192`, `262K` speculation, `--lookup 8`):

| Card / Workload | **140 W M1 `v1.3.0`** (`960` BF16 pg, TTFT p99) | **250 W M1** (`v1.0.0`, TTFT p99) | Config B @ 140 W | `v1.3` 140 W vs Config B |
|---|---:|---:|---:|---:|
| **`6D` card · `N=4, T=0`** (self-fed) | **`385.4 tok/s`** `s3_l13` (`2.95 s`) / `383.3` `DSpark` | `493.0 tok/s` (`2.15 s`) | `303.1 tok/s` (`6.61 s`) | **`+27.2%`** |
| **`6D` card · `N=8, T=1.0`** (self-fed) | **`386.3 tok/s`** `DSpark` (`4.73 s`) / **`384.7`** `s3_l13` (`4.26 s`) | `483.7 tok/s` (`5.60 s`) | `287.8 tok/s` | **`+34.2%`** |
| **`67` card · `N=4, T=0`** (recorded) | **`356.9 tok/s`** `s3_l13` (`2.19 s`) / `353.9` `DSpark` | `435.8 tok/s` (`2.70 s`) | `293.8 tok/s` (`4.98 s`) | **`+21.5%`** |
| **`67` card · `N=8, T=1.0`** (recorded) | **`368.8 tok/s`** `DSpark` (`3.82 s`) / `358.5` `s3_l13` (`4.55 s`) | `444.4 tok/s` (`5.34 s`) | `301.2 tok/s` | **`+22.4%`** |

Stock `250 W` (`v1.0.0` DSpark, 70 SM `6D` / `67`): `1u` struct **`435.1 / 393.4`**, `1u` code **`272.2 / 247.3`**, `8u` struct **`1,323.2 / 1,276.1 tok/s`**; cold prefill `4K` **`9,455`**, `32K` **`8,360`**, `120K` **`6,378 tok/s`**.

</details>

## Hardware-adaptive recipe

Unlocked CMP 170HX cards come out of silicon-lottery unlocks with heterogeneous SM counts (`70–128`) and HBM stacks (`40 / 48 / 64 / 80 / 96 GiB`). Three layers handle this automatically without manual per-card configuration:

1. **Dynamic SM scheduling in `ink-runtime` (always on):** Queries `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` at startup and scales 1D launch grids (`grid1_for`), SWA ring occupancy slots (`da_ring_slots`), global `decode_attn` split-KV workers (`pick_workers_warp_n`), and `RustDFlash2::global_splits_for` (`GLOBAL_ATTN_SPLITS=128`). Cuts `4×45K` decode attention latency by **`−14.0%`** on 124 SMs with **`0` differing bits**.
2. **Automatic `--kv-pages` sizing in [`start.sh`](start.sh) (`PAGES=auto`):** Probes each GPU's live VRAM (`memory.total`), ECC mode, drafter config, `CHUNK`, and `KV_FP8` flag to pick the largest multiple-of-16 page count preserving `~2.2 GiB` free headroom (`40 GiB -> 288`, `48 GiB -> 512`, `64 GiB -> 960`, `80 GiB -> 1,408`, `96 GiB -> 1,856` BF16 pages; `512..3,328` FP8; explicit `PAGES=N` overrides). Sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA ordinals match `nvidia-smi` indices on mixed-SM hosts.
3. **Hardware-keyed cuBLASLt pin cache (`AUTO_TUNE=auto|1|0`):** Stores per-profile pins at `build/cfg/gemm-cache/gemm-algos-sm<SM>-<VRAM>g-m<CHUNK>.json` under `flock` so identical sibling cards tune once and reuse across restarts. `ink-tune` now defaults to `--prefill-m 8192` and automatic G1 `64,4608,decode,32,2` split-K (`--no-default-split-k` opts out).

## Lossless verification

Every optimization in `v1.4.0` (`kpack 46748cf1c41d`, `393` launchers, `0` new register spills) passed the full lossless verification suite:

- **Kernel pack & SASS integrity (`E0`):** `385/390` unchanged kernels have **100% bit-identical SASS**; **`0` new register spills** across all kernels.
- **Batch, chunk & multi-prefill invariance (`ink-inv`):** **`0` differing bits** on both 70-SM and 128-SM CMP 170HX across BF16 `--max-chunk 8192` & `12288` and FP8 `--kv-fp8 --max-chunk 12288` (`0` GEMM fallbacks, `0` reply-reuse failures), including `multi_prefill_vs_single`, `resume_vs_cold`, and 16-row `verify_rows16_vs_decode`.
- **Config B full-envelope KL gate (`ink-gold` + `compare.py band`, 4,072 positions / 47 cases + 20 greedy):** **PASS** — mean KL **`0.00477`** (`se 0.00046 <= 0.00535`, tighter than Config B's own `all-chunk8k` `0.00489`), top-1 **`98.04%`** (`>= 97.53%`), max KL **`0.4234`** (`<= 2.1742`), greedy **`0/20` fail**.
- **Speculative path equivalence & exact Leviathan distribution (`ink-spec`, `--draft-ctx 262144 --lookup 8`):**
  - **Paged `DFlash2-Global (s3_l13)`:** greedy **`0/8,000` bad argmax** (`max_gap 0.0000`, **`4.020 tok/rd`**); sampled **`20/20` equal** (`8,000/8,000`, `flags_or=0`); `sdist` **`13/13` PASS** (`212,992` draws, **`0` zero-probability draws**); `246K` page-boundary rollback **PASS**.
  - **Pooled E4M3 `DSpark 262K`:** greedy **`0/8,000` bad argmax** (`max_gap 0.0000`, **`3.136 tok/rd`**); sampled **`20/20` equal** (`8,000/8,000`, `flags_or=0`, `2.973 tok/rd`); `sdist` **`5/5` PASS** (`81,920` draws, **`0` zero-probability draws**); `246K` page-boundary rollback **PASS**.
- **Host/scheduler suite:** clean build, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `cargo fmt --check`, and all unit/property/replay tests pass (including `ink-tune` default split-K and `ink-sched` multi-prefill + parked-KV tests).

## Requirements

- **GPU:** 1–8× NVIDIA CMP 170HX (`40–96 GiB` unlocked, `70–128+` SMs, `sm_80`, GA100; works on other `≥ 40 GiB` `sm_80` GPUs such as A100 40/80 GB as well) with a CUDA 13-capable NVIDIA driver.
- **Container runtime:** Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- **Disk & one-time prep:** ~25 GB free for `thinkingmachines/Inkling-2-Mini` (`model-00001-of-00001.safetensors` + `mtp.safetensors`) + ~150 MB for folded DSpark weights (`fold.bin`, `lowrank16.bin`). One-time weight folding requires Python with `torch` and `safetensors` (`pip install torch safetensors huggingface-hub`).

## Quick start

```bash
git clone https://github.com/shanedertrain/inkling-cmp-engine.git
cd inkling-cmp-engine
cp scripts/local.sh.example scripts/local.sh
```

Edit `scripts/local.sh` to set `GPUS` (e.g. `GPUS="0"` for one card or `GPUS="0 1 2 3 4 5 6 7"` for eight cards) and `MODEL_DIR` if you already downloaded `thinkingmachines/Inkling-2-Mini`. Then run:

```bash
./start.sh
```

The first run builds the CUDA + Rust Docker image (`Dockerfile`), downloads `thinkingmachines/Inkling-2-Mini` if missing, folds the DSpark drafter head (`scripts/fold-dspark.py`), compiles the `sm_80` kernel pack and `ink-server`/`ink-tools`, probes each GPU's SM count & VRAM to auto-size `--kv-pages`, tunes & caches hardware-keyed cuBLASLt pins once per unseen `(SM, VRAM, CHUNK)` profile, starts one replica per GPU on `127.0.0.1:8400..8407`, waits for `/health`, and runs a smoke completion. Later runs start in **~15 seconds** with zero runtime JIT stalls.

Test an endpoint:

```bash
curl -s http://127.0.0.1:8400/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

Manage replicas:

```bash
./status.sh                 # check health of all configured GPU replicas
./start.sh restart          # restart with updated scripts/local.sh or env flags
./stop.sh                   # stop all running replicas
```

## `--kv-fp8` (opt-in)

<img src="docs/diagrams/memory-budget.png" alt="CMP 170HX Memory and KV Modes: Default lossless BF16 KV vs Opt-In --kv-fp8" width="100%" />

`KV_FP8=1 ./start.sh restart` (or `KV_FP8=1` in `scripts/local.sh`, off by default) passes `--kv-fp8` to store the **8 global long-context attention layers' KV pool in 1-byte FP8 (`E4M3FN`)** while keeping the 40 sliding-window (SWA-1024) rings in BF16. Default BF16 mode is bit-identical and untouched when omitted.

- **Pros:**
  - **`~1.8×` KV cache capacity** across every VRAM tier (`64 GiB -> 1,728` / `1.77M`, `80 GiB -> 2,528` / `2.59M`, `96 GiB -> 3,328` / `3.41M` tokens/card — **`19.07M` tokens** across an 8-card `6× 80G + 2× 64G` cluster).
  - **Faster deep-context decode & FP8 FAR prefill:** `4×8 120K` decode drops **`−16.6%`**, `8×8 45K` `−6.0%`, and zero-spill `prefill_attn_fp8_far_kernel` lifts `131K / 246K` FP8 prefill **`+8.0%` to `+11.7%`**.
  - **Still batch/chunk-invariant:** `ink-inv --kv-fp8 --max-chunk 12288` passes with **`0` differing bits**.
- **Cons (labelled lossy switch):**
  - Increases 4,911-position mean KL (`0.0048 → 0.0262`, top-1 `97.45%`, `9/20` greedy shifts).
  - **When to use it:** for extreme KV-capacity-bound `262K` multi-session pools (`>1.4M` tokens/card on 80G or `>1M` on 64G).

## `--draft-dflash2` (opt-in)

Set `DFLASH2_DIR=/path/to/Inkling-2-Mini-DFlash2-Global-L13` in `scripts/local.sh` (or pass `--draft-dflash2 <dir>` to `ink-server`) to use our published hybrid global-attention **[`Inkling-2-Mini-DFlash2-Global-L13`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-Global-L13)** (`s3_l13`, Apache-2.0, 945 MB, lossless) or [Inco AI's `Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (5-layer parallel diffusion-style drafter, Tensor Core MMA SWA-2048 ring buffer, W8A16 head, 16-warp bilinear selector walk, exact Leviathan rejection sampling, and Ptok3 `conf` gating at `tau = 0.25`) instead of DSpark:

```bash
hf download cambash23/Inkling-2-Mini-DFlash2-Global-L13 --local-dir ./Inkling-2-Mini-DFlash2-Global-L13
DFLASH2_DIR="$PWD/Inkling-2-Mini-DFlash2-Global-L13" ./start.sh restart
```

- **Paged `262K` E4M3 global KV:** `RustDFlash2` shares the engine's `1,024`-token global page table lazily via `page_gen()` (`COS_SIN_POS = 262,208`), scaling its global split-KV worker grid dynamically with `sm_count` (`GLOBAL_ATTN_SPLITS=128`) and eliminating any `>102.4K` speculation cliff.
- **Target-tap extractor (`ink-taps`):** Included in `ink-tools` to extract native `[5, 23, 41, 48]` BF16 target features at `~6K tok/s` per GPU for distilling custom lossless drafters.

## `--drafter-arch photon` (Target-Anchored PHOTON)

Clean-room Rust + `sm_80` CUDA extension (`RustPhoton`, `--draft-dflash2 <photon_ckpt> --drafter-arch auto|photon`) to the 5-layer DFlash2 drafter that compresses the drafter's global KV cache by **`8×` (`C = 8`, default) or `16×` (`C = 16`)** while keeping target output **100% bit-exact lossless**. Training and distillation workflows live in our extracted companion toolkit **[`shanedertrain/photon-forge`](https://github.com/shanedertrain/photon-forge)**.

<img src="docs/diagrams/photon-drafter.png" alt="Target-Anchored PHOTON C=8 Drafter Architecture: target fc(taps) chunk pooling into 8x smaller FP8 coarse KV plus 64-token BF16 local tail and R=4 prefix converters" width="100%" />

- **How it works:** Layers `0, 2, 4` remain standard `SWA-2048` BF16 rings (`rope_theta = 10,000`). Layers `1, 3` replace token-level 262K global KV with a **Target-Anchored `1/C`-rate FP8 E4M3 `CoarseDraftKvPool`** (`ChunkPooler` pools every `C` verified target `fc(taps)` hidden states into one coarse latent `Z_g` so compression error never compounds over 262K tokens), paired with an L2-resident **`LocalChunkRingBuffer`** (`LOC_WIN = 64` BF16, holding the uncompressed previous chunk + active tail) and **`R = 4` `ContextConverter`** virtual prefix vectors expanded from `Z_{g-1}`, fused in one exact log2 online-softmax reduction (`9` clean-room `photon::*` kernels in [`engine/kernels/dflash2/photon_kernels.cuh`](engine/kernels/dflash2/photon_kernels.cuh), `0` register spills, CUDA-graphed per batch size).
- **Why PHOTON-only:** In our architecture ablation comparing PHOTON (`arXiv:2512.20687`) with Recurloop (`arXiv:2612.03907`) `T = 3, K = 2` looped 2-stream cores, PHOTON delivered dramatic KV-memory and draft-latency savings while Recurloop's extra layer passes added `~7 ms` of weight-read overhead per draft step and hurt end-to-end speculative `tok/s`. `main` ships the lean PHOTON-only fast path.
- **Measured on an 80 GiB CMP 170HX (`112 SMs`, `180 W`, `--lookup 0`, `--gate off`; full breakdown in [`docs/benchmarks/photon-c8-results.md`](docs/benchmarks/photon-c8-results.md)):**
  - **Lossless parity:** **`0 / 9,600`** greedy token diffs across 20 golden prompts (`8,000` tok) and 4K / 64K / 131K / 261K context depths (`largest_gap 0.0000`). The target model's KV cache is untouched.
  - **Drafter KV footprint:** At 504 target pages, coarse global KV shrinks from `2.03 GiB` (`3.97 GiB` arena) to **`0.254 GiB`** at `C = 8` (`0.129 GiB` at `C = 16`). At `8×–10×256K`, total drafter arena drops by **`7.18–8.99 GiB`**.
  - **High-concurrency long-context throughput (`PHOTON C = 8`, 3,200 steps vs full-global `s3_l13_sel_anc`):** **`+1.3%`** at `4×256K` (`562.6` vs `555.4 tok/s`), **`+1.6%`** at `8×256K` (`536.0` vs `527.5`, `2.76×` faster draft), **`+10.5%`** at `10×256K` (`630.1` vs `570.2`, `3.21×` faster draft), **`+2.2%`** at `16×131K` (`904.9` vs `885.2`, `3.09×` faster draft), and **unlocks `12×256K`** (`546.1 tok/s` in `3.78 GiB` drafter arena where full-global OOMs).

## `--target-photon` (Frozen-Backbone Target KV Compression, opt-in)

Opt-in native `sm_80` paged Target-PHOTON KV compression (`20` new `tph::*` kernels in [`engine/kernels/glue/target_photon_kernels.cuh`](engine/kernels/glue/target_photon_kernels.cuh), zero edits to stock kernels, zero arena overhead when omitted) that loads a distilled `6.13 MiB` `TFINKPH1` `MlpPooler` sidecar and compresses selected global attention visits `8:1` beyond the exact `1,024`-token local window (preserving `64` exact sink tokens) across both lossless **BF16** and **`--kv-fp8`** paged KV caches:

```bash
# Lossless profile (default: 0x2a, compresses 3/8 global visits g1, g3, g5 -> 1.49x BF16 / 2.98x FP8 capacity)
TARGET_PHOTON=/path/to/inkling2_mini_target_photon_c8.tpkv TARGET_PHOTON_PROFILE=lossless ./start.sh restart

# Or directly via ink-server / ink-spec / ink-inv:
ink-server ... --target-photon /path/to/inkling2_mini_target_photon_c8.tpkv --target-photon-profile lossless
```

- **Profiles:** `lossless` (`0x2a`: `3/8` visits `g1, g3, g5`, `21.5 MiB/page` BF16 / `10.75 MiB/page` FP8), `balanced` (`0x6c`: `4/8` visits `g2, g3, g5, g6`, `18.0` / `9.0 MiB/page`), `all8` (`0xff`), or `file` (header mask).
- **Verified parity, rollback & `248K` gate (`180 W`):**
  - **Bit-exact `< 1,024` tokens:** `5/5` short prompts (`content` + `reasoning`) are 100% bit-identical to baseline across `lossless`, `balanced`, and `all8` (as are all 15 `bench_speed` BF16 cells up to `c=16`). `ink-spec` greedy passes both BF16 (`12/8,000`, `8.75/10k <= 15`, `0/6,800` on all 17 short cases) and FP8 (`15/8,000`); `ink-inv` batch invariance is `0` differing bits with `0` reply-reuse failures; deep `>3,450`-token `Window::Saved` checkpoint restore passes on both BF16 and FP8.
  - **`248K` long-context gate (`short`, `tool_s`, `tool_32k`, `12×` 200K–248K single needles, `5×` 86.7K & `5×` 163.8K multi-needles, `3×` 64K code-QA):** Both `lossless` BF16 (`53.4 GiB`, `-11.7 GiB`) and `lossless` FP8 (`40.5 GiB`, `-24.6 GiB`) score **100% (`4/4`, `2/2`, `12/12`, `5/5`, `5/5`, `3/3`)**, matching Baseline BF16 (`65.1 GiB`).
  - **Coding quality (`lossless` BF16):** `Easy-54` `53/54` (matches Baseline Stock `53/54`); `Inkling-2-Mini-Derisked` `Suite 12` (`medium`) **`10/12`** (`5/6` agentic, beating Baseline Derisked `9/12` and matching Baseline Stock `10/12`; Stock `Suite 12` scored `6/12`).
- **Measured `524K` / `1.00M` speedups & single-card multi-million concurrency (`lossless` `0x2a`, `180 W`):**
  - **Same-card `1.00M` (`916K`) BF16 (GPU 6 `106 SM`):** Cold prefill **`+33.5%`** (`2,213 -> 2,955 tok/s`, `-103.9 s`), cold needle decode **`+22.1%`** (`114.9 -> 140.3 tok/s`), warm multi-turn decode **`+29.2%`** (`71.6 -> 92.5 tok/s`, `1.15 s` TTFT); `474K` prefill **`+26.8%`** (`4,622 tok/s`), warm decode **`+16.3%`** (`129.7 tok/s`).
  - **`64 GiB` `1.00M` (`916K`) FP8:** Cold prefill **`+44.0%`** (`1,924 -> 2,770 tok/s`, `-145.4 s`), warm multi-turn decode **`+29.7%`** (`84.9 -> 110.1 tok/s`, `1.14 s` TTFT).
  - **Single-card concurrent residency (`100%` needle recall, `≤ 68 °C`):** **`2×963K` (`1.93M` tok) lossless BF16** on `80 GiB` (`71.5 GiB`), **`8×237K` (`1.90M` tok) lossless BF16** on `80 GiB` (`72.2 GiB`, `~343 tok/s` agg warm decode), **`3×868K` (`2.61M` tok) lossless FP8** on `64 GiB` (`59.4 GiB`, `100.00%` KV hit, `131.5 tok/s` agg warm decode), and **`16×237K` (`3.79M` tok) lossless FP8** on `80 GiB` (`75.8 GiB`).

## `--nsa-paged-kv` (3-Branch NSA Paged-KV, opt-in)

Opt-in native `sm_80` **3-Branch NSA Paged-KV (`v2.4`)** (`15` zero-spill `nsa::*` kernels in [`engine/kernels/glue/nsa_paged_kernels.cuh`](engine/kernels/glue/nsa_paged_kernels.cuh), zero edits to stock kernels, zero sidecar or retraining) that compresses **all 8/8 global visits (`g0..g7`)** by **`8×` (`C=8`, `4.0 MiB/page`) or `16×` (`C=16`, `2.0 MiB/page`)** in GPU HBM while backing exact BF16 pages in NUMA-pinned `CU_MEMHOSTALLOC_DEVICEMAP` host DRAM for zero-copy PCIe Gen4 ×16 gather:

<img src="docs/diagrams/nsa-paged-kv.png" alt="3-Branch NSA Paged-KV v2.4 Architecture: Exact BF16 local window, exact BF16 sink + Tensor-Core Quest + PCIe 4.0 x16 UVA gather, masked FP8 coarse fallback, and Partitioned Dual-Set Speculative Verify" width="100%" />

```bash
# Default quality-first 8x HBM mode (C=8, K=120, 4.0 MiB/page):
NSA_PAGED_KV=1 NSA_CHUNK=8 NSA_TOPK=120 NSA_HOST_GIB=64 NSA_HBM_CACHE_MIB=512 ./start.sh restart

# Ultra-density 16x HBM mode (C=16, K=64, 2.0 MiB/page) or 8 x 1.00M single-card pool:
ink-server ... --slots 8 --max-running 8 --kv-pages 8200 --max-model-len 1048576 --draft-ctx 1048576 \
  --nsa-paged-kv --nsa-chunk 8 --nsa-topk 120 --nsa-host-gib 280 --nsa-hbm-cache-mib 512
```

- **How it works (`v2.4`, Partitioned Dual-Set Speculative Quest):**
  - **Branch A (Exact BF16 Local):** Persistent 2-page BF16 ring (`w_loc = 1,024`) via unmodified `tph::decode_local` / `tph::prefill_local<0>`. Below `1,024` tokens, Branches B and C exit immediately (**`5/5` bit-exact** to Dense BF16 with DFlash2 enabled).
  - **Branch B (Exact BF16 Sink + Sparse Gather):** Always retains exact BF16 sink `[0..64)`. Stage-1 Tensor-Core Quest scores all far chunks over FP8 `{k_mid, k_rad}` (`q·k_mid + |q|·k_rad == sum_d max(q_d kmin_d, q_d kmax_d)`) with per-`(row, query-head)` max normalization and deterministic 2-pass radix top-K, streaming missed `4 KiB` (`C=8`) / `8 KiB` (`C=16`) per-head chunks directly from NUMA-pinned host RAM into a race-free 4-way per-`(slot, head)` HBM hot-chunk cache.
  - **Branch C (Masked FP8 Coarse Fallback):** Attends to HBM FP8 `{k_mean, v_mean}` with `+log2(C)` weight over unselected far chunks, binary-search masking out selected IDs so zero chunks are double-counted.
  - **Partitioned Dual-Set Verify (`K_anc <= 128` + `K_supp <= 128`):** At `R == 1`, selects only anchor `row 0`'s top `K_anc` (`0` overhead). At `R = 2..16` verify, appends up to `128` disjoint supplementary far chunks for `rows 1..15` in dedicated tail partials excluded by `row 0` — keeping `row 0` bit-exact to `R == 1` (`40/40` Leviathan `sdist` PASS) while restoring full speculative coding quality (`Easy-54` `54/54`, `Suite 12` `9/12`).
- **Full Gate 1–4 comparison on 1× 80 GiB CMP 170HX (`180 W`, full report in [`docs/benchmarks/nsa-paged-kv-v24-results.md`](docs/benchmarks/nsa-paged-kv-v24-results.md)):**

| Metric (`180 W`, `Inkling-2-Mini-Derisked` + `WiSE70 B=16`) | Dense BF16 | Target-PHOTON `lossless` BF16 | Target-PHOTON `lossless` FP8 | **NSA Paged-KV `v2.4` (`C=8 K=120`)** |
|---|---:|---:|---:|---:|
| **Global KV HBM / page** | `32.0 MiB` (`1.0×`) | `21.5 MiB` (`1.49×`) | `10.75 MiB` (`2.98×`) | **`4.0 MiB` (`8.0×`; `C=16` = `2.0 MiB`, `16×`)** |
| **Verified Single-Card Residency (`80G`, `100%` recall)** | `1 × 1.02M` (`68.3 GiB`) | `2 × 963K` (`71.5 GiB`) | `16 × 237K` (`3.79M`, `75.8 GiB`) | **`8 × 994K` (`7.95M` distinct tok, `61.3 GiB`, `212.3 tok/s c=8`)** |
| **`ink-spec` Greedy (`8K` tok) / `sdist` (`40/40`)** | `0/8,000` / `40/40` | `8.75/10k` / — | `10.00/10k` / — | **`12.50/10k` (`C=8` & `C=16`) / `40/40` (`0` zero-prob)** |
| **`248K` Zig Gate / `4K–232K` Suite / DUNNO / `<1024`** | `31/31` / `34/34` / `5/5` / ref | `31/31` / — / `5/5` / `5/5` | `31/31` / — / — / FP8 | **`31/31` / `34/34` / `5/5` / `5/5` bit-exact** |
| **`Easy-54` (`c=8`) / `Suite 12 medium`** | `54/54` (`83 s`) / `9/12` | `53/54` (`114 s`) / `10/12` | — | **`54/54` (`101 s`) / `9/12` (`-13.5%` tokens)** |
| **`c=1` / `c=16` Struct (`180 W`)** | `523.7` / `2,607.6` | `549.9` / `2,363.3` | `532.2` / `2,360.7` | **`521.7` / `2,555.1`** (`slots=16`, `1M` max-len) |
| **Cold Prefill `4K` / `524K` / `1.00M` (`180 W`)** | **`10,693`** / `3,645` / `2,213` | `10,577` / **`4,622`** / **`2,955`** | `10,625` / — / `2,770` (`64G`) | `8,918 (-17%)` / `2,790 (-23%)` / `1,779 (-20%)` |
| **`1.00M` Decode T1 / T2 (`180 W`)** | `114.9` / `71.6 tok/s` | `140.3` / `92.5 tok/s` | `162.1` / **`110.1 tok/s`** | **`176.4` (`+53.5%`)** / `83.9 tok/s` (`+17.2%`) |

### Bounded AsymKV Tier-2 Gist (`--nsa-gist-budget`, `--nsa-active-pages`, opt-in)

Unbounded `--nsa-paged-kv` keeps every exact BF16 page in pinned host RAM (`32 MiB/page`) and every FP8 coarse page in HBM (`2–4 MiB/page`). When host RAM or multi-slot `1M+` HBM is tight, you can opt into **Bounded AsymKV Tier-2 Gist eviction** (`--nsa-gist-budget 64..=2048` step 64, `--nsa-active-pages P`; both `0` = disabled by default, zero arena bytes and zero runtime overhead when omitted):

```bash
# 32K exact active Quest/BF16 ring + 512 BF16 Tier-2 gists per (slot, visit, KV head):
NSA_PAGED_KV=1 NSA_CHUNK=16 NSA_TOPK=64 NSA_GIST_BUDGET=512 NSA_ACTIVE_PAGES=32 ./start.sh restart

# Or directly via ink-server:
ink-server ... --nsa-paged-kv --nsa-chunk 16 --nsa-topk 64 \
  --nsa-gist-budget 512 --nsa-active-pages 32
```

- **How it works (4-region partition, zero double-counting):** Keeps the exact BF16 local window (`W_LOC = 1,024`), exact BF16 sink (`[0..64)` on dedicated non-recycled host page `0`), and a ring-capped active window of `active_pages × 1,024` tokens (`Quest + exact BF16 gather + masked FP8 coarse`). As chunks age past the active window, `nsa::evict_to_gist_kernel` merges evicted chunks on-GPU into `<= gist_budget` BF16 centroids via mass-penalized global nearest-key cosine merging (`asymkv_global`, `alpha = 0.35`), attending with exact per-centroid `+log2(m_i)` bias in log2 softmax space (`nsa::decode_gist_kernel*` / `nsa::prefill_gist_kernel`). Physical host RAM and coarse HBM stay strictly O(1) bounded regardless of session length (for `16 × 1M` with `P=64, B=512`: `~35 GiB` host RAM vs `512 GiB`, and `>25 GiB` less GPU HBM).
- **Honest quality tradeoff (lossy past the active window without `--nsa-dsa-pin`):** Centroid merging alone preserves general topic coherence and avoids sliding-window collapse, **but it is lossy for exact verbatim recall** (arbitrary IDs, 7-digit codes, exact quotes) once tokens age past `active_pages × 1,024` tokens into merged centroids. Stay on unbounded `--nsa-paged-kv` (`--nsa-gist-budget 0`) whenever host RAM allows, or add **`--nsa-dsa-pin`** (`+128 MiB` O(1) host RAM per slot, below) to pin query-relevant exact pages out of gist eviction and restore `100%` needle and multi-turn recall in O(1) memory.
- **Measured on 1× 64 GiB CMP 170HX (`Inkling-2-Mini-Derisked` + `DFlash2`, `--slots 2 --kv-pages 260 --max-model-len 131072 --nsa-chunk 16 --nsa-topk 64`, CUDA graphs on, `0` errors):**

| Arm (`P` active pages, `B` gists) | Host Pool (`pages`) | HBM Coarse + Gist | 8K Greedy Parity | NIAH 16K | NIAH 32K | NIAH 64K | Prefill 16K / 64K / 120K (tok/s) | Decode 16K / 64K / 120K (tok/s) |
|---|---:|---:|:---:|:---:|:---:|:---:|---:|---:|
| **`unbounded_v2`** (`0`, `0`) | `8.12 GiB` (`260`) | `0.59 GiB + 0` | ref | **3/3** | **5/5** | **5/5** | **4,680 / 4,348 / 4,040** | 142.1 / 146.0 / 140.6 |
| **`bounded_p32_b512`** (`32`, `512`) | **`2.44 GiB` (`78`, 3.3×)** | **`0.31 GiB + 38.8 MiB`** | **EXACT** | **3/3** | **5/5** | 3/5 `[F,F,T,T,T]` | 4,181 / 3,546 / 3,265 | 144.3 / **175.6** / **152.7** |
| **`bounded_p16_b512`** (`16`, `512`) | **`1.44 GiB` (`46`, 5.6×)** | **`0.25 GiB + 38.8 MiB`** | **EXACT** | **3/3** | 3/5 `[F,F,T,T,T]` | 1/5 `[F,F,F,F,T]` | 4,109 / 3,493 / 3,344 | 143.8 / **156.7** / 133.6 |
| **`pure_asymkv_b512`** (`0`, `512`) | **`0.31 GiB` (`10`, 26×)** | **`0.19 GiB + 38.8 MiB`** | n/a | 0/3 | 0/5 | 0/5 | 4,038 / 3,742 / 3,607 | 115.4 / 124.8 / 119.7 |

### PHOTON-DSA v2 Selective Prefill & Eviction Pinning (`--nsa-dsa-prefill`, `--nsa-dsa-pin`, opt-in)

Clean-room Rust + `sm_80` CUDA adaptation of MIT-licensed **PHOTON-DSA v2** ([`catonooka/nefon` v0.2.5](https://github.com/catonooka/nefon) / [`Niko1221/Strata#9651`](https://github.com/Niko1221/Strata/pull/9651)) in [`engine/rust/crates/ink-backend/src/photon_dsa.rs`](engine/rust/crates/ink-backend/src/photon_dsa.rs) and [`engine/kernels/glue/nsa_paged_kernels.cuh`](engine/kernels/glue/nsa_paged_kernels.cuh) (`0` stack / `0` local spills on all 3 touched kernels, zero edits to the other 7 NSA attention/gist kernels, zero overhead when disabled):

```bash
# Unbounded NSA + 2.19x-2.75x faster 480K-1M cold prefill:
ink-server ... --nsa-paged-kv --nsa-chunk 8 --nsa-topk 120 --nsa-dsa-prefill

# Recommended O(1) Bounded AsymKV + 100% verbatim recall + +12-16% prefill (0.84 GiB host/slot):
ink-server ... --nsa-paged-kv --nsa-chunk 16 --nsa-topk 64 \
  --nsa-gist-budget 512 --nsa-active-pages 16 --nsa-dsa-pin --nsa-dsa-prefill
```

- **1. Selective Exact-Tile Prefill (`--nsa-dsa-prefill` / `INK_NSA_DSA_PREFILL=1`):** Scores middle prefill tiles against the trailing user query using Inkling's native turn delimiters (`200_000 = <|message_user|>`). Off-task compressed middle tiles take a 6-line `sink_only` fast path in `nsa::prefill_quest_topk_kernel` (skipping `O(n_far)` Quest scans + host-RAM gathers while retaining exact BF16 sink `[0..64)`, exact BF16 local window, FP8 coarse fallback, and 100% exact BF16 host spill for decode). Prompts `< 8,192` fresh tokens (`3/3` bit-exact SHA-256 parity), front anchor (`--nsa-dsa-front-exact 4096`), DSA-selected middle tiles (`--nsa-dsa-budget 48`), exact tail (`--nsa-dsa-min-tail 4096`), and all decode stay full 3-branch exact.
  - **Verified cold prefill (`1× 80 GiB` CMP 170HX `124 SM`, `180 W`, `Inkling-2-Mini-Derisked`, `C=8 K=120`; `15/15` `32K–128K` NIAH, `595K` NIAH, `966K` NIAH, and `MT-64K` 20-turn PASS):**

| Context | Dense BF16 | Stock NSA (`C=8 K=120`) | **NSA + `--nsa-dsa-prefill`** | Speedup vs NSA / Dense |
|---:|---:|---:|---:|---|
| `16K` | `10,180 tok/s` | `9,169 tok/s` | **`9,487 tok/s`** | `+3.5%` / `-6.8%` |
| `32K` | `9,683 tok/s` | `8,368 tok/s` | **`9,788 tok/s`** | `+17.0%` / `+1.1%` |
| `64K` | `8,726 tok/s` | `7,293 tok/s` | **`9,666 tok/s`** | `+32.5%` / `+10.8%` |
| `128K` | `7,170 tok/s` | `6,038 tok/s` | **`9,206 tok/s`** | `+52.5%` / `+28.4%` |
| `240K` | `5,477 tok/s` | `4,731 tok/s` | **`8,436 tok/s`** | `+78.3%` / `+54.0%` |
| `480K` | `3,688 tok/s` (`130.2 s`) | `3,287 tok/s` (`146.1 s`) | **`7,191 tok/s` (`66.8 s`)** | **`2.19×` / `1.95×`** |
| **`966K` (~1M)** | OOM | `2,080 tok/s` (`7m 39s`) | **`5,710 tok/s` (`2m 49s`)** | **`2.75×` (`-4m 50s` TTFT)** |

- **2. Exact-Page Eviction Pinning (`--nsa-dsa-pin` / `--nsa-dsa-pin-pages 0..=4`, `INK_NSA_DSA_PIN=1`):** Reserves up to `4` non-recycled exact host KV pages (`pages[1..=pin_pages]`, `+128 MiB` O(1) per slot, disjoint from sink `page 0` and evicting ring `pages[1+pin_pages..]`) using submodular multi-needle PHOTON-DSA v2 scoring (`gamma = 0.25`, 64-tok chunk halo across `C=8`/`C=16`, lazy H2D upload with zero H2D on decode/graph replay). `nsa::evict_to_gist_kernel` skips pinned chunk IDs (masking unused trailing gist slots with `glog2 = -INF`) while `prefill_quest_topk_kernel` and `quest_select_decode_kernel` retain pinned exact chunks in Quest top-K.
  - **Verified 4-arm Bounded AsymKV A/B (`1× 80 GiB` CMP 170HX, `Inkling-2-Mini-Derisked`, `C=16 K=64 B=512`):**

| Arm | O(1) Host RAM / Slot | `32K–128K` NIAH | `MT-64K` (`50.4K` tok) | `240K` Evicted (`p=232.9K`) | Prefill (`32K -> 240K`) | Decode (`32K–128K`) |
|---|---:|---:|---|---|---:|---:|
| **Stock Bounded AsymKV** (`active=16`) | `0.72 GiB` (`23 pg`) | `5/15` (`33%`) | **FAIL** (`<PORT>`, `<TOKEN>`) | **FAIL** (`42.82 s`) | `7,565 -> 5,440 tok/s` | `226–234 tok/s` |
| **+ `--nsa-dsa-pin`** (`active=16, pin=4`) | `0.84 GiB` (`27 pg`) | **`15/15` (`100%`)** | **PASS** (`49281`, `ZETA-9418-Q`) | **PASS** (`42.65 s`) | `7,525 -> 5,462 tok/s` | `265–273 tok/s` |
| **+ `--nsa-dsa-pin --nsa-dsa-prefill`** (`active=16`) | `0.84 GiB` (`27 pg`) | **`15/15` (`100%`)** | **PASS** (`49281`, `ZETA-9418-Q`) | **PASS** (**`36.97 s`**) | **`8,461 -> 6,301` (`+12–16%`)** | **`263–276 tok/s`** |
| **Ultra-O(1): `active=0` + both flags** | **`0.28 GiB` (`9 pg`)** | **`15/15` (`100%`)** | **PASS** (`49281`, `ZETA-9418-Q`) | **PASS** (`37.54 s`) | `6,820 -> 6,205 tok/s` | `169–178 tok/s` |

### Choosing a KV mode (tradeoffs & hardware requirements)

Why Dense BF16 remains the default and all KV modes exist: each mode optimizes a different hardware bottleneck (HBM vs host RAM vs PCIe link width vs cold prefill speed):

| KV Mode | HBM / Page | Host RAM Required | PCIe Requirement | Best At | Main Tradeoff |
|---|---:|---:|---|---|---|
| **Dense BF16 (default)** | `32.0 MiB` (`1.0×`) | **`0`** | **Any (PCIe ×1 riser-safe)** | Fastest short/medium cold prefill (`10.7–11.8K tok/s`), strictly lossless past `1,024` tokens (`0/8,000` diffs), reference oracle | Maxes out at `~1.0–1.4M` tokens on `80 GiB` |
| **`--kv-fp8`** | `16.0 MiB` (`2.0×`) | **`0`** | **Any (PCIe ×1 riser-safe)** | Zero-RAM `2×` HBM boost (`1×1M` on `64 GiB`, `2×1M` on `80 GiB`), faster `131K–246K` FP8 prefill | Lossy FP8 quantization at all lengths (including `<1,024`) |
| **`--target-photon` (`lossless`)** | `21.5` BF16 / `10.75 MiB` FP8 | **`0`** | **Any (PCIe ×1 riser-safe)** | **Fastest `524K`/`1.00M` cold prefill (`4,622` / `2,955 tok/s`, `+66%` vs NSA)** and warm `1M` T2 (`92.5` / `110.1 tok/s`) with `0` host RAM | Needs a `6.13 MiB` checkpoint-specific `.tpkv` sidecar; only `1.49×` BF16 / `2.98×` FP8 |
| **`--nsa-paged-kv` (`v2.4`) + `--nsa-dsa-prefill`** | **`4.0 MiB` (`C=8`, `8×`) / `2.0 MiB` (`C=16`, `16×`)** | **`32 MiB/page`** (`64–280 GiB/GPU`) | **PCIe Gen3/4 ×16** (NUMA-pinned; **not for ×1 risers**) | **`8×–16×` HBM residency (`8×1M` = `7.95M` tokens on 1× `80 GiB`)**, fastest `128K–1M` cold prefill (**`7,191 tok/s` @ `480K`**, **`5,710 tok/s` @ `966K` = `2.75×` Stock NSA**), fastest `1M` T1 decode (`176.4 tok/s`), `5/5` bit-exact `<1,024`, full coding/needle parity | Requires substantial pinned host RAM + PCIe ×16; Stock NSA without `--nsa-dsa-prefill` is `-17%` to `-23%` cold prefill vs Dense; bounded `12.5/10k` greedy spec variance past `1,024` |
| **`--nsa-paged-kv` + `--nsa-gist-budget B --nsa-active-pages P --nsa-dsa-pin`** | **O(1) bounded** (`active_pages` ring + `~19.4 MiB/slot` @ `B=512`) | **O(1) bounded** (`(P + 7 + pin) × 32 MiB/slot`, e.g. `0.84 GiB` @ `P=16`) | **PCIe Gen3/4 ×16** | Hard O(1) host-RAM & HBM cap for RAM-constrained hosts / `16×1M` workloads; **`100%` NIAH (`15/15`), `MT-64K`, and `240K` evicted recall** via `--nsa-dsa-pin` (+`+12–16%` prefill with `--nsa-dsa-prefill`) and fast `263–276 tok/s` decode | Without `--nsa-dsa-pin`, merged centroids blur exact IDs/needles past `P × 1,024` tokens; pins are query-selected at admission (up to 4 pages / 48 chunks per slot) |

*Note: `--nsa-paged-kv` and `--target-photon` are mutually exclusive. Pin host memory to the GPU's local NUMA node (`--cpuset-mems=<node>` in Docker) for peak PCIe Gen4 ×16 zero-copy UVA bandwidth. On low-RAM servers or PCIe ×1 mining-riser rigs, stay on Dense BF16, `--kv-fp8`, or `--target-photon`.*

## Engine-native thinking controls & loop guard

Clean-room Rust implementation inside `ink-backend`, `ink-sched`, `ink-runtime`, and `ink-api` inspired by [`lotar/dunno-engine`](https://github.com/lotar/dunno-engine) (`0055/0070/0078/0079/0081` & `loopCut`) — zero proxy hop and zero measurable overhead on normal turns (`0` bit change on non-looping outputs):

- **Two-stage soft thinking landing (`--auto-think-landing` / `INK_AUTO_THINK_LANDING=1` or per-request `thinking_budget`):** Injects a brief self-check at `60%` of the thinking budget (`--think-warn-pct`), a final wrap-up cue at `85%` (`--think-warn2-pct`), and closes `<|content_thinking|>` cleanly at `100%` so `max_tokens` headroom (`--auto-answer-reserve`, default `4096`, capped at `max_tokens / 4`) is always preserved for the final answer or tool call — without clamping the answer phase once thinking closes.
- **KV-prefix-invariant `reasoning_effort: "auto"` (`--adaptive-effort` or per-request `reasoning_effort: "auto"`):** Renders `"auto"` with the exact same `0.99` (`max`) chat template as `"max"` (`100%` KV cache hit across mixed `"auto"`/`"max"` turns), starts at a short thinking tier (`1024` tokens by default), and promotes mid-stream (`1024 -> 4096 -> ceiling`) whenever pure DFlash2 head acceptance EMA (normalized to a 7-draft scale so `B=8` and `B=16` behave identically, excluding verbatim lookup rounds) drops below `--adaptive-conf-thr` (`0.38`) or uncertainty-cue density hits `--adaptive-cue-thr` (`2`).
- **Thinking loop guard (`--loop-guard` / `INK_LOOP_GUARD=1`):** Detects both short (`1..=8`-token, `>= 4` repeats) and medium (`9..=128`-token, `>= 3` repeats) degenerate token cycles inside `<|content_thinking|>` and forces a clean close straight into the final answer.
- **Clean pre-turn KV preservation (`0081`):** Forced note injections never write a new prefix checkpoint into the KV cache, so the next turn reuses `100%` of the clean pre-turn prompt KV (`2,866 / 2,866` cached tokens verified live) without polluting conversation state with internal budget/loop nudges.
- **Live coding-suite verification (`Suite 12`, `180 W`, BF16 KV, `WiSE70 B=16`, `--auto-think-landing --loop-guard`):**
  - `reasoning_effort: "auto"` outperforms `xhigh` on both Stock (`8/12`, `51/56` tests vs `7/12`, `44/52`, `-8.9%` wall) and `Inkling-2-Mini-Derisked` (`8/12`, `5/6` agentic, `48/56` vs `6/12`, `3/6` agentic, `42/56`, `-20.6%` wall / `-19.8%` tokens).
  - For single-shot + agentic coding suites on Inkling-2-Mini, `medium` (`0.50`) remains the highest-accuracy operating point (`10/12` `53/57` in `1,118 s` Stock; `9/12` `52/57` in **`865 s`** Derisked, `-22.6%` faster with `-12.3%` fewer tokens), and `--auto-think-landing --loop-guard` adds zero output drift (`reas_chars` bit-identical) and `< 1.5%` variance at `c=16` (`2,458 / 1,404 / 1,262 tok/s`).

## Ecosystem: `photon-forge` & companion `FITQ v1.0.3` stack

<img src="docs/diagrams/ecosystem-map.png" alt="Inkling-2-Mini CMP 170HX Ecosystem: photon-forge distillation toolkit feeding inkling-cmp-engine (native NVFP4/MXFP8 + PHOTON C=8) and TensorFold + FITQ v1.0.3 (1M context + WiSE70-BF16 B=16)" width="100%" />

This project now spans three open-source repositories and published Apache-2.0 checkpoints so operators can pick the right serving trade-off for their workload:

- **[`shanedertrain/inkling-cmp-engine`](https://github.com/shanedertrain/inkling-cmp-engine) (this repo):** Native `NVFP4`/`MXFP8` weights (Stock or drop-in `Inkling-2-Mini-Derisked`), lossless `BF16` KV (or opt-in `--kv-fp8`), `SLOTS=16` + `DFlash2 B=16` (`2,470–2,624 tok/s` @ `180 W`, `Easy-54` `54/54` Derisked / `41.5 tasks/min` Stock), native `1.00M` BF16 / `2×1.02M` FP8 context, Target-Anchored `PHOTON C=8` (`12×256K`), and built-in DUNNO thinking controls + loop guard.
- **[`shanedertrain/photon-forge`](https://github.com/shanedertrain/photon-forge):** Extracted PyTorch toolkit for lossless `DFlash2` `B=16` / `PHOTON` drafter distillation + `WiSE-FT` weight-space blending (`photon-forge wise-blend`), plus causal hierarchical Core retrofit research (including our honest Track B `Easy-54` / `CORE6` findings).
- **Companion `FITQ v1.0.3` + `WiSE70-BF16` TensorFold stack:** Uses [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) `v1.0.3` self-calibration (`15.907 GB`, `4.70 bpw`) and [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`1M` `int8` KV context on 1 card, `16x128K` `1,785` avg / `1,875` peak `tok/s` at `180 W`, `Easy-54` `54/54` in `89.5 s`):
  - Target weights: [`cambash23/Inkling-2-Mini-FITQ-4.70bpw-v103-selfcalib`](https://huggingface.co/cambash23/Inkling-2-Mini-FITQ-4.70bpw-v103-selfcalib)
  - `B=16` `WiSE-FT` drafter: [`cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16)
  - Serving PR & upstream fixes: [`Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold#4`](https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold/pull/4), [`ashhart/TensorFold#7633`](https://github.com/ashhart/TensorFold/pull/7633), [`ashhart/TensorFold#7634`](https://github.com/ashhart/TensorFold/pull/7634), [`ashhart/TensorFold#7643`](https://github.com/ashhart/TensorFold/pull/7643)

## Architecture & key optimizations

<img src="docs/diagrams/architecture.png" alt="inkling-cmp-engine Architecture: Pure-Rust front end, prefix-aware scheduler, and CUDA sm_80 runtime with DSpark and verbatim lookup speculative decoding" width="100%" />

<img src="docs/diagrams/spec-decode-step.png" alt="Single Speculative Decode Round: Active Batch to DSpark + Verbatim Lookup Proposal, 1..16-row Target Verify, and 128-bit Exact Leviathan Acceptance" width="100%" />

- **Hardware-adaptive SM scheduling & VRAM auto-sizing (`v1.4.0`):** Runtime `sm_count` scaling across `Dev::grid1_for`, SWA ring occupancy, global decode split-KV, and `RustDFlash2` global splits (`−14.0%` on `4×45K` decode attention at 124 SMs); automatic `--kv-pages` probing across `40–96 GiB` cards; hardware-keyed cuBLASLt pin cache with safe `ink-tune` defaults (`--prefill-m 8192` + G1 `split-k=32`).
- **VRAM diet & `CHUNK=8K/12K` unlock (`v1.3.0`):** Compact `convx` commit-tail buffer (`78 MiB` fixed vs `2.64–10.23 GiB`), decoupled 2-page persistent SWA rings + shared per-visit scratch (`pglue::swa_ring_copy_kernel`, `-2.50` to `-13.75 GiB`), tightened `WEIGHTS_BYTES_ESTIMATE` (`19.05 GB`), exact `ArenaPlan::used()` sizing, and 4 lifetime-disjoint scratch overlays.
- **Multi-prefill batching & fused decode QKV post-op (`v1.3.0`):** `ink-sched` packs multiple prefill segments per step (guarded by a free-page check that never evicts parked prefix-cache sessions), cutting `8u` TTFT **`−45%` to `−51%`**, while `fused_qkv_dec` eliminates `48` `proj_split` kernel launches per decode step (`0` diff bits).
- **Full `262K` paged/pooled drafter KV (`v1.3.0`):** `RustDFlash2` (`1,024`-tok paged E4M3 global KV) and `RustDrafter` / DSpark (pooled E4M3 global L1 + fixed `4K` SWA rings for L0/L2) share `Engine::slots` page tables lazily via `page_gen()`.
- **Zero-spill pure-FAR global prefill attention & retuned Mixed GEMM pins (`v1.3.0`):** Dedicated `prefill_attn_far_kernel` / `prefill_attn_fp8_far_kernel` (`0` spills, `2 CTAs/SM`) + retuned Mixed cuBLASLt pins.
- **Dedicated decode MoE + 1-byte `NVFP4_N1S1` scales:** `pmoe::moe_gemm_dec<FMT, MODE, 5, 4>` (`BN_DEC=16`, `ldmatrix.x2` for `NT=1`, 5 stages, `0` spills) + 1-byte native E4M3 scales save **`1.27 GB` VRAM** and cut decode MoE `−18%` without altering weights.
- **Single-pass 1..16-row decode attention + lossless verbatim lookup drafts (`MAX_CHAIN=32`):** `decode_attn_kernel16<KV>` + 6-warp SWA ring kernel + Ptok3-gated longest-back n-gram lookup (`--lookup 8 --lookup-min 8`), with `PGLUE_ROWS=128` + `MT=8` decode router/gate kernels.
- **In-kernel Tensor Core prefill relative bias + virtual messages:** Eliminates `10.3 GB/chunk` `relk` HBM traffic in `prefill_attn` and `~87 GB/32K` of `msgs` HBM traffic via `vmsg_weights_kernel` (`7.50×`), plus fused multi-query AttnRes and `__match_any_sync` `moe_build`.
- **Zero-stall spec round & prefix-preserving scheduler:** Cached `CUgraphExec` kernel-node retargeting, coalesced 1-sync `verify_widths_and_drafts`, exact 128-bit Leviathan rejection/residual sampling, and exact resume + slot rollback checkpoints.

## Configuration

Key `ink-server` flags (and `scripts/local.sh` / environment overrides):

| Flag / Env | Default (`v1.4.0`) | Purpose |
|---|---|---|
| `--slots` / `SLOTS` | `8` (up to `16`) | Active + parked KV/ring slots (`acquire_slot` protects freshly-parked long prefixes; supports `SLOTS=16`) |
| `--kv-pages` / `PAGES` | `auto` | Probes each GPU's VRAM & ECC (`40G->288`, `48G->512`, `64G->960`, `80G->1408`, `96G->1856` BF16; `512..3328` FP8); integer overrides |
| `AUTO_TUNE` / `GEMM_ALGOS` | `auto` | Hardware-keyed cuBLASLt cache (`gemm-cache/gemm-algos-sm<SM>-<VRAM>g-m<CHUNK>.json`); `0` skips auto-tune; path overrides |
| `--max-model-len` | `262144` (up to `1048576`) | Max session context (`1.00M` native BF16 on `80 GiB`, `1.00M` FP8 on `64 GiB`, `2×1.02M` FP8 on `80 GiB`) |
| `--prefill-chunk` / `CHUNK` | `8192` (`12288` peak prefill) | Max prefill chunk rows per step (`start.sh` default `8192`) |
| `--max-running` / `MAX_RUNNING` | `8` (up to `16`) | Max concurrent active sessions per card |
| `--target-photon` / `TARGET_PHOTON` | off | Opt-in `TFINKPH1` `MlpPooler` sidecar (`.tpkv`) for `8:1` Target-PHOTON KV compression past `1,024` tokens (`--target-photon-profile lossless\|balanced\|all8\|file`) |
| `--nsa-paged-kv` / `NSA_PAGED_KV=1` | off | Opt-in 3-Branch NSA Paged-KV `v2.4` across all 8/8 global visits (`--nsa-chunk 8\|16`, `--nsa-topk 1..128`, `--nsa-host-gib`, `--nsa-hbm-cache-mib`, `--nsa-no-coarse-fallback`; mutually exclusive with `--target-photon`) |
| `--nsa-gist-budget` / `NSA_GIST_BUDGET` | `0` (off) | Opt-in Bounded AsymKV Tier-2 BF16 gist centroids per `(slot, visit, KV head)` (`64..=2048` step 64); requires `--nsa-paged-kv` (O(1) memory cap, lossy past active window) |
| `--nsa-active-pages` / `NSA_ACTIVE_PAGES` | `0` | Active `1,024`-token exact Quest/BF16 host pages retained per slot before Tier-2 gist eviction (`0` = immediate eviction when `--nsa-gist-budget > 0`; e.g., `16` or `32`) |
| `--nsa-dsa-prefill` / `INK_NSA_DSA_PREFILL=1` | off | Opt-in PHOTON-DSA v2 selective exact-tile prefill for `--nsa-paged-kv` (`2.19×` @ `480K`, `2.75×` @ `966K`; tune via `--nsa-dsa-budget 48`, `--nsa-dsa-front-exact 4096`, `--nsa-dsa-min-tail 4096`) |
| `--nsa-dsa-pin` / `--nsa-dsa-pin-pages` (`INK_NSA_DSA_PIN=1`) | `0` (off) | Opt-in PHOTON-DSA v2 exact-page eviction pinning (`0..=4` pages, `--nsa-dsa-pin` sets `4` = `+128 MiB`/slot) for Bounded AsymKV (`--nsa-gist-budget > 0`); restores `15/15` NIAH + `MT-64K` + `240K` evicted recall |
| `--draft-ctx` / `DCTX` | `262144` | Max speculation context (`262K` paged/pooled; SWA-only drafters such as `WiSE70-BF16` auto-speculate up to `1M`) |
| `--lookup` / `LOOKUP` | `8` | Lossless verbatim n-gram lookup drafts appended to drafter (`0` disables) |
| `--verify-call-rows` | `1,2,3,4,6,8,10,12,14,16` | Ptok3 confidence-gated verify widths |
| `--kv-fp8` / `KV_FP8=1` | off (`false`) | Opt-in global E4M3 KV cache (`~1.8×` capacity, lossy) |
| `--draft-dflash2` / `DFLASH2_DIR` | off | Opt-in `WiSE70-BF16` (`B=16`), `DFlash2-Global` (`B=8`), `PHOTON`, or Inco AI DFlash2 parallel drafter |
| `--drafter-arch` | `auto` | Drafter runtime selector: `auto` (detect from `config.json`), `dflash2`, or `photon` |
| `--auto-think-landing` / `INK_AUTO_THINK_LANDING=1` | off | Two-stage soft thinking-budget landing preserving `--auto-answer-reserve` tokens for final output |
| `--loop-guard` / `INK_LOOP_GUARD=1` | off | Detect repeating short/medium cycles inside `<|content_thinking|>` and force a clean close |
| `--adaptive-effort` / `INK_ADAPTIVE_EFFORT=1` | off | Enable `reasoning_effort: "auto"` by default (always available per-request via `"reasoning_effort": "auto"`) |

## Building without Docker

If you have CUDA 13.x (`nvcc`) and Rust 1.98+ installed natively on Linux:

```bash
# 1. Fold DSpark weights once from thinkingmachines/Inkling-2-Mini
python3 scripts/fold-dspark.py --model-dir /path/to/Inkling-2-Mini --out-dir build/dspark-fold

# 2. Build the sm_80 kernel pack and sync ink-kernels bindings
./engine/kernels/pack/regen.sh build/kpack

# 3. Build ink-server and ink-tools with embedded cubins
cd engine/rust
INK_KPACK_DIR="$PWD/../../build/kpack" cargo build --release --locked -p ink-server -p ink-tools

# 4. Run tests, clippy, and rustfmt
./scripts/check.sh
```

## Repository layout

- `start.sh`, `stop.sh`, `status.sh`, `Dockerfile`, `scripts/` — Hardware-adaptive one-command setup (`PAGES=auto`, hardware-keyed `gemm-cache`), DSpark weight folder (`fold-dspark.py`), and multi-GPU replica scripts.
- `engine/rust/` — Pure-Rust workspace (`ink-server`, `ink-api`, `ink-text`, `ink-parse`, `ink-backend`, `ink-sched`, `ink-runtime`, `ink-cuda`, `ink-kernels`, `ink-model`, `ink-rt-api`, `ink-record`, `ink-tools`, `xtask`), plus `scripts/bench-ab.sh` deterministic A/B harness.
- `engine/kernels/` — CUDA `sm_80` kernels (`decode_attn/`, `prefill_attn/`, `prefill_moe/`, `glue/`, `drafter/`, `dflash2/`, `sample/`, `pack/`).
- `engine/tools/bench/` — MiaAI-Lab decode/prefill benchmark harness (`mia_bench.py`) and summary helpers.
- `docs/` — [`LEDGER.md`](docs/LEDGER.md) (hill-climb ledger), [`BASELINE.md`](docs/BASELINE.md) (Config B baseline), [`benchmarks/2026-11-28-ff-unlock-adaptive.json`](docs/benchmarks/2026-11-28-ff-unlock-adaptive.json), [`engine/configB-numerics.md`](docs/engine/configB-numerics.md), [`ampere/SOURCES.md`](docs/ampere/SOURCES.md), and `diagrams/` (`benchmarks.py` + `open-diagram` sources + SVG/PNG).

## Credits

This engine stands on the shoulders of many open-source projects, researchers, and hardware hackers whose ideas, architectures, kernels, protocols, and benchmarks directly shaped our design:

- **Thinking Machines Lab** — [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0; looped MoE architecture, NVFP4/MXFP8 weights, DSpark Markov speculative drafter) and `TML-d24-varloop-research`.
- **Inco AI** — [Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (parallel diffusion-style 5-layer speculative drafter, dynamic grouped convolutions, and rank-256 bilinear candidate selector), implemented natively here in Rust + CUDA.
- **Mia's AI Lab (`@MiaAI_lab`)** — [MiaAI-Lab](https://github.com/MiaAI-Lab) ([DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold) and related open-source inference recipes), whose structured / code / prose decode & prefill benchmark protocol, prompt suite, one-command `local.sh` + `start.sh` setup conventions, and README presentation directly shaped this release.
- **0xSero & Sybil Solutions** — [0xSero](https://github.com/0xSero) and [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill), whose ceiling-first inference optimization methodology, noise-controlled A/B experiment ledger, and lossless qualification workflow guided the entire hill-climb.
- **satellitedown (`ingine`, `fngine`, `Cinference`) & Neroued (`NInfer`)** — [ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) (Apache-2.0), [fngine](https://github.com/satellitedown/fngine), [Cinference](https://github.com/satellitedown/cinference), and [NInfer](https://github.com/Neroued/ninfer). `ingine`'s kernel contracts, fused decode graph layout, prefix checkpoint parking, FP64/golden qualification methodology, and zero-Python server architecture directly inspired our engine design.
- **alesha-pro (`maya-inkling-mini`)** — [maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini) (MIT), the Ampere (`sm_86`) Inkling-2-Mini engine reference for register-level NVFP4-to-Tensor-Core decoding, full-step CUDA graphs, and verify-block attention.
- **snailbrainx (`inkling-2-mini-sm80`)** — [snailbrainx/inkling-2-mini-sm80](https://github.com/snailbrainx/inkling-2-mini-sm80) (Apache-2.0 `sm_80` vLLM port for Inkling-2-Mini on Ampere / CMP 170HX). Their `CONV_TAIL` short-conv tail caching insight, `BATCH=12288` prefill sizing, `262K` DSpark setup, and `180 W` apples-to-apples benchmark directly sparked and shaped our `v1.2.1` and `v1.3.0` sprints.
- **Morrowmake & CMP 170HX community (`amoghmunikote`, `kate-land`, `scrameta`, `it-still-boots`)** — [fitq](https://github.com/Morrowmake/fitq) (open FITQ trellis quantizer & `v1.0.3` self-calibration), [Inkling-2-Mini-CMP-170HX-TensorFold](https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold), [vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx) (Apache-2.0), [cmpunlocker](https://github.com/amoghmunikote/cmpunlocker), [cmpunlocker_fused](https://github.com/scrameta/cmpunlocker_fused), [ga100vfi](https://github.com/kate-land/ga100vfi), and [cmp-170hx-docs](https://it-still-boots.github.io/cmp-170hx-docs/), whose CMP 170HX hardware bring-up, VFI/fuse unlock work, FITQ format, and `sm_80` optimization work made both stacks possible.
- **Ash Hart (`ashhart`) & TensorFold contributors** — [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (native Zig + CUDA inference engine, FITQ kernel runtime, and DFlash2 speculative engine powering our companion `FITQ v1.0.3` serving stack).
- **lotar (`dunno-engine` & `inkling-2-mini-rtx`)** — [dunno-engine](https://github.com/lotar/dunno-engine) (two-stage soft thinking landing, KV-prefix-invariant `reasoning_effort: "auto"`, clean pre-turn KV preservation `0081`, and thinking loop-guard concepts ported clean-room into Rust) and [inkling-2-mini-rtx](https://github.com/lotar/inkling-2-mini-rtx) (`Easy-54` and `CORE6` multi-turn tool-using coding-agent benchmark methodology).
- **Blackfrost-AI** — [Inkling-2-Mini-Derisked](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked) (Apache-2.0 drop-in NVFP4/MXFP8 alternative weights verified at `0 / 8,000` lossless spec parity and `54/54` `Easy-54` in `inkling-cmp-engine`).
- **Wortsman et al. (WiSE-FT & Model Soups)** — Mitchell Wortsman, Gabriel Ilharco, et al., *Robust fine-tuning of zero-shot models* ([arXiv:2109.01903](https://arxiv.org/abs/2109.01903)) and *Model soups* ([arXiv:2203.05482](https://arxiv.org/abs/2203.05482)), used to construct `WiSE70-BF16` in `photon-forge`.
- **vLLM & Humming** — [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0), PagedAttention ([Kwon et al., 2023](https://arxiv.org/abs/2309.06180)), [Humming](https://github.com/vllm-project/humming) NVFP4/MXFP8 Ampere MoE kernels (Apache-2.0), and OpenAI-compatible serving/metrics semantics used as our Config B baseline and parity reference.
- **Speculative Decoding Research:**
  - **Leviathan, Kalman, and Matias (2022)** — *Fast Inference from Transformers via Speculative Decoding* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) and **Chen et al. (2023)** — exact lossless rejection + residual sampling used in both our DSpark and DFlash2 Leviathan samplers.
  - **EAGLE / EAGLE-2** ([Li et al., 2024](https://arxiv.org/abs/2406.16858)), **Medusa**, **SpecInfer**, **Sequoia**, and **Prompt Lookup Decoding** — speculative drafting, verbatim n-gram lookup, and confidence-gated verification concepts.
  - **PHOTON** ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) — hierarchical chunked coarse context and `ContextConverter` prefix expansion that inspired our clean-room Target-Anchored PHOTON drafter (`engine/kernels/dflash2/photon_kernels.cuh` and `engine/rust/crates/ink-runtime/src/photon/`, implemented from scratch from the paper equations).
  - **Native Sparse Attention (NSA)** ([DeepSeek-AI, `arXiv:2502.11089`](https://arxiv.org/abs/2502.11089)) & **Quest** ([Tang et al., `arXiv:2406.10774`](https://arxiv.org/abs/2406.10774)) — 3-branch local + sparse + compressed attention decomposition and query-aware per-page min/max criticality upper bounds that inspired our clean-room 3-Branch NSA Paged-KV (`engine/kernels/glue/nsa_paged_kernels.cuh` and `engine/rust/crates/ink-model/src/nsa_kv.rs`).
  - **AsymKV / Bounded Mass-Weighted Centroid Merging** ([arXiv:2612.17084](https://arxiv.org/abs/2612.17084)) — mass-weighted centroid merging with `+log(m)` attention bias that inspired our opt-in Tier-2 gist eviction extension (`--nsa-gist-budget`, `--nsa-active-pages`).
  - **PHOTON-DSA v2 (`catonooka/nefon` v0.2.5 / `Strata#9651`)** — [`catonooka/nefon`](https://github.com/catonooka/nefon) (MIT) and [`Niko1221/Strata#9651`](https://github.com/Niko1221/Strata/pull/9651), whose query-conditioned token-salience selective prefill and submodular multi-needle scoring inspired our clean-room Rust + CUDA `--nsa-dsa-prefill` and `--nsa-dsa-pin` extensions (`engine/rust/crates/ink-backend/src/photon_dsa.rs`).
  - **Recurloop** ([arXiv:2612.03907](https://arxiv.org/abs/2612.03907)) — looped core, Parcae decay, and 2-stream Dynamic Hyper-Connections ideas explored and ablated during drafter architecture scouting.
  - **SqueezeAILab & contributors (`minseo25`)** — [2DSD](https://github.com/SqueezeAILab/2DSD) (2D Speculative Decoding for variable-loop models), evaluated during architecture scouting.
- **GPU Kernel & Serving References** (full bibliography in [`docs/ampere/SOURCES.md`](docs/ampere/SOURCES.md)):
  - **FlashAttention / FlashAttention-2** ([Dao et al.](https://github.com/Dao-AILab/flash-attention)), **Flash-Decoding** (Stanford CRFM), and **FlashInfer** ([Ye et al.](https://github.com/flashinfer-ai/flashinfer)).
  - **Marlin** ([IST-DASLab](https://github.com/IST-DASLab/marlin)), **NVIDIA CUTLASS / FasterTransformer / TensorRT-LLM**, **QServe / AWQ** (MIT Han Lab), **FLUTE**, **BitBLAS**, **SGLang**, **llama.cpp**, **ExLlamaV2 / ExLlamaV3** (`turboderp-org`), **ThunderKittens & Megakernels** (Stanford Hazy Research), and **Mirage**.
- **Hugging Face Transformers community** — [PR #51161](https://github.com/huggingface/transformers/pull/51161) (`last_loop` KV cache sharing proposal, evaluated during exploration).

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Upstream attributions and adapted file notices are recorded in [`NOTICE`](NOTICE).
