#!/usr/bin/env bash
# Start 1-8 hardware-adaptive Inkling-2-Mini replicas on 127.0.0.1:<BASE_PORT+GPU>.
# Automatically adapts to heterogeneous CMP 170HX silicon outcomes (40-96 GiB VRAM, 70-128+ SMs):
#   1. Dynamic SM scheduling runs natively in ink-server (queries CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).
#   2. Auto-sizes --kv-pages per GPU from live VRAM + ECC mode + drafter + KV_FP8 (PAGES=auto).
#   3. Hardware-keyed cuBLASLt pin cache in build/cfg/gemm-cache/gemm-algos-sm<SM>-<VRAM>g-m<CHUNK>.json
#      (AUTO_TUNE=auto runs ink-tune once per unseen profile with safe defaults: --prefill-m CHUNK + G1 split-K=32).
#
# Usage:
#   ./start.sh              # prepare (first run) + start configured GPUS
#   ./start.sh restart      # stop existing replicas and start with current settings
#   ./start.sh 0 1 2 3      # start specific GPU indices
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$ROOT_DIR/scripts/config.sh"

RESTART=0
if [ "${1:-}" = "restart" ]; then
  RESTART=1
  shift
fi
if [ "$#" -gt 0 ]; then
  GPUS="$*"
fi

if [ "$RESTART" = "1" ]; then
  "$ROOT_DIR/stop.sh"
fi

"$ROOT_DIR/scripts/prepare.sh"

CACHE_DIR="$CFG_DIR/gemm-cache"
mkdir -p "$CACHE_DIR"

probe_gpu() {
  local gpu_idx="$1"
  python3 - "$gpu_idx" <<'PY'
import ctypes, subprocess, sys

gpu_idx = sys.argv[1]
out = subprocess.check_output(
    [
        "nvidia-smi",
        "--query-gpu=index,uuid,pci.bus_id,memory.total,ecc.mode.current",
        "--format=csv,noheader,nounits",
    ],
    text=True,
)
row = None
for line in out.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if parts and parts[0] == gpu_idx:
        row = parts
        break
if row is None:
    sys.stderr.write(f"ERROR: could not resolve GPU index {gpu_idx} via nvidia-smi\n")
    sys.exit(1)

_, uuid, bus_id, vram_mib_s, ecc_s = row
vram_mib = int(float(vram_mib_s))
vram_gib = max(1, round(vram_mib / 1024.0))
ecc_on = 1 if ecc_s.lower() in ("enabled", "1", "true") else 0

sm_count = 0
try:
    cu = ctypes.CDLL("libcuda.so.1")
    if cu.cuInit(0) == 0:
        dev = ctypes.c_int()
        if cu.cuDeviceGetByPCIBusId(ctypes.byref(dev), bus_id.encode()) == 0:
            sm = ctypes.c_int()
            # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
            if cu.cuDeviceGetAttribute(ctypes.byref(sm), 16, dev) == 0:
                sm_count = sm.value
except Exception:
    pass

print(f"{uuid} {vram_mib} {vram_gib} {ecc_on} {sm_count}")
PY
}

auto_pages() {
  local vram_mib="$1" ecc_on="$2"
  python3 - "$vram_mib" "$ecc_on" "$KV_FP8" "$SLOTS" "$CHUNK" "$DFLASH2_DIR" "$MAX_CTX" "$TARGET_PHOTON" "$TARGET_PHOTON_PROFILE" "$NSA_PAGED_KV" "$NSA_CHUNK" "$NSA_HOST_GIB" "$NSA_HBM_CACHE_MIB" <<'PY'
import json, os, sys

vram_mib = int(sys.argv[1])
ecc_on = int(sys.argv[2])
kv_fp8 = int(sys.argv[3])
slots = int(sys.argv[4])
chunk = int(sys.argv[5])
df2_dir = sys.argv[6]
max_ctx = int(sys.argv[7])
tph_path = sys.argv[8]
tph_prof = (sys.argv[9] or "lossless").strip().lower()
nsa_on = int(sys.argv[10])
nsa_chunk = int(sys.argv[11])
nsa_host_gib = int(sys.argv[12])
nsa_cache_mib = int(sys.argv[13])

# Usable VRAM after ECC (~0.89% overhead measured on 64G/80G GA100 HBM2e).
usable_mib = vram_mib * 0.9911 if ecc_on else float(vram_mib)

# Keep ~3,200 MiB free headroom (CUDA graph cache + engine HEADROOM + safety margin).
reserve_mib = 3200.0
chunk_extra_mib = max(0, chunk - 8192) * 0.25

df2_global_layers = 2
df2_block_size = 8
if df2_dir:
    cfg_path = os.path.join(df2_dir, "config.json")
    if os.path.isfile(cfg_path):
        try:
            cfg = json.load(open(cfg_path))
            lt = cfg.get("layer_types")
            if isinstance(lt, list):
                df2_global_layers = sum(1 for x in lt if x == "full_attention")
            bs = (cfg.get("dflash_config") or {}).get("block_size") or cfg.get("block_size")
            if isinstance(bs, int):
                df2_block_size = bs
        except Exception:
            pass

# Extra fixed scratch when scaling beyond 262K RoPE/partials or B=16/SLOTS=16 logits.
ctx_extra_mib = 0.0
if max_ctx > 262144:
    # SWA-only DFlash2 RoPE table grows up to +200 MiB at 1M, plus target decode partials/page tables.
    ctx_extra_mib = 256.0 + max(0, slots - 8) * 32.0
b16_extra_mib = max(0, slots) * 16.0 if df2_block_size == 16 else 0.0

tph_extra_mib = 0.0
per_visit_mib = 2.0 if kv_fp8 else 4.0
if nsa_on:
    # 3-Branch NSA Paged-KV v2.4: 4 FP8 coarse+Quest arrays across 8 visits / C = 32/C MiB per logical page.
    target_per_page_mib = 32.0 / max(8, nsa_chunk)
    # Fixed HBM overhead: 8-visit 2-page BF16 local rings + ckpt local rings + shared scratch + HBM hot-chunk cache + coarse slack.
    nsa_local_pages = 8 * slots * 2 + (chunk // 1024 + slots + 2)
    nsa_ckpt_pages = 8 * slots * 2
    nsa_crs_slack = 8 * slots * 2
    tph_extra_mib = float(nsa_cache_mib) + 256.0 + (nsa_local_pages + nsa_ckpt_pages) * 4.0 + nsa_crs_slack * (4.0 / max(8, nsa_chunk))
elif tph_path:
    n_comp = {"lossless": 3, "balanced": 4, "all8": 8}.get(tph_prof, 3)
    n_full = 8 - n_comp
    # Per-page amortized cost: n_full full visits + n_comp * (1/8) coarse visits.
    target_per_page_mib = (n_full + n_comp / 8.0) * per_visit_mib
    # Fixed Target-PHOTON overhead: 6.2 MiB weights + local rings + ckpt local rings + coarse slack + shared scratch.
    tph_local_pages = n_comp * slots * 2 + (chunk // 1024 + slots + 2)
    tph_ckpt_pages = n_comp * slots * 2
    tph_crs_slack = n_comp * slots * 2
    tph_extra_mib = 16.0 + (tph_local_pages + tph_ckpt_pages + tph_crs_slack) * per_visit_mib
else:
    target_per_page_mib = 8.0 * per_visit_mib

# Empirically calibrated fixed base (weights + CUDA/cuBLASLt/drafter/activations + per-slot rings/ckpts):
# verified on 64G & 80G CMP 170HX across slots=2..16, BF16 & FP8, baseline, Target-PHOTON, and NSA Paged-KV.
base_mib = 25200.0 + slots * 500.0 + chunk_extra_mib + ctx_extra_mib + b16_extra_mib + tph_extra_mib
per_page_mib = target_per_page_mib + df2_global_layers * 2.0625

avail_mib = usable_mib - base_mib - reserve_mib
if avail_mib < per_page_mib * 64:
    sys.stderr.write(
        f"ERROR: insufficient VRAM ({vram_mib} MiB, usable ~{usable_mib:.0f} MiB) for slots={slots} chunk={chunk}\n"
    )
    sys.exit(1)

raw_pages = int(avail_mib / per_page_mib)
if nsa_on:
    # Clamp logical page count to the configured pinned host backing store budget (32 MiB/page).
    host_cap_pages = int((nsa_host_gib * 1024) // 32)
    raw_pages = min(raw_pages, host_cap_pages)
pages = max(64, (raw_pages // 16) * 16)
print(pages)
PY
}

tune_profile() {
  local gpu_idx="$1" uuid="$2" profile_key="$3" cache_file="$4" name="$5"
  local lock_file="$CACHE_DIR/.lock-${profile_key}"
  (
    flock -x 9
    if [ -s "$cache_file" ]; then
      exit 0
    fi
    docker rm -f "$name" >/dev/null 2>&1 || true
    local tmp_out="$CACHE_DIR/.tmp-${profile_key}-$$.json"
    local tmp_rec="$CACHE_DIR/.rec-${profile_key}-$$"
    rm -rf "$tmp_out" "$tmp_rec"
    echo "==> Tuning cuBLASLt GEMMs for GPU $gpu_idx ($profile_key, prefill-m=$CHUNK, G1 split-k=32)..." >&2
    docker run --rm --name "ink-tune-g${gpu_idx}-$$" \
      --gpus "\"device=$uuid\"" \
      --network none \
      --cpus "$CPUS" \
      --user "$(id -u):$(id -g)" \
      -e HOME=/tmp \
      -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
      -v "$MODEL_DIR:/model:ro" \
      -v "$BIN_DIR:/bin_ink:ro" \
      -v "$CACHE_DIR:/cache" \
      "$IMAGE" \
      /bin_ink/ink-tune \
        --model /model \
        --prefill-m "$CHUNK" \
        --out "/cache/$(basename "$tmp_out")" \
        --record-dir "/cache/$(basename "$tmp_rec")" \
        --gpu "$gpu_idx" \
        --uuid "$uuid" \
      >/dev/null
    mv -f "$tmp_out" "$cache_file"
    rm -rf "$tmp_rec"
    echo "==> Cached tuned GEMM pins -> $cache_file" >&2
  ) 9>"$lock_file"
}

STARTED_PORTS=()
for G in $GPUS; do
  PORT=$((BASE_PORT + G))
  read -r UUID VRAM_MIB VRAM_GIB ECC_ON SM_COUNT <<<"$(probe_gpu "$G")"
  if [ -z "$UUID" ]; then
    echo "ERROR: could not resolve GPU UUID for index $G (check nvidia-smi)" >&2
    exit 1
  fi
  if [ "$VRAM_MIB" -lt 32768 ]; then
    echo "ERROR: GPU $G ($UUID) has only ${VRAM_MIB} MiB (${VRAM_GIB} GiB) VRAM; Inkling-2-Mini needs >= 32 GiB" >&2
    exit 1
  fi

  if [ "$PAGES" = "auto" ] || [ -z "$PAGES" ]; then
    GPU_PAGES="$(auto_pages "$VRAM_MIB" "$ECC_ON")"
  else
    GPU_PAGES="$PAGES"
  fi

  NAME="${CONTAINER_PREFIX}${G}"
  PROFILE_KEY="sm${SM_COUNT:-unknown}-${VRAM_GIB}g-m${CHUNK}"
  CACHE_FILE="$CACHE_DIR/gemm-algos-${PROFILE_KEY}.json"

  PIN_HOST=""
  PIN_SRC=""
  if [ -n "$GEMM_ALGOS" ]; then
    PIN_HOST="$GEMM_ALGOS"
    PIN_SRC="override"
  elif [ "$AUTO_TUNE" = "0" ]; then
    PIN_HOST="$CFG_DIR/gemm-algos.json"
    PIN_SRC="cfg"
  else
    if [ ! -s "$CACHE_FILE" ] || [ "$AUTO_TUNE" = "1" ]; then
      if [ -x "$BIN_DIR/ink-tune" ]; then
        tune_profile "$G" "$UUID" "$PROFILE_KEY" "$CACHE_FILE" "$NAME"
      fi
    fi
    if [ -s "$CACHE_FILE" ]; then
      PIN_HOST="$CACHE_FILE"
      PIN_SRC="cached($PROFILE_KEY)"
    else
      PIN_HOST="$CFG_DIR/gemm-algos-${PROFILE_KEY}.json"
      PIN_SRC="server-autotune($PROFILE_KEY)"
    fi
  fi

  docker rm -f "$NAME" >/dev/null 2>&1 || true

  ARGS=(
    /bin_ink/ink-server
    --model-dir /model
    --host 127.0.0.1
    --port "$PORT"
    --backend engine
    --slots "$SLOTS"
    --kv-pages "$GPU_PAGES"
    --max-model-len "$MAX_CTX"
    --prefill-chunk "$CHUNK"
    --max-running "$MAX_RUNNING"
    --enable-prompt-tokens-details
    --lookup "$LOOKUP"
  )
  if [ "$DCTX" != "auto" ] && [ -n "$DCTX" ]; then
    ARGS+=(--draft-ctx "$DCTX")
  fi
  MOUNTS=(
    -v "$MODEL_DIR:/model:ro"
    -v "$BIN_DIR:/bin_ink:ro"
    -v "$CFG_DIR:/cfg"
  )

  if [ -s "$PIN_HOST" ]; then
    PIN_ABS="$(readlink -f "$PIN_HOST")"
    ARGS+=(--gemm-algos /pin/gemm-algos.json)
    MOUNTS+=(-v "$PIN_ABS:/pin/gemm-algos.json:ro")
  else
    ARGS+=(--gemm-algos "/cfg/$(basename "$PIN_HOST")")
  fi

  if [ -n "$DFLASH2_DIR" ]; then
    ARGS+=(--draft-dflash2 /dflash2)
    MOUNTS+=(-v "$DFLASH2_DIR:/dflash2:ro")
  else
    ARGS+=(--draft-fold /fold/fold.bin)
    MOUNTS+=(-v "$FOLD_DIR:/fold:ro")
  fi

  if [ "$KV_FP8" = "1" ]; then
    ARGS+=(--kv-fp8)
  fi
  if [ -n "$TARGET_PHOTON" ]; then
    TPH_ABS="$(readlink -f "$TARGET_PHOTON")"
    ARGS+=(--target-photon /tph/sidecar.tpkv --target-photon-profile "$TARGET_PHOTON_PROFILE")
    MOUNTS+=(-v "$TPH_ABS:/tph/sidecar.tpkv:ro")
  fi
  if [ "$NSA_PAGED_KV" = "1" ]; then
    ARGS+=(--nsa-paged-kv --nsa-chunk "$NSA_CHUNK" --nsa-topk "$NSA_TOPK" --nsa-host-gib "$NSA_HOST_GIB" --nsa-hbm-cache-mib "$NSA_HBM_CACHE_MIB")
    if [ "$NSA_NO_COARSE" = "1" ]; then
      ARGS+=(--nsa-no-coarse)
    fi
    if [ "${NSA_GIST_BUDGET:-0}" != "0" ]; then
      ARGS+=(--nsa-gist-budget "$NSA_GIST_BUDGET" --nsa-active-pages "${NSA_ACTIVE_PAGES:-0}")
    fi
  fi
  if [ "$AUTO_THINK_LANDING" = "1" ]; then
    ARGS+=(--auto-think-landing --auto-answer-reserve "$AUTO_ANSWER_RESERVE")
  fi
  if [ "$ADAPTIVE_EFFORT" = "1" ]; then
    ARGS+=(--adaptive-effort --adaptive-tiers "$ADAPTIVE_TIERS")
  fi
  if [ "$LOOP_GUARD" = "1" ]; then
    ARGS+=(--loop-guard)
  fi
  if [ -n "$EXTRA_ARGS" ]; then
    # shellcheck disable=SC2206
    ARGS+=($EXTRA_ARGS)
  fi

  docker run -d --name "$NAME" \
    --gpus "\"device=$UUID\"" \
    --network host \
    --cpus "$CPUS" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    "${MOUNTS[@]}" \
    "$IMAGE" \
    "${ARGS[@]}" >/dev/null

  echo "Started $NAME on GPU $G ($UUID, ${SM_COUNT} SMs, ${VRAM_GIB} GiB) -> http://127.0.0.1:$PORT/v1 (slots=$SLOTS pages=$GPU_PAGES chunk=$CHUNK kv_fp8=$KV_FP8 pins=$PIN_SRC)"
  STARTED_PORTS+=("$PORT")
done

echo "Waiting for replicas to become healthy..."
for PORT in "${STARTED_PORTS[@]}"; do
  READY=0
  for _ in $(seq 1 180); do
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 1
  done
  if [ "$READY" != "1" ]; then
    echo "ERROR: replica on 127.0.0.1:$PORT did not become healthy in 180s. Check 'docker logs ${CONTAINER_PREFIX}$((PORT - BASE_PORT))'." >&2
    exit 1
  fi
done

FIRST_PORT="${STARTED_PORTS[0]}"
echo "All replicas healthy. Running smoke test on http://127.0.0.1:$FIRST_PORT/v1/chat/completions..."
curl -fsS "http://127.0.0.1:$FIRST_PORT/v1/chat/completions" \
  -H 'content-type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Reply with the single word OK."}],"max_tokens":16,"temperature":0}' \
  | python3 -c 'import sys,json; d=json.load(sys.stdin); print("Smoke OK:", repr(d["choices"][0]["message"].get("content","")), "usage:", d.get("usage"))'
