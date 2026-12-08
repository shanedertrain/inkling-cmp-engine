#!/usr/bin/env bash
# bench-ab.sh : deterministic warm A/B ink-bench runner & JSONL summarizer for local GPU hosts.
#
# Eliminates ad-hoc docker/ssh quoting and strips NGC banner noise before parsing JSONL.
#
# Usage:
#   bench-ab.sh decode  --gpu 7 --a-bin ./build/bin --a-pins ./build/cfg/gemm-algos.json \
#                               --b-bin ./build-b/bin --b-pins ./build/cfg/gemm-algos.json \
#                               [--sessions 4] [--ctx 45000] [--rows 8] [--secs 14] [--pages 230] [--warm 10] [--allow-dirty]
#   bench-ab.sh prefill --gpu 7 --a-bin ... --a-pins ... --b-bin ... --b-pins ... \
#                               [--ctx 32768] [--chunk 8192] [--suffix 1600,6000] [--reps 3] [--pages 200] [--allow-dirty]
#   bench-ab.sh parse   <file.jsonl> [file2.jsonl ...]
set -euo pipefail

IMAGE=${IMAGE:-inkling-cmp-engine:v1.4.0}
MODEL_DIR=${MODEL_DIR:-$HOME/.cache/huggingface/Inkling-2-Mini}
GIN_DIR=${GIN_DIR:-./build/gin}
OUT_BASE=${OUT_BASE:-./build/ab-$(date +%Y%m%d-%H%M%S)}
CPUS=${CPUS:-8}

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

parse_jsonl() {
  python3 - "$@" <<'PY'
import json, os, statistics, sys

def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("{"):
                rows.append(json.loads(s))
    return rows

for path in sys.argv[1:]:
    label = os.path.basename(path).removesuffix(".jsonl")
    rows = load(path)
    if not rows:
        print(f"{label}: (no JSON rows)")
        continue
    test = rows[0].get("test", "unknown")
    if test in ("decode", "decode_step"):
        r = rows[0]
        cm = r.get("component_ms", {})
        pwr = r.get("power_w_mean", 0.0) or 0.0
        rps = r.get("rows_per_s", 0.0) or 0.0
        rpj = (rps / pwr) if pwr > 0 else 0.0
        print(
            f"{label:20s} | step={r['step_ms_median']:6.3f}ms  rows/s={rps:7.1f}  "
            f"rows/J={rpj:5.2f}  sm={r['sm_mhz_median']:4d}MHz  pwr={pwr:5.1f}W  "
            f"temp={r['temp_c_start']}->{r['temp_c_max']}C  "
            f"attn={cm.get('attn', 0):.3f}ms  exp={cm.get('experts', 0):.3f}ms  proj={cm.get('proj', 0):.3f}ms"
        )
    elif test == "prefill":
        phases = []
        for r in rows:
            if r["phase"] not in phases:
                phases.append(r["phase"])
        for ph in phases:
            sub = [r for r in rows if r["phase"] == ph]
            tps = statistics.median(r["tok_per_s"] for r in sub)
            sec = statistics.median(r["seconds"] for r in sub)
            sm = statistics.median(r["sm_mhz_median"] for r in sub)
            pwr = statistics.median((r.get("power_w_mean") or 0.0) for r in sub)
            tpj = (tps / pwr) if pwr > 0 else 0.0
            t0 = sub[0]["temp_c_start"]
            tm = max(r["temp_c_max"] for r in sub)
            print(
                f"{label:20s} {ph:10s} | tok/s={tps:8.1f}  ttft={sec:6.2f}s  "
                f"tok/J={tpj:5.1f}  sm={sm:4.0f}MHz  pwr={pwr:5.1f}W  temp={t0}->{tm}C"
            )
    else:
        print(f"{label}: {len(rows)} rows (test={test})")
PY
}

[ $# -ge 1 ] || usage
MODE=$1; shift

if [ "$MODE" = "parse" ]; then
  [ $# -ge 1 ] || usage
  parse_jsonl "$@"
  exit 0
fi

GPU=0
A_BIN="" A_PINS="" A_LABEL="A"
B_BIN="" B_PINS="" B_LABEL="B"
SESSIONS=4 CTX=45000 ROWS=8 SECS=14 PAGES=230 WARM=8
CHUNK=8192 SUFFIX="1600,6000" REPS=3
ALLOW_DIRTY=0

if [ "$MODE" = "prefill" ]; then
  CTX=32768 PAGES=200
fi

while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=$2; shift 2 ;;
    --a-bin) A_BIN=$2; shift 2 ;;
    --a-pins) A_PINS=$2; shift 2 ;;
    --a-label) A_LABEL=$2; shift 2 ;;
    --b-bin) B_BIN=$2; shift 2 ;;
    --b-pins) B_PINS=$2; shift 2 ;;
    --b-label) B_LABEL=$2; shift 2 ;;
    --sessions) SESSIONS=$2; shift 2 ;;
    --ctx) CTX=$2; shift 2 ;;
    --rows) ROWS=$2; shift 2 ;;
    --secs) SECS=$2; shift 2 ;;
    --pages) PAGES=$2; shift 2 ;;
    --warm) WARM=$2; shift 2 ;;
    --chunk) CHUNK=$2; shift 2 ;;
    --suffix) SUFFIX=$2; shift 2 ;;
    --reps) REPS=$2; shift 2 ;;
    --out) OUT_BASE=$2; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    -h|--help) usage ;;
    *) echo "Unknown arg: $1" >&2; usage ;;
  esac
done

[ -n "$A_BIN" ] && [ -n "$A_PINS" ] || { echo "ERROR: --a-bin and --a-pins are required" >&2; exit 2; }
A_BIN=$(readlink -f "$A_BIN")
A_PINS=$(readlink -f "$A_PINS")
if [ -n "$B_BIN" ]; then
  B_BIN=$(readlink -f "$B_BIN")
  B_PINS=$(readlink -f "${B_PINS:-$A_PINS}")
fi

UUID=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F", " -v g="$GPU" '$1 == g {print $2}')
[ -n "$UUID" ] || { echo "ERROR: could not resolve UUID for GPU $GPU" >&2; exit 1; }

mkdir -p "$OUT_BASE"
echo "bench-ab: mode=$MODE gpu=$GPU ($UUID) out=$OUT_BASE"

run_one() {
  local label=$1 bin_dir=$2 pins_file=$3 m=$4
  shift 4
  local rec_name="rec-${label}"
  rm -rf "$OUT_BASE/$rec_name"
  local dirty_flag=()
  [ "$ALLOW_DIRTY" = "1" ] && dirty_flag=(--allow-dirty)
  docker run --rm --name "ink-ab-${label}-g${GPU}" \
    --gpus "\"device=$UUID\"" --network none --cpus "$CPUS" --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -v "$MODEL_DIR":/model:ro \
    -v "$GIN_DIR":/gin:ro \
    -v "$bin_dir":/bin_ink:ro \
    -v "$pins_file":/pin/gemm-algos.json:ro \
    -v "$OUT_BASE":/out \
    "$IMAGE" \
    /bin_ink/ink-bench \
      --model /model --gemm-algos /pin/gemm-algos.json --cases /gin/cases.txt \
      --mode "$m" --pages "$PAGES" --record-dir "/out/$rec_name" \
      "${dirty_flag[@]}" "$@" \
    > "$OUT_BASE/${label}.jsonl" 2> "$OUT_BASE/${label}.err"
}

if [ "$WARM" -gt 0 ]; then
  echo "Warming GPU $GPU for ${WARM}s..."
  run_one "warm" "$A_BIN" "$A_PINS" decode --sessions "$SESSIONS" --ctx 16384 --rows 8 --secs "$WARM"
fi

FILES=()
if [ "$MODE" = "decode" ]; then
  run_one "$A_LABEL" "$A_BIN" "$A_PINS" decode --sessions "$SESSIONS" --ctx "$CTX" --rows "$ROWS" --secs "$SECS"
  FILES+=("$OUT_BASE/${A_LABEL}.jsonl")
  if [ -n "$B_BIN" ]; then
    run_one "$B_LABEL" "$B_BIN" "$B_PINS" decode --sessions "$SESSIONS" --ctx "$CTX" --rows "$ROWS" --secs "$SECS"
    FILES+=("$OUT_BASE/${B_LABEL}.jsonl")
  fi
elif [ "$MODE" = "prefill" ]; then
  run_one "$A_LABEL" "$A_BIN" "$A_PINS" prefill --ctx "$CTX" --chunk "$CHUNK" --suffix "$SUFFIX" --reps "$REPS" --prof 0
  FILES+=("$OUT_BASE/${A_LABEL}.jsonl")
  if [ -n "$B_BIN" ]; then
    run_one "$B_LABEL" "$B_BIN" "$B_PINS" prefill --ctx "$CTX" --chunk "$CHUNK" --suffix "$SUFFIX" --reps "$REPS" --prof 0
    FILES+=("$OUT_BASE/${B_LABEL}.jsonl")
  fi
else
  echo "ERROR: mode must be decode, prefill, or parse" >&2
  exit 2
fi

echo "=== Summary ==="
parse_jsonl "${FILES[@]}"
