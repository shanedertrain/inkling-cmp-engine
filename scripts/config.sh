#!/usr/bin/env bash
# Shared configuration loader for start.sh, stop.sh, status.sh, and scripts/prepare.sh.
# Load order (lowest to highest priority): defaults < scripts/local.sh < caller environment.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Snapshot caller env overrides before sourcing local.sh.
_ENV_GPUS="${GPUS-}"
_ENV_BASE_PORT="${BASE_PORT-}"
_ENV_MODEL_DIR="${MODEL_DIR-}"
_ENV_HF_CACHE="${HF_CACHE-}"
_ENV_SLOTS="${SLOTS-}"
_ENV_MAX_RUNNING="${MAX_RUNNING-}"
_ENV_PAGES="${PAGES-}"
_ENV_CHUNK="${CHUNK-}"
_ENV_LOOKUP="${LOOKUP-}"
_ENV_KV_FP8="${KV_FP8-}"
_ENV_TARGET_PHOTON="${TARGET_PHOTON-}"
_ENV_TARGET_PHOTON_PROFILE="${TARGET_PHOTON_PROFILE-}"
_ENV_NSA_PAGED_KV="${NSA_PAGED_KV-}"
_ENV_NSA_CHUNK="${NSA_CHUNK-}"
_ENV_NSA_TOPK="${NSA_TOPK-}"
_ENV_NSA_HOST_GIB="${NSA_HOST_GIB-}"
_ENV_NSA_HBM_CACHE_MIB="${NSA_HBM_CACHE_MIB-}"
_ENV_NSA_NO_COARSE="${NSA_NO_COARSE-}"
_ENV_NSA_GIST_BUDGET="${NSA_GIST_BUDGET-}"
_ENV_NSA_ACTIVE_PAGES="${NSA_ACTIVE_PAGES-}"
_ENV_MAX_CTX="${MAX_CTX-}"
_ENV_DCTX="${DCTX-}"
_ENV_CPUS="${CPUS-}"
_ENV_DFLASH2_DIR="${DFLASH2_DIR-}"
_ENV_AUTO_TUNE="${AUTO_TUNE-}"
_ENV_GEMM_ALGOS="${GEMM_ALGOS-}"
_ENV_AUTO_THINK_LANDING="${AUTO_THINK_LANDING-}"
_ENV_AUTO_ANSWER_RESERVE="${AUTO_ANSWER_RESERVE-}"
_ENV_ADAPTIVE_EFFORT="${ADAPTIVE_EFFORT-}"
_ENV_ADAPTIVE_TIERS="${ADAPTIVE_TIERS-}"
_ENV_LOOP_GUARD="${LOOP_GUARD-}"
_ENV_EXTRA_ARGS="${EXTRA_ARGS-}"
_ENV_IMAGE="${IMAGE-}"
_ENV_CUDA_IMAGE="${CUDA_IMAGE-}"

if [ -f "$ROOT_DIR/scripts/local.sh" ]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/scripts/local.sh"
fi

# Re-apply explicit caller env overrides.
[ -n "$_ENV_GPUS" ]        && GPUS="$_ENV_GPUS"
[ -n "$_ENV_BASE_PORT" ]   && BASE_PORT="$_ENV_BASE_PORT"
[ -n "$_ENV_MODEL_DIR" ]   && MODEL_DIR="$_ENV_MODEL_DIR"
[ -n "$_ENV_HF_CACHE" ]    && HF_CACHE="$_ENV_HF_CACHE"
[ -n "$_ENV_SLOTS" ]       && SLOTS="$_ENV_SLOTS"
[ -n "$_ENV_MAX_RUNNING" ] && MAX_RUNNING="$_ENV_MAX_RUNNING"
[ -n "$_ENV_PAGES" ]       && PAGES="$_ENV_PAGES"
[ -n "$_ENV_CHUNK" ]       && CHUNK="$_ENV_CHUNK"
[ -n "$_ENV_LOOKUP" ]      && LOOKUP="$_ENV_LOOKUP"
[ -n "$_ENV_KV_FP8" ]      && KV_FP8="$_ENV_KV_FP8"
[ -n "$_ENV_TARGET_PHOTON" ]         && TARGET_PHOTON="$_ENV_TARGET_PHOTON"
[ -n "$_ENV_TARGET_PHOTON_PROFILE" ] && TARGET_PHOTON_PROFILE="$_ENV_TARGET_PHOTON_PROFILE"
[ -n "$_ENV_NSA_PAGED_KV" ]          && NSA_PAGED_KV="$_ENV_NSA_PAGED_KV"
[ -n "$_ENV_NSA_CHUNK" ]             && NSA_CHUNK="$_ENV_NSA_CHUNK"
[ -n "$_ENV_NSA_TOPK" ]              && NSA_TOPK="$_ENV_NSA_TOPK"
[ -n "$_ENV_NSA_HOST_GIB" ]          && NSA_HOST_GIB="$_ENV_NSA_HOST_GIB"
[ -n "$_ENV_NSA_HBM_CACHE_MIB" ]     && NSA_HBM_CACHE_MIB="$_ENV_NSA_HBM_CACHE_MIB"
[ -n "$_ENV_NSA_NO_COARSE" ]         && NSA_NO_COARSE="$_ENV_NSA_NO_COARSE"
[ -n "$_ENV_NSA_GIST_BUDGET" ]       && NSA_GIST_BUDGET="$_ENV_NSA_GIST_BUDGET"
[ -n "$_ENV_NSA_ACTIVE_PAGES" ]      && NSA_ACTIVE_PAGES="$_ENV_NSA_ACTIVE_PAGES"
[ -n "$_ENV_MAX_CTX" ]     && MAX_CTX="$_ENV_MAX_CTX"
[ -n "$_ENV_DCTX" ]        && DCTX="$_ENV_DCTX"
[ -n "$_ENV_CPUS" ]        && CPUS="$_ENV_CPUS"
[ -n "$_ENV_DFLASH2_DIR" ] && DFLASH2_DIR="$_ENV_DFLASH2_DIR"
[ -n "$_ENV_AUTO_TUNE" ]   && AUTO_TUNE="$_ENV_AUTO_TUNE"
[ -n "$_ENV_GEMM_ALGOS" ]  && GEMM_ALGOS="$_ENV_GEMM_ALGOS"
[ -n "$_ENV_AUTO_THINK_LANDING" ]  && AUTO_THINK_LANDING="$_ENV_AUTO_THINK_LANDING"
[ -n "$_ENV_AUTO_ANSWER_RESERVE" ] && AUTO_ANSWER_RESERVE="$_ENV_AUTO_ANSWER_RESERVE"
[ -n "$_ENV_ADAPTIVE_EFFORT" ]     && ADAPTIVE_EFFORT="$_ENV_ADAPTIVE_EFFORT"
[ -n "$_ENV_ADAPTIVE_TIERS" ]      && ADAPTIVE_TIERS="$_ENV_ADAPTIVE_TIERS"
[ -n "$_ENV_LOOP_GUARD" ]          && LOOP_GUARD="$_ENV_LOOP_GUARD"
[ -n "$_ENV_EXTRA_ARGS" ]  && EXTRA_ARGS="$_ENV_EXTRA_ARGS"
[ -n "$_ENV_IMAGE" ]       && IMAGE="$_ENV_IMAGE"
[ -n "$_ENV_CUDA_IMAGE" ]  && CUDA_IMAGE="$_ENV_CUDA_IMAGE"

# Defaults
GPUS="${GPUS:-0}"
BASE_PORT="${BASE_PORT:-8400}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
MODEL_REPO="${MODEL_REPO:-thinkingmachines/Inkling-2-Mini}"
MODEL_DIR="${MODEL_DIR:-$HF_CACHE/Inkling-2-Mini}"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build}"
FOLD_DIR="${FOLD_DIR:-$BUILD_DIR/dspark-fold}"
KPACK_DIR="${KPACK_DIR:-$BUILD_DIR/kpack}"
BIN_DIR="${BIN_DIR:-$BUILD_DIR/bin}"
CFG_DIR="${CFG_DIR:-$BUILD_DIR/cfg}"

SLOTS="${SLOTS:-8}"
MAX_RUNNING="${MAX_RUNNING:-8}"
KV_FP8="${KV_FP8:-0}"
# Optional Frozen-Backbone Target-PHOTON KV compression sidecar (.tpkv, 6.13 MiB):
#   TARGET_PHOTON=/path/to/inkling2_mini_target_photon_c8.tpkv
#   TARGET_PHOTON_PROFILE=lossless|balanced|all8|file
TARGET_PHOTON="${TARGET_PHOTON:-}"
TARGET_PHOTON_PROFILE="${TARGET_PHOTON_PROFILE:-lossless}"
# Optional 3-Branch NSA Paged-KV v2.4 (8x HBM at C=8 / 16x HBM at C=16 across all 8/8 global visits, zero sidecar):
#   NSA_PAGED_KV=1 NSA_CHUNK=8 NSA_TOPK=120 NSA_HOST_GIB=64 NSA_HBM_CACHE_MIB=512
NSA_PAGED_KV="${NSA_PAGED_KV:-0}"
NSA_CHUNK="${NSA_CHUNK:-8}"
NSA_TOPK="${NSA_TOPK:-120}"
NSA_HOST_GIB="${NSA_HOST_GIB:-64}"
NSA_HBM_CACHE_MIB="${NSA_HBM_CACHE_MIB:-512}"
NSA_NO_COARSE="${NSA_NO_COARSE:-0}"
# Optional Bounded AsymKV Tier-2 gist eviction (off by default; O(1) host RAM + HBM cap, lossy past active window):
#   NSA_GIST_BUDGET=512 NSA_ACTIVE_PAGES=32
NSA_GIST_BUDGET="${NSA_GIST_BUDGET:-0}"
NSA_ACTIVE_PAGES="${NSA_ACTIVE_PAGES:-0}"
CHUNK="${CHUNK:-8192}"
LOOKUP="${LOOKUP:-8}"
# PAGES=auto probes each GPU's live VRAM + ECC mode at launch (40G->288, 48G->512, 64G->960, 80G->1408, 96G->1856 BF16).
PAGES="${PAGES:-auto}"
MAX_CTX="${MAX_CTX:-262144}"
# DCTX=auto lets ink-server match MAX_CTX for SWA-only DFlash2 (up to 1,048,576) or 262,144 for global/DSpark.
DCTX="${DCTX:-auto}"
CPUS="${CPUS:-6}"
DFLASH2_DIR="${DFLASH2_DIR:-}"
# AUTO_TUNE=auto uses hardware-keyed gemm-cache/gemm-algos-sm<SM>-<VRAM>g-m<CHUNK>.json (runs ink-tune once per unseen profile).
AUTO_TUNE="${AUTO_TUNE:-auto}"
GEMM_ALGOS="${GEMM_ALGOS:-}"
# Optional inference-time thinking controls (ported from lotar/dunno-engine):
#   AUTO_THINK_LANDING=1: reserve AUTO_ANSWER_RESERVE tokens for the final answer (thinking_budget = max_tokens - reserve)
#   ADAPTIVE_EFFORT=1:    enable engine-native elastic reasoning effort when reasoning_effort is omitted
#                         (explicit reasoning_effort="auto" always activates regardless of this toggle)
#   LOOP_GUARD=1:         detect repeating cycles inside <think> and force a clean close
AUTO_THINK_LANDING="${AUTO_THINK_LANDING:-0}"
AUTO_ANSWER_RESERVE="${AUTO_ANSWER_RESERVE:-4096}"
ADAPTIVE_EFFORT="${ADAPTIVE_EFFORT:-0}"
ADAPTIVE_TIERS="${ADAPTIVE_TIERS:-1024,4096}"
LOOP_GUARD="${LOOP_GUARD:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

IMAGE="${IMAGE:-inkling-cmp-engine:v1.4.0}"
CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:13.0.0-devel-ubuntu24.04}"
CONTAINER_PREFIX="${CONTAINER_PREFIX:-ink-engine-g}"
