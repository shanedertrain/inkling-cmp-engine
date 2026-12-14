// Ported from engine/server/tools/ink_server.cpp @ 4171493.
//! The HTTP server: the OpenAI front end of `ink-api` over a back end, bound to loopback.
//!
//! ```text
//! ink-server --model-dir DIR [--host 127.0.0.1] [--port 8407] [--served-model-name inkling-2-mini]
//!            [--max-model-len 262144] [--backend mock|fake|engine] [--mock-delay-ms 20] [--mock-tool-call NAME=ARGS]
//!            [--enable-prompt-tokens-details] [--system-fingerprint S]
//!            [--max-running N] [--session-cap TOKENS] [--kv-pool-tokens TOKENS]
//!            [--gemm-algos FILE [--slots 8] [--kv-pages 256] [--graph-mem-mib 512]
//!             [--draft-fold fold.bin [--draft-ctx 65536] [--spec-trace FILE]]
//!             [--dflash2-dir DIR]] [--step-log FILE]
//! ```
//!
//! `--backend mock` answers every request with a short scripted reasoning block and text block (HTTP and client
//! smoke tests without a GPU), three tokens per step; with `--mock-tool-call NAME=ARGS` (ARGS a JSON object) a prompt
//! that holds no tool result is answered with a call of that tool instead of the text block, so a client completes
//! one tool round trip. `--backend fake` runs the scheduler of `ink-sched` over its `FakeRuntime`: deterministic hash
//! tokens on a virtual clock, no model. `--backend engine` runs the scheduler over the Rust CUDA runtime
//! (`ink-runtime::Engine` through `RuntimeAdapter`, configuration `M4`), built on the scheduler's loop thread. With
//! `--draft-fold` (DSpark) or `--dflash2-dir` (DFlash2) the adapter runs speculative decoding for requests without
//! logprobs (greedy accept, or device-sampled accept for sampled requests); requests with logprobs decode one token per
//! step.
//! Only loopback addresses are accepted (AGENTS hard rule 5). When the back end stops serving (a device failure of the
//! runtime, or a panic on the scheduler's loop: `/health` answers 503 from then on) the server stops taking
//! connections, gives open responses [`SHUTDOWN_GRACE`] to finish (the back end has failed their requests) and exits
//! with status 1.
#![forbid(unsafe_code)]

use std::convert::Infallible;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use ink_api::http::{bind_loopback, router};
use ink_api::{Frontend, Hooks, ServerConfig, ThinkConfig};
use ink_backend::{Backend, MockBackend, Script};
use ink_record::{Component, ComponentName, Identity, Source};
use ink_rt_api::{
    CallRows, DraftConfig, DrafterArch, EngineConfig, Graphs, HeadPrecision, KvPrecision, Runtime, RuntimeError,
    TargetPhotonConfig, TargetPhotonProfile, VerifyWidth,
};
use ink_runtime::RuntimeAdapter;
use ink_sched::{Config, EngineBackend, FakeRuntime};
use ink_text::{Specials, Tokenizer};
use serde_json::json;
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::Notify;
use tracing::Level;

/// How long open streams get to finish after a termination signal.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(10);

/// How often the server checks that the back end still serves.
const HEALTH_POLL: Duration = Duration::from_millis(100);

/// Tokens per step of the mock back end.
const MOCK_GROUP: usize = 3;

/// `--verify-width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum VerifyArg {
    /// Probability-gated width.
    Gated,
    /// Always 8 rows.
    Full,
}

/// `--target-photon-profile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum TargetPhotonProfileArg {
    /// Tier 1 lossless (`0x2a`: Layer 11 visits `g1, g3, g5` = 3/8 global visits compressed).
    Lossless,
    /// Tier 2 balanced (`0x6c`: inner global visits `g2, g3, g5, g6` = 4/8 compressed).
    Balanced,
    /// Experimental all-8 (`0xff`: all 8 global visits compressed).
    All8,
    /// Use the visit mask stored in the `.tpkv` header verbatim.
    File,
}

impl From<TargetPhotonProfileArg> for TargetPhotonProfile {
    fn from(arg: TargetPhotonProfileArg) -> Self {
        match arg {
            TargetPhotonProfileArg::Lossless => Self::Lossless,
            TargetPhotonProfileArg::Balanced => Self::Balanced,
            TargetPhotonProfileArg::All8 => Self::All8,
            TargetPhotonProfileArg::File => Self::File,
        }
    }
}

/// `--drafter-arch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum DrafterArchArg {
    /// Auto-detect from `config.json`.
    Auto,
    /// Standard 5-layer DFlash2 / DFlash2-Global.
    Dflash2,
    /// Target-Anchored PHOTON DFlash2.
    Photon,
}

impl From<DrafterArchArg> for DrafterArch {
    fn from(arg: DrafterArchArg) -> Self {
        match arg {
            DrafterArchArg::Auto => Self::Auto,
            DrafterArchArg::Dflash2 => Self::DFlash2,
            DrafterArchArg::Photon => Self::Photon,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BackendKind {
    /// Scripted replies.
    Mock,
    /// The scheduler over `FakeRuntime` (no model).
    Fake,
    /// The scheduler over the Rust CUDA runtime (`ink_runtime::Engine`).
    Engine,
}

impl BackendKind {
    fn name(self) -> &'static str {
        match self {
            Self::Mock => "mock",
            Self::Fake => "fake",
            Self::Engine => "engine",
        }
    }
}

#[derive(Parser)]
#[command(name = "ink-server", version = ink_record::BUILD_LINE, about = "OpenAI-compatible HTTP server, loopback only")]
struct Cli {
    /// Directory with the model's `tokenizer.json` and `special_tokens_map.json`.
    #[arg(long)]
    model_dir: PathBuf,
    /// Address to bind; only loopback addresses are accepted.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to bind; 0 picks a free one.
    #[arg(long, default_value_t = 8407)]
    port: u16,
    /// `model` in responses; a request naming another model gets HTTP 404.
    #[arg(long, default_value = "inkling-2-mini")]
    served_model_name: String,
    /// Prompt plus output token limit (the model's maximum context is 1,048,576); the scheduler's session cap
    /// defaults to it (clamped by the KV pool).
    #[arg(long, default_value_t = 262_144, value_parser = parse_max_model_len)]
    max_model_len: u32,
    #[arg(long, value_enum, default_value = "mock")]
    backend: BackendKind,
    /// Delay of every step of the mock back end.
    #[arg(long, default_value_t = 20)]
    mock_delay_ms: u64,
    /// Mock back end: answer a prompt without a tool result with a call of tool NAME with arguments ARGS (JSON object).
    #[arg(long, value_name = "NAME=ARGS", value_parser = parse_tool_call)]
    mock_tool_call: Option<(String, String)>,
    /// Report cached prompt tokens in `usage.prompt_tokens_details` (config B: off).
    #[arg(long)]
    enable_prompt_tokens_details: bool,
    #[arg(long, default_value = "ink-srv")]
    system_fingerprint: String,
    /// Concurrent generating sessions of the fake and engine back ends.
    #[arg(long)]
    max_running: Option<u32>,
    /// Prefill cost the scheduler adds to a step while sessions decode, in ms (`ink_sched::Config::stall_budget_ms`,
    /// the interleave rule's budget chunk).
    #[arg(long)]
    stall_budget_ms: Option<f64>,
    /// Largest prefill chunk in rows (`ink_sched::Config::max_chunk`, capped at the runtime's segment limit).
    #[arg(long)]
    prefill_chunk: Option<u32>,
    /// Per-session cap (prompt plus output) of the fake and engine back ends.
    #[arg(long)]
    session_cap: Option<u64>,
    /// KV pool size of the fake and engine back ends, in tokens (the engine's own pages bound it).
    #[arg(long)]
    kv_pool_tokens: Option<u64>,
    /// Constrained decoding: a single mask computation over this many ms fails the request at once
    /// (`ink_sched::Config::mask_ms_hard`); 0 disables the limit.
    #[arg(long, default_value_t = 250.0)]
    mask_ms_hard: f64,
    /// Constrained decoding: the minimum number of mask computations before the mean limit applies
    /// (`ink_sched::Config::mask_budget_min_masks`).
    #[arg(long, default_value_t = 32)]
    mask_budget_min_masks: u32,
    /// Constrained decoding: mean mask computation cost limit, in ms (`ink_sched::Config::mask_ms_mean`); 0 disables the limit.
    #[arg(long, default_value_t = 2.0)]
    mask_ms_mean: f64,
    /// Engine back end: the cuBLASLt pin file, loaded when it exists, written after start-up otherwise.
    #[arg(long)]
    gemm_algos: Option<PathBuf>,
    /// Engine back end: runtime slots (sessions with state on the card).
    #[arg(long, default_value_t = 8)]
    slots: u32,
    /// Engine back end: KV pages of 1,024 tokens on the card.
    #[arg(long, default_value_t = 256)]
    kv_pages: u32,
    /// Engine back end: store global-layer K/V cache in FP8 E4M3 (lossy; halves global KV VRAM and bandwidth; SWA rings stay bf16).
    #[arg(long)]
    kv_fp8: bool,
    /// Engine back end: MoE routed experts per token (`8` or `16`; default `8`).
    #[arg(long, default_value_t = 8)]
    moe_topk: u32,
    /// Engine back end: Frozen-Backbone Target-PHOTON KV sidecar (`.tpkv`, `6.13 MiB`; also via `INK_TARGET_PHOTON`).
    #[arg(long)]
    target_photon: Option<PathBuf>,
    /// Engine back end: Target-PHOTON visit profile (`lossless`, `balanced`, `all8`, `file`; also via
    /// `INK_TARGET_PHOTON_PROFILE`).
    #[arg(long, value_enum)]
    target_photon_profile: Option<TargetPhotonProfileArg>,
    /// Engine back end: enable 3-branch NSA Paged-KV compression (Quest FP8 min/max HBM index + zero-copy PCIe
    /// exact BF16 gather + coarse fallback; also via `INK_NSA_PAGED_KV=1`).
    #[arg(long)]
    nsa_paged_kv: bool,
    /// Engine back end: NSA Paged-KV chunk size (`8` or `16`; default `8` for 8x lossless compression, `16` for 16x).
    #[arg(long, default_value_t = 8)]
    nsa_chunk: u32,
    /// Engine back end: NSA Paged-KV anchor far top-K chunks per KV head (`1..=128`; default `120`).
    #[arg(long, default_value_t = 120)]
    nsa_topk: u32,
    /// Engine back end: NSA Paged-KV pinned host backing RAM ceiling, GiB (default `128`).
    #[arg(long, default_value_t = 128)]
    nsa_host_gib: u32,
    /// Engine back end: NSA Paged-KV persistent GPU HBM hot-chunk cache budget, MiB (default `512`).
    #[arg(long, default_value_t = 512)]
    nsa_hbm_cache_mib: u32,
    /// Engine back end: disable NSA Paged-KV coarse FP8 fallback branch for unselected chunks (ablation).
    #[arg(long)]
    nsa_no_coarse_fallback: bool,
    /// Engine back end: Bounded AsymKV Tier-2 BF16 gist centroids per `(slot, visit, KV head)` (`0` = disabled; `64..=2048` step 64).
    #[arg(long, default_value_t = 0)]
    nsa_gist_budget: u32,
    /// Engine back end: active `1,024`-token exact Quest/host pages retained before eviction into Tier-2 gist (`0` = immediate eviction when `--nsa-gist-budget > 0`).
    #[arg(long, default_value_t = 0)]
    nsa_active_pages: u32,
    /// Engine back end: enable PHOTON-DSA v2 selective exact-tile cold prefill on `--nsa-paged-kv` (off-task middle
    /// tiles run fast 2-branch coarse+sink prefill while front anchor, DSA-selected turns, tail, and all decode stay
    /// full 3-branch exact; also via `INK_NSA_DSA_PREFILL=1`).
    #[arg(long)]
    nsa_dsa_prefill: bool,
    /// Engine back end: PHOTON-DSA v2 leading exact-resolution anchor tokens (`default: 4096`).
    #[arg(long, default_value_t = ink_backend::photon_dsa::DEFAULT_FRONT_EXACT as u32)]
    nsa_dsa_front_exact: u32,
    /// Engine back end: PHOTON-DSA v2 trailing exact-resolution query/tail tokens (`default: 4096`).
    #[arg(long, default_value_t = ink_backend::photon_dsa::DEFAULT_MIN_TAIL as u32)]
    nsa_dsa_min_tail: u32,
    /// Engine back end: PHOTON-DSA v2 exact middle-tile budget (`48`-token tiles upgraded to full 3-branch; `default: 48`).
    #[arg(long, default_value_t = ink_backend::photon_dsa::DEFAULT_BUDGET_TILES as u32)]
    nsa_dsa_budget: u32,
    /// Engine back end: enable PHOTON-DSA v2 exact-page eviction pinning under Bounded AsymKV (`--nsa-gist-budget > 0`;
    /// shorthand for `--nsa-dsa-pin-pages 4`; also via `INK_NSA_DSA_PIN=1`).
    #[arg(long)]
    nsa_dsa_pin: bool,
    /// Engine back end: non-recycled logical `1,024`-token host pages pinned per slot under Bounded AsymKV (`0..=4`;
    /// overrides `--nsa-dsa-pin` when `> 0`).
    #[arg(long, default_value_t = 0)]
    nsa_dsa_pin_pages: u32,
    /// Engine back end: device memory the captured CUDA graphs may hold, MiB; the engine refuses to
    /// start when the KV pages and the drafter leave less than this (plus a fixed headroom) free.
    #[arg(long, default_value_t = ink_rt_api::DEFAULT_GRAPH_MEM >> 20)]
    graph_mem_mib: u64,
    /// Engine back end: folded DSpark drafter weights; speculative decoding (greedy and sampled requests) when set.
    #[arg(long)]
    draft_fold: Option<PathBuf>,
    /// Engine back end: DFlash2 / PHOTON checkpoint directory (`model.safetensors`); speculative decoding
    /// with DFlash2 / PHOTON instead of DSpark when set.
    #[arg(long)]
    draft_dflash2: Option<PathBuf>,
    /// Engine back end: drafter architecture override (`auto`, `dflash2`, `photon`).
    #[arg(long, value_enum, default_value_t = DrafterArchArg::Auto)]
    drafter_arch: DrafterArchArg,
    /// Engine back end: drafter positions per slot (a session speculates while its rows stay below them;
    /// defaults to 262,144 for both `--draft-dflash2` and `--draft-fold`).
    #[arg(long)]
    draft_ctx: Option<u32>,
    /// Engine back end: verify width of a speculating session: `gated` (1 + the leading drafts whose cumulative drafter
    /// probability stays >= 0.7, rounded up to 1 / 2 / 4 / 8 rows) or `full` (always 8 rows, no probability pass).
    #[arg(long, value_enum, default_value_t = VerifyArg::Gated)]
    verify_width: VerifyArg,
    /// Engine back end, gated width: the verify call's rows per session `m` it is rounded up to (`S m` rows over `S`
    /// sessions, the widest sessions widened), a comma list holding 8, or `ragged` (no rounding).
    #[arg(long, default_value = ink_rt_api::VERIFY_CALL_ROWS)]
    verify_call_rows: String,
    /// Engine back end: verbatim n-gram lookup drafts appended after the drafter's 7 drafts (`0` = off, `8` = up to 8
    /// copied tokens, 16-row single-pass verify; overridable via `INK_LOOKUP`).
    #[arg(long, default_value_t = 8)]
    lookup: u32,
    /// Engine back end: minimum backward verbatim match length `m` required to trigger lookup drafts (overridable via
    /// `INK_LOOKUP_MIN`).
    #[arg(long, default_value_t = 8)]
    lookup_min: u32,
    /// Disable 16-node best-first speculative tree verification (`DFlash2` `B=16`, enabled by default for `c <= 4`,
    /// also disableable via `INK_SPEC_TREE=0`).
    #[arg(long, default_value_t = false)]
    no_spec_tree: bool,
    /// Calibration temperature for `DFlash2` `CandidateSelector` tree expansion (default `1.2`).
    #[arg(long, default_value_t = 1.2)]
    spec_tree_temp: f32,
    /// Engine back end: write one JSON line per speculative round (slots, sequences, positions, drafts, accepts).
    #[arg(long)]
    spec_trace: Option<PathBuf>,
    /// Write one JSON line per step and phase (scheduler, runtime) with host timings to this file.
    #[arg(long)]
    step_log: Option<PathBuf>,
    /// Enable two-stage soft thinking-budget landing (`thinking_budget = max_tokens - min(reserve, max_tokens/4)`)
    /// for chat requests that omit `thinking_budget` (also via `INK_AUTO_THINK_LANDING=1`).
    #[arg(long)]
    auto_think_landing: bool,
    /// Minimum answer token headroom reserved by `--auto-think-landing` and `--adaptive-effort`
    /// (also via `INK_AUTO_ANSWER_RESERVE`).
    #[arg(long, default_value_t = 4096)]
    auto_answer_reserve: u32,
    /// Enable engine-native adaptive reasoning effort when `reasoning_effort` is omitted
    /// (also via `INK_ADAPTIVE_EFFORT=1`; explicit `reasoning_effort="auto"` always activates).
    #[arg(long)]
    adaptive_effort: bool,
    /// Comma-separated intermediate adaptive thinking tiers before the request ceiling
    /// (also via `INK_ADAPTIVE_TIERS`).
    #[arg(long, default_value = "1024,4096")]
    adaptive_tiers: String,
    /// DFlash2 head acceptance EMA threshold below which adaptive effort promotes a tier
    /// (also via `INK_ADAPTIVE_CONF_THR`).
    #[arg(long, default_value_t = 0.38)]
    adaptive_conf_thr: f32,
    /// Trailing 256-token backtracking cue count threshold for adaptive effort promotion (`0` disables;
    /// also via `INK_ADAPTIVE_CUE_THR`).
    #[arg(long, default_value_t = 2)]
    adaptive_cue_thr: u16,
    /// Detect repeating token cycles inside `<|content_thinking|>` and force a clean close
    /// (also via `INK_LOOP_GUARD=1`).
    #[arg(long)]
    loop_guard: bool,
    /// Stage-1 thinking check-in percentage of budget (`0` disables; also via `INK_THINK_WARN_PCT`).
    #[arg(long, default_value_t = 60)]
    think_warn_pct: u32,
    /// Absolute token cap on stage-1 check-in offset (`0` disables; also via `INK_THINK_WARN_MAX`).
    #[arg(long, default_value_t = 32_768)]
    think_warn_max: u32,
    /// Stage-2 final wrap-up percentage of budget (`0` disables; also via `INK_THINK_WARN2_PCT`).
    #[arg(long, default_value_t = 85)]
    think_warn2_pct: u32,
}

/// `--max-model-len`: the model's maximum context is the ceiling; 0 is not a limit.
fn parse_max_model_len(s: &str) -> Result<u32, String> {
    let limit = ink_model::dims::MAX_SESSION_TOKENS as u32;
    let n: u32 = s.parse().map_err(|e| format!("not a number: {e}"))?;
    if n == 0 || n > limit {
        return Err(format!(
            "--max-model-len must be in [1, {limit}] (the model's maximum context), got {n}"
        ));
    }
    Ok(n)
}

/// The compiled limit of the drafter in force, as `(drafter name, most positions a session may speculate to)`, or
/// `None` when no drafter is configured. The limit is the RoPE table minus the draft block, and (DFlash2) the
/// global page-table row stride; the construction-time checks stay the single place that enforces it on the device.
fn drafter_compiled_limit(cli: &Cli) -> Option<(&'static str, u32)> {
    if let Some(dir) = cli.draft_dflash2.as_deref() {
        if ink_model::photon::PhotonConfig::try_load(dir).ok().flatten().is_some() {
            let rope = ink_model::dflash2::COS_SIN_POS.saturating_sub(ink_model::dflash2::BLK);
            return Some(("PHOTON", rope as u32));
        }
        if let Ok(cfg) = ink_model::dflash2::DFlash2Config::load(dir) {
            return Some(("DFlash2", cfg.max_compiled_ctx() as u32));
        }
        let rope = ink_model::dflash2::COS_SIN_POS.saturating_sub(ink_model::dflash2::BLK);
        let pages = ink_model::dflash2::GLOBAL_KPT * ink_model::dflash2::GLOBAL_PAGE;
        Some(("DFlash2", rope.min(pages) as u32))
    } else if cli.draft_fold.is_some() {
        Some((
            "DSpark",
            (ink_model::drafter::COS_SIN_POS - ink_model::drafter::BLK) as u32,
        ))
    } else {
        None
    }
}

/// Validates the operator's length flags together; clear start-up errors beat scheduler discovery later.
fn validate_length_flags(cli: &Cli) -> Result<()> {
    // A drafter keeps one compiled context regardless of `--max-model-len`: sessions above it decode one row per
    // step, so the server starts. A `--draft-ctx` above the drafter's own compiled limit can never work and is refused.
    if let Some((name, limit)) = drafter_compiled_limit(cli) {
        let ctx = cli.draft_ctx.unwrap_or(262_144);
        if ctx == 0 {
            anyhow::bail!("--draft-ctx must be at least 1");
        }
        if ctx > limit {
            anyhow::bail!(
                "--draft-ctx ({ctx}) exceeds the {name} drafter's compiled limit ({limit} positions: RoPE table and, for DFlash2, the global page table); the drafter's compiled context is its ceiling, not --max-model-len"
            );
        }
    }

    if let Some(cap) = cli.session_cap {
        if cap == 0 {
            anyhow::bail!("--session-cap must be at least 1");
        }
        if cap > u64::from(cli.max_model_len) {
            anyhow::bail!(
                "--session-cap ({cap}) must not exceed --max-model-len ({}): --session-cap is a lower override, not an upper one",
                cli.max_model_len
            );
        }
    }
    Ok(())
}

/// `NAME=ARGS` of `--mock-tool-call`: a tool name and a JSON object, written back as compact JSON.
fn parse_tool_call(s: &str) -> Result<(String, String), String> {
    let (name, args) = s.split_once('=').ok_or("expected NAME=ARGS")?;
    let args: serde_json::Value = serde_json::from_str(args).map_err(|e| format!("ARGS is not JSON: {e}"))?;
    if name.is_empty() || !args.is_object() {
        return Err("NAME must be non-empty and ARGS a JSON object".to_owned());
    }
    Ok((name.to_owned(), args.to_string()))
}

/// The scripted reply of the mock: a reasoning block and a text block naming the prompt's length, or (with
/// `tool_call`, while the prompt holds no tool result) a reasoning block and a call of that tool.
fn mock_backend(tok: &Arc<Tokenizer>, delay: Duration, tool_call: Option<&(String, String)>) -> Result<MockBackend> {
    let id = |name: &str| -> Result<i32> {
        let id = tok
            .token_id(name)
            .with_context(|| format!("the tokenizer has no {name}"))?;
        Ok(i32::try_from(id)?)
    };
    let (model, thinking, text) = (
        id("<|message_model|>")?,
        id("<|content_thinking|>")?,
        id("<|content_text|>")?,
    );
    let (end, eos) = (id("<|end_message|>")?, id("<|content_model_end_sampling|>")?);
    let (tool_result, invoke) = (id("<|message_tool|>")?, id("<|content_invoke_tool_json|>")?);
    let encode = |s: &str| -> Result<Vec<i32>> {
        tok.encode(s, Specials::Recognize)?
            .into_iter()
            .map(|t| Ok(i32::try_from(t)?))
            .collect()
    };
    let reasoning = encode("Mock back end: no model attached.")?;
    let call = match tool_call {
        Some((name, args)) => {
            let mut ids = vec![model];
            ids.extend(encode(name)?);
            ids.push(invoke);
            ids.extend(encode(&format!(
                r#"{{"name":{},"args":{args}}}"#,
                serde_json::Value::from(name.as_str())
            ))?);
            ids.push(end);
            Some(ids)
        }
        None => None,
    };
    let mock = MockBackend::new();
    let tok = Arc::clone(tok);
    mock.set_generator(move |req| {
        let answer = tok
            .encode(&format!("Prompt had {} tokens.", req.prompt.len()), Specials::Recognize)
            .map(|ids| {
                ids.into_iter()
                    .filter_map(|t| i32::try_from(t).ok())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut all = vec![model, thinking];
        all.extend(&reasoning);
        all.push(end);
        match &call {
            Some(call) if !req.prompt.contains(&tool_result) => all.extend(call),
            _ => {
                all.extend([model, text]);
                all.extend(answer);
                all.push(end);
            }
        }
        all.push(eos);
        Script {
            groups: all.chunks(MOCK_GROUP).map(<[i32]>::to_vec).collect(),
            step_delay: delay,
            first_delay: delay,
            ..Script::default()
        }
    });
    Ok(mock)
}

/// Default prefill chunk for `--backend engine`: 3,072 rows fits in 64 GiB with 504 pages + 8 slots (`3.7 GiB` free),
/// cuts M1 prefill wall time and TTFT p90/p99 (`bench/raw/2026-11-26-prefill-opt/`), and `--prefill-chunk 2048` lowers it.
const DEFAULT_ENGINE_PREFILL_CHUNK: u32 = 3072;

/// The scheduler configuration of the fake and engine back ends.
fn sched_config(cli: &Cli) -> Config {
    let mut cfg = Config {
        slots: cli.slots,
        ..Config::default()
    };
    if let Some(n) = cli.max_running {
        cfg.max_running = n;
    }
    if let Some(ms) = cli.stall_budget_ms {
        cfg.stall_budget_ms = ms;
    }
    let verify_cap = (cli.slots * 16).max(64);
    if matches!(cli.backend, BackendKind::Engine) {
        let rows = cli.prefill_chunk.unwrap_or(DEFAULT_ENGINE_PREFILL_CHUNK);
        cfg.max_chunk = rows;
        cfg.max_prefill_rows = cfg.max_prefill_rows.max(rows);
        cfg.t_max = cfg.t_max.max(rows + verify_cap);
        cfg.cost_prefill_tok_ms = 0.140;
        cfg.cost_attn_ms_per_tok_kkey = 0.00195;
    } else if let Some(rows) = cli.prefill_chunk {
        cfg.max_chunk = rows;
        cfg.max_prefill_rows = cfg.max_prefill_rows.max(rows);
        cfg.t_max = cfg.t_max.max(rows + verify_cap);
    }
    // The session cap defaults to the configured model maximum clamped to the KV pool;
    // --session-cap is the explicit lower override. For `--backend engine`, size the scheduler's
    // pool from `--kv-pages` unless `--kv-pool-tokens` explicitly sets a lower/custom bound.
    let pool = cli.kv_pool_tokens.unwrap_or_else(|| {
        if matches!(cli.backend, BackendKind::Engine) {
            u64::from(cli.kv_pages) * ink_model::dflash2::GLOBAL_PAGE as u64
        } else {
            Config::default().pool_tokens
        }
    });
    cfg.session_cap_tokens = match cli.session_cap {
        Some(cap) => cap,
        None => u64::from(cli.max_model_len).min(pool),
    };
    cfg.pool_tokens = pool;
    cfg.mask_ms_hard = cli.mask_ms_hard;
    cfg.mask_budget_min_masks = cli.mask_budget_min_masks;
    let dsa_cfg = ink_backend::PhotonDsaConfig {
        front_exact: cli.nsa_dsa_front_exact as usize,
        min_tail: cli.nsa_dsa_min_tail as usize,
        budget_tiles: cli.nsa_dsa_budget as usize,
        ..ink_backend::PhotonDsaConfig::default()
    };
    let dsa_on = cli.nsa_dsa_prefill
        || std::env::var("INK_NSA_DSA_PREFILL").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if dsa_on {
        cfg.nsa_dsa = Some(dsa_cfg);
    }
    let dsa_pin_pages = resolve_nsa_dsa_pin_pages(cli);
    if dsa_pin_pages > 0 && cli.nsa_gist_budget > 0 {
        cfg.nsa_dsa_pin = Some(ink_sched::NsaDsaPinConfig {
            chunk_size: cli.nsa_chunk as usize,
            active_pages: cli.nsa_active_pages as usize,
            pin_pages: dsa_pin_pages as usize,
            pin_chunks: ink_backend::photon_dsa::MAX_PIN_CHUNKS,
            dsa: dsa_cfg,
        });
    }
    cfg.mask_ms_mean = cli.mask_ms_mean;
    tracing::info!(
        max_running = cfg.max_running,
        session_cap_tokens = cfg.session_cap_tokens,
        kv_pool_tokens = cfg.pool_tokens,
        mask_ms_hard = cfg.mask_ms_hard,
        mask_budget_min_masks = cfg.mask_budget_min_masks,
        mask_ms_mean = cfg.mask_ms_mean,
        "scheduler limits"
    );
    cfg
}

/// Effective non-recycled host pin pages for PHOTON-DSA Bounded AsymKV eviction pinning (`0..=4`).
fn resolve_nsa_dsa_pin_pages(cli: &Cli) -> u32 {
    if cli.nsa_dsa_pin_pages > 0 {
        cli.nsa_dsa_pin_pages
    } else if cli.nsa_dsa_pin
        || std::env::var("INK_NSA_DSA_PIN").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        ink_backend::photon_dsa::MAX_PIN_PAGES as u32
    } else {
        0
    }
}

/// The session length the engine's memory plan is sized for: the scheduler's effective cap, bounded by the runtime's
/// own pages (as `EngineBackend::spawn` narrows the scheduler to them).
fn engine_max_session_tokens(cli: &Cli, sched: &Config) -> u32 {
    u32::try_from(
        sched
            .session_cap_tokens
            .min(u64::from(cli.kv_pages) * ink_model::dflash2::GLOBAL_PAGE as u64),
    )
    .unwrap_or(ink_model::dims::MAX_SESSION_TOKENS as u32)
}

fn fake_backend(cli: &Cli) -> Result<EngineBackend> {
    Ok(EngineBackend::spawn(sched_config(cli), || {
        Ok::<_, Infallible>(FakeRuntime::default())
    })?)
}

/// Why the engine back end's runtime could not be built.
#[derive(Debug)]
enum StartError {
    /// Drafter or its buffers.
    Drafter(RuntimeError),
    /// The Rust engine.
    Engine(RuntimeError),
}

impl std::fmt::Display for StartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Drafter(e) => write!(f, "drafter: {e}"),
            Self::Engine(e) => write!(f, "engine: {e}"),
        }
    }
}

impl std::error::Error for StartError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Drafter(e) | Self::Engine(e) => Some(e),
        }
    }
}

impl From<RuntimeError> for StartError {
    fn from(e: RuntimeError) -> Self {
        Self::Drafter(e)
    }
}

/// The scheduler over the Rust CUDA runtime: the engine is created on the scheduler's loop thread (bound to that
/// thread). Returns the back end and the runtime's identity.
fn engine_backend(cli: &Cli) -> Result<(EngineBackend, Source)> {
    let gemm_algos = cli
        .gemm_algos
        .clone()
        .context("--backend engine needs --gemm-algos (pinned cuBLASLt algorithms)")?;
    let default_cfg = EngineConfig::default();
    let sched_cfg = sched_config(cli);
    // The engine's memory plan grows with the effective session cap.
    let max_session_tokens = engine_max_session_tokens(cli, &sched_cfg);
    let max_chunk = cli.prefill_chunk.unwrap_or(DEFAULT_ENGINE_PREFILL_CHUNK);
    let verify_cap = (cli.slots * 16).max(128);
    let target_photon = resolve_target_photon(cli)?;
    let nsa_on =
        cli.nsa_paged_kv || std::env::var("INK_NSA_PAGED_KV").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let nsa_kv = if nsa_on {
        if target_photon.is_some() {
            anyhow::bail!("--nsa-paged-kv cannot be combined with --target-photon");
        }
        if let Some(dsa) = &sched_cfg.nsa_dsa {
            tracing::info!(
                min_prompt = dsa.min_prompt_tokens,
                front_exact = dsa.front_exact,
                min_tail = dsa.min_tail,
                budget_tiles = dsa.budget_tiles,
                "NSA PHOTON-DSA v2 selective prefill armed"
            );
        }
        let pin_pages = resolve_nsa_dsa_pin_pages(cli);
        if let Some(pin) = &sched_cfg.nsa_dsa_pin {
            tracing::info!(
                pin_pages = pin.pin_pages,
                pin_chunks = pin.pin_chunks,
                active_pages = pin.active_pages,
                "NSA PHOTON-DSA v2 Bounded AsymKV eviction pinning armed"
            );
        }
        Some(ink_rt_api::NsaKvConfig {
            chunk_size: cli.nsa_chunk,
            topk: cli.nsa_topk,
            host_gib: cli.nsa_host_gib,
            hbm_cache_mib: cli.nsa_hbm_cache_mib,
            coarse_fallback: !cli.nsa_no_coarse_fallback,
            gist_budget: cli.nsa_gist_budget,
            active_pages: cli.nsa_active_pages,
            pin_pages,
        })
    } else {
        None
    };
    if cli.moe_topk != 8 && cli.moe_topk != 16 {
        anyhow::bail!("--moe-topk must be 8 or 16, got {}", cli.moe_topk);
    }
    let config = EngineConfig {
        model_dir: cli.model_dir.clone(),
        gemm_algos,
        max_slots: cli.slots,
        num_pages: cli.kv_pages,
        t_max: max_chunk.max(verify_cap) + verify_cap,
        max_chunk,
        logit_rows_max: verify_cap,
        graphs: Graphs::On,
        graph_mem: cli.graph_mem_mib << 20,
        kv_fp8: cli.kv_fp8,
        moe_topk: cli.moe_topk,
        max_session_tokens,
        target_photon,
        nsa_kv,
        ..default_cfg
    };
    let call_rows = CallRows::parse(&cli.verify_call_rows).map_err(|e| anyhow::anyhow!("{e}"))?;
    let verify = match cli.verify_width {
        VerifyArg::Gated => VerifyWidth::Gated(call_rows),
        VerifyArg::Full => VerifyWidth::Full,
    };
    let lookup = std::env::var("INK_LOOKUP")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(cli.lookup);
    let lookup_min = std::env::var("INK_LOOKUP_MIN")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(cli.lookup_min);
    let draft = if let Some(dflash2_dir) = cli.draft_dflash2.clone() {
        let photon_cfg = ink_model::photon::PhotonConfig::try_load(&dflash2_dir)
            .with_context(|| format!("reading PHOTON config in {}", dflash2_dir.display()))?;
        let default_ctx = if photon_cfg.is_some() {
            262_144
        } else {
            let df2_cfg = ink_model::dflash2::DFlash2Config::load(&dflash2_dir)
                .with_context(|| format!("reading DFlash2 config in {}", dflash2_dir.display()))?;
            if df2_cfg.has_global() {
                ink_model::dflash2::GLOBAL_DEFAULT_CTX
            } else {
                max_session_tokens.max(262_144)
            }
        };
        Some(DraftConfig {
            model_dir: cli.model_dir.clone(),
            fold_bin: PathBuf::new(),
            dflash2_dir: Some(dflash2_dir),
            drafter_arch: cli.drafter_arch.into(),
            sessions: cli.slots,
            max_ctx: cli.draft_ctx.unwrap_or(default_ctx),
            head: HeadPrecision::Int8,
            global_kv: KvPrecision::Bf16,
            verify,
            lookup,
            lookup_min,
            spec_tree: !cli.no_spec_tree && !std::env::var("INK_SPEC_TREE").is_ok_and(|v| v == "0"),
            spec_tree_temp_x1000: (cli.spec_tree_temp * 1000.0).round() as u32,
        })
    } else {
        let dspark_kv = if std::env::var("INK_DSPARK_KV_BF16").is_ok_and(|v| v != "0") {
            KvPrecision::Bf16
        } else {
            KvPrecision::E4m3
        };
        cli.draft_fold.clone().map(|fold_bin| DraftConfig {
            model_dir: cli.model_dir.clone(),
            fold_bin,
            dflash2_dir: None,
            drafter_arch: cli.drafter_arch.into(),
            sessions: cli.slots,
            max_ctx: cli.draft_ctx.unwrap_or(262_144),
            head: HeadPrecision::Int8,
            global_kv: dspark_kv,
            verify,
            lookup,
            lookup_min,
            spec_tree: false,
            spec_tree_temp_x1000: 1200,
        })
    };
    let trace = cli
        .spec_trace
        .as_ref()
        .map(|p| File::create(p).with_context(|| format!("creating {}", p.display())))
        .transpose()?;
    let (id_tx, id_rx) = std::sync::mpsc::sync_channel(1);
    tracing::info!(max_session_tokens, "engine memory plan");
    let backend = EngineBackend::spawn(sched_cfg, move || {
        let rt = ink_runtime::Engine::new(&config).map_err(StartError::Engine)?;
        tracing::info!(runtime = ?rt.identity(), "Rust engine ready");
        let _ = id_tx.send(rt.identity());
        let rt: Box<dyn Runtime> = Box::new(rt);
        let adapter = match &draft {
            Some(d) => RuntimeAdapter::with_drafter(rt, &config, d, trace)?,
            None => RuntimeAdapter::new(rt, &config),
        };
        if let Some(d) = &draft {
            tracing::info!(
                speculates_below = d.max_ctx,
                "sessions speculate while their rows stay below position {} (the drafter's compiled positions)",
                d.max_ctx
            );
        }
        tracing::info!(drafter = ?draft, "runtime adapter ready");
        Ok::<_, StartError>(adapter)
    })?;
    let identity = id_rx.recv().context("the runtime library reported no identity")?;
    Ok((backend, identity))
}

fn env_bool(key: &str) -> Option<bool> {
    let v = std::env::var(key).ok()?;
    match v.trim() {
        "1" | "true" | "TRUE" | "yes" | "on" => Some(true),
        "0" | "false" | "FALSE" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn resolve_target_photon(cli: &Cli) -> Result<Option<TargetPhotonConfig>> {
    let path = cli.target_photon.clone().or_else(|| {
        std::env::var("INK_TARGET_PHOTON")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });
    let Some(path) = path else {
        return Ok(None);
    };
    let profile = if let Some(p) = cli.target_photon_profile {
        p.into()
    } else if let Ok(raw) = std::env::var("INK_TARGET_PHOTON_PROFILE") {
        let s = raw.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("lossless") {
            TargetPhotonProfile::Lossless
        } else if s.eq_ignore_ascii_case("balanced") {
            TargetPhotonProfile::Balanced
        } else if s.eq_ignore_ascii_case("all8") {
            TargetPhotonProfile::All8
        } else if s.eq_ignore_ascii_case("file") {
            TargetPhotonProfile::File
        } else {
            anyhow::bail!("invalid INK_TARGET_PHOTON_PROFILE={s:?} (expected lossless, balanced, all8, or file)");
        }
    } else {
        TargetPhotonProfile::Lossless
    };
    Ok(Some(TargetPhotonConfig { path, profile }))
}

fn parse_tiers(spec: &str) -> Vec<u32> {
    spec.split(',')
        .filter_map(|p| p.trim().parse::<u32>().ok())
        .filter(|&v| v > 0)
        .collect()
}

/// Resolves server-wide thinking controls from CLI flags and `INK_*` environment variables.
fn build_think_config(cli: &Cli) -> ThinkConfig {
    let mut cfg = ThinkConfig {
        auto_think_landing: env_bool("INK_AUTO_THINK_LANDING").unwrap_or(cli.auto_think_landing),
        auto_answer_reserve: std::env::var("INK_AUTO_ANSWER_RESERVE")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(cli.auto_answer_reserve),
        adaptive_effort: env_bool("INK_ADAPTIVE_EFFORT").unwrap_or(cli.adaptive_effort),
        adaptive_tiers: parse_tiers(
            &std::env::var("INK_ADAPTIVE_TIERS").unwrap_or_else(|_| cli.adaptive_tiers.clone()),
        ),
        adaptive_conf_thr: std::env::var("INK_ADAPTIVE_CONF_THR")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v.is_finite() && v > 0.0 && v < 1.0)
            .unwrap_or(cli.adaptive_conf_thr),
        adaptive_cue_thr: std::env::var("INK_ADAPTIVE_CUE_THR")
            .ok()
            .and_then(|v| v.trim().parse::<u16>().ok())
            .unwrap_or(cli.adaptive_cue_thr),
        loop_guard: env_bool("INK_LOOP_GUARD").unwrap_or(cli.loop_guard),
        think_warn1_pct: std::env::var("INK_THINK_WARN_PCT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(cli.think_warn_pct),
        think_warn1_max: std::env::var("INK_THINK_WARN_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(cli.think_warn_max),
        think_warn2_pct: std::env::var("INK_THINK_WARN2_PCT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(cli.think_warn2_pct),
        ..ThinkConfig::default()
    };
    if let Ok(v) = std::env::var("INK_ADAPTIVE_NLL_THR")
        && let Ok(n) = v.trim().parse::<f32>()
        && n.is_finite()
        && n > 0.0
    {
        cfg.adaptive_nll_thr = n;
    }
    if let Ok(v) = std::env::var("INK_THINK_WARN") {
        cfg.think_warn1_text = if v == "0" { String::new() } else { v };
    }
    if let Ok(v) = std::env::var("INK_THINK_WARN2") {
        cfg.think_warn2_text = if v == "0" { String::new() } else { v };
    }
    if let Ok(v) = std::env::var("INK_THINK_WRAP") {
        cfg.think_wrap_text = if v == "0" { String::new() } else { v };
    }
    cfg
}

/// The body of `/version`: the build line and the identity of the process (`ink-record`). `runtime` is the model
/// runtime's identity; `None` without one (mock and fake back ends: the entry is then this build).
fn version_body(kind: BackendKind, runtime: Option<Source>) -> Result<String> {
    let this = Source::this_build();
    let mut others = vec![(ComponentName::Frontend, Component::Source(this.clone()))];
    if !matches!(kind, BackendKind::Mock) {
        others.push((ComponentName::Scheduler, Component::Source(this.clone())));
    }
    // M1: Rust front end and scheduler without a model runtime (the runtime entry is this build); M3: Rust front end
    // and scheduler over the C++ runtime through ink_rt.h
    let (runtime, config) = match runtime {
        Some(rt) => (rt, "M3"),
        None => (this, "M1"),
    };
    let identity = Identity::new(runtime, config, others);
    identity.validate()?;
    Ok(json!({"version": ink_record::BUILD_LINE, "backend": kind.name(), "identity": identity}).to_string())
}

/// Logs at INFO to stderr; with `step_log`, the per-step timing events (target `ink_step`, DEBUG) as JSON lines to
/// that file.
fn init_logging(step_log: Option<&Path>) -> Result<()> {
    use tracing_subscriber::filter::{LevelFilter, Targets};
    use tracing_subscriber::prelude::*;
    let stderr = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .with_filter(LevelFilter::INFO);
    let steps = match step_log {
        Some(path) => {
            let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
            Some(
                tracing_subscriber::fmt::layer()
                    .json()
                    .with_writer(Mutex::new(file))
                    .with_filter(Targets::new().with_target("ink_step", Level::DEBUG)),
            )
        }
        None => None,
    };
    tracing_subscriber::registry().with(stderr).with(steps).init();
    Ok(())
}

/// Why the server stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    /// SIGINT or SIGTERM.
    Signal,
    /// The back end stopped serving.
    BackendDown,
}

/// Resolves once `backend` stops serving.
async fn backend_down(backend: &dyn Backend) {
    while backend.healthy() {
        tokio::time::sleep(HEALTH_POLL).await;
    }
}

/// Resolves on SIGINT or SIGTERM.
async fn termination() -> Result<()> {
    let mut term = signal(SignalKind::terminate())?;
    let mut int = signal(SignalKind::interrupt())?;
    tokio::select! {
        _ = term.recv() => {}
        _ = int.recv() => {}
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    validate_length_flags(&cli)?;
    init_logging(cli.step_log.as_deref())?;
    tracing::info!("ink-server {}", ink_record::BUILD_LINE);
    let listener = bind_loopback(&cli.host, cli.port).await?;
    let addr = listener.local_addr()?;
    let tok = Arc::new(Tokenizer::load(&cli.model_dir).context("loading the tokenizer")?);
    // The effective session cap: the configured one, narrowed by the runtime's KV pool (the mock
    // back end has no scheduler and keeps the configured value).
    let (backend, vocab_size, runtime, effective_cap): (Arc<dyn Backend>, _, _, u64) = match cli.backend {
        BackendKind::Mock => {
            let mock = mock_backend(
                &tok,
                Duration::from_millis(cli.mock_delay_ms),
                cli.mock_tool_call.as_ref(),
            )?;
            (Arc::new(mock), None, None, u64::from(cli.max_model_len))
        }
        BackendKind::Fake => {
            let fake = fake_backend(&cli)?;
            tracing::info!(caps = ?fake.caps(), "scheduler running over FakeRuntime");
            let vocab = fake.caps().vocab;
            let cap = fake.session_cap();
            (Arc::new(fake), Some(vocab), None, cap)
        }
        BackendKind::Engine => {
            let (engine, identity) = engine_backend(&cli)?;
            tracing::info!(caps = ?engine.caps(), "scheduler running over the Rust engine runtime");
            let vocab = engine.caps().vocab;
            let cap = engine.session_cap();
            (Arc::new(engine), Some(vocab), Some(identity), cap)
        }
    };
    let think = build_think_config(&cli);
    if think.auto_think_landing || think.adaptive_effort || think.loop_guard {
        tracing::info!(
            auto_think_landing = think.auto_think_landing,
            auto_answer_reserve = think.auto_answer_reserve,
            adaptive_effort = think.adaptive_effort,
            adaptive_tiers = ?think.adaptive_tiers,
            adaptive_conf_thr = think.adaptive_conf_thr,
            adaptive_cue_thr = think.adaptive_cue_thr,
            loop_guard = think.loop_guard,
            think_warn1_pct = think.think_warn1_pct,
            think_warn1_max = think.think_warn1_max,
            think_warn2_pct = think.think_warn2_pct,
            "inference-time thinking controls active"
        );
    }
    let cfg = ServerConfig {
        served_model_name: cli.served_model_name.clone(),
        model_dir: cli.model_dir.clone(),
        max_model_len: u32::try_from(effective_cap).unwrap_or(ink_model::dims::MAX_SESSION_TOKENS as u32),
        prompt_tokens_details: cli.enable_prompt_tokens_details,
        system_fingerprint: cli.system_fingerprint.clone(),
        vocab_size,
        think,
        ..ServerConfig::default()
    };
    let fe = Frontend::new(tok, cfg, Arc::clone(&backend), Hooks::default())?;
    let app = router(Arc::new(fe), version_body(cli.backend, runtime)?);
    tracing::info!(
        "{} listening on http://{addr} (backend {})",
        cli.served_model_name,
        cli.backend.name()
    );

    let stop = Arc::new(Notify::new());
    let server = axum::serve(listener, app).with_graceful_shutdown({
        let stop = Arc::clone(&stop);
        async move { stop.notified().await }
    });
    let cause = std::sync::OnceLock::new();
    let drain = async {
        let why = tokio::select! {
            t = termination() => { t?; Stop::Signal }
            () = backend_down(backend.as_ref()) => Stop::BackendDown,
        };
        cause.get_or_init(|| why);
        match why {
            Stop::Signal => tracing::info!("terminating: waiting up to {SHUTDOWN_GRACE:?} for open streams"),
            Stop::BackendDown => tracing::error!(
                "the back end stopped serving: closing, waiting up to {SHUTDOWN_GRACE:?} for open responses, then exit 1"
            ),
        }
        stop.notify_one();
        tokio::time::sleep(SHUTDOWN_GRACE).await;
        tracing::warn!("open streams cut");
        Ok::<_, anyhow::Error>(())
    };
    tokio::select! {
        served = server => served.context("serving")?,
        drained = drain => drained?,
    }
    if cause.get() == Some(&Stop::BackendDown) {
        anyhow::bail!("the back end stopped serving (device failure or scheduler panic: see the log above)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Cli, engine_max_session_tokens, parse_tool_call, sched_config};
    use clap::Parser;

    fn cli(args: &[&str]) -> Cli {
        Cli::parse_from(
            std::iter::once("ink-server")
                .chain(args.iter().copied())
                .chain(["--model-dir", "/model"]),
        )
    }

    #[test]
    fn engine_memory_plan_follows_the_effective_session_cap() {
        // default unchanged
        let c = cli(&[]);
        assert_eq!(engine_max_session_tokens(&c, &sched_config(&c)), 262_144);
        // the model maximum reaches the plan when the pool allows it
        let c = cli(&[
            "--backend",
            "engine",
            "--max-model-len",
            "1048576",
            "--kv-pages",
            "1024",
        ]);
        assert_eq!(engine_max_session_tokens(&c, &sched_config(&c)), 1_048_576);
        // a lower --session-cap override reaches it
        let c = cli(&[
            "--backend",
            "engine",
            "--max-model-len",
            "1048576",
            "--session-cap",
            "300000",
            "--kv-pages",
            "1024",
        ]);
        assert_eq!(engine_max_session_tokens(&c, &sched_config(&c)), 300_000);
        // a KV pool below the model maximum clamps it
        let c = cli(&[
            "--backend",
            "engine",
            "--max-model-len",
            "1048576",
            "--kv-pool-tokens",
            "65536",
            "--kv-pages",
            "1024",
        ]);
        assert_eq!(engine_max_session_tokens(&c, &sched_config(&c)), 65_536);
        // the runtime's own pages clamp it too
        let c = cli(&["--backend", "engine", "--max-model-len", "1048576", "--kv-pages", "512"]);
        assert_eq!(engine_max_session_tokens(&c, &sched_config(&c)), 524_288);
    }

    #[test]
    fn draft_ctx_above_the_drafter_compiled_limit_is_refused() {
        use super::validate_length_flags;
        // SWA-only DFlash2 scales to 1M (1,048,576); DSpark is bounded at 270,328.
        for (drafter, args) in [
            ("DFlash2-SWA", vec!["--draft-dflash2", "/df2", "--draft-ctx", "1048577"]),
            ("DSpark", vec!["--draft-fold", "/fold.bin", "--draft-ctx", "270329"]),
        ] {
            let c = cli(&args);
            let err = validate_length_flags(&c)
                .expect_err(&format!("{drafter} limit"))
                .to_string();
            assert!(err.contains("--draft-ctx"), "{drafter}: {err}");
            assert!(err.contains("compiled limit"), "{drafter}: {err}");
        }
        // Hybrid global DFlash2 stays bounded at 262,200 (RoPE + GLOBAL_KPT).
        let tmp_glob = std::env::temp_dir().join(format!("ink-df2-glob-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_glob).unwrap();
        std::fs::write(
            tmp_glob.join("config.json"),
            r#"{"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention","sliding_attention"]}"#,
        )
        .unwrap();
        let glob_str = tmp_glob.to_string_lossy().into_owned();
        let c = cli(&["--draft-dflash2", &glob_str, "--draft-ctx", "262201"]);
        let err = validate_length_flags(&c).expect_err("DFlash2-Global limit").to_string();
        assert!(err.contains("--draft-ctx") && err.contains("compiled limit"), "{err}");
        let c = cli(&["--draft-dflash2", &glob_str, "--draft-ctx", "262200"]);
        validate_length_flags(&c).expect("DFlash2-Global at its compiled limit");
        let _ = std::fs::remove_dir_all(&tmp_glob);

        // at the compiled limit is fine
        let c = cli(&["--draft-dflash2", "/df2", "--draft-ctx", "1048576"]);
        validate_length_flags(&c).expect("DFlash2 SWA at 1M compiled limit");
        let c = cli(&["--draft-fold", "/fold.bin", "--draft-ctx", "270328"]);
        validate_length_flags(&c).expect("DSpark at its compiled limit");
        // the default is within the compiled limit
        let c = cli(&["--draft-fold", "/fold.bin"]);
        validate_length_flags(&c).expect("default draft ctx");
        // zero is refused
        let c = cli(&["--draft-fold", "/fold.bin", "--draft-ctx", "0"]);
        assert!(
            validate_length_flags(&c)
                .unwrap_err()
                .to_string()
                .contains("--draft-ctx"),
            "zero draft ctx"
        );
        // --max-model-len above the drafter's positions starts: sessions past it decode one row
        let c = cli(&[
            "--backend",
            "engine",
            "--max-model-len",
            "1048576",
            "--draft-fold",
            "/fold.bin",
        ]);
        validate_length_flags(&c).expect("max-model-len above the drafter's positions starts");
    }

    #[test]
    fn sched_config_honors_16_slots_and_large_kv_pool() {
        let c = cli(&[
            "--backend",
            "engine",
            "--slots",
            "16",
            "--max-running",
            "16",
            "--kv-pages",
            "2528",
            "--max-model-len",
            "1048576",
        ]);
        let s = sched_config(&c);
        assert_eq!(s.slots, 16);
        assert_eq!(s.max_running, 16);
        assert_eq!(s.pool_tokens, 2528 * 1024);
        assert_eq!(s.session_cap_tokens, 1_048_576);
        assert_eq!(engine_max_session_tokens(&c, &s), 1_048_576);
    }

    #[test]
    fn think_cli_flags_populate_think_config() {
        let c = cli(&[]);
        let d = super::build_think_config(&c);
        assert!(!d.auto_think_landing);
        assert!(!d.adaptive_effort);
        assert!(!d.loop_guard);
        assert_eq!(d.auto_answer_reserve, 4096);
        assert_eq!(d.adaptive_tiers, vec![1024, 4096]);

        let c = cli(&[
            "--auto-think-landing",
            "--auto-answer-reserve",
            "2048",
            "--adaptive-effort",
            "--adaptive-tiers",
            "512,2048,8192",
            "--adaptive-conf-thr",
            "0.42",
            "--adaptive-cue-thr",
            "3",
            "--loop-guard",
            "--think-warn-pct",
            "55",
            "--think-warn2-pct",
            "80",
        ]);
        let t = super::build_think_config(&c);
        assert!(t.auto_think_landing);
        assert_eq!(t.auto_answer_reserve, 2048);
        assert!(t.adaptive_effort);
        assert_eq!(t.adaptive_tiers, vec![512, 2048, 8192]);
        assert!((t.adaptive_conf_thr - 0.42).abs() < 1e-6);
        assert_eq!(t.adaptive_cue_thr, 3);
        assert!(t.loop_guard);
        assert_eq!(t.think_warn1_pct, 55);
        assert_eq!(t.think_warn2_pct, 80);
    }

    #[test]
    fn mock_tool_call_flag_takes_a_name_and_a_json_object() {
        assert_eq!(
            parse_tool_call(r#"bash={"command": "echo hi"}"#),
            Ok(("bash".to_owned(), r#"{"command":"echo hi"}"#.to_owned()))
        );
        for bad in ["bash", r#"={"a":1}"#, "bash=[1]", "bash={", "bash=5"] {
            assert!(parse_tool_call(bad).is_err(), "{bad}");
        }
    }
}
