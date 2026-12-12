//! Per-request thinking budget, soft landing, loop guard, and adaptive reasoning effort controls.
//!
//! Clean-room Rust types inspired by `lotar/dunno-engine` (patches 0055, 0070, 0078, 0079, 0081)
//! and `ashhart/TensorFold`.

use std::sync::Arc;

/// Engine-native elastic reasoning effort ladder (`reasoning_effort="auto"` or server-wide
/// `--adaptive-effort`).
///
/// The request starts at `tiers[0]` (low budget) and promotes mid-stream before `warn1` (or budget
/// close if `warn1` is empty) whenever zero-overhead live signals indicate active hard reasoning:
/// low DFlash2 head acceptance EMA, backtracking cue hits in the recent 256-token window, or high
/// token NLL (when logprobs are present). Prompt rendering stays pinned to the `max` template so
/// `"auto"` and `"max"` share identical KV prefixes across turns.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveThink {
    /// Strictly ascending thinking-budget tiers ending at the request ceiling (`max_tokens - reserve`).
    pub tiers: Vec<u32>,
    /// Stage-1 check-in percentage of the active tier budget (`0` or `>= 100` disables).
    pub warn1_pct: u32,
    /// Absolute token cap on stage-1 check-in position (`0` disables the cap).
    pub warn1_max: u32,
    /// Stage-2 final wrap-up percentage of the active tier budget (`0` or `>= 100` disables).
    pub warn2_pct: u32,
    /// DFlash2 head acceptance EMA below this promotes to the next tier (normalized to 7-draft scale).
    pub conf_thr: f32,
    /// Chosen-token NLL EMA above this promotes to the next tier (when logprobs are available).
    pub nll_thr: f32,
    /// Backtracking cue hits in the trailing 256-token window at or above this promotes (`0` disables).
    pub cue_thr: u16,
    /// Pre-encoded single-token backtracking cues watched inside an open thinking block.
    pub cues: Arc<[i32]>,
}

impl Default for AdaptiveThink {
    fn default() -> Self {
        Self {
            tiers: Vec::new(),
            warn1_pct: 60,
            warn1_max: 32_768,
            warn2_pct: 85,
            conf_thr: 0.38,
            nll_thr: 0.70,
            cue_thr: 2,
            cues: Arc::from([]),
        }
    }
}

/// Per-request thinking budget, two-stage soft landing, loop guard, and optional adaptive tier ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct ThinkControl {
    /// Token id that opens a thinking block (`<|content_thinking|>`).
    pub think_start: i32,
    /// Token id that closes a thinking block (`<|end_message|>`).
    pub think_end: i32,
    /// Initial thinking budget in generated tokens (`0` disables budget enforcement while allowing `loop_guard`).
    pub think_budget: u32,
    /// Stage-1 check-in note injected inside an open thinking block at `think_warn1_at` tokens.
    pub think_warn1: Arc<[i32]>,
    /// Generated token offset for stage-1 check-in (`0` disables).
    pub think_warn1_at: u32,
    /// Stage-2 final wrap-up note injected inside an open thinking block at `think_warn2_at` tokens.
    pub think_warn2: Arc<[i32]>,
    /// Generated token offset for stage-2 wrap-up (`0` disables).
    pub think_warn2_at: u32,
    /// Closing wrap note followed by `think_end` (`<|end_message|>`), injected at `think_budget` or on loop detection.
    pub think_close: Arc<[i32]>,
    /// Detect repeating token cycles inside an open thinking block and force a clean `think_close`.
    pub loop_guard: bool,
    /// Optional elastic tier ladder for `reasoning_effort="auto"` / `--adaptive-effort`.
    pub adaptive: Option<AdaptiveThink>,
}

impl ThinkControl {
    /// Whether this control can ever intervene (budget or loop guard armed with a non-empty close sequence).
    #[must_use]
    pub fn is_active(&self) -> bool {
        !self.think_close.is_empty() && (self.think_budget > 0 || self.loop_guard)
    }
}
