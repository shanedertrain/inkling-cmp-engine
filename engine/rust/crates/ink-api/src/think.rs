//! Thinking-budget, two-stage soft landing, loop guard, and adaptive reasoning effort configuration
//! and request-level planner for `/v1/chat/completions`.
//!
//! Clean-room Rust port of the inference-time controls from `lotar/dunno-engine`
//! (patches 0055, 0070, 0078, 0079, 0081) and `ashhart/TensorFold`.

use std::sync::Arc;

use ink_backend::{AdaptiveThink, ThinkControl};
use ink_text::{SpecialIds, Specials, Tokenizer};

/// Default stage-1 check-in note injected inside an open thinking block (`0081`: general coding/tool wording).
pub const DEFAULT_THINK_WARN1: &str = "\n\n(Note to self: over half my thinking budget is used. Stay focused on the most promising approach without restarting dead-end paths, and work steadily toward the final answer or the next tool call.)\n\n";

/// Default stage-2 final wrap-up note injected inside an open thinking block (`0081`).
pub const DEFAULT_THINK_WARN2: &str = "\n\n(Note to self: most of my thinking budget is used. No new alternatives and no re-checking from here: commit to the clearest approach from the work above and wrap up for the final answer or the next tool call in a few lines.)\n\n";

/// Default wrap note emitted right before `<|end_message|>` when the thinking budget or loop guard fires (`0081`).
pub const DEFAULT_THINK_WRAP: &str = "\n\nThat is my thinking budget. I stop deliberating here, commit to the approach above, and now give my response directly and completely: the final answer or the next tool call, with no second-guessing.\n";

/// Default single-token backtracking cues watched by engine-native `reasoning_effort="auto"` (`0079`).
pub const DEFAULT_ADAPTIVE_CUES: &[&str] = &[
    "Wait",
    " Wait",
    "wait",
    " wait",
    "Actually",
    " Actually",
    "Hmm",
    " Hmm",
    "However",
    " However",
    "Alternatively",
    " Alternatively",
    "Check",
    " Check",
    "Verify",
    " Verify",
    "wrong",
    " wrong",
    "mistake",
    " mistake",
    "careful",
    " careful",
    "recheck",
    " recheck",
    "contradiction",
    " contradiction",
    "Hold",
    " Hold",
];

/// Server-wide thinking-budget, soft-landing, loop-guard, and adaptive-effort settings.
///
/// Defaults keep all server-wide interventions off so existing API callers and config-B replay tests
/// remain bit-exact; explicit per-request `thinking_budget` and `reasoning_effort="auto"` work out of the box.
#[derive(Clone, Debug)]
pub struct ThinkConfig {
    /// Opt-in two-stage soft landing for OpenAI requests sending `max_tokens` without `thinking_budget` (`0070`/`0078`).
    pub auto_think_landing: bool,
    /// Minimum answer headroom reserved when `auto_think_landing` or `adaptive_effort` computes `ceiling = max_tokens - reserve`.
    pub auto_answer_reserve: u32,
    /// Enable engine-native elastic reasoning effort when `reasoning_effort` is omitted (`0079`).
    /// Explicit `reasoning_effort="auto"` always activates adaptive effort regardless of this flag.
    pub adaptive_effort: bool,
    /// Chat-template reasoning effort rendered for `reasoning_effort="auto"` (default `0.99` == `"max"`,
    /// guaranteeing bit-exact KV prefix invariance between `"auto"` and `"max"`).
    pub adaptive_template_effort: f64,
    /// Intermediate adaptive thinking budget tiers before the request ceiling (default `[1024, 4096]`).
    pub adaptive_tiers: Vec<u32>,
    /// DFlash2 head acceptance EMA threshold below which adaptive effort promotes (default `0.38`).
    pub adaptive_conf_thr: f32,
    /// Chosen-token NLL EMA threshold above which adaptive effort promotes (default `0.70`).
    pub adaptive_nll_thr: f32,
    /// Trailing 256-token backtracking cue count at or above which adaptive effort promotes (default `2`; `0` disables).
    pub adaptive_cue_thr: u16,
    /// Detect repeating cycles inside `<|content_thinking|>` and force a clean `think_close`.
    pub loop_guard: bool,
    /// Stage-1 check-in percentage of thinking budget (`0` or `>= 100` disables; default `60`).
    pub think_warn1_pct: u32,
    /// Absolute token cap on stage-1 check-in offset (`0` disables cap; default `32_768`).
    pub think_warn1_max: u32,
    /// Stage-2 final wrap-up percentage of thinking budget (`0` or `>= 100` disables; default `85`).
    pub think_warn2_pct: u32,
    /// Stage-1 check-in prose (empty disables stage-1 note).
    pub think_warn1_text: String,
    /// Stage-2 wrap-up prose (empty disables stage-2 note).
    pub think_warn2_text: String,
    /// Closing wrap prose written right before `<|end_message|>` (empty writes bare `<|end_message|>`).
    pub think_wrap_text: String,
}

impl Default for ThinkConfig {
    fn default() -> Self {
        Self {
            auto_think_landing: false,
            auto_answer_reserve: 4096,
            adaptive_effort: false,
            adaptive_template_effort: 0.99,
            adaptive_tiers: vec![1024, 4096],
            adaptive_conf_thr: 0.38,
            adaptive_nll_thr: 0.70,
            adaptive_cue_thr: 2,
            loop_guard: false,
            think_warn1_pct: 60,
            think_warn1_max: 32_768,
            think_warn2_pct: 85,
            think_warn1_text: DEFAULT_THINK_WARN1.to_owned(),
            think_warn2_text: DEFAULT_THINK_WARN2.to_owned(),
            think_wrap_text: DEFAULT_THINK_WRAP.to_owned(),
        }
    }
}

/// Pre-encoded tokenizer artifacts cached once on [`crate::Frontend`].
#[derive(Clone, Debug)]
pub(crate) struct EncodedThink {
    pub think_start: i32,
    pub think_end: i32,
    pub warn1: Arc<[i32]>,
    pub warn2: Arc<[i32]>,
    pub close: Arc<[i32]>,
    pub cues: Arc<[i32]>,
}

impl EncodedThink {
    pub(crate) fn from_tokenizer(tok: &Tokenizer, ids: &SpecialIds, cfg: &ThinkConfig) -> Self {
        let encode_ids = |text: &str| -> Vec<i32> {
            if text.is_empty() {
                return Vec::new();
            }
            tok.encode(text, Specials::Literal)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|id| i32::try_from(id).ok())
                .collect()
        };
        let think_start = i32::try_from(ids.content_thinking).unwrap_or(i32::MAX);
        let think_end = i32::try_from(ids.end_message).unwrap_or(i32::MAX);
        let warn1: Arc<[i32]> = Arc::from(encode_ids(&cfg.think_warn1_text));
        let warn2: Arc<[i32]> = Arc::from(encode_ids(&cfg.think_warn2_text));
        let mut close_vec = encode_ids(&cfg.think_wrap_text);
        close_vec.push(think_end);
        let close: Arc<[i32]> = Arc::from(close_vec);
        let mut cue_ids = Vec::new();
        for &word in DEFAULT_ADAPTIVE_CUES {
            let enc = encode_ids(word);
            if enc.len() == 1 && !cue_ids.contains(&enc[0]) {
                cue_ids.push(enc[0]);
            }
        }
        Self {
            think_start,
            think_end,
            warn1,
            warn2,
            close,
            cues: Arc::from(cue_ids),
        }
    }
}

/// Soft thinking-budget landing (`0070` + `0078`): reserves at least `min(reserve_cfg, max_tokens / 4)`
/// tokens for the final answer when `max_tokens >= 1024`, without clamping `answer_max` below remaining `max_tokens`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoLanding {
    /// Computed thinking budget (`max_tokens - reserve`).
    pub budget: u32,
    /// Minimum answer reserve (`max(1, min(reserve_cfg, max_tokens / 4))`).
    pub reserve: u32,
}

/// Computes `(budget, reserve)` for soft thinking landing (`None` when `max_tokens < 1024`).
#[must_use]
pub fn auto_think_landing(max_tokens: u32, reserve_cfg: u32) -> Option<AutoLanding> {
    if max_tokens < 1024 {
        return None;
    }
    let quarter = max_tokens / 4;
    let reserve_eff = if reserve_cfg > 0 { reserve_cfg } else { 4096 };
    let reserve = reserve_eff.min(quarter).max(1);
    Some(AutoLanding {
        budget: max_tokens - reserve,
        reserve,
    })
}

/// Builds a strictly ascending adaptive thinking-budget tier ladder ending at `ceiling = max_tokens - reserve`
/// (min intermediate tier `512`, up to 4 tiers total), clamping an optional `adaptive_min_budget` floor into
/// `[tiers[0], ceiling]` (`0079`).
#[must_use]
pub fn build_adaptive_tiers(
    max_tokens: u32,
    reserve_cfg: u32,
    configured_tiers: &[u32],
    min_budget: Option<u32>,
) -> Option<Vec<u32>> {
    const MAX_TIERS: usize = 4;
    let ceiling = auto_think_landing(max_tokens, reserve_cfg)?.budget;
    let mut tiers = Vec::with_capacity(MAX_TIERS);
    for &t in configured_tiers {
        if tiers.len() + 1 >= MAX_TIERS {
            break;
        }
        if t < 512 || t >= ceiling {
            continue;
        }
        if tiers.last().is_some_and(|&prev| t <= prev) {
            continue;
        }
        tiers.push(t);
    }
    tiers.push(ceiling);
    if let Some(mb) = min_budget.filter(|&v| v > 0) {
        let floor = mb.max(tiers[0]).min(ceiling);
        let mut raised = Vec::with_capacity(MAX_TIERS);
        raised.push(floor);
        for &t in &tiers {
            if t > floor && raised.len() < MAX_TIERS {
                raised.push(t);
            }
        }
        tiers = raised;
    }
    Some(tiers)
}

/// Per-request thinking overrides parsed from `/v1/chat/completions`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RequestThinkOverrides {
    pub thinking_budget: Option<u32>,
    pub adaptive_min_budget: Option<u32>,
    pub thinking_warn_at: Option<u32>,
    pub thinking_warn2_at: Option<u32>,
    pub adaptive_mode: bool,
    pub think_off: bool,
}

/// Computes stage-1 and stage-2 warning offsets for a budget (`budget >= 512`).
pub(crate) fn compute_warn_offsets(
    budget: u32,
    warn1_len: usize,
    warn2_len: usize,
    cfg: &ThinkConfig,
    override_w1: Option<u32>,
    override_w2: Option<u32>,
) -> (u32, u32) {
    if budget < 512 {
        return (0, 0);
    }
    let b = u64::from(budget);
    let w1_len = u64::try_from(warn1_len).unwrap_or(u64::MAX);
    let w2_len = u64::try_from(warn2_len).unwrap_or(u64::MAX);
    let mut w1_at = 0u32;
    let mut w1_end = 0u64;
    if w1_len > 0 {
        let candidate = if let Some(ov) = override_w1 {
            u64::from(ov)
        } else if cfg.think_warn1_pct > 0 && cfg.think_warn1_pct < 100 {
            let pct = b * u64::from(cfg.think_warn1_pct) / 100;
            if cfg.think_warn1_max > 0 {
                pct.min(u64::from(cfg.think_warn1_max))
            } else {
                pct
            }
        } else {
            0
        };
        if candidate > 0 && candidate.saturating_add(w1_len) < b {
            w1_at = u32::try_from(candidate).unwrap_or(u32::MAX);
            w1_end = candidate + w1_len;
        }
    }
    let mut w2_at = 0u32;
    if w2_len > 0 {
        let candidate = if let Some(ov) = override_w2 {
            u64::from(ov)
        } else if cfg.think_warn2_pct > 0 && cfg.think_warn2_pct < 100 {
            b * u64::from(cfg.think_warn2_pct) / 100
        } else {
            0
        };
        if candidate > w1_end && candidate.saturating_add(w2_len) < b {
            w2_at = u32::try_from(candidate).unwrap_or(u32::MAX);
        }
    }
    (w1_at, w2_at)
}

/// Resolves a chat request's [`ThinkControl`] from server config, pre-encoded prompts, `max_tokens`, and overrides.
pub(crate) fn build_think_control(
    cfg: &ThinkConfig,
    enc: &EncodedThink,
    max_tokens: u32,
    req: RequestThinkOverrides,
) -> Option<ThinkControl> {
    if req.think_off || enc.close.is_empty() {
        return None;
    }
    let mut budget = req.thinking_budget.unwrap_or(0);
    let mut adaptive = None;

    if budget == 0 {
        if req.adaptive_mode {
            if let Some(tiers) = build_adaptive_tiers(
                max_tokens,
                cfg.auto_answer_reserve,
                &cfg.adaptive_tiers,
                req.adaptive_min_budget,
            ) {
                budget = tiers[0];
                adaptive = Some(AdaptiveThink {
                    tiers,
                    warn1_pct: cfg.think_warn1_pct,
                    warn1_max: cfg.think_warn1_max,
                    warn2_pct: cfg.think_warn2_pct,
                    conf_thr: cfg.adaptive_conf_thr,
                    nll_thr: cfg.adaptive_nll_thr,
                    cue_thr: cfg.adaptive_cue_thr,
                    cues: Arc::clone(&enc.cues),
                });
            }
        } else if cfg.auto_think_landing
            && let Some(landing) = auto_think_landing(max_tokens, cfg.auto_answer_reserve)
        {
            budget = landing.budget;
        }
    }

    let loop_guard = cfg.loop_guard;
    if budget == 0 && !loop_guard {
        return None;
    }

    let (warn1_at, warn2_at) = compute_warn_offsets(
        budget,
        enc.warn1.len(),
        enc.warn2.len(),
        cfg,
        req.thinking_warn_at,
        req.thinking_warn2_at,
    );
    Some(ThinkControl {
        think_start: enc.think_start,
        think_end: enc.think_end,
        think_budget: budget,
        think_warn1: if warn1_at > 0 {
            Arc::clone(&enc.warn1)
        } else {
            Arc::from([])
        },
        think_warn1_at: warn1_at,
        think_warn2: if warn2_at > 0 {
            Arc::clone(&enc.warn2)
        } else {
            Arc::from([])
        },
        think_warn2_at: warn2_at,
        think_close: Arc::clone(&enc.close),
        loop_guard,
        adaptive,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_think_landing_clamps_reserve_to_quarter_and_requires_1024() {
        assert_eq!(auto_think_landing(512, 4096), None);
        assert_eq!(auto_think_landing(1023, 4096), None);
        assert_eq!(
            auto_think_landing(1024, 4096),
            Some(AutoLanding {
                budget: 768,
                reserve: 256
            })
        );
        assert_eq!(
            auto_think_landing(2048, 4096),
            Some(AutoLanding {
                budget: 1536,
                reserve: 512
            })
        );
        assert_eq!(
            auto_think_landing(16_384, 4096),
            Some(AutoLanding {
                budget: 12_288,
                reserve: 4096
            })
        );
        assert_eq!(
            auto_think_landing(32_768, 4096),
            Some(AutoLanding {
                budget: 28_672,
                reserve: 4096
            })
        );
        assert_eq!(
            auto_think_landing(16_384, 2048),
            Some(AutoLanding {
                budget: 14_336,
                reserve: 2048
            })
        );
    }

    #[test]
    fn adaptive_tiers_build_ascending_ladder_and_clamp_min_budget() {
        assert_eq!(
            build_adaptive_tiers(16_384, 4096, &[1024, 4096], None),
            Some(vec![1024, 4096, 12_288])
        );
        assert_eq!(
            build_adaptive_tiers(2048, 4096, &[1024, 4096], None),
            Some(vec![1024, 1536])
        );
        assert_eq!(
            build_adaptive_tiers(32_768, 4096, &[512, 2048, 8192], None),
            Some(vec![512, 2048, 8192, 28_672])
        );
        assert_eq!(build_adaptive_tiers(512, 4096, &[1024, 4096], None), None);
        assert_eq!(
            build_adaptive_tiers(32_768, 4096, &[1024, 4096], Some(4096)),
            Some(vec![4096, 28_672])
        );
        assert_eq!(
            build_adaptive_tiers(32_768, 4096, &[1024, 4096], Some(2048)),
            Some(vec![2048, 4096, 28_672])
        );
        assert_eq!(
            build_adaptive_tiers(32_768, 4096, &[1024, 4096], Some(256)),
            Some(vec![1024, 4096, 28_672])
        );
        assert_eq!(
            build_adaptive_tiers(32_768, 4096, &[1024, 4096], Some(99_999)),
            Some(vec![28_672])
        );
    }

    #[test]
    fn default_prompts_have_general_tool_call_wording_without_math_bias() {
        for text in [DEFAULT_THINK_WARN1, DEFAULT_THINK_WARN2, DEFAULT_THINK_WRAP] {
            assert!(text.contains("or the next tool call"), "missing tool wording: {text}");
            assert!(!text.contains("concrete calculation"));
            assert!(!text.contains("option selection"));
            assert!(!text.contains("placeholder 0"));
        }
    }
}
