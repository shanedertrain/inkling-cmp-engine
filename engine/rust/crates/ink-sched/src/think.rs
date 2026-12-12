//! Per-sequence thinking budget, two-stage soft landing, repetition loop guard, and adaptive
//! reasoning effort state machine.
//!
//! Clean-room Rust port of the inference-time control algorithms from `lotar/dunno-engine`
//! (patches 0055, 0070, 0078, 0079, 0081) and `ashhart/TensorFold`.

use ink_backend::{ThinkControl, TokenLogprobs};

/// Short-cycle repetition guard parameters (identical to DUNNO / TensorFold).
pub const LOOP_SHORT_MAX_PERIOD: usize = 8;
/// Consecutive matching tokens required for a short-period cycle (`period` in `1..=8`).
pub const LOOP_SHORT_MIN_RUN: usize = 256;
/// Minimum tokens before a cycle can start (avoids false positives on initial boilerplate).
pub const LOOP_WARM_IN: usize = 64;
/// Maximum period checked by the exact medium/long periodic cycle detector inside `<think>`.
pub const LOOP_LONG_MAX_PERIOD: usize = 128;
/// Minimum consecutive periodic tokens for a medium/long cycle (`max(128, 3 * period)`).
pub const LOOP_LONG_MIN_RUN: usize = 128;

/// Normalized draft denominator matching `B=8` (7 drafts) so `conf_thr = 0.38` stays scale-invariant
/// across both `B=8` and `B=16` DFlash2 drafters.
const ACCEPT_SCALE_DRAFTS: u16 = 7;

/// Minimum recent unique-token ratio over the trailing 128 emitted tokens required to promote
/// an adaptive thinking tier (blocks promoting repetitive filler).
const MIN_PROMOTE_DIVERSITY: f32 = 0.25;

/// Minimum DFlash2 head rounds before low acceptance can trigger tier promotion.
const MIN_ADAPT_ACC_ROUNDS: u32 = 4;

/// Minimum observed logprob tokens before high NLL can trigger tier promotion.
const MIN_ADAPT_NLL_TOKENS: u32 = 16;

/// Why a thinking intervention injected forced tokens into the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterventionKind {
    /// Stage-1 focus check-in inside an open thinking block.
    Warn1,
    /// Stage-2 final wrap-up note inside an open thinking block.
    Warn2,
    /// Thinking budget reached: forced wrap note + `<|end_message|>`.
    BudgetClose,
    /// Repetition loop detected inside `<think>`: forced wrap note + `<|end_message|>`.
    LoopClose,
}

/// Forced tokens returned by [`ThinkState::on_tokens`] to inject into the sequence context and emit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkIntervention {
    /// Which guard fired.
    pub kind: InterventionKind,
    /// Token ids to append and prefill into the active slot (`think_warn1`, `think_warn2`, or `think_close`).
    pub tokens: Vec<i32>,
}

/// Per-sequence state for thinking budget, two-stage warnings, loop guard, and adaptive effort.
#[derive(Debug, Clone)]
pub struct ThinkState {
    ctl: ThinkControl,
    think_budget: u32,
    think_warn1_at: u32,
    think_warn2_at: u32,
    think_open: bool,
    warn1_sent: bool,
    warn2_sent: bool,
    loop_period: Option<usize>,
    first_forced_at: Option<usize>,
    adapt_tier: usize,
    adapt_promotions: u8,
    adapt_acc_ema: f32,
    adapt_acc_rounds: u32,
    adapt_nll_ema: f32,
    adapt_nll_tokens: u32,
    adapt_cue_ring: [u8; 256],
    adapt_cue_pos: u8,
    adapt_cue_count: u16,
}

impl ThinkState {
    /// Creates a new state machine from a request's [`ThinkControl`].
    #[must_use]
    pub fn new(ctl: ThinkControl) -> Self {
        let think_budget = ctl.think_budget;
        let think_warn1_at = ctl.think_warn1_at;
        let think_warn2_at = ctl.think_warn2_at;
        Self {
            ctl,
            think_budget,
            think_warn1_at,
            think_warn2_at,
            think_open: false,
            warn1_sent: false,
            warn2_sent: false,
            loop_period: None,
            first_forced_at: None,
            adapt_tier: 0,
            adapt_promotions: 0,
            adapt_acc_ema: 1.0,
            adapt_acc_rounds: 0,
            adapt_nll_ema: 0.0,
            adapt_nll_tokens: 0,
            adapt_cue_ring: [0; 256],
            adapt_cue_pos: 0,
            adapt_cue_count: 0,
        }
    }

    /// Generated-token index of the first forced intervention (`warn1`, `warn2`, budget close, or loop close),
    /// or `None` if this turn ran cleanly without intervention.
    #[must_use]
    pub fn first_forced_at(&self) -> Option<usize> {
        self.first_forced_at
    }

    /// Whether any forced intervention occurred on this turn (`0081` clean KV prefix gate).
    #[must_use]
    pub fn was_forced(&self) -> bool {
        self.first_forced_at.is_some()
    }

    /// Active thinking budget (may increase mid-stream when adaptive effort promotes a tier).
    #[must_use]
    pub fn budget(&self) -> u32 {
        self.think_budget
    }

    /// Current adaptive effort tier index (0-based).
    #[must_use]
    pub fn adapt_tier(&self) -> usize {
        self.adapt_tier
    }

    /// Number of mid-stream adaptive promotions performed on this sequence.
    #[must_use]
    pub fn adapt_promotions(&self) -> u8 {
        self.adapt_promotions
    }

    /// Whether the sequence is currently inside an open `<|content_thinking|>` block.
    #[must_use]
    pub fn think_open(&self) -> bool {
        self.think_open
    }

    /// Observe one pure DFlash2 head speculative round while thinking is open (zero GPU cost).
    ///
    /// Callers must pass `proposed = 0` for suffix-lookup / verbatim-copy rounds so copied spans
    /// never contaminate model uncertainty estimation. Normalized to a 7-draft scale so the default
    /// `conf_thr = 0.38` behaves identically on both `B=8` and `B=16` drafters.
    pub fn observe_draft_round(&mut self, proposed: u16, accepted: u16) {
        if !self.think_open || proposed == 0 {
            return;
        }
        let denom = proposed.min(ACCEPT_SCALE_DRAFTS);
        let num = accepted.min(denom);
        let rate = f32::from(num) / f32::from(denom);
        self.adapt_acc_ema = if self.adapt_acc_rounds == 0 {
            rate
        } else {
            0.75 * self.adapt_acc_ema + 0.25 * rate
        };
        self.adapt_acc_rounds = self.adapt_acc_rounds.saturating_add(1);
    }

    /// Observe one chosen-token NLL (`-log P(token)`) while thinking is open.
    pub fn observe_nll(&mut self, nll: f32) {
        if !self.think_open || !nll.is_finite() {
            return;
        }
        let has_ladder = self.ctl.adaptive.as_ref().is_some_and(|a| a.tiers.len() > 1);
        if !has_ladder {
            return;
        }
        let clamped = nll.max(0.0);
        self.adapt_nll_ema = if self.adapt_nll_tokens == 0 {
            clamped
        } else {
            0.85 * self.adapt_nll_ema + 0.15 * clamped
        };
        self.adapt_nll_tokens = self.adapt_nll_tokens.saturating_add(1);
    }

    fn budget_active(&self) -> bool {
        self.think_open && self.think_budget > 0 && !self.ctl.think_close.is_empty()
    }

    fn warn1_due(&self) -> bool {
        let len = u32::try_from(self.ctl.think_warn1.len()).unwrap_or(u32::MAX);
        !self.warn1_sent
            && len > 0
            && self.think_warn1_at > 0
            && self.think_warn1_at.saturating_add(len) < self.think_budget
    }

    fn warn2_due(&self) -> bool {
        let len = u32::try_from(self.ctl.think_warn2.len()).unwrap_or(u32::MAX);
        !self.warn2_sent
            && len > 0
            && self.think_warn2_at > 0
            && self.think_warn2_at.saturating_add(len) < self.think_budget
    }

    fn next_cut(&self) -> u32 {
        if self.warn1_due() {
            self.think_warn1_at
        } else if self.warn2_due() {
            self.think_warn2_at
        } else {
            self.think_budget
        }
    }

    fn note_forced(&mut self, at: usize) {
        if self.first_forced_at.is_none() {
            self.first_forced_at = Some(at);
        }
    }

    fn is_cue(&self, token: i32) -> bool {
        self.ctl.adaptive.as_ref().is_some_and(|a| a.cues.contains(&token))
    }

    fn maybe_promote(&mut self, emitted: &[i32]) -> bool {
        let Some(adapt) = self.ctl.adaptive.as_ref() else {
            return false;
        };
        if adapt.tiers.len() <= 1 || self.adapt_tier + 1 >= adapt.tiers.len() {
            return false;
        }
        // Only promote right before stage-1 warn1 (or budget cut when warn1 is empty).
        if !self.ctl.think_warn1.is_empty() {
            if !self.warn1_due() {
                return false;
            }
        } else if self.warn1_sent {
            return false;
        }
        if self.loop_period.is_some() || recent_diversity(emitted) < MIN_PROMOTE_DIVERSITY {
            return false;
        }
        let low_acc = self.adapt_acc_rounds >= MIN_ADAPT_ACC_ROUNDS && self.adapt_acc_ema < adapt.conf_thr;
        let high_nll = self.adapt_nll_tokens >= MIN_ADAPT_NLL_TOKENS && self.adapt_nll_ema > adapt.nll_thr;
        let high_cues = adapt.cue_thr > 0 && self.adapt_cue_count >= adapt.cue_thr;
        if !low_acc && !high_nll && !high_cues {
            return false;
        }
        let old_tier = self.adapt_tier;
        let old_budget = self.think_budget;
        self.adapt_tier += 1;
        self.adapt_promotions = self.adapt_promotions.saturating_add(1);
        let new_budget = adapt.tiers[self.adapt_tier];
        self.think_budget = new_budget;

        let warn1_len = u64::try_from(self.ctl.think_warn1.len()).unwrap_or(u64::MAX);
        let warn2_len = u64::try_from(self.ctl.think_warn2.len()).unwrap_or(u64::MAX);
        let nb = u64::from(new_budget);
        let mut w1_end = 0u64;
        if warn1_len > 0 && adapt.warn1_pct > 0 && adapt.warn1_pct < 100 {
            let pct = nb * u64::from(adapt.warn1_pct) / 100;
            let w1 = if adapt.warn1_max > 0 {
                pct.min(u64::from(adapt.warn1_max))
            } else {
                pct
            };
            if w1 > 0 && w1.saturating_add(warn1_len) < nb {
                self.think_warn1_at = u32::try_from(w1).unwrap_or(u32::MAX);
                w1_end = w1 + warn1_len;
            } else {
                self.think_warn1_at = 0;
            }
        }
        if warn2_len > 0 && adapt.warn2_pct > 0 && adapt.warn2_pct < 100 {
            let w2 = nb * u64::from(adapt.warn2_pct) / 100;
            self.think_warn2_at = if w2 > w1_end && w2.saturating_add(warn2_len) < nb {
                u32::try_from(w2).unwrap_or(u32::MAX)
            } else {
                0
            };
        }
        tracing::info!(
            old_tier,
            new_tier = self.adapt_tier,
            old_budget,
            new_budget,
            acc_ema = format!("{:.2}", self.adapt_acc_ema),
            cues = self.adapt_cue_count,
            nll_ema = format!("{:.2}", self.adapt_nll_ema),
            "adaptive_effort: promoted thinking tier"
        );
        true
    }

    /// Processes a newly emitted batch of model tokens (already appended to `emitted_all`, which holds
    /// all generated tokens for this sequence after the prompt) and returns an optional forced
    /// token injection (`warn1`, `warn2`, `think_close`, or `loop_guard` close).
    pub fn on_tokens(
        &mut self,
        emitted_all: &[i32],
        new_tokens: &[i32],
        logprobs: &[TokenLogprobs],
    ) -> Option<ThinkIntervention> {
        let has_ladder = self.ctl.adaptive.as_ref().is_some_and(|a| a.tiers.len() > 1);
        for (i, &t) in new_tokens.iter().enumerate() {
            if self.think_open && has_ladder {
                let hit = u8::from(self.is_cue(t));
                let idx = usize::from(self.adapt_cue_pos);
                let prev = self.adapt_cue_ring[idx];
                self.adapt_cue_ring[idx] = hit;
                self.adapt_cue_pos = self.adapt_cue_pos.wrapping_add(1);
                self.adapt_cue_count = self
                    .adapt_cue_count
                    .saturating_add(u16::from(hit))
                    .saturating_sub(u16::from(prev));
                if let Some(lp) = logprobs.get(i) {
                    self.observe_nll(-lp.logprob);
                }
            }
            if t == self.ctl.think_start {
                self.think_open = true;
            } else if t == self.ctl.think_end && self.think_open {
                self.think_open = false;
            }
        }

        if !self.think_open || self.ctl.think_close.is_empty() {
            return None;
        }

        // 1) Repetition loop guard inside open thinking block takes priority over budget/promotion.
        if self.ctl.loop_guard
            && self.loop_period.is_none()
            && let Some(period) = detect_think_loop(emitted_all)
        {
            self.loop_period = Some(period);
            self.think_open = false;
            self.note_forced(emitted_all.len());
            tracing::info!(
                period,
                generated = emitted_all.len(),
                "think loop_guard: detected periodic cycle inside thinking block, forcing clean close"
            );
            return Some(ThinkIntervention {
                kind: InterventionKind::LoopClose,
                tokens: self.ctl.think_close.to_vec(),
            });
        }

        // 2) Budget / two-stage warning / adaptive tier promotion check.
        if !self.budget_active() {
            return None;
        }
        let generated = u32::try_from(emitted_all.len()).unwrap_or(u32::MAX);
        // Loop while promotions advance `next_cut` past `generated` (in practice at most one promotion per step).
        while generated >= self.next_cut() {
            if self.maybe_promote(emitted_all) {
                continue;
            }
            if self.warn1_due() {
                self.warn1_sent = true;
                self.note_forced(emitted_all.len());
                return Some(ThinkIntervention {
                    kind: InterventionKind::Warn1,
                    tokens: self.ctl.think_warn1.to_vec(),
                });
            }
            if self.warn2_due() {
                self.warn2_sent = true;
                self.note_forced(emitted_all.len());
                return Some(ThinkIntervention {
                    kind: InterventionKind::Warn2,
                    tokens: self.ctl.think_warn2.to_vec(),
                });
            }
            self.think_open = false;
            self.note_forced(emitted_all.len());
            return Some(ThinkIntervention {
                kind: InterventionKind::BudgetClose,
                tokens: self.ctl.think_close.to_vec(),
            });
        }
        None
    }
}

/// Unique-token ratio over the trailing up to 128 emitted tokens; returns `1.0` when fewer than 32 tokens exist.
#[must_use]
pub fn recent_diversity(emitted: &[i32]) -> f32 {
    let n = emitted.len().min(128);
    if n < 32 {
        return 1.0;
    }
    let tail = &emitted[emitted.len() - n..];
    let mut uniq = 0usize;
    for (i, &tok) in tail.iter().enumerate() {
        if !tail[..i].contains(&tok) {
            uniq += 1;
        }
    }
    uniq as f32 / n as f32
}

/// Detects an exact periodic token cycle at the end of `emitted` inside an open thinking block.
///
/// Checks:
/// 1. Short cycles (`period` in `1..=8`) repeating for at least 256 tokens after a 64-token warm-in.
/// 2. Medium/long cycles (`period` in `9..=128`) repeating for at least `max(128, 3 * period)`
///    consecutive tokens after a 64-token warm-in (3+ exact full cycles of a phrase/paragraph).
#[must_use]
pub fn detect_think_loop(emitted: &[i32]) -> Option<usize> {
    let n = emitted.len();
    // 1. Short cycles: period 1..=8, run >= 256, warm-in >= 64
    for period in 1..=LOOP_SHORT_MAX_PERIOD {
        if n < LOOP_WARM_IN + LOOP_SHORT_MIN_RUN + period {
            break;
        }
        let start = n - LOOP_SHORT_MIN_RUN;
        if emitted[start..n] == emitted[start - period..n - period] {
            return Some(period);
        }
    }
    // 2. Medium/long exact phrase cycles: period 9..=128, run >= max(128, 3 * period), warm-in >= 64
    for period in (LOOP_SHORT_MAX_PERIOD + 1)..=LOOP_LONG_MAX_PERIOD {
        let min_run = LOOP_LONG_MIN_RUN.max(3 * period);
        if n < LOOP_WARM_IN + min_run + period {
            break;
        }
        // Quick tail check before full slice comparison
        if emitted[n - 1] != emitted[n - 1 - period] || emitted[n - 2] != emitted[n - 2 - period] {
            continue;
        }
        let start = n - min_run;
        if emitted[start..n] == emitted[start - period..n - period] {
            return Some(period);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ink_backend::{AdaptiveThink, ThinkControl, TokenLogprobs};

    use super::*;

    const THINK_START: i32 = 200_008;
    const THINK_END: i32 = 200_010;

    fn base_ctl() -> ThinkControl {
        ThinkControl {
            think_start: THINK_START,
            think_end: THINK_END,
            think_budget: 1024,
            think_warn1: Arc::from([80, 81]),
            think_warn1_at: 614,
            think_warn2: Arc::from([82, 83]),
            think_warn2_at: 870,
            think_close: Arc::from([90, THINK_END]),
            loop_guard: true,
            adaptive: Some(AdaptiveThink {
                tiers: vec![1024, 4096, 12_288],
                cues: Arc::from([500, 501]),
                ..AdaptiveThink::default()
            }),
        }
    }

    #[test]
    fn confident_stream_stays_at_tier_0_and_fires_warn1_warn2_close() {
        let mut st = ThinkState::new(base_ctl());
        let mut emitted = vec![200_001, THINK_START];
        assert!(st.on_tokens(&emitted, &[200_001, THINK_START], &[]).is_none());
        assert!(st.think_open());

        // High DFlash2 acceptance on both B=8 (6/7) and B=16 (6/15 -> normalized 6/7 = 0.86)
        for _ in 0..8 {
            st.observe_draft_round(15, 6);
        }
        // Feed diverse tokens up to warn1_at (614)
        let batch: Vec<i32> = (1000..1612).collect();
        emitted.extend_from_slice(&batch);
        let iv = st.on_tokens(&emitted, &batch, &[]).expect("warn1 should fire");
        assert_eq!(iv.kind, InterventionKind::Warn1);
        assert_eq!(iv.tokens, vec![80, 81]);
        assert_eq!(st.adapt_tier(), 0);
        assert_eq!(st.first_forced_at(), Some(614));
        emitted.extend_from_slice(&iv.tokens);

        // Advance to warn2_at (870)
        let batch2: Vec<i32> = (2000..2254).collect();
        emitted.extend_from_slice(&batch2);
        let iv2 = st.on_tokens(&emitted, &batch2, &[]).expect("warn2 should fire");
        assert_eq!(iv2.kind, InterventionKind::Warn2);
        assert_eq!(iv2.tokens, vec![82, 83]);
        assert_eq!(st.first_forced_at(), Some(614)); // preserved at first intervention
        emitted.extend_from_slice(&iv2.tokens);

        // Advance to think_budget (1024)
        let batch3: Vec<i32> = (3000..3152).collect();
        emitted.extend_from_slice(&batch3);
        let iv3 = st.on_tokens(&emitted, &batch3, &[]).expect("budget close should fire");
        assert_eq!(iv3.kind, InterventionKind::BudgetClose);
        assert_eq!(iv3.tokens, vec![90, THINK_END]);
        assert!(!st.think_open());
        assert_eq!(st.first_forced_at(), Some(614));
    }

    #[test]
    fn uncertain_and_backtracking_stream_promotes_tiers_0_to_1_to_2() {
        let mut st = ThinkState::new(base_ctl());
        let mut emitted = vec![200_001, THINK_START];
        st.on_tokens(&emitted, &[200_001, THINK_START], &[]);

        // Low DFlash2 head acceptance (2/7 = 0.29 < 0.38)
        for _ in 0..6 {
            st.observe_draft_round(15, 2);
        }
        let batch0: Vec<i32> = (1000..1612).collect();
        emitted.extend_from_slice(&batch0);
        assert!(st.on_tokens(&emitted, &batch0, &[]).is_none());
        assert_eq!(st.adapt_tier(), 1);
        assert_eq!(st.budget(), 4096);
        assert_eq!(st.first_forced_at(), None); // promotion is clean, not a forced intervention!

        // Now high acceptance, but 2 backtracking cues before tier-1 warn1 (2457)
        for _ in 0..20 {
            st.observe_draft_round(15, 6);
        }
        let mut batch1: Vec<i32> = (3000..4843).collect();
        batch1[1800] = 500;
        batch1[1820] = 501;
        emitted.extend_from_slice(&batch1);
        assert!(st.on_tokens(&emitted, &batch1, &[]).is_none());
        assert_eq!(st.adapt_tier(), 2);
        assert_eq!(st.budget(), 12_288);
        assert_eq!(st.first_forced_at(), None);
    }

    #[test]
    fn refuses_promotion_on_repetitive_filler_and_natural_close_stays_clean() {
        let mut st = ThinkState::new(base_ctl());
        let mut emitted = vec![200_001, THINK_START];
        st.on_tokens(&emitted, &[200_001, THINK_START], &[]);
        for _ in 0..6 {
            st.observe_draft_round(7, 1);
        }
        // Repetitive low-diversity filler (4/128 unique = 3.1% < 25%) without triggering short loop
        // by varying slightly every 20 tokens — wait: 4-token cycle for 612 tokens triggers loop_guard!
        // Disable loop_guard on this sub-case to isolate diversity guard directly.
        let mut ctl = base_ctl();
        ctl.loop_guard = false;
        let mut st = ThinkState::new(ctl);
        st.on_tokens(&emitted, &[200_001, THINK_START], &[]);
        for _ in 0..6 {
            st.observe_draft_round(7, 1);
        }
        let rep: Vec<i32> = (0..612).map(|i| 500 + (i % 4)).collect();
        emitted.extend_from_slice(&rep);
        let iv = st
            .on_tokens(&emitted, &rep, &[])
            .expect("warn1 fires without promotion");
        assert_eq!(iv.kind, InterventionKind::Warn1);
        assert_eq!(st.adapt_tier(), 0);

        // Natural THINK_END before cut closes cleanly with first_forced_at == None
        let mut st2 = ThinkState::new(base_ctl());
        let mut e2 = vec![200_001, THINK_START];
        st2.on_tokens(&e2, &[200_001, THINK_START], &[]);
        let mut b2: Vec<i32> = (1000..1611).collect();
        b2.push(THINK_END);
        b2.push(2000);
        e2.extend_from_slice(&b2);
        assert!(st2.on_tokens(&e2, &b2, &[]).is_none());
        assert!(!st2.think_open());
        assert_eq!(st2.first_forced_at(), None);
    }

    #[test]
    fn scale_invariant_b16_acceptance_does_not_over_promote() {
        let mut st = ThinkState::new(base_ctl());
        let mut emitted = vec![200_001, THINK_START];
        st.on_tokens(&emitted, &[200_001, THINK_START], &[]);
        // Suffix-lookup rounds pass proposed=0 and must be ignored.
        for _ in 0..8 {
            st.observe_draft_round(0, 0);
        }
        // Normal confident B=16 acceptance: 3 accepted drafts out of 15 -> normalized 3/7 = 0.429 >= 0.38
        for _ in 0..6 {
            st.observe_draft_round(15, 3);
        }
        let batch: Vec<i32> = (1000..1612).collect();
        emitted.extend_from_slice(&batch);
        let iv = st.on_tokens(&emitted, &batch, &[]).expect("stays at tier 0");
        assert_eq!(iv.kind, InterventionKind::Warn1);
        assert_eq!(st.adapt_tier(), 0);
    }

    #[test]
    fn high_nll_from_logprobs_promotes_tier() {
        let mut st = ThinkState::new(base_ctl());
        let mut emitted = vec![200_001, THINK_START];
        st.on_tokens(&emitted, &[200_001, THINK_START], &[]);
        for _ in 0..8 {
            st.observe_draft_round(7, 6);
        }
        let batch: Vec<i32> = (1000..1612).collect();
        let lps: Vec<TokenLogprobs> = (0..batch.len())
            .map(|_| TokenLogprobs {
                logprob: -1.15,
                rank: 2,
                top_ids: Vec::new(),
                top_logprobs: Vec::new(),
            })
            .collect();
        emitted.extend_from_slice(&batch);
        assert!(st.on_tokens(&emitted, &batch, &lps).is_none());
        assert_eq!(st.adapt_tier(), 1);
    }

    #[test]
    fn loop_guard_catches_short_and_long_cycles_inside_think() {
        // Short cycle: period 3 after 70-token warm-in
        let mut emitted: Vec<i32> = (100..170).collect();
        for i in 0..260 {
            emitted.push(5000 + (i % 3));
        }
        assert_eq!(detect_think_loop(&emitted), Some(3));

        // Medium/long phrase cycle: period 24 repeated 4 full times (96 < 128 -> not yet, 6 cycles = 144 -> detected!)
        let mut long: Vec<i32> = (100..170).collect();
        for _ in 0..7 {
            for k in 0..24 {
                long.push(7000 + k);
            }
        }
        assert_eq!(detect_think_loop(&long), Some(24));

        // Healthy non-repeating tokens never trigger
        let healthy: Vec<i32> = (1000..2500).collect();
        assert_eq!(detect_think_loop(&healthy), None);
    }
}
