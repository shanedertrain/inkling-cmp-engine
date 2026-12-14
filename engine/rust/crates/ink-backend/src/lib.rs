//! The [`Backend`] trait between the HTTP front end and whatever produces tokens, and its types.
//!
//! Port of `engine/server/src/backend/backend.h`. The front end owns text and the wire format; a backend owns the
//! model: it turns a prompt into a stream of token ids, one `on_step` call per model step. The front end decides when
//! a request is finished and calls [`Backend::finish`], or [`Backend::cancel`] on client disconnect; a backend may
//! overshoot by the tokens of the step in flight.
#![forbid(unsafe_code)]

mod mock;
pub mod photon_dsa;
mod think;

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub use mock::{Ending, Generator, MockBackend, Script};
pub use photon_dsa::{DsaPinPlan, PhotonDsaConfig};
pub use think::{AdaptiveThink, ThinkControl};

/// Sampling controls of one request.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature.
    pub temperature: f64,
    /// Nucleus mass; 1.0 is off.
    pub top_p: f64,
    /// Number of candidates kept; 0 is off.
    pub top_k: u32,
    /// Minimum probability relative to the top token; 0.0 is off.
    pub min_p: f64,
    /// Sampling seed.
    pub seed: Option<i64>,
    /// `None`: no logprobs; `Some(k)`: the sampled token plus the top `k` per position.
    pub num_logprobs: Option<u32>,
}

/// Temperatures below this sample greedily (vLLM `_SAMPLING_EPS`).
const GREEDY_BELOW: f64 = 1e-5;

impl SamplingParams {
    /// Whether these controls sample greedily: the first largest logit, no generator.
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature < GREEDY_BELOW
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: None,
            num_logprobs: None,
        }
    }
}

/// A per-request rule over which token may come next (constrained decoding, e.g. a JSON schema on the content). The
/// back end asks it before every output token it samples and feeds it every output token it emits, in order. While it
/// masks, the request does not speculate (every output token is sampled from a masked row).
pub trait TokenConstraint: Send + Sync + fmt::Debug {
    /// The tokens allowed as the next output token: bit `v % 32` of word `v / 32` set means token `v` is allowed, and
    /// ids at or beyond `32 * words` are not. `None`: any token may come next (nothing is masked, nothing is spent).
    fn allowed(&self) -> Option<Arc<[u32]>>;
    /// Feeds the output token the back end emitted.
    ///
    /// # Errors
    ///
    /// The token was not allowed (the back end sampled outside the mask): the message names it.
    fn advance(&mut self, token: u32) -> Result<(), String>;
    /// A copy in the same state.
    fn boxed_clone(&self) -> Box<dyn TokenConstraint>;
}

/// How the error of a request ended by the mask time limits starts (`ink_sched::Config::mask_ms_hard` /
/// `mask_ms_mean`). The front end answers such a request with HTTP 400: the fault is the request's schema, not the
/// server.
pub const SLOW_CONSTRAINT: &str = "constrained decoding: the schema is too slow to constrain on this server";

/// The allow-mask of `c` along `drafts`: entry 0 is `c.allowed()`; entry `j >= 1` is `allowed()` of a `c.boxed_clone()`
/// after `advance(drafts[0..j])` all succeeded. The vector stops (is shorter than `drafts.len() + 1`) at the first
/// draft the copy refuses: later rows can never be accepted. `None` entries mean "no mask on this row". The original
/// constraint is never advanced.
///
/// `budget` bounds the time of the whole call (zero: no bound): once it is spent no further mask is computed and the
/// vector stops there too. The caller must then fail the request (the elapsed time is over the budget): the rows
/// after the stop carry no mask.
#[must_use]
pub fn masks_along(c: &dyn TokenConstraint, drafts: &[u32], budget: Duration) -> Vec<Option<Arc<[u32]>>> {
    let t0 = Instant::now();
    let mut out = vec![c.allowed()];
    let mut copy = c.boxed_clone();
    for &d in drafts {
        if !budget.is_zero() && t0.elapsed() > budget {
            break;
        }
        if copy.advance(d).is_err() {
            break;
        }
        out.push(copy.allowed());
    }
    out
}

impl Clone for Box<dyn TokenConstraint> {
    fn clone(&self) -> Self {
        self.boxed_clone()
    }
}

/// One generation request, assigned an id by the front end.
#[derive(Debug, Clone, Default)]
pub struct GenRequest {
    /// Unique per request.
    pub id: u64,
    /// Session identity for prefix reuse and parking; empty means none.
    pub session: String,
    /// Requests with different salts never share a cached prefix.
    pub cache_salt: String,
    /// Prompt token ids.
    pub prompt: Vec<i32>,
    /// Upper bound the backend may use for planning; the front end enforces the exact limit.
    pub max_new_tokens: u32,
    /// Token ids that end the request once at least `min_new_tokens` are out (EOS unless ignored, and the request's
    /// stop token ids): a backend that emits several tokens per step keeps none after the first of them, so the KV it
    /// keeps for the session ends where the client's output ends.
    pub stop_token_ids: Vec<i32>,
    /// Stop token ids count from this many output tokens on.
    pub min_new_tokens: u32,
    /// Token ids the back end never samples while fewer than `min_new_tokens` are out (vLLM's `all_stop_token_ids`:
    /// EOS, also when it is ignored, and the request's stop token ids).
    pub min_tokens_masked: Vec<i32>,
    /// Sampling controls.
    pub sampling: SamplingParams,
    /// Scheduling priority.
    pub priority: i32,
    /// Restricts the output tokens (`response_format` JSON); `None`: unconstrained.
    pub constraint: Option<Box<dyn TokenConstraint>>,
    /// Per-request thinking budget, two-stage soft landing, repetition loop guard, and optional adaptive effort ladder.
    pub think: Option<ThinkControl>,
}

/// Logprobs of one generated position.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobs {
    /// Logprob of the sampled token.
    pub logprob: f32,
    /// Rank of the sampled token; 1 is the top.
    pub rank: u32,
    /// Top-k token ids in rank order.
    pub top_ids: Vec<i32>,
    /// Logprobs matching `top_ids`.
    pub top_logprobs: Vec<f32>,
}

/// What a backend reports after one model step.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StepOutput {
    /// Tokens produced this step; at least one unless finished or failed.
    pub tokens: Vec<i32>,
    /// One entry per token when logprobs were requested.
    pub logprobs: Vec<TokenLogprobs>,
    /// Set on the first step: prompt tokens served from the prefix cache.
    pub num_cached_tokens: Option<u32>,
    /// Set when the request failed; the message names the cause.
    pub error: Option<String>,
    /// Set with `done` (and `error` unset) when the per-session cap (prompt + output) ended the request; the front
    /// end reports `finish_reason: "length"` (the C++ back end's `error_message` "session cap reached").
    pub session_cap: bool,
    /// The backend will produce nothing more for this request.
    pub done: bool,
}

/// Callback receiving a request's steps in order, from the backend's thread. It must not block for long.
pub type StepFn = Box<dyn FnMut(StepOutput) + Send>;

/// Counters and gauges a backend exposes for `/metrics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackendMetrics {
    /// Requests running.
    pub running: u32,
    /// Requests waiting.
    pub waiting: u32,
    /// Sessions parked for prefix reuse.
    pub parked: u32,
    /// KV pages in use.
    pub kv_pages_used: u64,
    /// KV pages in total.
    pub kv_pages_total: u64,
    /// Prompt tokens looked up in the prefix cache.
    pub prefix_cache_queries: u64,
    /// Prompt tokens found in the prefix cache.
    pub prefix_cache_hits: u64,
    /// Prompt tokens processed.
    pub prompt_tokens: u64,
    /// Tokens generated.
    pub generation_tokens: u64,
    /// Draft tokens proposed.
    pub spec_draft_tokens: u64,
    /// Draft tokens accepted.
    pub spec_accepted_tokens: u64,
}

/// Everything that produces tokens for the front end.
pub trait Backend: Send + Sync {
    /// Starts generating; `on_step` is called until a [`StepOutput`] with `done` set.
    fn submit(&self, req: GenRequest, on_step: StepFn);
    /// The front end found the request finished: stop generating it. Its KV may stay parked for prefix reuse.
    fn finish(&self, id: u64);
    /// The client went away: stop as soon as possible.
    fn cancel(&self, id: u64);
    /// Checks a prompt of `tokens` tokens against the back end's fixed admission limits (per-session cap, KV pool)
    /// before it is submitted, so the front end refuses it as a client error (HTTP 400) instead of failing it while
    /// it runs. The default admits every prompt.
    ///
    /// # Errors
    ///
    /// The message of the refusal.
    fn check_prompt(&self, tokens: usize) -> Result<(), String> {
        let _ = tokens;
        Ok(())
    }
    /// Current counters and gauges.
    fn metrics(&self) -> BackendMetrics;
    /// Whether the backend accepts requests.
    fn healthy(&self) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Allows tokens strictly below `limit - fed`; refuses the `refuse_at`-th advance. A copy starts from the same
    /// `limit` and an empty record, so masks along the drafts differ.
    #[derive(Clone, Debug)]
    struct Gate {
        limit: u32,
        refuse_at: usize,
        fed: Arc<std::sync::Mutex<Vec<u32>>>,
    }

    impl Gate {
        fn mask(&self) -> Option<Arc<[u32]>> {
            if self.limit == u32::MAX {
                return None;
            }
            let used = self.fed.lock().expect("lock").len() as u32;
            let limit = self.limit.saturating_sub(used);
            let mut words = vec![0u32; 1];
            for id in 0..limit {
                words[(id / 32) as usize] |= 1 << (id % 32);
            }
            Some(words.into())
        }
    }

    impl TokenConstraint for Gate {
        fn allowed(&self) -> Option<Arc<[u32]>> {
            self.mask()
        }
        fn advance(&mut self, token: u32) -> Result<(), String> {
            let mut fed = self.fed.lock().expect("lock");
            if fed.len() + 1 == self.refuse_at {
                return Err(format!("token {token} refused"));
            }
            fed.push(token);
            Ok(())
        }
        fn boxed_clone(&self) -> Box<dyn TokenConstraint> {
            Box::new(Gate {
                limit: self.limit,
                refuse_at: self.refuse_at,
                fed: Arc::new(std::sync::Mutex::new(Vec::new())),
            })
        }
    }

    #[test]
    fn masks_along_matches_a_manually_advanced_copy_and_stops_at_the_refusal() {
        let fed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let c = Gate {
            limit: 10,
            refuse_at: 3,
            fed: Arc::clone(&fed),
        };
        let drafts = vec![1, 2, 3, 4, 5];
        let masks = masks_along(&c, &drafts, Duration::ZERO);
        // entry 0 is the original's mask; entries 1..=2 are a copy's masks after each advance
        let want: Vec<Option<Arc<[u32]>>> = {
            let mut copy = c.boxed_clone();
            let mut want = vec![c.allowed()];
            for &d in &drafts {
                if copy.advance(d).is_err() {
                    break;
                }
                want.push(copy.allowed());
            }
            want
        };
        assert_eq!(masks.len(), want.len());
        for (got, want) in masks.iter().zip(&want) {
            assert_eq!(got, want);
        }
        assert_eq!(masks.len(), 3, "stopped at the refused draft");
        // the original was never advanced
        assert!(fed.lock().expect("lock").is_empty());
        assert_eq!(c.allowed(), Some(c.mask().expect("mask")));
    }

    /// A constraint whose every mask takes 30 ms.
    #[derive(Debug, Clone)]
    struct Slow;

    impl TokenConstraint for Slow {
        fn allowed(&self) -> Option<Arc<[u32]>> {
            std::thread::sleep(Duration::from_millis(30));
            Some(Arc::from(vec![u32::MAX]))
        }
        fn advance(&mut self, _token: u32) -> Result<(), String> {
            Ok(())
        }
        fn boxed_clone(&self) -> Box<dyn TokenConstraint> {
            Box::new(self.clone())
        }
    }

    #[test]
    fn masks_along_stops_once_the_budget_is_spent() {
        let drafts = [1u32; 15];
        // 16 masks of 30 ms unbounded; with a 50 ms budget the call stops after the mask that crosses it
        let t0 = Instant::now();
        let masks = masks_along(&Slow, &drafts, Duration::from_millis(50));
        let took = t0.elapsed();
        assert_eq!(
            masks.len(),
            2,
            "one mask within the budget, one crossing it, none after"
        );
        assert!(
            took > Duration::from_millis(50),
            "the caller sees the budget was spent: {took:?}"
        );
        assert!(took < Duration::from_millis(250), "{took:?}");
        assert_eq!(
            masks_along(&Slow, &drafts[..3], Duration::ZERO).len(),
            4,
            "zero: unbounded"
        );
    }

    #[test]
    fn masks_along_empty_drafts_is_the_original_mask_alone() {
        let c = Gate {
            limit: 10,
            refuse_at: usize::MAX,
            fed: Arc::new(std::sync::Mutex::new(Vec::new())),
        };
        let masks = masks_along(&c, &[], Duration::ZERO);
        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0], c.allowed());
    }
}
