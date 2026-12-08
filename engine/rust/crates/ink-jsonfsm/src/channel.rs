//! Thin wrapper for chat models with channels, adapted from the channel
//! handling of `reference/atlas/json_fsm.cpp` (`JsonFsmImpl`).
//!
//! Inactive until a start token is seen: the caller must not mask on this
//! step. Inside the channel, the wrapped [`Masker`] is active. After the JSON
//! value is complete, only the configured end tokens are allowed.
//!
//! Adapted from `atlas-ingine` `native/src/text/json_fsm.cpp` (Apache-2.0,
//! Copyright 2026 satellitedown); see NOTICE.

use crate::mask::{Masker, Rejected};

/// How and when the channel is entered and left.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelConfig {
    /// Token id whose arrival activates the channel.
    pub start: u32,
    /// Token ids allowed once the JSON value is complete.
    pub end: Vec<u32>,
    /// When `true`, the channel is already active on construction (e.g. the
    /// start token was prefilled into the prompt).
    pub start_active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    PreStart,
    InContent,
    Done,
}

/// Channel-gated masker: wraps a [`Masker`] and gates it on the channel
/// lifecycle (inactive before start, active inside, end-token-only after the
/// JSON value is complete, inactive after an end token is consumed).
#[derive(Debug, Clone)]
pub struct ChannelMasker {
    inner: Masker,
    cfg: ChannelConfig,
    state: State,
}

impl ChannelMasker {
    /// Wraps `inner`; see [`ChannelConfig`] for the lifecycle.
    #[must_use]
    pub fn new(inner: Masker, cfg: ChannelConfig) -> ChannelMasker {
        let state = if cfg.start_active {
            State::InContent
        } else {
            State::PreStart
        };
        ChannelMasker { inner, cfg, state }
    }

    /// `true` when logits must be masked on the upcoming sampling step.
    #[must_use]
    pub fn is_active(&self) -> bool {
        matches!(self.state, State::InContent)
    }

    /// Writes the allowed-token bitmask. When inactive (before the start
    /// token or once the channel is done), returns `false` and leaves `words`
    /// untouched.
    ///
    /// When the channel is active and the JSON value is complete, the mask
    /// contains only the configured end tokens. Otherwise the mask is the
    /// wrapped masker's mask (which may be empty).
    pub fn fill_mask(&self, words: &mut [u32]) -> bool {
        if !self.is_active() {
            return false;
        }
        if self.inner.is_complete() {
            words.fill(0);
            for &id in &self.cfg.end {
                set_bit(words, id);
            }
            true
        } else {
            self.inner.fill_mask(words);
            true
        }
    }

    /// Feeds one sampled token.
    ///
    /// Before the start token, nothing is masked; any non-start token is
    /// consumed without error (the reference ignores tokens in this state),
    /// and the start token activates the channel. Inside, the token is
    /// forwarded to the wrapped [`Masker`]. Once the JSON value is complete,
    /// an end token is consumed and the channel finishes; any other token during the
    /// complete phase is rejected. After the channel is done, tokens are ignored.
    ///
    /// # Errors
    /// Returns [`Rejected`] when the token is not allowed by the wrapped masker.
    pub fn advance(&mut self, token: u32) -> Result<(), Rejected> {
        match self.state {
            State::PreStart => {
                if token == self.cfg.start {
                    self.state = State::InContent;
                }
                Ok(())
            }
            State::InContent => {
                if !self.cfg.end.is_empty() && self.cfg.end.contains(&token) {
                    if self.inner.is_complete() {
                        self.state = State::Done;
                        return Ok(());
                    }
                    return self.inner.advance(token);
                }
                self.inner.advance(token)
            }
            // After the end token the channel is finished; like the
            // reference, tokens are ignored (void advance).
            State::Done => Ok(()),
        }
    }
}

fn set_bit(words: &mut [u32], id: u32) {
    let w = (id >> 5) as usize;
    if let Some(word) = words.get_mut(w) {
        *word |= 1u32 << (id & 31);
    }
}
