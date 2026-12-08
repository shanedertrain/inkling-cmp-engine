//! Ceiling pin: the scheduler's session-cap ceiling and its prefill-attention split rule are the same facts as
//! `ink-model`'s (the scheduler crate does not depend on `ink-model`, so the duplication is pinned here instead).

use ink_sched::{MAX_SESSION_CAP, pa_max_splits_cap, pa_partials_cap_fallback};

/// Must equal the test this comment in ink-sched/src/scheduler.rs names.
#[test]
fn ceiling_in_sched_and_model() {
    const SESSION_LENGTHS: &[usize] = &[
        1, 8_192, 65_536, 98_304, 131_072, 262_144, 264_192, 300_000, 524_288, 786_432, 1_048_576,
    ];

    for &n in SESSION_LENGTHS {
        assert_eq!(
            pa_max_splits_cap(n),
            ink_model::plan::pa_max_splits_cap(n),
            "scheduler pa_max_splits_cap({n}) disagrees with ink_model::plan::pa_max_splits_cap({n})"
        );
    }

    assert_eq!(
        MAX_SESSION_CAP,
        ink_model::dims::MAX_SESSION_TOKENS as u64,
        "scheduler MAX_SESSION_CAP disagrees with ink_model::dims::MAX_SESSION_TOKENS"
    );

    // The fallback partials cap a back end that reports none must be the engine's own number: the same per-tile
    // split rule over the same tiles the engine sizes its workspace with.
    for &t_max in &[2_112usize, 8_320usize] {
        for &n in SESSION_LENGTHS {
            let want = (3 * t_max / 128 + 2) * ink_model::plan::pa_max_splits_cap(n);
            assert_eq!(
                pa_partials_cap_fallback(n as u64, t_max),
                want,
                "scheduler pa_partials_cap_fallback({n}, {t_max}) disagrees with the engine's workspace cap"
            );
        }
    }
}
