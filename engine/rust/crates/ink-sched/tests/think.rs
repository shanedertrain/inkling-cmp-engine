//! Integration tests for thinking budget, two-stage soft landing, loop guard, adaptive effort,
//! and clean KV prefix preservation (`0055`/`0070`/`0078`/`0079`/`0081`) inside [`Scheduler`].

use std::collections::VecDeque;
use std::sync::Arc;

use ink_backend::{AdaptiveThink, GenRequest, SamplingParams, ThinkControl};
use ink_sched::{Config, Drafting, Finish, MaskStats, PrefixReuse, Scheduler, SegKind, SegResult, StepPlan};

const THINK_START: i32 = 200_008;
const THINK_END: i32 = 200_010;
const EOS: i32 = 200_006;

fn sched_cfg(reuse: PrefixReuse) -> Config {
    Config {
        max_running: 4,
        slots: 4,
        page_tokens: 16,
        pool_tokens: 4096,
        session_cap_tokens: 2048,
        t_max: 512,
        max_decode_rows: 16,
        max_prefill_rows: 256,
        max_chunk: 256,
        spec_k: 7,
        drafting: Drafting::Any,
        prefix_reuse: reuse,
        trim_parked_pages: reuse == PrefixReuse::Shared,
        park_on_finish: true,
        ..Config::default()
    }
}

fn run_script(
    sched: &mut Scheduler,
    seq: u64,
    script: &mut VecDeque<(Vec<i32>, u16, u16)>,
    now: &mut f64,
) -> (Vec<i32>, Vec<StepPlan>, Option<Finish>) {
    let mut all_emitted = Vec::new();
    let mut plans = Vec::new();
    let mut finish = None;
    for _ in 0..200 {
        let plan = sched.plan(*now);
        if plan.is_empty() {
            break;
        }
        sched.check_plan(&plan).expect("plan invariants");
        let mut results = Vec::new();
        for g in &plan.segs {
            if g.samples {
                let (toks, prop, acc) = script.pop_front().unwrap_or_else(|| (vec![9999], 0, 0));
                let mut toks = toks;
                if g.kind == SegKind::Prefill {
                    toks.truncate(1);
                }
                results.push(SegResult {
                    seq: g.seq,
                    tokens: toks,
                    logprobs: Vec::new(),
                    masks: MaskStats::default(),
                    head_draft_proposed: if g.kind == SegKind::Decode { prop } else { 0 },
                    head_draft_accepted: if g.kind == SegKind::Decode { acc } else { 0 },
                });
            }
        }
        plans.push(plan.clone());
        *now += 1.0;
        let events = sched.commit(&plan, &results, *now);
        sched.check_invariants().expect("sched invariants");
        for e in events {
            if e.seq == seq {
                all_emitted.extend_from_slice(&e.tokens);
                if let Some(f) = e.finish {
                    finish = Some(f);
                }
            }
        }
        if finish.is_some() {
            break;
        }
    }
    (all_emitted, plans, finish)
}

#[test]
fn forced_think_injections_run_via_non_checkpointing_prefill_and_preserve_clean_prefix() {
    let mut sched = Scheduler::new(sched_cfg(PrefixReuse::SlotRollback)).expect("sched");
    let mut now = 0.0;
    let prompt_t1: Vec<i32> = (100..120).collect(); // 20 tokens

    let think = ThinkControl {
        think_start: THINK_START,
        think_end: THINK_END,
        think_budget: 14,
        think_warn1: Arc::from([801, 802]),
        think_warn1_at: 6,
        think_warn2: Arc::from([803, 804]),
        think_warn2_at: 10,
        think_close: Arc::from([805, THINK_END]),
        loop_guard: false,
        adaptive: None,
    };
    sched
        .add(
            GenRequest {
                id: 1,
                session: "s1".to_owned(),
                prompt: prompt_t1.clone(),
                max_new_tokens: 64,
                stop_token_ids: vec![EOS],
                sampling: SamplingParams::default(),
                think: Some(think),
                ..GenRequest::default()
            },
            now,
        )
        .expect("add turn 1");

    // Step 1 (prompt prefill -> samples THINK_START)
    // Decode steps emit tokens inside <think> until warn1@6, warn2@10, close@14, then answer + EOS.
    let mut script = VecDeque::from([
        (vec![THINK_START], 0, 0),      // 1 emitted (prompt prefill)
        (vec![1001, 1002, 1003], 7, 2), // 4 emitted
        (vec![1004, 1005], 7, 1),       // 6 emitted -> triggers warn1 [801, 802] -> 8 emitted
        (vec![1006], 0, 0),             // forced prefill [1005, 801, 802] -> samples 1006 -> 9 emitted
        (vec![1007], 7, 0),             // 10 emitted -> triggers warn2 [803, 804] -> 12 emitted
        (vec![1008], 0, 0),             // forced prefill [1007, 803, 804] -> samples 1008 -> 13 emitted
        (vec![1009], 7, 0),             // 14 emitted -> triggers close [805, THINK_END] -> 16 emitted
        (vec![2001], 0, 0),             // forced prefill [1009, 805, THINK_END] -> samples 2001 (answer)
        (vec![2002, EOS], 7, 1),        // finishes cleanly on EOS
    ]);

    let (emitted, plans, finish) = run_script(&mut sched, 1, &mut script, &mut now);
    assert_eq!(finish, Some(Finish::Done));
    assert!(
        emitted.windows(2).any(|w| w == [801, 802]),
        "warn1 injected: {emitted:?}"
    );
    assert!(
        emitted.windows(2).any(|w| w == [803, 804]),
        "warn2 injected: {emitted:?}"
    );
    assert!(
        emitted.windows(2).any(|w| w == [805, THINK_END]),
        "think_close injected: {emitted:?}"
    );
    assert_eq!(emitted.last(), Some(&EOS));

    // Verify exact checkpoint rule: ONLY the initial prompt prefill had `take_checkpoint = true`;
    // every mid-stream forced injection ran as `SegKind::Prefill` with `take_checkpoint = false`!
    let prefill_segs: Vec<_> = plans
        .iter()
        .flat_map(|p| &p.segs)
        .filter(|g| g.kind == SegKind::Prefill)
        .collect();
    assert_eq!(prefill_segs.len(), 4, "1 prompt + 3 forced injections");
    assert!(
        prefill_segs[0].take_checkpoint,
        "initial prompt prefill takes checkpoint"
    );
    assert_eq!(prefill_segs[0].pos0, 0);
    for (idx, g) in prefill_segs[1..].iter().enumerate() {
        assert!(
            !g.take_checkpoint,
            "forced injection {idx} must NOT overwrite checkpoint"
        );
        assert!(!g.reset_slot, "forced injection {idx} continues in active slot");
        assert!(g.samples, "forced injection {idx} samples next token immediately");
    }

    // Turn 2 (`0081` Clean KV Prefix Preservation):
    // Even if Turn 2 extends `prompt_t1 ++ emitted`, Turn 1 had forced intervention (`keep_decoded = false`),
    // so Turn 2 MUST roll back to the clean pre-turn checkpoint at `prompt_t1.len() == 20`, NOT adopt poisoned KV!
    let mut prompt_t2 = prompt_t1.clone();
    prompt_t2.extend_from_slice(&emitted);
    prompt_t2.push(3001);
    sched
        .add(
            GenRequest {
                id: 2,
                session: "s1".to_owned(),
                prompt: prompt_t2,
                max_new_tokens: 8,
                stop_token_ids: vec![EOS],
                sampling: SamplingParams::default(),
                ..GenRequest::default()
            },
            now,
        )
        .expect("add turn 2");
    let p2 = sched.plan(now);
    assert_eq!(p2.segs.len(), 1);
    assert_eq!(
        p2.segs[0].pos0,
        prompt_t1.len() as u32,
        "Turn 2 must roll back to clean pre-turn prompt checkpoint (20), not adopt forced decode KV"
    );
}

#[test]
fn clean_turn_adopts_full_kv_while_length_truncated_turn_rolls_back_to_prompt() {
    // Part A: Clean turn (no forced intervention, normal EOS stop) -> Turn 2 adopts full KV!
    let mut sched = Scheduler::new(sched_cfg(PrefixReuse::SlotRollback)).expect("sched");
    let mut now = 0.0;
    let prompt: Vec<i32> = (100..120).collect();
    sched
        .add(
            GenRequest {
                id: 1,
                session: "clean".to_owned(),
                prompt: prompt.clone(),
                max_new_tokens: 32,
                stop_token_ids: vec![EOS],
                sampling: SamplingParams::default(),
                ..GenRequest::default()
            },
            now,
        )
        .expect("add clean turn 1");
    let mut script = VecDeque::from([(vec![500], 0, 0), (vec![501, EOS], 7, 1)]);
    let (emitted, _, finish) = run_script(&mut sched, 1, &mut script, &mut now);
    assert_eq!(finish, Some(Finish::Done));
    // Note: in `park_or_free`, `s.num_computed` = 20 + 2 = 22 (EOS was emitted as last bonus token, not yet fed to forward).
    let mut next_prompt = prompt.clone();
    next_prompt.extend_from_slice(&emitted);
    next_prompt.push(777);
    sched
        .add(
            GenRequest {
                id: 2,
                session: "clean".to_owned(),
                prompt: next_prompt,
                max_new_tokens: 8,
                stop_token_ids: vec![EOS],
                sampling: SamplingParams::default(),
                ..GenRequest::default()
            },
            now,
        )
        .expect("add clean turn 2");
    let p_clean = sched.plan(now);
    assert_eq!(
        p_clean.segs[0].pos0, 22,
        "clean EOS turn keeps decoded KV for full next-turn adoption"
    );

    // Part B: Length-truncated turn (`max_new_tokens` hit without EOS) -> Turn 2 rolls back to prompt (20)!
    let mut sched2 = Scheduler::new(sched_cfg(PrefixReuse::SlotRollback)).expect("sched2");
    let mut now2 = 0.0;
    sched2
        .add(
            GenRequest {
                id: 10,
                session: "trunc".to_owned(),
                prompt: prompt.clone(),
                max_new_tokens: 3,
                stop_token_ids: vec![EOS],
                sampling: SamplingParams::default(),
                ..GenRequest::default()
            },
            now2,
        )
        .expect("add trunc turn 1");
    let mut script2 = VecDeque::from([(vec![600], 0, 0), (vec![601, 602], 7, 1)]);
    let (emitted2, _, finish2) = run_script(&mut sched2, 10, &mut script2, &mut now2);
    assert_eq!(finish2, Some(Finish::Done));
    let mut next_prompt2 = prompt.clone();
    next_prompt2.extend_from_slice(&emitted2);
    next_prompt2.push(777);
    sched2
        .add(
            GenRequest {
                id: 11,
                session: "trunc".to_owned(),
                prompt: next_prompt2,
                max_new_tokens: 8,
                stop_token_ids: vec![EOS],
                sampling: SamplingParams::default(),
                ..GenRequest::default()
            },
            now2,
        )
        .expect("add trunc turn 2");
    let p_trunc = sched2.plan(now2);
    assert_eq!(
        p_trunc.segs[0].pos0,
        prompt.len() as u32,
        "length-truncated turn skips decoded KV adoption and rolls back to prompt checkpoint"
    );
}

#[test]
fn adaptive_promotion_suppresses_warn1_and_keeps_turn_clean() {
    let mut sched = Scheduler::new(sched_cfg(PrefixReuse::SlotRollback)).expect("sched");
    let mut now = 0.0;
    let prompt: Vec<i32> = (100..116).collect();
    let think = ThinkControl {
        think_start: THINK_START,
        think_end: THINK_END,
        think_budget: 20,
        think_warn1: Arc::from([801, 802]),
        think_warn1_at: 10,
        think_warn2: Arc::from([803, 804]),
        think_warn2_at: 16,
        think_close: Arc::from([805, THINK_END]),
        loop_guard: true,
        adaptive: Some(AdaptiveThink {
            tiers: vec![20, 64],
            warn1_pct: 60,
            warn1_max: 32_768,
            warn2_pct: 85,
            conf_thr: 0.38,
            nll_thr: 0.70,
            cue_thr: 2,
            cues: Arc::from([555]),
        }),
    };
    sched
        .add(
            GenRequest {
                id: 1,
                session: "adapt".to_owned(),
                prompt: prompt.clone(),
                max_new_tokens: 80,
                stop_token_ids: vec![EOS],
                sampling: SamplingParams::default(),
                think: Some(think),
                ..GenRequest::default()
            },
            now,
        )
        .expect("add adaptive turn");

    // Low acceptance (1/7 = 0.14 < 0.38) across 5 decode rounds reaches offset 10 -> promotes 20 -> 64!
    // Model then closes THINK_END naturally at offset 14 and ends with EOS: ZERO forced injections!
    let mut script = VecDeque::from([
        (vec![THINK_START], 0, 0),
        (vec![1001, 1002], 7, 1),
        (vec![1003, 1004], 7, 1),
        (vec![1005, 1006], 7, 1),
        (vec![1007, 1008], 7, 1),
        (vec![1009, 1010], 7, 1), // reaches 11 >= 10 -> promotes tier 0->1 (budget 20->64), NO warn1!
        (vec![1011, THINK_END, 2001, EOS], 7, 3),
    ]);
    let (emitted, plans, finish) = run_script(&mut sched, 1, &mut script, &mut now);
    assert_eq!(finish, Some(Finish::Done));
    assert!(
        !emitted.contains(&801) && !emitted.contains(&805),
        "tier promotion suppressed premature warn1/close: {emitted:?}"
    );
    let prefills = plans
        .iter()
        .flat_map(|p| &p.segs)
        .filter(|g| g.kind == SegKind::Prefill)
        .count();
    assert_eq!(prefills, 1, "no forced prefill occurred");

    // Because promotion was clean (zero forced injection, EOS stop), Turn 2 adopts full KV!
    let mut next_prompt = prompt;
    next_prompt.extend_from_slice(&emitted);
    next_prompt.push(3001);
    sched
        .add(
            GenRequest {
                id: 2,
                session: "adapt".to_owned(),
                prompt: next_prompt,
                max_new_tokens: 8,
                stop_token_ids: vec![EOS],
                sampling: SamplingParams::default(),
                ..GenRequest::default()
            },
            now,
        )
        .expect("add turn 2");
    let p2 = sched.plan(now);
    assert!(
        p2.segs[0].pos0 > 16,
        "clean promoted turn keeps full decoded KV (got pos0={})",
        p2.segs[0].pos0
    );
}
