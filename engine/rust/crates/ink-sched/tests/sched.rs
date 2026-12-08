// Ported from engine/server/tests/test_sched.cpp @ 4171493: one test per C++ test (same name without the `sched_`
// prefix), plus plan-stream comparison against the C++ scheduler's output (tests/fixtures/*.plan, written by
// engine/server/tools/sched_plan_dump.cpp, deleted at cut-over U1; the version that wrote them is kept in
// bench/raw/2026-11-23-rust-sched-gate/) and a property test of the page-pool invariants.
//! Scheduler tests on a virtual clock (deterministic except the threaded smoke test).

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ink_backend::{Backend, GenRequest, StepOutput};
use ink_sched::{
    Config, ConfigError, Drafting, EngineBackend, FakeCost, FakeRuntime, Finish, ModelRuntime, PrefillOrder,
    PrefixReuse, RuntimeCaps, Scheduler, SegKind, SegResult, Segment, SeqEvent, SpawnError, StepError, StepPlan,
    WidthHook,
};
use proptest::prelude::*;

fn prompt_of(seed: u64, n: usize) -> Vec<i32> {
    (0..n as i64)
        .map(|i| FakeRuntime::token_at(seed + 1_000_000, i))
        .collect()
}

fn req(id: u64, prompt: Vec<i32>, max_new: u32, session: &str, priority: i32, salt: &str) -> GenRequest {
    GenRequest {
        id,
        session: session.to_owned(),
        cache_salt: salt.to_owned(),
        prompt,
        max_new_tokens: max_new,
        priority,
        ..GenRequest::default()
    }
}

fn plain(id: u64, prompt: Vec<i32>, max_new: u32) -> GenRequest {
    req(id, prompt, max_new, "", 0, "")
}

fn fnv(values: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn pages_fnv(pages: &[u32]) -> u64 {
    let as_i32: Vec<i32> = pages
        .iter()
        .map(|&p| i32::try_from(p).expect("page id fits i32"))
        .collect();
    fnv(&as_i32)
}

/// Writes one plan line in the format of `sched_plan_dump.cpp`.
fn record_plan(out: &mut String, step: usize, now: f64, p: &StepPlan) {
    write!(
        out,
        "P {step} now={:016x} pred={:016x} d={} p={}",
        now.to_bits(),
        p.predicted_ms.to_bits(),
        p.decode_rows,
        p.prefill_rows
    )
    .expect("write to String");
    for g in &p.segs {
        let kind = if g.kind == SegKind::Decode { 'D' } else { 'P' };
        write!(
            out,
            " | {} {} {kind} {} {} {} {} {} {:016x} {} {:016x}",
            g.seq,
            g.slot,
            g.pos0,
            g.width,
            u8::from(g.samples),
            u8::from(g.reset_slot),
            g.tokens.len(),
            fnv(&g.tokens),
            g.pages.len(),
            pages_fnv(&g.pages)
        )
        .expect("write to String");
    }
    out.push('\n');
}

fn record_summary(out: &mut String, name: &str, v: f64) {
    writeln!(out, "S {name} {:016x} {v:.6}", v.to_bits()).expect("write to String");
}

/// Compares a recorded stream with the C++ scheduler's fixture, naming the first differing line.
fn assert_fixture(name: &str, got: &str) {
    let path = format!("{}/tests/fixtures/{name}.plan", env!("CARGO_MANIFEST_DIR"));
    let want = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("reading {path}: {e}"));
    if got == want {
        return;
    }
    let (g, w): (Vec<&str>, Vec<&str>) = (got.lines().collect(), want.lines().collect());
    let i = g
        .iter()
        .zip(&w)
        .position(|(a, b)| a != b)
        .unwrap_or(g.len().min(w.len()));
    panic!(
        "{name}: plan stream differs from the C++ scheduler at line {} ({} lines vs {} in the fixture)\n  rust: {}\n  c++:  {}",
        i + 1,
        g.len(),
        w.len(),
        g.get(i).unwrap_or(&"<end>"),
        w.get(i).unwrap_or(&"<end>")
    );
}

/// Scheduler + FakeRuntime on a virtual clock, as the C++ tests' `Sim`, with the plan recorder of the dump tool.
struct Sim {
    s: Scheduler,
    rt: FakeRuntime,
    log: String,
    nstep: usize,
    out: BTreeMap<u64, Vec<i32>>,
    done: BTreeMap<u64, bool>,
    cached: BTreeMap<u64, u32>,
    submit_ms: BTreeMap<u64, f64>,
    first_ms: BTreeMap<u64, f64>,
    first_order: Vec<u64>,
    step_ms: Vec<f64>,
    step_decode_rows: Vec<u32>,
    step_prefill_ms: Vec<f64>,
    step_has_prefill: Vec<bool>,
    /// `mixed` scenario: one `F` line per finished sequence.
    log_finish: bool,
    /// Every plan must suit a runtime with its own page tables: a reset slot starts at position 0.
    own_pages_only: bool,
    /// A model of a runtime that keeps its own slots and pages and rolls slots back to checkpoints
    /// (`ink-runtime`'s adapter over the Rust engine): every plan is checked against it.
    slot_model: Option<SlotModel>,
}

/// The slot state of a runtime with its own page tables and prompt-end checkpoints, driven by the plans as the
/// adapter drives the engine: lengths, checkpoints, occupants and pages per slot.
#[derive(Default)]
struct SlotModel {
    len: Vec<usize>,
    ck: Vec<Option<usize>>,
    seq: Vec<Option<u64>>,
    pages: Vec<usize>,
    rollbacks: usize,
}

impl SlotModel {
    fn new(slots: usize) -> Self {
        Self {
            len: vec![0; slots],
            ck: vec![None; slots],
            seq: vec![None; slots],
            pages: vec![0; slots],
            rollbacks: 0,
        }
    }

    fn reset(&mut self, i: usize) {
        (self.len[i], self.ck[i], self.seq[i], self.pages[i]) = (0, None, None, 0);
    }

    /// The adapter's `prepare`: stale slots reset, new occupants at 0, rollbacks to a checkpoint, lengths checked.
    fn before(&mut self, p: &StepPlan) {
        for &i in &p.stale_slots {
            self.reset(i as usize);
        }
        for g in &p.segs {
            let (i, pos0) = (g.slot as usize, g.pos0 as usize);
            if g.reset_slot {
                assert_eq!(pos0, 0, "seq {} resets slot {i} above position 0", g.seq);
                self.reset(i);
            } else if pos0 < self.len[i] {
                assert_ne!(self.seq[i], Some(g.seq), "seq {} rolls back its own slot", g.seq);
                assert_eq!(
                    self.ck[i],
                    Some(pos0),
                    "seq {}: slot {i} has no checkpoint at {pos0}",
                    g.seq
                );
                self.len[i] = pos0;
                self.pages[i] = self.pages[i].min(pos0.div_ceil(1024));
                self.rollbacks += 1;
            }
            assert_eq!(self.len[i], pos0, "seq {} continues slot {i} at {pos0}", g.seq);
            self.seq[i] = Some(g.seq);
            self.pages[i] = self.pages[i].max((pos0 + g.width as usize).div_ceil(1024));
            assert_eq!(self.pages[i], g.pages.len(), "seq {}: runtime pages of slot {i}", g.seq);
        }
    }

    /// The commits: kept rows per segment, and a checkpoint after a prefill segment that samples.
    fn after(&mut self, p: &StepPlan, r: &[SegResult]) {
        for g in &p.segs {
            let i = g.slot as usize;
            let kept = match g.kind {
                SegKind::Prefill => g.width as usize,
                SegKind::Decode => {
                    let toks = r.iter().find(|x| x.seq == g.seq).map_or(&[][..], |x| &x.tokens[..]);
                    g.stop.keep(&toks[..toks.len().min(g.width as usize)])
                }
                SegKind::Reuse => 0,
            };
            self.len[i] += kept;
            if g.kind == SegKind::Prefill && g.samples {
                self.ck[i] = Some(self.len[i]);
            }
        }
    }
}

impl Sim {
    fn new(c: Config) -> Self {
        Self::with_cost(c, FakeCost::default())
    }

    fn with_cost(c: Config, fc: FakeCost) -> Self {
        Self {
            s: Scheduler::new(c).expect("valid config"),
            rt: FakeRuntime::new(fc),
            log: String::new(),
            nstep: 0,
            out: BTreeMap::new(),
            done: BTreeMap::new(),
            cached: BTreeMap::new(),
            submit_ms: BTreeMap::new(),
            first_ms: BTreeMap::new(),
            first_order: Vec::new(),
            step_ms: Vec::new(),
            step_decode_rows: Vec::new(),
            step_prefill_ms: Vec::new(),
            step_has_prefill: Vec::new(),
            log_finish: false,
            own_pages_only: false,
            slot_model: None,
        }
    }

    fn add(&mut self, r: GenRequest) -> Result<(), ink_sched::AddError> {
        self.submit_ms.insert(r.id, self.rt.now_ms());
        self.s.add(r, self.rt.now_ms())
    }

    fn done(&self, id: u64) -> bool {
        self.done.get(&id).copied().unwrap_or(false)
    }

    fn out(&self, id: u64) -> &[i32] {
        self.out.get(&id).map_or(&[], Vec::as_slice)
    }

    fn handle(&mut self, events: Vec<SeqEvent>) {
        for e in events {
            if self.log_finish
                && let Some(f) = &e.finish
            {
                let reason = match f {
                    Finish::Done => "done",
                    Finish::SessionCap => "cap",
                    Finish::Error(_) => "error",
                };
                writeln!(self.log, "F {} {} {reason}", self.nstep, e.seq).expect("write to String");
            }
            if !e.tokens.is_empty() && !self.first_ms.contains_key(&e.seq) {
                self.first_ms.insert(e.seq, self.rt.now_ms());
                self.first_order.push(e.seq);
            }
            self.out.entry(e.seq).or_default().extend_from_slice(&e.tokens);
            if let Some(c) = e.num_cached_tokens {
                self.cached.insert(e.seq, c);
            }
            if e.finish.is_some() {
                self.done.insert(e.seq, true);
            }
        }
    }

    fn check(&self) {
        if let Err(e) = self.s.check_invariants() {
            panic!("invariant broken after step {}: {e}", self.nstep);
        }
    }

    fn step(&mut self) -> bool {
        let events = self.s.take_events();
        self.handle(events);
        let now = self.rt.now_ms();
        let p = self.s.plan(now);
        self.check();
        if let Err(e) = self.s.check_plan(&p) {
            panic!("bad plan at step {}: {e}", self.nstep);
        }
        if self.own_pages_only
            && let Some(g) = p.segs.iter().find(|g| g.reset_slot && g.pos0 > 0)
        {
            panic!(
                "step {}: seq {} resets its slot at position {}",
                self.nstep, g.seq, g.pos0
            );
        }
        if p.is_empty() {
            return false;
        }
        let short = self.s.config().max_decode_rows;
        if let Some(g) = p
            .segs
            .iter()
            .find(|g| g.kind == SegKind::Prefill && g.width <= short && !g.samples)
        {
            // a segment of <= max_decode_rows runs as a decode segment: only a prompt's last chunk may be that short
            panic!(
                "step {}: seq {} prefill segment of {} rows before its end",
                self.nstep, g.seq, g.width
            );
        }
        if let Some(m) = &mut self.slot_model {
            m.before(&p);
        }
        record_plan(&mut self.log, self.nstep, now, &p);
        self.nstep += 1;
        let t0 = self.rt.now_ms();
        let r = self.rt.step(&p).expect("fake runtime never fails");
        self.step_ms.push(self.rt.now_ms() - t0);
        self.step_decode_rows.push(p.decode_rows);
        self.step_has_prefill.push(p.prefill_rows > 0);
        self.step_prefill_ms
            .push(p.predicted_ms - self.s.decode_cost_ms(p.decode_rows as usize));
        let events = self.s.commit(&p, &r, self.rt.now_ms());
        if let Some(m) = &mut self.slot_model {
            m.after(&p, &r);
        }
        self.handle(events);
        self.check();
        true
    }

    fn run(&mut self) {
        while self.step() {}
    }

    fn until_done(&mut self, id: u64) -> bool {
        while !self.done(id) {
            if !self.step() {
                break;
            }
        }
        self.done(id)
    }

    fn summary(&mut self, name: &str, v: f64) {
        record_summary(&mut self.log, name, v);
    }

    /// Appends the counter lines and returns the whole stream.
    fn finish_log(mut self) -> String {
        let k = *self.s.counters();
        for (name, v) in [
            ("prefix_queries", k.prefix_queries),
            ("prefix_hits", k.prefix_hits),
            ("prompt_tokens", k.prompt_tokens),
            ("generation_tokens", k.generation_tokens),
            ("spec_draft", k.spec_draft),
            ("spec_accepted", k.spec_accepted),
            ("preemptions", k.preemptions),
            ("evictions", k.evictions),
            ("rejections", k.rejections),
            ("steps", k.steps),
        ] {
            writeln!(self.log, "C {name} {v}").expect("write to String");
        }
        self.log
    }

    /// Drives plan/step/commit directly (as two C++ tests do), checking each plan with `check_plan`.
    fn run_manual(&mut self, mut check_plan: impl FnMut(&StepPlan)) {
        loop {
            let p = self.s.plan(self.rt.now_ms());
            if p.is_empty() {
                break;
            }
            check_plan(&p);
            let r = self.rt.step(&p).expect("fake runtime never fails");
            let events = self.s.commit(&p, &r, self.rt.now_ms());
            self.handle(events);
        }
    }
}

/// Nearest-rank percentile, as the C++ tests' `pct`.
fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let r = (p / 100.0 * v.len() as f64).ceil() - 1.0;
    v[r.clamp(0.0, (v.len() - 1) as f64) as usize]
}

/// Value of an `S` line in a recorded stream.
fn summary_of(log: &str, name: &str) -> f64 {
    let prefix = format!("S {name} ");
    let line = log
        .lines()
        .find(|l| l.starts_with(&prefix))
        .unwrap_or_else(|| panic!("no summary {name}"));
    let hex = line[prefix.len()..].split(' ').next().expect("hex field");
    f64::from_bits(u64::from_str_radix(hex, 16).expect("hex bits"))
}

#[test]
fn admission_limit_4_and_8() {
    for lim in [4, 8] {
        let c = Config {
            max_running: lim,
            slots: 8,
            ..Config::default()
        };
        let mut sim = Sim::new(c);
        for i in 1..=10 {
            sim.add(plain(i, prompt_of(i, 500), 20)).expect("admitted");
        }
        sim.step();
        assert_eq!(sim.s.running(), lim as usize);
        assert_eq!(sim.s.waiting(), 10 - lim as usize);
        let mut max_run = 0;
        while sim.step() {
            max_run = max_run.max(sim.s.running());
        }
        assert!(max_run <= lim as usize);
        assert!((1..=10).all(|i| sim.done(i)));
    }
}

#[test]
fn queue_order_priority_fifo() {
    let mut sim = Sim::new(Config {
        max_running: 1,
        ..Config::default()
    });
    sim.add(req(1, prompt_of(1, 300), 5, "", 0, "")).expect("ok");
    sim.add(req(2, prompt_of(2, 300), 5, "", 0, "")).expect("ok");
    sim.add(req(3, prompt_of(3, 300), 5, "", 5, "")).expect("ok");
    sim.add(req(4, prompt_of(4, 300), 5, "", 0, "")).expect("ok");
    sim.run();
    assert_eq!(sim.first_order, [3, 1, 2, 4]);
}

#[test]
fn tokens_exact_and_pages_return_to_baseline() {
    let mut sim = Sim::new(Config {
        park_on_finish: false,
        stall_budget_ms: 60.0, // C++ parity fixture
        ..Config::default()
    });
    let base = sim.s.pages_free();
    let plen = |i: u64| 700 + 997 * i as usize;
    let max_new = |i: u64| 50 + 13 * i as u32;
    for i in 1..=12 {
        sim.add(plain(i, prompt_of(i, plen(i)), max_new(i))).expect("ok");
    }
    let mut steps = 0;
    while sim.step() {
        steps += 1;
        if steps == 40 {
            sim.s.cancel(5, sim.rt.now_ms());
        }
        if steps == 60 {
            sim.s.finish(7, sim.rt.now_ms());
        }
    }
    let events = sim.s.take_events();
    sim.handle(events);
    for i in 1..=12 {
        assert!(sim.done(i), "request {i} not done");
        if i == 5 || i == 7 {
            continue;
        }
        let o = sim.out(i);
        assert_eq!(o.len(), max_new(i) as usize);
        let want: Vec<i32> = (0..o.len())
            .map(|k| FakeRuntime::token_at(i, (plen(i) + k) as i64))
            .collect();
        assert_eq!(o, want.as_slice(), "request {i}");
    }
    assert_eq!(sim.s.pages_free(), base);
    assert_eq!(sim.s.pages_used(), 0);
}

#[test]
fn over_cap_rejected() {
    let mut sim = Sim::new(Config {
        session_cap_tokens: 4096,
        ..Config::default()
    });
    let e = sim.add(plain(1, prompt_of(1, 5000), 10)).expect_err("over the cap");
    assert!(e.to_string().contains("per-session cap of 4096"), "{e}");
    sim.add(plain(2, prompt_of(2, 4000), 500)).expect("ok");
    sim.run();
    assert!(sim.done(2));
    assert_eq!(sim.out(2).len(), 96); // generation stops at the cap (4,096 - 4,000)
    let bad = Config {
        session_cap_tokens: 1_048_577,
        ..Config::default()
    };
    assert_eq!(Scheduler::new(bad).err(), Some(ConfigError::SessionCap));
    let ok = Scheduler::new(Config {
        session_cap_tokens: 1_048_576,
        ..Config::default()
    })
    .expect("the model maximum is allowed");
    assert_eq!(ok.config().session_cap_tokens, 1_048_576);
}

/// Full pages of a match of `m` tokens minus the SWA window (defaults: 1,024-token pages and window).
fn aligned_reuse(m: u32) -> u32 {
    (m - 1024) / 1024 * 1024
}

#[test]
fn prefix_reuse_multi_turn() {
    let mut sim = Sim::new(Config::default());
    let p1 = prompt_of(10, 5000);
    sim.add(req(1, p1.clone(), 50, "S", 0, "")).expect("ok");
    assert!(sim.until_done(1));
    assert_eq!(sim.cached[&1], 0);
    assert_eq!(sim.s.parked(), 1);
    // turn 2: whole previous turn + 2,000 new tokens -> exact resume of everything computed
    let mut p2 = p1;
    p2.extend_from_slice(sim.out(1));
    p2.extend(prompt_of(11, 2000));
    sim.add(req(2, p2.clone(), 30, "S", 0, "")).expect("ok");
    assert!(sim.until_done(2));
    assert_eq!(sim.cached[&2], 5000 + 50 - 1);
    assert_eq!(sim.s.parked(), 1); // turn 1's copy dropped (prefix of turn 2)
    // turn 3 diverges at 3,000: partial reuse at a page boundary minus the SWA window
    let mut p3 = p2;
    p3[3000] ^= 1;
    sim.add(req(3, p3, 10, "S", 0, "")).expect("ok");
    assert!(sim.until_done(3));
    assert_eq!(sim.cached[&3], aligned_reuse(3000));
    // another session, same salt: shares full pages of the resident prefix (no write to shared pages)
    let mut p4 = prompt_of(10, 5000);
    p4.push(42);
    sim.add(req(4, p4, 10, "T", 0, "")).expect("ok");
    assert!(sim.until_done(4));
    assert_eq!(sim.cached[&4], aligned_reuse(5000));
    // different salt: nothing shared
    sim.add(req(5, prompt_of(10, 5000), 10, "U", 0, "other-salt"))
        .expect("ok");
    assert!(sim.until_done(5));
    assert_eq!(sim.cached[&5], 0);
    let k = *sim.s.counters();
    assert_eq!(k.prefix_hits, 5049 + 1024 + 3072);
    println!(
        "  prefix reuse: queries {} tokens, hits {} tokens",
        k.prefix_queries, k.prefix_hits
    );
    for i in 1..=5 {
        let v = f64::from(sim.cached[&i]);
        sim.summary(&format!("cached_{i}"), v);
    }
    assert_fixture("prefix_reuse", &sim.finish_log());
}

#[test]
fn eviction_lru_under_pressure() {
    let mut sim = Sim::new(Config {
        pool_tokens: 16 * 1024,
        session_cap_tokens: 16 * 1024, // one session at the cap must fit the pool
        ..Config::default()
    });
    for i in 1..=4 {
        // 4 parked sessions of 3 pages each (3,000 + 20 tokens)
        sim.add(req(i, prompt_of(i, 3000), 20, &format!("s{i}"), 0, ""))
            .expect("ok");
        assert!(sim.until_done(i));
    }
    assert_eq!(sim.s.parked(), 4);
    assert_eq!(sim.s.pages_used(), 12);
    sim.add(plain(9, prompt_of(9, 9000), 10)).expect("ok"); // needs 9 pages: evicts the two least recently used
    assert!(sim.until_done(9));
    assert!(sim.s.counters().evictions >= 2);
    // session 1 (oldest) lost its KV, session 4 (newest) kept it
    sim.add(req(11, prompt_of(1, 3000), 5, "s1", 0, "")).expect("ok");
    assert!(sim.until_done(11));
    assert_eq!(sim.cached[&11], 0);
    sim.add(req(14, prompt_of(4, 3000), 5, "s4", 0, "")).expect("ok");
    assert!(sim.until_done(14));
    assert!(sim.cached[&14] > 0);
    let (c11, c14) = (f64::from(sim.cached[&11]), f64::from(sim.cached[&14]));
    sim.summary("cached_11", c11);
    sim.summary("cached_14", c14);
    assert_fixture("eviction", &sim.finish_log());
}

#[test]
fn preemption_when_pool_exhausted() {
    let mut sim = Sim::new(Config {
        pool_tokens: 12 * 1024,
        session_cap_tokens: 12 * 1024, // one session at the cap must fit the pool
        park_on_finish: false,
        stall_budget_ms: 60.0, // C++ parity fixture
        ..Config::default()
    });
    for i in 1..=3 {
        sim.add(plain(i, prompt_of(i, 3000), 2500)).expect("ok");
    }
    sim.run();
    let preemptions = sim.s.counters().preemptions;
    assert!(preemptions > 0);
    for i in 1..=3 {
        assert!(sim.done(i));
        let want: Vec<i32> = (0..2500).map(|k| FakeRuntime::token_at(i, 3000 + k)).collect();
        assert_eq!(sim.out(i), want.as_slice(), "request {i}");
    }
    assert_eq!(sim.s.pages_used(), 0);
    println!("  preemption: {preemptions} preemptions, outputs identical to the unpreempted token sequence");
}

#[test]
fn cancel_frees() {
    let mut sim = Sim::new(Config::default());
    sim.add(plain(1, prompt_of(1, 4000), 1000)).expect("ok");
    for _ in 0..10 {
        sim.step();
    }
    assert!(sim.s.pages_used() > 0);
    sim.s.cancel(1, sim.rt.now_ms());
    let events = sim.s.take_events();
    sim.handle(events);
    assert!(sim.done(1));
    assert_eq!(sim.s.pages_used(), 0);
    assert_eq!(sim.s.running(), 0);
}

#[test]
fn step_shape_limits() {
    let mut sim = Sim::new(Config {
        max_running: 8,
        ..Config::default()
    });
    for i in 1..=8 {
        sim.add(plain(i, prompt_of(i, 3000 + 100 * i as usize), 200))
            .expect("ok");
    }
    sim.run_manual(|p| {
        let prefill: Vec<&Segment> = p.segs.iter().filter(|g| g.kind == SegKind::Prefill).collect();
        assert!(prefill.len() <= 8);
        assert!(p.prefill_rows <= 2048);
        assert!(prefill.iter().all(|g| g.width <= 2048));
        assert!(
            p.segs
                .iter()
                .filter(|g| g.kind == SegKind::Decode)
                .all(|g| g.width <= 8)
        );
        assert!(p.decode_rows + p.prefill_rows <= 2112);
    });
    assert!((1..=8).all(|i| sim.done(i)));
    let k = sim.s.counters();
    assert!(k.spec_draft > 0 && k.spec_accepted > 0 && k.spec_accepted <= k.spec_draft);
}

#[test]
fn width_hook() {
    let mut sim = Sim::new(Config {
        width_hook: Some(WidthHook(Arc::new(|_, _| 3))),
        ..Config::default()
    });
    sim.add(plain(1, prompt_of(1, 500), 100)).expect("ok");
    let mut seen = false;
    sim.run_manual(|p| {
        for g in p.segs.iter().filter(|g| g.kind == SegKind::Decode) {
            assert!(g.width <= 4);
            seen |= g.width == 4;
        }
    });
    assert!(seen);
}

/// 3 sessions decode (k = 7, 45K contexts) while a 4th session sends a 6,000-token turn on a 45K cached prefix.
/// Simulated with the cost model (config B coefficients), not measured. Returns the recorded stream.
fn interleave_scenario(c: &Config, label: &str) -> String {
    let mut sim = Sim::new(c.clone());
    let px = prompt_of(100, 45056);
    sim.add(req(100, px.clone(), 1, "X", 0, "")).expect("ok");
    assert!(sim.until_done(100));
    for i in 1..=3 {
        sim.add(plain(i, prompt_of(i, 45056), 200_000)).expect("ok");
    }
    // run until the three decoders are all decoding
    for _ in 0..100_000 {
        sim.step();
        if (1..=3).all(|i| !sim.out(i).is_empty()) {
            break;
        }
    }
    for _ in 0..20 {
        sim.step();
    }
    let decode_only = *sim.step_ms.last().expect("steps ran");
    let mut p2 = px;
    p2.extend_from_slice(sim.out(100));
    p2.extend(prompt_of(101, 6000));
    sim.add(req(200, p2, 50, "X", 0, "")).expect("ok");
    let first_step = sim.step_ms.len();
    while !sim.first_ms.contains_key(&200) {
        sim.step();
    }
    let ttft = sim.first_ms[&200] - sim.submit_ms[&200];
    let (mut worst, mut budget_excess) = (0.0_f64, 0.0_f64);
    for k in first_step..sim.step_ms.len() {
        worst = worst.max(sim.step_ms[k]);
        if sim.step_has_prefill[k] {
            budget_excess = budget_excess.max(sim.step_prefill_ms[k] - c.stall_budget_ms);
        }
    }
    let cached = sim.cached[&200];
    println!(
        "  [simulated with cost model, not measured] {label}: TTFT {ttft:.0} ms (cached {cached}), decode-only step \
         {decode_only:.1} ms, worst step during prefill {worst:.1} ms (decoder stall {:.1}x)",
        worst / decode_only
    );
    sim.summary("ttft_ms", ttft);
    sim.summary("cached_200", f64::from(cached));
    sim.summary("decode_only_ms", decode_only);
    sim.summary("worst_step_ms", worst);
    sim.summary("stall_x", worst / decode_only);
    sim.summary("budget_excess_ms", budget_excess);
    sim.finish_log()
}

#[test]
fn interleave_ttft_and_stall() {
    let c = Config {
        stall_budget_ms: 60.0, // C++ parity fixture: budget 60 ms, min chunk 128, urgency 0.8 x 5 s
        ..Config::default()
    };
    let log = interleave_scenario(&c, "rule (budget 60 ms)");
    assert!(summary_of(&log, "ttft_ms") <= c.ttft_target_ms);
    assert!(summary_of(&log, "budget_excess_ms") <= 1e-6); // no urgency: every chunk stayed inside the budget
    let stall = summary_of(&log, "stall_x");
    assert!(stall < 3.5);
    let b = Config {
        stall_budget_ms: 1e9, // config B-like: always a 2,048-token chunk
        ..Config::default()
    };
    let log_b = interleave_scenario(&b, "fixed 2,048 chunk (config B shape)");
    assert!(summary_of(&log_b, "stall_x") > stall);
}

#[test]
fn default_chunk_policy_uses_max_chunk_under_decode_load() {
    let s = Scheduler::new(Config::default()).expect("default config is valid");
    assert!(s.config().stall_budget_ms.is_infinite());
    assert_eq!(s.config().max_chunk, 2048);
    // 4 or 8 sessions decoding (32 or 64 rows): still chooses full max_chunk across all context lengths
    for decode_rows in [0, 1, 8, 32, 64] {
        for ctx in [0, 16_384, 49_152, 90_112, 200_000] {
            assert_eq!(s.choose_chunk(decode_rows, ctx, &[]), 2048);
        }
    }
    // clamps cleanly to t_max - decode_rows when decode rows eat into the 2,048-row prefill room
    assert_eq!(s.choose_chunk(80, 49_152, &[]), 2112 - 80);
    // honours smaller explicit max_chunk
    let s512 = Scheduler::new(Config {
        max_chunk: 512,
        ..Config::default()
    })
    .expect("valid config");
    assert_eq!(s512.choose_chunk(32, 49_152, &[]), 512);
    // end-to-end: default config matches the fixed 2,048-row interleave fixture
    let log_def = interleave_scenario(&Config::default(), "default (unthrottled 2,048 chunk)");
    assert_fixture("interleave_fixed", &log_def);
}

struct Arm {
    label: &'static str,
    scale: f64,
    order: PrefillOrder,
    budget: f64,
}

/// Closed-loop agent workload: 4 sessions x 20 turns, first turns staggered by 15 s (30-51K cold prompts), then
/// uncached suffixes per turn shaped like the fleet's p50 / p90 / p99 (1.6K / 6K / 19K tokens: P9 README:72-73),
/// outputs 124 / 344 / 871 tokens. Simulated with the cost model, not measured. Returns the recorded stream.
fn closed_loop(arm: &Arm) -> String {
    let mut c = Config {
        prefill_order: arm.order,
        stall_budget_ms: arm.budget,
        ..Config::default()
    };
    if arm.budget > 1e8 {
        c.urgent_stall_cap_ms = 1e9;
    }
    let mut sim = Sim::with_cost(
        c.clone(),
        FakeCost {
            scale: arm.scale,
            ..FakeCost::default()
        },
    );
    const SESSIONS: usize = 4;
    const TURNS: usize = 20;
    // per session: 13 x 1.6K, 3 x 3K, 3 x 6K, 1 x 19K (the 19K turn of each session at a different turn)
    let suffix_of = |s: usize, t: usize| {
        const PAT: [usize; 19] = [
            1600, 1600, 3000, 1600, 6000, 1600, 1600, 1600, 3000, 1600, 6000, 1600, 1600, 1600, 3000, 1600, 6000, 1600,
            1600,
        ];
        if t == 4 + 4 * s {
            19000
        } else {
            PAT[(t - 1 + 5 * s) % 19]
        }
    };
    const OUTLEN: [u32; 3] = [124, 344, 871];
    let mut hist: Vec<Vec<i32>> = vec![Vec::new(); SESSIONS];
    let mut turn = [0_usize; SESSIONS];
    let (mut warm, mut cold, mut t6k, mut t19k) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut next_id = 1_u64;
    let mut owner: BTreeMap<u64, usize> = BTreeMap::new();
    let mut suffix: BTreeMap<u64, usize> = BTreeMap::new();
    let mut submit = |sim: &mut Sim, hist: &mut [Vec<i32>], s: usize, t: usize| {
        let add = if t == 0 { 30000 + 7000 * s } else { suffix_of(s, t) };
        hist[s].extend(prompt_of(5000 + s as u64 * 100 + t as u64, add));
        let id = next_id;
        next_id += 1;
        sim.add(req(
            id,
            hist[s].clone(),
            OUTLEN[(t + s) % 3],
            &format!("sess{s}"),
            0,
            "",
        ))
        .expect("ok");
        (id, add)
    };
    let mut started = [false; SESSIONS];
    let mut seen_done: BTreeMap<u64, bool> = BTreeMap::new();
    let mut finished_sessions = 0;
    while finished_sessions < SESSIONS {
        for s in 0..SESSIONS {
            if !started[s] && sim.rt.now_ms() >= 15000.0 * s as f64 {
                started[s] = true;
                let (id, add) = submit(&mut sim, &mut hist, s, turn[s]);
                owner.insert(id, s);
                suffix.insert(id, add);
            }
        }
        if !sim.step() {
            sim.rt.advance(10.0); // idle: let virtual time pass to the next start
        }
        let newly: Vec<u64> = sim
            .done
            .iter()
            .filter(|&(id, &d)| d && !seen_done.contains_key(id))
            .map(|(&id, _)| id)
            .collect();
        for id in newly {
            seen_done.insert(id, true);
            let s = owner[&id];
            let t = sim.first_ms.get(&id).copied().unwrap_or(0.0) - sim.submit_ms[&id];
            if turn[s] == 0 {
                cold.push(t);
            } else {
                warm.push(t);
                match suffix[&id] {
                    6000 => t6k.push(t),
                    19000 => t19k.push(t),
                    _ => {}
                }
            }
            let out = sim.out(id).to_vec();
            hist[s].extend_from_slice(&out);
            turn[s] += 1;
            if turn[s] < TURNS {
                let (nid, add) = submit(&mut sim, &mut hist, s, turn[s]);
                owner.insert(nid, s);
                suffix.insert(nid, add);
            } else {
                finished_sessions += 1;
            }
        }
    }
    let dec_steps: Vec<f64> = sim
        .step_ms
        .iter()
        .zip(&sim.step_decode_rows)
        .filter(|&(_, &rows)| rows > 0)
        .map(|(&ms, _)| ms)
        .collect();
    let k = *sim.s.counters();
    let hit_pct = 100.0 * k.prefix_hits as f64 / k.prefix_queries.max(1) as f64;
    println!(
        "  [simulated with cost model, not measured] {}: warm TTFT (n={}) p50 {:.0} / p90 {:.0} / p99 {:.0} ms; 6K \
         turns max {:.0} ms; 19K turns {:.0}-{:.0} ms; cold first turns {:.0}-{:.0} ms; steps with decode rows p50 \
         {:.1} / p99 {:.1} / max {:.1} ms; prefix hits {hit_pct:.1} %",
        arm.label,
        warm.len(),
        pct(&warm, 50.0),
        pct(&warm, 90.0),
        pct(&warm, 99.0),
        pct(&t6k, 100.0),
        pct(&t19k, 0.0),
        pct(&t19k, 100.0),
        pct(&cold, 0.0),
        pct(&cold, 100.0),
        pct(&dec_steps, 50.0),
        pct(&dec_steps, 99.0),
        pct(&dec_steps, 100.0)
    );
    assert_eq!(warm.len(), SESSIONS * (TURNS - 1));
    if arm.scale == 1.0 && arm.budget < 1e8 {
        assert!(pct(&warm, 90.0) <= c.ttft_target_ms);
        assert!(pct(&t6k, 100.0) <= c.ttft_target_ms);
        assert!(pct(&dec_steps, 100.0) <= c.cost_base_ms + 64.0 * c.cost_row_ms + c.urgent_stall_cap_ms + 1.0);
    }
    for (name, v) in [
        ("warm_n", warm.len() as f64),
        ("warm_p50_ms", pct(&warm, 50.0)),
        ("warm_p90_ms", pct(&warm, 90.0)),
        ("warm_p99_ms", pct(&warm, 99.0)),
        ("ttft_6k_max_ms", pct(&t6k, 100.0)),
        ("ttft_19k_min_ms", pct(&t19k, 0.0)),
        ("ttft_19k_max_ms", pct(&t19k, 100.0)),
        ("cold_min_ms", pct(&cold, 0.0)),
        ("cold_max_ms", pct(&cold, 100.0)),
        ("decode_step_p50_ms", pct(&dec_steps, 50.0)),
        ("decode_step_p99_ms", pct(&dec_steps, 99.0)),
        ("decode_step_max_ms", pct(&dec_steps, 100.0)),
        ("prefix_hit_pct", hit_pct),
    ] {
        sim.summary(name, v);
    }
    sim.finish_log()
}

#[test]
fn interleave_closed_loop_p99() {
    for arm in [
        Arm {
            label: "rule, FIFO",
            scale: 1.0,
            order: PrefillOrder::Fifo,
            budget: 60.0,
        },
        Arm {
            label: "rule, SRPT",
            scale: 1.0,
            order: PrefillOrder::Srpt,
            budget: 60.0,
        },
        Arm {
            label: "rule, FIFO, runtime 1.5x slower than estimate",
            scale: 1.5,
            order: PrefillOrder::Fifo,
            budget: 60.0,
        },
        Arm {
            label: "fixed 2,048 chunk (config B shape)",
            scale: 1.0,
            order: PrefillOrder::Fifo,
            budget: 1e9,
        },
    ] {
        let _log = closed_loop(&arm);
    }
}

/// The paths the other fixtures leave out (review S2): priorities, width hook, session cap, slot stealing, eviction
/// score with a size weight, salts, small pages, SRPT, parking on cancel, rejection, adoption with outputs.
#[test]
fn mixed_paths() {
    let c = Config {
        slots: 4,
        max_running: 3,
        page_tokens: 256,
        pool_tokens: 40 * 256,
        session_cap_tokens: 6000,
        swa_recompute_tokens: 512,
        evict_size_weight: 0.37,
        park_on_cancel: true,
        prefill_order: PrefillOrder::Srpt,
        stall_budget_ms: 45.0,
        width_hook: Some(WidthHook(Arc::new(|id, k| {
            u32::try_from((id * 3 + u64::from(k)) % 9).expect("below 9")
        }))),
        ..Config::default()
    };
    let mut sim = Sim::new(c);
    sim.log_finish = true;
    let n = 16_usize;
    let mut prompts: Vec<Vec<i32>> = vec![Vec::new(); n];
    let mut rejected = 0_u32;
    for step in 0..200_000_usize {
        if step % 6 == 0 && step / 6 < n {
            let i = step / 6;
            let p = if i >= 5 {
                let mut p = prompts[i - 5].clone();
                let prev = (i - 4) as u64;
                if sim.done(prev) {
                    p.extend_from_slice(sim.out(prev));
                }
                p.extend(prompt_of(200 + i as u64, 300 + 211 * (i % 7)));
                p
            } else {
                prompt_of(200 + i as u64, if i == 4 { 6000 } else { 900 + 400 * i })
            };
            prompts[i] = p.clone();
            let max_new = if i == 2 { 100_000 } else { 40 + 37 * (i as u32 % 6) };
            let salt = if i % 4 == 3 { "z" } else { "" };
            let rq = req(i as u64 + 1, p, max_new, &format!("m{}", i % 5), (i % 3) as i32, salt);
            if sim.add(rq).is_err() {
                rejected += 1;
            }
        }
        if step == 50 {
            sim.s.cancel(4, sim.rt.now_ms());
        }
        if step == 90 {
            sim.s.finish(7, sim.rt.now_ms());
        }
        if !sim.step() {
            if step > 6 * n {
                break;
            }
            sim.rt.advance(5.0);
        }
    }
    let events = sim.s.take_events();
    sim.handle(events);
    sim.summary("rejected", f64::from(rejected));
    let k = *sim.s.counters();
    assert!(k.preemptions > 0 && k.evictions > 0 && k.prefix_hits > 0 && k.rejections == 3);
    let log = sim.finish_log();
    assert!(log.contains(" cap\n"), "the session cap ends one request");
}

#[test]
fn engine_backend_threaded_smoke() {
    let be =
        EngineBackend::spawn(Config::default(), || Ok::<_, Infallible>(FakeRuntime::default())).expect("valid config");
    let out: Arc<Mutex<BTreeMap<u64, Vec<i32>>>> = Arc::default();
    let rejected: Arc<Mutex<Vec<StepOutput>>> = Arc::default();
    let done = Arc::new(AtomicUsize::new(0));
    for i in 1..=6 {
        let (out, done) = (Arc::clone(&out), Arc::clone(&done));
        be.submit(
            plain(i, prompt_of(i, 1000), 64),
            Box::new(move |o: StepOutput| {
                out.lock()
                    .expect("lock")
                    .entry(i)
                    .or_default()
                    .extend_from_slice(&o.tokens);
                if o.done {
                    done.fetch_add(1, Ordering::SeqCst);
                }
            }),
        );
    }
    {
        let (rejected, done) = (Arc::clone(&rejected), Arc::clone(&done));
        be.submit(
            plain(99, prompt_of(99, 300_000), 5),
            Box::new(move |o: StepOutput| {
                rejected.lock().expect("lock").push(o);
                done.fetch_add(1, Ordering::SeqCst);
            }),
        );
    }
    let t0 = Instant::now();
    while done.load(Ordering::SeqCst) < 7 && t0.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(done.load(Ordering::SeqCst), 7);
    let rejected = rejected.lock().expect("lock");
    assert_eq!(rejected.len(), 1);
    assert!(rejected[0].error.is_some() && rejected[0].done);
    let out = out.lock().expect("lock");
    for i in 1..=6 {
        assert_eq!(out[&i].len(), 64);
        assert_eq!(out[&i][0], FakeRuntime::token_at(i, 1000));
    }
    // metrics are published after the iteration that delivered the last callback
    let mut m = be.metrics();
    while m.generation_tokens != 6 * 64 && t0.elapsed() < Duration::from_secs(3) {
        std::thread::sleep(Duration::from_millis(1));
        m = be.metrics();
    }
    assert_eq!(m.running, 0);
    assert_eq!(m.generation_tokens, 6 * 64);
}

/// Review S2: the session cap reaches `StepOutput`; a dead loop thread is unhealthy and answers submits with an error.
type Outs = Arc<Mutex<Vec<StepOutput>>>;

fn collect(outs: &Outs) -> ink_backend::StepFn {
    let outs = Arc::clone(outs);
    Box::new(move |o| outs.lock().expect("lock").push(o))
}

#[test]
fn engine_backend_cap_and_dead_loop() {
    let wait_for = |outs: &Outs, n: usize| {
        let t0 = Instant::now();
        while outs.lock().expect("lock").iter().filter(|o| o.done).count() < n && t0.elapsed() < Duration::from_secs(2)
        {
            std::thread::sleep(Duration::from_millis(1));
        }
    };

    let be = EngineBackend::spawn(
        Config {
            session_cap_tokens: 1100,
            ..Config::default()
        },
        || Ok::<_, Infallible>(FakeRuntime::default()),
    )
    .expect("valid config");
    assert!(be.healthy());
    let outs: Outs = Arc::default();
    be.submit(plain(1, prompt_of(1, 1000), 500), collect(&outs));
    wait_for(&outs, 1);
    {
        let outs = outs.lock().expect("lock");
        let last = outs.last().expect("outputs");
        assert!(last.done && last.session_cap && last.error.is_none());
        assert_eq!(outs.iter().map(|o| o.tokens.len()).sum::<usize>(), 100);
        assert!(outs.iter().rev().skip(1).all(|o| !o.session_cap && !o.done));
    }

    struct Panics;
    impl ModelRuntime for Panics {
        fn caps(&self) -> ink_sched::RuntimeCaps {
            ink_sched::RuntimeCaps::default()
        }
        fn step(&mut self, _: &StepPlan) -> Result<Vec<ink_sched::SegResult>, ink_sched::StepError> {
            panic!("runtime bug (expected by the test)");
        }
        fn now_ms(&self) -> f64 {
            0.0
        }
    }
    let be = EngineBackend::spawn(Config::default(), || Ok::<_, Infallible>(Panics)).expect("valid config");
    be.submit(plain(1, prompt_of(1, 100), 5), Box::new(|_| {}));
    let t0 = Instant::now();
    while be.healthy() && t0.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!be.healthy());
    let outs: Outs = Arc::default();
    be.submit(plain(2, prompt_of(2, 100), 5), collect(&outs));
    let outs = outs.lock().expect("lock");
    assert!(outs.len() == 1 && outs[0].done && outs[0].error.as_deref() == Some("scheduler loop stopped"));
}

/// Review S2: a sequence of a failed step is freed even with `park_on_cancel` (its slot state is unknown).
#[test]
fn abort_never_parks() {
    let mut sim = Sim::new(Config {
        park_on_cancel: true,
        ..Config::default()
    });
    sim.add(plain(1, prompt_of(1, 3000), 50)).expect("ok");
    for _ in 0..3 {
        sim.step();
    }
    sim.s.cancel(1, sim.rt.now_ms());
    assert_eq!(sim.s.parked(), 1, "cancel parks with park_on_cancel");
    sim.add(plain(2, prompt_of(2, 3000), 50)).expect("ok");
    for _ in 0..3 {
        sim.step();
    }
    let parked_before = sim.s.parked();
    sim.s.abort(2, sim.rt.now_ms());
    assert_eq!(sim.s.parked(), parked_before, "abort frees instead of parking");
    assert_eq!(sim.s.running() + sim.s.waiting(), 0);
    sim.check();
    let events = sim.s.take_events();
    assert!(events.iter().any(|e| e.seq == 2 && e.finish == Some(Finish::Done)));
}

#[test]
fn config_rejects_unschedulable_shapes() {
    for c in [
        Config {
            t_max: 0,
            ..Config::default()
        },
        Config {
            max_prefill_rows: 0,
            ..Config::default()
        },
        Config {
            max_decode_rows: 0,
            ..Config::default()
        },
        Config {
            t_max: 4,
            ..Config::default()
        },
    ] {
        assert_eq!(Scheduler::new(c).err(), Some(ConfigError::Rows));
    }
    // a lone session at the cap must fit the pool (it would otherwise preempt itself and recompute forever)
    let c = Config {
        pool_tokens: 16 * 1024 + 100,
        session_cap_tokens: 16 * 1024 + 1,
        ..Config::default()
    };
    assert_eq!(
        Scheduler::new(c).err(),
        Some(ConfigError::SessionCapOverPool { pool: 16 * 1024 })
    );
}

/// Review S2 (found by the property test): pages shared only among parked sequences are freed by eviction, so they
/// count for admission. The C++ counted refcount-1 pages only, and request 4 here waited forever.
#[test]
fn admission_counts_pages_shared_by_parked() {
    let mut sim = Sim::new(Config {
        pool_tokens: 6 * 1024,
        session_cap_tokens: 6 * 1024,
        max_running: 1,
        slots: 1,
        page_tokens: 64,
        swa_recompute_tokens: 0,
        ..Config::default()
    });
    let p2 = prompt_of(9, 4353);
    let mut p3 = p2.clone();
    p3.extend(prompt_of(10, 1));
    sim.add(plain(1, prompt_of(8, 1), 1)).expect("ok");
    sim.add(req(3, p3, 13, "s0", 1, "x")).expect("ok");
    for _ in 0..13 {
        sim.step();
    }
    sim.add(req(2, p2, 1, "s0", 0, "x")).expect("ok"); // shares 68 pages with parked request 3
    sim.add(plain(4, prompt_of(11, 1793), 1)).expect("ok"); // 29 pages: needs the shared pages evicted
    sim.run();
    for id in 1..=4 {
        assert!(sim.done(id), "request {id} not done");
    }
}

/// `PrefixReuse::ExactResume` (a runtime with its own page tables): a parked sequence resumes exactly in its slot;
/// nothing else is reused, no page is shared and no slot is reset above position 0.
#[test]
fn exact_resume_reuses_parked_prefixes_only() {
    let mut sim = Sim::new(Config {
        prefix_reuse: PrefixReuse::ExactResume,
        ..Config::default()
    });
    sim.own_pages_only = true;
    let p1 = prompt_of(10, 5000);
    sim.add(req(1, p1.clone(), 50, "S", 0, "")).expect("ok");
    assert!(sim.until_done(1));
    let mut p2 = p1;
    p2.extend_from_slice(sim.out(1));
    p2.extend(prompt_of(11, 2000));
    sim.add(req(2, p2.clone(), 30, "S", 0, "")).expect("ok");
    assert!(sim.until_done(2));
    assert_eq!(sim.cached[&2], 5000 + 50 - 1, "exact resume of everything computed");
    // divergence, another session with the same prefix, a parked prefix whose slot was taken: all recomputed
    let mut p3 = p2.clone();
    p3[3000] ^= 1;
    sim.add(req(3, p3, 10, "S", 0, "")).expect("ok");
    assert!(sim.until_done(3));
    let mut p4 = prompt_of(10, 5000);
    p4.push(42);
    sim.add(req(4, p4, 10, "T", 0, "")).expect("ok");
    assert!(sim.until_done(4));
    assert_eq!((sim.cached[&3], sim.cached[&4]), (0, 0));
    // turn 2 is still parked in its own slot: its continuation resumes exactly
    let mut p5 = p2;
    p5.extend_from_slice(sim.out(2));
    p5.push(7);
    sim.add(req(5, p5, 5, "S", 0, "")).expect("ok");
    assert!(sim.until_done(5));
    assert_eq!(sim.cached[&5], 5000 + 50 + 2000 + 30 - 1);
}

/// `PrefixReuse::SlotRollback` with `exact_retry`: an exact retry of a parked prompt is served from the slot's
/// checkpoint without re-prefilling it (the whole prompt is cached), a strict prefix shorter than the checkpoint
/// and a longer follow-up take the pristine slot-rollback path instead. Every plan is checked against the slot
/// model (lengths, rollbacks only to a checkpoint, pages per slot).
#[test]
fn exact_retry_reuses_the_whole_prompt_and_other_prompts_keep_the_rollback_path() {
    let mut sim = Sim::new(Config {
        prefix_reuse: PrefixReuse::SlotRollback,
        exact_retry: true,
        trim_parked_pages: false,
        spec_k: 7,
        drafting: Drafting::Any,
        ..Config::default()
    });
    sim.slot_model = Some(SlotModel::new(8));
    let p1 = prompt_of(10, 3000);
    sim.add(req(1, p1.clone(), 5, "S", 0, "")).expect("ok");
    assert!(sim.until_done(1));
    // an exact retry of the parked prompt: the whole prompt (P) is cached, not P - 1
    sim.add(req(2, p1.clone(), 5, "S", 0, "")).expect("ok");
    assert!(sim.until_done(2));
    assert_eq!(sim.cached[&2], 3000, "the whole prompt (P) is cached");
    // a strict prefix shorter than the checkpoint: not an exact retry, it takes the pristine path
    let prefix = p1[..2500].to_vec();
    sim.add(req(3, prefix, 5, "S", 0, "")).expect("ok");
    assert!(sim.until_done(3));
    assert_eq!(
        sim.cached[&3], 0,
        "a strict prefix shorter than the checkpoint reuses nothing"
    );
    // a longer follow-up resumes in the parked slot at the checkpoint (the pristine rollback path)
    let mut p4 = p1.clone();
    p4.extend(prompt_of(11, 2000));
    sim.add(req(4, p4, 5, "S", 0, "")).expect("ok");
    assert!(sim.until_done(4));
    assert_eq!(
        sim.cached[&4], 3000,
        "a longer follow-up resumes at the previous prompt's end (the checkpoint)"
    );
}

/// The measured follow-up case: a turn is re-sent while the previous turn's parked slot still offers a rollback
/// into its prompt end (here it reuses `len - 20`) and a re-sent turn's own parked slot offers the saved row. The
/// saved-row path is taken because it reuses the whole prompt (`c == tokens.len()`), while every prefill-start path
/// is capped at `len - 1` by `limit`, so no other path can give at least as many reused tokens. The plan is a single
/// Reuse segment with no prefill, no decode and no adoption, and the seq's first event carries the whole prompt as
/// cached; the saved-row start speculates, so preferring it is also the faster choice.
#[test]
fn exact_retry_path_with_both_candidates_emits_the_reuse_segment() {
    let mut sim = Sim::new(Config {
        prefix_reuse: PrefixReuse::SlotRollback,
        exact_retry: true,
        trim_parked_pages: false,
        spec_k: 7,
        drafting: Drafting::Any,
        ..Config::default()
    });
    sim.slot_model = Some(SlotModel::new(8));
    let p1 = prompt_of(10, 3000);
    sim.add(req(1, p1.clone(), 5, "S", 0, "")).expect("ok");
    assert!(sim.until_done(1));
    // a follow-up turn: its pristine rollback candidate (the first turn's parked slot) reuses 3,000 of its 3,020
    // tokens and prefills the 20 new ones; its own checkpoint is at 3,020
    let mut p2 = p1.clone();
    p2.extend(prompt_of(11, 20));
    sim.add(req(2, p2.clone(), 5, "S", 0, "")).expect("ok");
    assert!(sim.until_done(2));
    assert_eq!(
        sim.cached[&2], 3000,
        "the follow-up rolls back to the first turn's prompt end"
    );
    // re-sending the follow-up: its saved row reuses the whole 3,020 tokens, more than the rollback candidate's
    // 3,000; the first plan is a single Reuse segment, no prefill, no decode
    sim.add(req(3, p2.clone(), 5, "S", 0, "")).expect("ok");
    let mut seen = false;
    sim.run_manual(|p| {
        if p.segs.iter().any(|g| g.seq == 3) && !seen {
            seen = true;
            assert!(
                p.segs.iter().all(|g| g.kind == SegKind::Reuse),
                "the exact retry's plan carries only the Reuse segment: {:?}",
                p
            );
            assert_eq!(p.prefill_rows, 0, "the exact retry prefills nothing");
            assert_eq!(p.decode_rows, 0, "the Reuse segment carries no decode rows");
        }
    });
    assert!(seen, "the exact-retry seq was planned");
    assert_eq!(sim.cached.get(&3).copied(), Some(3020));
}

/// `PrefixReuse::SlotRollback`: a follow-up turn whose prompt extends the previous prompt but not the previous
/// reply resumes in the parked slot at the previous prompt's end (the checkpoint); a whole-sequence prefix still
/// resumes exactly; another session or salt gets nothing. Every plan is checked against a model of the runtime's
/// slots (lengths, rollbacks only to a checkpoint, pages per slot).
#[test]
fn slot_rollback_resumes_at_the_previous_prompt_end() {
    let mut sim = Sim::new(Config {
        prefix_reuse: PrefixReuse::SlotRollback,
        trim_parked_pages: false,
        spec_k: 7,
        drafting: Drafting::Any,
        ..Config::default()
    });
    sim.own_pages_only = true;
    sim.slot_model = Some(SlotModel::new(8));
    let p1 = prompt_of(10, 5000);
    sim.add(req(1, p1.clone(), 300, "S", 0, "")).expect("ok");
    assert!(sim.until_done(1));
    // turn 2 carries another reply than the one generated (teacher-forced history): resume at 5000
    let mut p2 = p1.clone();
    p2.extend(prompt_of(12, 300));
    p2.extend(prompt_of(11, 2000));
    sim.add(req(2, p2.clone(), 40, "S", 0, "")).expect("ok");
    assert!(sim.until_done(2));
    assert_eq!(sim.cached[&2], 5000, "resumed at the previous prompt's end");
    // turn 3 extends turn 2 with its own reply: everything computed resumes, the reply's decode rows included
    let mut p3 = p2.clone();
    p3.extend_from_slice(sim.out(2));
    p3.push(7);
    sim.add(req(3, p3.clone(), 20, "S", 0, "")).expect("ok");
    assert!(sim.until_done(3));
    assert_eq!(sim.cached[&3], 7300 + 40 - 1);
    // turn 4 extends turn 3's prompt but not its reply: back to turn 3's prompt end (its two-token prefill)
    let mut p4 = p3.clone();
    p4.extend(prompt_of(13, 900));
    sim.add(req(4, p4, 10, "S", 0, "")).expect("ok");
    assert!(sim.until_done(4));
    assert_eq!(
        sim.cached[&4] as usize,
        p3.len(),
        "turn 3's checkpoint at the end of its prompt"
    );
    // another salt and a diverging prompt get nothing
    let mut p5 = p1;
    p5.push(1);
    sim.add(req(5, p5, 10, "T", 0, "other")).expect("ok");
    assert!(sim.until_done(5));
    assert_eq!(sim.cached[&5], 0);
    assert!(sim.slot_model.as_ref().expect("model").rollbacks >= 2);
}

/// A runtime with its own page tables and pages narrows the scheduler: exact-resume reuse, its pool, a session cap
/// within it; every plan names the slots nobody holds.
#[test]
fn engine_backend_narrows_to_a_runtime_with_own_pages() {
    struct OwnPages {
        inner: FakeRuntime,
        plans: Arc<Mutex<Vec<StepPlan>>>,
    }
    impl ModelRuntime for OwnPages {
        fn caps(&self) -> RuntimeCaps {
            RuntimeCaps {
                kv_pages: Some(8),
                ..RuntimeCaps::default()
            }
        }
        fn step(&mut self, plan: &StepPlan) -> Result<Vec<SegResult>, StepError> {
            self.plans.lock().expect("lock").push(plan.clone());
            self.inner.step(plan)
        }
        fn now_ms(&self) -> f64 {
            self.inner.now_ms()
        }
    }
    let plans: Arc<Mutex<Vec<StepPlan>>> = Arc::default();
    let be = EngineBackend::spawn(Config::default(), {
        let plans = Arc::clone(&plans);
        move || {
            Ok::<_, Infallible>(OwnPages {
                inner: FakeRuntime::default(),
                plans,
            })
        }
    })
    .expect("the session cap is narrowed to the runtime's 8 pages, not refused");
    let outs: Outs = Arc::default();
    be.submit(plain(1, prompt_of(1, 9000), 5), collect(&outs));
    be.submit(plain(2, prompt_of(2, 3000), 5), collect(&outs));
    let t0 = Instant::now();
    while outs.lock().expect("lock").iter().filter(|o| o.done).count() < 2 && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let outs = outs.lock().expect("lock");
    let errors: Vec<&str> = outs.iter().filter_map(|o| o.error.as_deref()).collect();
    assert_eq!(
        errors,
        ["prompt of 9000 tokens exceeds the per-session cap of 8192 tokens"],
        "{outs:?}"
    );
    assert!(outs.iter().any(|o| o.done && o.error.is_none()), "{outs:?}");
    let plans = plans.lock().expect("lock");
    assert!(!plans.is_empty());
    for p in plans.iter() {
        // unused slots, and the slot of a sequence that starts over in this step
        let kept: Vec<u32> = p.segs.iter().filter(|g| !g.reset_slot).map(|g| g.slot).collect();
        let want: Vec<u32> = (0..8).filter(|s| !kept.contains(s)).collect();
        assert_eq!(p.stale_slots, want, "stale slots of {p:?}");
    }
}

/// One random request of the property test.
#[derive(Debug, Clone)]
struct RandReq {
    prompt: usize,
    max_new: u32,
    session: u8,
    salt: bool,
    priority: i32,
    /// Prefix of another request's prompt (multi-turn shape) when set.
    extends: Option<usize>,
    arrive_step: usize,
}

fn rand_req() -> impl Strategy<Value = RandReq> {
    (
        1_usize..5000,
        1_u32..400,
        0_u8..4,
        any::<bool>(),
        0_i32..3,
        proptest::option::of(0_usize..8),
        0_usize..60,
    )
        .prop_map(
            |(prompt, max_new, session, salt, priority, extends, arrive_step)| RandReq {
                prompt,
                max_new,
                session,
                salt,
                priority,
                extends,
                arrive_step,
            },
        )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Invariants (refcounts = owners, exact free list, consistent slots; every plan writes only unshared pages it
    /// owns) hold after every step under random arrivals, shared prefixes, small pools (eviction, preemption), few
    /// slots (stealing), page sizes, recompute windows, eviction weights, cancels and finishes; at the end every
    /// request is done and only parked sequences own pages.
    #[test]
    fn invariants_hold_every_step(
        reqs in proptest::collection::vec(rand_req(), 1..12),
        pool_pages in 6_u64..40,
        max_running in 1_u32..8,
        extra_slots in 0_u32..3,
        page_tokens in proptest::sample::select(vec![64_u32, 256, 1024]),
        swa_recompute_tokens in proptest::sample::select(vec![0_u32, 512, 1024]),
        evict_size_weight in proptest::sample::select(vec![0.0_f64, 3.0]),
        park_on_cancel in any::<bool>(),
        stops in proptest::collection::vec((0_usize..200, 1_u64..13, any::<bool>()), 0..6),
    ) {
        let c = Config {
            pool_tokens: pool_pages * 1024,
            session_cap_tokens: pool_pages * 1024,
            max_running,
            slots: max_running + extra_slots,
            page_tokens,
            swa_recompute_tokens,
            evict_size_weight,
            park_on_cancel,
            ..Config::default()
        };
        let mut sim = Sim::new(c);
        let mut prompts: Vec<Vec<i32>> = Vec::new();
        for (i, r) in reqs.iter().enumerate() {
            let mut p = match r.extends {
                Some(j) if j < prompts.len() => prompts[j].clone(),
                _ => Vec::new(),
            };
            p.extend(prompt_of(i as u64 + 7, r.prompt));
            prompts.push(p);
        }
        let mut accepted = Vec::new();
        for step in 0..20_000 {
            for (i, r) in reqs.iter().enumerate() {
                if r.arrive_step == step {
                    let id = i as u64 + 1;
                    let rq = req(id, prompts[i].clone(), r.max_new, &format!("s{}", r.session), r.priority,
                                 if r.salt { "x" } else { "" });
                    if sim.add(rq).is_ok() {
                        accepted.push(id);
                    }
                }
            }
            for &(at, id, cancel) in &stops {
                if at == step {
                    if cancel { sim.s.cancel(id, sim.rt.now_ms()) } else { sim.s.finish(id, sim.rt.now_ms()) }
                }
            }
            if !sim.step() && step > 200 {
                break;
            }
        }
        let events = sim.s.take_events();
        sim.handle(events);
        prop_assert!(sim.s.check_invariants().is_ok());
        for id in accepted {
            prop_assert!(sim.done(id), "request {} not done", id);
        }
        prop_assert_eq!(sim.s.running() + sim.s.waiting(), 0);
    }
}

/// A runtime that is not `Send` (it holds an `Rc`, as a CUDA context handle would) is built and used on the loop
/// thread only.
#[test]
fn spawn_builds_the_runtime_on_the_loop_thread() {
    struct Local {
        inner: FakeRuntime,
        built_on: std::thread::ThreadId,
        _not_send: std::rc::Rc<()>,
    }
    impl ModelRuntime for Local {
        fn caps(&self) -> ink_sched::RuntimeCaps {
            ink_sched::RuntimeCaps {
                max_slots: 3,
                ..self.inner.caps()
            }
        }
        fn step(&mut self, plan: &StepPlan) -> Result<Vec<ink_sched::SegResult>, ink_sched::StepError> {
            assert_eq!(
                std::thread::current().id(),
                self.built_on,
                "step runs where the runtime was built"
            );
            self.inner.step(plan)
        }
        fn now_ms(&self) -> f64 {
            self.inner.now_ms()
        }
    }
    let caller = std::thread::current().id();
    let be = EngineBackend::spawn(Config::default(), move || {
        let built_on = std::thread::current().id();
        assert_ne!(built_on, caller, "the constructor does not run on the caller's thread");
        Ok::<_, Infallible>(Local {
            inner: FakeRuntime::default(),
            built_on,
            _not_send: std::rc::Rc::new(()),
        })
    })
    .expect("spawns");
    assert_eq!(be.caps().max_slots, 3, "the caps come back from the loop thread");
    let outs: Outs = Arc::default();
    be.submit(plain(1, prompt_of(1, 100), 5), collect(&outs));
    let t0 = Instant::now();
    while !outs.lock().expect("lock").iter().any(|o| o.done) && t0.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let outs = outs.lock().expect("lock");
    assert!(outs.iter().any(|o| o.done && o.error.is_none()), "{outs:?}");
    assert!(be.healthy());
}

#[test]
fn spawn_reports_constructor_and_config_failures() {
    #[derive(Debug, thiserror::Error)]
    #[error("no device")]
    struct NoDevice;
    let e = EngineBackend::spawn(Config::default(), || Err::<FakeRuntime, _>(NoDevice)).expect_err("fails");
    assert!(
        matches!(&e, SpawnError::Runtime(source) if source.to_string() == "no device"),
        "{e:?}"
    );
    let e = EngineBackend::spawn(Config::default(), || -> Result<FakeRuntime, Infallible> {
        panic!("constructor bug (expected by the test)")
    })
    .expect_err("fails");
    assert!(matches!(e, SpawnError::Panicked), "{e:?}");
    let e = EngineBackend::spawn(
        Config {
            max_decode_rows: 0,
            ..Config::default()
        },
        || Ok::<_, Infallible>(FakeRuntime::default()),
    )
    .expect_err("fails");
    assert!(matches!(e, SpawnError::Config(_)), "{e:?}");
}

/// Panic policy: a panic in the scheduler, the runtime or a callback is fatal for the loop. The back end turns
/// unhealthy, answers new requests with an error and drops the callbacks of requests in flight.
#[test]
fn a_panicking_callback_is_fatal() {
    let be =
        EngineBackend::spawn(Config::default(), || Ok::<_, Infallible>(FakeRuntime::default())).expect("valid config");
    assert!(be.healthy());
    let bystander: Outs = Arc::default();
    be.submit(plain(1, prompt_of(1, 100), 100_000), collect(&bystander));
    be.submit(
        plain(2, prompt_of(2, 100), 5),
        Box::new(|_| panic!("callback bug (expected by the test)")),
    );
    let t0 = Instant::now();
    while be.healthy() && t0.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!be.healthy());
    let outs: Outs = Arc::default();
    be.submit(plain(3, prompt_of(3, 100), 5), collect(&outs));
    let outs = outs.lock().expect("lock");
    assert!(outs.len() == 1 && outs[0].done && outs[0].error.as_deref() == Some("scheduler loop stopped"));
    be.cancel(1);
    be.finish(3); // nothing left to stop; must not panic
}

fn greedy_req(id: u64, n: usize, max_new: u32) -> GenRequest {
    let mut r = plain(id, prompt_of(id, n), max_new);
    r.sampling.temperature = 0.0;
    r
}

/// A fixed-width greedy drafter (`Drafting::Fixed`, the C++ runtime's DSpark): decode segments are 1 or exactly
/// 1 + k rows; 1 + k only for greedy requests without logprobs whose rows stay below the drafter's positions, also
/// past the token budget (the front end drops the overshoot).
#[test]
fn fixed_greedy_drafter_widths() {
    let cfg = Config {
        drafting: Drafting::Fixed {
            k: 7,
            ctx: 1100,
            sampled: false,
        },
        trim_parked_pages: false,
        prefix_reuse: PrefixReuse::ExactResume,
        ..Config::default()
    };
    let mut s = Scheduler::new(cfg.clone()).expect("config");
    let mut lp = greedy_req(3, 300, 6);
    lp.sampling.num_logprobs = Some(1);
    for r in [
        greedy_req(1, 1000, 200),
        greedy_req(2, 300, 3),
        lp,
        plain(4, prompt_of(4, 300), 6),
    ] {
        s.add(r, 0.0).expect("add");
    }
    let mut rt = FakeRuntime::default();
    let mut widths: BTreeMap<u64, Vec<(u32, u32)>> = BTreeMap::new();
    for _ in 0..400 {
        let p = s.plan(rt.now_ms());
        if p.is_empty() {
            break;
        }
        for g in p.segs.iter().filter(|g| g.kind == SegKind::Decode) {
            widths.entry(g.seq).or_default().push((g.pos0, g.width));
        }
        let r = rt.step(&p).expect("fake step");
        s.commit(&p, &r, rt.now_ms());
        s.check_invariants().expect("invariants");
    }
    for (seq, w) in &widths {
        assert!(w.iter().all(|&(_, w)| w == 1 || w == 8), "seq {seq}: {w:?}");
    }
    // greedy: 8 rows while pos0 + 8 <= 1100, then 1
    assert!(
        widths[&1].iter().all(|&(p, w)| w == if p + 8 <= 1100 { 8 } else { 1 }),
        "{:?}",
        widths[&1]
    );
    assert!(widths[&1].iter().any(|&(_, w)| w == 1));
    assert!(
        widths[&2].iter().all(|&(_, w)| w == 8),
        "verify rows past a budget of 3: {:?}",
        widths[&2]
    );
    assert!(widths[&3].iter().all(|&(_, w)| w == 1), "logprobs: {:?}", widths[&3]);
    assert!(
        widths[&4].iter().all(|&(_, w)| w == 1),
        "temperature 1: {:?}",
        widths[&4]
    );
    assert_eq!(
        Scheduler::new(Config { spec_k: 3, ..cfg }).err(),
        Some(ConfigError::FixedWidth { k: 7 })
    );
}

/// With a device sampled accept (`Drafting::Fixed { sampled: true }`) sampled requests speculate too; logprobs still
/// decode one row per step.
#[test]
fn fixed_drafter_speculates_sampled_requests() {
    let mut s = Scheduler::new(Config {
        drafting: Drafting::Fixed {
            k: 7,
            ctx: 4096,
            sampled: true,
        },
        trim_parked_pages: false,
        prefix_reuse: PrefixReuse::ExactResume,
        ..Config::default()
    })
    .expect("config");
    let mut lp = plain(2, prompt_of(2, 300), 20);
    lp.sampling.num_logprobs = Some(1);
    for r in [plain(1, prompt_of(1, 300), 20), lp, greedy_req(3, 300, 20)] {
        s.add(r, 0.0).expect("add");
    }
    let mut rt = FakeRuntime::default();
    let mut widths: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for _ in 0..400 {
        let p = s.plan(rt.now_ms());
        if p.is_empty() {
            break;
        }
        for g in p.segs.iter().filter(|g| g.kind == SegKind::Decode) {
            widths.entry(g.seq).or_default().push(g.width);
        }
        let r = rt.step(&p).expect("fake step");
        s.commit(&p, &r, rt.now_ms());
        s.check_invariants().expect("invariants");
    }
    assert!(widths[&1].iter().all(|&w| w == 8), "temperature 1: {:?}", widths[&1]);
    assert!(widths[&2].iter().all(|&w| w == 1), "logprobs: {:?}", widths[&2]);
    assert!(widths[&3].iter().all(|&w| w == 8), "greedy: {:?}", widths[&3]);
}

/// A parked sequence returns the pages past its computed tokens only with `trim_parked_pages`; without it (a runtime
/// with its own page tables) it keeps the page its last verify rows reached.
#[test]
fn parked_pages_are_trimmed_only_when_configured() {
    for trim in [true, false] {
        let mut s = Scheduler::new(Config {
            drafting: Drafting::Fixed {
                k: 7,
                ctx: 4096,
                sampled: false,
            },
            trim_parked_pages: trim,
            ..Config::default()
        })
        .expect("config");
        s.add(greedy_req(1, 1020, 2), 0.0).expect("add");
        let mut rt = FakeRuntime::default();
        let mut decoded = 0;
        while s.running() + s.waiting() > 0 {
            let p = s.plan(rt.now_ms());
            let decode = p.segs.iter().any(|g| g.kind == SegKind::Decode);
            if decode {
                assert_eq!(
                    p.segs[0].pages.len(),
                    2,
                    "8 rows from position 1,020 reach a second page"
                );
            }
            let res = rt.step(&p).expect("fake step");
            for e in s.commit(&p, &res, rt.now_ms()) {
                if decode {
                    decoded += e.tokens.len();
                }
            }
        }
        assert_eq!(s.parked(), 1);
        let computed = 1020 + decoded;
        let want = if trim { computed.div_ceil(1024) } else { 2 };
        assert_eq!(s.pages_used(), want, "trim {trim}, {computed} computed");
    }
}

/// At `N == slots`, when two sessions park within `slot_steal_grace_ms` (e.g. a 10K live prefix and a 512-token
/// finished conversation finishing on the same or adjacent decode steps), a new turn-0 arrival steals the smaller
/// parked slot instead of destroying the large prefix. Once a parked slot ages past the grace window, stale slots
/// are always stolen before fresh ones.
#[test]
fn acquire_slot_protects_fresh_long_prefix_and_steals_stale_first() {
    let mut s = Scheduler::new(Config {
        max_running: 2,
        slots: 2,
        pool_tokens: 65_536,
        session_cap_tokens: 65_536,
        prefix_reuse: PrefixReuse::SlotRollback,
        slot_steal_grace_ms: 150.0,
        ..Config::default()
    })
    .expect("config");

    let long_p = prompt_of(10, 4096);
    let short_p = prompt_of(20, 256);
    // Long finishes slightly BEFORE short (t=100 vs t=120), both inside the 150 ms grace window at t=130.
    s.add(plain(1, long_p.clone(), 1), 0.0).expect("add long");
    let mut rt = FakeRuntime::default();
    while s.running() + s.waiting() > 0 {
        let p = s.plan(100.0);
        let r = rt.step(&p).expect("step");
        s.commit(&p, &r, 100.0);
    }
    s.add(plain(2, short_p, 1), 110.0).expect("add short");
    while s.running() + s.waiting() > 0 {
        let p = s.plan(120.0);
        let r = rt.step(&p).expect("step");
        s.commit(&p, &r, 120.0);
    }
    assert_eq!(s.parked(), 2);

    // At t=130 (ages: long=30 ms, short=10 ms — both inside 150 ms grace), new turn-0 must steal short's slot.
    let new_p = prompt_of(30, 128);
    s.add(plain(3, new_p, 1), 130.0).expect("add new");
    let p3 = s.plan(130.0);
    assert_eq!(p3.segs[0].seq, 3);
    let stolen_slot = p3.segs[0].slot;
    let r3 = rt.step(&p3).expect("step");
    s.commit(&p3, &r3, 130.0);

    // Long's next turn arrives at t=135: its slot was preserved so it gets full prefix reuse!
    let mut long_t2 = long_p.clone();
    long_t2.extend(prompt_of(11, 32));
    s.add(plain(4, long_t2, 1), 135.0).expect("add long t2");
    let p4 = s.plan(135.0);
    assert_eq!(p4.segs[0].seq, 4);
    assert_ne!(p4.segs[0].slot, stolen_slot, "long prefix kept its own slot");
    assert_eq!(p4.segs[0].pos0, 4096, "long prefix resumed without re-prefill");
    let r4 = rt.step(&p4).expect("step");
    s.commit(&p4, &r4, 135.0);

    // Now at t=400, seq 3 (parked at 130, age=270ms >= 150ms) and seq 4 (parked at 135, age=265ms >= 150ms)
    // are both stale; park a fresh tiny seq at t=390 (seq 5 steals seq 3 at t=390 -> age 10ms at t=400).
    let fresh_p = prompt_of(40, 64);
    s.add(plain(5, fresh_p.clone(), 1), 390.0).expect("add fresh");
    let p5 = s.plan(390.0);
    let fresh_slot = p5.segs[0].slot;
    let r5 = rt.step(&p5).expect("step");
    s.commit(&p5, &r5, 390.0);

    // At t=400: seq 4 (large, 4128 tok, age=265ms >= grace) is stale, seq 5 (tiny, 64 tok, age=10ms < grace) is fresh.
    // A new turn-0 arrival must steal the stale seq 4, NOT the freshly-parked seq 5.
    s.add(plain(6, prompt_of(50, 128), 1), 400.0).expect("add turn0");
    let p6 = s.plan(400.0);
    assert_ne!(p6.segs[0].slot, fresh_slot, "stale slot stolen before fresh slot");
    s.check_invariants().expect("invariants");
}

#[test]
fn multi_prefill_packs_eight_short_prompts_in_one_step() {
    let mut sim = Sim::new(Config {
        max_running: 8,
        slots: 8,
        max_chunk: 3072,
        max_prefill_rows: 3072,
        t_max: 3072 + 128,
        max_decode_rows: 16,
        ..Config::default()
    });
    for i in 1..=8 {
        sim.add(plain(i, prompt_of(i, 60 + 10 * i as usize), 20)).expect("ok");
    }
    let p0 = sim.s.plan(sim.rt.now_ms());
    sim.s.check_plan(&p0).expect("plan valid");
    let prefills: Vec<&Segment> = p0.segs.iter().filter(|g| g.kind == SegKind::Prefill).collect();
    assert_eq!(prefills.len(), 8, "all 8 short prompts pack into step 0");
    assert_eq!(p0.prefill_rows, (1..=8).map(|i| 60 + 10 * i).sum::<u32>());
    assert!(
        prefills.iter().all(|g| g.samples),
        "all 8 complete and sample on step 0"
    );
    let r0 = sim.rt.step(&p0).expect("step");
    let ev0 = sim.s.commit(&p0, &r0, sim.rt.now_ms());
    sim.handle(ev0);
    assert_eq!(sim.first_ms.len(), 8, "all 8 received their first token on step 0");
    sim.run();
    for i in 1..=8 {
        assert!(sim.done(i));
        assert_eq!(sim.out(i).len(), 20);
    }
    sim.check();
}

#[test]
fn multi_prefill_mixed_with_decode_and_slot_rollback() {
    let mut sim = Sim::new(Config {
        max_running: 8,
        slots: 8,
        max_chunk: 3072,
        max_prefill_rows: 3072,
        t_max: 3072 + 128,
        max_decode_rows: 16,
        prefix_reuse: PrefixReuse::SlotRollback,
        trim_parked_pages: false,
        ..Config::default()
    });
    sim.own_pages_only = true;
    sim.slot_model = Some(SlotModel::new(8));

    // Park 2 multi-turn sessions first, then start 1 decoding session + 7 new/resumed prefills together.
    let base1 = prompt_of(10, 500);
    let base2 = prompt_of(20, 600);
    sim.add(req(1, base1.clone(), 20, "s1", 0, "")).expect("ok");
    sim.add(req(2, base2.clone(), 20, "s2", 0, "")).expect("ok");
    sim.run();
    assert_eq!(sim.s.parked(), 2);

    // Start seq 3 so it enters decode on step 0.
    sim.add(plain(3, prompt_of(30, 80), 40)).expect("ok");
    assert!(sim.step());
    assert_eq!(sim.out(3).len(), 1);

    // Arrive 7 more prompts while seq 3 is decoding (2 rollbacks + 5 cold).
    let mut p4 = base1;
    p4.extend(prompt_of(11, 200));
    let mut p5 = base2;
    p5.extend(prompt_of(21, 250));
    sim.add(req(4, p4, 15, "s1", 0, "")).expect("ok");
    sim.add(req(5, p5, 15, "s2", 0, "")).expect("ok");
    for i in 6..=10 {
        sim.add(plain(i, prompt_of(i * 10, 120), 15)).expect("ok");
    }

    let p = sim.s.plan(sim.rt.now_ms());
    sim.s.check_plan(&p).expect("plan valid");
    let dec_n = p.segs.iter().filter(|g| g.kind == SegKind::Decode).count();
    let pre_n = p.segs.iter().filter(|g| g.kind == SegKind::Prefill).count();
    assert_eq!(dec_n, 1);
    assert_eq!(pre_n, 7, "all 7 arriving prompts pack alongside the decoding session");
    sim.slot_model.as_mut().expect("model").before(&p);
    let r = sim.rt.step(&p).expect("step");
    let ev = sim.s.commit(&p, &r, sim.rt.now_ms());
    sim.slot_model.as_mut().expect("model").after(&p, &r);
    sim.handle(ev);
    sim.run();
    for i in 3..=10 {
        assert!(sim.done(i), "seq {i} done");
    }
    assert_eq!(sim.cached[&4], 500);
    assert_eq!(sim.cached[&5], 600);
    sim.check();
}

#[test]
fn multi_prefill_short_remainder_and_no_tiny_non_final_segments() {
    let mut sim = Sim::new(Config {
        max_running: 4,
        slots: 4,
        max_chunk: 512,
        max_prefill_rows: 512,
        t_max: 512 + 64,
        max_decode_rows: 16,
        ..Config::default()
    });
    // Prompt 1 takes 500 rows -> 12 rows of budget remain (< short=16).
    // Prompt 2 has 40 rows: cannot fit whole (40 > 12) and must NOT be split into a 12-row non-final segment!
    sim.add(plain(1, prompt_of(1, 500), 10)).expect("ok");
    sim.add(plain(2, prompt_of(2, 40), 10)).expect("ok");
    let p0 = sim.s.plan(sim.rt.now_ms());
    sim.s.check_plan(&p0).expect("plan valid");
    let prefills: Vec<&Segment> = p0.segs.iter().filter(|g| g.kind == SegKind::Prefill).collect();
    assert_eq!(
        prefills.len(),
        1,
        "must not split prompt 2 into a <=16 non-final segment"
    );
    assert_eq!(prefills[0].seq, 1);
    sim.run();
    assert!(sim.done(1) && sim.done(2));

    // Complete short prompt (10 <= 16) DOES pack into the remaining 12 rows because it samples!
    let mut sim2 = Sim::new(Config {
        max_running: 4,
        slots: 4,
        max_chunk: 512,
        max_prefill_rows: 512,
        t_max: 512 + 64,
        max_decode_rows: 16,
        ..Config::default()
    });
    sim2.add(plain(1, prompt_of(1, 500), 10)).expect("ok");
    sim2.add(plain(2, prompt_of(2, 10), 10)).expect("ok");
    let p0 = sim2.s.plan(sim2.rt.now_ms());
    sim2.s.check_plan(&p0).expect("plan valid");
    let prefills: Vec<&Segment> = p0.segs.iter().filter(|g| g.kind == SegKind::Prefill).collect();
    assert_eq!(prefills.len(), 2, "complete short prompt packs into remaining budget");
    assert!(prefills[1].samples && prefills[1].width == 10);
    sim2.run();
    assert!(sim2.done(1) && sim2.done(2));

    // Remainder guard on second packed prompt: room = 100, prompt 2 has 110 rows -> remainder 10 <= 16 -> shrinks
    // chunk to 110 - 17 = 93 (both 93 > 16 and 17 > 16)!
    let mut sim3 = Sim::new(Config {
        max_running: 4,
        slots: 4,
        max_chunk: 512,
        max_prefill_rows: 512,
        t_max: 512 + 64,
        max_decode_rows: 16,
        ..Config::default()
    });
    sim3.add(plain(1, prompt_of(1, 412), 10)).expect("ok");
    sim3.add(plain(2, prompt_of(2, 110), 10)).expect("ok");
    let p0 = sim3.s.plan(sim3.rt.now_ms());
    sim3.s.check_plan(&p0).expect("plan valid");
    let prefills: Vec<&Segment> = p0.segs.iter().filter(|g| g.kind == SegKind::Prefill).collect();
    assert_eq!(prefills.len(), 2);
    assert_eq!(prefills[0].width, 412);
    assert_eq!(prefills[1].width, 93, "shrunk so remainder is 17 > max_decode_rows");
    assert!(!prefills[1].samples);
    sim3.run();
    assert!(sim3.done(1) && sim3.done(2));
}

#[test]
fn multi_prefill_throttled_respects_stall_budget() {
    let c = Config {
        max_running: 8,
        slots: 8,
        stall_budget_ms: 40.0,
        ..Config::default()
    };
    let mut sim = Sim::new(c.clone());
    // Put seq 1 into decode first.
    sim.add(plain(1, prompt_of(1, 100), 100)).expect("ok");
    assert!(sim.step());
    // Arrive 8 prompts of 100 tokens each (~17.2 ms each): at most 2 fit inside 40 ms stall budget.
    for i in 2..=9 {
        sim.add(plain(i, prompt_of(i, 100), 10)).expect("ok");
    }
    let p = sim.s.plan(sim.rt.now_ms());
    sim.s.check_plan(&p).expect("plan valid");
    let prefills: Vec<&Segment> = p.segs.iter().filter(|g| g.kind == SegKind::Prefill).collect();
    assert!(
        prefills.len() >= 2 && prefills.len() <= 3,
        "packs full 100-token prefills + valid partial within 40 ms budget, got {}",
        prefills.len()
    );
    let pre_ms = p.predicted_ms - sim.s.decode_cost_ms(p.decode_rows as usize);
    assert!(pre_ms <= c.stall_budget_ms + 1e-6, "pre_ms={pre_ms} <= 40.0");
    sim.run();
    for i in 1..=9 {
        assert!(sim.done(i));
    }
}

#[test]
fn multi_prefill_respects_pa_partials_cap_at_long_ctx() {
    // 8 sessions all continuing from 240K context: packing all 8 segments of 256 tokens (8 * 6 = 48 tiles * 17 = 816
    // partials vs cap (3*2112/128+2)*17 = 867) vs 8 segments of 43 tokens + 1747 would exceed cap without the guard.
    let c = Config {
        max_running: 8,
        slots: 8,
        pool_tokens: 8 * 262_144,
        session_cap_tokens: 262_144,
        max_chunk: 2048,
        max_prefill_rows: 2048,
        t_max: 2112,
        max_decode_rows: 16,
        ..Config::default()
    };
    let mut sim = Sim::new(c);
    // Park 8 long prompts (240K each) and resume them all simultaneously with 43-token (7x) + 1747-token suffixes.
    let mut bases = Vec::new();
    for i in 1..=8u64 {
        let p = prompt_of(100 + i, 240_000);
        bases.push(p.clone());
        sim.add(req(i, p, 1, &format!("s{i}"), 0, "")).expect("ok");
        assert!(sim.until_done(i));
    }
    for i in 1..=8u64 {
        let mut p = bases[(i - 1) as usize].clone();
        p.extend_from_slice(sim.out(i));
        let add = if i < 8 { 43 } else { 1747 };
        p.extend(prompt_of(200 + i, add));
        sim.add(req(10 + i, p, 5, &format!("s{i}"), 0, "")).expect("ok");
    }
    // Check that the step plan's exact global prefill_attn partials stay within (3 * t_max / 128 + 2) * 17 = 867.
    let p = sim.s.plan(sim.rt.now_ms());
    sim.s.check_plan(&p).expect("plan valid");
    let parts_cap = (3 * 2112 / 128 + 2) * 17;
    let mut parts = 0usize;
    for g in p.segs.iter().filter(|g| g.kind == SegKind::Prefill && g.width > 16) {
        let (pos0, m) = (g.pos0 as usize, g.width as usize);
        let mut r0 = 0;
        while r0 < 3 * m {
            let qmax = pos0 + (r0 + 127).min(3 * m - 1) / 3;
            let b1 = qmax / 64 + 1;
            let mut cuts = 1usize;
            let mut x = 0usize;
            while x < b1 {
                if x > 0 {
                    cuts += 1;
                }
                x += if x < 8 * 128 {
                    128
                } else if x < 16 * 128 {
                    256
                } else {
                    512
                };
            }
            if cuts > 1 {
                parts += cuts;
            }
            r0 += 128;
        }
    }
    assert!(parts <= parts_cap, "pa partials {parts} exceeded cap {parts_cap}");
    sim.run();
    for i in 11..=18 {
        assert!(sim.done(i));
    }
}

#[test]
fn chunk_sized_prefill_at_the_ceiling_is_planned() {
    // A session at the model ceiling (prompt = ceiling - 1: 1,040,384 + 8,191 = 127 full chunks of 8,192 plus a
    // tail): the prefill segment of the configured chunk in the final step is planned, never silently skipped by
    // the partials guard, and its exact global prefill_attn partials fit the derived cap.
    let c = Config {
        max_running: 1,
        slots: 1,
        pool_tokens: 1_048_576 + 2_048,
        session_cap_tokens: 1_048_576,
        max_chunk: 8192,
        max_prefill_rows: 8192,
        t_max: 8192 + 128,
        max_decode_rows: 16,
        ..Config::default()
    };
    let mut sim = Sim::new(c);
    sim.add(plain(1, prompt_of(1, 1_048_575), 1)).expect("ok");
    // the exact cap the scheduler guard applies to a ceiling-sized segment: (3 * t_max / 128 + 2) tiles x
    // (40 derived splits at 1,048,576 keys + 1), mirroring scheduler.rs.
    let cap = (3 * 8320 / 128 + 2) * 41;
    let mut final_segment_parts = 0usize;
    loop {
        let p = sim.s.plan(sim.rt.now_ms());
        if p.is_empty() {
            panic!("no plan produced the ceiling segment");
        }
        sim.s.check_plan(&p).expect("plan valid");
        if let Some(g) = p
            .segs
            .iter()
            .find(|g| g.kind == SegKind::Prefill && g.pos0 == 1_040_384 && g.width == 8_191)
        {
            let mut r0 = 0usize;
            while r0 < 3 * g.width as usize {
                let qmax = g.pos0 as usize + (r0 + 127).min(3 * g.width as usize - 1) / 3;
                let b1 = qmax / 64 + 1;
                let mut cuts = 1usize;
                let mut x = 0usize;
                while x < b1 {
                    if x > 0 {
                        cuts += 1;
                    }
                    x += if x < 8 * 128 {
                        128
                    } else if x < 16 * 128 {
                        256
                    } else {
                        512
                    };
                }
                if cuts > 1 {
                    final_segment_parts += cuts;
                }
                r0 += 128;
            }
            break;
        }
        let r = sim.rt.step(&p).expect("fake runtime never fails");
        let events = sim.s.commit(&p, &r, sim.rt.now_ms());
        sim.handle(events);
    }
    assert!(
        final_segment_parts <= cap,
        "segment at the ceiling produced {final_segment_parts} parts > cap {cap}"
    );
}

#[test]
fn multi_prefill_does_not_evict_parked_prefix_cache() {
    // Pool holds 6 pages (6 * 1024 = 6144 tokens). Park a 4-page session (4096 tokens), leaving 2 free pages.
    // Two new 1500-token prompts (2 pages each) arrive together: step 0 prefills the first (uses the 2 free pages)
    // and must NOT pack the second by evicting the parked 4-page session.
    let mut sim = Sim::new(Config {
        pool_tokens: 6 * 1024,
        session_cap_tokens: 6 * 1024,
        page_tokens: 1024,
        max_running: 4,
        slots: 4,
        max_chunk: 2048,
        max_prefill_rows: 2048,
        t_max: 2112,
        ..Config::default()
    });
    sim.add(req(1, prompt_of(1, 4000), 2, "parked-sess", 0, ""))
        .expect("ok");
    assert!(sim.until_done(1));
    assert_eq!(sim.s.parked(), 1);
    sim.add(plain(2, prompt_of(2, 1500), 10)).expect("ok");
    sim.add(plain(3, prompt_of(3, 1500), 10)).expect("ok");
    let p = sim.s.plan(sim.rt.now_ms());
    sim.s.check_plan(&p).expect("plan valid");
    let prefills: Vec<&Segment> = p.segs.iter().filter(|g| g.kind == SegKind::Prefill).collect();
    assert_eq!(
        prefills.len(),
        1,
        "must not pack 2nd prefill if it would evict parked KV"
    );
    assert_eq!(sim.s.parked(), 1, "parked prefix-cache session preserved");
}

/// A constrained request speculates: each of its sampling segments carries a handle to the constraint's boxed
/// clone (not the mask itself), its decode segments carry widths > 1, the constraint is fed exactly the emitted
/// tokens, and the emitted tokens equal those of the same request without a constraint when the constraint allows
/// everything.
#[test]
fn constrained_requests_speculate_while_masked() {
    use ink_backend::TokenConstraint;

    /// Allows every token; records what it was fed.
    #[derive(Clone, Debug)]
    struct Recording {
        fed: Arc<Mutex<Vec<u32>>>,
    }
    impl TokenConstraint for Recording {
        fn allowed(&self) -> Option<Arc<[u32]>> {
            Some(vec![u32::MAX; 4].into())
        }
        fn advance(&mut self, token: u32) -> Result<(), String> {
            self.fed.lock().expect("lock").push(token);
            Ok(())
        }
        fn boxed_clone(&self) -> Box<dyn TokenConstraint> {
            Box::new(self.clone())
        }
    }

    // The same request (id 1, same prompt), once with a constraint and once without. Returns the emitted tokens
    // and the constraint's feed log, plus the number of verify-width decode segments the plan saw.
    let run = |constrained: bool| {
        let fed = Arc::new(Mutex::new(Vec::new()));
        let mut s = Scheduler::new(Config {
            spec_k: 3,
            drafting: Drafting::Any,
            ..Config::default()
        })
        .expect("config");
        let mut rt = FakeRuntime::default();
        let mut r = plain(1, prompt_of(1, 300), 40);
        if constrained {
            r.constraint = Some(Box::new(Recording { fed: Arc::clone(&fed) }));
        }
        s.add(r, 0.0).expect("ok");
        let mut out = Vec::new();
        let mut spec_segments = 0usize;
        for step in 0..500 {
            let plan = s.plan(f64::from(step));
            if plan.is_empty() {
                break;
            }
            for g in &plan.segs {
                if g.samples {
                    assert_eq!(g.allowed.is_some(), constrained, "{g:?}");
                    if g.kind == SegKind::Decode && g.width > 1 {
                        spec_segments += 1;
                    }
                } else {
                    assert!(g.allowed.is_none(), "{g:?}");
                }
            }
            let results = rt.step(&plan).expect("step");
            for e in s.commit(&plan, &results, f64::from(step)) {
                out.extend(&e.tokens);
            }
        }
        (out, fed, spec_segments)
    };

    let (out_c, fed, spec_segments) = run(true);
    let (out_u, _, _) = run(false);
    assert!(
        spec_segments > 0,
        "the constrained request speculated with verify widths > 1"
    );
    assert_eq!(
        out_c, out_u,
        "tokens equal those of the same unconstrained request (the constraint allows everything)"
    );
    let fed: Vec<i32> = fed
        .lock()
        .expect("lock")
        .iter()
        .map(|&t| i32::try_from(t).expect("id"))
        .collect();
    assert_eq!(fed, out_c, "the constraint was fed exactly the emitted tokens");
}

/// Allows everything; fed nothing.
#[derive(Debug)]
struct Permissive;

impl ink_backend::TokenConstraint for Permissive {
    fn allowed(&self) -> Option<std::sync::Arc<[u32]>> {
        Some(vec![u32::MAX; 4].into())
    }
    fn advance(&mut self, _token: u32) -> Result<(), String> {
        Ok(())
    }
    fn boxed_clone(&self) -> Box<dyn ink_backend::TokenConstraint> {
        Box::new(Permissive)
    }
}

fn constrained(id: u64, prompt: Vec<i32>, max_new: u32) -> ink_backend::GenRequest {
    let mut r = plain(id, prompt, max_new);
    r.constraint = Some(Box::new(Permissive));
    r
}

/// Drives a scheduler + FakeRuntime: `plan`/`step`/`commit` until the plan is empty or the request is gone.
/// Returns per-sequence events in order.
fn run_steps(s: &mut Scheduler, rt: &mut FakeRuntime, max_steps: usize) -> Vec<SeqEvent> {
    let mut events = Vec::new();
    for step in 0..max_steps {
        let plan = s.plan(step as f64);
        if plan.is_empty() {
            break;
        }
        let results = rt.step(&plan).expect("step");
        events.extend(s.commit(&plan, &results, step as f64));
    }
    events
}

/// Constrained decoding, mean limit: one mask per sampling segment driven at 10 ms each, so no failure before 32
/// computations (the mean of 10 ms breaks the 2.0 ms limit at the 32nd, not earlier).
#[test]
fn mask_mean_limit_fails_at_the_min_masks() {
    let mut s = Scheduler::new(Config {
        drafting: Drafting::None,
        ..Config::default()
    })
    .expect("config");
    let mut rt = FakeRuntime::default();
    rt.set_masks(
        1,
        ink_sched::MaskStats {
            count: 1,
            micros: 10_000,
            max_micros: 10_000,
        },
    );
    s.add(constrained(1, prompt_of(1, 300), 60), 0.0).expect("ok");

    let events = run_steps(&mut s, &mut rt, 500);
    let constrained_events: Vec<&SeqEvent> = events.iter().filter(|e| e.seq == 1).collect();
    let finish_at = constrained_events
        .iter()
        .position(|e| e.finish.is_some())
        .expect("the constrained request ends with a finish event");
    assert_eq!(
        finish_at, 31,
        "the error arrives exactly at the 32nd mask computation (0-based event index), not before"
    );
    let e = constrained_events[finish_at];
    let Finish::Error(msg) = e.finish.as_ref().expect("finish") else {
        panic!("the finish must be an error, got {:?}", e.finish)
    };
    assert!(
        msg.starts_with("constrained decoding: the schema is too slow to constrain on this server"),
        "{msg}"
    );
    assert!(msg.contains("over 32 masks"), "{msg}");
    assert!(msg.contains("limit 2.0 ms"), "{msg}");
    // the request emitted no further events after the finish
    assert_eq!(finish_at + 1, constrained_events.len());
}

/// Constrained decoding, hard limit: one mask over the 250 ms hard limit fails the request at once (the very first
/// sampling segment reports a 300 ms mask).
#[test]
fn mask_hard_limit_fails_immediately() {
    let mut s = Scheduler::new(Config {
        drafting: Drafting::None,
        ..Config::default()
    })
    .expect("config");
    let mut rt = FakeRuntime::default();
    rt.set_masks(
        1,
        ink_sched::MaskStats {
            count: 1,
            micros: 300_000,
            max_micros: 300_000,
        },
    );
    s.add(constrained(1, prompt_of(1, 300), 60), 0.0).expect("ok");

    let events = run_steps(&mut s, &mut rt, 500);
    let constrained_events: Vec<&SeqEvent> = events.iter().filter(|e| e.seq == 1).collect();
    assert_eq!(constrained_events.len(), 1, "killed at the first segment");
    let Finish::Error(msg) = constrained_events[0].finish.as_ref().expect("finish") else {
        panic!("the finish must be an error, got {:?}", constrained_events[0].finish)
    };
    assert!(
        msg.starts_with("constrained decoding: the schema is too slow to constrain on this server"),
        "{msg}"
    );
    assert!(msg.contains("mean 300.0 ms over 1 masks"), "{msg}");
    assert!(msg.contains("max 300.0 ms"), "{msg}");
    assert!(msg.contains("limit 250.0 ms"), "{msg}");
}

/// An unconstrained request in the same plans finishes normally with the tokens it gets alone, while the constrained
/// request in the batch is killed by the mean limit.
#[test]
fn unconstrained_request_unaffected_by_mask_limit() {
    let config = Config {
        drafting: Drafting::None,
        ..Config::default()
    };
    // Reference run: the unconstrained request alone.
    let mut ref_s = Scheduler::new(config.clone()).expect("config");
    let mut ref_rt = FakeRuntime::default();
    ref_s.add(plain(2, prompt_of(2, 300), 40), 0.0).expect("ok");
    let ref_events = run_steps(&mut ref_s, &mut ref_rt, 500);
    let ref_tokens: Vec<i32> = ref_events
        .iter()
        .filter(|e| e.seq == 2)
        .flat_map(|e| e.tokens.iter().copied())
        .collect();

    // Combined run: the constrained request (slow masks) and the unconstrained request in the same plans. The
    // unconstrained sequence also reports slow mask timings (an over-hard-limit mask every segment): it must still
    // finish normally, because the masks budget applies to constrained requests only.
    let mut s = Scheduler::new(config).expect("config");
    let mut rt = FakeRuntime::default();
    rt.set_masks(
        1,
        ink_sched::MaskStats {
            count: 1,
            micros: 10_000,
            max_micros: 10_000,
        },
    );
    rt.set_masks(
        2,
        ink_sched::MaskStats {
            count: 1,
            micros: 300_000,
            max_micros: 300_000,
        },
    );
    s.add(constrained(1, prompt_of(1, 300), 40), 0.0).expect("ok");
    s.add(plain(2, prompt_of(2, 300), 40), 0.0).expect("ok");

    let events = run_steps(&mut s, &mut rt, 500);
    let c1: Vec<&SeqEvent> = events.iter().filter(|e| e.seq == 1).collect();
    let finish = c1.iter().find(|e| e.finish.is_some()).expect("constrained ends");
    assert!(
        matches!(finish.finish, Some(Finish::Error(_))),
        "the constrained request dies on the mean limit: {finish:?}"
    );
    let c2: Vec<&SeqEvent> = events.iter().filter(|e| e.seq == 2).collect();
    assert_eq!(
        c2.iter().filter(|e| e.finish.is_some()).count(),
        1,
        "the unconstrained request finishes exactly once"
    );
    assert_eq!(
        c2.last().unwrap().finish.as_ref(),
        Some(&Finish::Done),
        "the unconstrained request finishes normally: {c2:?}"
    );
    let combined_tokens: Vec<i32> = c2.iter().flat_map(|e| e.tokens.iter().copied()).collect();
    assert_eq!(
        combined_tokens, ref_tokens,
        "the unconstrained request emits the same tokens in the batch as alone"
    );
}

/// Limits of 0 never fail: hard and mean limits are disabled and the request completes normally.
#[test]
fn mask_limits_of_zero_never_fail() {
    let config = Config {
        drafting: Drafting::None,
        mask_ms_hard: 0.0,
        mask_ms_mean: 0.0,
        mask_budget_min_masks: 32,
        ..Config::default()
    };
    let mut s = Scheduler::new(config).expect("config");
    let mut rt = FakeRuntime::default();
    rt.set_masks(
        1,
        ink_sched::MaskStats {
            count: 1,
            micros: 10_000,
            max_micros: 10_000,
        },
    );
    s.add(constrained(1, prompt_of(1, 300), 40), 0.0).expect("ok");

    let events = run_steps(&mut s, &mut rt, 500);
    let constrained_events: Vec<&SeqEvent> = events.iter().filter(|e| e.seq == 1).collect();
    let tokens: Vec<i32> = constrained_events
        .iter()
        .flat_map(|e| e.tokens.iter().copied())
        .collect();
    assert_eq!(tokens.len(), 40, "the request emits its full max_new");
    assert_eq!(
        constrained_events.last().and_then(|e| e.finish.as_ref()),
        Some(&Finish::Done),
        "the constrained request finishes normally: {constrained_events:?}"
    );
    assert!(
        !constrained_events
            .iter()
            .any(|e| matches!(e.finish, Some(Finish::Error(_)))),
        "no mask limit fails the request"
    );
}

/// The derived global prefill-attention split cap at a session cap, as `pa_max_splits_cap` in the scheduler
/// derives it (duplicated here, the scheduler is private to its crate).
fn derived_splits(cap: u64) -> usize {
    let b1 = (cap.max(1) - 1) / 64 + 1;
    let mut cuts = 1usize;
    let mut x = 0usize;
    while x < b1 as usize {
        if x > 0 {
            cuts += 1;
        }
        x += if x < 8 * 128 {
            128
        } else if x < 16 * 128 {
            256
        } else {
            512
        };
    }
    cuts + 1
}

/// The exact global prefill-attention partials of a segment, as the scheduler's `pa_global_partials` does.
fn manual_partials(pos0: usize, width: usize) -> usize {
    let mut parts = 0usize;
    let mut r0 = 0usize;
    while r0 < 3 * width {
        let qmax = pos0 + (r0 + 127).min(3 * width - 1) / 3;
        let b1 = qmax / 64 + 1;
        let mut cuts = 1usize;
        let mut x = 0usize;
        while x < b1 {
            if x > 0 {
                cuts += 1;
            }
            x += if x < 8 * 128 {
                128
            } else if x < 16 * 128 {
                256
            } else {
                512
            };
        }
        if cuts > 1 {
            parts += cuts;
        }
        r0 += 128;
    }
    parts
}

/// 8 sessions continuing from `base` context: the 524K and 1M variants of `multi_prefill_respects_pa_partials_cap_at_long_ctx`
/// (240K, cap 262,144). Parking 8 long prompts and resuming them all simultaneously with 43-token (7x) + 1747-token
/// suffixes must keep the exact global partials inside the derived engine cap.
fn long_context_packing(base: usize, cap: u64) {
    let c = Config {
        max_running: 8,
        slots: 8,
        pool_tokens: 8 * cap + 2 * 1024,
        session_cap_tokens: cap,
        max_chunk: 2048,
        max_prefill_rows: 2048,
        t_max: 2112,
        max_decode_rows: 16,
        ..Config::default()
    };
    let mut sim = Sim::new(c);
    // Park 8 long prompts (`base` each) and resume them all simultaneously with 43-token (7x) + 1747-token suffixes.
    let mut bases = Vec::new();
    for i in 1..=8u64 {
        let p = prompt_of(100 + i, base);
        bases.push(p.clone());
        sim.add(req(i, p, 1, &format!("s{i}"), 0, "")).expect("ok");
        assert!(sim.until_done(i));
    }
    for i in 1..=8u64 {
        let mut p = bases[(i - 1) as usize].clone();
        p.extend_from_slice(sim.out(i));
        let add = if i < 8 { 43 } else { 1747 };
        p.extend(prompt_of(200 + i, add));
        sim.add(req(10 + i, p, 5, &format!("s{i}"), 0, "")).expect("ok");
    }
    // The step plan's exact global prefill_attn partials must stay within the derived cap.
    let p = sim.s.plan(sim.rt.now_ms());
    sim.s.check_plan(&p).expect("plan valid");
    let parts_cap = (3 * 2112 / 128 + 2) * derived_splits(cap);
    let mut parts = 0usize;
    for g in p.segs.iter().filter(|g| g.kind == SegKind::Prefill && g.width > 16) {
        parts += manual_partials(g.pos0 as usize, g.width as usize);
    }
    assert!(parts <= parts_cap, "pa partials {parts} exceeded cap {parts_cap}");
    sim.run();
    for i in 11..=18 {
        assert!(sim.done(i));
    }
}

#[test]
fn multi_prefill_respects_pa_partials_cap_at_524k_ctx() {
    long_context_packing(500_000, 524_288);
}

#[test]
fn multi_prefill_respects_pa_partials_cap_at_1m_ctx() {
    long_context_packing(1_000_000, 1_048_576);
}

/// A session of the three long contexts admits, grows page by page as its prefill chunks land, parks, and its
/// pages are all accounted for — at 300,000, 524,288 and 1,048,576 tokens.
#[test]
fn long_context_sessions_admit_and_grow_page_by_page() {
    for cap in [300_000u64, 524_288u64, 1_048_576u64] {
        let t = cap as usize;
        let prompt_len = t - 1024;
        let c = Config {
            max_running: 1,
            slots: 1,
            pool_tokens: cap + 2 * 1024,
            session_cap_tokens: cap,
            max_chunk: 1024,
            max_prefill_rows: 1024,
            t_max: 1024 + 64,
            max_decode_rows: 16,
            ..Config::default()
        };
        let mut sim = Sim::new(c);
        sim.add(plain(1, prompt_of(1, prompt_len), 1)).expect("ok");
        let mut pages_before = 0usize;
        let mut pages_after: Vec<usize> = Vec::new();
        loop {
            sim.check();
            let now = sim.rt.now_ms();
            let p = sim.s.plan(now);
            assert!(!p.is_empty(), "a long session is never stuck mid-prefill");
            if let Err(e) = sim.s.check_plan(&p) {
                panic!("bad plan at cap {cap}: {e}");
            }
            let r = sim.rt.step(&p).expect("fake runtime never fails");
            let events = sim.s.commit(&p, &r, sim.rt.now_ms());
            sim.handle(events);
            sim.check();
            let used = sim.s.pages_used();
            if used != pages_before {
                pages_after.push(used);
                pages_before = used;
            }
            if sim.done(1) {
                break;
            }
        }
        assert!(sim.done(1));
        // the session parked with exactly its own pages
        assert_eq!(sim.s.parked(), 1, "cap {cap}");
        // the last sampled token has no KV row yet: pages follow the computed tokens, one less than the output
        let computed_len = prompt_len + sim.out(1).len() - 1;
        let want_pages = computed_len.div_ceil(1024);
        assert_eq!(pages_before, want_pages, "cap {cap}: pages accounted");
        assert_eq!(sim.s.pages_used(), want_pages, "cap {cap}: pages accounted in pool");
        assert!(
            pages_after.len() >= 2 && pages_after[0] == 1 && *pages_after.last().unwrap() == want_pages,
            "cap {cap}: pages grew one at a time ({pages_after:?})"
        );
        assert!(
            pages_after.windows(2).all(|w| w[1] == w[0] + 1),
            "cap {cap}: each page is added exactly once: {pages_after:?}"
        );
    }
}

/// A long session parked is reused by prefix: turn 2 re-prefills nothing beyond the cached prefix and parks again.
#[test]
fn long_context_sessions_are_reused_by_prefix() {
    for cap in [300_000u64, 524_288u64, 1_048_576u64] {
        let t = cap as usize;
        let prompt_len = t - 1024;
        let c = Config {
            max_running: 1,
            slots: 1,
            pool_tokens: cap + 2 * 1024,
            session_cap_tokens: cap,
            max_chunk: 8192,
            max_prefill_rows: 8192,
            t_max: 8192 + 128,
            max_decode_rows: 16,
            ..Config::default()
        };
        let mut sim = Sim::new(c);
        let p = prompt_of(1, prompt_len);
        sim.add(req(1, p.clone(), 1, "long", 0, "")).expect("ok");
        assert!(sim.until_done(1));
        assert_eq!(sim.s.parked(), 1, "cap {cap}");
        // turn 2: the whole previous turn + no new tokens, same session
        let mut p2 = p.clone();
        p2.extend_from_slice(sim.out(1));
        sim.add(req(2, p2.clone(), 30, "long", 0, "")).expect("ok");
        assert!(sim.until_done(2));
        assert_eq!(
            sim.cached[&2],
            u32::try_from(prompt_len + sim.out(1).len() - 1).expect("fits u32"),
            "cap {cap}: turn 2 reuses the turn-1 prefix"
        );
        assert_eq!(sim.s.parked(), 1, "cap {cap}: turn 2 parked, turn 1 dropped");
    }
}

/// A long session evicted under pressure loses its KV (its prefix is re-computed); the surviving session keeps
/// exactly its pages.
#[test]
fn long_context_sessions_are_evicted_under_pressure() {
    for cap in [300_000u64, 524_288u64, 1_048_576u64] {
        let t = cap as usize;
        let prompt_len = t - 1024;
        let c = Config {
            max_running: 4,
            slots: 4,
            pool_tokens: cap + 2 * 1024,
            session_cap_tokens: cap,
            max_chunk: 8192,
            max_prefill_rows: 8192,
            t_max: 8192 + 128,
            max_decode_rows: 16,
            ..Config::default()
        };
        let mut sim = Sim::new(c);
        let p1 = prompt_of(1, prompt_len);
        sim.add(req(1, p1.clone(), 1, "s1", 0, "")).expect("ok");
        assert!(sim.until_done(1));
        assert_eq!(sim.s.parked(), 1, "cap {cap}");
        // a second session of the same length does not fit in the free pages: it evicts session 1
        sim.add(req(2, prompt_of(2, prompt_len), 1, "s2", 0, "")).expect("ok");
        assert!(sim.until_done(2));
        assert!(sim.s.counters().evictions >= 1, "cap {cap}: session 1 evicted");
        let want_pages = (prompt_len + sim.out(2).len() - 1).div_ceil(1024);
        assert_eq!(sim.s.pages_used(), want_pages, "cap {cap}: only session 2 holds pages");
        // session 1's prefix is gone: a repeat of the same prompt reuses nothing
        sim.add(req(3, p1.clone(), 1, "s1", 0, "")).expect("ok");
        assert!(sim.until_done(3));
        assert_eq!(sim.cached[&3], 0, "cap {cap}: the evicted prefix is re-computed");
        assert_eq!(sim.s.pages_used(), (prompt_len + sim.out(3).len() - 1).div_ceil(1024));
    }
}

/// Long sessions under a tight pool are preempted: finished sessions free their pages, waiting sessions keep
/// their place, and the pool accounting ends at zero (`park_on_finish: false`).
#[test]
fn long_context_sessions_are_preempted_under_pressure() {
    for cap in [300_000u64, 524_288u64, 1_048_576u64] {
        let prompt_len = (cap as usize * 3 / 5 / 1024) * 1024;
        let c = Config {
            max_running: 2,
            slots: 2,
            pool_tokens: cap + 1024,
            session_cap_tokens: cap,
            max_chunk: 4096,
            max_prefill_rows: 4096,
            t_max: 8192,
            max_decode_rows: 16,
            park_on_finish: false,
            ..Config::default()
        };
        let mut sim = Sim::new(c);
        for i in 1..=3u64 {
            sim.add(req(i, prompt_of(i, prompt_len), 1024, &format!("s{i}"), 0, ""))
                .expect("ok");
        }
        sim.run();
        for i in 1..=3u64 {
            assert!(sim.done(i), "cap {cap}: request {i} did not finish");
        }
        assert!(
            sim.s.counters().preemptions > 0,
            "cap {cap}: the tight pool forces a preemption"
        );
        // the finished sequences hold no pages; the waiting one ends with the pool empty
        assert_eq!(
            sim.s.pages_used(),
            0,
            "cap {cap}: every finished session freed its pages"
        );
        assert_eq!(
            sim.s.pages_used() + sim.s.pages_free(),
            sim.s.pages_total(),
            "cap {cap}: pool accounting"
        );
    }
}

// ---------- Tests for the partials guard against a refusing runtime (the engine's `meta::pa_items` check) ----------

/// A fake backend that refuses a step whose global prefill-attention partials exceed a configured cap, the way the
/// engine does (`engine::meta::pa_items`: `parts.max(1) <= lim.pa_partials_cap`, refusal message "prefill ws"),
/// so the scheduler can only pass if it planned inside the cap.
struct CappedRuntime {
    cap: usize,
    inner: FakeRuntime,
}

impl ModelRuntime for CappedRuntime {
    fn caps(&self) -> RuntimeCaps {
        let mut c = self.inner.caps();
        c.pa_partials_cap = Some(self.cap);
        c
    }

    fn step(&mut self, plan: &StepPlan) -> Result<Vec<SegResult>, StepError> {
        let mut parts = 0usize;
        for g in plan.segs.iter().filter(|g| g.kind == SegKind::Prefill) {
            parts += manual_partials(g.pos0 as usize, g.width as usize);
        }
        if parts.max(1) > self.cap {
            return Err(StepError::Request("prefill ws".into()));
        }
        self.inner.step(plan)
    }

    fn now_ms(&self) -> f64 {
        self.inner.now_ms()
    }
}

/// Scheduler and a refusing fake runtime, wired the way `EngineBackend` wires them: the runtime's reported cap
/// narrows the scheduler's config.
struct CapHarness {
    s: Scheduler,
    rt: CappedRuntime,
    done: BTreeMap<u64, bool>,
}

impl CapHarness {
    fn new(mut c: Config, cap: usize) -> Self {
        c.pa_partials_cap = Some(cap); // what `EngineBackend` narrows the config with
        let s = Scheduler::new(c).expect("valid config");
        let rt = CappedRuntime {
            cap,
            inner: FakeRuntime::new(FakeCost::default()),
        };
        Self {
            s,
            rt,
            done: BTreeMap::new(),
        }
    }

    fn add(&mut self, r: GenRequest) {
        self.s.add(r, self.rt.now_ms()).expect("ok");
    }

    fn handle(&mut self, events: Vec<SeqEvent>) {
        for e in events {
            if let Some(f) = e.finish {
                self.done.insert(e.seq, true);
                if let Finish::Error(msg) = f {
                    panic!("request {} failed: {msg}", e.seq);
                }
            }
        }
    }

    fn step(&mut self) -> bool {
        let events = self.s.take_events();
        self.handle(events);
        let p = self.s.plan(self.rt.now_ms());
        if p.is_empty() {
            return false;
        }
        self.s.check_plan(&p).expect("plan valid");
        let r = self.rt.step(&p);
        match r {
            Ok(r) => {
                let events = self.s.commit(&p, &r, self.rt.now_ms());
                self.handle(events);
                true
            }
            Err(StepError::Request(m)) => {
                panic!("the engine refused a step ({m}) above its reported cap");
            }
            Err(StepError::Device(m)) => panic!("device error: {m}"),
        }
    }

    fn run_until(&mut self, id: u64) -> bool {
        while !self.done.get(&id).copied().unwrap_or(false) {
            if !self.step() {
                return false;
            }
        }
        true
    }

    fn run(&mut self) {
        while self.step() {}
    }
}

/// The engine's own cap for a configured session length (tiles x the per-tile split cap the workspace is sized
/// with — `ink_model`'s `pa_ws_bytes_capped` number in partials).
fn engine_cap(session_cap: u64, t_max: usize) -> usize {
    (3 * t_max / 128 + 2) * derived_splits(session_cap)
}

/// A long prefill (prompt = cap - 1) at each long context, with the production chunk (t_max 8,320) and the
/// 2,112 row limit, must never produce a refused step and still finish.
#[test]
fn long_prefill_never_refused_at_long_contexts() {
    for session_cap in [262_144u64, 524_288u64, 1_048_576u64] {
        for (t_max, chunk) in [(2_112u32, 2_048u32), (8_320u32, 8_192u32)] {
            let c = Config {
                max_running: 1,
                slots: 1,
                pool_tokens: 2 * session_cap,
                session_cap_tokens: session_cap,
                max_chunk: chunk,
                max_prefill_rows: chunk,
                t_max,
                max_decode_rows: 16,
                ..Config::default()
            };
            let mut harness = CapHarness::new(c, engine_cap(session_cap, t_max as usize));
            harness.add(plain(1, prompt_of(1, session_cap as usize - 1), 1));
            assert!(
                harness.run_until(1),
                "session cap {session_cap}, t_max {t_max}: the long prefill did not finish"
            );
        }
    }
}

/// The first segment of a step, which the packed-segment guard never checked, is shrunk to fit the reported cap
/// instead of refusing: at 524,288 keys with t_max 2,112, the cap the fake backend enforces sits below a
/// continuation segment's partials, so the run only completes if the scheduler shrinks the segment.
#[test]
fn first_segment_shrunk_to_fit_the_reported_cap() {
    let session_cap = 524_288u64;
    let c = Config {
        max_running: 1,
        slots: 1,
        pool_tokens: 2 * session_cap,
        session_cap_tokens: session_cap,
        max_chunk: 2_048,
        max_prefill_rows: 2_048,
        t_max: 2_112,
        max_decode_rows: 16,
        ..Config::default()
    };
    let cap = 1_000usize;
    let mut harness = CapHarness::new(c, cap);
    harness.add(plain(1, prompt_of(1, session_cap as usize - 1), 1));
    assert!(
        harness.run_until(1),
        "the long prefill did not finish within the reported cap"
    );
}

/// Several prefill segments in one step still stop at the reported cap (no packed segment past the cap), and each
/// resumed request still finishes.
#[test]
fn packing_still_stops_at_the_reported_cap() {
    for session_cap in [262_144u64, 524_288u64, 1_048_576u64] {
        let base = if session_cap == 262_144 {
            240_000usize
        } else {
            (session_cap as usize) / 2
        };
        let c = Config {
            max_running: 8,
            slots: 8,
            pool_tokens: 8 * session_cap + 2 * 1024,
            session_cap_tokens: session_cap,
            max_chunk: 2_048,
            max_prefill_rows: 2_048,
            t_max: 2_112,
            max_decode_rows: 16,
            ..Config::default()
        };
        let mut harness = CapHarness::new(c, engine_cap(session_cap, 2_112));
        let mut bases = Vec::new();
        for i in 1..=8u64 {
            let p = prompt_of(100 + i, base);
            bases.push(p.clone());
            harness.add(req(i, p, 1, &format!("s{i}"), 0, ""));
            assert!(harness.run_until(i), "parking session {i} did not finish");
        }
        for i in 1..=8u64 {
            let mut p = bases[(i - 1) as usize].clone();
            p.extend(prompt_of(200 + i, 43));
            harness.add(req(10 + i, p, 5, &format!("s{i}"), 0, ""));
        }
        harness.run();
        for i in 11..=18u64 {
            assert!(
                harness.done.get(&i).copied().unwrap_or(false),
                "request {i} did not finish"
            );
        }
    }
}
