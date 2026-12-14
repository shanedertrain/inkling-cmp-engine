//! [`RuntimeAdapter`] over a model-free [`Runtime`]: slot handling, sampling and logprobs, refused plans, and the
//! scheduler + adapter loop end to end.

use std::cell::RefCell;
use std::convert::Infallible;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ink_backend::{Backend, GenRequest, SamplingParams, StepOutput};
use ink_record::Source;
use ink_rt_api::{
    DeviceSampling, Dump, EngineConfig, Glue, Graphs, LOGIT_ROW, Runtime, RuntimeError, RuntimeStats, SegIn,
    SlotCheckpoints, SpecRuntime, TapFn, VOCAB,
};
use ink_runtime::RuntimeAdapter;
use ink_sched::{Config, Drafting, EngineBackend, ModelRuntime, SegKind, Segment, StepError, StepPlan, Stop};

/// What the fake engine saw, shared with the test.
#[derive(Clone, Debug, Default)]
struct Log {
    resets: Vec<usize>,
    forwards: Vec<Vec<(usize, Vec<i32>, usize)>>,
    commits: Vec<Vec<u32>>,
    /// Calls that copied logit rows, read only the device argmax, and used the device sampler.
    logit_copies: usize,
    argmax_reads: usize,
    /// `mask_logits` calls: first row, rows, ids.
    masks: Vec<(usize, usize, Vec<i32>)>,
    sample_reads: usize,
    /// Checkpoints taken and rollbacks made.
    checkpoints: Vec<(usize, usize)>,
    rollbacks: Vec<(usize, usize)>,
    /// Saved token rows (slot).
    saves: Vec<usize>,
    /// `use_saved_row` calls (slot).
    uses: Vec<usize>,
    /// The next `argmax_host` fails with this error (a failure after the forward call).
    fail_argmax: Option<RuntimeError>,
}

/// A model-free engine: per-slot lengths as `ink::Engine` keeps them; the logit row of input id `x` peaks at
/// `(x + 1) % 1000`, with `x % 7` as the runner-up.
struct FakeEngine {
    lengths: Vec<usize>,
    /// Pages held per slot and pages free, as `ink::Engine` counts them (1,024 tokens each).
    pages: Vec<usize>,
    free_pages: usize,
    pending: Vec<(usize, usize)>,
    /// The pending call was committed (as `ink::Engine`'s flag).
    committed: bool,
    rows: Vec<i32>,
    /// Ids masked per logit row of the last call (the device argmax honours them).
    masked: Vec<Vec<i32>>,
    /// Allow-masks per logit row of the last call (the device argmax honours them).
    allowed: Vec<Option<Vec<u32>>>,
    /// Per logit row: its segment and the position its token is sampled at.
    row_seg: Vec<(usize, usize)>,
    log: Rc<RefCell<Log>>,
    /// Per slot the checkpoint position, when the engine has slot checkpoints.
    ckpt: Option<Vec<Option<usize>>>,
    /// Per slot the saved token row (the checkpoint's last prompt token), when the engine has them.
    saved: Vec<Option<SavedRow>>,
}

/// One saved token row: the (last prefill segment's) input id and the position the token after the prompt is
/// sampled at.
#[derive(Debug, Clone, Copy)]
struct SavedRow {
    x: i32,
    pos: usize,
}

impl FakeEngine {
    fn new(slots: usize, log: Rc<RefCell<Log>>) -> Self {
        Self {
            lengths: vec![0; slots],
            pages: vec![0; slots],
            free_pages: 16,
            pending: Vec::new(),
            committed: true,
            rows: Vec::new(),
            masked: Vec::new(),
            allowed: Vec::new(),
            row_seg: Vec::new(),
            log,
            ckpt: None,
            saved: vec![None; slots],
        }
    }

    fn with_checkpoints(mut self) -> Self {
        self.ckpt = Some(vec![None; self.lengths.len()]);
        self
    }
}

impl SlotCheckpoints for FakeEngine {
    fn checkpoint(&mut self, slot: usize) -> Result<(), RuntimeError> {
        let len = self.lengths[slot];
        assert!(len > 0, "checkpoint of an empty slot");
        self.ckpt.as_mut().expect("checkpoints")[slot] = Some(len);
        self.saved[slot] = None;
        self.log.borrow_mut().checkpoints.push((slot, len));
        Ok(())
    }
    fn checkpoint_pos(&self, slot: usize) -> Option<usize> {
        self.ckpt.as_ref().and_then(|c| c[slot])
    }
    fn saved_row_supported(&self) -> bool {
        true
    }
    fn save_token_row(&mut self, slot: usize, row: usize) -> Result<(), RuntimeError> {
        let Some(&x) = self.rows.get(row) else {
            return Err(RuntimeError::request(format!("row {row} outside the last call")));
        };
        let Some(&(_, pos)) = self.row_seg.get(row) else {
            return Err(RuntimeError::request(format!("row {row} outside the last call")));
        };
        self.saved[slot] = Some(SavedRow { x, pos });
        self.log.borrow_mut().saves.push(slot);
        Ok(())
    }
    fn use_saved_row(&mut self, slot: usize) -> Result<(), RuntimeError> {
        let Some(saved) = self.saved[slot] else {
            return Err(RuntimeError::request(format!("slot {slot} has no saved row")));
        };
        self.log.borrow_mut().uses.push(slot);
        self.rows = vec![saved.x];
        self.row_seg = vec![(0, saved.pos)];
        self.masked = vec![Vec::new()];
        self.allowed = vec![None];
        self.pending = vec![(slot, 0)];
        self.committed = false;
        Ok(())
    }
    fn rollback(&mut self, slot: usize, pos: usize) -> Result<(), RuntimeError> {
        if self.checkpoint_pos(slot) != Some(pos) || pos > self.lengths[slot] {
            return Err(RuntimeError::request(format!("slot {slot}: no checkpoint at {pos}")));
        }
        self.lengths[slot] = pos;
        let keep = pos.div_ceil(1024).min(self.pages[slot]);
        self.free_pages += self.pages[slot] - keep;
        self.pages[slot] = keep;
        self.log.borrow_mut().rollbacks.push((slot, pos));
        Ok(())
    }
}

fn next_of(x: i32) -> i32 {
    (x + 1) % 1000
}

impl Runtime for FakeEngine {
    fn identity(&self) -> Source {
        Source::this_build()
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        // as the Rust engine: a slot of the uncommitted last call is not reset
        if !self.committed && self.pending.iter().any(|&(s, _)| s == slot) {
            return Err(RuntimeError::request(format!("slot {slot} is in the uncommitted call")));
        }
        self.lengths[slot] = 0;
        self.free_pages += std::mem::take(&mut self.pages[slot]);
        if let Some(c) = &mut self.ckpt {
            c[slot] = None;
        }
        self.saved[slot] = None;
        self.log.borrow_mut().resets.push(slot);
        Ok(())
    }
    fn length(&self, slot: usize) -> Result<usize, RuntimeError> {
        self.lengths
            .get(slot)
            .copied()
            .ok_or_else(|| RuntimeError::request(format!("no slot {slot}")))
    }
    fn forward(&mut self, segs: &[SegIn<'_>]) -> Result<usize, RuntimeError> {
        for s in segs {
            let need = (self.lengths[s.slot] + s.ids.len()).div_ceil(1024);
            while self.pages[s.slot] < need {
                if self.free_pages == 0 {
                    return Err(RuntimeError::request(format!(
                        "KV page pool exhausted pages {:?} lengths {:?}",
                        self.pages, self.lengths
                    )));
                }
                self.free_pages -= 1;
                self.pages[s.slot] += 1;
            }
        }
        self.pending = segs.iter().map(|s| (s.slot, s.ids.len())).collect();
        self.committed = false;
        self.rows = segs
            .iter()
            .filter(|s| s.logits == 1)
            .map(|s| *s.ids.last().expect("rows"))
            .collect();
        self.masked = vec![Vec::new(); self.rows.len()];
        self.allowed = vec![None; self.rows.len()];
        self.row_seg = segs
            .iter()
            .enumerate()
            .filter(|(_, s)| s.logits == 1)
            .map(|(i, s)| (i, self.lengths[s.slot] + s.ids.len()))
            .collect();
        self.log
            .borrow_mut()
            .forwards
            .push(segs.iter().map(|s| (s.slot, s.ids.to_vec(), s.logits)).collect());
        Ok(self.rows.len())
    }
    fn commit(&mut self, kept: &[u32]) -> Result<(), RuntimeError> {
        if self.committed || kept.len() != self.pending.len() {
            return Err(RuntimeError::request("commit does not match the last call".to_owned()));
        }
        self.committed = true;
        for (&(slot, m), &k) in self.pending.iter().zip(kept) {
            assert!(k as usize <= m);
            self.lengths[slot] += k as usize;
        }
        self.log.borrow_mut().commits.push(kept.to_vec());
        Ok(())
    }
    fn free_pages(&self) -> Result<usize, RuntimeError> {
        Ok(self.free_pages)
    }
    fn samples_on_device(&self) -> bool {
        true
    }
    /// A stand-in device sampler: greedy rows take the fake model's next token; sampled rows a token that depends
    /// only on the row's input token, the seed and the position (the real kernel's contract).
    fn sample_host(&mut self, params: &[DeviceSampling], rows: usize, out: &mut Vec<i32>) -> Result<(), RuntimeError> {
        if params.len() != self.pending.len() {
            return Err(RuntimeError::request(
                "sampling controls do not match the last call".to_owned(),
            ));
        }
        self.log.borrow_mut().sample_reads += 1;
        out.clear();
        for (&x, &(seg, pos)) in self.rows.iter().zip(&self.row_seg).take(rows) {
            let p = params[seg];
            out.push(if p.temperature == 0.0 {
                next_of(x)
            } else {
                let h = (x as u64).wrapping_mul(0x9E37_79B9) ^ p.seed.wrapping_mul(31) ^ (pos as u64).wrapping_mul(131);
                i32::try_from(h % 997).expect("small")
            });
        }
        Ok(())
    }
    fn argmax_host(&self, rows: usize, out: &mut Vec<i32>) -> Result<(), RuntimeError> {
        if let Some(e) = self.log.borrow_mut().fail_argmax.take() {
            return Err(e);
        }
        self.log.borrow_mut().argmax_reads += 1;
        out.clear();
        out.extend(
            self.rows
                .iter()
                .zip(&self.masked)
                .zip(&self.allowed)
                .take(rows)
                .map(|((&x, m), a)| {
                    let mut t = if m.contains(&next_of(x)) { x % 7 } else { next_of(x) };
                    if let Some(a) = a {
                        // an id whose bit is clear is never sampled: the argmax downgrades to the lowest admitted one
                        let clear = |v: usize| v / 32 >= a.len() || a[v / 32] & (1 << (v % 32)) == 0;
                        if clear(t as usize) {
                            for v in 0..32 * a.len() {
                                if !clear(v) {
                                    t = v as i32;
                                    break;
                                }
                            }
                        }
                    }
                    t
                }),
        );
        Ok(())
    }
    fn mask_logits(&mut self, first: usize, rows: usize, ids: &[i32]) -> Result<(), RuntimeError> {
        for m in &mut self.masked[first..first + rows] {
            m.extend_from_slice(ids);
        }
        self.log.borrow_mut().masks.push((first, rows, ids.to_vec()));
        Ok(())
    }
    fn mask_allowed(&mut self, row: usize, allowed: &[u32]) -> Result<(), RuntimeError> {
        let slot = self
            .allowed
            .get_mut(row)
            .ok_or_else(|| RuntimeError::request(format!("row {row} outside the last call")))?;
        *slot = Some(allowed.to_vec());
        Ok(())
    }
    fn logits_host(&self, rows: usize, out: &mut Vec<f32>) -> Result<(), RuntimeError> {
        self.log.borrow_mut().logit_copies += 1;
        out.clear();
        out.resize(rows * LOGIT_ROW, -10.0);
        for (r, &x) in self.rows.iter().take(rows).enumerate() {
            out[r * LOGIT_ROW + usize::try_from(next_of(x)).expect("id")] = 5.0;
            out[r * LOGIT_ROW + usize::try_from(x % 7).expect("id")] = 4.0;
        }
        Ok(())
    }
    fn set_graphs(&mut self, _: Graphs) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn set_glue(&mut self, _: Glue) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn set_tap(&mut self, _: Option<TapFn>) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn stats(&self) -> Result<RuntimeStats, RuntimeError> {
        Ok(RuntimeStats::default())
    }
    fn marks(&mut self) -> Result<Vec<(String, f32)>, RuntimeError> {
        Ok(Vec::new())
    }
    fn dump(&mut self, _: Dump, _: &Path) -> Result<(), RuntimeError> {
        Ok(())
    }
    fn spec(&mut self) -> Option<&mut dyn SpecRuntime> {
        None
    }
    fn checkpoints(&mut self) -> Option<&mut dyn SlotCheckpoints> {
        if self.ckpt.is_some() { Some(self) } else { None }
    }
}

fn config(slots: u32) -> EngineConfig {
    EngineConfig {
        max_slots: slots,
        num_pages: 16,
        ..EngineConfig::default()
    }
}

fn adapter(slots: u32) -> (RuntimeAdapter, Rc<RefCell<Log>>) {
    let log = Rc::new(RefCell::new(Log::default()));
    let rt = FakeEngine::new(slots as usize, Rc::clone(&log));
    (RuntimeAdapter::new(Box::new(rt), &config(slots)), log)
}

fn seg(seq: u64, slot: u32, kind: SegKind, pos0: u32, tokens: Vec<i32>, samples: bool, reset: bool) -> Segment {
    // the scheduler's pages for the segment: ceil((pos0 + width) / 1024)
    let pages = (0..(pos0 as usize + tokens.len()).div_ceil(1024))
        .map(|p| u32::try_from(p).expect("page id"))
        .collect();
    Segment {
        seq,
        slot,
        kind,
        pos0,
        width: u32::try_from(tokens.len()).expect("width"),
        tokens,
        samples,
        reset_slot: reset,
        pages,
        sampling: SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        stop: Stop::default(),
        take_checkpoint: kind == SegKind::Prefill && samples,
        allowed: None,
        dsa_exact_spans: None,
        dsa_pin_pages: None,
        dsa_pin_chunks: None,
    }
}

fn plan(segs: Vec<Segment>, idle: Vec<u32>) -> StepPlan {
    StepPlan {
        segs,
        stale_slots: idle,
        ..StepPlan::default()
    }
}

#[test]
fn caps_describe_a_runtime_with_its_own_pages() {
    let (a, _) = adapter(8);
    let c = a.caps();
    assert_eq!((c.max_slots, c.t_max, c.page_tokens), (8, 2112, 1024));
    assert!(!c.external_pages && !c.conv_checkpoints);
    assert_eq!(c.drafter, Drafting::None);
    assert_eq!((c.vocab as usize, c.kv_pages), (VOCAB, Some(16)));
}

#[test]
fn prefill_decode_and_greedy_sampling() {
    let (mut a, log) = adapter(4);
    // chunk 1 of a prompt (no sample), then the last chunk together with another session's first chunk
    let r = a
        .step(&plan(
            vec![seg(1, 0, SegKind::Prefill, 0, vec![10, 11, 12], false, true)],
            vec![1, 2, 3],
        ))
        .expect("step");
    assert!(r.is_empty());
    let r = a
        .step(&plan(
            vec![
                seg(1, 0, SegKind::Prefill, 3, vec![13, 14], true, false),
                seg(2, 1, SegKind::Prefill, 0, vec![500], true, true),
            ],
            vec![2, 3],
        ))
        .expect("step");
    assert_eq!(
        r.iter().map(|r| (r.seq, r.tokens.clone())).collect::<Vec<_>>(),
        [(1, vec![15]), (2, vec![501])]
    );
    let r = a
        .step(&plan(
            vec![
                seg(1, 0, SegKind::Decode, 5, vec![15], true, false),
                seg(2, 1, SegKind::Decode, 1, vec![501], true, false),
            ],
            vec![2, 3],
        ))
        .expect("step");
    assert_eq!(r[0].tokens, [16]);
    assert_eq!(r[1].tokens, [502]);
    let log = log.borrow();
    assert!(log.resets.is_empty(), "slots that never held state need no reset");
    assert_eq!(log.commits, [vec![3], vec![2, 1], vec![1, 1]]);
    assert_eq!(log.forwards[1][0], (0, vec![13, 14], 1));
    assert_eq!(
        (log.argmax_reads, log.logit_copies),
        (2, 0),
        "greedy rows without logprobs read only the device argmax"
    );
}

#[test]
fn a_page_count_out_of_step_fails_the_step() {
    let (mut a, _) = adapter(2);
    let mut g = seg(1, 0, SegKind::Prefill, 0, vec![1, 2], true, true);
    g.pages.clear(); // the scheduler would hold no page for a slot that holds one
    let e = a.step(&plan(vec![g], vec![1])).expect_err("pages out of step");
    assert!(e.to_string().contains("KV pages out of step"), "{e}");
}

#[test]
fn stale_slots_are_reset_once_and_resume_keeps_state() {
    let (mut a, log) = adapter(2);
    a.step(&plan(
        vec![seg(1, 0, SegKind::Prefill, 0, vec![1, 2], true, true)],
        vec![1],
    ))
    .expect("step");
    // the sequence parks (slot 0 held), then a new request resumes it exactly in slot 0: no reset
    a.step(&plan(
        vec![seg(9, 0, SegKind::Prefill, 2, vec![3, 4], true, false)],
        vec![1],
    ))
    .expect("step");
    assert!(
        log.borrow().resets.is_empty(),
        "a fresh slot and an exact resume need no reset"
    );
    // slot 0 becomes stale (evicted): reset once, however many plans name it
    a.step(&plan(
        vec![seg(3, 1, SegKind::Prefill, 0, vec![7], true, true)],
        vec![0],
    ))
    .expect("step");
    a.step(&plan(
        vec![seg(3, 1, SegKind::Decode, 1, vec![8], true, false)],
        vec![0],
    ))
    .expect("step");
    assert_eq!(log.borrow().resets, [0], "stale slot 0 once; slot 1 never held state");
    assert_eq!(a.runtime().length(0).expect("slot"), 0);
}

#[test]
fn plans_the_runtime_cannot_run_are_refused() {
    let (mut a, _) = adapter(2);
    let e = a
        .step(&plan(
            vec![seg(1, 0, SegKind::Prefill, 1024, vec![1], true, true)],
            vec![],
        ))
        .expect_err("reset above 0");
    assert!(e.to_string().contains("not wired"), "{e}");
    let mut verify = seg(1, 0, SegKind::Decode, 0, vec![1], true, false);
    verify.width = 3;
    let e = a.step(&plan(vec![verify], vec![])).expect_err("verify rows");
    assert!(e.to_string().contains("drafter"), "{e}");
    let e = a
        .step(&plan(
            vec![seg(1, 0, SegKind::Decode, 0, vec![1, 2, 3], true, false)],
            vec![],
        ))
        .expect_err("two tokens in a decode segment");
    assert!(e.to_string().contains("3 tokens for a Decode segment"), "{e}");
    let e = a
        .step(&plan(vec![seg(1, 1, SegKind::Decode, 5, vec![1], true, false)], vec![]))
        .expect_err("length mismatch");
    assert!(e.to_string().contains("holds 0 tokens"), "{e}");
    let e = a
        .step(&plan(vec![seg(1, 2, SegKind::Prefill, 0, vec![1], true, true)], vec![]))
        .expect_err("slot out of range");
    assert!(e.to_string().contains("outside"), "{e}");
}

#[test]
fn logprobs_and_seeded_sampling() {
    let (mut a, _) = adapter(1);
    let mut g = seg(1, 0, SegKind::Prefill, 0, vec![20], true, true);
    g.sampling.num_logprobs = Some(2);
    let r = a.step(&plan(vec![g], vec![])).expect("step");
    let lp = &r[0].logprobs[0];
    assert_eq!((r[0].tokens[0], lp.rank), (21, 1));
    assert_eq!(lp.top_ids, [21, 20 % 7]);
    assert!(lp.logprob < 0.0 && lp.logprob > -1.0, "{lp:?}");
    // temperature 1 with a seed: the same draws in a fresh adapter
    let draws = |seed| {
        let (mut a, _) = adapter(1);
        let mut out = Vec::new();
        let mut last = 3;
        for pos in 0..32 {
            let mut g = seg(1, 0, SegKind::Decode, pos, vec![last], true, pos == 0);
            g.sampling.temperature = 1.0;
            g.sampling.seed = Some(seed);
            last = a.step(&plan(vec![g], vec![])).expect("step")[0].tokens[0];
            out.push(last);
        }
        out
    };
    assert_eq!(draws(5), draws(5));
    assert_ne!(draws(5), draws(6));
}

/// Scheduler + adapter + fake engine through [`EngineBackend`]: four concurrent greedy requests get the stream the
/// fake model defines, whatever the interleaving.
#[test]
fn engine_backend_over_the_adapter() {
    let be = EngineBackend::spawn(Config::default(), || {
        let log = Rc::new(RefCell::new(Log::default()));
        Ok::<_, Infallible>(RuntimeAdapter::new(Box::new(FakeEngine::new(8, log)), &config(8)))
    })
    .expect("spawns");
    assert_eq!(be.caps().kv_pages, Some(16));
    let outs: Arc<Mutex<Vec<(u64, StepOutput)>>> = Arc::default();
    for id in 0..4_u64 {
        let prompt: Vec<i32> = (0..3000)
            .map(|i| i32::try_from((i + id * 7) % 900).expect("id"))
            .collect();
        let outs = Arc::clone(&outs);
        be.submit(
            GenRequest {
                id,
                prompt,
                max_new_tokens: 20,
                sampling: SamplingParams {
                    temperature: 0.0,
                    ..SamplingParams::default()
                },
                ..GenRequest::default()
            },
            Box::new(move |o| outs.lock().expect("lock").push((id, o))),
        );
    }
    let t0 = Instant::now();
    while outs.lock().expect("lock").iter().filter(|(_, o)| o.done).count() < 4
        && t0.elapsed() < Duration::from_secs(10)
    {
        std::thread::sleep(Duration::from_millis(2));
    }
    let outs = outs.lock().expect("lock");
    for id in 0..4_u64 {
        let toks: Vec<i32> = outs
            .iter()
            .filter(|(i, _)| *i == id)
            .flat_map(|(_, o)| {
                assert!(o.error.is_none(), "{o:?}");
                o.tokens.clone()
            })
            .collect();
        let last = i32::try_from((2999 + id * 7) % 900).expect("id");
        let want: Vec<i32> = (1..=20).map(|k| (last + k) % 1000).collect();
        assert_eq!(toks, want, "request {id}");
    }
}

/// Without verify segments, a plan with decode segments and a prefill chunk runs as one call, every row committed.
#[test]
fn mixed_plans_run_as_one_call() {
    let (mut a, log) = adapter(2);
    a.step(&plan(
        vec![seg(1, 0, SegKind::Prefill, 0, vec![1, 2], true, true)],
        vec![1],
    ))
    .expect("step");
    let r = a
        .step(&plan(
            vec![
                seg(1, 0, SegKind::Decode, 2, vec![3], true, false),
                seg(2, 1, SegKind::Prefill, 0, vec![9, 10, 11], false, true),
            ],
            vec![],
        ))
        .expect("step");
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].tokens, [4]);
    let log = log.borrow();
    assert_eq!(log.forwards.len(), 2);
    assert_eq!(log.forwards[1], [(0, vec![3], 1), (1, vec![9, 10, 11], 0)]);
    assert_eq!(log.commits, [vec![2], vec![1, 3]]);
}

/// The scheduler (narrowed by the adapter's caps) and the adapter keep the runtime's own page pool in step: random
/// sessions, multi-turn resumes, cancels and evictions on a pool of 16 pages never exhaust the runtime's pages.
#[test]
fn scheduler_and_runtime_pools_agree() {
    let log = Rc::new(RefCell::new(Log::default()));
    let a = RuntimeAdapter::new(Box::new(FakeEngine::new(4, Rc::clone(&log))), &config(4));
    assert!(!a.caps().slot_rollback);
    pools_agree(a, ink_sched::PrefixReuse::ExactResume);
}

/// As [`scheduler_and_runtime_pools_agree`] with slot checkpoints: follow-up prompts that extend an earlier prompt
/// but not its reply roll the parked slot back to the prompt's end; pages and lengths stay in step.
#[test]
fn scheduler_and_runtime_pools_agree_with_rollbacks() {
    let log = Rc::new(RefCell::new(Log::default()));
    let rt = FakeEngine::new(4, Rc::clone(&log)).with_checkpoints();
    let a = RuntimeAdapter::new(Box::new(rt), &config(4));
    assert!(a.caps().slot_rollback);
    pools_agree(a, ink_sched::PrefixReuse::SlotRollback);
    let log = log.borrow();
    assert!(!log.rollbacks.is_empty(), "rollbacks exercised");
    assert!(log.rollbacks.iter().all(|r| log.checkpoints.contains(r)));
}

fn pools_agree(mut a: RuntimeAdapter, reuse: ink_sched::PrefixReuse) {
    use ink_sched::Scheduler;
    let caps = a.caps();
    let mut cfg = Config {
        slots: caps.max_slots,
        max_running: 3,
        pool_tokens: u64::from(caps.kv_pages.expect("own pages")) * 1024,
        session_cap_tokens: 16 * 1024,
        spec_k: 0,
        prefix_reuse: reuse,
        trim_parked_pages: false,
        ..Config::default()
    };
    cfg.max_chunk = 2048;
    let mut s = Scheduler::new(cfg).expect("config");
    let mut x: u64 = 0x1234_5678;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let mut history: Vec<Vec<i32>> = Vec::new();
    let (mut next, mut now) = (0_u64, 0.0);
    let mut resumed = 0;
    for step in 0..4000 {
        if rnd(20) == 0 {
            // a new prompt, or a previous one plus a suffix (exact resume when still parked in its slot)
            let mut prompt: Vec<i32> = if !history.is_empty() && rnd(2) == 0 {
                history[usize::try_from(rnd(history.len() as u64)).expect("index")].clone()
            } else {
                Vec::new()
            };
            let extra = 1 + rnd(3000) as usize;
            prompt.extend((0..extra).map(|_| i32::try_from(rnd(900)).expect("id")));
            if prompt.len() < 12_000 {
                history.push(prompt.clone());
                let r = GenRequest {
                    id: next,
                    prompt,
                    // one token parks exactly the prompt, so a later prompt extending it resumes exactly
                    max_new_tokens: if rnd(2) == 0 {
                        1
                    } else {
                        1 + u32::try_from(rnd(300)).expect("n")
                    },
                    sampling: SamplingParams {
                        temperature: 0.0,
                        ..SamplingParams::default()
                    },
                    ..GenRequest::default()
                };
                let _ = s.add(r, now);
                next += 1;
            }
        }
        if rnd(50) == 0 && next > 0 {
            s.cancel(rnd(next), now);
        }
        s.take_events();
        let p = s.plan(now);
        if p.is_empty() {
            continue;
        }
        let r = a.step(&p).unwrap_or_else(|e| {
            panic!(
                "step {step}: {e}\nplan {:?}\nused {}",
                p.segs
                    .iter()
                    .map(|g| (g.seq, g.slot, g.kind, g.pos0, g.width, g.reset_slot, g.pages.len()))
                    .collect::<Vec<_>>(),
                s.pages_used()
            )
        });
        s.commit(&p, &r, now);
        resumed += p
            .segs
            .iter()
            .filter(|g| !g.reset_slot && g.kind == SegKind::Prefill && g.pos0 > 0)
            .count();
        s.check_invariants().expect("invariants");
        now += 10.0;
    }
    assert!(s.counters().prefix_hits > 0 && resumed > 0, "exact resumes exercised");
    assert!(s.counters().evictions > 0, "evictions exercised");
}

/// A request error after the forward call (the argmax read fails): the step fails, the adapter drops the call's rows
/// (commit of 0 rows: the slot does not advance), so the next step can reset the slot the back end aborted.
#[test]
fn a_request_error_after_the_forward_call_leaves_the_slot_resettable() {
    let (mut a, log) = adapter(2);
    log.borrow_mut().fail_argmax = Some(RuntimeError::request("argmax refused"));
    let e = a
        .step(&plan(
            vec![seg(1, 0, SegKind::Prefill, 0, vec![1, 2], true, true)],
            vec![],
        ))
        .expect_err("argmax fails");
    assert!(matches!(e, StepError::Request(_)), "{e:?}");
    assert_eq!(
        log.borrow().commits.last().map(Vec::as_slice),
        Some(&[0][..]),
        "the failed call's rows are dropped"
    );
    assert_eq!(a.runtime().length(0).expect("slot"), 0);
    // the back end aborted seq 1: slot 0 is stale in the next plan and is reset before the new occupant's prefill
    let r = a
        .step(&plan(
            vec![seg(2, 0, SegKind::Prefill, 0, vec![5, 6], true, true)],
            vec![0],
        ))
        .expect("the slot is reset and reused");
    assert_eq!(r[0].tokens, [next_of(6)]);
    assert_eq!(log.borrow().resets, [0]);
}

/// A device error from the runtime is a device step error; the adapter makes no further runtime call for it.
#[test]
fn a_device_error_is_a_device_step_error() {
    let (mut a, log) = adapter(1);
    log.borrow_mut().fail_argmax = Some(RuntimeError::device("cuStreamSynchronize: CUDA_ERROR_ILLEGAL_ADDRESS"));
    let e = a
        .step(&plan(vec![seg(1, 0, SegKind::Prefill, 0, vec![1], true, true)], vec![]))
        .expect_err("device failure");
    assert!(
        matches!(&e, StepError::Device(m) if m.contains("ILLEGAL_ADDRESS")),
        "{e:?}"
    );
    assert!(
        log.borrow().commits.is_empty(),
        "nothing is committed on a dead runtime"
    );
}

/// Through [`EngineBackend`]: a device error fails every request the loop knows (the running one and the waiting
/// ones), the back end turns unhealthy and a later submit is answered with an error at once.
#[test]
fn a_device_error_stops_the_engine_backend() {
    let be = EngineBackend::spawn(
        Config {
            max_running: 1,
            ..Config::default()
        },
        || {
            let log = Rc::new(RefCell::new(Log::default()));
            log.borrow_mut().fail_argmax = Some(RuntimeError::device("CUDA_ERROR_ILLEGAL_ADDRESS"));
            Ok::<_, Infallible>(RuntimeAdapter::new(Box::new(FakeEngine::new(2, log)), &config(2)))
        },
    )
    .expect("spawns");
    let outs: Arc<Mutex<Vec<(u64, StepOutput)>>> = Arc::default();
    let submit = |id: u64| {
        let outs = Arc::clone(&outs);
        be.submit(
            GenRequest {
                id,
                prompt: vec![1, 2, 3],
                max_new_tokens: 4,
                // greedy: the step reads the device argmax, which fails
                sampling: SamplingParams {
                    temperature: 0.0,
                    ..SamplingParams::default()
                },
                ..GenRequest::default()
            },
            Box::new(move |o| outs.lock().expect("lock").push((id, o))),
        );
    };
    for id in 0..3 {
        submit(id);
    }
    let t0 = Instant::now();
    while be.healthy() && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(!be.healthy(), "the loop ends after a device error");
    submit(9);
    let outs = outs.lock().expect("lock");
    for id in [0, 1, 2, 9] {
        let last = outs.iter().rfind(|(i, _)| *i == id).map(|(_, o)| o).expect("an answer");
        assert!(
            last.done && last.error.is_some() && last.tokens.is_empty(),
            "request {id}: {last:?}"
        );
    }
    let first = outs.iter().find(|(i, _)| *i == 0).map(|(_, o)| o).expect("an answer");
    assert!(
        first
            .error
            .as_deref()
            .is_some_and(|m| m.contains("device failure") && m.contains("ILLEGAL_ADDRESS")),
        "{first:?}"
    );
}

/// `min_tokens`: while fewer than `min_tokens` are out, the stop ids of `Stop::masked` are masked in the row that
/// samples, on the device after the logprob copy and before the argmax / device sampler; from `min_tokens` on nothing
/// is masked.
#[test]
fn min_tokens_masks_stop_ids_before_sampling() {
    let with_stop = |mut g: Segment, generated, logprobs| {
        g.stop = Stop {
            ids: vec![21],
            generated,
            min_tokens: 2,
            max_tokens: 10,
            masked: vec![21, 5_000_000],
        };
        g.sampling.num_logprobs = logprobs;
        g
    };
    // device argmax: the peak 21 is masked, the runner-up 20 % 7 = 6 wins; the id beyond the vocabulary is dropped
    let (mut a, log) = adapter(2);
    let g = with_stop(seg(1, 0, SegKind::Prefill, 0, vec![20], true, true), 0, None);
    assert_eq!(a.step(&plan(vec![g], vec![1])).expect("step")[0].tokens, [6]);
    assert_eq!(log.borrow().masks, [(0, 1, vec![21])]);
    // the same at output 2 (generated 1 < 2), and not at output 3
    let g = with_stop(seg(1, 0, SegKind::Decode, 1, vec![20], true, false), 1, None);
    assert_eq!(a.step(&plan(vec![g], vec![1])).expect("step")[0].tokens, [6]);
    let g = with_stop(seg(1, 0, SegKind::Decode, 2, vec![20], true, false), 2, None);
    assert_eq!(a.step(&plan(vec![g], vec![1])).expect("step")[0].tokens, [21]);
    assert_eq!(log.borrow().masks.len(), 2);
    // with logprobs the rows are copied before the mask: the logprobs are of the raw row (21 ranks first)
    let (mut a, log) = adapter(1);
    let g = with_stop(seg(1, 0, SegKind::Prefill, 0, vec![20], true, true), 0, Some(2));
    let r = a.step(&plan(vec![g], vec![])).expect("step");
    assert_eq!(r[0].tokens, [6]);
    assert_eq!(
        (r[0].logprobs[0].rank, r[0].logprobs[0].top_ids.clone()),
        (2, vec![21, 6])
    );
    assert_eq!((log.borrow().logit_copies, log.borrow().masks.len()), (1, 1));
}

/// The scheduler configuration a test derives from the adapter's caps.
fn sched_for(a: &RuntimeAdapter) -> ink_sched::Scheduler {
    let c = a.caps();
    ink_sched::Scheduler::new(Config {
        slots: c.max_slots,
        max_running: c.max_slots.min(4),
        max_decode_rows: c.max_decode_rows,
        spec_k: 0,
        pool_tokens: 16 * 1024,
        session_cap_tokens: 16 * 1024,
        drafting: c.drafter,
        trim_parked_pages: false,
        prefix_reuse: ink_sched::PrefixReuse::ExactResume,
        ..Config::default()
    })
    .expect("config")
}

/// A constrained segment of a plain call reports its mask computations and microseconds; an unconstrained segment
/// reports zeros. The constraint sleeps 2 ms in `allowed` (one test only).
#[test]
fn plain_call_reports_mask_stats_for_a_constrained_segment() {
    use ink_backend::TokenConstraint;

    #[derive(Debug)]
    struct Sleepy;
    impl TokenConstraint for Sleepy {
        fn allowed(&self) -> Option<Arc<[u32]>> {
            std::thread::sleep(Duration::from_millis(2));
            Some(vec![1].into())
        }
        fn advance(&mut self, _token: u32) -> Result<(), String> {
            Ok(())
        }
        fn boxed_clone(&self) -> Box<dyn TokenConstraint> {
            Box::new(Self)
        }
    }

    let (mut a, _) = adapter(2);
    let mut s = sched_for(&a);
    let constrained = GenRequest {
        id: 1,
        prompt: vec![10, 11, 12],
        max_new_tokens: 8,
        sampling: SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        constraint: Some(Box::new(Sleepy)),
        ..GenRequest::default()
    };
    let plain = GenRequest {
        id: 2,
        prompt: vec![20, 21],
        max_new_tokens: 8,
        sampling: SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        ..GenRequest::default()
    };
    s.add(constrained, 0.0).expect("add");
    s.add(plain, 0.0).expect("add");
    let mut found = false;
    let mut step = 0_u32;
    while !found {
        let p = s.plan(f64::from(step));
        assert!(!p.is_empty(), "an empty plan with two live requests");
        let r = a.step(&p).expect("step");
        for (res, g) in r.iter().zip(p.segs.iter().filter(|g| g.samples)) {
            if g.allowed.is_some() {
                assert!(res.masks.count >= 1, "{res:?}");
                assert!(res.masks.micros > 0, "{res:?}");
                assert!(res.masks.max_micros >= res.masks.micros, "{res:?}");
                found = true;
            } else {
                assert_eq!(res.masks, Default::default());
            }
        }
        if found {
            break;
        }
        let _ = s.commit(&p, &r, f64::from(step));
        step += 1;
        assert!(step < 100, "no progress");
    }
}

/// A verify segment whose rows pass the drafter's `max_ctx` is refused: the drafter's positions are its ceiling and
/// the adapter never runs a verify segment past them (the scheduler plans one-row decodes there instead).
#[test]
fn a_verify_segment_past_the_drafter_positions_is_refused() {
    use ink_rt_api::{
        AcceptBufs, DRAFTS, DevBuf, DevSeg, DraftConfig, Drafter, HeadPrecision, KvPrecision, VerifyWidth,
    };
    /// A minimal stand-in drafter: nothing is ever drafted here, so the refusal must happen before any of it.
    #[derive(Debug)]
    struct StubDrafter {
        drafts: DevBuf,
    }
    impl Drafter for StubDrafter {
        unsafe fn commit_rows(
            &mut self,
            _feats: DevBuf,
            _pos: DevBuf,
            _sess: DevBuf,
            _n: usize,
        ) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn frnn(&mut self, _feats: DevBuf) -> Result<(), RuntimeError> {
            Ok(())
        }
        unsafe fn set_state(&mut self, _anchor: DevBuf, _pos: DevBuf) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn draft(&mut self) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn draft_sessions(&mut self, _sessions: &[usize]) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn drafts(&self) -> DevBuf {
            self.drafts
        }
    }

    /// A model-free device: allocations hand out made-up addresses; nothing is ever read.
    struct StubEngine {
        lengths: Vec<usize>,
        pages: Vec<usize>,
        free_pages: usize,
        next: u64,
        /// Slots and row counts of the last forward call.
        last: Vec<(usize, usize)>,
    }
    impl StubEngine {
        fn new(slots: usize) -> Self {
            Self {
                lengths: vec![0; slots],
                pages: vec![0; slots],
                free_pages: 16,
                next: 0x8000,
                last: Vec::new(),
            }
        }
    }
    impl Runtime for StubEngine {
        fn identity(&self) -> Source {
            Source::this_build()
        }
        fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
            self.lengths[slot] = 0;
            self.pages[slot] = 0;
            Ok(())
        }
        fn length(&self, slot: usize) -> Result<usize, RuntimeError> {
            self.lengths
                .get(slot)
                .copied()
                .ok_or_else(|| RuntimeError::request("no slot"))
        }
        fn free_pages(&self) -> Result<usize, RuntimeError> {
            Ok(self.free_pages)
        }
        fn forward(&mut self, segs: &[SegIn<'_>]) -> Result<usize, RuntimeError> {
            for s in segs {
                let need = (self.lengths[s.slot] + s.ids.len()).div_ceil(1024);
                while self.pages[s.slot] < need {
                    if self.free_pages == 0 {
                        return Err(RuntimeError::request("page pool exhausted"));
                    }
                    self.free_pages -= 1;
                    self.pages[s.slot] += 1;
                }
            }
            self.last = segs.iter().map(|s| (s.slot, s.ids.len())).collect();
            Ok(segs.iter().map(|s| if s.logits == 1 { 1 } else { 0 }).sum::<usize>())
        }
        fn commit(&mut self, kept: &[u32]) -> Result<(), RuntimeError> {
            for (&(slot, m), &k) in self.last.iter().zip(kept) {
                assert!(k as usize <= m);
                self.lengths[slot] += k as usize;
            }
            Ok(())
        }
        fn logits_host(&self, _rows: usize, _out: &mut Vec<f32>) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn argmax_host(&self, rows: usize, out: &mut Vec<i32>) -> Result<(), RuntimeError> {
            out.extend(std::iter::repeat_n(0, rows));
            Ok(())
        }
        fn set_graphs(&mut self, _: Graphs) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn set_glue(&mut self, _: Glue) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn set_tap(&mut self, _: Option<TapFn>) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn stats(&self) -> Result<RuntimeStats, RuntimeError> {
            Ok(RuntimeStats::default())
        }
        fn marks(&mut self) -> Result<Vec<(String, f32)>, RuntimeError> {
            Ok(Vec::new())
        }
        fn dump(&mut self, _: Dump, _: &std::path::Path) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn spec(&mut self) -> Option<&mut dyn SpecRuntime> {
            Some(self)
        }
    }
    impl SpecRuntime for StubEngine {
        fn alloc(&mut self, bytes: usize) -> Result<DevBuf, RuntimeError> {
            self.next += bytes.max(4) as u64 + 256;
            Ok(DevBuf::new(self.next, bytes))
        }
        fn upload(&mut self, _dst: DevBuf, _src: &[i32]) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn download(&mut self, _src: DevBuf, dst: &mut [i32]) -> Result<(), RuntimeError> {
            dst.fill(0);
            Ok(())
        }
        unsafe fn forward_dev(&mut self, _segs: &[DevSeg]) -> Result<usize, RuntimeError> {
            Ok(0)
        }
        fn build_verify_ids(
            &mut self,
            _anchor: DevBuf,
            _drafts: DevBuf,
            _vids: DevBuf,
            _n: usize,
            _k: usize,
        ) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn spec_accept(&mut self, _b: &AcceptBufs, _k: usize, _res: &mut Vec<i32>) -> Result<(), RuntimeError> {
            Ok(())
        }
        unsafe fn gather_feats(&mut self, _rows: DevBuf, _n: usize, _dst: DevBuf) -> Result<(), RuntimeError> {
            Ok(())
        }
        fn create_drafter(&mut self, _config: &DraftConfig) -> Result<Box<dyn Drafter>, RuntimeError> {
            Ok(Box::new(StubDrafter {
                drafts: DevBuf::new(0x4000, DRAFTS * 4),
            }))
        }
    }

    const CTX: u32 = 2048;
    let rt = StubEngine::new(2);
    let config = config(2);
    let draft = DraftConfig {
        model_dir: std::path::PathBuf::from("/model"),
        fold_bin: std::path::PathBuf::from("/fold.bin"),
        dflash2_dir: None,
        drafter_arch: ink_rt_api::DrafterArch::Auto,
        sessions: 2,
        max_ctx: CTX,
        head: HeadPrecision::Int8,
        global_kv: KvPrecision::Bf16,
        verify: VerifyWidth::Full,
        lookup: 0,
        lookup_min: 8,
        spec_tree: false,
        spec_tree_temp_x1000: 1800,
    };
    let mut a = RuntimeAdapter::with_drafter(Box::new(rt), &config, &draft, None).expect("drafter");
    // fill slot 0 with rows below the drafter's positions
    let fill = plan(
        vec![seg(1, 0, SegKind::Prefill, 0, vec![0; 2044], false, true)],
        vec![1],
    );
    a.step(&fill).expect("fill");
    // a verify segment whose rows pass the positions: the drafter's ceiling, refused
    let pos0 = CTX - 4;
    let mut verify = seg(1, 0, SegKind::Decode, pos0, vec![7], true, false);
    verify.width = 8;
    verify.pages = (0..(pos0 as usize + 8).div_ceil(1024)).map(|p| p as u32).collect();
    let e = a.step(&plan(vec![verify], vec![])).expect_err("refused");
    assert!(e.to_string().contains("the rows pass the drafter's positions"), "{e}");
}

// ---------------------------------------------------------------------------
// exact retry: serve an identical re-sent prompt from the parked slot's saved row
// ---------------------------------------------------------------------------

struct RetryRig {
    a: RuntimeAdapter,
    s: ink_sched::Scheduler,
    log: Rc<RefCell<Log>>,
    now: f64,
}

/// Scheduler + adapter pair for the exact-retry tests: slot checkpoints, the saved-token-row path on.
fn retry_rig(slots: u32, exact_retry: bool) -> RetryRig {
    let log = Rc::new(RefCell::new(Log::default()));
    let rt = FakeEngine::new(slots as usize, Rc::clone(&log)).with_checkpoints();
    let a = RuntimeAdapter::new(Box::new(rt), &config(slots));
    assert!(a.caps().slot_rollback);
    assert_eq!(a.caps().exact_retry, exact_retry, "cap follows the runtime's support");
    let caps = a.caps();
    let mut cfg = Config {
        slots: caps.max_slots,
        max_running: 2,
        pool_tokens: u64::from(caps.kv_pages.expect("own pages")) * 1024,
        session_cap_tokens: 16 * 1024,
        spec_k: 0,
        prefix_reuse: ink_sched::PrefixReuse::SlotRollback,
        trim_parked_pages: false,
        exact_retry,
        ..Config::default()
    };
    cfg.max_chunk = 2048;
    let s = ink_sched::Scheduler::new(cfg).expect("config");
    RetryRig { a, s, log, now: 0.0 }
}

fn greedy_request(id: u64, prompt: Vec<i32>, max_new: u32) -> GenRequest {
    GenRequest {
        id,
        prompt,
        max_new_tokens: max_new,
        sampling: SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        ..GenRequest::default()
    }
}

/// Drives one sequence to its finish event; returns its tokens and the first event's cached count.
fn run_to_done(rig: &mut RetryRig, id: u64) -> (Vec<i32>, Option<u32>) {
    let mut toks = Vec::new();
    let mut cached = None;
    loop {
        let p = rig.s.plan(rig.now);
        if p.is_empty() {
            rig.now += 10.0;
            continue;
        }
        let r = rig.a.step(&p).expect("step");
        let events = rig.s.commit(&p, &r, rig.now);
        let mut finished = false;
        for e in events {
            if e.seq != id {
                continue;
            }
            if cached.is_none() {
                cached = e.num_cached_tokens;
            }
            toks.extend(e.tokens.iter().copied());
            finished |= e.finish.is_some();
        }
        rig.now += 10.0;
        if finished {
            return (toks, cached);
        }
    }
}

/// The same request driven cold (fresh rig, fresh scheduler): no reuse, no parked sequence.
fn cold_run(r: &GenRequest) -> Vec<i32> {
    let mut rig = retry_rig(2, true);
    rig.s.add(r.clone(), 0.0).expect("add");
    let (toks, _) = run_to_done(&mut rig, r.id);
    toks
}

#[test]
fn an_exact_retry_reuses_the_whole_prompt_and_matches_a_cold_run() {
    let prompt: Vec<i32> = (0..3000).map(|i| (i * 7) % 900 + 1).collect();
    let mut rig = retry_rig(2, true);
    rig.s.add(greedy_request(1, prompt.clone(), 5), 0.0).expect("add");
    let (_, _) = run_to_done(&mut rig, 1);
    rig.s.add(greedy_request(2, prompt.clone(), 5), rig.now).expect("add");
    let (toks, cached) = run_to_done(&mut rig, 2);
    let want = cold_run(&greedy_request(2, prompt.clone(), 5));
    assert_eq!(toks, want, "the retry's tokens equal a cold run of the same request");
    assert_eq!(cached, Some(3000), "the whole prompt (P) is cached, not P - 1");
}

#[test]
fn an_exact_retry_after_a_follow_up_turn() {
    let prompt: Vec<i32> = (0..3000).map(|i| (i * 13) % 900 + 1).collect();
    let mut rig = retry_rig(2, true);
    rig.s.add(greedy_request(1, prompt.clone(), 3), 0.0).expect("add");
    let (_, _) = run_to_done(&mut rig, 1);
    // the first retry: runs to its budget and parks again
    rig.s.add(greedy_request(2, prompt.clone(), 5), rig.now).expect("add");
    let (first, cached) = run_to_done(&mut rig, 2);
    assert_eq!(cached, Some(3000));
    // a second retry of the same prompt, after the first retry parked
    rig.s.add(greedy_request(3, prompt.clone(), 5), rig.now).expect("add");
    let (toks, cached) = run_to_done(&mut rig, 3);
    let want = cold_run(&greedy_request(3, prompt.clone(), 5));
    assert_eq!(toks, want, "the second retry's tokens equal a cold run");
    assert_eq!(cached, Some(3000), "the whole prompt (P) is cached");
    let want2 = cold_run(&greedy_request(2, prompt.clone(), 5));
    assert_eq!(first, want2, "the first retry matches a cold run of the same request");
}

#[test]
fn a_retry_samples_with_its_own_parameters_and_masks() {
    let prompt: Vec<i32> = (0..2000).map(|i| (i * 17) % 900 + 1).collect();
    // (a) different temperature and seed
    let sampled = GenRequest {
        id: 2,
        prompt: prompt.clone(),
        max_new_tokens: 4,
        sampling: SamplingParams {
            temperature: 1.0,
            seed: Some(7),
            ..SamplingParams::default()
        },
        ..GenRequest::default()
    };
    let mut rig = retry_rig(2, true);
    rig.s.add(greedy_request(1, prompt.clone(), 4), 0.0).expect("add");
    let _ = run_to_done(&mut rig, 1);
    rig.s.add(sampled.clone(), rig.now).expect("add");
    let (toks, cached) = run_to_done(&mut rig, 2);
    assert_eq!(
        toks,
        cold_run(&sampled),
        "retry with temperature and seed samples with ITS parameters"
    );
    assert_eq!(cached, Some(2000));
    // (b) its own min-tokens mask, applied to the saved row before the draw
    let next = next_of(*prompt.last().expect("prompt"));
    let masked = GenRequest {
        id: 2,
        prompt: prompt.clone(),
        max_new_tokens: 4,
        sampling: SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        stop_token_ids: vec![next],
        min_new_tokens: 2,
        min_tokens_masked: vec![next],
        ..GenRequest::default()
    };
    let mut rig = retry_rig(2, true);
    rig.s.add(greedy_request(1, prompt.clone(), 4), 0.0).expect("add");
    let _ = run_to_done(&mut rig, 1);
    rig.s.add(masked.clone(), rig.now).expect("add");
    let (toks, _) = run_to_done(&mut rig, 2);
    assert_eq!(toks, cold_run(&masked), "the retry's mask is applied to its own row");
    assert_ne!(toks[0], next, "the stop id is masked before the draw");
}

#[test]
fn a_strict_prefix_shorter_than_the_checkpoint_does_not_use_the_saved_row() {
    let prompt: Vec<i32> = (0..3000).map(|i| (i * 11) % 900 + 1).collect();
    let mut rig = retry_rig(2, true);
    rig.s.add(greedy_request(1, prompt.clone(), 1), 0.0).expect("add");
    let _ = run_to_done(&mut rig, 1);
    let prefix = prompt[..2500].to_vec();
    rig.s.add(greedy_request(2, prefix.clone(), 3), rig.now).expect("add");
    let p = rig.s.plan(rig.now);
    assert!(
        p.segs.iter().all(|g| g.kind != SegKind::Reuse),
        "no retry for a strict prefix shorter than the checkpoint: {p:?}"
    );
    let (toks, cached) = run_to_done(&mut rig, 2);
    assert_eq!(cached, Some(0), "a strict prefix gets no cached tokens");
    assert_eq!(toks, cold_run(&greedy_request(2, prefix.clone(), 3)));
    assert!(
        rig.log.borrow().uses.is_empty(),
        "the saved row is not used: {:?}",
        rig.log.borrow().uses
    );
}

// ------------------------------------------------------------------
// normal path: the same calls as master for a cold request and a follow-up
// ------------------------------------------------------------------

fn drive_normal(exact_retry: bool, follow_up: bool) -> Log {
    let log = Rc::new(RefCell::new(Log::default()));
    let rt = FakeEngine::new(1, Rc::clone(&log)).with_checkpoints();
    let mut a = RuntimeAdapter::new(Box::new(rt), &config(1));
    let caps = a.caps();
    let mut cfg = Config {
        slots: caps.max_slots,
        max_running: 1,
        pool_tokens: u64::from(caps.kv_pages.expect("own pages")) * 1024,
        session_cap_tokens: 16 * 1024,
        spec_k: 0,
        prefix_reuse: ink_sched::PrefixReuse::SlotRollback,
        trim_parked_pages: false,
        exact_retry,
        ..Config::default()
    };
    cfg.max_chunk = 2048;
    let mut s = ink_sched::Scheduler::new(cfg).expect("config");
    let mut now = 0.0;
    let prompt: Vec<i32> = (0..3000).map(|i| (i * 5) % 900 + 1).collect();
    s.add(greedy_request(1, prompt.clone(), 2), 0.0).expect("add");
    loop {
        let p = s.plan(now);
        if p.is_empty() {
            now += 10.0;
            continue;
        }
        let r = a.step(&p).expect("step");
        let events = s.commit(&p, &r, now);
        now += 10.0;
        if events.iter().any(|e| e.seq == 1 && e.finish.is_some()) {
            break;
        }
    }
    if follow_up {
        let mut suffix = prompt.clone();
        suffix.extend([41, 42, 43]);
        s.add(greedy_request(2, suffix, 1), now).expect("add");
        loop {
            let p = s.plan(now);
            if p.is_empty() {
                now += 10.0;
                continue;
            }
            let r = a.step(&p).expect("step");
            let events = s.commit(&p, &r, now);
            now += 10.0;
            if events.iter().any(|e| e.seq == 2 && e.finish.is_some()) {
                break;
            }
        }
    }
    let _ = a;
    log.borrow().clone()
}

type CallPins = (
    Vec<Vec<(usize, Vec<i32>, usize)>>,
    Vec<Vec<u32>>,
    usize,
    usize,
    Vec<(usize, usize)>,
    Vec<usize>,
);

fn log_pins(log: &Log) -> CallPins {
    (
        log.forwards.clone(),
        log.commits.clone(),
        log.argmax_reads,
        log.sample_reads,
        log.checkpoints.clone(),
        log.uses.clone(),
    )
}

#[test]
fn the_normal_path_issues_the_same_calls_as_master_for_a_cold_request() {
    let off = drive_normal(false, false);
    let on = drive_normal(true, false);
    assert_eq!(
        log_pins(&off),
        log_pins(&on),
        "cold request: forwards, commits, argmax, sample, checkpoints identical"
    );
    assert!(
        on.uses.is_empty(),
        "the normal path never uses the saved row: {:?}",
        on.uses
    );
    assert_eq!(on.saves.len(), on.checkpoints.len(), "the saves follow the checkpoints");
}

#[test]
fn the_normal_path_issues_the_same_calls_as_master_for_a_longer_follow_up() {
    let off = drive_normal(false, true);
    let on = drive_normal(true, true);
    assert_eq!(
        log_pins(&off),
        log_pins(&on),
        "follow-up: forwards, commits, argmax, sample, checkpoints identical"
    );
    assert!(
        on.uses.is_empty(),
        "the normal path never uses the saved row: {:?}",
        on.uses
    );
    assert_eq!(
        on.rollbacks,
        vec![(0, 3000)],
        "the follow-up rolls back to the prompt end"
    );
    assert_eq!(on.saves.len(), on.checkpoints.len());
}
