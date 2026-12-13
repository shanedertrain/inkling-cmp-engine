//! [`RuntimeAdapter::with_drafter`] over a model-free runtime with device-side speculation: the scheduler's verify
//! widths, the speculative round, the drafter's commits outside rounds, and greedy output equal to plain decoding.
//!
//! The fake model: the target's argmax after input token `x` is `(x + 1) % 1000`. The fake drafter drafts that chain
//! from its anchor but gets draft `anchor % 7` wrong, so rounds accept 0 to 7 drafts. It checks what the real drafter
//! needs (`engine/kernels/drafter/README.md`): every position below a session's `P` committed with the target's row
//! of that position, `f_rnn` from the row at `P - 1`, block writes at `P .. P + 8` inside its positions; a violation
//! is logged and fails the test.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use ink_backend::{GenRequest, SamplingParams};
use ink_record::Source;
use ink_rt_api::{
    AcceptBufs, DRAFTS, DevBuf, DevSeg, DeviceSampling, DraftConfig, Drafter, Dump, EngineConfig, FEAT_ROW_BYTES, Glue,
    Graphs, HeadPrecision, KvPrecision, LOGIT_ROW, Runtime, RuntimeError, RuntimeStats, SegIn, SlotCheckpoints,
    SpecRuntime, TapFn, VerifyWidth,
};
use ink_runtime::RuntimeAdapter;
use ink_sched::{Config, Drafting, ModelRuntime, PrefixReuse, Scheduler, SegKind};

/// i32 words of one feature row; the fake uses the first three: slot, position, input token.
const FEAT_WORDS: usize = FEAT_ROW_BYTES / 4;

fn next_of(x: i32) -> i32 {
    (x + 1) % 1000
}

fn err(m: impl Into<String>) -> RuntimeError {
    RuntimeError::request(m)
}

/// Device memory: allocations of i32 words at made-up addresses.
#[derive(Default)]
struct Dev {
    allocs: Vec<(u64, Vec<i32>)>,
    next: u64,
}

impl Dev {
    fn alloc(&mut self, bytes: usize) -> DevBuf {
        let base = 0x1000 + self.next;
        self.next += (bytes as u64).div_ceil(256) * 256 + 256;
        self.allocs.push((base, vec![0; bytes.div_ceil(4)]));
        DevBuf::new(base, bytes)
    }

    fn words(&mut self, b: DevBuf) -> Result<&mut [i32], RuntimeError> {
        let (base, mem) = self
            .allocs
            .iter_mut()
            .find(|(base, mem)| b.addr() >= *base && b.addr() + b.bytes() as u64 <= *base + 4 * mem.len() as u64)
            .ok_or_else(|| err(format!("{b:?} is not device memory")))?;
        let at = usize::try_from(b.addr() - *base).expect("offset") / 4;
        Ok(&mut mem[at..at + b.bytes() / 4])
    }
}

/// What the fake drafter saw.
#[derive(Debug, Default)]
struct DraftLog {
    violations: Vec<String>,
    /// Per session: whether it was drafted by the last `draft_sessions` with a sound state (false for the others).
    sound: Vec<bool>,
    drafts: usize,
    rows_committed: usize,
    /// Every position committed to the drafter, in call order.
    positions: Vec<usize>,
}

struct FakeDrafter {
    dev: Rc<RefCell<Dev>>,
    log: Rc<RefCell<DraftLog>>,
    ctx: usize,
    drafts: DevBuf,
    /// Per session: committed input token per position (`None`: overwritten by a draft block).
    kv: Vec<BTreeMap<usize, Option<i32>>>,
    anchor: Vec<i32>,
    pos: Vec<usize>,
    /// Per session: (position, token) of the feature row `f_rnn` came from.
    frnn: Vec<(i32, i32)>,
    perfect: bool,
}

impl std::fmt::Debug for FakeDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FakeDrafter")
    }
}

impl Drafter for FakeDrafter {
    unsafe fn commit_rows(&mut self, feats: DevBuf, pos: DevBuf, sess: DevBuf, n: usize) -> Result<(), RuntimeError> {
        let mut dev = self.dev.borrow_mut();
        let p = dev.words(pos)?[..n].to_vec();
        let s = dev.words(sess)?[..n].to_vec();
        let f = dev.words(feats)?[..n * FEAT_WORDS].to_vec();
        let mut log = self.log.borrow_mut();
        for i in 0..n {
            let row = &f[i * FEAT_WORDS..i * FEAT_WORDS + 3];
            let (q, at) = (
                usize::try_from(s[i]).expect("session"),
                usize::try_from(p[i]).expect("pos"),
            );
            if row[0] != s[i] || row[1] != p[i] || at >= self.ctx {
                log.violations.push(format!(
                    "commit row {i}: features {row:?} for session {} position {}",
                    s[i], p[i]
                ));
            }
            log.positions.push(at);
            self.kv[q].insert(at, Some(row[2]));
        }
        log.rows_committed += n;
        Ok(())
    }

    fn frnn(&mut self, feats: DevBuf) -> Result<(), RuntimeError> {
        let mut dev = self.dev.borrow_mut();
        let f = dev.words(feats)?;
        for q in 0..self.kv.len() {
            self.frnn[q] = (f[q * FEAT_WORDS + 1], f[q * FEAT_WORDS + 2]);
        }
        Ok(())
    }

    unsafe fn set_state(&mut self, anchor: DevBuf, pos: DevBuf) -> Result<(), RuntimeError> {
        let mut dev = self.dev.borrow_mut();
        self.anchor = dev.words(anchor)?[..self.kv.len()].to_vec();
        self.pos = dev.words(pos)?[..self.kv.len()]
            .iter()
            .map(|&p| usize::try_from(p).expect("position"))
            .collect();
        Ok(())
    }

    fn draft(&mut self) -> Result<(), RuntimeError> {
        let all: Vec<usize> = (0..self.kv.len()).collect();
        self.draft_sessions(&all)
    }

    fn draft_sessions(&mut self, sessions: &[usize]) -> Result<(), RuntimeError> {
        let mut log = self.log.borrow_mut();
        log.drafts += 1;
        // the other sessions' drafts stay; a session not drafted in this call is not sound for its verify rows
        let mut out = self.dev.borrow_mut().words(self.drafts)?.to_vec();
        log.sound.iter_mut().for_each(|x| *x = false);
        for &q in sessions {
            let p = self.pos[q];
            // sound: every position below P committed, f_rnn from the row at P - 1
            let sound = p > 0
                && (0..p).all(|i| matches!(self.kv[q].get(&i), Some(Some(_))))
                && self.frnn[q]
                    == (
                        i32::try_from(p - 1).expect("pos"),
                        self.kv[q][&(p - 1)].expect("committed"),
                    );
            log.sound[q] = sound;
            if p + DRAFTS + 1 > self.ctx {
                log.violations
                    .push(format!("session {q}: draft block at {p} past {} positions", self.ctx));
            }
            for i in p..p + DRAFTS + 1 {
                self.kv[q].insert(i, None); // the block's own K/V
            }
            let mut t = self.anchor[q];
            let wrong = usize::try_from(self.anchor[q].rem_euclid(7)).expect("small");
            for j in 0..DRAFTS {
                t = next_of(t);
                out[q * DRAFTS + j] = if !self.perfect && j == wrong {
                    (t + 500) % 1000
                } else {
                    t
                };
            }
        }
        drop(log);
        self.dev.borrow_mut().words(self.drafts)?.copy_from_slice(&out);
        Ok(())
    }

    fn drafts(&self) -> DevBuf {
        self.drafts
    }
}

/// One row of the last forward call: slot, position, input token.
type Row = (i32, i32, i32);

/// What the engine saw.
#[derive(Debug, Default)]
struct EngineLog {
    /// Rows per forward call and whether its ids came from the device.
    calls: Vec<(usize, bool)>,
    rounds: usize,
    /// `mask_allowed` calls during the round: (absolute row, allowed words), in call order.
    masks: Vec<(usize, Vec<u32>)>,
    /// Every row of the last forward call.
    rows: Vec<Row>,
    /// Slots of the rows of every device-ids call in order.
    dev_slots: Vec<Vec<i32>>,
}

struct FakeSpecEngine {
    dev: Rc<RefCell<Dev>>,
    draft_log: Rc<RefCell<DraftLog>>,
    log: Rc<RefCell<EngineLog>>,
    lengths: Vec<usize>,
    pages: Vec<usize>,
    free_pages: usize,
    /// Last call: per segment (slot, first row, rows, logit rows), and every row.
    segs: Vec<(usize, usize, usize, usize)>,
    rows: Vec<Row>,
    has_drafter: bool,
    perfect_drafter: bool,
    /// Per slot the checkpoint position, when the engine has slot checkpoints.
    ckpt: Option<Vec<Option<usize>>>,
    /// Per slot the saved token row (the checkpoint's last prompt row).
    saved: Vec<Option<(i32, i32, i32)>>,
}

impl FakeSpecEngine {
    fn new(slots: usize, pages: usize, draft_log: Rc<RefCell<DraftLog>>, log: Rc<RefCell<EngineLog>>) -> Self {
        Self {
            dev: Rc::default(),
            draft_log,
            log,
            lengths: vec![0; slots],
            pages: vec![0; slots],
            free_pages: pages,
            segs: Vec::new(),
            rows: Vec::new(),
            has_drafter: false,
            perfect_drafter: false,
            ckpt: None,
            saved: vec![None; slots],
        }
    }

    fn with_checkpoints(mut self) -> Self {
        self.ckpt = Some(vec![None; self.lengths.len()]);
        self
    }

    fn run(&mut self, segs: &[(usize, Vec<i32>, usize)], dev_ids: bool) -> Result<usize, RuntimeError> {
        self.segs.clear();
        self.rows.clear();
        for (slot, ids, logits) in segs {
            let len = self.lengths[*slot];
            let need = (len + ids.len()).div_ceil(1024);
            while self.pages[*slot] < need {
                if self.free_pages == 0 {
                    return Err(err("KV page pool exhausted"));
                }
                self.free_pages -= 1;
                self.pages[*slot] += 1;
            }
            self.segs.push((*slot, self.rows.len(), ids.len(), *logits));
            for (j, &t) in ids.iter().enumerate() {
                self.rows.push((
                    i32::try_from(*slot).expect("slot"),
                    i32::try_from(len + j).expect("pos"),
                    t,
                ));
            }
        }
        self.log.borrow_mut().calls.push((self.rows.len(), dev_ids));
        if dev_ids {
            self.log
                .borrow_mut()
                .dev_slots
                .push(self.rows.iter().map(|r| r.0).collect());
        }
        self.log.borrow_mut().rows = self.rows.clone();
        Ok(segs.iter().map(|s| s.2).sum())
    }

    /// Argmax of every logit row of the last call, in order.
    fn amax(&self) -> Vec<i32> {
        self.segs
            .iter()
            .flat_map(|&(_, r0, m, l)| (r0 + m - l..r0 + m).map(|r| next_of(self.rows[r].2)))
            .collect()
    }

    fn feat_rows(&self, rows: &[i32], dst: &mut [i32]) {
        for (i, &r) in rows.iter().enumerate() {
            let (s, p, t) = self.rows[usize::try_from(r).expect("row")];
            dst[i * FEAT_WORDS..i * FEAT_WORDS + 3].copy_from_slice(&[s, p, t]);
        }
    }
}

impl Runtime for FakeSpecEngine {
    fn identity(&self) -> Source {
        Source::this_build()
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.lengths[slot] = 0;
        self.free_pages += std::mem::take(&mut self.pages[slot]);
        if let Some(c) = &mut self.ckpt {
            c[slot] = None;
        }
        self.saved[slot] = None;
        Ok(())
    }
    fn length(&self, slot: usize) -> Result<usize, RuntimeError> {
        self.lengths.get(slot).copied().ok_or_else(|| err("no slot"))
    }
    fn free_pages(&self) -> Result<usize, RuntimeError> {
        Ok(self.free_pages)
    }
    fn forward(&mut self, segs: &[SegIn<'_>]) -> Result<usize, RuntimeError> {
        let segs: Vec<_> = segs.iter().map(|s| (s.slot, s.ids.to_vec(), s.logits)).collect();
        self.run(&segs, false)
    }
    fn commit(&mut self, kept: &[u32]) -> Result<(), RuntimeError> {
        if kept.len() != self.segs.len() {
            return Err(err("commit counts"));
        }
        for (&(slot, _, m, _), &k) in self.segs.iter().zip(kept) {
            assert!(k as usize <= m);
            self.lengths[slot] += k as usize;
        }
        Ok(())
    }
    fn logits_host(&self, rows: usize, out: &mut Vec<f32>) -> Result<(), RuntimeError> {
        out.clear();
        out.resize(rows * LOGIT_ROW, -10.0);
        for (r, t) in self.amax().into_iter().take(rows).enumerate() {
            out[r * LOGIT_ROW + usize::try_from(t).expect("id")] = 5.0;
        }
        Ok(())
    }
    fn argmax_host(&self, rows: usize, out: &mut Vec<i32>) -> Result<(), RuntimeError> {
        *out = self.amax().into_iter().take(rows).collect();
        Ok(())
    }
    fn samples_on_device(&self) -> bool {
        true
    }
    /// The fake model's next token for every row (the sampled rows' token does not matter here: this runtime does not
    /// accept sampled verify rows, so sampled requests decode one row per step).
    fn sample_host(&mut self, _: &[DeviceSampling], rows: usize, out: &mut Vec<i32>) -> Result<(), RuntimeError> {
        self.argmax_host(rows, out)
    }
    fn mask_allowed(&mut self, row: usize, allowed: &[u32]) -> Result<(), RuntimeError> {
        if row >= self.rows.len() {
            return Err(err(format!("mask row {row} past the call")));
        }
        self.log.borrow_mut().masks.push((row, allowed.to_vec()));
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
        Some(self)
    }
    fn checkpoints(&mut self) -> Option<&mut dyn SlotCheckpoints> {
        if self.ckpt.is_some() { Some(self) } else { None }
    }
}

impl SlotCheckpoints for FakeSpecEngine {
    fn checkpoint(&mut self, slot: usize) -> Result<(), RuntimeError> {
        let len = self.lengths[slot];
        assert!(len > 0, "checkpoint of an empty slot");
        self.ckpt.as_mut().expect("checkpoints")[slot] = Some(len);
        self.saved[slot] = None;
        Ok(())
    }
    fn checkpoint_pos(&self, slot: usize) -> Option<usize> {
        self.ckpt.as_ref().and_then(|c| c[slot])
    }
    fn saved_row_supported(&self) -> bool {
        true
    }
    fn save_token_row(&mut self, slot: usize, row: usize) -> Result<(), RuntimeError> {
        let mut k = 0;
        let mut real = None;
        for &(_, r0, m, l) in &self.segs {
            for j in 0..l {
                if k == row {
                    real = Some(r0 + m - l + j);
                }
                k += 1;
            }
        }
        let Some(real) = real else {
            return Err(err(format!("row {row} outside the last call")));
        };
        let &(s, p, t) = &self.rows[real];
        self.saved[slot] = Some((s, p, t));
        Ok(())
    }
    fn use_saved_row(&mut self, slot: usize) -> Result<(), RuntimeError> {
        let Some((s, p, t)) = self.saved[slot] else {
            return Err(err(format!("slot {slot} has no saved row")));
        };
        self.rows = vec![(s, p, t)];
        self.segs = vec![(slot, 0, 1, 1)];
        Ok(())
    }
    fn rollback(&mut self, slot: usize, pos: usize) -> Result<(), RuntimeError> {
        if self.checkpoint_pos(slot) != Some(pos) || pos > self.lengths[slot] {
            return Err(err(format!("slot {slot}: no checkpoint at {pos}")));
        }
        self.lengths[slot] = pos;
        let keep = pos.div_ceil(1024).min(self.pages[slot]);
        self.free_pages += self.pages[slot] - keep;
        self.pages[slot] = keep;
        Ok(())
    }
}

impl SpecRuntime for FakeSpecEngine {
    fn alloc(&mut self, bytes: usize) -> Result<DevBuf, RuntimeError> {
        Ok(self.dev.borrow_mut().alloc(bytes))
    }
    fn upload(&mut self, dst: DevBuf, src: &[i32]) -> Result<(), RuntimeError> {
        self.dev.borrow_mut().words(dst)?[..src.len()].copy_from_slice(src);
        Ok(())
    }
    fn download(&mut self, src: DevBuf, dst: &mut [i32]) -> Result<(), RuntimeError> {
        dst.copy_from_slice(&self.dev.borrow_mut().words(src)?[..dst.len()]);
        Ok(())
    }
    unsafe fn forward_dev(&mut self, segs: &[DevSeg]) -> Result<usize, RuntimeError> {
        let segs = segs
            .iter()
            .map(|s| Ok((s.slot, self.dev.borrow_mut().words(s.ids)?[..s.rows].to_vec(), s.logits)))
            .collect::<Result<Vec<_>, RuntimeError>>()?;
        self.run(&segs, true)
    }
    fn build_verify_ids(
        &mut self,
        anchor: DevBuf,
        drafts: DevBuf,
        vids: DevBuf,
        n: usize,
        k: usize,
    ) -> Result<(), RuntimeError> {
        let mut dev = self.dev.borrow_mut();
        let a = dev.words(anchor)?[..n].to_vec();
        let d = dev.words(drafts)?[..n * k].to_vec();
        let v = dev.words(vids)?;
        let stride = k + 1;
        for q in 0..n {
            v[q * stride] = a[q];
            for j in 1..stride {
                v[q * stride + j] = d[q * k + j - 1].max(0);
            }
        }
        Ok(())
    }
    fn spec_accept(&mut self, b: &AcceptBufs, k: usize, res: &mut Vec<i32>) -> Result<(), RuntimeError> {
        if self.segs.iter().any(|&(_, _, m, l)| m == 0 || m > k + 1 || l != m) {
            return Err(err("spec_accept: verify segments with all logits"));
        }
        self.log.borrow_mut().rounds += 1;
        let amax = self.amax();
        let n_slots = self.lengths.len();
        let mut dev = self.dev.borrow_mut();
        let drafts = dev.words(b.drafts)?[..n_slots * k].to_vec();
        let mut anchor = dev.words(b.anchor)?[..n_slots].to_vec();
        let mut pos = dev.words(b.pos)?[..n_slots].to_vec();
        let s_count = self.segs.len();
        let rs = k + 2;
        res.clear();
        res.resize(rs * s_count + 1, 0);
        let mut crow = Vec::new();
        let mut last = Vec::new();
        for (s, &(q, r0, m, _)) in self.segs.iter().enumerate() {
            if !self.draft_log.borrow().sound[q] {
                self.draft_log
                    .borrow_mut()
                    .violations
                    .push(format!("slot {q} verified with unsound drafter state"));
            }
            let lim = m - 1;
            let mut a = 0;
            while a < lim && drafts[q * k + a] >= 0 && amax[r0 + a] == drafts[q * k + a] {
                a += 1;
            }
            res[rs * s] = i32::try_from(a).expect("a");
            for j in 0..a {
                res[rs * s + 1 + j] = drafts[q * k + j];
            }
            res[rs * s + 1 + a] = amax[r0 + a];
            anchor[q] = amax[r0 + a];
            pos[q] = self.rows[r0].1 + i32::try_from(a + 1).expect("a");
            crow.extend((0..=a).map(|j| i32::try_from(r0 + j).expect("row")));
            last.push((q, i32::try_from(r0 + a).expect("row")));
        }
        res[rs * s_count] = i32::try_from(crow.len()).expect("rows");
        dev.words(b.anchor)?[..n_slots].copy_from_slice(&anchor);
        dev.words(b.pos)?[..n_slots].copy_from_slice(&pos);
        let cpos: Vec<i32> = crow
            .iter()
            .map(|&r| self.rows[usize::try_from(r).expect("row")].1)
            .collect();
        let csess: Vec<i32> = crow
            .iter()
            .map(|&r| self.rows[usize::try_from(r).expect("row")].0)
            .collect();
        dev.words(b.crow)?[..crow.len()].copy_from_slice(&crow);
        dev.words(b.cpos)?[..crow.len()].copy_from_slice(&cpos);
        dev.words(b.csess)?[..crow.len()].copy_from_slice(&csess);
        self.feat_rows(&crow, dev.words(b.cfeats)?);
        let lf = dev.words(b.lastfeat)?;
        for (q, r) in last {
            self.feat_rows(&[r], &mut lf[q * FEAT_WORDS..(q + 1) * FEAT_WORDS]);
        }
        dev.words(b.res)?[..res.len()].copy_from_slice(res);
        Ok(())
    }
    unsafe fn gather_feats(&mut self, rows: DevBuf, n: usize, dst: DevBuf) -> Result<(), RuntimeError> {
        let mut dev = self.dev.borrow_mut();
        let r = dev.words(rows)?[..n].to_vec();
        self.feat_rows(&r, dev.words(dst)?);
        Ok(())
    }
    fn create_drafter(&mut self, config: &DraftConfig) -> Result<Box<dyn Drafter>, RuntimeError> {
        if std::mem::replace(&mut self.has_drafter, true) {
            return Err(err("one drafter per engine"));
        }
        let n = config.sessions as usize;
        let drafts = self.dev.borrow_mut().alloc(n * DRAFTS * 4);
        self.draft_log.borrow_mut().sound = vec![false; n];
        Ok(Box::new(FakeDrafter {
            dev: Rc::clone(&self.dev),
            log: Rc::clone(&self.draft_log),
            ctx: config.max_ctx as usize,
            drafts,
            kv: vec![BTreeMap::new(); n],
            anchor: vec![0; n],
            pos: vec![0; n],
            frnn: vec![(-1, -1); n],
            perfect: self.perfect_drafter,
        }))
    }
}

const SLOTS: u32 = 8;
const PAGES: u32 = 64;

fn engine_config() -> EngineConfig {
    EngineConfig {
        max_slots: SLOTS,
        num_pages: PAGES,
        ..EngineConfig::default()
    }
}

fn draft_config(ctx: u32) -> DraftConfig {
    DraftConfig {
        model_dir: PathBuf::from("/model"),
        fold_bin: PathBuf::from("/fold.bin"),
        dflash2_dir: None,
        drafter_arch: ink_rt_api::DrafterArch::Auto,
        sessions: SLOTS,
        max_ctx: ctx,
        head: HeadPrecision::Int8,
        global_kv: KvPrecision::Bf16,
        verify: VerifyWidth::Full,
        lookup: 0,
        lookup_min: 8,
        spec_tree: false,
        spec_tree_temp_x1000: 1800,
    }
}

type Logs = (Rc<RefCell<DraftLog>>, Rc<RefCell<EngineLog>>);

fn spec_adapter(ctx: u32) -> (RuntimeAdapter, Logs) {
    let logs: Logs = (Rc::default(), Rc::default());
    let rt = FakeSpecEngine::new(SLOTS as usize, PAGES as usize, Rc::clone(&logs.0), Rc::clone(&logs.1));
    let a = RuntimeAdapter::with_drafter(Box::new(rt), &engine_config(), &draft_config(ctx), None).expect("drafter");
    (a, logs)
}

#[test]
fn caps_report_a_fixed_greedy_drafter() {
    let (a, _) = spec_adapter(4096);
    assert_eq!(
        a.caps().drafter,
        Drafting::Fixed {
            k: 7,
            ctx: 4096,
            sampled: false
        }
    );
    assert_eq!(a.caps().max_decode_rows, 16);
    let rt = FakeSpecEngine::new(4, 8, Rc::default(), Rc::default());
    let four = EngineConfig {
        max_slots: 4,
        ..engine_config()
    };
    let e = RuntimeAdapter::with_drafter(Box::new(rt), &four, &draft_config(4096), None)
        .expect_err("4 runtime slots, 8 drafter sessions");
    assert!(e.to_string().contains("8 sessions for 4 runtime slots"), "{e}");
}

/// The scheduler configuration `EngineBackend` derives from the adapter's caps.
fn sched_for(a: &RuntimeAdapter) -> Scheduler {
    let c = a.caps();
    let spec_k = match c.drafter {
        Drafting::Fixed { k, .. } => k,
        _ => 0,
    };
    let prefix_reuse = if c.slot_rollback {
        PrefixReuse::SlotRollback
    } else {
        PrefixReuse::ExactResume
    };
    Scheduler::new(Config {
        slots: c.max_slots,
        max_running: 4,
        max_decode_rows: c.max_decode_rows,
        spec_k,
        pool_tokens: u64::from(PAGES) * 1024,
        session_cap_tokens: u64::from(PAGES) * 1024,
        drafting: c.drafter,
        trim_parked_pages: false,
        prefix_reuse,
        exact_retry: c.exact_retry,
        ..Config::default()
    })
    .expect("config")
}

/// Runs `reqs` (each with the step it arrives at) through the scheduler and `a` until every request is done; returns
/// per request id its tokens, cut at its `max_new_tokens` as the front end does.
fn serve(a: &mut RuntimeAdapter, s: &mut Scheduler, reqs: Vec<(u32, GenRequest)>) -> BTreeMap<u64, Vec<i32>> {
    let limits: BTreeMap<u64, usize> = reqs.iter().map(|(_, r)| (r.id, r.max_new_tokens as usize)).collect();
    let mut out: BTreeMap<u64, Vec<i32>> = BTreeMap::new();
    let mut done = 0;
    let mut pending = reqs;
    let mut step = 0_u32;
    while done < limits.len() {
        let (now, later): (Vec<_>, Vec<_>) = pending.into_iter().partition(|(at, _)| *at <= step);
        pending = later;
        for (_, r) in now {
            s.add(r, f64::from(step)).expect("admitted");
        }
        let p = s.plan(f64::from(step));
        if !p.is_empty() {
            let r = a.step(&p).unwrap_or_else(|e| panic!("step {step}: {e}"));
            for e in s.commit(&p, &r, f64::from(step)) {
                out.entry(e.seq).or_default().extend(e.tokens);
                done += usize::from(e.finish.is_some());
            }
            s.check_invariants().expect("invariants");
        }
        step += 1;
        assert!(step < 100_000, "no progress");
    }
    for (id, t) in &mut out {
        t.truncate(limits[id]);
    }
    out
}

fn request(id: u64, prompt: Vec<i32>, max_new_tokens: u32, temperature: f64) -> GenRequest {
    GenRequest {
        id,
        prompt,
        max_new_tokens,
        sampling: SamplingParams {
            temperature,
            seed: Some(1),
            ..SamplingParams::default()
        },
        ..GenRequest::default()
    }
}

fn prompt(id: u64, len: usize) -> Vec<i32> {
    (0..len as u64)
        .map(|i| i32::try_from((i * 31 + id * 7) % 900).expect("id"))
        .collect()
}

/// The target's greedy continuation of `prompt`.
fn chain(prompt: &[i32], n: usize) -> Vec<i32> {
    let mut t = *prompt.last().expect("prompt");
    (0..n)
        .map(|_| {
            t = next_of(t);
            t
        })
        .collect()
}

/// Greedy requests arriving while others decode speculate, and their tokens are the target's greedy chain; a request
/// with temperature decodes one row per step next to them; the drafter's state is sound at every round and its block
/// writes never leave its positions; a second turn resumes the parked session exactly and speculates again.
#[test]
fn speculative_serving_keeps_greedy_output_and_drafter_state() {
    let (mut a, (draft_log, engine_log)) = spec_adapter(16_384);
    let mut s = sched_for(&a);
    let len = |id: u64| 3000 + 700 * usize::try_from(id).expect("id");
    let mut reqs: Vec<(u32, GenRequest)> = (0..4_u64)
        .map(|id| {
            (
                u32::try_from(id).expect("id") * 3,
                request(id, prompt(id, len(id)), 60, 0.0),
            )
        })
        .collect();
    // request 1 stops on a token inside a round: the 38th of its chain (once 5 are out)
    let stop_at = chain(&prompt(1, len(1)), 38)[37];
    reqs[1].1.stop_token_ids = vec![stop_at];
    reqs[1].1.min_new_tokens = 5;
    reqs.push((2, request(9, prompt(9, 1500), 30, 1.0)));
    let out = serve(&mut a, &mut s, reqs);
    for id in [0, 2, 3] {
        assert_eq!(out[&id], chain(&prompt(id, len(id)), 60), "request {id}");
    }
    assert_eq!(out[&1], chain(&prompt(1, len(1)), 38), "stops after its stop token");
    assert_eq!(out[&9].len(), 30);
    let rounds = engine_log.borrow().rounds;
    assert!(rounds > 0 && rounds < 4 * 60, "{rounds} rounds");
    {
        let d = draft_log.borrow();
        assert!(d.violations.is_empty(), "{:?}", d.violations);
        assert!(d.drafts == rounds && d.rows_committed > 4 * 3000, "{d:?}");
    }
    // every call with device ids is a round of 8-row verify segments
    assert!(engine_log.borrow().calls.iter().filter(|c| c.1).all(|c| c.0 % 8 == 0));
    // second turns of requests 0 (ended by its budget) and 1 (by its stop token): prompt, output and a suffix resume
    // each parked session exactly in its slot (the rounds kept no row past the client's output)
    let turn2 = |id: u64| {
        let mut p = prompt(id, len(id));
        p.extend(&out[&id]);
        p.extend([5, 6, 7]);
        p
    };
    let before = engine_log.borrow().rounds;
    let hits = s.counters().prefix_hits;
    let out2 = serve(
        &mut a,
        &mut s,
        vec![(0, request(20, turn2(0), 40, 0.0)), (0, request(21, turn2(1), 40, 0.0))],
    );
    assert_eq!(out2[&20], chain(&turn2(0), 40));
    assert_eq!(out2[&21], chain(&turn2(1), 40));
    let reused = s.counters().prefix_hits - hits;
    let want = turn2(0).len() + turn2(1).len() - 2 * 4;
    assert_eq!(
        reused, want as u64,
        "exact resumes: everything but the suffix and the last output token"
    );
    assert!(engine_log.borrow().rounds > before);
    assert!(
        draft_log.borrow().violations.is_empty(),
        "{:?}",
        draft_log.borrow().violations
    );
}

/// A session decodes speculatively while its rows stay below the drafter's positions, then one row per step; the
/// drafter's block writes stay inside its positions.
#[test]
fn sessions_past_the_drafter_positions_decode_one_row() {
    let (mut a, (draft_log, engine_log)) = spec_adapter(2048);
    let mut s = sched_for(&a);
    let p = prompt(3, 1990);
    let out = serve(&mut a, &mut s, vec![(0, request(3, p.clone(), 120, 0.0))]);
    assert_eq!(out[&3], chain(&p, 120));
    assert!(engine_log.borrow().rounds > 0, "speculated below 2,048 positions");
    let one_row = engine_log.borrow().calls.iter().filter(|c| !c.1 && c.0 == 1).count();
    assert!(one_row > 60, "{one_row} one-row calls past the drafter's positions");
    assert!(
        draft_log.borrow().violations.is_empty(),
        "{:?}",
        draft_log.borrow().violations
    );
}

/// Logprobs or temperature never get verify rows, and a verify segment whose anchor is not the slot's last token is
/// refused.
#[test]
fn verify_rows_only_for_plain_greedy_and_in_step_anchors() {
    let (mut a, (_, engine_log)) = spec_adapter(4096);
    let mut s = sched_for(&a);
    let mut r = request(1, prompt(1, 100), 4, 0.0);
    r.sampling.num_logprobs = Some(2);
    let out = serve(&mut a, &mut s, vec![(0, r), (0, request(2, prompt(2, 100), 4, 0.7))]);
    assert_eq!(out[&1], chain(&prompt(1, 100), 4));
    assert_eq!(out[&2].len(), 4);
    assert_eq!(engine_log.borrow().rounds, 0);
    let mut s2 = sched_for(&a);
    s2.add(request(5, prompt(5, 50), 8, 0.0), 0.0).expect("add");
    let p = s2.plan(0.0);
    let r = a.step(&p).expect("prefill");
    s2.commit(&p, &r, 0.0);
    let mut p = s2.plan(1.0);
    assert_eq!(p.segs[0].width, 8);
    p.segs[0].tokens[0] += 1;
    let e = a.step(&p).expect_err("anchor out of step");
    assert!(e.to_string().contains("out of step"), "{e}");
}

/// Verbatim n-gram lookup extends 8-row verify segments up to 16 rows on matching spans, accepts up to 15 drafts in a
/// single round (including partial lookup acceptance when the copied span diverges), preserves exact greedy output and
/// drafter soundness, and stays coherent across exact-resume second turns.
#[test]
fn lookup_extends_verify_to_sixteen_rows_and_preserves_greedy_output() {
    let logs: Logs = (Rc::default(), Rc::default());
    let mut rt = FakeSpecEngine::new(SLOTS as usize, PAGES as usize, Rc::clone(&logs.0), Rc::clone(&logs.1));
    rt.perfect_drafter = true;
    let dcfg = DraftConfig {
        lookup: 8,
        lookup_min: 8,
        ..draft_config(16_384)
    };
    let mut a = RuntimeAdapter::with_drafter(Box::new(rt), &engine_config(), &dcfg, None).expect("drafter");
    assert_eq!(a.caps().max_decode_rows, 16);
    assert_eq!(
        a.caps().drafter,
        Drafting::Fixed {
            k: 15,
            ctx: 16_384,
            sampled: false
        }
    );
    let mut s = sched_for(&a);
    // Prompt 0 contains a 40-token run matching the true chain 100..140, plus a diverging copy 140..151 then 999,
    // and ends at 100 so lookup fires immediately and yields both full 16-row acceptance and partial acceptance.
    let mut p0: Vec<i32> = (0..100).map(|i| 500 + (i * 17) % 300).collect();
    p0.extend(100..145);
    p0.extend([999, 998, 997, 996, 995, 994, 993, 992]);
    p0.extend([800, 801, 802, 100]);
    let out = serve(&mut a, &mut s, vec![(0, request(1, p0.clone(), 60, 0.0))]);
    assert_eq!(out[&1], chain(&p0, 60));
    let wide_calls = logs.1.borrow().calls.iter().filter(|c| c.1 && c.0 > 8).count();
    assert!(wide_calls >= 2, "expected 16-row lookup verify calls, saw {wide_calls}");
    assert!(
        logs.1.borrow().rounds < 60 / 8,
        "lookup should beat 8 tok/round: {} rounds",
        logs.1.borrow().rounds
    );
    assert!(
        logs.0.borrow().violations.is_empty(),
        "{:?}",
        logs.0.borrow().violations
    );
    // Second turn resumes the parked slot and re-triggers lookup cleanly.
    let mut p2 = p0;
    p2.extend(&out[&1]);
    p2.extend([810, 811, 100]);
    let out2 = serve(&mut a, &mut s, vec![(0, request(2, p2.clone(), 32, 0.0))]);
    assert_eq!(out2[&2], chain(&p2, 32));
    assert!(
        logs.0.borrow().violations.is_empty(),
        "{:?}",
        logs.0.borrow().violations
    );
}

/// A constrained request speculates: its verify rows are masked along the slot's drafts (row 0 with `allowed()`,
/// row `j` with the mask after feeding the drafts before it), the unconstrained segment's rows are untouched, and a
/// draft the constraint refuses ends the masked rows there. The mask depends on how many tokens it was fed, so a
/// wrong row-to-draft alignment fails the test. The constrained segment's result reports its mask computations and
/// microseconds; the unconstrained segment's reports zeros.
#[test]
fn constrained_round_masks_rows_along_the_drafts() {
    use std::sync::{Arc, Mutex};

    use ink_backend::{TokenConstraint, masks_along};

    /// The mask depends on how many tokens it was fed (bit `seen % 32` of word 0) and refuses once the shared feed
    /// budget is out. Clones share the budget and the seen counter.
    #[derive(Clone, Debug)]
    struct Counted {
        seen: Arc<Mutex<usize>>,
        budget: Arc<Mutex<usize>>,
    }
    impl TokenConstraint for Counted {
        fn allowed(&self) -> Option<Arc<[u32]>> {
            let n = *self.seen.lock().expect("lock");
            Some(vec![1u32 << (n % 32)].into())
        }
        fn advance(&mut self, token: u32) -> Result<(), String> {
            let mut budget = self.budget.lock().expect("lock");
            if *budget == 0 {
                return Err(format!("token {token} refused"));
            }
            *budget -= 1;
            *self.seen.lock().expect("lock") += 1;
            Ok(())
        }
        fn boxed_clone(&self) -> Box<dyn TokenConstraint> {
            Box::new(self.clone())
        }
    }

    let (mut a, (_, engine_log)) = spec_adapter(16_384);
    let mut s = sched_for(&a);
    let seen = Arc::new(Mutex::new(0usize));
    // Unlimited while the requests prefills and decodes up to the target round; the target below sets the refusal
    // budget, so the earlier commits feed the constraint without ending the request.
    let budget = Arc::new(Mutex::new(usize::MAX));
    let constrained = GenRequest {
        constraint: Some(Box::new(Counted {
            seen: Arc::clone(&seen),
            budget: Arc::clone(&budget),
        })),
        ..request(1, prompt(1, 200), 60, 0.0)
    };
    let unconstrained = request(2, prompt(2, 200), 60, 0.0);
    s.add(constrained, 0.0).expect("add");
    s.add(unconstrained, 0.0).expect("add");
    let mut step = 0_u32;
    let mut done = false;
    while !done {
        let p = s.plan(f64::from(step));
        assert!(!p.is_empty(), "an empty plan with two live requests");
        let target = p.segs.len() == 2 && p.segs.iter().all(|g| g.kind == SegKind::Decode && g.width == 8);
        if target {
            // the constrained request's segment is first in call order (arrival order, equal widths)
            assert_eq!(p.segs[0].seq, 1);
            assert!(p.segs[0].allowed.is_some());
            assert!(p.segs[1].allowed.is_none());
            // refusal after 3 feeds of the round's drafts; the state at plan time is read from the shared counter
            let k = *seen.lock().expect("lock");
            *budget.lock().expect("lock") = 3;
            engine_log.borrow_mut().masks.clear();
            engine_log.borrow_mut().rows.clear();
            let r = a.step(&p).expect("step");
            let constrained_r = r.iter().find(|r| r.seq == 1).expect("the constrained result");
            let unconstrained_r = r.iter().find(|r| r.seq == 2).expect("the unconstrained result");
            assert!(constrained_r.masks.count >= 1, "{constrained_r:?}");
            assert!(constrained_r.masks.micros > 0, "{constrained_r:?}");
            assert!(constrained_r.masks.max_micros >= constrained_r.masks.micros);
            assert_eq!(unconstrained_r.masks, Default::default());
            let recorded = engine_log.borrow().masks.clone();
            let rows = engine_log.borrow().rows.clone();
            assert_eq!(rows.len(), 16, "two 8-row verify segments");
            // the drafts of the constrained slot, in the order the verify rows use them
            let drafts: Vec<u32> = rows[1..8]
                .iter()
                .map(|&(_, _, t)| u32::try_from(t).expect("id"))
                .collect();
            // the masks along those drafts, from a fresh instance in the plan time state
            let fresh = Counted {
                seen: Arc::new(Mutex::new(k)),
                budget: Arc::new(Mutex::new(3)),
            };
            let expected = masks_along(&fresh, &drafts, std::time::Duration::ZERO);
            // a refused draft ends the masked rows: fewer masks than rows
            assert_eq!(expected.len(), 4, "entries 0..=3, the 4th draft refused");
            assert!(expected.len() < 1 + drafts.len(), "{:?}", expected);
            assert_eq!(recorded.len(), expected.len(), "mask_allowed per masked row");
            for (i, ((row, mask), e)) in recorded.iter().zip(expected.iter()).enumerate() {
                assert_eq!(*row, i, "row {i}, in row order and in the constrained segment's range");
                let e = e.as_ref().expect("a mask");
                assert_eq!(&mask[..], &e[..]);
            }
            assert!(
                recorded.iter().all(|(row, _)| *row < 8),
                "no row of the unconstrained segment was masked"
            );
            done = true;
        } else {
            let results = a.step(&p).expect("step");
            s.commit(&p, &results, f64::from(step));
        }
        step += 1;
        assert!(step < 100, "no progress");
    }
}

/// A non-speculating adapter over the same fake model: the reference stream of a speculating run.
fn plain_adapter() -> (RuntimeAdapter, Logs) {
    let logs: Logs = (Rc::default(), Rc::default());
    let rt = FakeSpecEngine::new(SLOTS as usize, PAGES as usize, Rc::clone(&logs.0), Rc::clone(&logs.1));
    let a = RuntimeAdapter::new(Box::new(rt), &engine_config());
    (a, logs)
}

fn sched_plain(a: &RuntimeAdapter) -> Scheduler {
    let c = a.caps();
    Scheduler::new(Config {
        slots: c.max_slots,
        max_running: 4,
        max_decode_rows: c.max_decode_rows,
        spec_k: 0,
        pool_tokens: u64::from(PAGES) * 1024,
        session_cap_tokens: u64::from(PAGES) * 1024,
        drafting: Drafting::None,
        trim_parked_pages: false,
        prefix_reuse: PrefixReuse::ExactResume,
        ..Config::default()
    })
    .expect("config")
}

/// A session whose rows pass the drafter's `max_ctx` decodes one row per step, the same tokens as a non-speculating
/// run, while the sessions below the positions in the same step still speculate.
#[test]
fn sessions_past_the_drafter_positions_decode_plain_and_speculate_alike() {
    const CTX: u32 = 2048;
    let below = 2040; // rows fit the drafter's positions one round at a time
    let above = 2048 + 64;
    let reqs = || {
        vec![
            (0, request(0, prompt(0, below), 40, 0.0)),
            (0, request(1, prompt(1, above), 40, 0.0)),
        ]
    };
    let (mut a, (draft_log, engine_log)) = spec_adapter(CTX);
    let mut s = sched_for(&a);
    let out = serve(&mut a, &mut s, reqs());
    let (mut b, _) = plain_adapter();
    let mut t = sched_plain(&b);
    let out2 = serve(&mut b, &mut t, reqs());
    assert_eq!(out, out2, "identical output to a non-speculating run");
    assert_eq!(out[&0], chain(&prompt(0, below), 40));
    assert_eq!(out[&1], chain(&prompt(1, above), 40));
    assert!(engine_log.borrow().rounds > 0, "the below-position session speculates");
    // no round ever carries a row of the above-position session (it never gets verify rows)
    let log = engine_log.borrow();
    assert!(
        log.dev_slots
            .iter()
            .all(|cols| cols.len() == 8 && cols.iter().all(|&q| q == cols[0])),
        "every device call is one 8-row verify segment of a single slot: {:?}",
        log.dev_slots
    );
    assert!(log.dev_slots.iter().flatten().all(|&q| q == log.dev_slots[0][0]));
    assert!(
        draft_log.borrow().violations.is_empty(),
        "{:?}",
        draft_log.borrow().violations
    );
}

/// A session at exactly the drafter's `max_ctx` never speculates: one row per step, no drafter state past it.
#[test]
fn session_at_the_drafter_positions_does_not_speculate() {
    const CTX: u32 = 2048;
    let (mut a, (draft_log, engine_log)) = spec_adapter(CTX);
    let mut s = sched_for(&a);
    let p = prompt(1, 2048);
    let out = serve(&mut a, &mut s, vec![(0, request(1, p.clone(), 24, 0.0))]);
    assert_eq!(out[&1], chain(&p, 24));
    assert_eq!(engine_log.borrow().rounds, 0);
    assert!(
        engine_log.borrow().calls.iter().filter(|c| c.1).count() == 0,
        "no verify call at the positions"
    );
    let (mut b, _) = plain_adapter();
    let mut t = sched_plain(&b);
    let out2 = serve(&mut b, &mut t, vec![(0, request(1, p, 24, 0.0))]);
    assert_eq!(out, out2);
    assert!(
        draft_log.borrow().violations.is_empty(),
        "{:?}",
        draft_log.borrow().violations
    );
}

/// A session just below the drafter's positions speculates a round and then decodes one row per step; output is the
/// plain chain and the drafter never sees a position at or above its positions.
#[test]
fn session_just_below_the_positions_speculates_then_decodes_past_them() {
    const CTX: u32 = 2048;
    let (mut a, (draft_log, engine_log)) = spec_adapter(CTX);
    let mut s = sched_for(&a);
    let p = prompt(2, 2040);
    let out = serve(&mut a, &mut s, vec![(0, request(2, p.clone(), 40, 0.0))]);
    assert_eq!(out[&2], chain(&p, 40));
    assert!(engine_log.borrow().rounds > 0, "speculates while its rows fit");
    let one_row = engine_log.borrow().calls.iter().filter(|c| !c.1 && c.0 == 1).count();
    assert!(one_row > 0, "decodes one row per step past the positions");
    assert!(
        draft_log.borrow().violations.is_empty(),
        "{:?}",
        draft_log.borrow().violations
    );
}

/// A parked session past the drafter's positions resumes its slot (prefix reuse) and decodes again without any
/// drafter position at or past its positions.
#[test]
fn parked_session_past_the_positions_resumes_with_prefix_reuse() {
    const CTX: u32 = 2048;
    let logs: Logs = (Rc::default(), Rc::default());
    let rt =
        FakeSpecEngine::new(SLOTS as usize, PAGES as usize, Rc::clone(&logs.0), Rc::clone(&logs.1)).with_checkpoints();
    let mut a =
        RuntimeAdapter::with_drafter(Box::new(rt), &engine_config(), &draft_config(CTX), None).expect("drafter");
    let mut s = sched_for(&a);
    let p = prompt(3, 2080);
    let out = serve(&mut a, &mut s, vec![(0, request(3, p.clone(), 30, 0.0))]);
    assert_eq!(out[&3], chain(&p, 30));
    assert_eq!(logs.1.borrow().rounds, 0);
    let hits = s.counters().prefix_hits;
    // a second turn reusing the parked session's slot, extending it with a suffix
    let mut turn2 = p.clone();
    turn2.extend(&out[&3]);
    turn2.extend([5, 6, 7]);
    let out2 = serve(&mut a, &mut s, vec![(0, request(4, turn2.clone(), 32, 0.0))]);
    assert_eq!(out2[&4], chain(&turn2, 32));
    assert_eq!(logs.1.borrow().rounds, 0, "still no speculation above the positions");
    assert!(
        s.counters().prefix_hits > hits,
        "the parked session's prefix was reused"
    );
    assert!(
        logs.0.borrow().violations.is_empty(),
        "{:?}",
        logs.0.borrow().violations
    );
}

// --------------------------------------------------------------
// exact retry over the speculating path
// --------------------------------------------------------------

/// Runs one sequence to its finish; returns its tokens.
fn run_seq(a: &mut RuntimeAdapter, s: &mut Scheduler, id: u64) -> Vec<i32> {
    let mut toks = Vec::new();
    let mut now = 0.0;
    loop {
        let p = s.plan(now);
        if p.is_empty() {
            now += 10.0;
            continue;
        }
        let r = a.step(&p).expect("step");
        let events = s.commit(&p, &r, now);
        now += 10.0;
        for e in events {
            if e.seq != id {
                continue;
            }
            toks.extend(e.tokens.iter().copied());
            if e.finish.is_some() {
                return toks;
            }
        }
    }
}

#[test]
fn a_session_past_the_drafter_max_ctx_retries_without_a_verify_round() {
    let logs: Logs = (Rc::default(), Rc::default());
    let rt =
        FakeSpecEngine::new(SLOTS as usize, PAGES as usize, Rc::clone(&logs.0), Rc::clone(&logs.1)).with_checkpoints();
    let mut a =
        RuntimeAdapter::with_drafter(Box::new(rt), &engine_config(), &draft_config(2048), None).expect("drafter");
    let mut s = sched_for(&a);
    // the prompt is past the drafter's max_ctx (2048): the drafter's position is parked below ctx -
    // max_verify_rows, so a retry of it must clamp, not emit a position at or beyond the resumed length
    let p = prompt(7, 2050);
    s.add(request(7, p.clone(), 120, 0.0), 0.0).expect("add");
    let out = run_seq(&mut a, &mut s, 7);
    assert_eq!(out, chain(&p, 120));
    let rounds_before = logs.1.borrow().rounds;
    let resumed = p.len();
    // the exact retry: same prompt, fresh id; its first token comes from the saved row, and decodes 1-row
    s.add(request(8, p.clone(), 120, 0.0), 0.0).expect("add");
    let out = run_seq(&mut a, &mut s, 8);
    assert_eq!(out, chain(&p, 120), "the retry's tokens equal a cold run");
    assert_eq!(
        logs.1.borrow().rounds,
        rounds_before,
        "the drafter sees no position at or beyond the resumed length"
    );
    assert!(
        logs.0.borrow().violations.is_empty(),
        "{:?}",
        logs.0.borrow().violations
    );
    assert!(
        logs.0.borrow().positions.iter().all(|&at| at < resumed),
        "no committed position at or beyond the resumed length {resumed}: {:?}",
        logs.0.borrow().positions
    );
}

/// A session served from the saved row after an exact retry speculates from the saved row: the first token comes
/// from the checkpoint's saved row (the same token a prefill start samples), the round that follows is gated on the
/// drafter's anchor and position, and the drafter runs its rounds from the restored features. Unlike the past-the-
/// positions retry (which commits nothing past the resumed length), a speculating retry commits the accepted rows
/// of its own decode — positions at or beyond the resumed length — and this test pins exactly that: no prompt row is
/// re-committed, everything committed after the retry starts is an accepted row of the retry, below the drafter's
/// own positions (the soundness bound enforced by the fake's violations) and the first one at or beyond the resumed
/// length. The first tokens come from the saved row, so the retry's emitted tokens equal a cold run.
#[test]
fn a_saved_row_start_speculates_from_the_restored_features() {
    let logs: Logs = (Rc::default(), Rc::default());
    let rt =
        FakeSpecEngine::new(SLOTS as usize, PAGES as usize, Rc::clone(&logs.0), Rc::clone(&logs.1)).with_checkpoints();
    let mut a =
        RuntimeAdapter::with_drafter(Box::new(rt), &engine_config(), &draft_config(4096), None).expect("drafter");
    let mut s = sched_for(&a);
    let p = prompt(11, 3000);
    s.add(request(11, p.clone(), 40, 0.0), 0.0).expect("add");
    let out = run_seq(&mut a, &mut s, 11);
    assert_eq!(out, chain(&p, 40));
    let rounds_before = logs.1.borrow().rounds;
    assert!(rounds_before > 0, "the first turn speculated");
    // the drafter's committed positions as of the retry: the prompt rows (0..3000) and the first turn's
    // accepted decode rows (>= 3000), all of them sound (no violations)
    let n_before = logs.0.borrow().positions.len();
    let resumed = p.len();
    // the exact retry: same prompt, a fresh id; its first token comes from the saved row
    s.add(request(12, p.clone(), 40, 0.0), 0.0).expect("add");
    let out = run_seq(&mut a, &mut s, 12);
    assert_eq!(out, chain(&p, 40), "the retry's tokens equal a cold run");
    assert!(
        logs.1.borrow().rounds > rounds_before,
        "the retried request speculates after the saved-row start"
    );
    assert!(
        logs.0.borrow().violations.is_empty(),
        "{:?}",
        logs.0.borrow().violations
    );
    // the retry starts the drafter exactly at the resumed length, not at or beyond it: no prompt row is
    // re-committed, the first row the drafter sees is the anchor row of the retry's own decode at position
    // `resumed`, and every later row is an accepted row of that decode, below the drafter's positions
    let retry_positions = &logs.0.borrow().positions[n_before..];
    assert!(
        !retry_positions.is_empty(),
        "the speculating retry committed accepted rows"
    );
    assert_eq!(
        retry_positions[0], resumed,
        "the drafter starts at the resumed length {resumed}, not before or beyond it: {:?}",
        retry_positions
    );
    assert!(
        retry_positions.iter().all(|&at| at >= resumed && at < 4096),
        "retry positions are accepted rows of the retry's decode (at or beyond the resumed length {resumed}, below the drafter's positions): {:?}",
        retry_positions
    );
}

#[test]
fn a_speculating_session_issues_the_same_calls_with_the_exact_retry_feature_on() {
    let drive = |exact_retry: bool| {
        let logs: Logs = (Rc::default(), Rc::default());
        let rt = FakeSpecEngine::new(SLOTS as usize, PAGES as usize, Rc::clone(&logs.0), Rc::clone(&logs.1))
            .with_checkpoints();
        let mut a =
            RuntimeAdapter::with_drafter(Box::new(rt), &engine_config(), &draft_config(4096), None).expect("drafter");
        let caps = a.caps();
        assert!(caps.exact_retry, "cap follows the runtime's support");
        let mut cfg = Config {
            slots: caps.max_slots,
            max_running: 4,
            max_decode_rows: caps.max_decode_rows,
            spec_k: 7,
            pool_tokens: u64::from(PAGES) * 1024,
            session_cap_tokens: u64::from(PAGES) * 1024,
            drafting: caps.drafter,
            trim_parked_pages: false,
            prefix_reuse: PrefixReuse::SlotRollback,
            exact_retry,
            ..Config::default()
        };
        cfg.max_chunk = 2048;
        let mut s = Scheduler::new(cfg).expect("config");
        let p = prompt(1, 1500);
        s.add(request(1, p.clone(), 30, 0.0), 0.0).expect("add");
        let out = run_seq(&mut a, &mut s, 1);
        assert_eq!(out, chain(&p, 30));
        logs.1.borrow().calls.clone()
    };
    let off = drive(false);
    let on = drive(true);
    assert_eq!(off, on, "the normal path issues the same calls with the feature on");
}
