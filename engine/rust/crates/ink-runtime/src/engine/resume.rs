// Own code of this project (prefix reuse across turns, `bench/raw/2026-11-23-prefix-reuse/README.md`).
//! Resume checkpoints of the Rust engine: [`SlotCheckpoints`] for [`Engine`].
//!
//! A slot at length `n` needs its global K/V `[0, n)` (never overwritten by later positions), the sliding-window keys
//! `[n - 1023, n)` of its 40 rings and its conv state at `n`. A checkpoint copies the conv state at once (1.92 MB per
//! slot) and the window lazily: position `w` lands on ring entry `w mod (ring pages x 1,024)`, so the first write that
//! can overwrite a window key is at `window start + ring keys`. Before a call writes there, the window of every
//! sliding visit (K and V) is copied to the slot's save area (160 MiB per slot); a rollback copies it back. Tails
//! shorter than that never copy the window.
//!
//! The save areas live in their own arena: the engine's arena keeps the C++ plan (gate E1).

use ink_cuda::{Arena, Bf16, DevBuf, Stream};
use ink_model::dims::{H, NVISITS};
use ink_model::plan::{PAGE_ELEMS, RING_VISITS, SLD};
use ink_rt_api::{LOGIT_ROW, RuntimeError, SlotCheckpoints};

use super::meta::{CallMeta, CallSeg, PAGE, RowGroup, WINDOW};
use super::{Engine, Res, Rt};

/// Bytes of one slot's saved token row (one f32 logits row).
pub(super) const SAVED_ROW_BYTES: usize = LOGIT_ROW * 4;

/// Elements of one slot's saved last row's target features (`4 x H` bf16, the DSpark feature row).
pub(super) const SAVED_FEAT_ELEMS: usize = 4 * H;

/// Elements of one head's 1,024 keys in a page (`[8 heads][1024][128]`).
const HEAD_ELEMS: usize = PAGE_ELEMS / 8;
/// Elements of one key of one head.
const KEY_ELEMS: usize = HEAD_ELEMS / PAGE;

/// Conv-state elements of one slot (`[48 visits][3][SLD]`).
pub(super) const CONV_ELEMS: usize = NVISITS * 3 * SLD;

/// Where a checkpoint's window is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Window {
    /// Still in the ring: no write since the checkpoint could overwrite it.
    InRing,
    /// Copied to the slot's save area.
    Saved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Ckpt {
    pos: usize,
    /// Earliest live local-ring position for Target-PHOTON compressed visits (`None` when disabled).
    tph_lo: Option<usize>,
    window: Window,
    /// Whether the slot's saved token row (the logits row of the last prompt token) is a live copy of the last
    /// call's logits. Cleared by a new checkpoint and by a reset (both drop the checkpoint), kept by a rollback.
    saved_row: bool,
}

/// Part of a window inside one virtual page: ring page `ring_page`, offsets `lo..hi` within the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Piece {
    pub ring_page: usize,
    pub lo: usize,
    pub hi: usize,
}

/// First position of the sliding window of a row at `pos`: the keys it and every later row may read.
fn window_start(pos: usize) -> usize {
    pos.saturating_sub(WINDOW - 1)
}

/// The window `[window_start(pos), pos)` split at page boundaries, with the ring page each part lives in.
pub(super) fn window_pieces(pos: usize, ring: usize) -> Vec<Piece> {
    let w0 = window_start(pos);
    let mut out = Vec::new();
    let mut q = w0;
    while q < pos {
        let page = q / PAGE;
        let end = pos.min((page + 1) * PAGE);
        out.push(Piece {
            ring_page: page % ring,
            lo: q % PAGE,
            hi: end - page * PAGE,
        });
        q = end;
    }
    out
}

/// Whether rows ending before `end` (exclusive) can overwrite a window key of a checkpoint at `pos`.
pub(super) fn overwrites_window(pos: usize, ring: usize, end: usize) -> bool {
    pos > 0 && end > window_start(pos) + ring * PAGE
}

/// One slot's slice of the saved rows buffer.
pub(super) fn saved_row_slice(slot: usize) -> std::ops::Range<usize> {
    slot * LOGIT_ROW..(slot + 1) * LOGIT_ROW
}

/// One slot's slice of the saved feature rows buffer.
pub(super) fn saved_feat_slice(slot: usize) -> std::ops::Range<usize> {
    slot * SAVED_FEAT_ELEMS..(slot + 1) * SAVED_FEAT_ELEMS
}

/// The one-row call a saved row becomes in `use_saved_row`: a decode-shaped segment over the checkpoint's last
/// prompt token (position `pos`), its single logit row the saved row (`0`), ready for the sampler and masks to read
/// exactly as of an ordinary last row of a call.
pub(super) fn reuse_call_meta(slot: usize, pos: usize) -> CallMeta {
    CallMeta {
        call: vec![CallSeg {
            slot,
            row0: 0,
            m: 1,
            pos0: pos,
            nlog: 1,
        }],
        t: 1,
        ids: vec![0],
        pos: vec![pos as i32],
        seg: vec![0],
        row0: vec![0],
        slot: vec![slot as i32],
        len: vec![1],
        lrows: vec![0],
        rgroups: vec![RowGroup { r0: 0, n: 1, dec: true }],
        lgroups: vec![RowGroup { r0: 0, n: 1, dec: true }],
        dec_rows: 1,
        pt_g: Vec::new(),
        pt_r: Vec::new(),
        pt_r_pf: Vec::new(),
        swa_copies: Vec::new(),
        dctx: vec![pos as i32],
        drow0: vec![0],
        dcs_g: vec![0],
        dcs_r: vec![0],
        dnr: vec![1],
        pa_segs: Vec::new(),
        pa_items: [Vec::new(), Vec::new()],
        pa_items2: [Vec::new(), Vec::new()],
        pa_g_far: 0,
        pt_crs: Vec::new(),
        pt_tph_pf: Vec::new(),
        tph_copies: Vec::new(),
        tph_seg_pos0: Vec::new(),
        tph_seg_end: Vec::new(),
        da_slot: vec![slot as i32],
        pa_tph_items: Vec::new(),
        pa_tph_items2: Vec::new(),
        pa_tph_coarse: 0,
        pa_nsa_sparse_items: Vec::new(),
        pa_nsa_sparse_items2: Vec::new(),
        pa_nsa_gist_items: Vec::new(),
        pa_nsa_gist_items2: Vec::new(),
    }
}

/// Optional Target-PHOTON local-ring save buffers inside [`Checkpoints`].
struct TphSave {
    kwin: DevBuf<u8>,
    vwin: DevBuf<u8>,
    n_comp: usize,
    ring_pages: usize,
    elem_bytes: usize,
}

/// The per-slot checkpoints and their save areas.
pub(super) struct Checkpoints {
    conv: DevBuf<Bf16>,
    kwin: DevBuf<Bf16>,
    vwin: DevBuf<Bf16>,
    /// One f32 logits row per slot: the last prompt token's logits row of the checkpoint's prompt.
    rows: DevBuf<f32>,
    /// One `4 x H` bf16 feature row per slot: the target features of the same last prompt token.
    feats: DevBuf<Bf16>,
    tph: Option<TphSave>,
    at: Vec<Option<Ckpt>>,
    /// Owns the buffers above; drops after them.
    _arena: Arena,
}

impl std::fmt::Debug for Checkpoints {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Checkpoints")
            .field("at", &self.at)
            .finish_non_exhaustive()
    }
}

impl Checkpoints {
    /// Bytes of the save areas of `slots` slots (conv state + K and V windows of every sliding visit + one saved
    /// logits row per slot).
    pub(super) fn bytes(slots: usize) -> usize {
        slots * (CONV_ELEMS + 2 * RING_VISITS * PAGE_ELEMS) * 2
            + slots * SAVED_ROW_BYTES
            + slots * SAVED_FEAT_ELEMS * 2
            + 4 * 256
    }

    /// Bytes of the save areas including optional Target-PHOTON compressed-visit local-ring snapshots.
    pub(super) fn bytes_with_tph(slots: usize, n_comp: usize, ring_pages: usize, kv_fp8: bool) -> usize {
        let base = Self::bytes(slots);
        if n_comp == 0 {
            base
        } else {
            let elem = if kv_fp8 { 1 } else { 2 };
            base + slots * 2 * n_comp * ring_pages * PAGE_ELEMS * elem + 2 * 256
        }
    }

    pub(super) fn new(
        ctx: &ink_cuda::Context,
        st: &Stream,
        slots: usize,
        n_comp: usize,
        ring_pages: usize,
        kv_fp8: bool,
    ) -> Res<Self> {
        let mut arena = Arena::new(ctx, st, Self::bytes_with_tph(slots, n_comp, ring_pages, kv_fp8)).rt()?;
        let conv = arena.take::<Bf16>(slots * CONV_ELEMS, "ckpt conv").rt()?;
        let kwin = arena
            .take::<Bf16>(slots * RING_VISITS * PAGE_ELEMS, "ckpt k window")
            .rt()?;
        let vwin = arena
            .take::<Bf16>(slots * RING_VISITS * PAGE_ELEMS, "ckpt v window")
            .rt()?;
        let rows = arena.take::<f32>(slots * LOGIT_ROW, "ckpt saved rows").rt()?;
        let feats = arena.take::<Bf16>(slots * SAVED_FEAT_ELEMS, "ckpt saved feats").rt()?;
        let tph = if n_comp > 0 {
            let elem_bytes = if kv_fp8 { 1 } else { 2 };
            let nbytes = slots * n_comp * ring_pages * PAGE_ELEMS * elem_bytes;
            let tk = arena.take::<u8>(nbytes, "ckpt tph k window").rt()?;
            let tv = arena.take::<u8>(nbytes, "ckpt tph v window").rt()?;
            Some(TphSave {
                kwin: tk,
                vwin: tv,
                n_comp,
                ring_pages,
                elem_bytes,
            })
        } else {
            None
        };
        Ok(Self {
            conv,
            kwin,
            vwin,
            rows,
            feats,
            tph,
            at: vec![None; slots],
            _arena: arena,
        })
    }

    /// The slot was emptied.
    pub(super) fn clear(&mut self, slot: usize) {
        self.at[slot] = None;
    }
}

/// Direction of a window copy.
#[derive(Clone, Copy)]
enum Dir {
    Save,
    Restore,
}

impl Engine {
    /// Copies the window of `slot`'s checkpoint at `pos` between the rings and the save area.
    fn copy_window(&self, slot: usize, pos: usize, dir: Dir) -> Res<()> {
        let ring = self.mem.ring_pages();
        let visit_elems = self.mem.max_slots * ring * PAGE_ELEMS;
        let (a, ck) = (&self.a, &self.ckpt);
        for piece in window_pieces(pos, ring) {
            let n = (piece.hi - piece.lo) * KEY_ELEMS;
            for (ringbuf, save) in [(&a.kring, &ck.kwin), (&a.vring, &ck.vwin)] {
                for v in 0..RING_VISITS {
                    let src0 = v * visit_elems + (slot * ring + piece.ring_page) * PAGE_ELEMS;
                    let dst0 = (slot * RING_VISITS + v) * PAGE_ELEMS;
                    for h in 0..8 {
                        let off = h * HEAD_ELEMS + piece.lo * KEY_ELEMS;
                        let r = ringbuf.slice(src0 + off..src0 + off + n).rt()?;
                        let s = save.slice(dst0 + off..dst0 + off + n).rt()?;
                        match dir {
                            Dir::Save => self.st.dtod(&s, &r).rt()?,
                            Dir::Restore => self.st.dtod(&r, &s).rt()?,
                        }
                    }
                }
            }
        }
        if let (Some(tph_bufs), Some(tph_save)) = (&a.tph, &ck.tph) {
            let slot_bytes = tph_save.ring_pages * PAGE_ELEMS * tph_save.elem_bytes;
            let visit_bytes = self.mem.max_slots * slot_bytes;
            for (ringbuf, save) in [
                (&tph_bufs.loc_kring, &tph_save.kwin),
                (&tph_bufs.loc_vring, &tph_save.vwin),
            ] {
                for ci in 0..tph_save.n_comp {
                    let src0 = ci * visit_bytes + slot * slot_bytes;
                    let dst0 = (slot * tph_save.n_comp + ci) * slot_bytes;
                    let r = ringbuf.slice(src0..src0 + slot_bytes).rt()?;
                    let s = save.slice(dst0..dst0 + slot_bytes).rt()?;
                    match dir {
                        Dir::Save => self.st.dtod(&s, &r).rt()?,
                        Dir::Restore => self.st.dtod(&r, &s).rt()?,
                    }
                }
            }
        } else if let (Some(nsa_bufs), Some(tph_save)) = (&a.nsa, &ck.tph) {
            let slot_bytes = tph_save.ring_pages * PAGE_ELEMS * tph_save.elem_bytes;
            let visit_bytes = self.mem.max_slots * slot_bytes;
            let lk = nsa_bufs.loc_kring.cast::<u8>().rt()?;
            let lv = nsa_bufs.loc_vring.cast::<u8>().rt()?;
            for (ringbuf, save) in [(&lk, &tph_save.kwin), (&lv, &tph_save.vwin)] {
                for ci in 0..tph_save.n_comp {
                    let src0 = ci * visit_bytes + slot * slot_bytes;
                    let dst0 = (slot * tph_save.n_comp + ci) * slot_bytes;
                    let r = ringbuf.slice(src0..src0 + slot_bytes).rt()?;
                    let s = save.slice(dst0..dst0 + slot_bytes).rt()?;
                    match dir {
                        Dir::Save => self.st.dtod(&s, &r).rt()?,
                        Dir::Restore => self.st.dtod(&r, &s).rt()?,
                    }
                }
            }
        }
        Ok(())
    }

    /// Before a forward call: saves the window of every checkpoint the call's rows could overwrite.
    pub(super) fn save_windows(&mut self, call: &[CallSeg]) -> Res<()> {
        let ring = self.mem.ring_pages();
        for c in call {
            let Some(ck) = self.ckpt.at[c.slot] else { continue };
            let end = c.pos0 + c.m;
            let hits_swa = overwrites_window(ck.pos, ring, end);
            let hits_tph = ck.pos > 0 && ck.tph_lo.is_some_and(|lo| end > lo + ring * PAGE);
            if ck.window == Window::InRing && (hits_swa || hits_tph) {
                self.copy_window(c.slot, ck.pos, Dir::Save)?;
                self.ckpt.at[c.slot] = Some(Ckpt {
                    window: Window::Saved,
                    ..ck
                });
            }
        }
        Ok(())
    }

    fn conv_of(&self, slot: usize) -> Res<(DevBuf<Bf16>, DevBuf<Bf16>)> {
        let r = slot * CONV_ELEMS..(slot + 1) * CONV_ELEMS;
        Ok((self.a.conv.slice(r.clone()).rt()?, self.ckpt.conv.slice(r).rt()?))
    }

    fn between_calls(&self, what: &str) -> Res<()> {
        if self.committed {
            Ok(())
        } else {
            Err(RuntimeError::request(format!(
                "{what}: the last forward call is not committed"
            )))
        }
    }
}

impl SlotCheckpoints for Engine {
    fn checkpoint(&mut self, slot: usize) -> Res<()> {
        self.check_slot(slot)?;
        self.between_calls("checkpoint")?;
        let (pos, tph_lo) = {
            let slots = self.slots.borrow();
            let pos = slots.length(slot);
            let tph_lo = slots
                .tph()
                .map(|spec| {
                    let done_tok = (slots.tph_done_g()[slot] as usize) * spec.chunk_size;
                    done_tok.min(spec.loc_lo(pos))
                })
                .or_else(|| {
                    slots.nsa().map(|spec| {
                        let done_tok = (slots.tph_done_g()[slot] as usize) * spec.chunk_size;
                        done_tok.min(spec.loc_lo(pos))
                    })
                });
            (pos, tph_lo)
        };
        if pos == 0 {
            return Err(RuntimeError::request(format!("checkpoint of empty slot {slot}")));
        }
        let (live, saved) = self.conv_of(slot)?;
        self.st.dtod(&saved, &live).rt()?;
        // a new checkpoint replaces the slot's saved row (it is invalidated with the checkpoint)
        self.ckpt.at[slot] = Some(Ckpt {
            pos,
            tph_lo,
            window: Window::InRing,
            saved_row: false,
        });
        Ok(())
    }

    fn saved_row_supported(&self) -> bool {
        // On since the drafter is primed for a saved-row start (2026-12-01): the saved row's target feature row is
        // kept with the checkpoint (`save_token_row`) and restored on `use_saved_row` into the one-row call's feats
        // row 0, then `Speculation::after_reuse` re-stages it into the drafter's `f_rnn` input together with the
        // saved row's emitted anchor and the resumed position. That is exactly what a prefill start provides through
        // `Speculation::after_plain` (the last prompt row's features plus its emitted anchor), so the slot speculates
        // after a saved-row start; the fake-drafter test asserts the rounds and the drafter's sound state.
        // GPU check 2026-12-01, card 4, commit de68a786 against production a5923fed on card 6 (long-context
        // priming benchmark): an identical
        // 59,894-token request sent again took 1.45 s with 59,894 cached tokens (production 8.0 s, 0 cached); a
        // re-sent follow-up 3.77 s (production 3.88 s; 8.1 s before the priming fix); eight short prompts sent again
        // 824 and 820 tok/s (production 789 and 799; 485 before); the seven short greedy token counts are 324, 107,
        // 206, 142, 274, 279, 451 as on production, and each of those prompts sent three times gave the same
        // reasoning and text every time. Not covered by that check: sampling with temperature above 0, masks or
        // logprobs on a retried request, and sessions past the drafter's positions.
        true
    }

    /// Copies `row` of the committed last forward call into the slot's saved row buffer, together with the same row's
    /// target features (the anchor row's), which a saved-row start restores into the one-row call's feats row 0.
    fn save_token_row(&mut self, slot: usize, row: usize) -> Res<()> {
        self.check_slot(slot)?;
        self.between_calls("save_token_row")?;
        let nlog = self.last_rows();
        if row >= nlog {
            return Err(RuntimeError::request(format!(
                "save_token_row: row {row} outside the last call ({nlog} logit rows)"
            )));
        }
        if self.ckpt.at.get(slot).copied().flatten().is_none() {
            return Err(RuntimeError::request(format!(
                "save_token_row: slot {slot} has no checkpoint"
            )));
        }
        let src = self.a.logits.slice(row * LOGIT_ROW..(row + 1) * LOGIT_ROW).rt()?;
        let dst = self.ckpt.rows.slice(saved_row_slice(slot)).rt()?;
        self.st.dtod(&dst, &src).rt()?;
        // the same last prompt token's target features, so a saved-row start can re-prime the drafter
        let m = self
            .last
            .as_ref()
            .ok_or_else(|| RuntimeError::request("save_token_row: no committed call".to_owned()))?;
        let lrow = m
            .lrows
            .get(row)
            .copied()
            .ok_or_else(|| RuntimeError::request(format!("save_token_row: logits row {row} has no feature row")))?;
        let fsrc = self
            .a
            .feats
            .slice(lrow as usize * SAVED_FEAT_ELEMS..(lrow as usize + 1) * SAVED_FEAT_ELEMS)
            .rt()?;
        let fdst = self.ckpt.feats.slice(saved_feat_slice(slot)).rt()?;
        self.st.dtod(&fdst, &fsrc).rt()?;
        if let Some(ck) = &mut self.ckpt.at[slot] {
            ck.saved_row = true;
        }
        Ok(())
    }

    /// Restores the slot's saved row into the position the samplers read for that call (the logits row 0 of the
    /// last call), together with the saved target features into row 0 of the feats buffer, and makes it the last
    /// (uncommitted) one-row call of the runtime.
    fn use_saved_row(&mut self, slot: usize) -> Res<()> {
        self.check_slot(slot)?;
        let ck = self
            .ckpt
            .at
            .get(slot)
            .copied()
            .flatten()
            .filter(|c| c.saved_row)
            .ok_or_else(|| RuntimeError::request(format!("slot {slot} has no saved row")))?;
        let pos0 = ck
            .pos
            .checked_sub(1)
            .ok_or_else(|| RuntimeError::request(format!("slot {slot}: checkpoint at position 0")))?;
        let src = self.ckpt.rows.slice(saved_row_slice(slot)).rt()?;
        let dst = self.a.logits.slice(0..LOGIT_ROW).rt()?;
        self.st.dtod(&dst, &src).rt()?;
        // restore the saved target features into the one-row saved-row call's feats row 0
        let fsrc = self.ckpt.feats.slice(saved_feat_slice(slot)).rt()?;
        let fdst = self.a.feats.slice(0..SAVED_FEAT_ELEMS).rt()?;
        self.st.dtod(&fdst, &fsrc).rt()?;
        let m = reuse_call_meta(slot, pos0);
        let a = &self.a;
        self.st.htod(&a.logit_rows.slice(0..1).rt()?, &m.lrows).rt()?;
        self.st.htod(&a.pos.slice(0..1).rt()?, &m.pos).rt()?;
        self.st.htod(&a.seg.slice(0..1).rt()?, &m.seg).rt()?;
        self.st.htod(&a.slot.slice(0..1).rt()?, &m.slot).rt()?;
        self.st.htod(&a.row0.slice(0..1).rt()?, &m.row0).rt()?;
        self.last = Some(m);
        self.committed = false;
        Ok(())
    }

    fn checkpoint_pos(&self, slot: usize) -> Option<usize> {
        self.ckpt.at.get(slot).copied().flatten().map(|c| c.pos)
    }

    fn rollback(&mut self, slot: usize, pos: usize) -> Res<()> {
        self.check_slot(slot)?;
        self.between_calls("rollback")?;
        let ck = self.ckpt.at[slot]
            .filter(|c| c.pos == pos)
            .ok_or_else(|| RuntimeError::request(format!("slot {slot} has no checkpoint at position {pos}")))?;
        let (live, saved) = self.conv_of(slot)?;
        self.st.dtod(&live, &saved).rt()?;
        if ck.window == Window::Saved {
            self.copy_window(slot, pos, Dir::Restore)?;
        }
        if let (Some(nb), Some(np)) = (&self.a.nsa, self.mem.nsa) {
            let slot_tags = 8 * np.cache_lines_per_head;
            let off = slot * slot_tags;
            let tags = nb.cache_tags.slice(off..off + slot_tags).rt()?;
            self.st.memset_byte(&tags, 0xff).rt()?;
        }
        self.slots.borrow_mut().truncate(slot, pos).rt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_rows_grow_the_checkpoint_arena_by_one_row_per_slot() {
        // the arena takes: conv + 2 window buffers + one saved row + one saved feature row per slot
        // (5 takes, 4*256 -> 4*256 slack)
        let base = |s: usize| s * (CONV_ELEMS + 2 * RING_VISITS * PAGE_ELEMS) * 2 + 4 * 256;
        assert_eq!(Checkpoints::bytes(0), 4 * 256);
        assert_eq!(
            Checkpoints::bytes(8),
            base(8) + 8 * SAVED_ROW_BYTES + 8 * SAVED_FEAT_ELEMS * 2
        );
        assert_eq!(SAVED_ROW_BYTES, 804_096);
        assert_eq!(SAVED_FEAT_ELEMS, 4 * H);
        assert_eq!(saved_row_slice(0), 0..LOGIT_ROW);
        assert_eq!(saved_row_slice(3), 3 * LOGIT_ROW..4 * LOGIT_ROW);
        assert_eq!(saved_feat_slice(0), 0..SAVED_FEAT_ELEMS);
        assert_eq!(saved_feat_slice(3), 3 * SAVED_FEAT_ELEMS..4 * SAVED_FEAT_ELEMS);
    }

    #[test]
    fn reuse_meta_is_one_logit_row_of_the_last_prompt_token() {
        let m = reuse_call_meta(2, 2047);
        assert_eq!(m.t, 1);
        assert_eq!(m.call.len(), 1);
        assert!(m.call[0].dec());
        assert_eq!(m.call[0].slot, 2);
        assert_eq!(m.call[0].m, 1);
        assert_eq!(m.call[0].pos0, 2047);
        assert_eq!(m.lrows, [0]);
        assert_eq!(m.pos, [2047]);
        assert_eq!(m.seg, [0]);
        assert_eq!(m.row0, [0]);
        assert_eq!(m.slot, [2]);
        assert_eq!(m.len, [1]);
        assert_eq!(m.dec_rows, 1);
        assert!(m.rgroups[0].dec && m.lgroups[0].dec);
        assert_eq!(m.dctx, [2047]);
        assert_eq!(m.dnr, [1]);
    }

    #[test]
    fn window_pieces_follow_pages_and_ring() {
        // inside one page: [2000 - 1023, 2000) = [977, 2000) spans pages 0 and 1
        assert_eq!(
            window_pieces(2000, 3),
            [
                Piece {
                    ring_page: 0,
                    lo: 977,
                    hi: 1024
                },
                Piece {
                    ring_page: 1,
                    lo: 0,
                    hi: 976
                }
            ]
        );
        // page-aligned checkpoint: [3072 - 1023, 3072) lies in page 2 only
        assert_eq!(
            window_pieces(3072, 3),
            [Piece {
                ring_page: 2,
                lo: 1,
                hi: 1024
            }]
        );
        // ring wrap: page 3 -> ring page 0
        assert_eq!(window_pieces(4000, 3)[1].ring_page, 0);
        // short prompt: [0, 700)
        assert_eq!(
            window_pieces(700, 3),
            [Piece {
                ring_page: 0,
                lo: 0,
                hi: 700
            }]
        );
        let total: usize = window_pieces(10_001, 3).iter().map(|p| p.hi - p.lo).sum();
        assert_eq!(total, 1023);
    }

    #[test]
    fn overwrite_rule_is_the_ring_period() {
        // checkpoint 5000: window [3977, 5000); position 3977 + 3072 = 7049 is the first that lands on a window key
        assert!(!overwrites_window(5000, 3, 7049));
        assert!(overwrites_window(5000, 3, 7050));
        // brute force over positions: a write at w overwrites q iff w = q (mod ring * 1024) and w > q
        for ring in [2usize, 3] {
            let period = ring * 1024;
            for pos in [1, 700, 1023, 1024, 1025, 2048, 3072, 5000] {
                let mut hit = false;
                for w in pos..pos + 8000 {
                    // the write at w lands on q = w - period * k, k >= 1
                    hit |= (1..=w / period).any(|k| (window_start(pos)..pos).contains(&(w - period * k)));
                    assert_eq!(
                        overwrites_window(pos, ring, w + 1),
                        hit,
                        "ring {ring} pos {pos} end {}",
                        w + 1
                    );
                }
            }
        }
    }
}
