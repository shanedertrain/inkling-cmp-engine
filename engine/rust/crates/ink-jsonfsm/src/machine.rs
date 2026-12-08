//! Byte-level pushdown automaton over a compiled JSON-Schema graph.
//!
//! Adapted from `atlas-ingine` `native/src/text/json_fsm.cpp` (Apache-2.0, Copyright 2026 satellitedown); see NOTICE.
//!
//! This module implements the full automaton:
//! - strings (all escapes, full UTF-8 validation, surrogate pairs)
//! - numbers (syntax + 128-char bound + numeric constraints)
//! - literals `true` / `false` / `null`
//! - arrays (`items`, `minItems`, `maxItems`)
//! - objects (`properties`, `required`, `additionalProperties` (bool or nested
//!   schema), `minProperties`, `maxProperties`)
//! - unions: `anyOf`, and `oneOf` generated as `anyOf`, with the
//!   16-branch cap (exceeding it is an error/rejection — never a panic)
//! - scalar typed constraints: `type` (string/integer/number/boolean/null and
//!   container scaffolding), `const`/`enum`, `minimum`/`maximum`/
//!   `exclusiveMinimum`/`exclusiveMaximum`, `minLength`/`maxLength`
//!
//! How this module consumes the grammar: the node graph is compiled exactly
//! once, in `src/schema.rs` (`Grammar::compile`, the single validation gate),
//! and this module walks that same graph (wrapped in an `Arc`) without
//! re-parsing or re-validating anything. The dispatch semantics below are a
//! line-for-line port of the reference (`json_fsm.cpp`).

use crate::decimal::Decimal;
use crate::schema::{Grammar, Node, NodeKind, NumEnd, NumRange, decimal_satisfies_bounds};
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

const MAX_STACK_DEPTH: usize = 64;
const MAX_NUM_LEN: usize = 128;

// ───────────────────────── helpers ─────────────────────────

fn is_json_ws(c: u8) -> bool {
    c == b' ' || c == b'\t' || c == b'\n' || c == b'\r'
}

// ───────────────── possible first bytes (cheap preset) ─────────────────

fn set_ws(set: &mut [bool; 256]) {
    for &ws in b" \t\n\r" {
        set[usize::from(ws)] = true;
    }
}

fn set_value_start(set: &mut [bool; 256]) {
    for &b in b"{[" {
        set[usize::from(b)] = true;
    }
    set[b'"' as usize] = true;
    set[b'-' as usize] = true;
    set[b't' as usize] = true;
    set[b'f' as usize] = true;
    set[b'n' as usize] = true;
    for d in b'0'..=b'9' {
        set[usize::from(d)] = true;
    }
}

/// Superset of the value-start bytes for a value node — `None` when the node
/// kind leaves the question open (any, enum), in which case the caller must
/// not filter anything.
fn value_kind_first_bytes(kind: Option<NodeKind>) -> Option<[bool; 256]> {
    let mut one = [false; 256];
    set_ws(&mut one);
    match kind? {
        NodeKind::Any | NodeKind::Enum => return None,
        NodeKind::Object => one[b'{' as usize] = true,
        NodeKind::Array => one[b'[' as usize] = true,
        NodeKind::String => one[b'"' as usize] = true,
        NodeKind::Integer | NodeKind::Number => {
            one[b'-' as usize] = true;
            for d in b'0'..=b'9' {
                one[usize::from(d)] = true;
            }
        }
        NodeKind::Boolean => {
            one[b't' as usize] = true;
            one[b'f' as usize] = true;
        }
        NodeKind::Null => one[b'n' as usize] = true,
        NodeKind::Union => {
            // Any alternative's first byte: object, array, string, number,
            // boolean or null start.
            set_value_start(&mut one);
        }
    }
    Some(one)
}

fn is_hex(c: u8) -> bool {
    c.is_ascii_digit() || (b'a'..=b'f').contains(&c) || (b'A'..=b'F').contains(&c)
}

fn hex_val(c: u8) -> u16 {
    match c {
        b'0'..=b'9' => u16::from(c - b'0'),
        b'a'..=b'f' => 10 + u16::from(c - b'a'),
        b'A'..=b'F' => 10 + u16::from(c - b'A'),
        _ => 0,
    }
}

fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}

// ───────────────── pushdown automaton ─────────────────

const MAX_UNION_BRANCHES: usize = 16;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NumPhase {
    AfterMinus,
    Zero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FrameKind {
    Value,
    ObjFirstOrEnd,
    ObjNextKey,
    ObjKeyStr,
    ObjColon,
    ObjCommaOrEnd,
    ArrFirstOrEnd,
    ArrNextVal,
    ArrCommaOrEnd,
    StrBody,
    Num,
    Literal,
    EnumLit,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Frame {
    kind: FrameKind,
    node_id: usize,
    val_node_id: usize,
    // object state
    seen_prop_words: Vec<u64>,
    /// Decoded keys already used by this object (additional-properties mode
    /// duplicate check). Shared copy-on-write: every branch/byte step clones
    /// the frame, and a key list can grow, but it is only copied when a key is
    /// actually appended.
    seen_keys: Arc<Vec<String>>,
    seen_prop_count: usize,
    key_buf: Vec<u8>,
    // array state
    arr_count: usize,
    // string state
    str_len: usize,
    in_escape: bool,
    expect_low_surrogate: bool,
    uni_rem: u8,
    uni_val: u16,
    utf8_rem: u8,
    utf8_min_next: u8,
    utf8_max_next: u8,
    // number state
    num_phase: NumPhase,
    num_buf: String,
    integer_only: bool,
    // literal state (lit_pos counts consumed bytes; starts at 1)
    lit_pos: usize,
    lit: &'static str,
    // enum state
    enum_buf: Vec<u8>,
}

impl Frame {
    fn new(kind: FrameKind, node_id: usize) -> Frame {
        Frame {
            kind,
            node_id,
            val_node_id: 0,
            seen_prop_words: Vec::new(),
            seen_keys: Arc::new(Vec::new()),
            seen_prop_count: 0,
            key_buf: Vec::new(),
            arr_count: 0,
            str_len: 0,
            in_escape: false,
            expect_low_surrogate: false,
            uni_rem: 0,
            uni_val: 0,
            utf8_rem: 0,
            utf8_min_next: 0x80,
            utf8_max_next: 0xBF,
            num_phase: NumPhase::IntDigits,
            num_buf: String::new(),
            integer_only: false,
            lit_pos: 0,
            lit: "",
            enum_buf: Vec::new(),
        }
    }
}

/// Byte-level pushdown automaton over a compiled grammar.
///
/// One branch's stack of frames. The frames below the working top are
/// shared between clones: the mask scan clones a stack once per token prefix
/// it tries, and a step only ever looks at, replaces, pushes or pops the top
/// frame, so the cost of a clone must not grow with the nesting depth.
#[derive(Debug, Clone)]
struct Stack {
    /// Frames `base[..base_len]`, oldest first, shared and never written.
    base: Arc<[Frame]>,
    base_len: usize,
    /// The frames above them, owned.
    top: Vec<Frame>,
}

/// More owned frames than this and [`Stack::share`] moves them to the base.
const STACK_OWNED_FRAMES: usize = 2;

impl Stack {
    fn new(frame: Frame) -> Stack {
        Stack {
            base: Arc::from(Vec::new()),
            base_len: 0,
            top: vec![frame],
        }
    }

    fn len(&self) -> usize {
        self.base_len + self.top.len()
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn last(&self) -> Option<&Frame> {
        self.top
            .last()
            .or_else(|| self.base[..self.base_len].last())
    }

    fn last_mut(&mut self) -> Option<&mut Frame> {
        if self.top.is_empty() {
            let frame = self.pop()?;
            self.top.push(frame);
        }
        self.top.last_mut()
    }

    fn push(&mut self, frame: Frame) {
        self.top.push(frame);
    }

    fn pop(&mut self) -> Option<Frame> {
        if let Some(frame) = self.top.pop() {
            return Some(frame);
        }
        let frame = self.base[..self.base_len].last()?.clone();
        self.base_len -= 1;
        Some(frame)
    }

    fn frames(&self) -> impl Iterator<Item = &Frame> {
        self.base[..self.base_len].iter().chain(&self.top)
    }

    /// Moves all but the top frame to the shared base once enough frames
    /// are owned. Called on the machine's own branches after each byte, not
    /// during a mask scan.
    fn share(&mut self) {
        if self.top.len() <= STACK_OWNED_FRAMES {
            return;
        }
        let Some(last) = self.top.pop() else {
            return;
        };
        let mut all: Vec<Frame> = self.base[..self.base_len].to_vec();
        all.append(&mut self.top);
        self.base_len = all.len();
        self.base = Arc::from(all);
        self.top.push(last);
    }
}

impl PartialEq for Stack {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.frames().eq(other.frames())
    }
}

impl Eq for Stack {}

impl Hash for Stack {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        for frame in self.frames() {
            frame.hash(state);
        }
    }
}

/// Carries a set of live branches (each one an independent stack of frames),
/// mirroring the reference's branching machine. Cheap to clone: the node graph
/// is shared behind an `Arc`, so a clone copies only the live branches. All
/// methods never panic.
#[derive(Debug, Clone)]
pub struct Machine {
    nodes: Arc<Vec<Node>>,
    branches: Vec<Stack>,
}

impl PartialEq for Machine {
    /// Compares the live branch stacks and the node-graph identity: two
    /// machines over different grammars are never "the same" state.
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.nodes, &other.nodes) && self.branches == other.branches
    }
}

impl Eq for Machine {}

impl std::hash::Hash for Machine {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.nodes) as usize).hash(state);
        self.branches.hash(state);
    }
}

impl Machine {
    /// Builds the automaton for an already validated [`Grammar`].
    ///
    /// Validation happens exactly once, in [`Grammar::compile`]; this
    /// constructor cannot fail and does not re-parse or re-validate anything.
    #[must_use]
    pub fn new(grammar: &Grammar) -> Machine {
        Machine {
            nodes: grammar.nodes_arc(),
            branches: vec![Stack::new(Frame::new(FrameKind::Value, grammar.root()))],
        }
    }

    /// Would `byte` be accepted right now? Cheap to call.
    #[must_use]
    pub fn accepts(&self, byte: u8) -> bool {
        let mut out: Vec<Stack> = Vec::new();
        for st in &self.branches {
            if out.len() >= MAX_UNION_BRANCHES {
                break;
            }
            let mut copy = st.clone();
            step_machine(&mut copy, self.nodes.as_slice(), byte, &mut out, true);
        }
        !out.is_empty()
    }

    /// Advance the machine by one byte; `false` = rejected (machine state is
    /// left unchanged).
    pub fn push(&mut self, byte: u8) -> bool {
        let mut out: Vec<Stack> = Vec::new();
        for st in &self.branches {
            if out.len() >= MAX_UNION_BRANCHES {
                break;
            }
            let mut copy = st.clone();
            step_machine(&mut copy, self.nodes.as_slice(), byte, &mut out, true);
        }
        if out.is_empty() {
            false
        } else {
            // Alternatives that reach the same state (the same schema node
            // through two paths of a union) have the same future: keep one.
            let mut kept: Vec<Stack> = Vec::with_capacity(out.len());
            for mut stack in out {
                if !kept.contains(&stack) {
                    stack.share();
                    kept.push(stack);
                }
            }
            self.branches = kept;
            true
        }
    }

    /// `true` if a full JSON value has been produced (accepting state).
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.branches
            .iter()
            .any(|st| pda_is_accepting(self.nodes.as_slice(), st))
    }

    /// `true` if the value may be terminated right now. Same as `is_complete`.
    #[must_use]
    pub fn can_end(&self) -> bool {
        self.is_complete()
    }

    /// Read-only diagnostic: a short, human-readable summary of the live
    /// branches (count, and the top frame kind/node of each stack). Never
    /// affects behaviour.
    #[must_use]
    pub fn debug_state(&self) -> String {
        let mut out = format!("branches={}", self.branches.len());
        for (i, stack) in self.branches.iter().enumerate() {
            let top = stack.last().map_or_else(
                || "<empty>".to_string(),
                |f| format!("{:?}@{}", f.kind, f.node_id),
            );
            let _ = write!(out, " b{i}:{}/{}", stack.len(), top);
        }
        out
    }

    /// `true` when every live branch has completed its value (all stacks are
    /// empty). Only trailing JSON whitespace may follow in this state.
    pub(crate) fn all_branches_done(&self) -> bool {
        !self.branches.is_empty() && self.branches.iter().all(Stack::is_empty)
    }

    /// `Some(budget)` when every live alternative is inside a string and at
    /// least one of them is a string body. An alternative is a live branch's
    /// top frame, or each in-flight alternative inside any nesting of union
    /// frames. It may be a string body or an additional-properties key
    /// string with no escape, surrogate or UTF-8 sequence in flight, or a
    /// string literal in progress (a `const` or `enum` string whose opening
    /// quote is consumed, or the key of an object that allows declared
    /// names only).
    ///
    /// `budget` is the most permissive remaining length budget among the
    /// string bodies (`i64::MAX` without `max_length`): a token is accepted
    /// when the machine accepts it at least once across the alternatives.
    /// For each literal in progress the bytes that would complete it are
    /// pushed to `literal_rests`: a token that only a literal alternative
    /// accepts agrees with one of those byte strings over their common
    /// length. `None` for anything else, or with too many literal
    /// continuations to be worth it; the caller then feeds bytes exactly.
    ///
    /// The second value is `true` when the string bodies have just consumed
    /// a backslash (all of them have, they read the same bytes): the next
    /// byte is the escaped character.
    pub(crate) fn string_mixed_budget(
        &self,
        literal_rests: &mut Vec<Vec<u8>>,
    ) -> Option<(i64, bool)> {
        if self.branches.is_empty() {
            return None;
        }
        literal_rests.clear();
        let mut scan = StringScan {
            literal_rests,
            after_backslash: None,
        };
        let mut budget: Option<i64> = None;
        for stack in &self.branches {
            if let StringAlt::Body(b) = string_sub_budget(stack, self.nodes.as_slice(), &mut scan)?
            {
                budget = Some(budget.map_or(b, |cur| cur.max(b)));
            }
        }
        if scan.literal_rests.len() > MAX_LITERAL_RESTS {
            return None;
        }
        Some((budget?, scan.after_backslash.unwrap_or(false)))
    }

    /// Cheap, conservative set of the first bytes this machine state could
    /// accept. Used by the uncached mask scan to skip first-byte buckets the
    /// automaton would reject anyway. `Some(set)` returns every byte that any
    /// stack's top frame might accept (and `None` when the top frames are not
    /// cheap to bound, e.g. a string body, a number, an enum lit or
    /// an `any`) — a superset of the exact set, so filtering with it never
    /// makes the mask differ.
    pub(crate) fn possible_first_bytes(&self) -> Option<[bool; 256]> {
        let mut any_unknown = false;
        let mut set = [false; 256];
        for stack in &self.branches {
            let Some(frame) = stack.last() else {
                // Empty stack: only JSON whitespace may follow.
                set_ws(&mut set);
                continue;
            };
            match frame.kind {
                FrameKind::Value => {
                    let Some(set_one) =
                        value_kind_first_bytes(self.nodes.get(frame.node_id).map(|n| n.kind))
                    else {
                        any_unknown = true;
                        continue;
                    };
                    for (i, &b) in set_one.iter().enumerate() {
                        set[i] |= b;
                    }
                }
                FrameKind::ObjFirstOrEnd => {
                    set_ws(&mut set);
                    set[b'"' as usize] = true;
                    set[b'}' as usize] = true;
                }
                FrameKind::ObjNextKey => {
                    set_ws(&mut set);
                    set[b'"' as usize] = true;
                }
                FrameKind::ObjColon => {
                    set_ws(&mut set);
                    set[b':' as usize] = true;
                }
                FrameKind::ObjCommaOrEnd => {
                    set_ws(&mut set);
                    set[b'}' as usize] = true;
                    set[b',' as usize] = true;
                }
                FrameKind::ArrFirstOrEnd => {
                    set_ws(&mut set);
                    set[b']' as usize] = true;
                    set_value_start(&mut set);
                }
                FrameKind::ArrNextVal => {
                    set_ws(&mut set);
                    set_value_start(&mut set);
                }
                FrameKind::ArrCommaOrEnd => {
                    set_ws(&mut set);
                    set[b']' as usize] = true;
                    set[b',' as usize] = true;
                }
                // String body, number, literal, enum literal, object key
                // string: any byte is possible, so the uncached scan
                // must not filter anything out.
                FrameKind::StrBody
                | FrameKind::Num
                | FrameKind::Literal
                | FrameKind::EnumLit
                | FrameKind::ObjKeyStr => any_unknown = true,
            }
        }
        if any_unknown { None } else { Some(set) }
    }

    /// Live branch states immediately after `byte` is absorbed (i.e. the
    /// result of [`Machine::push`] for one byte). `None` if `byte` is rejected.
    /// Cheap to call once per bucket instead of re-running the byte per token.
    pub(crate) fn branches_after_byte(&self, byte: u8) -> Option<TokenTemplate> {
        let mut out: Vec<Stack> = Vec::new();
        for st in &self.branches {
            if out.len() >= MAX_UNION_BRANCHES {
                break;
            }
            let mut copy = st.clone();
            step_machine(&mut copy, self.nodes.as_slice(), byte, &mut out, true);
        }
        if out.is_empty() {
            None
        } else {
            Some(TokenTemplate {
                branches: out,
                nodes: self.nodes.clone(),
            })
        }
    }
}

/// Scratch state after the first byte of a token: the live branch stacks
/// obtained by absorbing that byte. Feeds the remaining bytes with
/// [`TokenTemplate::feed_remaining`]; identical semantics to cloning the
/// [`Machine`] and feeding the whole token.
#[derive(Debug, Clone)]
pub(crate) struct TokenTemplate {
    branches: Vec<Stack>,
    nodes: Arc<Vec<Node>>,
}

impl TokenTemplate {
    /// Clone the template and feed the remaining bytes; `Some(template)` when
    /// every byte is accepted, `None` otherwise.
    pub(crate) fn feed(&self, bytes: &[u8]) -> Option<TokenTemplate> {
        if bytes.is_empty() {
            return Some(self.clone());
        }
        let mut stacks = self.branches.clone();
        let mut out: Vec<Stack> = Vec::new();
        for &b in bytes {
            out.clear();
            for st in &stacks {
                if out.len() >= MAX_UNION_BRANCHES {
                    break;
                }
                let mut copy = st.clone();
                step_machine(&mut copy, self.nodes.as_slice(), b, &mut out, true);
            }
            if out.is_empty() {
                return None;
            }
            std::mem::swap(&mut out, &mut stacks);
        }
        Some(TokenTemplate {
            branches: stacks,
            nodes: self.nodes.clone(),
        })
    }

    /// Clone the template and feed the remaining bytes; `true` when every byte
    /// is accepted.
    pub(crate) fn feed_remaining(&self, bytes: &[u8]) -> bool {
        self.feed(bytes).is_some()
    }
}

// ───────────────── transitions ─────────────────

fn step_machine(
    stack: &mut Stack,
    nodes: &[Node],
    c: u8,
    out: &mut Vec<Stack>,
    allow_empty_ws: bool,
) -> bool {
    if stack.is_empty() {
        // Whitespace is allowed anywhere after the value.
        if allow_empty_ws && is_json_ws(c) {
            out.push(stack.clone());
            return true;
        }
        return false;
    }
    let Some(frame) = stack.last() else {
        return false;
    };
    let kind = frame.kind;
    match kind {
        FrameKind::Value => {
            if is_json_ws(c) {
                out.push(stack.clone());
                return true;
            }
            let node_id = frame.node_id;
            start_value_on_byte(stack, nodes, node_id, c, out, allow_empty_ws)
        }
        FrameKind::StrBody => string_step(stack, nodes, c, out),
        FrameKind::Num => number_step(stack, nodes, c, out, allow_empty_ws),
        FrameKind::Literal => literal_step(stack, c, out),
        FrameKind::EnumLit => enum_step(stack, nodes, c, out, allow_empty_ws),
        FrameKind::ObjFirstOrEnd => obj_first_or_end_step(stack, nodes, c, out),
        FrameKind::ObjNextKey => obj_next_key_step(stack, nodes, c, out),
        FrameKind::ObjKeyStr => obj_key_str_step(stack, nodes, c, out),
        FrameKind::ObjColon => obj_colon_step(stack, nodes, c, out),
        FrameKind::ObjCommaOrEnd => obj_comma_or_end_step(stack, nodes, c, out),
        FrameKind::ArrFirstOrEnd => arr_first_or_end_step(stack, nodes, c, out, allow_empty_ws),
        FrameKind::ArrNextVal => arr_next_val_step(stack, nodes, c, out, allow_empty_ws),
        FrameKind::ArrCommaOrEnd => arr_comma_or_end_step(stack, nodes, c, out),
    }
}

// -- start_value_on_byte sub-dispatch helpers (state machine seeding) -----

/// `anyOf` and `oneOf`: one live branch per alternative that accepts the
/// byte. `oneOf` is generated as `anyOf` (see `docs/LIMITS.md`).
fn start_union_on_byte(
    stack: &Stack,
    nodes: &[Node],
    node: &Node,
    c: u8,
    out: &mut Vec<Stack>,
    allow_empty_ws: bool,
) -> bool {
    let union_nodes = node.union_nodes.clone();
    let mut any_ok = false;
    for &sub_id in &union_nodes {
        if out.len() >= MAX_UNION_BRANCHES {
            break;
        }
        let mut copy = stack.clone();
        #[allow(clippy::only_used_in_recursion)]
        if start_value_on_byte(&mut copy, nodes, sub_id, c, out, allow_empty_ws) {
            any_ok = true;
        }
    }
    any_ok
}

/// Enum literal seeding — mirrors the reference Enum case.
fn start_enum_on_byte(
    stack: &mut Stack,
    node_id: usize,
    node: &Node,
    c: u8,
    out: &mut Vec<Stack>,
) -> bool {
    let prefix = [c];
    let mut exact_done = false;
    let mut longer_prefix = false;
    let mut numeric_exact = false;
    for lit in &node.enum_literals {
        if lit.as_bytes() == prefix {
            exact_done = true;
            if !lit.is_empty() && (lit.as_bytes()[0] == b'-' || is_digit(lit.as_bytes()[0])) {
                numeric_exact = true;
            }
        } else if lit.len() > 1 && lit.as_bytes()[0] == c {
            longer_prefix = true;
        }
    }
    if !exact_done && !longer_prefix {
        return false;
    }
    stack.pop();
    if exact_done && !longer_prefix && !numeric_exact {
        out.push(stack.clone());
        return true;
    }
    let mut f = Frame::new(FrameKind::EnumLit, node_id);
    f.enum_buf = prefix.to_vec();
    stack.push(f);
    out.push(stack.clone());
    true
}

/// Struct-like container seeding: objects and arrays.
fn start_container_on_byte(
    stack: &mut Stack,
    nodes: &[Node],
    node_id: usize,
    node: &Node,
    container_kind: NodeKind,
    _c: u8,
    out: &mut Vec<Stack>,
) -> bool {
    let container_id = if node.kind == container_kind {
        node_id
    } else {
        0
    };
    if container_kind == NodeKind::Object {
        let props_len = nodes.get(container_id).map_or(0, |n| n.props.len());
        let mut f = Frame::new(FrameKind::ObjFirstOrEnd, container_id);
        f.seen_prop_words = vec![0u64; props_len.div_ceil(64)];
        stack.pop();
        stack.push(f);
        out.push(stack.clone());
        true
    } else {
        let mut f = Frame::new(FrameKind::ArrFirstOrEnd, container_id);
        f.arr_count = 0;
        stack.pop();
        stack.push(f);
        out.push(stack.clone());
        true
    }
}

/// String seeding.
fn start_string_on_byte(
    stack: &mut Stack,
    node_id: usize,
    node: &Node,
    c: u8,
    out: &mut Vec<Stack>,
) -> bool {
    let _ = c;
    let string_id = if node.kind == NodeKind::String {
        node_id
    } else {
        0
    };
    stack.pop();
    stack.push(Frame::new(FrameKind::StrBody, string_id));
    out.push(stack.clone());
    true
}

/// Number seeding.
fn start_number_on_byte(
    stack: &mut Stack,
    nodes: &[Node],
    node_id: usize,
    node: &Node,
    c: u8,
    out: &mut Vec<Stack>,
) -> bool {
    let num_node_id = if node.kind == NodeKind::Number || node.kind == NodeKind::Integer {
        node_id
    } else {
        0 // Any node: defaults (unbounded)
    };
    let Some(num_node) = nodes.get(num_node_id) else {
        return false;
    };
    let buf = String::from(c as char);
    if !num_prefix_can_satisfy(num_node, &buf) {
        return false;
    }
    stack.pop();
    let mut f = Frame::new(FrameKind::Num, num_node_id);
    f.integer_only = node.kind == NodeKind::Integer;
    f.num_buf = buf;
    f.num_phase = if c == b'-' {
        NumPhase::AfterMinus
    } else if c == b'0' {
        NumPhase::Zero
    } else {
        NumPhase::IntDigits
    };
    stack.push(f);
    out.push(stack.clone());
    true
}

/// Boolean/null seeding.
fn start_literal_on_byte(stack: &mut Stack, c: u8, out: &mut Vec<Stack>) -> bool {
    let Some((lit, lit_pos)) = (match c {
        b't' => Some(("true", 1usize)),
        b'f' => Some(("false", 1usize)),
        b'n' => Some(("null", 1usize)),
        _ => None,
    }) else {
        return false;
    };
    stack.pop();
    let mut f = Frame::new(FrameKind::Literal, 0);
    f.lit = lit;
    f.lit_pos = lit_pos;
    stack.push(f);
    out.push(stack.clone());
    true
}

fn start_value_on_byte(
    stack: &mut Stack,
    nodes: &[Node],
    node_id: usize,
    c: u8,
    out: &mut Vec<Stack>,
    allow_empty_ws: bool,
) -> bool {
    let _ = allow_empty_ws;
    // At the stack limit a value can still be a scalar, so that the key and
    // colon already accepted can be finished; only a deeper container is
    // refused.
    if stack.len() > MAX_STACK_DEPTH && (c == b'{' || c == b'[') {
        return false;
    }
    let Some(node) = nodes.get(node_id) else {
        return false;
    };
    let node_kind = node.kind;

    // Unions (anyOf, and oneOf generated as anyOf).
    if node_kind == NodeKind::Union {
        return start_union_on_byte(stack, nodes, node, c, out, allow_empty_ws);
    }

    // Enum — mirrors the reference Enum case.
    if node_kind == NodeKind::Enum {
        return start_enum_on_byte(stack, node_id, node, c, out);
    }

    let allows_kind = |k: NodeKind| node_kind == NodeKind::Any || node_kind == k;

    if c == b'{' && allows_kind(NodeKind::Object) {
        return start_container_on_byte(stack, nodes, node_id, node, NodeKind::Object, c, out);
    }
    if c == b'[' && allows_kind(NodeKind::Array) {
        return start_container_on_byte(stack, nodes, node_id, node, NodeKind::Array, c, out);
    }
    if c == b'"' && allows_kind(NodeKind::String) {
        return start_string_on_byte(stack, node_id, node, c, out);
    }
    if (c == b'-' || is_digit(c))
        && (allows_kind(NodeKind::Number) || allows_kind(NodeKind::Integer))
    {
        return start_number_on_byte(stack, nodes, node_id, node, c, out);
    }
    let literal_kind = match c {
        b't' | b'f' => Some(NodeKind::Boolean),
        b'n' => Some(NodeKind::Null),
        _ => None,
    };
    if let Some(k) = literal_kind
        && allows_kind(k)
    {
        return start_literal_on_byte(stack, c, out);
    }
    false
}

// ─────────────── string/number/literal/enum steps + object helpers ───────────────

/// Push the UTF-8 encoding of `cp` into `out`.
fn append_utf8(out: &mut Vec<u8>, cp: u32) {
    if let Some(ch) = char::from_u32(cp) {
        out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
    }
}

/// Acceptance test for a stack — mirrors `pda_is_accepting`.
fn pda_is_accepting(nodes: &[Node], stack: &Stack) -> bool {
    if stack.is_empty() {
        return true;
    }
    if stack.len() != 1 {
        return false;
    }
    let Some(f) = stack.last() else {
        return false;
    };
    match f.kind {
        FrameKind::Num => {
            let Some(node) = nodes.get(f.node_id) else {
                return false;
            };
            num_can_terminate(f.num_phase) && num_value_satisfies(node, &f.num_buf)
        }
        FrameKind::EnumLit => {
            let Some(node) = nodes.get(f.node_id) else {
                return false;
            };
            node.enum_literals
                .iter()
                .any(|lit| lit.as_bytes() == f.enum_buf.as_slice())
        }
        _ => false,
    }
}

/// Unescape the JSON string body `raw` (a raw, possibly escaped, byte string)
/// into `decoded`. Mirrors the reference's `unescape_json_string`.
fn unescape_json_string(bytes: &[u8]) -> Option<String> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        if c != b'\\' {
            out.push(c);
            i += 1;
            continue;
        }
        if i + 1 >= bytes.len() {
            return None;
        }
        let esc = bytes[i + 1];
        i += 2;
        match esc {
            b'"' => out.push(b'"'),
            b'\\' => out.push(b'\\'),
            b'/' => out.push(b'/'),
            b'b' => out.push(0x08),
            b'f' => out.push(0x0C),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'u' => {
                if i + 4 > bytes.len() {
                    return None;
                }
                let mut u1: u16 = 0;
                for _ in 0..4 {
                    let hc = bytes[i];
                    if !is_hex(hc) {
                        return None;
                    }
                    u1 = u1 << 4 | hex_val(hc);
                    i += 1;
                }
                if (0xDC00..=0xDFFF).contains(&u1) {
                    return None;
                }
                if (0xD800..=0xDBFF).contains(&u1) {
                    if i + 6 > bytes.len() || bytes[i + 1] != b'\\' || bytes[i + 2] != b'u' {
                        return None;
                    }
                    i += 2;
                    let mut u2: u16 = 0;
                    for _ in 0..4 {
                        let hc = bytes[i];
                        if !is_hex(hc) {
                            return None;
                        }
                        u2 = u2 << 4 | hex_val(hc);
                        i += 1;
                    }
                    if !(0xDC00..=0xDFFF).contains(&u2) {
                        return None;
                    }
                    let cp = 0x10000u32 + ((u32::from(u1 - 0xD800) << 10) | u32::from(u2 - 0xDC00));
                    append_utf8(&mut out, cp);
                } else {
                    append_utf8(&mut out, u32::from(u1));
                }
            }
            _ => return None,
        }
    }
    String::from_utf8(out).ok()
}

// ─────────────── object property helpers ───────────────

fn prop_is_seen(words: &[u64], idx: usize) -> bool {
    let w = idx >> 6;
    w < words.len() && ((words[w] >> (idx & 63)) & 1) != 0
}

fn prop_mark_seen(words: &mut Vec<u64>, idx: usize) {
    let w = idx >> 6;
    if w >= words.len() {
        words.resize(w + 1, 0);
    }
    words[w] |= 1u64 << (idx & 63);
}

fn obj_required_satisfied(node: &Node, words: &[u64], seen_prop_count: usize) -> bool {
    let seen_i64 = i64::try_from(seen_prop_count).unwrap_or(i64::MAX);
    if seen_i64 < node.min_properties {
        return false;
    }
    for (i, pd) in node.props.iter().enumerate() {
        if pd.required && !prop_is_seen(words, i) {
            return false;
        }
    }
    true
}

fn obj_has_remaining_key(node: &Node, words: &[u64], seen_prop_count: usize) -> bool {
    let seen_i64 = i64::try_from(seen_prop_count).unwrap_or(i64::MAX);
    if node.max_properties >= 0 && seen_i64 >= node.max_properties {
        return false;
    }
    if node.additional_properties {
        return true;
    }
    for i in 0..node.props.len() {
        if !prop_is_seen(words, i) {
            return true;
        }
    }
    false
}

// ─────────────── steps (branching-machine style) ───────────────

fn string_step(stack: &mut Stack, nodes: &[Node], c: u8, out: &mut Vec<Stack>) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::StrBody {
        return false;
    }
    let node_id = frame.node_id;
    let Some(node) = nodes.get(node_id) else {
        return false;
    };
    let max_len = node.max_length;
    let min_len = node.min_length;
    let mut local = frame.clone();

    let mut completed_char = false;
    let mut closed_quote = false;
    if !step_string_byte(
        &mut local,
        c,
        max_len,
        &mut completed_char,
        &mut closed_quote,
    ) {
        return false;
    }
    if closed_quote {
        let str_len = i64::try_from(local.str_len).unwrap_or(i64::MAX);
        if str_len < min_len.max(0) {
            return false;
        }
        stack.pop();
        out.push(stack.clone());
        return true;
    }
    if completed_char {
        local.str_len += 1;
    }
    if let Some(slot) = stack.last_mut() {
        *slot = local;
    }
    out.push(stack.clone());
    true
}

// Every caller of `step_machine` (and of the redispatch helpers below) passes
// a disposable copy of the branch stack: a rejected transition discards that
// copy. The number helpers therefore mutate the top frame in place instead of
// cloning it, which keeps a rejected byte from paying for several heap
// allocations (the number buffer is a `String`).

fn num_push(stack: &mut Stack, node: &Node, c: u8, phase: NumPhase, out: &mut Vec<Stack>) -> bool {
    let Some(frame) = stack.last_mut() else {
        return false;
    };
    // A sign, a dot or an exponent mark needs a digit after it: without room
    // for that digit the number could not be finished.
    let needs_digit = !matches!(
        phase,
        NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
    );
    if frame.num_buf.len() + usize::from(needs_digit) >= MAX_NUM_LEN {
        return false;
    }
    // With bounds, plain decimal notation only: whether `1e` or `0.000` can
    // still reach the bounds would depend on how many bytes are left.
    if matches!(phase, NumPhase::AfterExp) && has_numeric_bounds(node) {
        return false;
    }
    frame.num_buf.push(c as char);
    if !num_prefix_can_satisfy(node, &frame.num_buf) {
        return false;
    }
    frame.num_phase = phase;
    out.push(stack.clone());
    true
}

fn num_finish_and_redispatch(
    stack: &mut Stack,
    nodes: &[Node],
    node: &Node,
    c: u8,
    out: &mut Vec<Stack>,
    allow_empty_ws: bool,
) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if !num_value_satisfies(node, &frame.num_buf) {
        return false;
    }
    stack.pop();
    step_machine(stack, nodes, c, out, allow_empty_ws)
}

fn number_step(
    stack: &mut Stack,
    nodes: &[Node],
    c: u8,
    out: &mut Vec<Stack>,
    allow_empty_ws: bool,
) -> bool {
    let (node_id, integer_only, phase) = {
        let Some(frame) = stack.last() else {
            return false;
        };
        if frame.kind != FrameKind::Num {
            return false;
        }
        (frame.node_id, frame.integer_only, frame.num_phase)
    };
    let Some(node) = nodes.get(node_id) else {
        return false;
    };

    match phase {
        NumPhase::AfterMinus => {
            if c == b'0' {
                return num_push(stack, node, c, NumPhase::Zero, out);
            }
            if (b'1'..=b'9').contains(&c) {
                return num_push(stack, node, c, NumPhase::IntDigits, out);
            }
            false
        }
        NumPhase::Zero => {
            if !integer_only && c == b'.' {
                return num_push(stack, node, c, NumPhase::AfterDot, out);
            }
            if !integer_only && (c == b'e' || c == b'E') {
                return num_push(stack, node, c, NumPhase::AfterExp, out);
            }
            num_finish_and_redispatch(stack, nodes, node, c, out, allow_empty_ws)
        }
        NumPhase::IntDigits => {
            if is_digit(c) {
                return num_push(stack, node, c, NumPhase::IntDigits, out);
            }
            if !integer_only && c == b'.' {
                return num_push(stack, node, c, NumPhase::AfterDot, out);
            }
            if !integer_only && (c == b'e' || c == b'E') {
                return num_push(stack, node, c, NumPhase::AfterExp, out);
            }
            num_finish_and_redispatch(stack, nodes, node, c, out, allow_empty_ws)
        }
        NumPhase::AfterDot => {
            if is_digit(c) {
                return num_push(stack, node, c, NumPhase::FracDigits, out);
            }
            false
        }
        NumPhase::FracDigits => {
            if is_digit(c) {
                return num_push(stack, node, c, NumPhase::FracDigits, out);
            }
            if c == b'e' || c == b'E' {
                return num_push(stack, node, c, NumPhase::AfterExp, out);
            }
            num_finish_and_redispatch(stack, nodes, node, c, out, allow_empty_ws)
        }
        NumPhase::AfterExp => {
            if c == b'+' || c == b'-' {
                return num_push(stack, node, c, NumPhase::AfterExpSign, out);
            }
            if is_digit(c) {
                return num_push(stack, node, c, NumPhase::ExpDigits, out);
            }
            false
        }
        NumPhase::AfterExpSign => {
            if is_digit(c) {
                return num_push(stack, node, c, NumPhase::ExpDigits, out);
            }
            false
        }
        NumPhase::ExpDigits => {
            if is_digit(c) {
                return num_push(stack, node, c, NumPhase::ExpDigits, out);
            }
            num_finish_and_redispatch(stack, nodes, node, c, out, allow_empty_ws)
        }
    }
}

fn literal_step(stack: &mut Stack, c: u8, out: &mut Vec<Stack>) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::Literal {
        return false;
    }
    let lit: &str = frame.lit;
    let lit_pos = frame.lit_pos;
    let Some(&expected) = lit.as_bytes().get(lit_pos) else {
        return false;
    };
    if expected != c {
        return false;
    }
    let mut new_frame = frame.clone();
    new_frame.lit_pos += 1;
    let done = new_frame.lit_pos == lit.len();
    if let Some(slot) = stack.last_mut() {
        *slot = new_frame;
    }
    if done {
        stack.pop();
    }
    out.push(stack.clone());
    true
}

fn enum_step(
    stack: &mut Stack,
    nodes: &[Node],
    c: u8,
    out: &mut Vec<Stack>,
    allow_empty_ws: bool,
) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::EnumLit {
        return false;
    }
    let node_id = frame.node_id;
    let Some(node) = nodes.get(node_id) else {
        return false;
    };
    let mut next = frame.enum_buf.clone();
    next.push(c);
    let mut matched_exact = false;
    let mut matched_longer = false;
    let mut numeric_exact = false;
    for lit in &node.enum_literals {
        if lit.as_bytes() == next.as_slice() {
            matched_exact = true;
            if !lit.is_empty() && (lit.as_bytes()[0] == b'-' || is_digit(lit.as_bytes()[0])) {
                numeric_exact = true;
            }
        } else if lit.len() > next.len() && lit.as_bytes()[..next.len()] == *next.as_slice() {
            matched_longer = true;
        }
    }
    if matched_exact || matched_longer {
        if matched_exact && !matched_longer && !numeric_exact {
            stack.pop();
        } else if let Some(slot) = stack.last_mut() {
            slot.enum_buf = next;
        }
        out.push(stack.clone());
        return true;
    }
    let mut cur_exact = false;
    for lit in &node.enum_literals {
        if lit.as_bytes() == frame.enum_buf.as_slice() {
            cur_exact = true;
            break;
        }
    }
    if cur_exact {
        stack.pop();
        return step_machine(stack, nodes, c, out, allow_empty_ws);
    }
    false
}

fn obj_first_or_end_step(stack: &mut Stack, nodes: &[Node], c: u8, out: &mut Vec<Stack>) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::ObjFirstOrEnd {
        return false;
    }
    if is_json_ws(c) {
        out.push(stack.clone());
        return true;
    }
    let node_id = frame.node_id;
    let Some(node) = nodes.get(node_id) else {
        return false;
    };
    if c == b'}' {
        if !obj_required_satisfied(node, &frame.seen_prop_words, frame.seen_prop_count) {
            return false;
        }
        stack.pop();
        out.push(stack.clone());
        return true;
    }
    if c == b'"' {
        if !obj_has_remaining_key(node, &frame.seen_prop_words, frame.seen_prop_count) {
            return false;
        }
        let mut f = frame.clone();
        f.kind = FrameKind::ObjKeyStr;
        f.key_buf.clear();
        f.in_escape = false;
        f.expect_low_surrogate = false;
        f.uni_rem = 0;
        f.utf8_rem = 0;
        f.str_len = 0;
        if let Some(slot) = stack.last_mut() {
            *slot = f;
        }
        out.push(stack.clone());
        return true;
    }
    false
}

fn obj_next_key_step(stack: &mut Stack, nodes: &[Node], c: u8, out: &mut Vec<Stack>) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::ObjNextKey {
        return false;
    }
    if is_json_ws(c) {
        out.push(stack.clone());
        return true;
    }
    if c == b'"' {
        let node_id = frame.node_id;
        let Some(node) = nodes.get(node_id) else {
            return false;
        };
        if !obj_has_remaining_key(node, &frame.seen_prop_words, frame.seen_prop_count) {
            return false;
        }
        let mut f = frame.clone();
        f.kind = FrameKind::ObjKeyStr;
        f.key_buf.clear();
        f.in_escape = false;
        f.expect_low_surrogate = false;
        f.uni_rem = 0;
        f.utf8_rem = 0;
        f.str_len = 0;
        if let Some(slot) = stack.last_mut() {
            *slot = f;
        }
        out.push(stack.clone());
        return true;
    }
    false
}

fn obj_key_str_step(stack: &mut Stack, nodes: &[Node], c: u8, out: &mut Vec<Stack>) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::ObjKeyStr {
        return false;
    }
    let node_id = frame.node_id;
    let Some(node) = nodes.get(node_id) else {
        return false;
    };
    let additional = node.additional_properties;
    if additional {
        // Proper string handling — escapes, surrogates, UTF-8 validation.
        let props = node.props.clone();
        let additional_node_id = node.additional_node_id;
        let mut local = frame.clone();
        let mut completed_char = false;
        let mut closed_quote = false;
        if !step_string_byte(&mut local, c, -1, &mut completed_char, &mut closed_quote) {
            return false;
        }
        if closed_quote {
            let Some(decoded_key) = unescape_json_string(&local.key_buf) else {
                return false;
            };
            if local.seen_keys.iter().any(|k| k == &decoded_key) {
                return false;
            }
            let keys = Arc::make_mut(&mut local.seen_keys);
            keys.push(decoded_key.clone());
            keys.sort();
            let mut val_node = additional_node_id;
            for (i, pd) in props.iter().enumerate() {
                if pd.name == decoded_key {
                    prop_mark_seen(&mut local.seen_prop_words, i);
                    val_node = pd.node_id;
                    break;
                }
            }
            local.seen_prop_count += 1;
            local.val_node_id = val_node;
            local.kind = FrameKind::ObjColon;
            local.key_buf.clear();
            local.in_escape = false;
            local.expect_low_surrogate = false;
            local.uni_rem = 0;
            local.utf8_rem = 0;
            if let Some(slot) = stack.last_mut() {
                *slot = local;
            }
            out.push(stack.clone());
            return true;
        }
        if completed_char {
            local.str_len += 1;
        }
        local.key_buf.push(c);
        if let Some(slot) = stack.last_mut() {
            *slot = local;
        }
        out.push(stack.clone());
        return true;
    }
    // Non-additional path: prefix match on raw key bytes.
    let props = node.props.clone();
    if c == b'"' {
        for (i, pd) in props.iter().enumerate() {
            if prop_is_seen(&frame.seen_prop_words, i) {
                continue;
            }
            if pd.json_escaped.as_bytes() == frame.key_buf.as_slice() {
                let mut f = frame.clone();
                prop_mark_seen(&mut f.seen_prop_words, i);
                f.seen_prop_count += 1;
                f.val_node_id = pd.node_id;
                f.kind = FrameKind::ObjColon;
                f.key_buf.clear();
                if let Some(slot) = stack.last_mut() {
                    *slot = f;
                }
                out.push(stack.clone());
                return true;
            }
        }
        return false;
    }
    let mut f = frame.clone();
    f.key_buf.push(c);
    let any_prefix = props.iter().enumerate().any(|(i, pd)| {
        !prop_is_seen(&f.seen_prop_words, i)
            && pd.json_escaped.len() >= f.key_buf.len()
            && pd.json_escaped.as_bytes()[..f.key_buf.len()] == *f.key_buf.as_slice()
    });
    if !any_prefix {
        return false;
    }
    if let Some(slot) = stack.last_mut() {
        *slot = f;
    }
    out.push(stack.clone());
    true
}

fn obj_colon_step(stack: &mut Stack, _nodes: &[Node], c: u8, out: &mut Vec<Stack>) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::ObjColon {
        return false;
    }
    if is_json_ws(c) {
        out.push(stack.clone());
        return true;
    }
    if c == b':' {
        let vnode = frame.val_node_id;
        let mut f = frame.clone();
        f.kind = FrameKind::ObjCommaOrEnd;
        if let Some(slot) = stack.last_mut() {
            *slot = f;
        }
        stack.push(Frame::new(FrameKind::Value, vnode));
        out.push(stack.clone());
        return true;
    }
    false
}

fn obj_comma_or_end_step(stack: &mut Stack, nodes: &[Node], c: u8, out: &mut Vec<Stack>) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::ObjCommaOrEnd {
        return false;
    }
    if is_json_ws(c) {
        out.push(stack.clone());
        return true;
    }
    let node_id = frame.node_id;
    let Some(node) = nodes.get(node_id) else {
        return false;
    };
    if c == b'}' {
        if !obj_required_satisfied(node, &frame.seen_prop_words, frame.seen_prop_count) {
            return false;
        }
        stack.pop();
        out.push(stack.clone());
        return true;
    }
    if c == b',' {
        if !obj_has_remaining_key(node, &frame.seen_prop_words, frame.seen_prop_count) {
            return false;
        }
        let mut f = frame.clone();
        f.kind = FrameKind::ObjNextKey;
        if let Some(slot) = stack.last_mut() {
            *slot = f;
        }
        out.push(stack.clone());
        return true;
    }
    false
}

fn arr_first_or_end_step(
    stack: &mut Stack,
    nodes: &[Node],
    c: u8,
    out: &mut Vec<Stack>,
    allow_empty_ws: bool,
) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::ArrFirstOrEnd {
        return false;
    }
    if is_json_ws(c) {
        out.push(stack.clone());
        return true;
    }
    let node_id = frame.node_id;
    let Some(node) = nodes.get(node_id) else {
        return false;
    };
    if c == b']' {
        if node.min_items > 0 {
            return false;
        }
        stack.pop();
        out.push(stack.clone());
        return true;
    }
    if node.max_items >= 0 && node.max_items == 0 {
        return false;
    }
    let item_node_id = node.item_node_id;
    let mut f = frame.clone();
    f.arr_count = 1;
    f.kind = FrameKind::ArrCommaOrEnd;
    if let Some(slot) = stack.last_mut() {
        *slot = f;
    }
    stack.push(Frame::new(FrameKind::Value, item_node_id));
    start_value_on_byte(stack, nodes, item_node_id, c, out, allow_empty_ws)
}

fn arr_next_val_step(
    stack: &mut Stack,
    nodes: &[Node],
    c: u8,
    out: &mut Vec<Stack>,
    allow_empty_ws: bool,
) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::ArrNextVal {
        return false;
    }
    if is_json_ws(c) {
        out.push(stack.clone());
        return true;
    }
    let node_id = frame.node_id;
    let Some(node) = nodes.get(node_id) else {
        return false;
    };
    let item_node_id = node.item_node_id;
    let mut f = frame.clone();
    f.arr_count += 1;
    f.kind = FrameKind::ArrCommaOrEnd;
    if let Some(slot) = stack.last_mut() {
        *slot = f;
    }
    stack.push(Frame::new(FrameKind::Value, item_node_id));
    start_value_on_byte(stack, nodes, item_node_id, c, out, allow_empty_ws)
}

fn arr_comma_or_end_step(stack: &mut Stack, nodes: &[Node], c: u8, out: &mut Vec<Stack>) -> bool {
    let Some(frame) = stack.last() else {
        return false;
    };
    if frame.kind != FrameKind::ArrCommaOrEnd {
        return false;
    }
    if is_json_ws(c) {
        out.push(stack.clone());
        return true;
    }
    let node_id = frame.node_id;
    let Some(node) = nodes.get(node_id) else {
        return false;
    };
    let arr_count = i64::try_from(frame.arr_count).unwrap_or(i64::MAX);
    if c == b']' {
        if arr_count < node.min_items {
            return false;
        }
        stack.pop();
        out.push(stack.clone());
        return true;
    }
    if c == b',' {
        if node.max_items >= 0 && arr_count >= node.max_items {
            return false;
        }
        let mut f = frame.clone();
        f.kind = FrameKind::ArrNextVal;
        if let Some(slot) = stack.last_mut() {
            *slot = f;
        }
        out.push(stack.clone());
        return true;
    }
    false
}

// ───────────────── numeric internals ─────────────────

fn num_can_terminate(phase: NumPhase) -> bool {
    matches!(
        phase,
        NumPhase::Zero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
    )
}

fn decimal_from_digits(negative: bool, digits: &str) -> Option<Decimal> {
    let trimmed = digits.trim_start_matches('0');
    let trimmed = if trimmed.is_empty() { "0" } else { trimmed };
    let text = if negative && trimmed != "0" {
        format!("-{trimmed}")
    } else {
        trimmed.to_string()
    };
    Decimal::parse(&text).ok()
}

fn int_magnitude_increment(digits: &str) -> String {
    let mut v: Vec<u8> = digits.bytes().collect();
    for i in (0..v.len()).rev() {
        if v[i] == b'9' {
            v[i] = b'0';
        } else {
            v[i] += 1;
            return v.iter().map(|&b| b as char).collect();
        }
    }
    let mut out = vec![b'1'];
    out.append(&mut v);
    out.iter().map(|&b| b as char).collect()
}

fn int_magnitude_decrement(digits: &str) -> String {
    let mut v: Vec<u8> = digits.bytes().collect();
    for i in (0..v.len()).rev() {
        if v[i] == b'0' {
            v[i] = b'9';
        } else {
            v[i] -= 1;
            let mut start = 0usize;
            while start < v.len() && v[start] == b'0' {
                start += 1;
            }
            if start == v.len() {
                return "0".to_string();
            }
            v.drain(..start);
            return v.iter().map(|&b| b as char).collect();
        }
    }
    "0".to_string()
}

fn decimal_ceil(d: &Decimal) -> Option<Decimal> {
    if d.exponent() >= 0 {
        return Some(d.clone());
    }
    let len = i64::try_from(d.digits().len()).unwrap_or(i64::MAX);
    let shift = len + d.exponent();
    let ip_len = usize::try_from(shift.max(0))
        .unwrap_or(0)
        .min(d.digits().len());
    let ip = &d.digits()[..ip_len];
    let frac = &d.digits()[ip_len..];
    let has_nz = frac.bytes().any(|b| b != b'0');
    let mut magnitude = ip.trim_start_matches('0').to_string();
    if magnitude.is_empty() {
        if has_nz && !d.is_negative() {
            // Fraction with no integer part and positive sign: ceil is 1
            magnitude = "1".to_string();
        } else {
            // 0.x negative: ceil is 0 (or 0.999... negative → 0)
            magnitude = "0".to_string();
        }
        return decimal_from_digits(false, &magnitude);
    }
    if has_nz && !d.is_negative() {
        magnitude = int_magnitude_increment(&magnitude);
    }
    decimal_from_digits(d.is_negative(), &magnitude)
}

fn decimal_floor(d: &Decimal) -> Option<Decimal> {
    if d.exponent() >= 0 {
        return Some(d.clone());
    }
    let len = i64::try_from(d.digits().len()).unwrap_or(i64::MAX);
    let shift = len + d.exponent();
    let ip_len = usize::try_from(shift.max(0))
        .unwrap_or(0)
        .min(d.digits().len());
    let ip = &d.digits()[..ip_len];
    let frac = &d.digits()[ip_len..];
    let has_nz = frac.bytes().any(|b| b != b'0');
    let mut magnitude = ip.trim_start_matches('0').to_string();
    if magnitude.is_empty() {
        // Fraction with no integer part: floor is 0 (positive) or -1 (negative)
        if has_nz && d.is_negative() {
            return decimal_from_digits(true, "1");
        }
        return decimal_from_digits(false, "0");
    }
    if has_nz && d.is_negative() {
        magnitude = int_magnitude_increment(&magnitude);
    }
    decimal_from_digits(d.is_negative(), &magnitude)
}

fn decimal_increment(d: &Decimal) -> Option<Decimal> {
    // `Decimal` keeps no trailing zeros: 20 is the digits "2" with exponent 1.
    let zeros = usize::try_from(d.exponent()).ok()?; // `None`: not integral
    let full = format!("{}{}", d.digits(), "0".repeat(zeros));
    let mag = full.trim_start_matches('0');
    let mag = if mag.is_empty() { "0" } else { mag };
    if d.is_negative() {
        if mag == "1" {
            return decimal_from_digits(false, "0");
        }
        let new_mag = int_magnitude_decrement(mag);
        return decimal_from_digits(true, &new_mag);
    }
    let new_mag = if mag == "0" {
        "1".to_string()
    } else {
        int_magnitude_increment(mag)
    };
    decimal_from_digits(false, &new_mag)
}

fn decimal_decrement(d: &Decimal) -> Option<Decimal> {
    // `Decimal` keeps no trailing zeros: 20 is the digits "2" with exponent 1.
    let zeros = usize::try_from(d.exponent()).ok()?; // `None`: not integral
    let full = format!("{}{}", d.digits(), "0".repeat(zeros));
    let mag = full.trim_start_matches('0');
    let mag = if mag.is_empty() { "0" } else { mag };
    if d.is_negative() {
        let new_mag = int_magnitude_increment(mag);
        return decimal_from_digits(true, &new_mag);
    }
    if mag == "0" {
        return decimal_from_digits(true, "1");
    }
    let new_mag = int_magnitude_decrement(mag);
    decimal_from_digits(false, &new_mag)
}

/// Compute effective integer bounds using the reference's rounding rules.
fn compute_integer_bounds(
    minimum: Option<&Decimal>,
    maximum: Option<&Decimal>,
    exclusive_minimum: Option<&Decimal>,
    exclusive_maximum: Option<&Decimal>,
) -> (Option<Decimal>, Option<Decimal>) {
    let mut eff_lo: Option<Decimal> = None;
    let mut eff_hi: Option<Decimal> = None;
    if let Some(m) = minimum
        && let Some(v) = decimal_ceil(m)
    {
        eff_lo = Some(match eff_lo {
            Some(cur) => cur.max(v),
            None => v,
        });
    }
    if let Some(x) = exclusive_minimum
        && let Some(f) = decimal_floor(x)
        && let Some(v) = decimal_increment(&f)
    {
        eff_lo = Some(match eff_lo {
            Some(cur) => cur.max(v),
            None => v,
        });
    }
    if let Some(m) = maximum
        && let Some(v) = decimal_floor(m)
    {
        eff_hi = Some(match eff_hi {
            Some(cur) => cur.min(v),
            None => v,
        });
    }
    if let Some(x) = exclusive_maximum
        && let Some(c) = decimal_ceil(x)
        && let Some(v) = decimal_decrement(&c)
    {
        eff_hi = Some(match eff_hi {
            Some(cur) => cur.min(v),
            None => v,
        });
    }
    (eff_lo, eff_hi)
}

fn has_numeric_bounds(node: &Node) -> bool {
    node.minimum.is_some()
        || node.maximum.is_some()
        || node.exclusive_minimum.is_some()
        || node.exclusive_maximum.is_some()
}

fn num_prefix_can_satisfy(node: &Node, buf: &str) -> bool {
    if !has_numeric_bounds(node) {
        return true;
    }
    if buf.is_empty() {
        return true;
    }
    if node.kind == NodeKind::Integer {
        return integer_prefix_check(node, buf);
    }
    number_prefix_check(node, buf)
}

/// A bounded `number` is written in plain decimal notation with at most this
/// many integer digits. The schema compiler refuses bounds with more digits
/// than this on either side of the decimal point.
pub(crate) const MAX_BOUNDED_NUM_DIGITS: usize = 40;

/// Fraction digits a bounded `number` may carry: one more than its bounds
/// carry, and at least what a double needs.
fn bounded_frac_limit(node: &Node) -> usize {
    let of = |d: &Option<Decimal>| {
        d.as_ref()
            .map_or(0, |d| usize::try_from(-d.exponent()).unwrap_or(0))
    };
    let most = of(&node.minimum)
        .max(of(&node.maximum))
        .max(of(&node.exclusive_minimum))
        .max(of(&node.exclusive_maximum));
    (most + 1).max(17)
}

/// One end of an interval of values: the value and whether it belongs.
type EndRef<'a> = Option<(&'a Decimal, bool)>;

/// The tighter lower end of two (`None` is unbounded).
fn tighter_low<'a>(a: EndRef<'a>, b: EndRef<'a>) -> EndRef<'a> {
    match (a, b) {
        (Some(a), Some(b)) => Some(match a.0.cmp(b.0) {
            std::cmp::Ordering::Greater => a,
            std::cmp::Ordering::Less => b,
            std::cmp::Ordering::Equal => (a.0, a.1 && b.1),
        }),
        (a, b) => a.or(b),
    }
}

/// The tighter upper end of two (`None` is unbounded).
fn tighter_high<'a>(a: EndRef<'a>, b: EndRef<'a>) -> EndRef<'a> {
    match (a, b) {
        (Some(a), Some(b)) => Some(match a.0.cmp(b.0) {
            std::cmp::Ordering::Less => a,
            std::cmp::Ordering::Greater => b,
            std::cmp::Ordering::Equal => (a.0, a.1 && b.1),
        }),
        (a, b) => a.or(b),
    }
}

/// The values a bounded `integer` or `number` node admits, as an interval
/// (computed once per node by the schema compiler). For an `integer` the
/// ends are the first and last integer inside the bounds.
pub(crate) fn node_num_range(node: &Node) -> NumRange {
    let end = |d: Option<&Decimal>, inclusive: bool| {
        d.map(|d| NumEnd {
            value: d.clone(),
            inclusive,
        })
    };
    if node.kind == NodeKind::Integer {
        let (low, high) = compute_integer_bounds(
            node.minimum.as_ref(),
            node.maximum.as_ref(),
            node.exclusive_minimum.as_ref(),
            node.exclusive_maximum.as_ref(),
        );
        return (end(low.as_ref(), true), end(high.as_ref(), true));
    }
    let pick = |inclusive: &Option<Decimal>, exclusive: &Option<Decimal>, low: bool| {
        let a = inclusive.as_ref().map(|d| (d, true));
        let b = exclusive.as_ref().map(|d| (d, false));
        let best = if low {
            tighter_low(a, b)
        } else {
            tighter_high(a, b)
        };
        best.and_then(|(d, inclusive)| end(Some(d), inclusive))
    };
    (
        pick(&node.minimum, &node.exclusive_minimum, true),
        pick(&node.maximum, &node.exclusive_maximum, false),
    )
}

/// Whether `range` holds a value whose magnitude lies in `[low, high)`
/// (`low` alone when `high` is the same text, unbounded above when `high`
/// is `None`), with the sign `negative`.
fn magnitudes_meet(range: &NumRange, negative: bool, low: &str, high: Option<&str>) -> bool {
    let parse = |digits: &str| {
        if negative {
            Decimal::parse(&format!("-{digits}")).ok()
        } else {
            Decimal::parse(digits).ok()
        }
    };
    let Some(near) = parse(low) else {
        return false;
    };
    let point = high == Some(low);
    let far = match high {
        Some(_) if point => Some(near.clone()),
        Some(h) => match parse(h) {
            Some(v) => Some(v),
            None => return false,
        },
        None => None,
    };
    let near = Some((&near, true));
    let far = far.as_ref().map(|d| (d, point));
    // Magnitudes [low, high) are the values [low, high), or (-high, -low].
    let (set_low, set_high) = if negative { (far, near) } else { (near, far) };
    let range_low = range.0.as_ref().map(|e| (&e.value, e.inclusive));
    let range_high = range.1.as_ref().map(|e| (&e.value, e.inclusive));
    match (
        tighter_low(set_low, range_low),
        tighter_high(set_high, range_high),
    ) {
        (Some(l), Some(h)) => match l.0.cmp(h.0) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Equal => l.1 && h.1,
            std::cmp::Ordering::Greater => false,
        },
        _ => true,
    }
}

/// Whether integer digits `digits` (no leading zero), possibly followed by
/// more digits up to [`MAX_BOUNDED_NUM_DIGITS`] in all, can reach `range`:
/// with `k` more digits the magnitude lies in `[v*10^k, (v+1)*10^k)`.
fn integer_digits_meet(range: &NumRange, negative: bool, digits: &str) -> bool {
    let next = int_magnitude_increment(digits);
    // The bound nearer to zero on this side has `d` integer digits: with
    // fewer digits in all the magnitude stays below it, so start there.
    let near = if negative { &range.1 } else { &range.0 };
    let near_digits = near.as_ref().map_or(0, |end| {
        let d = &end.value;
        if d.is_negative() == negative {
            let len = i64::try_from(d.digits().len()).unwrap_or(i64::MAX);
            usize::try_from(len.saturating_add(d.exponent())).unwrap_or(0)
        } else {
            0
        }
    });
    let skip = near_digits
        .saturating_sub(digits.len())
        .min(MAX_BOUNDED_NUM_DIGITS.saturating_sub(digits.len()));
    let mut zeros = "0".repeat(skip);
    for _ in digits.len() + skip..=MAX_BOUNDED_NUM_DIGITS {
        let low = format!("{digits}{zeros}");
        if magnitudes_meet(range, negative, &low, Some(&format!("{next}{zeros}"))) {
            return true;
        }
        // More digits only move further from zero: stop once nothing at or
        // beyond this magnitude is inside the range.
        if !magnitudes_meet(range, negative, &low, None) {
            return false;
        }
        zeros.push('0');
    }
    false
}

/// Whether a bounded `integer` that starts with `buf` can still be finished
/// inside its bounds, with at most [`MAX_BOUNDED_NUM_DIGITS`] digits.
fn integer_prefix_check(node: &Node, buf: &str) -> bool {
    let range = &node.num_range;
    let (negative, digits) = match buf.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, buf),
    };
    if digits.is_empty() {
        return magnitudes_meet(range, negative, "0", None);
    }
    if digits.len() > MAX_BOUNDED_NUM_DIGITS {
        return false;
    }
    if digits == "0" {
        return magnitudes_meet(range, negative, "0", Some("0"));
    }
    integer_digits_meet(range, negative, digits)
}

/// Whether a bounded `number` that starts with `buf` can still be finished
/// inside its bounds. Plain decimal notation only (no exponent), at most
/// [`MAX_BOUNDED_NUM_DIGITS`] integer digits and [`bounded_frac_limit`]
/// fraction digits, so the answer never depends on how many bytes are left:
/// every prefix this accepts has a completion within those limits.
///
/// The values reachable from a prefix form intervals of magnitudes. From
/// integer digits `v`: `[v, v+1)` with a fraction, or `[v*10^k, (v+1)*10^k)`
/// with `k` more integer digits. From `v` with `d` fraction digits:
/// `[v, v + 10^-d)`, or `v` alone at the fraction limit.
fn number_prefix_check(node: &Node, buf: &str) -> bool {
    let range = &node.num_range;
    let (negative, body) = match buf.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, buf),
    };
    if body.is_empty() {
        return magnitudes_meet(range, negative, "0", None);
    }
    let (int_part, frac_part) = match body.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (body, None),
    };
    if int_part.len() > MAX_BOUNDED_NUM_DIGITS {
        return false;
    }
    let Some(frac) = frac_part else {
        if int_part == "0" {
            return magnitudes_meet(range, negative, "0", Some("1"));
        }
        return integer_digits_meet(range, negative, int_part);
    };
    let limit = bounded_frac_limit(node);
    if frac.len() > limit {
        return false;
    }
    if frac.is_empty() {
        return magnitudes_meet(
            range,
            negative,
            int_part,
            Some(&int_magnitude_increment(int_part)),
        );
    }
    if frac.len() == limit {
        return magnitudes_meet(range, negative, body, Some(body));
    }
    let mut next = int_magnitude_increment(&format!("{int_part}{frac}"));
    next.insert(next.len() - frac.len(), '.');
    magnitudes_meet(range, negative, body, Some(&next))
}

fn num_value_satisfies(node: &Node, buf: &str) -> bool {
    if node.minimum.is_none()
        && node.maximum.is_none()
        && node.exclusive_minimum.is_none()
        && node.exclusive_maximum.is_none()
    {
        return true;
    }
    if buf.is_empty() {
        return false;
    }
    let Ok(value) = Decimal::parse(buf) else {
        return false;
    };
    decimal_satisfies_bounds(&value, node)
}

/// String body step — mirrors `step_string_byte`.
fn step_string_byte(
    frame: &mut Frame,
    c: u8,
    max_len: i64,
    completed_char: &mut bool,
    closed_quote: &mut bool,
) -> bool {
    *completed_char = false;
    *closed_quote = false;

    if frame.uni_rem > 0 {
        return step_escape_hex(frame, c, completed_char);
    }
    if frame.expect_low_surrogate {
        return step_expect_low_surrogate(frame, c);
    }
    if frame.in_escape {
        return step_in_escape(frame, c, completed_char);
    }
    if frame.utf8_rem > 0 {
        return step_utf8_continuation(frame, c, completed_char);
    }
    step_raw_byte(frame, c, max_len, completed_char, closed_quote)
}

/// Handle the `\uXXXX` escape digits in flight.
fn step_escape_hex(frame: &mut Frame, c: u8, completed_char: &mut bool) -> bool {
    if !is_hex(c) {
        return false;
    }
    frame.uni_val = frame.uni_val << 4 | hex_val(c);
    frame.uni_rem -= 1;
    if frame.uni_rem == 0 {
        if frame.expect_low_surrogate {
            if frame.uni_val < 0xDC00 || frame.uni_val > 0xDFFF {
                return false;
            }
            frame.expect_low_surrogate = false;
            *completed_char = true;
        } else {
            if frame.uni_val >= 0xDC00 && frame.uni_val <= 0xDFFF {
                return false;
            }
            if frame.uni_val >= 0xD800 && frame.uni_val <= 0xDBFF {
                frame.expect_low_surrogate = true;
            } else {
                *completed_char = true;
            }
        }
    }
    true
}

/// Handle the `\u` following a high surrogate.
fn step_expect_low_surrogate(frame: &mut Frame, c: u8) -> bool {
    if !frame.in_escape {
        if c != b'\\' {
            return false;
        }
        frame.in_escape = true;
        return true;
    }
    if c != b'u' {
        return false;
    }
    frame.in_escape = false;
    frame.uni_rem = 4;
    frame.uni_val = 0;
    true
}

/// Handle a byte in the escape state (`in_escape`).
fn step_in_escape(frame: &mut Frame, c: u8, completed_char: &mut bool) -> bool {
    if matches!(c, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
        frame.in_escape = false;
        *completed_char = true;
        return true;
    }
    if c == b'u' {
        frame.in_escape = false;
        frame.uni_rem = 4;
        frame.uni_val = 0;
        return true;
    }
    false
}

/// Handle a UTF-8 continuation byte in flight.
fn step_utf8_continuation(frame: &mut Frame, c: u8, completed_char: &mut bool) -> bool {
    if c < frame.utf8_min_next || c > frame.utf8_max_next {
        return false;
    }
    frame.utf8_rem -= 1;
    frame.utf8_min_next = 0x80;
    frame.utf8_max_next = 0xBF;
    if frame.utf8_rem == 0 {
        *completed_char = true;
    }
    true
}

/// Raw byte dispatch — close quote, escape, control, ASCII, UTF-8 lead bytes.
fn step_raw_byte(
    frame: &mut Frame,
    c: u8,
    max_len: i64,
    completed_char: &mut bool,
    closed_quote: &mut bool,
) -> bool {
    if c == b'"' {
        *closed_quote = true;
        return true;
    }
    if max_len >= 0 {
        let max = usize::try_from(max_len).unwrap_or(usize::MAX);
        if frame.str_len >= max {
            return false;
        }
    }
    if c == b'\\' {
        frame.in_escape = true;
        return true;
    }
    if c < 0x20 {
        return false;
    }
    if c < 0x80 {
        *completed_char = true;
        return true;
    }
    if (0xC2..=0xDF).contains(&c) {
        frame.utf8_rem = 1;
        frame.utf8_min_next = 0x80;
        frame.utf8_max_next = 0xBF;
        return true;
    }
    if c == 0xE0 {
        frame.utf8_rem = 2;
        frame.utf8_min_next = 0xA0;
        frame.utf8_max_next = 0xBF;
        return true;
    }
    if (0xE1..=0xEC).contains(&c) || (0xEE..=0xEF).contains(&c) {
        frame.utf8_rem = 2;
        frame.utf8_min_next = 0x80;
        frame.utf8_max_next = 0xBF;
        return true;
    }
    if c == 0xED {
        frame.utf8_rem = 2;
        frame.utf8_min_next = 0x80;
        frame.utf8_max_next = 0x9F;
        return true;
    }
    if c == 0xF0 {
        frame.utf8_rem = 3;
        frame.utf8_min_next = 0x90;
        frame.utf8_max_next = 0xBF;
        return true;
    }
    if (0xF1..=0xF3).contains(&c) {
        frame.utf8_rem = 3;
        frame.utf8_min_next = 0x80;
        frame.utf8_max_next = 0xBF;
        return true;
    }
    if c == 0xF4 {
        frame.utf8_rem = 3;
        frame.utf8_min_next = 0x80;
        frame.utf8_max_next = 0x8F;
        return true;
    }
    false
}

/// Stateless check used to precompute the plain-candidate mask for the
/// The minimum "remaining budget" (`max_length` minus current `str_len`) needed
/// for a quote-free, non-safe string candidate to be accepted, or `None`
/// when the token can never be accepted in a string body. Mirrors
/// `step_string_byte` with the pinned invariants of the unrestricted context.
/// A byte in the raw state requires `str_len + completed-before < max`; the
/// mask fast path accepts the token iff the remaining budget covers every
/// raw byte's requirement.
pub(crate) fn plain_candidate_min_budget(bytes: &[u8]) -> Option<usize> {
    candidate_min_budget(bytes, false)
}

/// The same for a token read right after a backslash inside a string body:
/// its first byte is the escaped character. A quote there does not close
/// the string; `None` when a later quote does, or when the token can never
/// be accepted.
pub(crate) fn escape_candidate_min_budget(bytes: &[u8]) -> Option<usize> {
    candidate_min_budget(bytes, true)
}

fn candidate_min_budget(bytes: &[u8], after_backslash: bool) -> Option<usize> {
    let mut frame = Frame::new(FrameKind::StrBody, 0);
    frame.in_escape = after_backslash;
    let mut completed_char = false;
    let mut closed_quote = false;
    let mut completed_chars = 0usize;
    let mut min_budget = 0usize;
    for &c in bytes {
        let raw = frame.uni_rem == 0
            && !frame.expect_low_surrogate
            && !frame.in_escape
            && frame.utf8_rem == 0;
        if !step_string_byte(&mut frame, c, -1, &mut completed_char, &mut closed_quote) {
            return None;
        }
        if closed_quote {
            return None; // quote-free candidates never close a string
        }
        if raw {
            let need = completed_chars + 1;
            if need > min_budget {
                min_budget = need;
            }
        }
        if completed_char {
            completed_chars += 1;
        }
    }
    Some(min_budget)
}

/// More literal continuations than this and the general path is used.
const MAX_LITERAL_RESTS: usize = 32;

/// What a walk over the live alternatives collects.
struct StringScan<'a> {
    /// The remaining bytes of the string literals in progress.
    literal_rests: &'a mut Vec<Vec<u8>>,
    /// Whether the string bodies seen so far have just read a backslash.
    after_backslash: Option<bool>,
}

/// What one live branch is, when all of it is inside a string.
enum StringAlt {
    /// A string body: the most permissive remaining codepoint budget among
    /// its in-flight union alternatives (`i64::MAX` without `max_length`).
    Body(i64),
    /// Only string literals in progress.
    Literal,
}

/// The remaining codepoint budget of one live branch's in-flight string-ish
/// context, or `None` when it is anything else. The remaining bytes of
/// literals in progress are pushed to `literal_rests`.
fn string_sub_budget(
    stack: &Stack,
    nodes: &[Node],
    scan: &mut StringScan<'_>,
) -> Option<StringAlt> {
    let frame = stack.last()?;
    if frame.expect_low_surrogate || frame.uni_rem != 0 || frame.utf8_rem != 0 {
        return None;
    }
    // A key of an object without additional properties is matched as a
    // literal, like an `enum` string: it reads no escape.
    let reads_escapes = match frame.kind {
        FrameKind::StrBody => true,
        FrameKind::ObjKeyStr => nodes.get(frame.node_id)?.additional_properties,
        _ => false,
    };
    if reads_escapes && *scan.after_backslash.get_or_insert(frame.in_escape) != frame.in_escape {
        return None;
    }
    match frame.kind {
        FrameKind::StrBody => {
            let node = nodes.get(frame.node_id)?;
            let max_len = node.max_length;
            if max_len < 0 {
                // minLength-bounded or fully unbounded: not length-limited.
                return Some(StringAlt::Body(i64::MAX));
            }
            let remaining = max_len - i64::try_from(frame.str_len).unwrap_or(i64::MAX);
            Some(StringAlt::Body(remaining))
        }
        FrameKind::ObjKeyStr => {
            let node = nodes.get(frame.node_id)?;
            if node.additional_properties {
                return Some(StringAlt::Body(i64::MAX));
            }
            // Declared names only: every byte accepted next is the next byte
            // of an unused name that starts with the bytes read, or the
            // quote that closes it.
            let seen = frame.key_buf.as_slice();
            let mut any = false;
            for (i, pd) in node.props.iter().enumerate() {
                let name = pd.json_escaped.as_bytes();
                if prop_is_seen(&frame.seen_prop_words, i) || !name.starts_with(seen) {
                    continue;
                }
                any = true;
                if scan.literal_rests.len() <= MAX_LITERAL_RESTS {
                    let mut rest = name[seen.len()..].to_vec();
                    rest.push(b'"');
                    scan.literal_rests.push(rest);
                }
            }
            any.then_some(StringAlt::Literal)
        }
        FrameKind::EnumLit => {
            // Only a string literal whose opening quote is consumed and
            // which is not complete yet: every byte it accepts next is the
            // next byte of one of its literals.
            let node = nodes.get(frame.node_id)?;
            let seen = frame.enum_buf.as_slice();
            if seen.first() != Some(&b'"') {
                return None;
            }
            let mut any = false;
            for lit in &node.enum_literals {
                let lit = lit.as_bytes();
                if lit == seen {
                    return None;
                }
                if lit.len() > seen.len() && lit.starts_with(seen) {
                    any = true;
                    if scan.literal_rests.len() <= MAX_LITERAL_RESTS {
                        scan.literal_rests.push(lit[seen.len()..].to_vec());
                    }
                }
            }
            any.then_some(StringAlt::Literal)
        }
        _ => None,
    }
}
