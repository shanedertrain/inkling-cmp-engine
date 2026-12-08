//! Grammar: compiles a `RawJson` schema (or "any JSON object" mode) into an
//! immutable node graph. Rejects unsupported keywords with an error naming the
//! keyword. No `f64` anywhere; all numeric constraints use [`Decimal`].
//!
//! Adapted from `atlas-ingine` `native/src/text/json_fsm.cpp` (Apache-2.0, Copyright 2026 satellitedown); see NOTICE.

use crate::decimal::Decimal;
use crate::json::RawJson;
use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::sync::Arc;

const MAX_DEPTH: usize = 64;
const MAX_NUM_LEN: usize = 128;

/// Input to [`Grammar::compile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format<'a> {
    /// Any JSON object (no constraints).
    JsonObject,
    /// A JSON Schema document, kept as raw text.
    JsonSchema(&'a str),
}

/// Error returned by [`Grammar::compile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaError {
    message: String,
    keyword: Option<String>,
}

impl SchemaError {
    fn new(message: impl Into<String>, keyword: Option<&str>) -> SchemaError {
        SchemaError {
            message: message.into(),
            keyword: keyword.map(str::to_string),
        }
    }

    /// The human-readable error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The offending schema keyword, when the error is tied to one.
    #[must_use]
    pub fn keyword(&self) -> Option<&str> {
        self.keyword.as_deref()
    }
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for SchemaError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodeKind {
    Any,
    Object,
    Array,
    String,
    Integer,
    Number,
    Boolean,
    Null,
    Enum,
    Union,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PropDef {
    pub(crate) name: String,
    pub(crate) json_escaped: String,
    pub(crate) node_id: usize,
    pub(crate) required: bool,
}

/// One end of the interval of values a bounded number node admits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NumEnd {
    pub(crate) value: Decimal,
    pub(crate) inclusive: bool,
}

/// Lower and upper end; `None` is unbounded.
pub(crate) type NumRange = (Option<NumEnd>, Option<NumEnd>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Node {
    pub(crate) kind: NodeKind,
    pub(crate) props: Vec<PropDef>,
    pub(crate) additional_properties: bool,
    pub(crate) additional_node_id: usize,
    pub(crate) min_properties: i64,
    pub(crate) max_properties: i64,
    pub(crate) item_node_id: usize,
    pub(crate) min_items: i64,
    pub(crate) max_items: i64,
    pub(crate) min_length: i64,
    pub(crate) max_length: i64,
    pub(crate) minimum: Option<Decimal>,
    pub(crate) maximum: Option<Decimal>,
    pub(crate) exclusive_minimum: Option<Decimal>,
    pub(crate) exclusive_maximum: Option<Decimal>,
    /// The interval the four bounds above leave (see
    /// `machine::node_num_range`), filled in when the node is stored.
    pub(crate) num_range: NumRange,
    pub(crate) enum_literals: Vec<String>,
    pub(crate) enum_values: Vec<RawJson>,
    pub(crate) union_nodes: Vec<usize>,
}

impl Node {
    pub(crate) fn any() -> Node {
        Node {
            kind: NodeKind::Any,
            props: Vec::new(),
            additional_properties: true,
            additional_node_id: 0,
            min_properties: 0,
            max_properties: -1,
            item_node_id: 0,
            min_items: 0,
            max_items: -1,
            min_length: 0,
            max_length: -1,
            minimum: None,
            maximum: None,
            exclusive_minimum: None,
            exclusive_maximum: None,
            num_range: (None, None),
            enum_literals: Vec::new(),
            enum_values: Vec::new(),
            union_nodes: Vec::new(),
        }
    }
}

/// An immutable compiled grammar. `Send + Sync`.
#[derive(Clone)]
pub struct Grammar {
    nodes: Arc<Vec<Node>>,
    root: usize,
}

// Keep the historical observable behaviour of the derived traits: the source
// is an internal cache for `Machine`, not part of grammar identity or output.
#[allow(clippy::missing_fields_in_debug)]
impl fmt::Debug for Grammar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Grammar")
            .field("nodes", &self.nodes)
            .field("root", &self.root)
            .finish()
    }
}

impl PartialEq for Grammar {
    fn eq(&self, other: &Grammar) -> bool {
        self.nodes == other.nodes && self.root == other.root
    }
}

impl Eq for Grammar {}

impl Grammar {
    /// Compiles the given [`Format`] into a [`Grammar`].
    ///
    /// # Errors
    /// Returns [`SchemaError`] naming the offending keyword on unsupported
    /// keywords, unresolved `$ref`s, unsatisfiable schemas, and limit
    /// violations. Never panics on any input.
    pub fn compile(format: Format<'_>) -> Result<Grammar, SchemaError> {
        match format {
            Format::JsonObject => {
                let mut builder = GraphBuilder { nodes: Vec::new() };
                builder.push_any_root();
                let object_id = builder.push_node(Node {
                    kind: NodeKind::Object,
                    min_properties: 0,
                    max_properties: -1,
                    additional_properties: true,
                    additional_node_id: 0,
                    ..Node::any()
                });
                Ok(Grammar {
                    nodes: Arc::new(builder.nodes),
                    root: object_id,
                })
            }
            Format::JsonSchema(text) => {
                let raw = RawJson::parse(text).map_err(|e| {
                    SchemaError::new(format!("invalid JSON schema: {}", e.message()), None)
                })?;
                let mut builder = GraphBuilder { nodes: Vec::new() };
                builder.push_any_root();
                let root = compile_node(&raw, &raw, 0, &mut builder)?;
                Ok(Grammar {
                    nodes: Arc::new(builder.nodes),
                    root,
                })
            }
        }
    }

    /// Shared handle to the compiled node graph, for arc-sharing with
    /// [`crate::machine::Machine`].
    pub(crate) fn nodes_arc(&self) -> Arc<Vec<Node>> {
        Arc::clone(&self.nodes)
    }

    /// Index of the root node in [`Grammar::nodes`].
    pub(crate) fn root(&self) -> usize {
        self.root
    }

    /// Total number of nodes in the compiled node graph (including the
    /// sentinel `Any` root). Read-only diagnostic; never affects behaviour.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Total number of bytes across every node's `enum` literals. Read-only
    /// diagnostic; never affects behaviour.
    #[must_use]
    pub fn enum_literal_bytes(&self) -> usize {
        self.nodes
            .iter()
            .map(|n| n.enum_literals.iter().map(String::len).sum::<usize>())
            .sum()
    }

    /// Total number of union branches across every node. Read-only diagnostic;
    /// never affects behaviour.
    #[must_use]
    pub fn union_branch_count(&self) -> usize {
        self.nodes.iter().map(|n| n.union_nodes.len()).sum()
    }
}

struct GraphBuilder {
    nodes: Vec<Node>,
}

impl GraphBuilder {
    fn push_any_root(&mut self) {
        self.nodes.push(Node::any());
    }

    fn push_node(&mut self, mut node: Node) -> usize {
        node.num_range = crate::machine::node_num_range(&node);
        self.nodes.push(node);
        self.nodes.len() - 1
    }
}

pub(crate) fn find_member<'a>(members: &'a [(String, RawJson)], key: &str) -> Option<&'a RawJson> {
    members.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

pub(crate) fn members_of(v: &RawJson) -> Option<&Vec<(String, RawJson)>> {
    match v {
        RawJson::Object(m) => Some(m),
        _ => None,
    }
}

pub(crate) fn json_escape_inner(raw: &str) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for c in raw.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

pub(crate) fn dump_json(v: &RawJson) -> String {
    match v {
        RawJson::Null => "null".to_string(),
        RawJson::Bool(b) => b.to_string(),
        RawJson::Number(s) => s.clone(),
        RawJson::String(s) => format!("\"{}\"", json_escape_inner(s)),
        RawJson::Array(items) => {
            let parts: Vec<String> = items.iter().map(dump_json).collect();
            format!("[{}]", parts.join(","))
        }
        RawJson::Object(members) => {
            let parts: Vec<String> = members
                .iter()
                .map(|(k, v)| format!("\"{}\":{}", json_escape_inner(k), dump_json(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

pub(crate) fn json_equal(a: &RawJson, b: &RawJson) -> bool {
    match (a, b) {
        (RawJson::Null, RawJson::Null) => true,
        (RawJson::Bool(x), RawJson::Bool(y)) => x == y,
        (RawJson::Number(x), RawJson::Number(y)) => {
            let dx = Decimal::parse(x);
            let dy = Decimal::parse(y);
            match (dx, dy) {
                (Ok(x), Ok(y)) => x == y,
                _ => false,
            }
        }
        (RawJson::String(x), RawJson::String(y)) => x == y,
        (RawJson::Array(x), RawJson::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| json_equal(a, b))
        }
        (RawJson::Object(x), RawJson::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.iter().any(|(k2, v2)| k2 == k && json_equal(v, v2)))
        }
        _ => false,
    }
}

pub(crate) fn matches_type_name(v: &RawJson, t: &str) -> bool {
    match t {
        "null" => matches!(v, RawJson::Null),
        "boolean" => matches!(v, RawJson::Bool(_)),
        "string" => matches!(v, RawJson::String(_)),
        "array" => matches!(v, RawJson::Array(_)),
        "object" => matches!(v, RawJson::Object(_)),
        "number" => matches!(v, RawJson::Number(_)),
        "integer" => match v {
            RawJson::Number(s) => Decimal::parse(s).is_ok_and(|d| d.is_integer()),
            _ => false,
        },
        _ => false,
    }
}

pub(crate) fn is_annotation_keyword(key: &str) -> bool {
    matches!(
        key,
        "$schema"
            | "$id"
            | "id"
            | "$defs"
            | "definitions"
            | "$comment"
            | "$vocabulary"
            | "$anchor"
            | "title"
            | "description"
            | "default"
            | "examples"
            | "readOnly"
            | "writeOnly"
            | "deprecated"
    )
}

pub(crate) fn is_supported_validation_keyword(key: &str) -> bool {
    matches!(
        key,
        "$ref"
            | "type"
            | "const"
            | "enum"
            | "anyOf"
            | "oneOf"
            | "properties"
            | "required"
            | "additionalProperties"
            | "items"
            | "minimum"
            | "maximum"
            | "exclusiveMinimum"
            | "exclusiveMaximum"
            | "minLength"
            | "maxLength"
            | "minItems"
            | "maxItems"
            | "minProperties"
            | "maxProperties"
    )
}

pub(crate) fn is_valid_json_type_name(t: &str) -> bool {
    matches!(
        t,
        "object" | "array" | "string" | "integer" | "number" | "boolean" | "null"
    )
}

pub(crate) fn resolve_json_pointer<'a>(root: &'a RawJson, ref_ptr: &str) -> Option<&'a RawJson> {
    if ref_ptr == "#" {
        return Some(root);
    }
    if ref_ptr.len() < 2 || !ref_ptr.starts_with("#/") {
        return None;
    }
    let mut cur = root;
    let mut pos = 2;
    loop {
        let slash = ref_ptr[pos..].find('/').map(|i| pos + i);
        let seg = match slash {
            Some(s) => &ref_ptr[pos..s],
            None => &ref_ptr[pos..],
        };
        let mut unescaped = String::new();
        let mut i = 0;
        let bytes = seg.as_bytes();
        while i < bytes.len() {
            if bytes[i] == b'~' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'1' {
                    unescaped.push('/');
                    i += 2;
                    continue;
                }
                if bytes[i + 1] == b'0' {
                    unescaped.push('~');
                    i += 2;
                    continue;
                }
            }
            unescaped.push(bytes[i] as char);
            i += 1;
        }
        cur = find_member(members_of(cur)?, &unescaped)?;
        match slash {
            Some(s) => pos = s + 1,
            None => return Some(cur),
        }
    }
}

fn check_number_len(text: &str, keyword: Option<&str>) -> Result<(), SchemaError> {
    if text.len() > MAX_NUM_LEN {
        return Err(SchemaError::new(
            format!("number literal exceeds maximum length of {MAX_NUM_LEN}"),
            keyword,
        ));
    }
    Ok(())
}

fn parse_nonneg_int_kw(
    obj: &[(String, RawJson)],
    key: &str,
    default_val: i64,
) -> Result<i64, SchemaError> {
    let Some(value) = find_member(obj, key) else {
        return Ok(default_val);
    };
    let text = match value {
        RawJson::Number(s) => s.as_str(),
        _ => {
            return Err(SchemaError::new(
                format!("JSON schema '{key}' must be a non-negative integer"),
                Some(key),
            ));
        }
    };
    check_number_len(text, Some(key))?;
    let d = Decimal::parse(text).map_err(|e| {
        SchemaError::new(format!("JSON schema '{key}': {}", e.message()), Some(key))
    })?;
    if !d.is_integer() || d.is_negative() {
        return Err(SchemaError::new(
            format!("JSON schema '{key}' must be a non-negative integer"),
            Some(key),
        ));
    }
    let max_i32 = Decimal::parse("2147483647").map_err(|e| {
        SchemaError::new(format!("JSON schema '{key}': {}", e.message()), Some(key))
    })?;
    if d > max_i32 {
        return Err(SchemaError::new(
            format!("JSON schema '{key}' out of supported integer range"),
            Some(key),
        ));
    }
    // Integer and bounded by i32::MAX: digits + exponent is small.
    let digits = d.digits().trim_start_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    let exp = d.exponent();
    if exp == 0 {
        let v: u64 = digits.parse().map_err(|_| {
            SchemaError::new(
                format!("JSON schema '{key}' out of supported integer range"),
                Some(key),
            )
        })?;
        return i64::try_from(v).map_err(|_| {
            SchemaError::new(
                format!("JSON schema '{key}' out of supported integer range"),
                Some(key),
            )
        });
    }
    // exp >= 1; digits * 10^exp <= 2147483647 <= 10 digits
    let exp_usize = usize::try_from(exp).unwrap_or(usize::MAX);
    if digits.len() + exp_usize > 10 {
        return Err(SchemaError::new(
            format!("JSON schema '{key}' out of supported integer range"),
            Some(key),
        ));
    }
    let mut digits_str = digits.to_string();
    for _ in 0..exp {
        digits_str.push('0');
    }
    let v: u64 = digits_str.parse().map_err(|_| {
        SchemaError::new(
            format!("JSON schema '{key}' out of supported integer range"),
            Some(key),
        )
    })?;
    i64::try_from(v).map_err(|_| {
        SchemaError::new(
            format!("JSON schema '{key}' out of supported integer range"),
            Some(key),
        )
    })
}

#[derive(Clone, Default)]
pub(crate) struct NumBounds {
    pub(crate) minimum: Option<Decimal>,
    pub(crate) maximum: Option<Decimal>,
    pub(crate) exclusive_minimum: Option<Decimal>,
    pub(crate) exclusive_maximum: Option<Decimal>,
}

fn parse_exact_bound_kw(
    obj: &[(String, RawJson)],
    key: &str,
) -> Result<Option<Decimal>, SchemaError> {
    match find_member(obj, key) {
        None => Ok(None),
        Some(RawJson::Number(s)) => {
            check_number_len(s, Some(key))?;
            let d = Decimal::parse(s).map_err(|e| {
                SchemaError::new(format!("JSON schema '{key}': {}", e.message()), Some(key))
            })?;
            Ok(Some(d))
        }
        Some(_) => Err(SchemaError::new(
            format!("JSON schema '{key}' must be a number"),
            Some(key),
        )),
    }
}

fn parse_num_bounds(obj: &[(String, RawJson)]) -> Result<NumBounds, SchemaError> {
    Ok(NumBounds {
        minimum: parse_exact_bound_kw(obj, "minimum")?,
        maximum: parse_exact_bound_kw(obj, "maximum")?,
        exclusive_minimum: parse_exact_bound_kw(obj, "exclusiveMinimum")?,
        exclusive_maximum: parse_exact_bound_kw(obj, "exclusiveMaximum")?,
    })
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
    // digits has no leading zeros except for the single digit "0".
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

fn decimal_from_int(
    negative: bool,
    digits: &str,
    keyword: Option<&str>,
) -> Result<Decimal, SchemaError> {
    let trimmed = digits.trim_start_matches('0');
    let trimmed = if trimmed.is_empty() { "0" } else { trimmed };
    let text = if negative && trimmed != "0" {
        format!("-{trimmed}")
    } else {
        trimmed.to_string()
    };
    Decimal::parse(&text).map_err(|e| {
        SchemaError::new(
            format!("invalid decimal magnitude: {}", e.message()),
            keyword,
        )
    })
}

// Integer-valued ceil for a Decimal: result is always integer-valued.
fn decimal_ceil(d: &Decimal, keyword: Option<&str>) -> Result<Decimal, SchemaError> {
    if d.exponent() >= 0 {
        return Ok(d.clone());
    }
    let len = i64::try_from(d.digits().len()).unwrap_or(i64::MAX);
    let shift = len + d.exponent();
    if shift <= 0 {
        // |value| < 1
        if d.is_negative() {
            return decimal_from_int(false, "0", keyword);
        }
        return decimal_from_int(false, "1", keyword);
    }
    let ip_len = usize::try_from(shift).unwrap_or(0).min(d.digits().len());
    let ip = &d.digits()[..ip_len];
    let frac = &d.digits()[ip_len..];
    let has_nz = frac.bytes().any(|b| b != b'0');
    let mut magnitude = ip.trim_start_matches('0').to_string();
    if magnitude.is_empty() {
        magnitude = "0".to_string();
    }
    if has_nz && !d.is_negative() {
        magnitude = int_magnitude_increment(&magnitude);
    }
    decimal_from_int(d.is_negative(), &magnitude, keyword)
}

// Integer-valued floor for a Decimal: result is always integer-valued.
fn decimal_floor(d: &Decimal, keyword: Option<&str>) -> Result<Decimal, SchemaError> {
    if d.exponent() >= 0 {
        return Ok(d.clone());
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
        magnitude = "0".to_string();
    }
    if has_nz && d.is_negative() {
        // floor(-x.y) = -(ip + 1)
        magnitude = int_magnitude_increment(&magnitude);
    }
    decimal_from_int(d.is_negative(), &magnitude, keyword)
}

// Upper bound on the magnitude length of an integer-valued Decimal we accept
// for arithmetic: matches the practical range of generated bounds.
const MAX_INT_DIGITS: usize = 40;

// Integer-valued magnitude string (no sign) for a Decimal whose exponent is
// non-negative, or an error when the value is too large for that form.
fn integer_magnitude_str(d: &Decimal, keyword: Option<&str>) -> Result<String, SchemaError> {
    debug_assert!(d.is_integer());
    let exp = usize::try_from(d.exponent()).unwrap_or(usize::MAX);
    if exp > MAX_INT_DIGITS || d.digits().len() + exp > MAX_INT_DIGITS {
        return Err(SchemaError::new(
            "integer value out of supported range",
            keyword,
        ));
    }
    let mut s = d.digits().to_string();
    for _ in 0..exp {
        s.push('0');
    }
    Ok(s)
}

fn decimal_increment(d: &Decimal, keyword: Option<&str>) -> Result<Decimal, SchemaError> {
    // d is expected to be integer-valued (our floor/ceil output).
    if !d.is_integer() {
        return Err(SchemaError::new(
            "expected integer-valued decimal for increment",
            keyword,
        ));
    }
    let mag = integer_magnitude_str(d, keyword)?;
    if d.is_negative() {
        if mag == "1" {
            // -1 + 1 = 0
            return decimal_from_int(false, "0", keyword);
        }
        // value = -mag; value + 1 = -(mag - 1)
        let new_mag = int_magnitude_decrement(&mag);
        return decimal_from_int(true, &new_mag, keyword);
    }
    let new_mag = if mag == "0" {
        "1".to_string()
    } else {
        int_magnitude_increment(&mag)
    };
    decimal_from_int(false, &new_mag, keyword)
}

fn decimal_decrement(d: &Decimal, keyword: Option<&str>) -> Result<Decimal, SchemaError> {
    if !d.is_integer() {
        return Err(SchemaError::new(
            "expected integer-valued decimal for decrement",
            keyword,
        ));
    }
    let mag = integer_magnitude_str(d, keyword)?;
    if d.is_negative() {
        // value = -mag; value - 1 = -(mag + 1)
        let new_mag = int_magnitude_increment(&mag);
        return decimal_from_int(true, &new_mag, keyword);
    }
    if mag == "0" {
        // 0 - 1 = -1
        return decimal_from_int(true, "1", keyword);
    }
    let new_mag = int_magnitude_decrement(&mag);
    decimal_from_int(false, &new_mag, keyword)
}

fn validate_num_bounds_satisfiable(b: &NumBounds, integer_only: bool) -> Result<(), SchemaError> {
    for (bound, keyword) in [
        (&b.minimum, "minimum"),
        (&b.exclusive_minimum, "exclusiveMinimum"),
        (&b.maximum, "maximum"),
        (&b.exclusive_maximum, "exclusiveMaximum"),
    ] {
        let Some(d) = bound else { continue };
        let digits = i64::try_from(d.digits().len()).unwrap_or(i64::MAX);
        let limit = i64::try_from(crate::machine::MAX_BOUNDED_NUM_DIGITS).unwrap_or(i64::MAX);
        if digits.saturating_add(d.exponent()) > limit || -d.exponent() > limit {
            return Err(SchemaError::new(
                format!(
                    "numeric bound has more than {limit} digits before or after the decimal point"
                ),
                Some(keyword),
            ));
        }
    }
    let mut lo: Option<(Decimal, &str)> = None;
    let mut lo_exc = false;
    if let Some(m) = &b.minimum {
        lo = Some((m.clone(), "minimum"));
        lo_exc = false;
    }
    if let Some(x) = &b.exclusive_minimum
        && lo.as_ref().is_none_or(|(l, _)| x > l)
    {
        lo = Some((x.clone(), "exclusiveMinimum"));
        lo_exc = true;
    }
    let mut hi: Option<(Decimal, &str)> = None;
    let mut hi_exc = false;
    if let Some(m) = &b.maximum {
        hi = Some((m.clone(), "maximum"));
        hi_exc = false;
    }
    if let Some(x) = &b.exclusive_maximum
        && hi.as_ref().is_none_or(|(h, _)| x <= h)
    {
        hi = Some((x.clone(), "exclusiveMaximum"));
        hi_exc = true;
    }
    if let (Some((lo_val, lo_kw)), Some((hi_val, _hi_kw))) = (lo.as_ref(), hi.as_ref())
        && (*lo_val > *hi_val || (*lo_val == *hi_val && (lo_exc || hi_exc)))
    {
        // Name the lower bound's keyword: it is the constraint that cannot
        // be satisfied given the upper bound.
        return Err(SchemaError::new(
            "unsatisfiable JSON schema numeric bounds",
            Some(lo_kw),
        ));
    }
    if integer_only {
        validate_integer_bounds_satisfiable(b)?;
    }
    Ok(())
}

fn validate_integer_bounds_satisfiable(b: &NumBounds) -> Result<(), SchemaError> {
    let mut ilo: Option<(Decimal, &str)> = None;
    let mut ihi: Option<(Decimal, &str)> = None;
    if let Some(m) = &b.minimum {
        ilo = Some((decimal_ceil(m, Some("minimum"))?, "minimum"));
    }
    if let Some(x) = &b.exclusive_minimum {
        // integer > x means integer >= floor(x) + 1
        let v = decimal_increment(
            &decimal_floor(x, Some("exclusiveMinimum"))?,
            Some("exclusiveMinimum"),
        )?;
        ilo = Some(match ilo {
            Some((cur, kw)) => {
                if cur > v {
                    (cur, kw)
                } else {
                    (v, "exclusiveMinimum")
                }
            }
            None => (v, "exclusiveMinimum"),
        });
    }
    if let Some(m) = &b.maximum {
        ihi = Some((decimal_floor(m, Some("maximum"))?, "maximum"));
    }
    if let Some(x) = &b.exclusive_maximum {
        // integer < x means integer <= ceil(x) - 1
        let v = decimal_decrement(
            &decimal_ceil(x, Some("exclusiveMaximum"))?,
            Some("exclusiveMaximum"),
        )?;
        ihi = Some(match ihi {
            Some((cur, kw)) => {
                if cur < v {
                    (cur, kw)
                } else {
                    (v, "exclusiveMaximum")
                }
            }
            None => (v, "exclusiveMaximum"),
        });
    }
    if let (Some((l, lo_kw)), Some((h, _))) = (ilo, ihi)
        && l > h
    {
        return Err(SchemaError::new(
            "unsatisfiable JSON schema integer bounds",
            Some(lo_kw),
        ));
    }
    Ok(())
}

pub(crate) fn decimal_satisfies_bounds(value: &Decimal, node: &Node) -> bool {
    if let Some(m) = &node.minimum
        && value < m
    {
        return false;
    }
    if let Some(m) = &node.exclusive_minimum
        && value <= m
    {
        return false;
    }
    if let Some(m) = &node.maximum
        && value > m
    {
        return false;
    }
    if let Some(m) = &node.exclusive_maximum
        && value >= m
    {
        return false;
    }
    true
}

pub(crate) fn utf8_codepoint_length(s: &str) -> usize {
    s.chars().count()
}

fn parse_required_set(
    schema: &[(String, RawJson)],
) -> Result<std::collections::BTreeSet<String>, SchemaError> {
    let mut req_set: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    if let Some(required_v) = find_member(schema, "required") {
        let RawJson::Array(entries) = required_v else {
            return Err(SchemaError::new(
                "JSON schema 'required' must be an array",
                Some("required"),
            ));
        };
        for entry in entries {
            match entry {
                RawJson::String(s) => {
                    req_set.insert(s.clone());
                }
                _ => {
                    return Err(SchemaError::new(
                        "JSON schema 'required' entries must be strings",
                        Some("required"),
                    ));
                }
            }
        }
    }
    Ok(req_set)
}

fn compile_additional_properties(
    schema: &[(String, RawJson)],
    root: &RawJson,
    depth: usize,
    builder: &mut GraphBuilder,
) -> Result<(bool, usize), SchemaError> {
    let Some(ap) = find_member(schema, "additionalProperties") else {
        return Ok((true, 0));
    };
    match ap {
        RawJson::Bool(b) => Ok((*b, 0)),
        RawJson::Object(_) => {
            let node_id = compile_node(ap, root, depth + 1, builder)?;
            Ok((true, node_id))
        }
        _ => Err(SchemaError::new(
            "JSON schema 'additionalProperties' must be a boolean or object",
            Some("additionalProperties"),
        )),
    }
}

fn compile_object_node(
    schema: &[(String, RawJson)],
    root: &RawJson,
    depth: usize,
    builder: &mut GraphBuilder,
) -> Result<usize, SchemaError> {
    let min_properties = parse_nonneg_int_kw(schema, "minProperties", 0)?;
    let max_properties = parse_nonneg_int_kw(schema, "maxProperties", -1)?;
    if max_properties >= 0 && min_properties > max_properties {
        return Err(SchemaError::new(
            "unsatisfiable JSON schema: minProperties > maxProperties",
            None,
        ));
    }

    let req_set = parse_required_set(schema)?;

    let (additional_properties, additional_node_id) =
        compile_additional_properties(schema, root, depth, builder)?;

    let mut props: Vec<PropDef> = Vec::new();
    if let Some(props_v) = find_member(schema, "properties") {
        let props_members = members_of(props_v).ok_or_else(|| {
            SchemaError::new(
                "JSON schema 'properties' must be an object",
                Some("properties"),
            )
        })?;
        for (pname, pschema) in props_members {
            let node_id = compile_node(pschema, root, depth + 1, builder)?;
            props.push(PropDef {
                name: pname.clone(),
                json_escaped: json_escape_inner(pname),
                node_id,
                required: req_set.contains(pname),
            });
        }
    }

    let declared: HashSet<String> = props.iter().map(|pd| pd.name.clone()).collect();
    for req in &req_set {
        if !declared.contains(req) {
            if !additional_properties {
                return Err(SchemaError::new(
                    format!(
                        "unsatisfiable JSON schema: required property '{req}' is disallowed by additionalProperties=false"
                    ),
                    None,
                ));
            }
            props.push(PropDef {
                name: req.clone(),
                json_escaped: json_escape_inner(req),
                node_id: additional_node_id,
                required: true,
            });
        }
    }

    if max_properties >= 0 && i64::try_from(req_set.len()).unwrap_or(i64::MAX) > max_properties {
        return Err(SchemaError::new(
            "unsatisfiable JSON schema: required count exceeds maxProperties",
            None,
        ));
    }
    if !additional_properties && min_properties > i64::try_from(props.len()).unwrap_or(i64::MAX) {
        return Err(SchemaError::new(
            "unsatisfiable JSON schema: minProperties exceeds declared properties",
            None,
        ));
    }

    Ok(builder.push_node(Node {
        kind: NodeKind::Object,
        props,
        additional_properties,
        additional_node_id,
        min_properties,
        max_properties,
        ..Node::any()
    }))
}

fn compile_array_node(
    schema: &[(String, RawJson)],
    root: &RawJson,
    depth: usize,
    builder: &mut GraphBuilder,
) -> Result<usize, SchemaError> {
    let min_items = parse_nonneg_int_kw(schema, "minItems", 0)?;
    let max_items = parse_nonneg_int_kw(schema, "maxItems", -1)?;
    let mut item_node_id = 0usize;
    let mut max_items_eff = max_items;
    if let Some(items) = find_member(schema, "items") {
        match items {
            RawJson::Object(_) => {
                item_node_id = compile_node(items, root, depth + 1, builder)?;
            }
            RawJson::Bool(true) => {
                item_node_id = 0;
            }
            RawJson::Bool(false) => {
                item_node_id = 0;
                max_items_eff = if max_items_eff < 0 {
                    0
                } else {
                    std::cmp::min(max_items_eff, 0)
                };
            }
            _ => {
                return Err(SchemaError::new(
                    "JSON schema tuple/array 'items' is not supported",
                    Some("items"),
                ));
            }
        }
    }
    if max_items_eff >= 0 && min_items > max_items_eff {
        return Err(SchemaError::new(
            "unsatisfiable JSON schema: minItems > maxItems",
            None,
        ));
    }
    Ok(builder.push_node(Node {
        kind: NodeKind::Array,
        item_node_id,
        min_items,
        max_items: max_items_eff,
        ..Node::any()
    }))
}

fn compile_type_name(
    t: &str,
    schema: &[(String, RawJson)],
    root: &RawJson,
    depth: usize,
    builder: &mut GraphBuilder,
) -> Result<usize, SchemaError> {
    if t == "object" {
        return compile_object_node(schema, root, depth, builder);
    }
    if t == "array" {
        return compile_array_node(schema, root, depth, builder);
    }
    if t == "string" {
        let min_length = parse_nonneg_int_kw(schema, "minLength", 0)?;
        let max_length = parse_nonneg_int_kw(schema, "maxLength", -1)?;
        if max_length >= 0 && min_length > max_length {
            return Err(SchemaError::new(
                "unsatisfiable JSON schema: minLength > maxLength",
                None,
            ));
        }
        return Ok(builder.push_node(Node {
            kind: NodeKind::String,
            min_length,
            max_length,
            ..Node::any()
        }));
    }
    if t == "integer" || t == "number" {
        let bounds = parse_num_bounds(schema)?;
        let integer_only = t == "integer";
        validate_num_bounds_satisfiable(&bounds, integer_only)?;
        return Ok(builder.push_node(Node {
            kind: if integer_only {
                NodeKind::Integer
            } else {
                NodeKind::Number
            },
            minimum: bounds.minimum,
            maximum: bounds.maximum,
            exclusive_minimum: bounds.exclusive_minimum,
            exclusive_maximum: bounds.exclusive_maximum,
            ..Node::any()
        }));
    }
    if t == "boolean" {
        return Ok(builder.push_node(Node {
            kind: NodeKind::Boolean,
            ..Node::any()
        }));
    }
    if t == "null" {
        return Ok(builder.push_node(Node {
            kind: NodeKind::Null,
            ..Node::any()
        }));
    }
    Err(SchemaError::new(
        format!("unsupported JSON schema type: '{t}'"),
        Some("type"),
    ))
}

fn compile_union_branch(
    any_of: Option<&RawJson>,
    one_of: Option<&RawJson>,
    validation_kw_count: usize,
    root: &RawJson,
    depth: usize,
    builder: &mut GraphBuilder,
) -> Result<usize, SchemaError> {
    if any_of.is_some() && one_of.is_some() {
        return Err(SchemaError::new(
            "combining 'anyOf' and 'oneOf' in one schema node is not supported",
            Some("anyOf"),
        ));
    }
    if validation_kw_count > 1 {
        let key = if one_of.is_some() { "oneOf" } else { "anyOf" };
        return Err(SchemaError::new(
            format!("combining '{key}' with sibling validation keywords is not supported"),
            Some(key),
        ));
    }
    let ukey = if one_of.is_some() { "oneOf" } else { "anyOf" };
    let arr = one_of
        .or(any_of)
        .ok_or_else(|| SchemaError::new("internal error: union branch missing", Some(ukey)))?;
    let RawJson::Array(sub_members) = arr else {
        return Err(SchemaError::new(
            format!("JSON schema '{ukey}' must be a non-empty array"),
            Some(ukey),
        ));
    };
    if sub_members.is_empty() {
        return Err(SchemaError::new(
            format!("JSON schema '{ukey}' must be a non-empty array"),
            Some(ukey),
        ));
    }
    let mut n = Node::any();
    n.kind = NodeKind::Union;
    for sub in sub_members {
        n.union_nodes
            .push(compile_node(sub, root, depth + 1, builder)?);
    }
    if n.union_nodes.len() == 1 {
        return Ok(n.union_nodes[0]);
    }
    Ok(builder.push_node(n))
}

fn collect_const_enum_candidates<'a>(
    c_kw: Option<&'a RawJson>,
    e_kw: Option<&'a RawJson>,
) -> Result<Vec<(&'a RawJson, Option<&'a str>)>, SchemaError> {
    let mut candidates: Vec<(&RawJson, Option<&str>)> = Vec::new();
    if let Some(c) = c_kw {
        candidates.push((c, Some("const")));
    }
    if let Some(e) = e_kw {
        let RawJson::Array(e_members) = e else {
            return Err(SchemaError::new(
                "JSON schema 'enum' must be a non-empty array",
                Some("enum"),
            ));
        };
        if e_members.is_empty() {
            return Err(SchemaError::new(
                "JSON schema 'enum' must be a non-empty array",
                Some("enum"),
            ));
        }
        if c_kw.is_some() {
            let found = e_members.iter().any(|ev| json_equal(ev, candidates[0].0));
            if !found {
                candidates.clear();
            }
        } else {
            for ev in e_members {
                candidates.push((ev, Some("enum")));
            }
        }
    }
    Ok(candidates)
}

#[derive(Clone, Default)]
struct EnumConstraints {
    min_len: i64,
    max_len: i64,
    min_items: i64,
    max_items: i64,
    min_props: i64,
    max_props: i64,
}

fn enum_candidate_allowed(
    v: &RawJson,
    keyword: Option<&str>,
    allowed_types: &[String],
    bound_probe: &Node,
    c: &EnumConstraints,
) -> Result<bool, SchemaError> {
    if !allowed_types.is_empty() {
        let ok_type = allowed_types.iter().any(|t| matches_type_name(v, t));
        if !ok_type {
            return Ok(false);
        }
    }
    if let RawJson::Number(s) = v {
        check_number_len(s, keyword)?;
        let d = Decimal::parse(s).map_err(|e| {
            SchemaError::new(
                format!("invalid JSON schema number literal: {}", e.message()),
                keyword,
            )
        })?;
        if !decimal_satisfies_bounds(&d, bound_probe) {
            return Ok(false);
        }
    }
    if let RawJson::String(s) = v {
        let cp_len = i64::try_from(utf8_codepoint_length(s)).unwrap_or(i64::MAX);
        if cp_len < c.min_len || (c.max_len >= 0 && cp_len > c.max_len) {
            return Ok(false);
        }
    }
    if let RawJson::Array(items) = v {
        let len = i64::try_from(items.len()).unwrap_or(i64::MAX);
        if len < c.min_items || (c.max_items >= 0 && len > c.max_items) {
            return Ok(false);
        }
    }
    if let RawJson::Object(members) = v {
        let len = i64::try_from(members.len()).unwrap_or(i64::MAX);
        if len < c.min_props || (c.max_props >= 0 && len > c.max_props) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn compile_enum_or_const(
    schema_members: &[(String, RawJson)],
    c_kw: Option<&RawJson>,
    e_kw: Option<&RawJson>,
    allowed_types: &[String],
    builder: &mut GraphBuilder,
) -> Result<usize, SchemaError> {
    let candidates = collect_const_enum_candidates(c_kw, e_kw)?;

    let bounds = parse_num_bounds(schema_members)?;
    let mut bound_probe = Node::any();
    bound_probe.minimum = bounds.minimum;
    bound_probe.maximum = bounds.maximum;
    bound_probe.exclusive_minimum = bounds.exclusive_minimum;
    bound_probe.exclusive_maximum = bounds.exclusive_maximum;
    let constraint = EnumConstraints {
        min_len: parse_nonneg_int_kw(schema_members, "minLength", 0)?,
        max_len: parse_nonneg_int_kw(schema_members, "maxLength", -1)?,
        min_items: parse_nonneg_int_kw(schema_members, "minItems", 0)?,
        max_items: parse_nonneg_int_kw(schema_members, "maxItems", -1)?,
        min_props: parse_nonneg_int_kw(schema_members, "minProperties", 0)?,
        max_props: parse_nonneg_int_kw(schema_members, "maxProperties", -1)?,
    };

    let mut n = Node::any();
    n.kind = NodeKind::Enum;
    let mut dedup: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (v, keyword) in candidates {
        if !enum_candidate_allowed(v, keyword, allowed_types, &bound_probe, &constraint)? {
            continue;
        }
        let dumped = dump_json(v);
        if dedup.insert(dumped.clone()) {
            n.enum_literals.push(dumped);
            n.enum_values.push(v.clone());
        }
    }
    if n.enum_literals.is_empty() {
        let keyword = match (c_kw.is_some(), e_kw.is_some()) {
            (_, true) => Some("enum"),
            (true, false) => Some("const"),
            (false, false) => None,
        };
        return Err(SchemaError::new(
            "unsatisfiable JSON schema: no const/enum value matches constraints",
            keyword,
        ));
    }
    Ok(builder.push_node(n))
}

fn parse_allowed_types(schema_members: &[(String, RawJson)]) -> Result<Vec<String>, SchemaError> {
    let Some(ty) = find_member(schema_members, "type") else {
        return Ok(Vec::new());
    };
    let mut allowed_types: Vec<String> = Vec::new();
    match ty {
        RawJson::String(s) => {
            if !is_valid_json_type_name(s) {
                return Err(SchemaError::new(
                    format!("unsupported JSON schema type: '{s}'"),
                    Some("type"),
                ));
            }
            allowed_types.push(s.clone());
        }
        RawJson::Array(entries) => {
            if entries.is_empty() {
                return Err(SchemaError::new(
                    "JSON schema 'type' must be a valid type string or non-empty array",
                    Some("type"),
                ));
            }
            for t in entries {
                match t {
                    RawJson::String(s) if is_valid_json_type_name(s) => {
                        allowed_types.push(s.clone());
                    }
                    _ => {
                        return Err(SchemaError::new(
                            "JSON schema 'type' array contains invalid type name",
                            Some("type"),
                        ));
                    }
                }
            }
        }
        _ => {
            return Err(SchemaError::new(
                "JSON schema 'type' must be a valid type string or non-empty array",
                Some("type"),
            ));
        }
    }
    Ok(allowed_types)
}

fn compile_convenience(
    schema_members: &[(String, RawJson)],
    root: &RawJson,
    depth: usize,
    builder: &mut GraphBuilder,
) -> Result<usize, SchemaError> {
    let has_obj = schema_members.iter().any(|(k, _)| {
        k == "properties"
            || k == "required"
            || k == "additionalProperties"
            || k == "minProperties"
            || k == "maxProperties"
    });
    let has_arr = schema_members
        .iter()
        .any(|(k, _)| k == "items" || k == "minItems" || k == "maxItems");
    let has_str = schema_members
        .iter()
        .any(|(k, _)| k == "minLength" || k == "maxLength");
    let has_num = schema_members.iter().any(|(k, _)| {
        k == "minimum" || k == "maximum" || k == "exclusiveMinimum" || k == "exclusiveMaximum"
    });
    if !has_obj && !has_arr && !has_str && !has_num {
        return Ok(0);
    }
    if has_obj && !has_arr && !has_str && !has_num {
        return compile_type_name("object", schema_members, root, depth, builder);
    }
    if has_arr && !has_obj && !has_str && !has_num {
        return compile_type_name("array", schema_members, root, depth, builder);
    }
    let mut u = Node::any();
    u.kind = NodeKind::Union;
    for t in ["object", "array", "string", "number", "boolean", "null"] {
        u.union_nodes
            .push(compile_type_name(t, schema_members, root, depth, builder)?);
    }
    Ok(builder.push_node(u))
}

fn compile_node(
    schema: &RawJson,
    root: &RawJson,
    depth: usize,
    builder: &mut GraphBuilder,
) -> Result<usize, SchemaError> {
    if depth > MAX_DEPTH {
        return Err(SchemaError::new(
            "JSON schema exceeds maximum nesting/recursion depth",
            None,
        ));
    }
    if let RawJson::Bool(b) = schema {
        if *b {
            return Ok(0);
        }
        return Err(SchemaError::new(
            "unsatisfiable boolean false JSON schema",
            None,
        ));
    }
    let schema_members = members_of(schema)
        .ok_or_else(|| SchemaError::new("JSON schema node must be an object or boolean", None))?;

    let mut validation_kw_count = 0usize;
    for (k, _) in schema_members {
        if is_annotation_keyword(k) {
            continue;
        }
        if !is_supported_validation_keyword(k) {
            return Err(SchemaError::new(
                format!("unsupported JSON schema keyword: '{k}'"),
                Some(k),
            ));
        }
        validation_kw_count += 1;
    }

    if let Some(ref_v) = find_member(schema_members, "$ref") {
        if validation_kw_count > 1 {
            return Err(SchemaError::new(
                "JSON schema '$ref' with sibling validation keywords is not supported",
                Some("$ref"),
            ));
        }
        let ref_str = match ref_v {
            RawJson::String(s) => s.as_str(),
            _ => {
                return Err(SchemaError::new(
                    "JSON schema '$ref' must be a string",
                    Some("$ref"),
                ));
            }
        };
        let target = resolve_json_pointer(root, ref_str).ok_or_else(|| {
            SchemaError::new(
                format!("unresolved or external JSON schema $ref: '{ref_str}'"),
                Some("$ref"),
            )
        })?;
        return compile_node(target, root, depth + 1, builder);
    }

    let any_of = find_member(schema_members, "anyOf");
    let one_of = find_member(schema_members, "oneOf");
    if any_of.is_some() || one_of.is_some() {
        return compile_union_branch(any_of, one_of, validation_kw_count, root, depth, builder);
    }

    let allowed_types = parse_allowed_types(schema_members)?;

    let c_kw = find_member(schema_members, "const");
    let e_kw = find_member(schema_members, "enum");
    if c_kw.is_some() || e_kw.is_some() {
        if schema_members.iter().any(|(k, _)| {
            k == "properties" || k == "required" || k == "additionalProperties" || k == "items"
        }) {
            return Err(SchemaError::new(
                "combining 'const'/'enum' with 'properties'/'required'/'items' is not supported",
                Some("enum"),
            ));
        }
        return compile_enum_or_const(schema_members, c_kw, e_kw, &allowed_types, builder);
    }

    if !allowed_types.is_empty() {
        if allowed_types.len() == 1 {
            return compile_type_name(&allowed_types[0], schema_members, root, depth, builder);
        }
        let mut n = Node::any();
        n.kind = NodeKind::Union;
        for t in &allowed_types {
            n.union_nodes
                .push(compile_type_name(t, schema_members, root, depth, builder)?);
        }
        return Ok(builder.push_node(n));
    }

    compile_convenience(schema_members, root, depth, builder)
}
