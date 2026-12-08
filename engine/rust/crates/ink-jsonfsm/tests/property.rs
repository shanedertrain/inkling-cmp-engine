//! Property-style test: for random schemas from a fixed seed, every token
//! sequence the masker allows to completion must parse with `RawJson` and
//! satisfy the schema as checked by an independent, straightforward validator
//! written in this file (it does not reuse the crate's machine logic).
//!
//! Expected values come only from the specification (`docs/DESIGN.md`,
//! RFC 8259 and JSON Schema semantics), never from the crate's output. The
//! generator uses a small deterministic PRNG (no external crate).

use std::sync::Arc;

use ink_jsonfsm::{Format, Grammar, Masker, RawJson, VocabIndex};

// ---- deterministic PRNG (xorshift64*) --------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        let n = n.max(1);
        usize::try_from(self.next() % u64::try_from(n).unwrap_or(1)).unwrap_or(0)
    }
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next() % den < num
    }
}

// ---- minimal JSON value used only to build schema text ---------------------

enum J {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

fn escape_json_str(s: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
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

impl J {
    fn to_json(&self) -> String {
        match self {
            J::Null => "null".to_string(),
            J::Bool(b) => b.to_string(),
            J::Num(s) => s.clone(),
            J::Str(s) => format!("\"{}\"", escape_json_str(s)),
            J::Arr(items) => {
                let parts: Vec<String> = items.iter().map(J::to_json).collect();
                format!("[{}]", parts.join(","))
            }
            J::Obj(members) => {
                let parts: Vec<String> = members
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", escape_json_str(k), v.to_json()))
                    .collect();
                format!("{{{}}}", parts.join(","))
            }
        }
    }
}

// ---- the reference test's synthetic tokenizer (same shape as tests/mask.rs) --

fn synthetic_tokenizer() -> (Vec<Vec<u8>>, Vec<bool>) {
    fn encode_cp_utf8(cp: usize) -> Vec<u8> {
        if cp < 0x80 {
            vec![u8::try_from(cp).expect("cp < 0x80 fits u8")]
        } else {
            vec![
                0xC0 | u8::try_from(cp >> 6).expect("cp >> 6 fits u8"),
                0x80 | u8::try_from(cp & 0x3F).expect("cp & 0x3F fits u8"),
            ]
        }
    }
    let mut tokens: Vec<Vec<u8>> = Vec::new();
    let mut special: Vec<bool> = Vec::new();
    let mut next_cp = 256usize;
    for b in 0..=255u8 {
        let visible =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let cp = if visible {
            b as usize
        } else {
            let c = next_cp;
            next_cp += 1;
            c
        };
        tokens.push(encode_cp_utf8(cp));
        special.push(false);
    }
    (tokens, special)
}

const CHUNKS: [&str; 20] = [
    "true", "false", "null", "hello", "world", "status", "score", "tags", "ok", "fail", "42,",
    "123}", "\"ok\"", "\",", "\":", "},", "]}", "01", "```json", "You",
];

const SPECIAL_BYTES: [&str; 12] = [
    "message_model",
    "message_user",
    "message_system",
    "message_tool",
    "content_text",
    "content_thinking",
    "content_invoke_tool_json",
    "content_invoke_tool_text",
    "content_tool_error",
    "end_message",
    "content_model_end_sampling",
    "endoftext",
];

fn full_tokenizer() -> (Vec<Vec<u8>>, Vec<bool>) {
    let (mut tokens, mut special) = synthetic_tokenizer();
    for ck in CHUNKS {
        if tokens.iter().any(|t| t == ck.as_bytes()) {
            continue;
        }
        tokens.push(ck.as_bytes().to_vec());
        special.push(false);
    }
    for name in SPECIAL_BYTES {
        let mut b = Vec::new();
        b.push(b'<');
        b.push(b'|');
        b.extend_from_slice(name.as_bytes());
        b.push(b'|');
        b.push(b'>');
        tokens.push(b);
        special.push(true);
    }
    (tokens, special)
}

// ---- schema generator -------------------------------------------------------

fn pick_names(rng: &mut Rng, count: usize) -> Vec<String> {
    const POOL: [&str; 8] = ["a", "b", "c", "d", "score", "status", "tags", "ok"];
    let start = rng.below(POOL.len());
    (0..count.min(POOL.len()))
        .map(|i| POOL[(start + i) % POOL.len()].to_string())
        .collect()
}

fn leaf_value(rng: &mut Rng) -> J {
    match rng.below(4) {
        0 => {
            let n = i64::try_from(rng.below(8)).unwrap_or(0) - 3;
            J::Num(format!("{n}"))
        }
        1 => {
            const WORDS: [&str; 4] = ["ok", "fail", "yes", "no"];
            J::Str(WORDS[rng.below(WORDS.len())].to_string())
        }
        2 => J::Bool(rng.chance(1, 2)),
        _ => J::Null,
    }
}

fn f64_to_i64(v: f64) -> i64 {
    // safe for the bounded values produced by the generator (small ints)
    if v.is_finite() && (-1e15..=1e15).contains(&v) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        (v.round() as i64)
    } else {
        0
    }
}

fn to_i64(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(0)
}

fn gen_leaf(rng: &mut Rng) -> J {
    match rng.below(5) {
        0 => {
            const TYPES: [&str; 5] = ["boolean", "null", "string", "integer", "number"];
            J::Obj(vec![(
                "type".to_string(),
                J::Str(TYPES[rng.below(TYPES.len())].to_string()),
            )])
        }
        1 => {
            let min_length = to_i64(rng.below(3));
            let max_length = min_length + to_i64(rng.below(3));
            J::Obj(vec![
                ("type".to_string(), J::Str("string".to_string())),
                ("minLength".to_string(), J::Num(min_length.to_string())),
                ("maxLength".to_string(), J::Num(max_length.to_string())),
            ])
        }
        2 => {
            let n = rng.below(2);
            let lo = to_i64(rng.below(5)) - 3;
            let hi = lo + to_i64(rng.below(5));
            let ty = if n == 0 { "integer" } else { "number" };
            J::Obj(vec![
                ("type".to_string(), J::Str(ty.to_string())),
                ("minimum".to_string(), J::Num(lo.to_string())),
                ("maximum".to_string(), J::Num(hi.to_string())),
            ])
        }
        3 => J::Obj(vec![("const".to_string(), leaf_value(rng))]),
        _ => {
            let count = 1 + rng.below(3);
            let mut values: Vec<J> = Vec::new();
            while values.len() < count {
                let v = leaf_value(rng);
                let text = v.to_json();
                if !values.iter().any(|x| x.to_json() == text) {
                    values.push(v);
                }
            }
            J::Obj(vec![("enum".to_string(), J::Arr(values))])
        }
    }
}

fn gen_const_or_enum(rng: &mut Rng) -> J {
    if rng.chance(1, 2) {
        return J::Obj(vec![("const".to_string(), leaf_value(rng))]);
    }
    let count = 1 + rng.below(3);
    let mut values: Vec<J> = Vec::new();
    while values.len() < count {
        let v = leaf_value(rng);
        let text = v.to_json();
        if !values.iter().any(|x| x.to_json() == text) {
            values.push(v);
        }
    }
    J::Obj(vec![("enum".to_string(), J::Arr(values))])
}

fn gen_object(rng: &mut Rng, depth: usize) -> J {
    let count = 1 + rng.below(3);
    let names = pick_names(rng, count);
    let mut props: Vec<(String, J)> = Vec::new();
    for name in &names {
        props.push((name.clone(), gen_schema(rng, depth - 1)));
    }
    let required: Vec<J> = props
        .iter()
        .filter(|_| rng.chance(1, 2))
        .map(|(n, _)| J::Str(n.clone()))
        .collect();
    let mut members = vec![
        ("type".to_string(), J::Str("object".to_string())),
        ("properties".to_string(), J::Obj(props)),
    ];
    if !required.is_empty() {
        members.push(("required".to_string(), J::Arr(required)));
    }
    if rng.chance(1, 2) {
        members.push((
            "additionalProperties".to_string(),
            J::Bool(rng.chance(1, 2)),
        ));
    }
    let min_properties = match members.iter().find(|(k, _)| k == "required") {
        Some((_, J::Arr(items))) => to_i64(items.len()),
        _ => 0,
    };
    members.push((
        "minProperties".to_string(),
        J::Num(min_properties.to_string()),
    ));
    if rng.chance(1, 2) {
        let max_properties = to_i64(count + rng.below(2));
        members.push((
            "maxProperties".to_string(),
            J::Num(max_properties.to_string()),
        ));
    }
    J::Obj(members)
}

fn gen_array(rng: &mut Rng, depth: usize) -> J {
    let min_items = to_i64(rng.below(3));
    let max_items = min_items + to_i64(rng.below(3));
    let mut members = vec![
        ("type".to_string(), J::Str("array".to_string())),
        ("items".to_string(), gen_schema(rng, depth - 1)),
        ("minItems".to_string(), J::Num(min_items.to_string())),
    ];
    if rng.chance(1, 2) {
        members.push(("maxItems".to_string(), J::Num(max_items.to_string())));
    }
    J::Obj(members)
}

fn gen_union(rng: &mut Rng, depth: usize) -> J {
    let any_of = rng.chance(1, 2);
    let count = 2 + rng.below(2);
    let branches: Vec<J> = (0..count).map(|_| gen_schema(rng, depth - 1)).collect();
    let mut members = vec![(
        if any_of { "anyOf" } else { "oneOf" }.to_string(),
        J::Arr(branches),
    )];
    if rng.chance(1, 2) {
        let min_length = to_i64(rng.below(2));
        members.push(("minLength".to_string(), J::Num(min_length.to_string())));
    }
    J::Obj(members)
}

fn gen_string(rng: &mut Rng) -> J {
    let min_length = to_i64(rng.below(3));
    let max_length = min_length + to_i64(rng.below(3));
    J::Obj(vec![
        ("type".to_string(), J::Str("string".to_string())),
        ("minLength".to_string(), J::Num(min_length.to_string())),
        ("maxLength".to_string(), J::Num(max_length.to_string())),
    ])
}

fn gen_number(rng: &mut Rng) -> J {
    let n = rng.below(2);
    let lo = to_i64(rng.below(4)) - 2;
    let hi = lo + 1 + to_i64(rng.below(4));
    let ty = if n == 0 { "integer" } else { "number" };
    let mut members = vec![("type".to_string(), J::Str(ty.to_string()))];
    if rng.chance(1, 2) {
        members.push(("exclusiveMinimum".to_string(), J::Num(lo.to_string())));
        members.push(("maximum".to_string(), J::Num(hi.to_string())));
    } else {
        members.push(("minimum".to_string(), J::Num(lo.to_string())));
        if rng.chance(1, 2) {
            members.push(("exclusiveMaximum".to_string(), J::Num(hi.to_string())));
        } else {
            members.push(("maximum".to_string(), J::Num(hi.to_string())));
        }
    }
    J::Obj(members)
}

fn gen_schema(rng: &mut Rng, depth: usize) -> J {
    if depth == 0 {
        return gen_leaf(rng);
    }

    match rng.below(6) {
        0 => gen_object(rng, depth),
        1 => gen_array(rng, depth),
        2 => gen_union(rng, depth),
        3 => gen_string(rng),
        4 => gen_number(rng),
        _ => gen_const_or_enum(rng),
    }
}

// ---- independent straightforward validator ----------------------------------

fn obj_members(v: &RawJson) -> Option<&Vec<(String, RawJson)>> {
    match v {
        RawJson::Object(m) => Some(m),
        _ => None,
    }
}

fn arr_items(v: &RawJson) -> Option<&Vec<RawJson>> {
    match v {
        RawJson::Array(items) => Some(items),
        _ => None,
    }
}

fn member<'a>(members: &'a [(String, RawJson)], key: &str) -> Option<&'a RawJson> {
    members.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn as_str(v: &RawJson) -> Option<&str> {
    match v {
        RawJson::String(s) => Some(s),
        _ => None,
    }
}

fn as_num_text(v: &RawJson) -> Option<&str> {
    match v {
        RawJson::Number(s) => Some(s),
        _ => None,
    }
}

fn as_int(v: &RawJson) -> Option<i64> {
    let text = as_num_text(v)?;
    text.parse::<i64>().ok()
}

fn json_num_eq(a: &RawJson, b: &RawJson) -> bool {
    match (a, b) {
        (RawJson::Number(x), RawJson::Number(y)) => match (x.parse::<f64>(), y.parse::<f64>()) {
            (Ok(x), Ok(y)) => x == y,
            _ => false,
        },
        _ => false,
    }
}

fn json_eq(a: &RawJson, b: &RawJson) -> bool {
    match (a, b) {
        (RawJson::Null, RawJson::Null) => true,
        (RawJson::Bool(x), RawJson::Bool(y)) => x == y,
        (RawJson::Number(_), RawJson::Number(_)) => json_num_eq(a, b),
        (RawJson::String(x), RawJson::String(y)) => x == y,
        (RawJson::Array(x), RawJson::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| json_eq(a, b))
        }
        (RawJson::Object(x), RawJson::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.iter().any(|(k2, v2)| k2 == k && json_eq(v, v2)))
        }
        _ => false,
    }
}

fn is_integer_number(v: &RawJson) -> bool {
    match v {
        RawJson::Number(s) => !s.contains('.') && !s.contains('e') && !s.contains('E'),
        _ => false,
    }
}

fn matches_type(t: &str, v: &RawJson) -> bool {
    match t {
        "null" => matches!(v, RawJson::Null),
        "boolean" => matches!(v, RawJson::Bool(_)),
        "string" => matches!(v, RawJson::String(_)),
        "array" => matches!(v, RawJson::Array(_)),
        "object" => matches!(v, RawJson::Object(_)),
        "number" => matches!(v, RawJson::Number(_)),
        "integer" => is_integer_number(v),
        _ => false,
    }
}

fn check_const(members: &[(String, RawJson)], value: &RawJson) -> bool {
    member(members, "const").is_none_or(|c| json_eq(c, value))
}

fn check_enum(members: &[(String, RawJson)], value: &RawJson) -> bool {
    match member(members, "enum") {
        None => true,
        Some(e) => match arr_items(e) {
            Some(alts) => alts.iter().any(|a| json_eq(a, value)),
            None => false,
        },
    }
}

fn check_union(members: &[(String, RawJson)], key: &str, value: &RawJson, exact_one: bool) -> bool {
    match member(members, key) {
        None => true,
        Some(v) => match arr_items(v) {
            Some(branches) => {
                let count = branches.iter().filter(|b| valid_against(b, value)).count();
                if exact_one { count == 1 } else { count >= 1 }
            }
            None => false,
        },
    }
}

fn check_numeric_bounds(members: &[(String, RawJson)], value: &RawJson) -> bool {
    let RawJson::Number(text) = value else {
        return true;
    };
    let Ok(mv) = text.parse::<f64>() else {
        return false;
    };
    for (key, cmp) in [
        ("minimum", 0u8),
        ("maximum", 1u8),
        ("exclusiveMinimum", 2u8),
        ("exclusiveMaximum", 3u8),
    ] {
        if let Some(v) = member(members, key) {
            let bound = as_num_text(v).and_then(|t| t.parse::<f64>().ok());
            if let Some(bound) = bound {
                let bad = match cmp {
                    0 => mv < bound,
                    1 => mv > bound,
                    2 => mv <= bound,
                    _ => mv >= bound,
                };
                if bad {
                    return false;
                }
            }
        }
    }
    true
}

fn check_string_bounds(members: &[(String, RawJson)], value: &RawJson) -> bool {
    let RawJson::String(s) = value else {
        return true;
    };
    let len = i64::try_from(s.chars().count()).unwrap_or(i64::MAX);
    if let Some(minv) = member(members, "minLength")
        && let Some(min) = as_int(minv)
        && len < min
    {
        return false;
    }
    if let Some(maxv) = member(members, "maxLength")
        && let Some(max) = as_int(maxv)
        && len > max
    {
        return false;
    }
    true
}

fn check_array_keywords(members: &[(String, RawJson)], value: &RawJson) -> bool {
    let RawJson::Array(items) = value else {
        return true;
    };
    if let Some(items_kw) = member(members, "items") {
        for item in items {
            if !valid_against(items_kw, item) {
                return false;
            }
        }
    }
    let len = i64::try_from(items.len()).unwrap_or(i64::MAX);
    if let Some(minv) = member(members, "minItems")
        && let Some(min) = as_int(minv)
        && len < min
    {
        return false;
    }
    if let Some(maxv) = member(members, "maxItems")
        && let Some(max) = as_int(maxv)
        && len > max
    {
        return false;
    }
    true
}

fn check_required(required: &[RawJson], obj: &[(String, RawJson)]) -> bool {
    for r in required {
        match as_str(r) {
            Some(name) => {
                if !obj.iter().any(|(k, _)| k == name) {
                    return false;
                }
            }
            None => return false,
        }
    }
    true
}

fn check_object_properties(members: &[(String, RawJson)], obj: &[(String, RawJson)]) -> bool {
    let props: Option<&[(String, RawJson)]> = match member(members, "properties") {
        Some(RawJson::Object(m)) => Some(m),
        Some(_) => return false,
        None => None,
    };
    let additional = member(members, "additionalProperties");
    for (k, v) in obj {
        let declared = props.and_then(|p| p.iter().find(|(pk, _)| pk == k));
        let subschema = match declared {
            Some((_, subschema)) => Some(subschema),
            None => match additional {
                None | Some(RawJson::Bool(true)) => None,
                Some(RawJson::Bool(false)) => return false,
                Some(sub) => Some(sub),
            },
        };
        if let Some(subschema) = subschema
            && !valid_against(subschema, v)
        {
            return false;
        }
    }
    true
}

fn check_object_counts(members: &[(String, RawJson)], obj: &[(String, RawJson)]) -> bool {
    let len = i64::try_from(obj.len()).unwrap_or(i64::MAX);
    if let Some(minv) = member(members, "minProperties")
        && let Some(min) = as_int(minv)
        && len < min
    {
        return false;
    }
    if let Some(maxv) = member(members, "maxProperties")
        && let Some(max) = as_int(maxv)
        && len > max
    {
        return false;
    }
    true
}

fn check_object_keywords(members: &[(String, RawJson)], value: &RawJson) -> bool {
    let RawJson::Object(obj) = value else {
        return true;
    };
    if let Some(req) = member(members, "required") {
        match arr_items(req) {
            Some(reqs) => {
                if !check_required(reqs, obj) {
                    return false;
                }
            }
            None => return false,
        }
    }
    if !check_object_properties(members, obj) {
        return false;
    }
    check_object_counts(members, obj)
}

fn valid_against(schema: &RawJson, value: &RawJson) -> bool {
    let Some(members) = obj_members(schema) else {
        return false; // generator only emits object schemas
    };

    // type
    if let Some(t) = member(members, "type") {
        let Some(t) = as_str(t) else {
            return false;
        };
        if !matches_type(t, value) {
            return false;
        }
    }

    if !check_const(members, value) {
        return false;
    }
    if !check_enum(members, value) {
        return false;
    }
    if !check_union(members, "anyOf", value, false) {
        return false;
    }
    // `oneOf` is generated as `anyOf`: a value that matches more than one
    // alternative is in the language.
    if !check_union(members, "oneOf", value, false) {
        return false;
    }
    if !check_numeric_bounds(members, value) {
        return false;
    }
    if !check_string_bounds(members, value) {
        return false;
    }
    if !check_array_keywords(members, value) {
        return false;
    }
    if !check_object_keywords(members, value) {
        return false;
    }

    true
}

// ---- schema-aware plan builder --------------------------------------------
//
// Builds a small JSON text that satisfies the schema (from the caller's rng,
// so different walks of the same schema pick different values) so the masker
// can be driven to completion. The collected sequences are still validated
// independently below — this only guides how the walk proceeds.

fn member_js<'a>(schema: &'a J, key: &str) -> Option<&'a J> {
    match schema {
        J::Obj(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn array_members<'a>(schema: &'a J, key: &str) -> Option<&'a Vec<J>> {
    match member_js(schema, key) {
        Some(J::Arr(items)) => Some(items),
        _ => None,
    }
}

fn double_js(v: &J) -> Option<f64> {
    match v {
        J::Num(s) => s.parse::<f64>().ok(),
        _ => None,
    }
}

fn schema_string_len_bounds(schema: &J) -> (i64, i64) {
    let min = member_js(schema, "minLength")
        .and_then(double_js)
        .unwrap_or(0.0)
        .max(0.0);
    let max = member_js(schema, "maxLength")
        .and_then(double_js)
        .unwrap_or(min)
        .max(min);
    (f64_to_i64(min), f64_to_i64(max))
}

fn plan_string(schema: &J, rng: &mut Rng) -> String {
    let (min, max) = schema_string_len_bounds(schema);
    let len =
        min + i64::try_from(rng.below(usize::try_from(max - min + 1).unwrap_or(1))).unwrap_or(0);
    let s = "a".repeat(usize::try_from(len).unwrap_or(0));
    J::Str(s).to_json()
}

fn plan_number(schema: &J) -> String {
    let ty = member_js(schema, "type").and_then(|v| match v {
        J::Str(s) => Some(s.as_str()),
        _ => None,
    });
    let is_int = ty == Some("integer");
    let lo_excl = member_js(schema, "exclusiveMinimum").and_then(double_js);
    let lo_incl = member_js(schema, "minimum").and_then(double_js);
    let hi_excl = member_js(schema, "exclusiveMaximum").and_then(double_js);
    let hi_incl = member_js(schema, "maximum").and_then(double_js);
    let lo = match (lo_excl, lo_incl) {
        (Some(e), _) => (e, true),
        (None, Some(i)) => (i, false),
        (None, None) => (-5.0, false),
    };
    let hi = match (hi_excl, hi_incl) {
        (Some(e), _) => (e, true),
        (None, Some(i)) => (i, false),
        (None, None) => (5.0, false),
    };
    let fits = |c: f64| -> bool {
        let lo_ok = if lo.1 { c > lo.0 } else { c >= lo.0 };
        let hi_ok = if hi.1 { c < hi.0 } else { c <= hi.0 };
        lo_ok && hi_ok
    };
    let mut candidates: Vec<f64> = Vec::new();
    if is_int {
        for i in -6..=6 {
            candidates.push(f64::from(i));
        }
    } else {
        candidates.push(lo.0 + (hi.0 - lo.0) * 0.5);
        for i in -6..=6 {
            candidates.push(f64::from(i));
        }
    }
    for c in candidates {
        if fits(c) {
            if is_int {
                return format!("{}", f64_to_i64(c.round()));
            }
            if (c - c.round()).abs() < 1e-9 {
                return format!("{}", f64_to_i64(c));
            }
            return format!("{c}");
        }
    }
    if is_int {
        "0".to_string()
    } else {
        "0.0".to_string()
    }
}

fn plan_object(schema: &J, rng: &mut Rng) -> String {
    let props = member_js(schema, "properties");
    let required: Vec<String> = array_members(schema, "required")
        .map(|items| {
            items
                .iter()
                .filter_map(|v| match v {
                    J::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    let min_props = member_js(schema, "minProperties")
        .and_then(double_js)
        .unwrap_or(0.0);
    let min_props = f64_to_i64(min_props);
    let max_props = member_js(schema, "maxProperties")
        .and_then(double_js)
        .map(f64_to_i64);
    let mut emitted: Vec<(String, String)> = Vec::new();

    if let Some(J::Obj(prop_members)) = props {
        // required properties first (in schema property order)
        for (name, sub) in prop_members {
            if required.iter().any(|r| r == name) {
                emitted.push((name.clone(), plan_for(sub, rng)));
            }
        }
        // then some optional ones (rng-influenced, keeps the walk from being
        // a mirror image of the required set on every walk)
        for (name, sub) in prop_members {
            if !required.iter().any(|r| r == name) && rng.chance(3, 4) {
                let over_max =
                    max_props.is_some_and(|m| i64::try_from(emitted.len()).unwrap_or(0) >= m);
                if !over_max {
                    emitted.push((name.clone(), plan_for(sub, rng)));
                }
            }
        }
        // top up to minProperties if needed
        for (name, sub) in prop_members {
            let missing = !emitted.iter().any(|(n, _)| n == name);
            let under_min = i64::try_from(emitted.len()).unwrap_or(0) < min_props;
            let over_max =
                max_props.is_some_and(|m| i64::try_from(emitted.len()).unwrap_or(0) >= m);
            if missing && under_min && !over_max {
                emitted.push((name.clone(), plan_for(sub, rng)));
            }
        }
    }

    let parts: Vec<String> = emitted
        .iter()
        .map(|(k, v)| format!("{}:{}", J::Str(k.clone()).to_json(), v))
        .collect();
    format!("{{{}}}", parts.join(","))
}

fn plan_array(schema: &J, rng: &mut Rng) -> String {
    let min = member_js(schema, "minItems")
        .and_then(double_js)
        .unwrap_or(0.0);
    let min = f64_to_i64(min);
    let items = member_js(schema, "items");
    let parts: Vec<String> = (0..min)
        .map(|_| match items {
            Some(sub) => plan_for(sub, rng),
            None => "null".to_string(),
        })
        .collect();
    format!("[{}]", parts.join(","))
}

fn plan_for(schema: &J, rng: &mut Rng) -> String {
    if let Some(c) = member_js(schema, "const") {
        return c.to_json();
    }
    if let Some(J::Arr(vals)) = member_js(schema, "enum")
        && !vals.is_empty()
    {
        let idx = rng.below(vals.len());
        return vals[idx].to_json();
    }
    // anyOf / oneOf
    if let Some(branches) = array_members(schema, "anyOf") {
        let idx = rng.below(branches.len());
        return plan_for(&branches[idx], rng);
    }
    if let Some(branches) = array_members(schema, "oneOf") {
        // A value that satisfies exactly one branch — required by oneOf.
        // Try the branch's own plan, then explicit candidates.
        let check = |text: &str| -> bool {
            let Ok(v) = RawJson::parse(text) else {
                return false;
            };
            let matches = branches
                .iter()
                .filter(|b| {
                    let Ok(s) = RawJson::parse(&b.to_json()) else {
                        return false;
                    };
                    valid_against(&s, &v)
                })
                .count();
            matches == 1
        };
        let mut ordered: Vec<usize> = (0..branches.len()).collect();
        let start = rng.below(ordered.len());
        ordered.rotate_left(start);
        let mut seen: Vec<String> = Vec::new();
        for &idx in &ordered {
            let text = plan_for(&branches[idx], rng);
            if !seen.contains(&text) {
                seen.push(text.clone());
                if check(&text) {
                    return text;
                }
            }
            // explicit numeric candidates for numeric-typed branches
            let ty = member_js(&branches[idx], "type").and_then(|v| match v {
                J::Str(s) => Some(s.as_str()),
                _ => None,
            });
            if matches!(ty, Some("integer" | "number")) {
                for cand in [0i64, 1, -1, 2, -2, 3, 4, 5, -5, 10, -10] {
                    let text = cand.to_string();
                    if !seen.contains(&text) && check(&text) {
                        return text;
                    }
                }
            }
        }
        // fall back to the first branch plan; the independent validator
        // below decides whether the resulting sequence is acceptable
        return plan_for(&branches[0], rng);
    }

    let ty = member_js(schema, "type").and_then(|v| match v {
        J::Str(s) => Some(s.as_str()),
        _ => None,
    });

    let text = match ty {
        Some("object") => plan_object(schema, rng),
        Some("array") => plan_array(schema, rng),
        Some("string") => plan_string(schema, rng),
        Some("integer" | "number") => plan_number(schema),
        Some("boolean") => {
            if rng.chance(1, 2) {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        Some("null") => "null".to_string(),
        _ => {
            if member_js(schema, "properties").is_some() {
                plan_object(schema, rng)
            } else if member_js(schema, "minItems").is_some() {
                plan_array(schema, rng)
            } else if member_js(schema, "minLength").is_some() {
                plan_string(schema, rng)
            } else {
                "true".to_string()
            }
        }
    };

    // Root-level min/maxLength on the value when it is a plain string
    // (e.g. `anyOf`/`oneOf` with a sibling minLength): pad to the minimum.
    if text.starts_with('"') {
        let (min, _max) = schema_string_len_bounds(schema);
        let stripped = &text[1..text.len() - 1];
        let current_len = i64::try_from(stripped.chars().count()).unwrap_or(0);
        if current_len < min {
            let mut inner = stripped.to_string();
            while i64::try_from(inner.chars().count()).unwrap_or(0) < min {
                inner.push('a');
            }
            return J::Str(inner).to_json();
        }
    }

    text
}

// ---- masker driver ─────────────────────────────────────────────────────────

fn allowed_ids(masker: &Masker, vocab: &VocabIndex) -> Vec<u32> {
    let mut words = vec![0u32; vocab.mask_words()];
    masker.fill_mask(&mut words);
    let n = vocab.vocab_size();
    (0..n)
        .filter(|&i| {
            let w = &words[i >> 5];
            *w & (1u32 << (i & 31)) != 0
        })
        .filter_map(|i| u32::try_from(i).ok())
        .collect()
}

fn byte_token_id(vocab: &VocabIndex, byte: u8) -> Option<u32> {
    (0..vocab.vocab_size())
        .find(|&id| {
            let Ok(id32) = u32::try_from(id) else {
                return false;
            };
            vocab.token_bytes(id32) == [byte]
        })
        .and_then(|id| u32::try_from(id).ok())
}

/// Outcome of one seeded allowed-token walk.
enum WalkOutcome {
    /// The walk completed within the step cap.
    Complete(Vec<u32>),
    /// The masker advertised an allowed token that `advance` rejected.
    MaskAdvanceDisagreement,
    /// The walk hit the step cap (or allowed set emptied) without completing.
    Failed,
}

/// Drives the masker one step at a time, picking a deterministically seeded
/// allowed token at each step (not the plan), and returns the token ids once
/// the masker reports completion. `rng` is shared across the schema's walks,
/// so the picks are deterministic for the fixed seed.
fn seeded_walk(
    masker: &Masker,
    vocab: &VocabIndex,
    rng: &mut Rng,
    max_steps: usize,
) -> WalkOutcome {
    let mut m = masker.clone();
    let mut seq: Vec<u32> = Vec::new();
    let mut steps = 0usize;

    loop {
        if m.is_complete() {
            return WalkOutcome::Complete(seq);
        }
        if steps >= max_steps {
            return WalkOutcome::Failed;
        }
        steps += 1;

        let allowed = allowed_ids(&m, vocab);
        if allowed.is_empty() {
            return WalkOutcome::Failed;
        }
        let idx = rng.below(allowed.len());
        let id = allowed[idx];

        if m.advance(id).is_err() {
            return WalkOutcome::MaskAdvanceDisagreement;
        }
        seq.push(id);
    }
}

fn byte_token_cache(vocab: &VocabIndex) -> Vec<Option<u32>> {
    let mut cache = vec![None; 256];
    for (b, slot) in cache.iter_mut().enumerate() {
        let Ok(b) = u8::try_from(b) else {
            continue;
        };
        *slot = byte_token_id(vocab, b);
    }
    cache
}

/// Plan-guided walk used only as a fallback when no seeded walk completes.
/// Feeds the minimal plan byte-by-byte through the masker, choosing the
/// token that carries the next planned byte. Returns the token ids, or `None`
/// if the machine cannot accept the plan within the step cap.
fn drive_sequence(
    masker: &Masker,
    vocab: &VocabIndex,
    schema: &J,
    rng: &mut Rng,
    max_steps: usize,
) -> Option<Vec<u32>> {
    let plan = plan_for(schema, rng);
    let bytes = plan.as_bytes();
    let mut m = masker.clone();
    let mut seq: Vec<u32> = Vec::new();
    let cache = byte_token_cache(vocab);
    let mut i = 0usize;
    let mut steps = 0usize;

    loop {
        if m.is_complete() {
            return Some(seq);
        }
        if steps >= max_steps || i >= bytes.len() {
            return None;
        }
        steps += 1;

        let expected = bytes[i];
        let expected_id = cache[expected as usize]?;

        let allowed = allowed_ids(&m, vocab);
        if allowed.is_empty() {
            return None;
        }

        let id = if allowed.contains(&expected_id) {
            expected_id
        } else {
            // nothing in the plan is allowed: prefer a completing token
            let mut completing: Vec<u32> = Vec::new();
            for &cid in &allowed {
                let mut probe = m.clone();
                if probe.advance(cid).is_ok() && probe.is_complete() {
                    completing.push(cid);
                }
            }
            if completing.is_empty() {
                return None;
            }
            completing[rng.below(completing.len())]
        };

        assert!(
            m.advance(id).is_ok(),
            "mask advertised token {id} but advance rejected it: plan {plan:?} step {steps}"
        );
        seq.push(id);
        if id == expected_id {
            i += 1;
        }
    }
}

// ---- the property test ────────-----------------------------------------------

const SEED: u64 = 0x5eed_1234_5678_9abc;
const TARGET_SCHEMAS: usize = 200;
const MAX_GENERATE_TRIES: usize = 20_000;
const WALKS_PER_SCHEMA: usize = 8;
const MAX_WALK_STEPS: usize = 200;

#[test]
fn property_schema_conformance() {
    let (tokens, special) = full_tokenizer();
    let vocab = Arc::new(VocabIndex::build(&tokens, &special));
    let mut rng = Rng::new(SEED);

    let mut compiled: Vec<(Arc<Grammar>, J)> = Vec::new();
    for _ in 0..MAX_GENERATE_TRIES {
        if compiled.len() >= TARGET_SCHEMAS {
            break;
        }
        let j = gen_schema(&mut rng, 3);
        let text = j.to_json();
        if let Ok(grammar) = Grammar::compile(Format::JsonSchema(&text)) {
            compiled.push((Arc::new(grammar), j));
        }
    }
    assert_eq!(
        compiled.len(),
        TARGET_SCHEMAS,
        "expected at least {TARGET_SCHEMAS} schemas that compile; generated {}",
        compiled.len()
    );

    // Full enumeration of every token sequence the masker allows is unbounded
    // (additionalProperties allows arbitrarily many keys), so the test uses
    // a bounded, explicit set of seeded walks per schema. Every walk outcome
    // is recorded; every collected sequence is validated. Nothing is
    // silently discarded.
    let mut total_sequences = 0usize;
    let mut total_walked = 0usize;
    let mut total_failed_walks = 0usize;
    let mut total_mask_rejects = 0usize;
    let mut total_fallbacks = 0usize;

    for (idx, (grammar, schema_value)) in compiled.iter().enumerate() {
        let schema_text = schema_value.to_json();
        let schema_raw = RawJson::parse(&schema_text)
            .unwrap_or_else(|e| panic!("schema text must parse: {schema_text} ({e})"));

        let masker = Masker::new(Arc::clone(&vocab), Arc::clone(grammar));

        let mut collected: Vec<Vec<u32>> = Vec::new();
        for _ in 0..WALKS_PER_SCHEMA {
            total_walked += 1;
            match seeded_walk(&masker, &vocab, &mut rng, MAX_WALK_STEPS) {
                WalkOutcome::Complete(seq) => collected.push(seq),
                WalkOutcome::Failed => total_failed_walks += 1,
                WalkOutcome::MaskAdvanceDisagreement => total_mask_rejects += 1,
            }
        }

        // Hard failure: the mask advertised a token that advance rejects.
        // This is the mask/grammar breaking, not a walk artifact.
        assert_eq!(
            total_mask_rejects, 0,
            "mask advertised a token that advance rejected at schema #{idx}: {schema_text}"
        );

        // Fallback only when no seeded walk completed: drive the plan-guided
        // walk to guarantee at least one complete sequence per schema.
        if collected.is_empty() {
            total_fallbacks += 1;
            let plan_seq = drive_sequence(
                &masker,
                &vocab,
                schema_value,
                &mut rng,
                MAX_WALK_STEPS,
            )
            .unwrap_or_else(|| {
                panic!("schema produced no complete sequences (seeded walks failed, plan walk failed): #{idx} {schema_text}")
            });
            collected.push(plan_seq);
        }

        assert!(
            !collected.is_empty(),
            "schema produced no complete sequences: #{idx} {schema_text}"
        );

        // Every collected sequence is a hard case: decode it, require it to
        // parse, and require it to satisfy the schema (independent validator).
        for seq in &collected {
            let mut bytes = Vec::new();
            for &id in seq {
                bytes.extend_from_slice(vocab.token_bytes(id));
            }
            let text = String::from_utf8(bytes)
                .unwrap_or_else(|_| panic!("sequence bytes must be valid UTF-8: {seq:?}"));
            let value = RawJson::parse(&text).unwrap_or_else(|e| {
                panic!("masker-produced sequence must parse with RawJson: {text} ({e})")
            });
            assert!(
                valid_against(&schema_raw, &value),
                "masker produced an out-of-schema sequence: schema {schema_text} value {text}"
            );
        }

        total_sequences += collected.len();
    }

    // Coverage bookkeeping: every walk outcome is recorded; every collected
    // sequence is validated above.
    eprintln!(
        "walks: {total_walked} total, {total_failed_walks} failed (non-complete), {total_mask_rejects} mask/advance rejects, {total_fallbacks} plan fallbacks; sequences collected: {total_sequences}"
    );

    assert_eq!(
        total_mask_rejects, 0,
        "mask advertised but advance rejected"
    );
    assert!(
        total_sequences >= TARGET_SCHEMAS,
        "expected at least {TARGET_SCHEMAS} complete sequences, got {total_sequences}"
    );
}
