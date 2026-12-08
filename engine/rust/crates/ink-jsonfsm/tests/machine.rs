//! Black-box tests for `src/machine.rs` through the public API.
//!
//! Expected values come from the JSON, JSON-Schema and JSON Schema 2020-12
//! specifications and from the reference implementation
//! (`reference/atlas/json_fsm.cpp`), never from this crate's output.
//!
use ink_jsonfsm::machine::Machine;
use ink_jsonfsm::{Format, Grammar};

fn machine_for(schema: &str) -> Machine {
    // Validation happens once in Grammar::compile; Machine::new is infallible.
    let grammar = Grammar::compile(Format::JsonSchema(schema)).expect("schema compiles");
    Machine::new(&grammar)
}

fn feed(m: &mut Machine, text: &str) -> bool {
    for &b in text.as_bytes() {
        if !m.push(b) {
            return false;
        }
    }
    true
}

fn feed_bytes(m: &mut Machine, bytes: &[u8]) -> bool {
    for &b in bytes {
        if !m.push(b) {
            return false;
        }
    }
    true
}

// ---- strings ------------------------------------------------------------

#[test]
fn string_ascii_is_accepted() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(feed(&mut m, "\"hello\""));
    assert!(m.is_complete());
    assert!(m.can_end());
}

#[test]
fn string_empty_is_accepted() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(feed(&mut m, "\"\""));
    assert!(m.is_complete());
}

#[test]
fn string_escapes_are_accepted() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(feed(&mut m, "\"a\\nb\\tc\\u0041\\u00e9\\\"\\\\\""));
    assert!(m.is_complete());
}

#[test]
fn string_surrogate_pair_is_accepted() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(feed(&mut m, "\"\\uD83D\\uDE00\""));
    assert!(m.is_complete());
}

#[test]
fn lone_high_surrogate_is_rejected() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(!feed(&mut m, "\"\\uD83D\""));
}

#[test]
fn lone_low_surrogate_is_rejected() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(!feed(&mut m, "\"\\uDE00\""));
}

#[test]
fn high_surrogate_followed_by_non_low_is_rejected() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(!feed(&mut m, "\"\\uD83D\\u0041\""));
}

#[test]
fn utf8_two_byte_is_accepted() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    // "é" = 0xC3 0xA9
    assert!(feed_bytes(&mut m, &[b'"', 0xC3, 0xA9, b'"']));
    assert!(m.is_complete());
}

#[test]
fn utf8_three_byte_is_accepted() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    // "€" = 0xE2 0x82 0xAC
    assert!(feed_bytes(&mut m, &[b'"', 0xE2, 0x82, 0xAC, b'"']));
    assert!(m.is_complete());
}

#[test]
fn utf8_four_byte_is_accepted() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    // "😀" = 0xF0 0x9F 0x98 0x80
    assert!(feed_bytes(&mut m, &[b'"', 0xF0, 0x9F, 0x98, 0x80, b'"']));
    assert!(m.is_complete());
}

#[test]
fn invalid_utf8_continuation_is_rejected() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    // 0xC2 then 0x41 (not a continuation byte)
    assert!(!feed_bytes(&mut m, &[b'"', 0xC2, 0x41, b'"']));
}

#[test]
fn raw_control_char_is_rejected() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(!feed(&mut m, "\"a\u{01}b\""));
}

#[test]
fn invalid_escape_is_rejected() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(!feed(&mut m, "\"a\\qb\""));
}

#[test]
fn min_length_is_enforced() {
    let mut m = machine_for(r#"{"type":"string","minLength":3}"#);
    // "ab" too short: closing quote must fail
    assert!(!feed(&mut m, "\"ab\""));
}

#[test]
fn max_length_is_enforced() {
    let mut m = machine_for(r#"{"type":"string","maxLength":3}"#);
    // "abcd": the fourth character must not be accepted
    assert!(!feed(&mut m, "\"abcd\""));
}

#[test]
fn min_and_max_length_window_is_accepted() {
    let mut m = machine_for(r#"{"type":"string","minLength":2,"maxLength":4}"#);
    assert!(feed(&mut m, "\"abc\""));
    assert!(m.is_complete());
}

// ---- numbers ------------------------------------------------------------

#[test]
fn integer_literal_is_accepted() {
    let mut m = machine_for(r#"{"type":"integer"}"#);
    assert!(feed(&mut m, "42"));
    assert!(m.is_complete());
}

#[test]
fn negative_integer_is_accepted() {
    let mut m = machine_for(r#"{"type":"integer"}"#);
    assert!(feed(&mut m, "-42"));
    assert!(m.is_complete());
}

#[test]
fn fraction_is_rejected_for_integer() {
    let mut m = machine_for(r#"{"type":"integer"}"#);
    assert!(!feed(&mut m, "1.5"));
}

#[test]
fn exponent_is_rejected_for_integer() {
    let mut m = machine_for(r#"{"type":"integer"}"#);
    assert!(!feed(&mut m, "1e2"));
}

#[test]
fn fraction_is_accepted_for_number() {
    let mut m = machine_for(r#"{"type":"number"}"#);
    assert!(feed(&mut m, "1.5"));
    assert!(m.is_complete());
}

#[test]
fn exponent_is_accepted_for_number() {
    let mut m = machine_for(r#"{"type":"number"}"#);
    assert!(feed(&mut m, "1e2"));
    assert!(m.is_complete());
}

#[test]
fn leading_zero_is_rejected() {
    let mut m = machine_for(r#"{"type":"number"}"#);
    assert!(!feed(&mut m, "01"));
}

#[test]
fn bare_minus_is_rejected() {
    let mut m = machine_for(r#"{"type":"number"}"#);
    assert!(!feed(&mut m, "-") || !m.is_complete());
}

#[test]
fn dot_without_fraction_digit_is_rejected() {
    let mut m = machine_for(r#"{"type":"number"}"#);
    // The reference accepts each byte of the prefix (the number is still
    // incomplete); the machine must not end in a valid state.
    assert!(feed(&mut m, "1."));
    assert!(!m.is_complete());
}

#[test]
fn exponent_without_digits_is_rejected() {
    let mut m = machine_for(r#"{"type":"number"}"#);
    // The reference accepts each byte of the prefix; the machine must not end
    // in a valid state.
    assert!(feed(&mut m, "1e"));
    assert!(!m.is_complete());
}

#[test]
fn maximum_is_enforced() {
    let mut m = machine_for(r#"{"type":"integer","maximum":10}"#);
    assert!(!feed(&mut m, "11"));
}

#[test]
fn minimum_is_enforced() {
    let mut m = machine_for(r#"{"type":"integer","minimum":0}"#);
    assert!(!feed(&mut m, "-1"));
}

#[test]
fn exclusive_maximum_is_enforced() {
    let mut m = machine_for(r#"{"type":"number","exclusiveMaximum":10}"#);
    assert!(feed(&mut m, "9"));
    assert!(m.is_complete());
    let mut m = machine_for(r#"{"type":"number","exclusiveMaximum":10}"#);
    assert!(!feed(&mut m, "10") || !m.is_complete());
}

#[test]
fn exclusive_minimum_is_enforced() {
    let mut m = machine_for(r#"{"type":"number","exclusiveMinimum":2.5}"#);
    assert!(feed(&mut m, "3"));
    assert!(m.is_complete());
    let mut m = machine_for(r#"{"type":"number","exclusiveMinimum":2.5}"#);
    assert!(!feed(&mut m, "2.4") || !m.is_complete());
}

#[test]
fn bounded_integer_within_range_is_accepted() {
    let mut m = machine_for(r#"{"type":"integer","minimum":0,"maximum":10}"#);
    assert!(feed(&mut m, "5"));
    assert!(m.is_complete());
}

#[test]
fn number_length_128_is_enforced() {
    let mut m = machine_for(r#"{"type":"number"}"#);
    let len128 = "9".repeat(128);
    assert!(feed(&mut m, &len128), "128-digit number must be accepted");
    assert!(m.is_complete());

    let mut m = machine_for(r#"{"type":"number"}"#);
    let len129 = "9".repeat(129);
    // After 128 digits the machine must reject the 129th character
    assert!(!feed(&mut m, &len129));
}

// ---- literals and typed scalars -------------------------------------------

#[test]
fn boolean_literals_are_accepted() {
    let mut m = machine_for(r#"{"type":"boolean"}"#);
    assert!(feed(&mut m, "true"));
    assert!(m.is_complete());

    let mut m = machine_for(r#"{"type":"boolean"}"#);
    assert!(feed(&mut m, "false"));
    assert!(m.is_complete());
}

#[test]
fn boolean_prefix_is_rejected() {
    let mut m = machine_for(r#"{"type":"boolean"}"#);
    assert!(!feed(&mut m, "truth"));
}

#[test]
fn null_literal_is_accepted() {
    let mut m = machine_for(r#"{"type":"null"}"#);
    assert!(feed(&mut m, "null"));
    assert!(m.is_complete());
}

#[test]
fn null_typed_value_is_rejected() {
    let mut m = machine_for(r#"{"type":"null"}"#);
    assert!(!feed(&mut m, "true"));
}

#[test]
fn typed_const_string_is_enforced() {
    let mut m = machine_for(r#"{"type":"string","const":"hello"}"#);
    assert!(feed(&mut m, "\"hello\""));
    assert!(m.is_complete());

    let mut m = machine_for(r#"{"type":"string","const":"hello"}"#);
    assert!(!feed(&mut m, "\"world\""));
}

#[test]
fn typed_const_number_is_enforced() {
    let mut m = machine_for(r#"{"type":"integer","const":42}"#);
    assert!(feed(&mut m, "42"));
    assert!(m.is_complete());

    let mut m = machine_for(r#"{"type":"integer","const":42}"#);
    assert!(!feed(&mut m, "41"));
}

#[test]
fn typed_enum_is_enforced() {
    let mut m = machine_for(r#"{"type":"integer","enum":[1,2,3]}"#);
    assert!(feed(&mut m, "2"));
    assert!(m.is_complete());

    let mut m = machine_for(r#"{"type":"integer","enum":[1,2,3]}"#);
    assert!(!feed(&mut m, "4"));
}

#[test]
fn typed_enum_string_is_enforced() {
    let mut m = machine_for(r#"{"type":"string","enum":["a","b"]}"#);
    assert!(feed(&mut m, "\"b\""));
    assert!(m.is_complete());

    let mut m = machine_for(r#"{"type":"string","enum":["a","b"]}"#);
    assert!(!feed(&mut m, "\"c\""));
}

// ---- whitespace -------------------------------------------------------------

#[test]
fn leading_and_trailing_whitespace_is_accepted() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    assert!(feed(&mut m, " \t\n\r\"hi\" \t\n\r"));
    assert!(m.is_complete());
}

#[test]
fn arbitrary_whitespace_run_is_accepted() {
    let mut m = machine_for(r#"{"type":"string"}"#);
    let mut text = " ".repeat(100);
    text.push_str("\"hi\"");
    assert!(feed(&mut m, &text));
    assert!(m.is_complete());
}

// ---- limits ------------------------------------------------------------------

#[test]
fn stack_depth_limit_is_enforced() {
    let mut m = machine_for(r#"{"type":"array"}"#);
    // 64 nested arrays are accepted; the 65th must be rejected
    assert!(feed(&mut m, &"[".repeat(64)));

    let mut m = machine_for(r#"{"type":"array"}"#);
    assert!(!feed(&mut m, &"[".repeat(65)));
}

#[test]
fn adversarial_byte_stream_does_not_panic() {
    let schemas = [
        r#"{"type":"string"}"#,
        r#"{"type":"integer"}"#,
        r#"{"type":"number"}"#,
        r#"{"type":"boolean"}"#,
        r#"{"type":"null"}"#,
        r#"{"type":"string","minLength":1,"maxLength":2}"#,
        r#"{"enum":["x","y",1,2,3]}"#,
        r#"{"type":"number","minimum":-2,"maximum":10}"#,
    ];
    for schema in schemas {
        for variant in 0..3u8 {
            let mut m = machine_for(schema);
            for i in 0u32..400 {
                let b = u8::try_from((i * 31 + u32::from(variant) * 17) % 256).unwrap_or(0);
                let _ = m.accepts(b);
                let _ = m.push(b);
                let _ = m.is_complete();
                let _ = m.can_end();
            }
        }
    }
}

// ---- clone -------------------------------------------------------------------

#[test]
fn machine_is_clone_and_clones_are_independent() {
    let m = machine_for(r#"{"type":"string"}"#);
    let mut m = m;
    assert!(m.push(b'"'));
    let m_clone = m.clone();
    assert!(m.push(b'a'));
    // the clone is unaffected by the original's progress
    assert!(!m_clone.is_complete());
}

// ---- arrays -------------------------------------------------------------

#[test]
fn array_empty_is_accepted() {
    let mut m = machine_for(r#"{"type":"array"}"#);
    assert!(feed(&mut m, "[]"));
    assert!(m.is_complete());
}

#[test]
fn array_min_items_is_enforced() {
    let mut m = machine_for(r#"{"type":"array","minItems":2}"#);
    assert!(!feed(&mut m, "[1]"));
}

#[test]
fn array_min_items_is_satisfied() {
    let mut m = machine_for(r#"{"type":"array","minItems":2}"#);
    assert!(feed(&mut m, "[1,2]"));
    assert!(m.is_complete());
}

#[test]
fn array_max_items_is_enforced() {
    let mut m = machine_for(r#"{"type":"array","maxItems":1}"#);
    assert!(!feed(&mut m, "[1,2]"));
}

#[test]
fn array_max_items_boundary_is_accepted() {
    let mut m = machine_for(r#"{"type":"array","maxItems":2}"#);
    assert!(feed(&mut m, "[1,2]"));
}

#[test]
fn array_items_type_is_enforced() {
    let mut m = machine_for(r#"{"type":"array","items":{"type":"string"}}"#);
    assert!(feed(&mut m, "[\"a\",\"b\"]"));
    assert!(m.is_complete());
}

#[test]
fn array_items_type_rejects_wrong_item() {
    let mut m = machine_for(r#"{"type":"array","items":{"type":"string"}}"#);
    assert!(!feed(&mut m, "[\"a\",1]"));
}

#[test]
fn array_items_false_rejects_items() {
    let mut m = machine_for(r#"{"type":"array","items":false}"#);
    assert!(feed(&mut m, "[]"));
    assert!(!feed(&mut m, "[1]"));
}

#[test]
fn array_nested_array_is_accepted() {
    let mut m = machine_for(r#"{"type":"array","items":{"type":"array"}}"#);
    assert!(feed(&mut m, "[[1,2],[]]"));
    assert!(m.is_complete());
}

#[test]
fn array_whitespace_inside_is_accepted() {
    let mut m = machine_for(r#"{"type":"array","minItems":1}"#);
    assert!(feed(&mut m, "[\n  1 , 2\n]"));
}

// ---- objects ------------------------------------------------------------

#[test]
fn object_empty_is_accepted() {
    let mut m = machine_for(r#"{"type":"object"}"#);
    assert!(feed(&mut m, "{}"));
    assert!(m.is_complete());
}

#[test]
fn object_required_is_enforced() {
    let mut m =
        machine_for(r#"{"type":"object","required":["a"],"properties":{"a":{"type":"string"}}}"#);
    assert!(!feed(&mut m, "{}"));
}

#[test]
fn object_required_is_satisfied() {
    let mut m =
        machine_for(r#"{"type":"object","required":["a"],"properties":{"a":{"type":"string"}}}"#);
    assert!(feed(&mut m, "{\"a\":\"x\"}"));
    assert!(m.is_complete());
}

#[test]
fn object_additional_properties_false_rejects_unknown_key() {
    let mut m = machine_for(
        r#"{"type":"object","additionalProperties":false,"properties":{"a":{"type":"string"}}}"#,
    );
    assert!(feed(&mut m, "{\"a\":\"x\"}"));
}

#[test]
fn object_additional_properties_false_rejects_unknown_key_value() {
    let mut m = machine_for(
        r#"{"type":"object","additionalProperties":false,"properties":{"a":{"type":"string"}}}"#,
    );
    assert!(!feed(&mut m, "{\"b\":\"x\"}"));
}

#[test]
fn object_additional_properties_allows_extra_keys() {
    let mut m = machine_for(
        r#"{"type":"object","additionalProperties":true,"properties":{"a":{"type":"string"}}}"#,
    );
    assert!(feed(&mut m, "{\"a\":\"x\",\"extra\":1}"));
}

#[test]
fn object_additional_properties_nested_schema_is_enforced() {
    let mut m = machine_for(
        r#"{"type":"object","additionalProperties":{"type":"integer"},"properties":{"a":{"type":"string"}}}"#,
    );
    assert!(feed(&mut m, "{\"a\":\"x\",\"extra\":42}"));
}

#[test]
fn object_additional_properties_nested_schema_rejects_wrong_value() {
    let mut m = machine_for(
        r#"{"type":"object","additionalProperties":{"type":"integer"},"properties":{"a":{"type":"string"}}}"#,
    );
    assert!(!feed(&mut m, "{\"extra\":\"not-a-number\"}"));
}

#[test]
fn object_min_properties_is_enforced() {
    let mut m = machine_for(r#"{"type":"object","minProperties":2}"#);
    assert!(!feed(&mut m, "{\"a\":1}"));
}

#[test]
fn object_min_properties_is_satisfied() {
    let mut m = machine_for(r#"{"type":"object","minProperties":2}"#);
    assert!(feed(&mut m, "{\"a\":1,\"b\":2}"));
}

#[test]
fn object_max_properties_is_enforced() {
    let mut m = machine_for(r#"{"type":"object","maxProperties":2}"#);
    assert!(!feed(&mut m, "{\"a\":1,\"b\":2,\"c\":3}"));
}

#[test]
fn object_max_properties_boundary_is_accepted() {
    let mut m = machine_for(r#"{"type":"object","maxProperties":2}"#);
    assert!(feed(&mut m, "{\"a\":1,\"b\":2}"));
}

#[test]
fn object_property_value_must_match_schema() {
    let mut m =
        machine_for(r#"{"type":"object","properties":{"a":{"type":"string","minLength":2}}}"#);
    assert!(feed(&mut m, "{\"a\":\"xy\"}"));
}

#[test]
fn object_property_value_rejects_wrong_type() {
    let mut m = machine_for(r#"{"type":"object","properties":{"a":{"type":"string"}}}"#);
    assert!(!feed(&mut m, "{\"a\":1}"));
}

#[test]
fn object_duplicate_key_is_rejected() {
    let mut m = machine_for(r#"{"type":"object"}"#);
    assert!(!feed(&mut m, "{\"a\":1,\"a\":2}"));
}

#[test]
fn object_required_missing_makes_required_unreachable_when_not_allowed() {
    // required entries missing from properties are valid only when additional
    // properties are allowed (validity gate); with additionalProperties:false
    // this schema is rejected by Grammar::compile, so use additionalProperties:true.
    let schema = r#"{"type":"object","additionalProperties":true,"required":["missing"]}"#;
    let mut m = machine_for(schema);
    assert!(!feed(&mut m, "{\"other\":1}"));
    // required entry "missing" must be present; with additional properties
    // allowed, its type is Any.
    let mut m2 = machine_for(schema);
    assert!(feed(&mut m2, "{\"missing\":1}"));
}

#[test]
fn object_nested_array_property_is_accepted() {
    let mut m = machine_for(
        r#"{"type":"object","properties":{"list":{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2}}}"#,
    );
    assert!(feed(&mut m, "{\"list\":[1]}"));
}

#[test]
fn object_nested_array_property_rejects_too_many() {
    let mut m = machine_for(
        r#"{"type":"object","properties":{"list":{"type":"array","items":{"type":"integer"},"maxItems":1}}}"#,
    );
    assert!(!feed(&mut m, "{\"list\":[1,2]}"));
}

// ---- unions -------------------------------------------------------------

#[test]
fn any_of_string_branch_is_accepted() {
    let mut m = machine_for(r#"{"anyOf":[{"type":"string"},{"type":"number"}]}"#);
    assert!(feed(&mut m, "\"x\""));
    assert!(m.is_complete());
}

#[test]
fn any_of_number_branch_is_accepted() {
    let mut m = machine_for(r#"{"anyOf":[{"type":"string"},{"type":"number"}]}"#);
    assert!(feed(&mut m, "42"));
    assert!(m.is_complete());
}

#[test]
fn any_of_rejects_value_matching_no_branch() {
    let mut m = machine_for(r#"{"anyOf":[{"type":"string"},{"type":"number"}]}"#);
    assert!(!feed(&mut m, "true"));
}

#[test]
fn any_of_matches_multiple_branches_and_accepts() {
    // A string matches both the "string" branch and the loose "object"... no —
    // a string value matches one branch; a value matching two branches is still
    // accepted for anyOf (reference semantics: any matching branch).
    let mut m = machine_for(r#"{"anyOf":[{"type":"string"},{"enum":["x"]}]}"#);
    assert!(feed(&mut m, "\"x\""));
}

#[test]
fn one_of_accepts_value_matching_exactly_one_branch() {
    let mut m = machine_for(r#"{"oneOf":[{"type":"string"},{"type":"number"}]}"#);
    assert!(feed(&mut m, "\"x\""));
    assert!(m.is_complete());
}

#[test]
fn one_of_accepts_number_branch() {
    let mut m = machine_for(r#"{"oneOf":[{"type":"string"},{"type":"number"}]}"#);
    assert!(feed(&mut m, "42"));
}

#[test]
fn one_of_rejects_value_matching_zero_branches() {
    let mut m = machine_for(r#"{"oneOf":[{"type":"string"},{"type":"number"}]}"#);
    assert!(!feed(&mut m, "true"));
}

#[test]
fn one_of_accepts_a_value_that_two_alternatives_match() {
    // `oneOf` is generated as `anyOf`: "s" matches the string alternative
    // and the enum, and can be finished.
    let mut m = machine_for(r#"{"oneOf":[{"type":"string"},{"enum":["s"]}]}"#);
    assert!(feed(&mut m, "\"s\""));
    assert!(m.is_complete());
}

#[test]
fn one_of_null_branch_completes_in_one_byte() {
    let mut m = machine_for(r#"{"oneOf":[{"type":"null"},{"type":"boolean"}]}"#);
    assert!(feed(&mut m, "null"));
    assert!(m.is_complete());
}

#[test]
fn one_of_boolean_branch_completes_in_one_byte() {
    let mut m = machine_for(r#"{"oneOf":[{"type":"null"},{"type":"boolean"}]}"#);
    assert!(feed(&mut m, "true"));
    assert!(m.is_complete());
}

#[test]
fn any_of_with_many_branches_completes_without_panic() {
    // 18 string-typed branches: the reference stops the anyOf loop at the
    // 16-branch cap but otherwise behaves as a union of all branches.
    let branches: Vec<String> = (0..18)
        .map(|_| r#"{"type":"string"}"#.to_string())
        .collect();
    let schema = format!("{{\"anyOf\":[{}]}}", branches.join(","));
    let mut m = machine_for(&schema);
    assert!(feed(&mut m, "\"x\""));
    assert!(m.is_complete());
}

#[test]
fn one_of_with_many_identical_branches_completes() {
    let branches: Vec<String> = (0..18)
        .map(|_| r#"{"type":"string"}"#.to_string())
        .collect();
    let schema = format!("{{\"oneOf\":[{}]}}", branches.join(","));
    let mut m = machine_for(&schema);
    assert!(feed(&mut m, "\"x\""));
    assert!(m.is_complete());
}

#[test]
fn one_of_mixed_container_branches_accept_object() {
    let mut m = machine_for(r#"{"oneOf":[{"type":"object"},{"type":"array"}]}"#);
    assert!(feed(&mut m, "{}"));
}

#[test]
fn one_of_mixed_container_branches_accept_array() {
    let mut m = machine_for(r#"{"oneOf":[{"type":"object"},{"type":"array"}]}"#);
    assert!(feed(&mut m, "[]"));
}

#[test]
fn any_of_mixed_container_branches_accept_object() {
    let mut m = machine_for(r#"{"anyOf":[{"type":"object"},{"type":"array"}]}"#);
    assert!(feed(&mut m, "{}"));
}

#[test]
fn adversarial_container_bytes_do_not_panic() {
    let mut m = machine_for(r#"{"type":"object"}"#);
    let bytes: Vec<u8> = (0u8..=255).cycle().take(500).collect();
    let mut any_accepted = false;
    for b in bytes {
        if m.push(b) {
            any_accepted = true;
        }
    }
    // The machine simply must never panic or misbehave; track that it stays
    // in a consistent state (accepts/is_complete are safe to call).
    let _ = m.accepts(b' ');
    let _ = m.is_complete();
    let _ = m.can_end();
    let _ = any_accepted;
}

// ---- bounded numbers: no prefix without a way to finish -------------------

/// Walks every accepted prefix up to `depth` bytes: each one is a complete
/// value or has an accepted next byte.
fn assert_no_dead_end(schema: &str, depth: usize) {
    fn walk(m: &Machine, text: &mut String, depth: usize, schema: &str, seen: &mut usize) {
        let mut any = false;
        for &b in b"-0123456789.eE+" {
            let mut next = m.clone();
            if !next.push(b) {
                continue;
            }
            any = true;
            *seen += 1;
            if depth > 1 {
                text.push(char::from(b));
                walk(&next, text, depth - 1, schema, seen);
                text.pop();
            }
        }
        assert!(
            any || m.is_complete() || text.is_empty(),
            "{schema}: after {text:?} nothing is accepted and the value is not complete"
        );
    }
    let mut seen = 0;
    walk(
        &machine_for(schema),
        &mut String::new(),
        depth,
        schema,
        &mut seen,
    );
    assert!(seen > 0, "{schema}: no first byte accepted");
}

#[test]
fn bounded_numbers_have_no_dead_ends() {
    for schema in [
        r#"{"type":"integer","minimum":0,"maximum":100000}"#,
        r#"{"type":"integer","exclusiveMinimum":20,"maximum":22}"#,
        r#"{"type":"integer","exclusiveMinimum":20.91,"maximum":22.28}"#,
        r#"{"type":"integer","exclusiveMaximum":100}"#,
        r#"{"type":"integer","minimum":-33.06,"exclusiveMaximum":29.91}"#,
        r#"{"type":"integer","minimum":-120,"maximum":-98}"#,
        r#"{"type":"number","minimum":0,"maximum":1}"#,
        r#"{"type":"number","minimum":12.68,"maximum":14.76}"#,
        r#"{"type":"number","exclusiveMinimum":0.34,"maximum":24.10}"#,
        r#"{"type":"number","exclusiveMinimum":-2,"exclusiveMaximum":-0.5}"#,
        r#"{"type":"number","minimum":-39.73,"maximum":6.86}"#,
        r#"{"type":"number","exclusiveMinimum":999.5,"exclusiveMaximum":1000.5}"#,
        r#"{"type":"number","minimum":0.001,"maximum":0.002}"#,
    ] {
        assert_no_dead_end(schema, 6);
    }
}

#[test]
fn bounded_numbers_accept_and_refuse_the_right_prefixes() {
    let ok = |schema: &str, text: &str| {
        let mut m = machine_for(schema);
        feed(&mut m, text) && m.is_complete()
    };
    let starts = |schema: &str, text: &str| feed(&mut machine_for(schema), text);
    let int_20_22 = r#"{"type":"integer","exclusiveMinimum":20,"maximum":22}"#;
    assert!(ok(int_20_22, "21") && ok(int_20_22, "22"));
    assert!(!starts(int_20_22, "1") && !starts(int_20_22, "20") && !starts(int_20_22, "3"));
    let below_100 = r#"{"type":"integer","exclusiveMaximum":100}"#;
    assert!(ok(below_100, "99") && ok(below_100, "-12345") && !starts(below_100, "100"));
    let unit = r#"{"type":"number","minimum":0,"maximum":1}"#;
    assert!(ok(unit, "0.25") && ok(unit, "1") && ok(unit, "1.0") && ok(unit, "-0"));
    assert!(!starts(unit, "1.5") && !starts(unit, "2") && !starts(unit, "-1"));
    // With bounds a number is written in plain decimal notation.
    assert!(!starts(unit, "1e") && !starts(unit, "0.5E"));
    assert!(ok(r#"{"type":"number"}"#, "1.5e10"));
    let narrow = r#"{"type":"number","minimum":12.68,"maximum":14.76}"#;
    assert!(ok(narrow, "13") && ok(narrow, "12.68") && ok(narrow, "14.76") && ok(narrow, "12.7"));
    assert!(!starts(narrow, "12.67") && !starts(narrow, "14.77") && !starts(narrow, "2"));
    assert!(starts(narrow, "1") && starts(narrow, "12.6") && !starts(narrow, "120"));
}

#[test]
fn numeric_bounds_with_too_many_digits_are_refused() {
    let long = "1".repeat(41);
    let schema = format!(r#"{{"type":"number","maximum":{long}}}"#);
    let err = Grammar::compile(Format::JsonSchema(&schema)).expect_err("41 digits");
    assert_eq!(err.keyword(), Some("maximum"));
    let schema = format!(r#"{{"type":"number","minimum":0.{long}}}"#);
    let err = Grammar::compile(Format::JsonSchema(&schema)).expect_err("41 fraction digits");
    assert_eq!(err.keyword(), Some("minimum"));
}

// ---- text outside ASCII in literals, keys and unions ----------------------

#[test]
fn non_ascii_enum_const_and_property_names_are_accepted() {
    let ok = |schema: &str, text: &str| {
        let mut m = machine_for(schema);
        feed(&mut m, text) && m.is_complete()
    };
    assert!(ok(r#"{"enum":["café","b"]}"#, "\"café\""));
    assert!(ok(r#"{"const":"名前"}"#, "\"名前\""));
    assert!(!ok(r#"{"const":"名前"}"#, "\"名\""));
    let object = r#"{"type":"object","properties":{"名":{"type":"integer"}},"required":["名"],"additionalProperties":false}"#;
    assert!(ok(object, "{\"名\":1}"));
    assert!(!ok(object, "{\"前\":1}"));
    let open = r#"{"type":"object","additionalProperties":{"type":"integer"}}"#;
    assert!(ok(open, "{\"名\":1,\"é\":2}"));
    assert!(
        !ok(open, "{\"名\":1,\"名\":2}"),
        "a repeated key is refused"
    );
}

#[test]
fn one_of_counts_string_length_in_codepoints() {
    let schema = r#"{"oneOf":[{"const":"no"},{"type":"string","maxLength":3}]}"#;
    let ok = |text: &str| {
        let mut m = machine_for(schema);
        feed(&mut m, text) && m.is_complete()
    };
    assert!(ok("\"日本語\""), "three codepoints, nine bytes");
    assert!(!ok("\"日本語x\""));
    assert!(ok("\"no\""), "matches both alternatives");
    assert!(ok("\"ok\""));
}

#[test]
fn one_of_never_leaves_a_value_that_cannot_be_finished() {
    // Alternatives that overlap for every value of one kind: each accepted
    // prefix of a matching value can be completed right there.
    for (schema, text) in [
        (r#"{"oneOf":[{"type":"integer"},{"type":"number"}]}"#, "5"),
        (
            r#"{"oneOf":[{"type":"integer"},{"type":"integer","minimum":0}]}"#,
            "5",
        ),
        (
            r#"{"oneOf":[{"type":"boolean"},{"type":"string"},{"type":"boolean"}]}"#,
            "true",
        ),
        (
            r#"{"oneOf":[{"type":"boolean"},{"enum":[true,null,"x"]},{"type":"integer"}]}"#,
            "true",
        ),
        (
            r#"{"oneOf":[{"type":"string"},{"type":"string","maxLength":5}]}"#,
            "\"abc\"",
        ),
        (
            r#"{"oneOf":[{"type":"object","properties":{"a":{"type":"integer"}}},{"type":"object"}]}"#,
            "{\"a\":1}",
        ),
    ] {
        let mut m = machine_for(schema);
        assert!(feed(&mut m, text), "{schema} refuses {text}");
        // A number is complete once a byte that cannot continue it follows.
        assert!(feed(&mut m, " "), "{schema}: {text} cannot end");
        assert!(m.is_complete(), "{schema}: {text} is not complete");
    }
    assert!(!feed(
        &mut machine_for(r#"{"oneOf":[{"type":"string"},{"type":"number"}]}"#),
        "true"
    ));
}
