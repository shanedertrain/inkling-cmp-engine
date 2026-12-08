//! Black-box tests for `src/schema.rs` through the public API.
//! Expected values come from the JSON Schema 2020-12 keyword definitions and the
//! reference implementation (`reference/atlas/json_fsm.cpp`), never from this crate.

use ink_jsonfsm::{Format, Grammar, SchemaError};

fn reject(format: Format<'_>) -> SchemaError {
    match Grammar::compile(format) {
        Ok(_) => panic!("expected compile error, got Grammar"),
        Err(e) => e,
    }
}

#[test]
fn json_object_mode_compiles() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Grammar>();
    let g = Grammar::compile(Format::JsonObject).expect("JsonObject mode compiles");
    let _ = g;
}

#[test]
fn supported_keywords_compile() {
    let schema = r#"{
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 10},
            "age": {"type": "integer", "minimum": 0, "maximum": 150},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5}
        },
        "required": ["name"],
        "additionalProperties": false,
        "minProperties": 1,
        "maxProperties": 3
    }"#;
    Grammar::compile(Format::JsonSchema(schema)).expect("supported keywords compile");
}

#[test]
fn annotation_keywords_are_ignored() {
    let schema = r#"{
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://example.com/schema",
        "id": "example",
        "$defs": {"x": {"type": "string"}},
        "definitions": {"y": {"type": "integer"}},
        "$comment": "hi",
        "$vocabulary": "https://example.com/vocab",
        "$anchor": "anchor",
        "title": "T",
        "description": "D",
        "default": 42,
        "examples": [1, 2, 3],
        "readOnly": true,
        "writeOnly": true,
        "deprecated": true,
        "type": "object"
    }"#;
    Grammar::compile(Format::JsonSchema(schema)).expect("annotation keywords are ignored");
}

#[test]
fn unsupported_keyword_pattern_rejected_with_name() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"string","pattern":"^[a-z]+$"}"#,
    ));
    assert_eq!(e.keyword(), Some("pattern"));
}

#[test]
fn unsupported_keyword_all_of_rejected_with_name() {
    let e = reject(Format::JsonSchema(r#"{"allOf":[{"type":"string"}]}"#));
    assert_eq!(e.keyword(), Some("allOf"));
}

#[test]
fn unsupported_keyword_nested_rejected_with_name() {
    let schema = r#"{"type":"object","properties":{"a":{"type":"string","format":"email"}}}"#;
    let e = reject(Format::JsonSchema(schema));
    assert_eq!(e.keyword(), Some("format"));
}

#[test]
fn internal_ref_resolves() {
    let schema = r##"{"$defs":{"str":{"type":"string"}},"$ref":"#/$defs/str"}"##;
    Grammar::compile(Format::JsonSchema(schema)).expect("internal $ref resolves");
}

#[test]
fn ref_with_tilde_escapes_resolves() {
    let schema = r##"{"$defs":{"a/b":{"type":"integer"}},"$ref":"#/$defs/a~1b"}"##;
    Grammar::compile(Format::JsonSchema(schema)).expect("$ref with ~1 escape resolves");
}

#[test]
fn ref_escape_tilde_0_resolves() {
    let schema = r##"{"$defs":{"a~b":{"type":"integer"}},"$ref":"#/$defs/a~0b"}"##;
    Grammar::compile(Format::JsonSchema(schema)).expect("$ref with ~0 escape resolves");
}

#[test]
fn root_ref_resolves() {
    let schema = r#"{"type":"string","$defs":{}}"#;
    Grammar::compile(Format::JsonSchema(schema)).expect("root schema with internal defs compiles");
    let e = reject(Format::JsonSchema(
        r##"{"$ref":"#/$defs/missing","$defs":{}}"##,
    ));
    assert_eq!(e.keyword(), Some("$ref"));
}

#[test]
fn external_ref_rejected_with_keyword() {
    let e = reject(Format::JsonSchema(
        r#"{"$ref":"https://example.com/schema.json"}"#,
    ));
    assert_eq!(e.keyword(), Some("$ref"));
}

#[test]
fn nonexistent_internal_ref_rejected_with_keyword() {
    let e = reject(Format::JsonSchema(
        r##"{"$ref":"#/$defs/absent","$defs":{"other":{"type":"integer"}}}"##,
    ));
    assert_eq!(e.keyword(), Some("$ref"));
}

#[test]
fn ref_with_sibling_keywords_rejected() {
    let e = reject(Format::JsonSchema(
        r##"{"$ref":"#/$defs/x","type":"string","$defs":{"x":{"type":"string"}}}"##,
    ));
    assert_eq!(e.keyword(), Some("$ref"));
}

#[test]
fn ref_non_string_rejected() {
    let e = reject(Format::JsonSchema(r#"{"$ref":42}"#));
    assert_eq!(e.keyword(), Some("$ref"));
}

#[test]
fn invalid_type_name_rejected() {
    let e = reject(Format::JsonSchema(r#"{"type":"float"}"#));
    assert_eq!(e.keyword(), Some("type"));
}

#[test]
fn invalid_type_array_rejected() {
    let e = reject(Format::JsonSchema(r#"{"type":["integer","banana"]}"#));
    assert_eq!(e.keyword(), Some("type"));
}

#[test]
fn empty_type_array_rejected() {
    let e = reject(Format::JsonSchema(r#"{"type":[]}"#));
    assert_eq!(e.keyword(), Some("type"));
}

#[test]
fn enum_must_be_non_empty_array_rejected() {
    let e = reject(Format::JsonSchema(r#"{"enum":[]}"#));
    assert_eq!(e.keyword(), Some("enum"));
}

#[test]
fn enum_must_be_array_rejected() {
    let e = reject(Format::JsonSchema(r#"{"enum":"hello"}"#));
    assert_eq!(e.keyword(), Some("enum"));
}

#[test]
fn enum_value_fails_type_constraint() {
    let e = reject(Format::JsonSchema(r#"{"type":"string","enum":[42]}"#));
    assert_eq!(e.keyword(), Some("enum"));
}

#[test]
fn const_value_fails_type_constraint() {
    let e = reject(Format::JsonSchema(r#"{"type":"integer","const":1.5}"#));
    assert_eq!(e.keyword(), Some("const"));
}

#[test]
fn const_absent_from_enum_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"integer","const":-1,"enum":[18446744073709551615]}"#,
    ));
    assert_eq!(e.keyword(), Some("enum"));
}

#[test]
fn required_must_be_array_rejected() {
    let e = reject(Format::JsonSchema(r#"{"type":"object","required":"name"}"#));
    assert_eq!(e.keyword(), Some("required"));
}

#[test]
fn required_entries_must_be_strings() {
    let e = reject(Format::JsonSchema(r#"{"type":"object","required":[1]}"#));
    assert_eq!(e.keyword(), Some("required"));
}

#[test]
fn additional_properties_must_be_bool_or_object() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"object","additionalProperties":42}"#,
    ));
    assert_eq!(e.keyword(), Some("additionalProperties"));
}

#[test]
fn properties_must_be_object() {
    let e = reject(Format::JsonSchema(r#"{"type":"object","properties":[]}"#));
    assert_eq!(e.keyword(), Some("properties"));
}

#[test]
fn items_tuple_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"array","items":[{"type":"string"}]}"#,
    ));
    assert_eq!(e.keyword(), Some("items"));
}

#[test]
fn min_properties_must_be_non_negative_integer() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"object","minProperties":-1}"#,
    ));
    assert_eq!(e.keyword(), Some("minProperties"));
    let e = reject(Format::JsonSchema(
        r#"{"type":"object","minProperties":2.5}"#,
    ));
    assert_eq!(e.keyword(), Some("minProperties"));
}

#[test]
fn non_integer_number_for_max_items_rejected() {
    let e = reject(Format::JsonSchema(r#"{"type":"array","maxItems":2.5}"#));
    assert_eq!(e.keyword(), Some("maxItems"));
}

#[test]
fn integer_limit_out_of_range_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"object","minProperties":2305843009213693951}"#,
    ));
    assert_eq!(e.keyword(), Some("minProperties"));
}

#[test]
fn min_max_properties_unsatisfiable_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"object","minProperties":5,"maxProperties":2}"#,
    ));
    assert!(!e.message().is_empty());
}

#[test]
fn min_max_items_unsatisfiable_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"array","minItems":5,"maxItems":2}"#,
    ));
    assert!(!e.message().is_empty());
}

#[test]
fn min_max_length_unsatisfiable_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"string","minLength":5,"maxLength":2}"#,
    ));
    assert!(!e.message().is_empty());
}

#[test]
fn numeric_bounds_unsatisfiable_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"number","minimum":10,"maximum":5}"#,
    ));
    assert!(!e.message().is_empty());
}

#[test]
fn numeric_bounds_equal_with_exclusive_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"number","minimum":5,"exclusiveMaximum":5}"#,
    ));
    assert!(!e.message().is_empty());
}

#[test]
fn integer_only_bounds_unsatisfiable_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"integer","minimum":2.5,"maximum":2.5}"#,
    ));
    assert!(!e.message().is_empty());
}

#[test]
fn bound_must_be_number_rejected() {
    let e = reject(Format::JsonSchema(r#"{"type":"number","minimum":"ten"}"#));
    assert_eq!(e.keyword(), Some("minimum"));
}

#[test]
fn boolean_false_schema_rejected() {
    let e = reject(Format::JsonSchema("false"));
    assert!(!e.message().is_empty());
}

#[test]
fn boolean_true_schema_compiles() {
    Grammar::compile(Format::JsonSchema("true")).expect("boolean true schema is Any");
}

#[test]
fn non_object_schema_rejected() {
    let e = reject(Format::JsonSchema(r#"["object"]"#));
    assert!(!e.message().is_empty());
}

#[test]
fn required_disallowed_by_additional_properties_false_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"type":"object","required":["a"],"additionalProperties":false}"#,
    ));
    assert!(!e.message().is_empty());
}

#[test]
fn const_plus_enum_must_agree() {
    let e = reject(Format::JsonSchema(r#"{"const":1,"enum":[2,3]}"#));
    assert!(!e.message().is_empty());
}

#[test]
fn const_with_enum_and_matching_value_compiles() {
    Grammar::compile(Format::JsonSchema(r#"{"const":1,"enum":[1,2,3]}"#))
        .expect("const present in enum compiles");
}

#[test]
fn union_branches_beyond_limit_still_compile_without_panic() {
    // 17 branches is above kMaxUnionBranches (16); reference enforces 16 at
    // machine runtime, not compile time, so this must compile without panicking.
    let mut items = Vec::new();
    for i in 0..17 {
        items.push(format!(r#"{{"type":"integer","minimum":{i}}}"#));
    }
    let schema = format!(r#"{{"anyOf":[{}]}}"#, items.join(","));
    Grammar::compile(Format::JsonSchema(&schema))
        .expect("union branches compile; limit is runtime");
}

#[test]
fn stack_depth_limit_rejected_without_panic() {
    // 65 nested arrays exceeds the reference's compile-time depth limit (64).
    let mut items = "{}".to_string();
    for _ in 0..65 {
        items = format!(r#"{{"type":"array","items":{items}}}"#);
    }
    let schema = items;
    let e = reject(Format::JsonSchema(&schema));
    assert!(!e.message().is_empty());
}

#[test]
fn number_literal_length_limit_rejected() {
    let big = format!("{}{}", "1", "0".repeat(200));
    let schema = format!(r#"{{"type":"number","minimum":{big}}}"#);
    let e = reject(Format::JsonSchema(&schema));
    assert!(!e.message().is_empty());
}

#[test]
fn any_of_compiles() {
    Grammar::compile(Format::JsonSchema(
        r#"{"anyOf":[{"type":"string"},{"type":"integer"}]}"#,
    ))
    .expect("anyOf compiles");
}

#[test]
fn one_of_compiles() {
    Grammar::compile(Format::JsonSchema(
        r#"{"oneOf":[{"type":"string"},{"type":"integer"}]}"#,
    ))
    .expect("oneOf compiles");
}

#[test]
fn any_of_one_of_siblings_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"anyOf":[{"type":"string"}],"oneOf":[{"type":"integer"}]}"#,
    ));
    assert!(!e.message().is_empty());
}

#[test]
fn any_of_with_sibling_validation_rejected() {
    let e = reject(Format::JsonSchema(
        r#"{"anyOf":[{"type":"string"}],"minLength":1}"#,
    ));
    assert!(!e.message().is_empty());
}

#[test]
fn required_and_extra_props_compiles() {
    let schema = r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["b"],"additionalProperties":{"type":"integer"}}"#;
    Grammar::compile(Format::JsonSchema(schema))
        .expect("required without property compiles with additionalProperties");
}

#[test]
fn unknown_root_keyword_is_rejected() {
    let e = reject(Format::JsonSchema(r#"{"type":"object","foo":1}"#));
    assert_eq!(e.keyword(), Some("foo"));
}

#[test]
fn grammar_send_sync_holds() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Grammar>();
    let _ = Grammar::compile(Format::JsonSchema(r#"{"type":"integer"}"#)).unwrap();
}
