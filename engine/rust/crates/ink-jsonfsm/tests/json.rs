//! Black-box tests for `RawJson` (RFC 8259 parser).

use ink_jsonfsm::RawJson;

fn parse(s: &str) -> Result<RawJson, ink_jsonfsm::json::JsonError> {
    RawJson::parse(s)
}

#[test]
fn parses_all_scalar_kinds() {
    assert_eq!(parse("null").unwrap(), RawJson::Null);
    assert_eq!(parse("true").unwrap(), RawJson::Bool(true));
    assert_eq!(parse("false").unwrap(), RawJson::Bool(false));
    assert_eq!(parse("42").unwrap(), RawJson::Number("42".to_string()));
    assert_eq!(parse("\"hi\"").unwrap(), RawJson::String("hi".to_string()));
}

#[test]
fn number_text_kept_verbatim() {
    for text in ["0", "-1.5", "3.14159", "1e+3", "2.5e-7", "0.5"] {
        match parse(text).unwrap() {
            RawJson::Number(t) => assert_eq!(t, text),
            other => panic!("expected number for {text}, got {other:?}"),
        }
    }
}

#[test]
fn object_member_order_preserved() {
    let v = parse(r#"{"b":1,"a":2,"c":[3,4]}"#).unwrap();
    match v {
        RawJson::Object(members) => {
            let keys: Vec<&str> = members.iter().map(|(k, _)| k.as_str()).collect();
            assert_eq!(keys, ["b", "a", "c"]);
        }
        other => panic!("expected object, got {other:?}"),
    }
}

#[test]
fn duplicate_object_keys_are_an_error() {
    assert!(parse(r#"{"a":1,"a":2}"#).is_err());
}

#[test]
fn nested_structures_and_whitespace() {
    let v = parse(" { \"x\" : [ 1 , { \"y\" : null } ] } ").unwrap();
    match v {
        RawJson::Object(members) => match &members[0].1 {
            RawJson::Array(items) => match &items[1] {
                RawJson::Object(inner) => assert_eq!(inner[0].0, "y"),
                other => panic!("expected object, got {other:?}"),
            },
            other => panic!("expected array, got {other:?}"),
        },
        other => panic!("expected object, got {other:?}"),
    }
}

#[test]
fn string_escapes_decoded() {
    assert_eq!(
        parse("\"a\\nb\\tc\\\"\"").unwrap(),
        RawJson::String("a\nb\tc\"".to_string())
    );
    assert_eq!(parse("\"A\"").unwrap(), RawJson::String("A".to_string()));
    // surrogate pair 😀
    assert_eq!(
        parse("\"\\uD83D\\uDE00\"").unwrap(),
        RawJson::String("😀".to_string())
    );
}

#[test]
fn malformed_input_is_an_error_not_a_panic() {
    for bad in [
        "",
        "tru",
        "01",
        "1.",
        ".5",
        "1e",
        "-",
        "+1",
        "\"unterminated",
        "{\"a\":1,}",
        "{\"a\":1,}",
        "[1,]",
        "[1 2]",
        "{\"a\":1",
        "{\"a\":1} extra",
        "\"bad\\u00ZZ\"",
        "\"bad\\uD83D\"",
        "{\"a\":1,\"a\":2}",
        "nul",
        "truex",
    ] {
        assert!(parse(bad).is_err(), "expected error for {bad:?}");
    }
}

#[test]
fn deeply_nested_input_is_an_error_not_a_stack_overflow() {
    let mut s = String::from("[");
    for _ in 0..10_000 {
        s.push('[');
    }
    s.push(']');
    for _ in 0..10_000 {
        s.push(']');
    }
    assert!(parse(&s).is_err());
}
