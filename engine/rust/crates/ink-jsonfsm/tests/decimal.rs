//! Black-box tests for Decimal (exact decimal arithmetic).

use ink_jsonfsm::Decimal;

fn dec(s: &str) -> Decimal {
    Decimal::parse(s).expect(s)
}

#[test]
fn parse_and_compare_exact() {
    // exact value comparisons from decimal definitions
    assert!(dec("1.5") > dec("1.49"));
    assert_eq!(dec("1.50"), dec("1.5"));
    assert!(dec("-1.5") < dec("1.5"));
    assert_eq!(dec("1e3"), dec("1000"));
    assert!(dec("0.1") > dec("0"));
    assert!(dec("-2.5") < dec("-2.49"));
    assert_eq!(dec("2.5e2"), dec("250"));
    assert!(dec("0.30000000000000004") > dec("0.3"));
    assert_eq!(dec("0.3"), dec("0.300"));
}

#[test]
fn is_integer() {
    assert!(dec("100").is_integer());
    assert!(dec("-7").is_integer());
    assert!(dec("1.00").is_integer());
    assert!(dec("1.5e2").is_integer()); // 150
    assert!(dec("0").is_integer());
    assert!(!dec("1.5").is_integer());
    assert!(!dec("0.1").is_integer());
    assert!(!dec("2.5e-1").is_integer()); // 0.25
    assert!(!dec("-0.5").is_integer());
}

#[test]
fn invalid_input_is_an_error() {
    for bad in ["", "-", ".", ".5", "5.", "1e", "1e+", "abc", "1.2.3", "1,5"] {
        assert!(Decimal::parse(bad).is_err(), "expected error for {bad:?}");
    }
}

#[test]
fn leading_plus_sign_is_rejected() {
    // The documented grammar only allows a leading '-' sign; '+' is an
    // exponent sign, not a value sign.
    for bad in ["+1", "+0", "+1.5", "+1e3"] {
        assert!(Decimal::parse(bad).is_err(), "expected error for {bad:?}");
    }
}

#[test]
fn exponent_sign_is_still_accepted() {
    assert_eq!(dec("1e+3"), dec("1000"));
    assert_eq!(dec("1E+3"), dec("1000"));
    assert_eq!(dec("1e-3"), dec("0.001"));
}

#[test]
fn extreme_exponents_do_not_panic() {
    let a = dec("11e9223372036854775807");
    let b = dec("12e9223372036854775807");
    assert!(a < b);
    // The normalized exponent would exceed i64; this is reported as an
    // out-of-range exponent rather than overflowing.
    assert!(Decimal::parse("10e9223372036854775807").is_err());
    let c = dec("1e-9223372036854775807");
    let d = dec("2e-9223372036854775807");
    assert!(c < d);
    assert!(d > dec("0"));
}

#[test]
fn ordering_antisymmetry_and_totality() {
    let mut vals: Vec<Decimal> = ["-3", "-0.5", "0", "0.25", "1.5", "100"]
        .iter()
        .map(|s| dec(s))
        .collect();
    vals.sort();
    // 0.25 sorts by exact value; just check strictly increasing sequence
    for w in vals.windows(2) {
        assert!(w[0] < w[1]);
    }
}
