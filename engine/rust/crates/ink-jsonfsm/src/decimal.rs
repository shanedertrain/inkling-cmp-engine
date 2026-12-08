//! Exact decimal numbers (sign, digits, exponent) parsed from text.
//! Exact comparison (`PartialOrd`/`Ord`) and an integer test. No `f64` anywhere.
//! No panics on any input.

use std::cmp::Ordering;
use std::fmt;

/// Exact decimal value, normalized for comparison:
/// `value = (negative ? -1 : 1) * digits * 10^exponent`,
/// where `digits` is an ASCII digit string with no leading or trailing zeros
/// (except the value zero, which is `"0"` with `exponent == 0`).
///
/// Examples: `"123.45"` → `{ negative: false, digits: "12345", exponent: -2 }`;
/// `"1.5e3"` → `{ negative: false, digits: "15", exponent: 2 }`.
#[derive(Debug, Clone)]
pub struct Decimal {
    negative: bool,
    digits: String,
    exponent: i64,
}

impl Decimal {
    /// Parses a decimal text: `['-'] integer ['.' fraction] [('e'|'E') ['+'|'-'] digits]`.
    /// The integer part must contain at least one digit; if a `.` is present the
    /// fraction must contain at least one digit. Returns an error on any
    /// malformed input.
    ///
    /// # Errors
    /// Returns [`DecimalError`] on malformed input or an out-of-range exponent.
    pub fn parse(text: &str) -> Result<Decimal, DecimalError> {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut negative = false;
        if pos < bytes.len() && bytes[pos] == b'-' {
            negative = true;
            pos += 1;
        }
        let int_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == int_start {
            return Err(DecimalError {
                message: "expected at least one digit".to_string(),
            });
        }
        let mut digits = text[int_start..pos].to_string();
        let mut frac_len = 0usize;
        if pos < bytes.len() && bytes[pos] == b'.' {
            pos += 1;
            let frac_start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            if pos == frac_start {
                return Err(DecimalError {
                    message: "expected at least one digit after '.'".to_string(),
                });
            }
            frac_len = pos - frac_start;
            digits.push_str(&text[frac_start..pos]);
        }
        // value so far = digits * 10^(-frac_len)
        let mut exponent: i64 = -i64::try_from(frac_len).unwrap_or(i64::MAX);
        if pos < bytes.len() && (bytes[pos] == b'e' || bytes[pos] == b'E') {
            pos += 1;
            let mut exp_neg = false;
            if pos < bytes.len() && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                exp_neg = bytes[pos] == b'-';
                pos += 1;
            }
            let exp_start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            if pos == exp_start {
                return Err(DecimalError {
                    message: "expected at least one digit in exponent".to_string(),
                });
            }
            let mut exp_value: i64 = 0;
            for b in &bytes[exp_start..pos] {
                exp_value = exp_value
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(i64::from(b - b'0')))
                    .ok_or_else(|| DecimalError {
                        message: "exponent out of range".to_string(),
                    })?;
            }
            exponent = exponent
                .checked_add(if exp_neg { -exp_value } else { exp_value })
                .ok_or_else(|| DecimalError {
                    message: "exponent out of range".to_string(),
                })?;
        }
        if pos != bytes.len() {
            return Err(DecimalError {
                message: "trailing content".to_string(),
            });
        }
        // normalize: strip leading zeros, then trailing zeros
        let digits_trimmed = digits.trim_start_matches('0');
        let trailing_dropped = digits_trimmed.len() - digits_trimmed.trim_end_matches('0').len();
        let mut digits = digits_trimmed.trim_end_matches('0').to_string();
        let mut exponent = exponent
            .checked_add(i64::try_from(trailing_dropped).unwrap_or(i64::MAX))
            .ok_or_else(|| DecimalError {
                message: "exponent out of range".to_string(),
            })?;
        if digits.is_empty() {
            digits = "0".to_string();
            exponent = 0;
            negative = false;
        }
        Ok(Decimal {
            negative,
            digits,
            exponent,
        })
    }

    /// True if the value is an integer (fraction part zero).
    #[must_use]
    pub fn is_integer(&self) -> bool {
        self.exponent >= 0
    }

    /// Returns whether the value is negative.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.negative
    }

    /// Returns the significand digits (no leading/trailing zeros, except `"0"`).
    #[must_use]
    pub fn digits(&self) -> &str {
        &self.digits
    }

    /// Returns the exponent shift applied to the significand.
    #[must_use]
    pub fn exponent(&self) -> i64 {
        self.exponent
    }
}

/// Error returned by [`Decimal::parse`]. The message is human-readable only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecimalError {
    message: String,
}

impl DecimalError {
    /// Returns the human-readable error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for DecimalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DecimalError {}

fn absolute_magnitude_decade(digits: &str, exponent: i64) -> i128 {
    digits.len() as i128 + i128::from(exponent) - 1
}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        // both zero
        if self.digits == "0" && other.digits == "0" {
            return Ordering::Equal;
        }
        // sign comparison
        match (self.negative, other.negative) {
            (false, true) => return Ordering::Greater,
            (true, false) => return Ordering::Less,
            _ => {}
        }
        let abs = cmp_absolute(self, other);
        if self.negative { abs.reverse() } else { abs }
    }
}

fn cmp_absolute(a: &Decimal, b: &Decimal) -> Ordering {
    if a.digits == "0" && b.digits == "0" {
        return Ordering::Equal;
    }
    if a.digits == "0" {
        return Ordering::Less;
    }
    if b.digits == "0" {
        return Ordering::Greater;
    }
    let dec_a = absolute_magnitude_decade(&a.digits, a.exponent);
    let dec_b = absolute_magnitude_decade(&b.digits, b.exponent);
    if dec_a != dec_b {
        return dec_a.cmp(&dec_b);
    }
    // same decade: compare d * 10^e. Pad the higher-exponent side so both
    // sides share the same exponent. |exponent difference| == |len difference|,
    // so padding is bounded by digit length.
    if a.exponent == b.exponent {
        return a.digits.as_bytes().cmp(b.digits.as_bytes());
    }
    if a.exponent < b.exponent {
        // pad a's digits
        let pad =
            usize::try_from(i128::from(b.exponent) - i128::from(a.exponent)).unwrap_or(usize::MAX);
        let mut padded = a.digits.clone();
        for _ in 0..pad {
            padded.push('0');
        }
        padded.as_bytes().cmp(b.digits.as_bytes())
    } else {
        // pad b's digits
        let pad =
            usize::try_from(i128::from(a.exponent) - i128::from(b.exponent)).unwrap_or(usize::MAX);
        let mut padded = b.digits.clone();
        for _ in 0..pad {
            padded.push('0');
        }
        a.digits.as_bytes().cmp(padded.as_bytes())
    }
}

impl PartialEq for Decimal {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Decimal {}
