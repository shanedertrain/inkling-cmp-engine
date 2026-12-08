//! Minimal RFC 8259 parser for *schemas*. Numbers are kept as their source text,
//! object member order is preserved, duplicate object keys are an error.
//! No `f64`, no panics on any input, no dependencies, `unsafe` forbidden.

use std::collections::HashSet;
use std::fmt;

/// Error returned by [`RawJson::parse`]. The message is human-readable only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    message: String,
}

impl JsonError {
    /// Returns the human-readable error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for JsonError {}

/// Parsed JSON value.
///
/// Shape:
/// - `Null` / `Bool(bool)`: scalar literals.
/// - `Number(String)`: number with its source text kept verbatim (no `f64`).
/// - `String(String)`: string with JSON escapes resolved (decoded).
/// - `Array(Vec<RawJson>)`: ordered list.
/// - `Object(Vec<(String, RawJson)>)`: members in source order; duplicate
///   keys are rejected at parse time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawJson {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number, source text verbatim.
    Number(String),
    /// JSON string, escapes resolved.
    String(String),
    /// JSON array.
    Array(Vec<RawJson>),
    /// JSON object, members in source order.
    Object(Vec<(String, RawJson)>),
}

/// Maximum nesting depth accepted before a parse error is returned.
const MAX_DEPTH: usize = 512;

impl RawJson {
    /// Parses a complete RFC 8259 JSON text. Trailing content is an error.
    ///
    /// # Errors
    /// Returns [`JsonError`] on malformed input, trailing content, duplicate object keys, or nesting deeper than 512 levels.
    pub fn parse(text: &str) -> Result<RawJson, JsonError> {
        let mut p = Parser {
            bytes: text.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let value = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(p.err("trailing content after JSON value"));
        }
        Ok(value)
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn err(&self, msg: &str) -> JsonError {
        JsonError {
            message: format!("{msg} (at byte {})", self.pos),
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn consume(&mut self, expected: u8) -> Result<(), JsonError> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err(&format!("expected {:?}", expected as char)))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<RawJson, JsonError> {
        if depth >= MAX_DEPTH {
            return Err(self.err("maximum nesting depth exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal("null", RawJson::Null),
            Some(b't') => self.parse_literal("true", RawJson::Bool(true)),
            Some(b'f') => self.parse_literal("false", RawJson::Bool(false)),
            Some(b'"') => Ok(RawJson::String(self.parse_string()?)),
            Some(b'[') => self.parse_array(depth),
            Some(b'{') => self.parse_object(depth),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(_) => Err(self.err("unexpected character")),
            None => Err(self.err("unexpected end of input")),
        }
    }

    fn parse_literal(&mut self, text: &str, value: RawJson) -> Result<RawJson, JsonError> {
        if self.bytes[self.pos..].starts_with(text.as_bytes()) {
            self.pos += text.len();
            Ok(value)
        } else {
            Err(self.err("invalid literal"))
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<RawJson, JsonError> {
        self.consume(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(RawJson::Array(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(RawJson::Array(items));
                }
                Some(_) => return Err(self.err("expected ',' or ']'")),
                None => return Err(self.err("unexpected end of input")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<RawJson, JsonError> {
        self.consume(b'{')?;
        let mut members: Vec<(String, RawJson)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(RawJson::Object(members));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(self.err("duplicate object key"));
            }
            self.skip_ws();
            self.consume(b':')?;
            let value = self.parse_value(depth + 1)?;
            members.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(RawJson::Object(members));
                }
                Some(_) => return Err(self.err("expected ',' or '}'")),
                None => return Err(self.err("unexpected end of input")),
            }
        }
    }

    fn parse_number(&mut self) -> Result<RawJson, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        // integer part
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        // fraction
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("invalid number: expected digit after '.'"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        // exponent
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("invalid number: expected digit in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid number"))?;
        Ok(RawJson::Number(text.to_string()))
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.consume(b'"')?;
        let mut out = String::new();
        loop {
            match self.peek() {
                None => return Err(self.err("unterminated string")),
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| self.err("unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.parse_hex4()?;
                            let decoded = if (0xD800..0xDC00).contains(&hi) {
                                // expect a low surrogate
                                if self.peek() == Some(b'\\') {
                                    self.pos += 1;
                                    if self.peek() == Some(b'u') {
                                        self.pos += 1;
                                        let lo = self.parse_hex4()?;
                                        if (0xDC00..0xE000).contains(&lo) {
                                            let cp =
                                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                            char::from_u32(cp)
                                                .ok_or_else(|| self.err("invalid surrogate pair"))?
                                        } else {
                                            return Err(self.err("invalid low surrogate"));
                                        }
                                    } else {
                                        return Err(self.err("invalid escape"));
                                    }
                                } else {
                                    return Err(self.err("lone high surrogate"));
                                }
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return Err(self.err("lone low surrogate"));
                            } else {
                                char::from_u32(hi).ok_or_else(|| self.err("invalid \\u escape"))?
                            };
                            out.push(decoded);
                        }
                        _ => return Err(self.err("invalid escape")),
                    }
                }
                Some(b) if b < 0x20 => {
                    return Err(self.err("control character in string"));
                }
                Some(_) => {
                    // consume one full UTF-8 sequence
                    let len = utf8_len(self.bytes[self.pos])
                        .ok_or_else(|| self.err("invalid UTF-8 in string"))?;
                    if self.pos + len > self.bytes.len() {
                        return Err(self.err("invalid UTF-8 in string"));
                    }
                    let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + len])
                        .map_err(|_| self.err("invalid UTF-8 in string"))?;
                    out.push_str(s);
                    self.pos += len;
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, JsonError> {
        let mut value: u32 = 0;
        for _ in 0..4 {
            let b = self
                .peek()
                .ok_or_else(|| self.err("unexpected end of \\u escape"))?;
            let d = match b {
                b'0'..=b'9' => u32::from(b - b'0'),
                b'a'..=b'f' => u32::from(b - b'a') + 10,
                b'A'..=b'F' => u32::from(b - b'A') + 10,
                _ => return Err(self.err("invalid hex digit in \\u escape")),
            };
            value = value * 16 + d;
            self.pos += 1;
        }
        Ok(value)
    }
}

fn utf8_len(first: u8) -> Option<usize> {
    if first < 0x80 {
        Some(1)
    } else if (0xC2..0xE0).contains(&first) {
        Some(2)
    } else if (0xE0..0xF0).contains(&first) {
        Some(3)
    } else if (0xF0..0xF5).contains(&first) {
        Some(4)
    } else {
        None
    }
}
