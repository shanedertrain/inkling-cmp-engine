# ink-jsonfsm: design and public contract

Purpose: make a language model emit only text that is valid JSON, optionally matching a JSON Schema, by telling the
sampler which tokens are allowed at each step. Host side only (no GPU code). The engine applies the returned bitmask
to the logits before it samples.

This is a Rust re-implementation of `reference/atlas/json_fsm.cpp` (C++, Apache-2.0). Behaviour must match the
reference unless this document says otherwise. The reference is the specification for every detail not written here;
`reference/atlas/test_json_fsm.cpp` is the reference's own test and must be ported case for case.

## Layers (one module each; lower layers never import higher ones)

| Module | Type | Job |
|---|---|---|
| `json.rs` | `RawJson` | Minimal RFC 8259 parser for *schemas*. Numbers are kept as their source text (no `f64`), object member order is kept, duplicate keys are an error. No external crate. |
| `decimal.rs` | `Decimal` | Exact decimal numbers parsed from text (sign, digits, exponent), exact comparison, integer test. Used for `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `const`, `enum`. Never goes through `f64`. |
| `schema.rs` | `Grammar` | Compiles a `RawJson` schema (or "any JSON object" mode) into an immutable node graph. Rejects unsupported keywords with an error naming the keyword. |
| `machine.rs` | `Machine` | Byte-level pushdown automaton over a `Grammar`: `accepts(byte)`, `push(byte)`, `is_complete()`, `can_end()`. Tracks string escapes, UTF-8 sequences, surrogate pairs, number syntax, object keys already used, `required`, array counts, union branches. Cheap to clone. |
| `vocab.rs` | `VocabIndex` | Built once per tokenizer from every token's bytes. Buckets by first byte, whitespace-only tokens, string-safe tokens. Immutable, `Send + Sync`. |
| `mask.rs` | `Masker` | Per request. `fill_mask(&mut [u32])`: bit `v` set = token `v` allowed. `advance(token)`. A token is allowed when feeding all its bytes to a clone of the `Machine` is accepted. Uses the `VocabIndex` precomputations so a step does not test every token byte by byte when it can be avoided. |
| `channel.rs` | `ChannelMasker` | Thin wrapper for chat models with channels: inactive until a start token is seen, active inside, and after the JSON value is complete only the configured end tokens are allowed. |

## Public API (exact; integration code in the engine depends on it)

```rust
pub struct SchemaError { /* message(), keyword() */ }          // implements std::error::Error
pub enum Format<'a> { JsonObject, JsonSchema(&'a str) }         // schema as raw JSON text
pub struct Grammar;                                             // Send + Sync, share with Arc
impl Grammar { pub fn compile(format: Format<'_>) -> Result<Grammar, SchemaError>; }

pub struct VocabIndex;                                          // Send + Sync, share with Arc
impl VocabIndex {
    /// `tokens[id]` = the bytes token `id` decodes to; `special[id]` = true for control tokens (never allowed inside JSON).
    pub fn build(tokens: &[Vec<u8>], special: &[bool]) -> VocabIndex;
    pub fn vocab_size(&self) -> usize;
    pub fn mask_words(&self) -> usize;                          // (vocab_size + 31) / 32
}

pub struct Masker;                                              // one per request, not shared
impl Masker {
    pub fn new(vocab: Arc<VocabIndex>, grammar: Arc<Grammar>) -> Masker;
    /// Writes the allowed-token bitmask. `words.len()` must equal `vocab.mask_words()`.
    pub fn fill_mask(&self, words: &mut [u32]);
    /// Feeds one sampled token. Err if the token was not allowed (the caller sampled outside the mask).
    pub fn advance(&mut self, token: u32) -> Result<(), Rejected>;
    pub fn is_complete(&self) -> bool;                          // a full JSON value has been produced
}

pub struct ChannelConfig { pub start: u32, pub end: Vec<u32>, pub start_active: bool }
pub struct ChannelMasker;
impl ChannelMasker {
    pub fn new(inner: Masker, cfg: ChannelConfig) -> ChannelMasker;
    pub fn is_active(&self) -> bool;        // false => caller must not mask this step
    pub fn fill_mask(&self, words: &mut [u32]) -> bool;   // false when inactive (words untouched)
    pub fn advance(&mut self, token: u32) -> Result<(), Rejected>;
}
```

## Rules that differ from, or sharpen, the reference

1. No `f64` anywhere in schema handling. The reference needs a "raw schema text" side channel to avoid binary64
   rounding; here the schema is always raw text, so that problem does not exist.
2. Supported validation keywords (same list as the reference, `json_fsm.cpp` around line 794): `$ref` (internal
   pointers only), `type`, `const`, `enum`, `anyOf`, `oneOf`, `properties`, `required`, `additionalProperties`,
   `items`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minLength`, `maxLength`, `minItems`,
   `maxItems`, `minProperties`, `maxProperties`. Annotation keywords are ignored (same list as the reference, around
   line 788). Any other keyword is a `SchemaError` naming it. Never silently ignore a constraint.
3. Limits are constants with the reference's values (stack depth 64, union branches 16, number length 128) and
   exceeding one is an error or a rejected byte, never a panic.
4. No panics on any input: no `unwrap`/`expect`/indexing that can fail on untrusted schema or token bytes.
5. Whitespace between JSON tokens is allowed as in the reference (do not allow unbounded whitespace runs if the
   reference bounds them; copy its rule).
6. `unsafe` is forbidden. No dependencies. No global mutable state.

## Tests

`tests/` holds black-box tests through the public API only. Port every case of
`reference/atlas/test_json_fsm.cpp` (same synthetic tokenizer: one token per byte 0..=255, plus the multi-byte JSON
chunk tokens and special tokens the reference test builds). Expected values come from the JSON and JSON-Schema
specifications and from the reference test, never from running this crate and copying its output. Add a
property-style test with a small deterministic generator (no external crate): for random schemas from a fixed seed,
every token sequence the masker allows to completion must parse with `RawJson` and satisfy the schema as checked by
an independent straightforward validator written in the test file.
