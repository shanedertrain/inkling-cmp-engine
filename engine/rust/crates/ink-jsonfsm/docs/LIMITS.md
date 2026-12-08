# Limits

What the crate refuses, what it restricts, and what a mask costs. Numbers are from the operator's desktop,
release build, `testdata/inkling-vocab.bin` (200,058 tokens), `examples/sweep` with 2,000 generated schemas and
300 steps per seed, state of 2026-12-01.

## Mask cost

| Measure (seeds 1, 2, 3, 5, 7, 11, 13, 99, 777, 31337, 424242, 20261130) | Value |
|---|---|
| `fill_mask` median | 0.021 ms |
| `fill_mask` p99 | 0.27-0.29 ms (12 seeds run at once) |
| `fill_mask` worst | 1.0-2.5 ms |
| Walks that end with no token allowed | 0 |
| Fast mask against `fill_mask_reference` (`VERIFY=1`, seeds 20261130, 4242 and 9001, 150 schemas each) | equal at every step |

Fast paths (one or two row copies plus a handful of byte-checked tokens):

- A string body, with or without `minLength` / `maxLength`, and an additional-properties key.
- Any `anyOf` / `oneOf` nesting whose live alternatives are all inside a string.
- The same next to a `const` / `enum` string literal in progress.
- The same next to the key of an object that allows declared names only (`additionalProperties: false`), as in
  an `anyOf` of an object with fixed names and an object with free keys.
- The state right after a backslash in any of the above.

Everything else takes the general path: the first-byte buckets the machine accepts, walked as a trie. Its cost
grows with the number of tokens that share an accepted first byte. The slowest ordinary states are numbers with
bounds (0.3-0.6 ms: about 1,100 digit tokens, each checked against the bounds).

## Restrictions on what is generated

- **A number with bounds is written in plain decimal notation.** `minimum`, `maximum`, `exclusiveMinimum` or
  `exclusiveMaximum` on a `number` or `integer` rules out exponent notation (`1e3`), and the value has at most
  40 integer digits and at most `max(17, d + 1)` fraction digits, `d` being the most fraction digits among the
  bounds. With these limits every prefix the machine accepts can be finished inside the bounds; whether `1e` or
  `0.000` could still reach a bound would otherwise depend on how many bytes are left. Every value inside the
  bounds that fits those digits can still be written. A number without bounds keeps exponent notation and is
  limited to 128 bytes.
- **`enum`, `const` and property names are matched byte for byte** against their JSON text as the schema compiler
  writes it: an escaped spelling of the same string (`é` for `é`) is not accepted.
- **`oneOf` is generated as `anyOf`.** A value that matches two alternatives is accepted. Checking "exactly one"
  while generating leaves prefixes that cannot be finished (`oneOf: [integer, number]` accepts `5` and can then
  only go on to `5.x`; the value 5 cannot be written at all), and a reply that cannot be finished is an error for
  the caller. Where the alternatives cannot both match (different types, different `const` tags) the two keywords
  mean the same. A consumer that needs exactly-one must check the finished value.

## Refused when the schema is compiled (`SchemaError`, with the keyword)

- A numeric bound with more than 40 digits before or after the decimal point.
- Bounds that no value satisfies (`minimum` above `maximum`, `minLength` above `maxLength`, and so on).
- Nesting or `$ref` recursion beyond the depth limit (64), number literals over 128 bytes, unsupported keywords
  (`pattern`, `format`, ...).
- Schema text nested deeper than 512 JSON levels, or with a duplicate key in one object.

## Nesting while generating

Mask cost does not grow with nesting: a 60-level document costs 0.05 ms per mask on average, 0.31 ms at worst
(before the shared stack: 0.58 ms and 5.1 ms).

A value can be nested 64 containers deep. At that depth a value is a string, number, `true`, `false` or `null`;
a further `{` or `[` is not offered. This matters for schemas without a fixed shape (JSON-object mode, `{}`,
a recursive `$ref`).

## Known gaps

- A walk can run to the engine's token limit inside a schema that demands more than fits (`minItems: 5000`): the
  mask is correct, the reply is cut off by `max_tokens`.
