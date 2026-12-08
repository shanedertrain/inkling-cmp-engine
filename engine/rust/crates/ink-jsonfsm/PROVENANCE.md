# ink-jsonfsm: provenance

Vendored unchanged from `~/projects/software/ink-jsonfsm-dev` (private, ours) at commit
`002343e` (2026-12-01: oneOf generated as anyOf, stack with a shared base, duplicate branches dropped; guard findings fixed (scalar at the stack limit, 64 nested objects, linear compile, declared-name keys on the fast path); fast masks for unions of strings, for a string next to a literal and right after a backslash; exact prefix checks for bounded numbers; enum, const and property names outside ASCII; decimal fix, exact-vocabulary guards that skip here because `testdata/` is not copied): `src/`, `tests/`, `docs/DESIGN.md`, `NOTICE`, `Cargo.toml`
(`[package]` metadata kept; the crate keeps its own lints). Not copied: `testdata/inkling-vocab.bin` (private, lossy
fixture), `examples/` (they read it), `target/`, the C++ reading copies of `reference/atlas/` (only their `LICENSE`,
`NOTICE` and `SOURCE.txt` are here).

The design and test cases are adapted from atlas-ingine / ingine (Apache-2.0, Copyright 2026 satellitedown;
modifications by Atlas3DSS), `native/src/text/json_fsm.{cpp,h}` and `native/tests/text/test_json_fsm.cpp` at commit
`eecd2d7d4cfd349d4327e0cfe4573f2f8fc4978f`; see `NOTICE` and `reference/atlas/`.

`rustfmt.toml` here holds rustfmt's defaults (the source repo formats with them) so `cargo fmt --all --check` of the
workspace leaves the files byte-identical to the source.

## Local changes (to be sent back to the source repo)

None.
