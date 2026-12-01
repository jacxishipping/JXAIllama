# Contributing

Sprint 01 foundation. This file will grow with the project; the rules
below are the ones that apply from Day 1.

## Checks that must pass

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo check --workspace
cargo test --workspace
```

Run `cargo fmt --all` before committing. Do not commit with
`cargo fmt --check` failing.

## Unsafe code policy

See `docs/UNSAFE_POLICY.md`. In short:

- Unsafe Rust is permitted only in small, audited modules (SIMD
  intrinsics, mmap access, specialised pointer-based kernels).
- Every `unsafe` block must document pointer validity, length and
  bounds invariants, alignment, aliasing assumptions, CPU feature
  preconditions, and thread-safety assumptions.
- Every optimized kernel must have a correct scalar reference and a
  differential test against it.
- Never execute an instruction the runtime has not confirmed is
  available and OS-usable on this machine.
- If you are unsure whether an `unsafe` block is sound, do not merge
  it. Ask for review.

## Errors and untrusted input

- Treat model files as untrusted input. Validate all offsets, sizes,
  multiplication and alignment calculations with checked arithmetic.
- Bound metadata and allocation sizes. Reject malformed and
  unsupported inputs with an actionable typed error; never silently
  reinterpret them.
- Unsupported architectures and tensor types fail explicitly.

## Performance claims

- Do not claim a speedup without a reproducible benchmark report
  (see `docs/planning/BENCHMARK_PROTOCOL.md`).
- Report prefill and generation separately, with hardware, build,
  model hash, token IDs, thread count and affinity recorded.
- A ratio without workload and hardware metadata is not a valid claim.
