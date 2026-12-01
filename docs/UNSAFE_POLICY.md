# Unsafe-Code Policy

## Unsafe-code inventory (audited Sprint 01, Day 9)

Exactly one `unsafe` block exists in the workspace, in
`crates/rci-memory/src/mmap.rs`: the `memmap2`
`MmapOptions::map` call, which is an `unsafe fn` in
memmap2 0.9.12. Its safety case: the file is opened
read-only, the mapping is read-only, and the returned
`Mmap` is only exposed through bounds-checked slices
(`MappedFile::slice`). No other crate contains `unsafe`
— rci-tensor, rci-kernels, rci-gguf, rci-hardware and
rci-bench are safe Rust throughout. Every future `unsafe`
block must be added to this inventory with its safety
case at the same time it lands.

## Scope

Unsafe code is permitted only in small, audited modules, such as:

- SIMD intrinsics and architecture-specific kernels.
- `mmap` access.
- Specialised pointer-based kernels.

It is not permitted as a shortcut for ordinary logic, parsing, or
error handling. Safe Rust is the default everywhere else.

## Required documentation for every `unsafe` block

Each `unsafe` block must document, in a comment at the block:

1. Pointer validity — why every pointer dereferenced is valid.
2. Length and bounds invariants — why every access is in bounds.
3. Alignment requirements — and how they are established.
4. Aliasing assumptions — what may and may not alias.
5. CPU feature preconditions — which feature must have been confirmed
   by runtime dispatch, and where that check happens.
6. Thread-safety assumptions — what is `Send` / `Sync` and why.

## Review and testing

- Unsafe code changes require review before merge.
- Every optimized kernel must be validated against its scalar
  reference implementation (differential tests).
- Run Miri on applicable safe abstractions and sanitizer-enabled
  tests where supported.
- Baseline-compatible binaries: specialised functions must be
  isolated behind runtime dispatch. An ineligible optimized candidate
  must never be selected, and the scalar fallback must always work.

## Forbidden

- Executing an optional instruction without confirming hardware
  presence, OS enablement, compiled availability, and runtime
  usability.
- Unsafe vector loads without proving bounds and alignment.
- Labelling a scalar fallback as SIMD, or inferring a kernel was
  used from build flags alone. Record the runtime dispatch decision.
