# Sprint 01 — Foundation

**Duration:** 10 working days  
**Goal:** Create a compiling, testable Rust workspace with hardware discovery, tensor primitives, scalar reference kernels, GGUF inspection, memory foundations and a benchmark harness.

This sprint does not promise end-to-end LLM inference.

## Sprint outcome

At the end of the sprint:
- Workspace builds on x86-64 and AArch64.
- CPU inspector reports actual detected capabilities.
- Tensor metadata is validated.
- Scalar FP32 GEMM/GEMV pass tests.
- GGUF header, metadata and tensor directory can be inspected safely.
- mmap and workspace allocator foundations exist.
- Kernel registry supports scalar fallback.
- Benchmark reports include hardware/build metadata.

## Day plan

### Day 1 — Repository and CI
Tasks:
- Initialize workspace.
- Create crate manifests and minimal library targets.
- Add rust-toolchain.toml.
- Add formatting and Clippy checks.
- Configure Linux x86-64 CI.
- Configure AArch64 build/test runner or documented native runner.
- Add contribution and unsafe-code policy.

Acceptance:
- `cargo check --workspace` passes.
- `cargo fmt --all --check` passes.
- CI builds the workspace.

### Day 2 — Hardware discovery
Tasks:
- Detect architecture.
- Detect x86 CPU identity and supported features.
- Detect ARM features using platform-correct methods.
- Detect core counts.
- Read Linux memory and NUMA topology where available.
- Distinguish advertised, OS-usable and compiled features.

Acceptance:
- Hardware report is machine-readable.
- Unknown values are represented as unknown, not fabricated.
- No optional instruction is executed.

### Day 3 — Tensor foundation
Tasks:
- Define DType.
- Define TensorShape and checked shape products.
- Define strides and layout.
- Define immutable/mutable validated views.
- Add alignment metadata.
- Add quantized block metadata placeholder.

Acceptance:
- Invalid shape and byte-length combinations are rejected.
- Property tests cover overflow and stride cases.

### Day 4 — Scalar reference operations
Tasks:
- FP32 elementwise operations.
- FP32 dot product.
- Scalar GEMM.
- Scalar GEMV.
- RMSNorm reference.
- Numerical test fixtures.

Acceptance:
- Results match trusted small reference cases.
- Edge dimensions and zero-size handling are defined.

### Day 5 — GGUF parser
Tasks:
- Parse magic and version.
- Parse metadata types.
- Parse arrays with limits.
- Parse tensor directory.
- Validate offsets, dimensions and alignment.
- Add inspect-model example.

Acceptance:
- Valid fixtures parse.
- Truncated and malformed fixtures fail safely.
- No unbounded allocation from file metadata.

### Day 6 — Memory foundation
Tasks:
- Add mmap abstraction.
- Add preload option.
- Add aligned workspace abstraction.
- Add arena prototype.
- Add memory metrics interface.
- Add memory admission estimate interface.

Acceptance:
- Mapped data reads match file bytes.
- Workspace alignment and bounds are tested.
- Resource errors are controlled.

### Day 7 — Kernel registry
Tasks:
- Define kernel candidate trait/descriptor.
- Register scalar implementations.
- Add feature eligibility checks.
- Add deterministic fallback.
- Add diagnostic kernel-selection report.

Acceptance:
- Scalar path always available.
- Ineligible optimized candidate cannot be selected.
- Dispatch tests cover missing feature cases.

### Day 8 — Benchmark harness
Tasks:
- Add Criterion microbenchmarks.
- Benchmark scalar GEMM/GEMV.
- Record compiler, commit and hardware.
- Write JSON result format.
- Add repeatable command-line entry point.

Acceptance:
- Benchmark command produces machine-readable output.
- Result includes workload shape and environment metadata.

### Day 9 — Integration and portability
Tasks:
- Run workspace tests.
- Run parser fuzz/property tests.
- Run x86-64 native tests.
- Run AArch64 native tests or record blocked hardware dependency.
- Review unsafe code and dependency tree.
- Fix integration failures.

Acceptance:
- No known critical failure.
- Unsupported native tests are explicitly tracked rather than marked passed.

### Day 10 — Review and tag
Tasks:
- Review crate boundaries.
- Review public interfaces.
- Run release build.
- Capture baseline benchmarks.
- Write sprint report and known limitations.
- Tag `v0.1.0-foundation`.

Acceptance:
- All sprint deliverables present.
- Build/test/benchmark instructions work from a clean checkout.
- No claim of complete inference.

## Suggested issue breakdown

| ID | Issue | Priority |
|---|---|---|
| S1-001 | Initialize Cargo workspace | P0 |
| S1-002 | Add Linux CI and formatting | P0 |
| S1-003 | Implement hardware discovery | P0 |
| S1-004 | Define tensor metadata | P0 |
| S1-005 | Implement scalar GEMM/GEMV | P0 |
| S1-006 | Implement GGUF header parser | P0 |
| S1-007 | Implement metadata and tensor directory parser | P0 |
| S1-008 | Add GGUF bounds validation | P0 |
| S1-009 | Add mmap wrapper | P1 |
| S1-010 | Add aligned workspace | P1 |
| S1-011 | Define kernel registry | P1 |
| S1-012 | Add Criterion benchmarks | P1 |
| S1-013 | Add JSON benchmark report | P1 |
| S1-014 | Add property tests | P1 |
| S1-015 | Write architecture documentation | P1 |

## Sprint review questions

- Can a clean checkout build on both target architectures?
- Does hardware reporting distinguish unknown from unsupported?
- Are all tensor and file offsets checked?
- Can the scalar reference run independently?
- Can malformed GGUF files be rejected safely?
- Are benchmark reports reproducible?
- Are any unsafe blocks insufficiently documented?
- What is the next vertical slice to a real model inference path?
