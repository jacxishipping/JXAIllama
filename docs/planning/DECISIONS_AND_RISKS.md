# Architecture Decisions, Assumptions and Risks

## 1. Decision register

| ID | Decision | Rationale | Revisit condition |
|---|---|---|---|
| ADR-001 | Native Rust runtime | Own execution and memory architecture | Only if a measured requirement cannot reasonably be met |
| ADR-002 | Linux first | Explicit platform target | Other OS requested |
| ADR-003 | x86-64 + AArch64 | Broad CPU coverage | New architecture target |
| ADR-004 | GGUF first | Initial model distribution format | Additional format required |
| ADR-005 | Library first | User requested SDK/library | Server product requested |
| ADR-006 | Scalar reference mandatory | Correctness oracle and portability | Never remove |
| ADR-007 | Runtime dispatch | Unknown hardware | Never assume optional ISA |
| ADR-008 | Prefill primary | Stated performance objective | Workload objective changes |
| ADR-009 | llama.cpp benchmark reference | Practical CPU inference comparator | Add further references as needed |
| ADR-010 | GPU out of scope | CPU-only project | Separate project scope approval |

## 2. Assumptions

- Initial CPU model is unknown.
- Initial RAM is unknown.
- Storage may be SSD, NVMe or HDD.
- Linux is the only required OS for initial releases.
- GGUF is the initial model format.
- A library/SDK is the initial distribution.
- Models are supplied by the user or a separate approved process.
- Performance must be measured on native hardware.

## 3. Risks and mitigations

### R1 — Scope explosion across model architectures
Risk: Every model family adds metadata, tensor mapping and operator variations.

Mitigation:
- Start with one architecture.
- Maintain an explicit compatibility matrix.
- Add architecture adapters independently.
- Reject unsupported models clearly.

### R2 — SIMD complexity
Risk: Specialized kernels create unsafe code and correctness differences.

Mitigation:
- Scalar oracle.
- Narrow unsafe modules.
- Differential tests.
- Runtime feature and OS checks.
- Native hardware CI.

### R3 — Quantization mismatch
Risk: GGUF quantization layouts may be misread or unsupported.

Mitigation:
- Explicit format descriptors.
- Reference fixtures.
- Exact block-decoding tests.
- Never guess unknown type layouts.

### R4 — Misleading benchmark claims
Risk: Different token IDs, settings, builds or hardware invalidate comparisons.

Mitigation:
- Pin both engine revisions.
- Record model and input hashes.
- Normalize settings.
- Report absolute results and environment.
- Keep prefill and generation separate.

### R5 — Memory pressure
Risk: Large models, long context and KV cache exceed available RAM.

Mitigation:
- Discover available memory.
- Estimate weights/workspace/KV.
- Admission control with safety margin.
- Report actual peak RSS.
- Controlled mmap/preload modes.

### R6 — Mixed storage performance
Risk: HDD-backed mmap can incur severe page-fault latency.

Mitigation:
- Offer preload mode.
- Report page faults and load times.
- Avoid claiming mmap makes storage speed irrelevant.
- Recommend fast local storage for performance testing.

### R7 — Thread oversubscription
Risk: Nested parallelism reduces throughput and tail latency.

Mitigation:
- Central worker policy.
- Explicit threading ownership.
- Thread scaling benchmarks.
- Bounded concurrency.

### R8 — NUMA complexity
Risk: Remote memory access undermines multi-socket performance.

Mitigation:
- Add topology discovery first.
- Add optional placement after single-node baseline.
- Verify placement and remote access empirically.

### R9 — Unsupported ISA execution
Risk: Binary crashes on older CPUs or OS state is not enabled.

Mitigation:
- Baseline-compatible build.
- Isolated target-feature functions.
- Runtime usability checks.
- Forced-fallback tests.

### R10 — Dependency/MSRV drift
Risk: Dependencies or compiler versions change platform support.

Mitigation:
- Cargo.lock.
- CI on supported targets.
- Dependency audit.
- Explicit MSRV policy.

## 4. Open questions for implementation time

These do not block the architecture baseline:
- Which native x86-64 and ARM64 machines are available for CI?
- Which exact GGUF model/checkpoint is the first acceptance model?
- Which Q4/Q8 variants are required beyond Q4_0 and Q8_0?
- What minimum Linux kernel/distribution will be supported?
- Is a stable public ABI needed, or Rust API compatibility only?
- What license will apply to the repository and model test assets?

## 5. Change control

Any change to primary objective, supported platform, model format, mandatory dependency policy or distribution model should be recorded as an architecture decision. Performance-related changes require benchmark evidence.
