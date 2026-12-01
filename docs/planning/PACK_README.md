# Rust CPU Inference Engine — Project Pack

**Project:** Independent native Rust CPU inference library  
**Platform:** Linux, x86-64 and AArch64  
**Model container:** GGUF first  
**Primary objective:** Maximize correct LLM prompt-processing (prefill) throughput  
**Secondary objective:** Competitive autoregressive generation performance  
**Distribution:** Rust library / SDK; CLI utilities for inspection and benchmarking  
**GPU:** Out of scope for the initial project

## Documents

- [PROJECT_PLAN.md](PROJECT_PLAN.md) — goals, scope, architecture, workstreams, dependencies, risks and delivery strategy.
- [ROADMAP.md](ROADMAP.md) — staged releases, milestones, exit criteria and sequencing.
- [IMPLEMENTATION_SPEC.md](IMPLEMENTATION_SPEC.md) — crate layout, interfaces, data flow and technical decisions.
- [KERNEL_PLAN.md](KERNEL_PLAN.md) — kernel inventory, implementation order, dispatch and optimization strategy.
- [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) — reproducible comparison protocol against llama.cpp.
- [TEST_PLAN.md](TEST_PLAN.md) — correctness, compatibility, portability, safety and performance acceptance tests.
- [SPRINT_01.md](SPRINT_01.md) — first 10-working-day sprint with tasks and deliverables.
- [DECISIONS_AND_RISKS.md](DECISIONS_AND_RISKS.md) — decision register, assumptions, risks and mitigations.

## Project rules

1. Never claim a kernel, instruction set or acceleration path was used unless runtime dispatch confirms it.
2. Keep a correct scalar implementation as the reference for every optimized operation.
3. Do not silently reinterpret unsupported GGUF tensor types or model architectures.
4. Benchmark against an optimized, pinned llama.cpp build using equivalent inputs and settings.
5. Report prefill and generation separately.
6. Treat model files as untrusted input and validate all offsets, lengths and arithmetic.
7. Do not claim support for a model architecture until its complete execution path passes integration tests.
8. Keep the core inference library independent of HTTP servers, Python and mandatory C++ inference runtimes.

## Status

This pack is a planning baseline, not evidence that implementation or performance targets have been achieved. Unknown CPU model and RAM are handled through runtime discovery and conservative memory admission.
