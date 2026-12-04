# M4 — v0.5.0 Quantization — plan

## Goal

Validated Q4_0/Q8_0 inference: explicit quantization block
descriptors, quantized dot and matrix-matrix paths with the
scalar oracle, fused dequantization where it wins, and a
measured perplexity evaluation on TinyLlama Q8_0 — including
the degradation against an F32-reference run of the same
weights, without ever expanding the full model to F32.

## Decisions (already made, James, 2026-12-01)

- First model: TinyLlama-1.1B-Chat-v1.0, GGUF Q8_0
  (`models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, gitignored,
  present on this machine).
- License: Apache-2.0 (LICENSE committed locally as
  1a18d7b, not yet pushed).
- M4 does not need a new model file. No F32 model is
  downloaded: the F32 reference is computed block by
  block from the Q8_0 weights (Slice 5).

## What M2/M3 already provide (do not redo)

- Scalar Q8_0/Q4_0/F16/F32 decoders (`rci-quant::decode`),
  with checked lengths; `dequantize` rejects unsupported
  dtypes explicitly.
- Quantized GEMV: scalar rows for Q8_0/Q4_0/F32, fused
  AVX2 Q8_0 GEMV (dequantize into registers, no row
  expansion), fused NEON Q8_0 GEMV (AArch64 only).
  Dispatch via `quantized_gemv_with_features`
  (explicit `FeatureSet` = testable seam); Q4_0 stays
  scalar.
- Model forward pass runs GEMV per token through
  `rci-quant`; `LlamaSession::prefill_tokens` returns
  the last position's logits; `session.logits` holds
  them after every forward step.
- M3 tolerance for SIMD reordering: max abs diff
  ≤ 1e-4 relative to the result's magnitude.

## Hard constraints

- Scalar reference is the correctness oracle for every
  quantized kernel. SIMD paths are differential-tested
  against it, never the other way around.
- Never claim a quantized kernel/ISA was used unless
  runtime dispatch confirms it; the dispatch decision is
  recorded (registry report / `rci-quant` dispatch).
- No full-model F32 expansion on any supported path:
  the F32 reference (Slice 5) dequantizes one weight row
  at a time into scratch.
- GGUF files remain untrusted: all new decoders validate
  lengths with checked arithmetic and never panic on bad
  input.
- No new `unsafe` except SIMD intrinsics (which are
  `unsafe` by language design) and no new dependencies
  without a note in the report. Unsafe inventory in
  `docs/UNSAFE_POLICY.md` is updated if the count changes.
- AArch64 SIMD is compile-checked on this VM and tested
  under qemu; never claim native ARM results.

## Baselines (scalar, release, this machine)

From `docs/benchmarks/baseline.json` (Sprint 01):
GEMM 256³ 26.9 ms / 1.25 GFLOP/s (F32), GEMV 1024²
1.10 ms, dot 1M 1.07 ms. M3 measured AVX2 F32 GEMM
256³ at 3.38 ms. M4 adds quantized baselines in Slice 6
(scalar quantized GEMM/dot first, then SIMD).

## Slices (dependency order)

### Slice 1 — Explicit block descriptors + reference fixtures

- `rci-quant::descriptor`: a `QuantDescriptor` struct
  (`dtype`, `block_elements`, `block_bytes`, scale kind
  and offset, value layout) with a `descriptor(dtype) ->
  Option<&'static QuantDescriptor>` lookup for Q8_0,
  Q4_0, F16, F32. `None` (with `UnsupportedDtype`) for
  everything else: Q4_1, Q5_0, Q5_1, Q2K/Q3K/Q4K/Q5K/
  Q6K/Q8K, IQ variants, BF16 — rejected explicitly, with
  the dtype named in the error.
- Refactor `decode.rs` (`encoded_bytes`, `row_bytes`,
  `check_quant_lengths`, both decoders) to go through the
  descriptor; the old constants become descriptor fields
  (kept as re-exports for compatibility, or removed if
  nothing outside the crate uses them — check first).
- Cross-check the descriptor table against the GGUF
  parser's ggml type table (`rci-gguf`): same block
  elements/bytes for Q8_0 and Q4_0. A test asserts the
  two tables agree, so they cannot drift apart silently.
- Trusted reference fixtures: an independent Python
  implementation of the Q4_0/Q8_0 block layouts, written
  from the GGML spec (not from the Rust code), generates
  fixtures (random blocks with known scales, edge cases:
  scale 0, -0.0, subnormal, max/min int8, nibble 0/15,
  all-zeros block). Rust decoders must match the Python
  output bit-for-bit on every fixture. Fixtures live in
  `crates/rci-quant/tests/fixtures/` as checked-in data
  (small, deterministic).

### Slice 2 — Quantized dot products

- `rci-quant::dot`: scalar reference dot for
  Q8_0·Q8_0, Q4_0·Q4_0, Q8_0·F32 and Q4_0·F32
  (quantized vector dotted with an F32 vector), plus
  Q8_0·Q8_0 with a per-vector scale already folded in.
  Semantics: exact decode-then-dot in F32 accumulation
  order (sequential, block by block) — the oracle.
- AVX2 Q8_0·Q8_0 and Q8_0·F32 dots (dequantize into
  registers, FMA accumulate; no scratch expansion).
  NEON Q8_0 dots (AArch64, cfg-gated, same contract).
  Q4_0 dots stay scalar in M4 (nibble unpack in SIMD is
  M5-or-later work if it ever pays).
- Dispatch mirrors `quantized_gemv_with_features`:
  public `quantized_dot` + `quantized_dot_with_features`
  (explicit `FeatureSet` seam; empty set forces scalar).
- Tests: fixtures from Slice 1 (dot of decoded fixtures
  vs dot of fixture bytes), random vectors vs the F32
  oracle, length/validation errors, feature-forced
  dispatch (AVX2 selected with avx2+fma, scalar with
  empty set).

### Slice 3 — Quantized GEMM (matrix-matrix)

- `rci-quant::gemm`: `C = alpha * (W_q x X) + beta * C`
  where `W_q` is a quantized weight matrix (Q8_0 or Q4_0,
  row-major rows of `cols` elements) and `X` is F32
  (`cols` × `n`), `C` is F32 (`rows` × `n`).
  Scalar reference: per output element, decode one
  weight row into scratch and dot with the `X` column
  (row-at-a-time, never a full F32 expansion).
- AVX2 Q8_0 GEMM: fused — each weight block dequantized
  into registers and FMA-dotted against the `X` rows;
  reuse the AVX2 Q8_0 GEMV block kernel across `n`
  columns (register-block over columns, not a separate
  dequantization pass). Q4_0 GEMM stays scalar.
- NEON Q8_0 GEMM (AArch64, cfg-gated, same contract).
- Dispatch mirrors the GEMV seam
  (`quantized_gemm` / `quantized_gemm_with_features`).
- Registry: add `KernelOp::QuantDot` and
  `KernelOp::QuantGemm` (names `qdot`, `qgemm`) with
  scalar candidates (priority 0, always available) and
  AVX2/NEON descriptors (`available` per target, as M3
  did for the NEON ops). The registry's `select` records
  the decision; the actual compute stays in `rci-quant`.
  Existing `KernelOp::ALL` tests must be updated to the
  new op count (10) — check every place that enumerates
  ops.
- Tests: small hand-computed GEMMs (2×2, 3×3 with known
  blocks), random shapes vs the F32 oracle (dequantize
  whole matrix in the *test only*, never in the kernel),
  `beta` handling, zero-size rules as in Day 4, dispatch
  tests (scalar forced, AVX2 selected, NEON descriptor
  present on AArch64).

### Slice 4 — Fused dequantization audit

- Audit every quantized compute path (GEMV from M3,
  dot and GEMM from Slices 2–3): confirm each fused
  path dequantizes into registers with no row-sized F32
  expansion, and document the one exception if any
  (scalar rows use caller scratch, by design).
- Add a benchmark for fused-vs-unfused: quantized GEMV
  with the AVX2 kernel vs the scalar rows (which use
  scratch) on the same shapes; record the ratio in the
  report. If fusion does not win anywhere, say so
  plainly and do not claim it.

### Slice 5 — Perplexity evaluation

- `rci-model`: add `LlamaSession::token_logprobs(tokens)
  -> Result<Vec<f32>, InferenceError>`: runs prefill
  over the tokens and returns, for each position `i`,
  the log-probability of `tokens[i+1]` under the logits
  produced after processing `tokens[i]` (log-softmax
  computed on the fly; no `n × vocab` storage). Empty
  prompt and out-of-range ids are `InvalidInput`, as in
  `prefill_tokens`.
- `rci-model`: add a reference-compute mode for the
  F32 comparison. `LlamaConfig` gains
  `reference_f32: bool` (default false). When set, the
  model's `gemv` dequantizes each quantized weight row
  into scratch and runs the F32 kernel instead of the
  fused quantized GEMV — same weights, same order of
  operations as far as the model is concerned, no
  full-model F32 expansion (peak scratch is one row).
  The mode is for evaluation only and must be labelled
  as such in docs and in the eval output.
- `rci-model/examples/perplexity.rs`: loads TinyLlama
  Q8_0, tokenizes a fixed embedded corpus (public-domain
  English prose, ~200 tokens, committed in the example
  so the run is repeatable), and reports: token count,
  perplexity on the quantized path, perplexity on the
  F32-reference path, and the degradation
  (ΔPPL and Δmean-logprob). Both runs use the same
  corpus and the same tokenizer; the only difference is
  the compute path.
- Corpus choice: a fixed paragraph (e.g. the opening of
  a public-domain text) embedded as a string literal —
  no network fetch at eval time, no extra dependency.
- Tests: `token_logprobs` on a 2-token prompt matches a
  manual log-softmax of `prefill_tokens` logits;
  reference mode and quantized mode agree on logits
  within tolerance on a short prompt (differential test);
  perplexity math (mean logprob → exp) against known
  values.

### Slice 6 — Benchmarks + report + commit

- `rci-bench`: add quantized workloads to the CLI
  runner and Criterion benches — quantized GEMM
  (Q8_0 256³, Q4_0 256³), quantized dot (Q8_0 1M,
  Q4_0 1M) — scalar first, then SIMD, reported with
  the selected kernel and correctness vs the oracle.
- Capture before/after: scalar quantized GEMM/dot vs
  AVX2/NEON, and fused GEMV (M3) re-measured for the
  record. Write `docs/M4_REPORT.md`: what landed,
  dispatch decisions, measured numbers, perplexity
  results (both paths + degradation), known limitations.
- Verification (full sweep, both targets, release +
  debug, qemu AArch64) then commit locally as
  `M4: quantization (v0.5.0)`. Do not push: the push
  needs James's go-ahead (and the GitHub App write
  access from the Sprint 01 push thread is still
  unresolved).

## Dependency direction

- `rci-quant` gains `dot.rs`, `gemm.rs`,
  `descriptor.rs` (+ `avx2.rs`/`neon.rs` additions);
  it does not gain new dependencies.
- `rci-model` gains `token_logprobs` + the
  `reference_f32` config; no new crate dependencies.
- `rci-kernels` registry gains two ops; `rci-quant`
  does not depend on the registry (dispatch stays in
  `rci-quant`, the registry only records the decision —
  same split as M3).
- `rci-bench` gains quantized workloads; it already
  depends on `rci-kernels` and `rci-hardware`.

## Verification (after every slice, all must exit 0)

- `cargo fmt --all --check`
- `cargo check --workspace`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace` (debug) and
  `cargo test --workspace --release`
- `cargo test --workspace --target aarch64-unknown-linux-gnu`
  (qemu)
- `cargo check --workspace --target aarch64-unknown-linux-gnu`
- `cargo clippy --workspace --target aarch64-unknown-linux-gnu --all-targets -- -D warnings`
- Perplexity example runs end to end on TinyLlama Q8_0
  (both paths) and prints both numbers.

## Out of scope for M4 (do not start)

- Prefill GEMM wiring into the model (M5: the model
  still prefills token-by-token; the quantized GEMM
  kernel is built and benchmarked, not yet wired in).
- Q4_0 SIMD (scalar in M4).
- K-quants, Q4_1/Q5_x, IQ variants, BF16 weights:
  rejected explicitly, not implemented.
- Batching, KV-cache changes, NUMA (M5/M6).
- A new model file or an F32 model download.
- The GitHub push (separate thread, needs James).
