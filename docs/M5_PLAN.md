# M5 — v0.6.0 Prefill optimization — plan

## Goal

Make prompt processing (prefill) fast on the CPU without
compromising correctness. The token-by-token forward path
from M2 is the correctness oracle for everything in this
milestone: the batched path must produce the same logits
(within the established 1e-2 differential tolerance) and
the same KV cache contents as the token path, for every
prompt length.

## Why prefill is slow today

One forward step reads the whole 1.17 GB of Q8_0 weights
through the quantized GEMV, once per token. At 4.4 tok/s
that is ~5 GB/s of effective weight streaming plus
dequantization work, repeated identically for every token
of the prompt. Batching the prompt's tokens into GEMMs
reads each weight once per prompt instead of once per
token; that is the whole milestone in one sentence. The
attention, norms and elementwise ops are second-order
until the GEMMs land.

## Slices

### Slice 1 — Profile and baseline (measure first)

- New example `crates/rci-model/examples/prefill_bench.rs`:
  fixed prompts (the perplexity corpus, truncated) at
  32 / 128 / 512 tokens, times `prefill_tokens` (token
  path), reports tok/s per length. The same example is
  re-run after each slice so the numbers are comparable.
- Baseline recorded in `docs/M5_BASELINE.md`, including
  the arithmetic attribution: per-token weight bytes read
  vs measured tok/s (the GEMV share), so the later slices
  can be judged against the bottleneck they claim to fix.
- No profiling hooks in the library: the breakdown comes
  from whole-prefill timing plus the kernel
  microbenchmarks, not from instrumenting `forward`.

### Slice 2 — Batched prefill (wire the M4 quantized GEMM in)

- New batched forward path in `LlamaModel`
  (`forward_batch` + a per-call `BatchScratch`, sized to
  the actual token count, not `max_seq_len`):
  embed all N tokens → per layer: RMSNorm per row →
  Q/K/V via quantized GEMM → RoPE per position per head
  → append all K/V to the cache → attention per position
  (the existing `attend`, unchanged) → output GEMM →
  residual → RMSNorm → gate/up GEMM → fused SwiGLU →
  down GEMM → residual. Final logits only for the last
  position (the output projection is vocab × hidden; all
  positions would cost a full extra GEMM).
- Layout: `quantized_gemm` computes Y (rows × n) from W
  (rows × cols) and X (cols × n, row-major), so the
  batched activations are carried transposed (hidden × N);
  one O(N·hidden) transpose per projection input.
- `prefill_tokens` routes N == 1 to the existing token
  path and N ≥ 2 to the batched path.
  `token_logprobs` stays on the token path in M5 (it needs
  per-position logits; routing it through an all-logits
  batched path is a follow-up).
- The model's `gemm` helper mirrors the existing `gemv`
  helper, including the `reference_f32` branch (dequantize
  one row at a time, F32 GEMM) so the differential-test
  story holds for the batched path too.
- Correctness: batched prefill must match token-by-token
  prefill within the 1e-2 logit tolerance (final logits,
  argmax, and a KV-cache spot check) at 2 / 17 / 128 /
  512 tokens, including a prompt that starts mid-session
  (position > 0). The token path is the oracle; the
  batched path is never trusted on its own.
- Honest expectation: Slice 2 alone may NOT speed up
  prefill. The token path already runs at ~10 GFLOP/s
  effective (the AVX2 Q8 GEMV's rate), while the M4 GEMM
  measures 6.6 GFLOP/s — its per-weight broadcast loop
  is less vector-efficient than the GEMV. Batching saves
  weight re-reads, but at these sizes the path is
  compute-bound, so the win comes from Slice 3's blocked
  GEMM, not from batching alone. Slice 2 is measured on
  its own and reported as parity-or-regression if that is
  what the numbers say; the speedup is a Slice 2+3 joint
  outcome.

### Slice 3 — Blocked/packed GEMM + shape-aware selection

- Improve the M4 AVX2 Q8_0 GEMM: pack the X matrix
  (cols × n) into panels so each weight block is reused
  across the panel, register-tile the output accumulators,
  and add an AVX-512 variant. Measure on 256³ and on the
  model shapes (2048×5632×N, 5632×2048×N) at N = 8 / 32 /
  128 / 512.
- Shape-aware selection: the model chooses GEMV for N = 1
  and GEMM for N ≥ 2 (the threshold is measured, not
  assumed — if small-N GEMM loses to GEMV, the threshold
  moves and the report says so). The registry records the
  decision; the GEMM variant (AVX2 vs AVX-512) is selected
  by shape and features.
- Q4_0 SIMD is out of scope for M5 (the model is Q8_0;
  Q4_0 stays scalar, as in M4). Documented, not hidden.

### Slice 4 — Tiled online-softmax attention + less activation traffic

- New attention kernel in `rci-attention`: for a batch of
  queries with causal masking and GQA, process K/V in
  blocks, maintain running max/sum per query (online
  softmax), write the output directly. No N×N score matrix
  and no per-query score vector beyond one block — this is
  the long-context path the roadmap requires.
- Oracle: the existing per-query `attend`. Tests: random
  Q/K/V vs oracle across lengths (including causal
  masking, GQA grouping, and block-boundary lengths),
  then an end-to-end check that batched prefill logits
  still match the token path.
- Wire it into the batched prefill path, replacing the
  per-position `attend` calls.
- Fuse SwiGLU: one pass over gate/up (`silu(gate) * up`)
  instead of silu-then-mul, in `rci-kernels` (scalar
  reference; the win is the saved read/write of a
  5632×N activation per layer, not ALU). The epilogue
  fusion of the down-projection residual add is NOT done:
  the GEMM output layout (rows × n) is transposed
  relative to the residual (N × hidden), so it would need
  a transposed-output GEMM variant — noted as a follow-up.

### Slice 5 — Chunked prefill, batch experiments, prefill bench suite

- Chunked prefill: `prefill_tokens` splits prompts longer
  than a 256-token chunk into chunks, each run through the
  batched path, so activation memory stays bounded
  (~21 MB per chunk at the model shapes) no matter the
  prompt length. Correctness: chunked == unchunked logits
  (test at 512 tokens with chunk 256 vs one shot).
- Batch / variable-length experiment: prefill two
  sequences of different lengths in one call (concatenated
  with per-sequence offsets; attention never crosses a
  sequence boundary). Implemented as an experiment on top
  of the tiled attention kernel (which takes sequence
  boundaries), measured against sequential prefills, and
  reported — per the roadmap this slice is an experiment,
  not a production API.
- Prefill benchmark suite: a `prefill` workload in
  `rci-bench` (TinyLlama, fixed prompts at 32/128/512
  tokens, JSON report) so the prefill numbers are
  reproducible from the harness, not only from an example.

### Slice 6 — llama.cpp comparison

- Pin a llama.cpp release (record the exact commit/tag in
  the report; the pin is a benchmark reference and can be
  changed later), clone outside the repo, build CPU-only,
  and run `llama-bench` prompt processing on TinyLlama
  Q8_0 at the same prompt lengths as Slice 1. Record the
  numbers in `docs/M5_LLAMACPP.md` and compare prefill
  tok/s in the report. If the build or bench cannot run in
  this VM, say so plainly and report what was tried — do
  not substitute a number from elsewhere.

## Exit criteria (roadmap)

- Correctness maintained across prompt lengths (batched
  == token path within tolerance; chunked == unchunked).
- Long-context path avoids full attention-score
  materialization (tiled online-softmax, Slice 4).
- Prefill benchmark suite is reproducible (Slice 5).
- At least one workload demonstrates improvement over the
  initial baseline (Slice 1 baseline vs final numbers).
- Results compared against pinned optimized llama.cpp
  (Slice 6).

## Non-goals

- Q4_0 SIMD; BF16/K-quant support (M7).
- KV-cache block allocator, NUMA, concurrency (M6).
- Generation-speed work (the GEMV path is untouched
  except where the batched path shares code; generation
  tok/s must not regress — checked in the report).
- The llama.cpp pin is a benchmark choice, not a product
  decision; it is recorded and changeable.

## Verification

Standard recipe (fmt/check/clippy/test debug + release,
AArch64 check/clippy/test under qemu) after every slice,
full sweep before commit. New tests per slice as listed.
Unsafe inventory updated in `docs/UNSAFE_POLICY.md` if the
count changes (the blocked GEMM and tiled attention will
add intrinsic blocks; each carries its safety case).
