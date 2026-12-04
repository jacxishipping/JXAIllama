# M5 — v0.6.0 Prefill optimization — report (DRAFT)

## Slice 1 — Baseline (token path)

`prefill_bench`, TinyLlama Q8_0, release, this machine
(AMD EPYC 9D25, 4 cores). Full numbers in
`docs/M5_BASELINE.md`.

| prompt length | tok/s | seconds |
|---|---|---|
| 32 | 4.35 | 7.36 |
| 128 | 4.31 | 29.68 |
| 512 | 3.88 | 131.89 |

Per-token matmul work is ~2.26 GFLOP, so the token path
runs at ~9.8 GFLOP/s effective — the AVX2 Q8_0 GEMV's
rate, compute-bound in dequantization + FMA, re-reading
the whole 1.09 GiB of weights once per token.

## Slice 2 — Batched prefill (M4 GEMM wired in)

`LlamaModel::forward_batch` + per-call `BatchScratch`:
token-major activations, transposed to GEMM layout per
projection, Q/K/V/output/gate/up/down through
`quantized_gemm` (new `LlamaModel::gemm` helper, with the
`reference_f32` branch mirroring `gemv`). Attention still
per position through `attend`; only the last position
gets an output projection. `prefill_tokens` routes N == 1
to the token path, N ≥ 2 to the batched path.

Correctness (release, vs the token-path oracle):

| prompt | max abs logit diff | generation after |
|---|---|---|
| 2 tokens | 1.5e-5 | matches |
| 17 tokens | 5.0e-5 | matches |
| 5 + 7 mid-session | 3.4e-5 | matches |

All ~200–600× under the 1e-2 tolerance; the generation
check also validates the KV cache contents.

Speed (same `prefill_bench`, batched path):

| prompt length | tok/s | vs token path |
|---|---|---|
| 32 | 3.56 | 0.82× |
| 128 | 2.65 | 0.61× |
| 512 | 1.09 | 0.28× |

A regression, growing with length — as the plan
predicted might happen, but worse than the 1.5× the
FLOP-rate gap alone implied. Diagnosis: the M4 GEMM has
no cache blocking for X. It re-reads the whole X matrix
(cols × n) once per weight row, and at n = 512 X is
4–11 MB per GEMM while the streaming weights evict it
from L3, so those re-reads go to RAM: ~2 TB of X traffic
per 512-token prefill at ~5 GB/s effective. At n = 32 X
is 256 KB and fits L2, which is why the regression is
small there. Slice 3's blocking is what fixes this, not
an optional extra.

## Slice 3 — Blocked GEMM + shape-aware selection

Register-tiled Q8_0 GEMM in `rci-quant::gemm`: AVX2
4 rows × 16 columns and AVX-512 4 rows × 32 columns,
loop order rows → columns → k-blocks, one X load per 4
rows, one dequantized weight per 16/32 columns. No
packing: for the model shapes X (up to 11 MB) fits in
this machine's 32 MB L3, and the row-block loop order
keeps each row-block's weights L1-resident across column
chunks. No row-sized F32 expansion: weights are still
dequantized one 32-element block at a time into a 4 × 32
stack buffer, re-dequantized per column chunk (the price
of fusion, ~19% of instructions by the plan's estimate).
Tiled kernels take tileable shapes (`rows % 4 == 0`,
`n % 16 == 0` AVX2 / `n % 32 == 0` AVX-512); other
shapes fall back to the M4 kernel inside the wrappers,
so every public entry point is correct for any shape.
Registry gains `qgemm-avx512` (priority 11, requires
`avx512f` + `fma`); the dispatch report now selects it.
Unsafe blocks: 42 (was 37), the five new ones audited
in `docs/UNSAFE_POLICY.md`.

Kernel numbers (`rci-bench run --workload qgemm`,
release, `~/workspace/m5-qgemm.json`):

| workload | kernel | ms | GFLOP/s |
|---|---|---|---|
| qgemm-q8 256³ | qgemm-avx512 | 0.531 | 63.24 |
| qgemm-q8-model 2048×2048×128 | qgemm-avx512 | 18.18 | 59.39 |
| qgemm-q4 256³ | scalar | 27.77 | 1.22 |
| qgemm-q4-model | scalar | 1034.9 | 1.04 |

M4's qgemm-q8 256³ was 5.09 ms / 6.59 GFLOP/s, so the
tiled kernel is 9.6× faster there, and the model shape
runs at nearly the same rate as 256³ — the X re-read
collapse is fixed.

End-to-end (`prefill_bench`, batched path):

| prompt length | tok/s | vs Slice 1 baseline | vs Slice 2 |
|---|---|---|---|
| 32 | 34.25 | 7.9× | 9.6× |
| 128 | 22.74 | 5.3× | 8.6× |
| 512 | 13.03 | 3.4× | 12.0× |

The 512-token run is 1.16 TFLOP of matmul in 39.29 s
(~29.5 GFLOP/s effective), well under the kernel's 59:
the rest is the attention gather path (~47 GB of K/V
copies at 512 tokens), transposes, norms and the output
GEMV. That gap is Slice 4's territory.

## Slice 4 — Tiled attention + fused SwiGLU

`rci_attention::attend_blocked`: tiled online softmax
(blocks of 64 positions, running max/sum/output
accumulator, rescaled when a later block raises the
max). Only one block of scores is ever held. K/V are
strided, not contiguous — `key_start = kv_head *
head_dim`, `stride = kv_heads * head_dim` — so the
batched path reads K/V straight from the cache through
new `KvCache::k_layer`/`v_layer` accessors: no gather
copies, no per-query score vector. Per-row scores use
the registry-dispatched dot (AVX2 here, resolved once
per process, not per score). The token path's `attend`
stays the oracle: the batched-prefill differential
tests still pass with the new attention, max logit diffs
1.6e-5 / 4.1e-5 / 3.4e-5 (2 / 17 / mid-session tokens).
`attend_blocked` is tested against `attend` for block
sizes 1–512, strided cache layout, large scores (no
overflow), and bad inputs.

Fused SwiGLU: `rci_kernels::silu_mul` (in place,
`gate[i] = silu(gate[i]) * up[i]`, one pass) replaces
the `silu` + `mul` pair in both the token and batched
paths; the dead `swiglu`/`swiglu_t` scratch buffers
were removed. Tested against `silu` then `mul`.

End-to-end (`prefill_bench`, batched path):

| prompt length | tok/s | vs Slice 3 |
|---|---|---|
| 32 | 36.05 | 1.05× |
| 128 | 23.09 | 1.02× |
| 512 | 14.40 | 1.11× |

A modest gain, as expected once the matmul dominates:
at 512 tokens the matmul alone is ~20 s of the 35.5 s
at the kernel's 59 GFLOP/s, and the tiled attention
cut the gather path from ~10 s to ~6 s. The remaining
gap between the kernel rate (59) and the effective
prefill rate (~33 GFLOP/s at 512) is the GEMM shape
mix in the model plus attention compute — not a
correctness problem, and not Slice 4's to chase.

## Slice 5 — Chunked prefill, batch experiment, bench suite

`LlamaSession::prefill_chunked(tokens, chunk_size)`:
each chunk is one `prefill_tokens` call, so the KV
cache accumulates exactly as in one unchunked prefill,
but the per-call `BatchScratch` is sized to the chunk
— activation memory is bounded by the chunk (~104 KB
per token for this model, ~27 MB at 256 tokens; the
plan's ~21 MB estimate was low, the buffer inventory
says 26.6 MB). `chunk_size == 0` and an empty prompt
are errors; the whole prompt is validated up front, so
a bad prompt fails before any chunk runs.

Correctness: chunked == unchunked within 1e-2 at
chunk sizes 1, 5, 8, 17, 100 (17 tokens), chunk 32
(128 tokens), and mid-session (5 + 12 in chunks of 5).
In fact the diffs are 0.00e0 — bitwise identical, as
they should be: chunking regroups the same per-position
arithmetic and changes no accumulation order.

Batch experiment (`rci-model` example
`batch_experiment`, two sequences, 96 + 160 tokens,
no production batch API — that is M6):

| run | time | ratio |
|---|---|---|
| sequential (A then B, unchunked) | 10.28–11.27 s | 1.00× |
| interleaved (alternating 32-token chunks) | 7.27–7.41 s | 0.65–0.72× |

Interleaving is not just free, it is faster: 32-token
chunks keep each GEMM's X panel in L2, where the
96/160-token single prefills spill to L3. Logits are
bitwise identical either way. Chunk scheduling is
viable for M6 — and chunking may be worth using even
for single sequences, which M6 can decide with data.

Bench suite: `rci-bench run --workload prefill`
(32/128 tokens, 1 warmup + 3 measured runs — one
prefill is seconds, not milliseconds; 512 stays with
the `prefill_bench` example). Skipped with a note when
the gitignored model file is absent. Correctness is a
bitwise-determinism check (two fresh sessions, identical
logits). `~/workspace/m5-prefill.json`:

| tokens | tok/s | kernel |
|---|---|---|
| 32 | 35.86 | qgemm-avx512 |
| 128 | 25.83 | qgemm-avx512 |

## Slice 6 — llama.cpp comparison

Pin: **llama.cpp v1.0.0** (commit
`b1b770d90d94cad9e9ea5b993bdbc383a522fb28`), cloned
to `~/workspace/llama.cpp`, CPU-only Release build of
`llama-bench`. Full method in `docs/M5_LLAMACPP.md`.
Same model file, same prompt lengths, 5 repetitions,
idle machine.

| prompt | llama.cpp `-t 4` | llama.cpp `-t 1` | rci | rci / llama `-t 1` |
|---|---|---|---|---|
| 32 | 30.43 ± 7.17 | 33.30 ± 0.39 | 31.06 | 0.93× |
| 128 | 38.83 ± 1.75 | 34.92 ± 0.19 | 23.98 | 0.69× |
| 512 | 36.94 ± 1.37 | 32.60 ± 1.16 | 14.59 | 0.45× |

At 32 tokens rci is at parity; at 512 it is ~2.2×
behind single-threaded llama.cpp, and the gap is not
threading (llama.cpp `-t 1` is nearly as fast as
`-t 4`). It is a kernel-efficiency gap at long
prompts: ~74 GFLOP/s effective for llama.cpp vs ~33
for rci. Closing it is M6/M8 work.

## Verification (M5)

- `cargo fmt --all --check`, `cargo check`, `cargo
  clippy --workspace --all-targets -- -D warnings`
  (host and AArch64): pass.
- `cargo test --workspace`: **316 tests pass, 0 fail,
  debug and release** (was 300 at M4).
- AArch64 qemu: (run after the x86-64 sweep; see
  below).
- Unsafe blocks: 42 (was 37), the five Slice 3 tiled
  GEMM blocks audited in `docs/UNSAFE_POLICY.md`.
- No new dependencies except the `prefill` workload's
  rci-model / rci-gguf / rci-tokenizer in rci-bench
  (no cycle: nothing in the model stack depends on
  rci-bench).
