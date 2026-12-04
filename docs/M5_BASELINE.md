# M5 baseline — token-by-token prefill (2026-12-04)

Measured with `cargo run --release -p rci-model --example
prefill_bench` on this machine (AMD EPYC 9D25, 4 cores),
TinyLlama-1.1B-Chat-v1.0 Q8_0, raw-prose prompts (Pride and
Prejudice opening, repeated), fresh session per length
after a 32-token warmup.

| prompt length | tok/s | seconds | effective weight streaming |
|---|---|---|---|
| 32 | 4.35 | 7.36 | 4.73 GiB/s |
| 128 | 4.31 | 29.68 | 4.70 GiB/s |
| 512 | 3.88 | 131.89 | 4.23 GiB/s |

Weights: 1,169,072,128 bytes (1.09 GiB) of tensors in the
GGUF file (file total 1,170,781,568 bytes; the rest is
metadata and alignment).

## Attribution

Per-token matmul work is ~2.26 GFLOP (1.13B matmul
parameters × 2 FLOPs). At 4.35 tok/s that is ~9.8
GFLOP/s effective — the AVX2 Q8_0 GEMV's rate (the
1024² qgemv microbenchmark measures 9.6–10.5 GFLOP/s),
not a memory-bandwidth limit: the path is compute-bound
in dequantization + FMA, re-reading the whole 1.17 GB of
weights once per token.

Attention is ~1% of the FLOPs at 512 tokens, but the
512-token run is still 11% slower per token than the
32-token run. The likely cause is the K/V gather: the
token path copies every cached K/V row into scratch per
head per token (at position 512 that is ~184 MB of gather
copies per token across 22 layers × 32 heads), plus
worsening cache locality as the cache grows. The tiled
attention in Slice 4 reads K/V straight from the cache
and should close most of that gap.

## What the slices must beat

- Slice 2 (batched prefill): correctness only — the M4
  GEMM measures 6.6 GFLOP/s against the GEMV's ~10, so
  batching alone is expected to land at parity or a small
  regression. Any speedup here is a bonus, not the goal.
- Slice 3 (blocked GEMM): the GEMM must reach past
  ~10 GFLOP/s on the model shapes for prefill to beat
  4.35 tok/s at all; 15–20 GFLOP/s would roughly double
  prefill throughput.
- Slice 4 (tiled attention): the 512-token per-token rate
  should stop degrading relative to 32 tokens.
