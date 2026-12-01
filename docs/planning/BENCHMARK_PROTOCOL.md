# Benchmark Protocol — Rust Engine vs llama.cpp

## 1. Purpose

Produce fair, repeatable measurements of prompt prefill, generation, memory use and kernel performance. The protocol must prevent misleading comparisons caused by different models, tokens, quantization, build flags or CPU settings.

## 2. Reference implementation

Use an optimized llama.cpp build pinned to an exact commit or release. Record:
- Commit SHA.
- Compiler and version.
- Build flags.
- Enabled CPU backends.
- Runtime command and arguments.

Do not compare against a debug build or intentionally disabled optimized paths.

## 3. Fair-comparison requirements

Both engines must use:
- Same model file and SHA-256 hash.
- Same GGUF quantization.
- Same tokenizer and exact input token IDs.
- Same prompt length and content.
- Same context length.
- Same batch size and logical workload.
- Same CPU affinity.
- Same thread count, where equivalent.
- Same output length for generation.
- Equivalent attention and KV-cache settings.

If a feature or quantization is not supported equivalently, mark the comparison unsupported rather than substituting a different format.

## 4. Benchmark categories

### A. Microkernels
- GEMM: representative M/N/K sizes.
- GEMV: representative output/input dimensions.
- Q4/Q8 dot products.
- RMSNorm.
- RoPE.
- Softmax.
- Attention tiles.
Report latency, throughput, selected kernel, workspace and thread count.

### B. Prefill
Measure already-tokenized input through completion of prompt processing and availability of next-token logits. Report tokens/second and elapsed time.

Suggested prompt lengths: 128, 512, 2K, 4K, 8K and 16K, subject to model context and available resources.

### C. Generation
Measure token generation separately. Report tokens/second, per-token latency and output length.

### D. End-to-end
Include tokenization, model load, prefill and generation as separate submetrics, plus total elapsed time.

### E. Memory
Record peak RSS, model mapping size, resident memory, workspace peak, KV cache size, page faults and load time.

### F. Concurrency
Test 1, 2, 4, 8 and 16 concurrent requests where resources permit. Report aggregate throughput and p50/p95/p99 latency.

## 5. Model matrix

Use a curated model set that can actually be obtained and legally used:
- Small: approximately 0.5B–1B.
- Small/medium: approximately 3B.
- Standard: approximately 7B–8B.
- Larger: approximately 14B.
- Large: approximately 32B.
- Very large: approximately 70B when RAM and storage permit.

Record exact repository, checkpoint, file hash, architecture, context and quantization. A model-size label alone is insufficient.

## 6. Hardware matrix

For each machine, record:
- CPU vendor, model and stepping.
- Microcode.
- Physical/logical cores.
- Cache sizes.
- SIMD features and OS usability.
- NUMA topology.
- RAM capacity and speed if available.
- Storage model and type.
- Linux distribution and kernel.
- Rust compiler.
- llama.cpp commit.
- Power/frequency policy and thermal conditions.

Test native x86-64 and native AArch64 systems. Emulation is not a performance substitute.

## 7. Repetition and statistics

Suggested baseline:
- 5 warm-up runs.
- 10 measured runs.
- Report median, minimum, maximum and dispersion.
- Repeat noisy results.
- Run isolated tests where possible.
- Record background load.

For release qualification, increase repetitions where variance is high. Do not hide outliers; explain exclusions.

## 8. Metrics

Prefill throughput:

TPS_prefill = prompt_tokens / prefill_seconds

Relative speedup:

Speedup = Rust_prefill_TPS / llama_cpp_prefill_TPS

Relative improvement:

Improvement_percent = (Speedup - 1) × 100

Report absolute measurements alongside ratios. A ratio without workload and hardware metadata is not a valid performance claim.

## 9. Linux tools

Useful tools:
- lscpu
- numactl --hardware
- perf stat
- perf record
- perf report
- hyperfine
- hwloc
- Criterion
- FlameGraph

Example diagnostic commands:

```bash
lscpu
numactl --hardware
perf stat -d ./target/release/rci-bench prefill --config benchmark.json
hyperfine './target/release/rci-bench run --engine rust --config benchmark.json'
```

The actual benchmark runner must create equivalent llama.cpp invocations and validate the model/input configuration before comparing results.

## 10. Report schema

Every report must include:
- Engine name and version.
- Git commit.
- Compiler/build flags.
- CPU and OS metadata.
- Model hash and quantization.
- Exact token count and input token hash.
- Batch, threads and affinity.
- Warm-up and measured run counts.
- Median latency and tokens/second.
- Peak RSS and page faults.
- Selected kernel path.
- Correctness status.
- Reference engine commit and settings.

## 11. Regression policy

- Correctness or safety failure: block.
- Unsupported instruction execution: block.
- Memory corruption: block.
- More than 5% regression on a stable reference workload: investigate.
- Noisy or inconsistent result: inconclusive, rerun.
- Performance improvement: accept only with reproducible evidence and no unacceptable correctness or memory regression.

## 12. Benchmark integrity

Never:
- Compare different quantizations as if identical.
- Use different prompt token IDs.
- include model load in one result but not the other.
- compare different thread counts without disclosing them.
- report a best-of-many run as the typical result.
- claim universal superiority from one CPU.
- infer a kernel was used from build flags alone; record runtime dispatch.
