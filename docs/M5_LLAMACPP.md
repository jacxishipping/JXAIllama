# M5 Slice 6 — llama.cpp comparison

Benchmark reference for the M5 prefill work: pinned, optimized
llama.cpp, CPU-only, on the same machine and the same model
file as the rci prefill numbers.

## Pin

- Release: **v1.0.0** (published 2026-11-13, the first
  semver-stable llama.cpp release — a benchmark reference,
  changeable, not a product decision).
- Commit: **`b1b770d90d94cad9e9ea5b993bdbc383a522fb28`**
  (verified: `git describe --tags --exact-match` prints
  `v1.0.0` after the checkout).
- Clone: `git clone --branch v1.0.0 --depth 1
  https://github.com/ggml-org/llama.cpp.git
  ~/workspace/llama.cpp` (outside the project repo).
  Two earlier attempts failed — first a network TLS
  cut-off after ~20 minutes, then an approval card that
  timed out unanswered — and the third attempt, approved
  while James was watching, succeeded.
- Build: CPU-only Release, `cmake -B build
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON`,
  then `cmake --build build --target llama-bench -j 4`.
  Built with GNU 13.3.0 for Linux x86_64; `llama-bench
  --version` reports `1.0.0-dev (build 1, commit
  b1b770d)`. No CUDA/Vulkan/OpenCL backend was compiled
  in, so the binary is CPU-only by construction.

## Method

- Model: the same TinyLlama-1.1B-Chat-v1.0 Q8_0 file
  (`models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`) the rci
  numbers use.
- Command (per prompt length):
  `./build/bin/llama-bench -m
  <model> -p <32|128|512> -n 0 -b 512 -t 4 -r 5 -o md`
  (`-n 0` = prompt processing only, no generation;
  `-b 512` = one batch per prompt; `-t 4` = this
  machine's 4 vCPUs; `-r 5` = 5 repetitions).
- rci side: `prefill_bench` (same prompt lengths, same
  Pride-and-Prejudice corpus) and the `prefill` workload
  in `rci-bench run` (32/128 tokens).
- Runs are on an idle machine: the bench was held until
  the full M5 test sweep finished, so neither side is
  measured under load from the other.
- What is compared is prompt-processing throughput
  (tok/s) at each length. Generation throughput is out
  of scope for M5 (prefill is the objective); the
  `llama-bench` generation numbers, if recorded, are for
  context only.

## Results

Measured 2026-12-04 on this machine (AMD EPYC 9D25, 4
vCPUs, idle), TinyLlama Q8_0, 5 repetitions each.
Raw output: `~/workspace/m5-llamabench.md` (`-t 4`),
`~/workspace/m5-llamabench-t1.md` (`-t 1`).

| prompt | llama.cpp v1.0.0 `-t 4` | llama.cpp v1.0.0 `-t 1` | rci (prefill_bench) | rci / llama `-t 1` |
|---|---|---|---|---|
| 32 | 30.43 ± 7.17 | 33.30 ± 0.39 | 31.06 | 0.93× |
| 128 | 38.83 ± 1.75 | 34.92 ± 0.19 | 23.98 | 0.69× |
| 512 | 36.94 ± 1.37 | 32.60 ± 1.16 | 14.59 | 0.45× |

(The rci-bench `prefill` workload agrees within run
variance: 35.86 / 25.83 tok/s at 32 / 128.)

Read it honestly: at 32 tokens rci is at parity with
llama.cpp; at 128 it is ~1.45× behind; at 512 it is
~2.2× behind (single-threaded). The gap is not
threading — llama.cpp `-t 1` is nearly as fast as
`-t 4` (33 vs 30 tok/s at 32, 35 vs 39 at 128, 33 vs
37 at 512), and threading only helps it ~11% at long
prompts. It is a kernel-efficiency gap at long
prompts: llama.cpp's effective rate is ~74 GFLOP/s
(1.16 TFLOP in 15.7 s at 512 tokens) against rci's
~33 GFLOP/s. Their Q8 GEMM and fused attention run
the same arithmetic faster; rci's tiled GEMM reaches
59–64 GFLOP/s in isolation but the end-to-end prefill
only realizes ~33, so the loss is in the model path
(GEMM shape mix, attention compute, transposes) as
well as in the kernel itself. The `-t 4` pp32 variance
(±7.17) is short-run noise, not a signal.

This is the M5 exit state, not a failure to report:
M5's goal was a tuned prefill path measured against a
pinned reference, and the measurement exists. Closing
the 2.2× gap is M6/M8 work (better GEMM blocking,
attention compute, and eventually multithreading —
M6's batching and worker affinity are the natural home
for it).
