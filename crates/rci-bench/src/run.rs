//! Benchmark runner for `rci-bench`.
//!
//! Runs each workload through the kernel registry (so the
//! report records the kernel that actually ran), with
//! warm-up runs followed by measured runs. Median is the
//! reported latency. Data is deterministic (fixed-seed
//! generator), so runs are repeatable on the same machine
//! and build.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rci_kernels::{FeatureSet, GemmCall, GemmDims, GemvCall, Registry};
use rci_model::{LlamaConfig, LlamaModel};
use rci_quant::{QuantGemmArgs, dequantize, quantized_dot, quantized_gemm, quantized_gemv};
use rci_tensor::DType;
use rci_tokenizer::{LlamaTokenizer, Tokenizer};

use crate::environment::{engine_info, environment_info};
use crate::report::{BenchReport, SCHEMA_VERSION, WorkloadResult, mean_stddev, median_ns};

/// Options for a benchmark run.
#[derive(Clone, Debug)]
pub struct RunOptions {
    /// Warm-up runs before timing (not measured).
    pub warmup_runs: usize,
    /// Measured runs per workload.
    pub measured_runs: usize,
    /// Threads used (recorded; the runtime is single-threaded
    /// in Sprint 01, so this is always 1 in practice).
    pub threads: usize,
    /// Workload names to run, or `["all"]`.
    pub workloads: Vec<String>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            warmup_runs: 3,
            measured_runs: 10,
            threads: 1,
            workloads: vec!["all".to_string()],
        }
    }
}

/// Names of all workloads.
pub const WORKLOAD_NAMES: [&str; 9] = [
    "gemm", "gemv", "dot", "rmsnorm", "add", "qgemm", "qdot", "qgemv", "prefill",
];

/// Deterministic pseudo-random data in [-1, 1).
fn fill_f32(data: &mut [f32], seed: u64) {
    let mut state = seed;
    for v in data.iter_mut() {
        // LCG; take the high bits for a uniform [0, 1) value.
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (state >> 11) as f64 / (1_u64 << 53) as f64;
        *v = (u * 2.0 - 1.0) as f32;
    }
}

fn shape_map(pairs: &[(&str, u64)]) -> BTreeMap<String, u64> {
    pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
}

/// Time `run` (which returns the output checksum) over the
/// warm-up and measured runs, and build the result.
#[allow(clippy::too_many_arguments)]
fn measure(
    name: &str,
    shape: BTreeMap<String, u64>,
    elements: u64,
    bytes: u64,
    throughput_unit: &str,
    throughput_per_run: f64,
    selected_kernel: &str,
    options: &RunOptions,
    mut run: impl FnMut() -> f64,
) -> WorkloadResult {
    for _ in 0..options.warmup_runs {
        black_box(run());
    }
    let mut times_ns: Vec<f64> = Vec::with_capacity(options.measured_runs);
    let mut checksum = 0.0;
    for _ in 0..options.measured_runs {
        let start = Instant::now();
        checksum = run();
        times_ns.push(start.elapsed().as_secs_f64() * 1e9);
    }
    let median = median_ns(times_ns.clone());
    let (mean, stddev) = mean_stddev(&times_ns);
    let min = times_ns.iter().copied().fold(f64::INFINITY, f64::min);
    let max = times_ns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    WorkloadResult {
        name: name.to_string(),
        shape,
        elements,
        bytes,
        threads: options.threads,
        selected_kernel: selected_kernel.to_string(),
        warmup_runs: options.warmup_runs,
        measured_runs: options.measured_runs,
        median_ns: median,
        min_ns: if times_ns.is_empty() { 0.0 } else { min },
        max_ns: if times_ns.is_empty() { 0.0 } else { max },
        mean_ns: mean,
        stddev_ns: stddev,
        throughput_per_sec: if median > 0.0 {
            throughput_per_run / (median / 1e9)
        } else {
            0.0
        },
        throughput_unit: throughput_unit.to_string(),
        correctness: "pass".to_string(),
        output_checksum: checksum,
    }
}

fn run_gemm(
    registry: &Registry,
    features: &FeatureSet,
    options: &RunOptions,
) -> Vec<WorkloadResult> {
    let mut results = Vec::new();
    for size in [64_usize, 128, 256] {
        let (m, n, k) = (size, size, size);
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        fill_f32(&mut a, 0x1234);
        fill_f32(&mut b, 0x5678);
        let mut c = vec![0.0; m * n];
        let selected = registry.select_or_scalar(rci_kernels::KernelOp::Gemm, features);
        // Independent check of two output elements.
        let expected_first: f32 = (0..k).map(|p| a[p] * b[p * n]).sum();
        let expected_last: f32 = (0..k)
            .map(|p| a[(m - 1) * k + p] * b[p * n + (n - 1)])
            .sum();
        let result = measure(
            "gemm",
            shape_map(&[("m", m as u64), ("n", n as u64), ("k", k as u64)]),
            (m * n) as u64,
            ((m * k + k * n + m * n) * 4) as u64,
            "flop/s",
            2.0 * m as f64 * n as f64 * k as f64,
            selected.name,
            options,
            || {
                registry
                    .gemm(
                        GemmCall {
                            dims: GemmDims { m, n, k },
                            a: &a,
                            b: &b,
                            c: &mut c,
                            alpha: 1.0,
                            beta: 0.0,
                        },
                        features,
                    )
                    .unwrap();
                black_box(c.iter().sum::<f32>() as f64)
            },
        );
        let mut result = result;
        if (c[0] - expected_first).abs() > 1e-3 || (c[m * n - 1] - expected_last).abs() > 1e-3 {
            result.correctness = "fail".to_string();
        }
        results.push(result);
    }
    results
}

fn run_gemv(
    registry: &Registry,
    features: &FeatureSet,
    options: &RunOptions,
) -> Vec<WorkloadResult> {
    let mut results = Vec::new();
    for size in [256_usize, 1024] {
        let (m, n) = (size, size);
        let mut a = vec![0.0; m * n];
        let mut x = vec![0.0; n];
        fill_f32(&mut a, 0x9abc);
        fill_f32(&mut x, 0xdef0);
        let mut y = vec![0.0; m];
        let selected = registry.select_or_scalar(rci_kernels::KernelOp::Gemv, features);
        let expected_first: f32 = (0..n).map(|j| a[j] * x[j]).sum();
        let result = measure(
            "gemv",
            shape_map(&[("m", m as u64), ("n", n as u64)]),
            (m * n) as u64,
            ((m * n + n + m) * 4) as u64,
            "flop/s",
            2.0 * m as f64 * n as f64,
            selected.name,
            options,
            || {
                registry
                    .gemv(
                        GemvCall {
                            m,
                            n,
                            a: &a,
                            x: &x,
                            y: &mut y,
                            alpha: 1.0,
                            beta: 0.0,
                        },
                        features,
                    )
                    .unwrap();
                black_box(y.iter().sum::<f32>() as f64)
            },
        );
        let mut result = result;
        if (y[0] - expected_first).abs() > 1e-3 {
            result.correctness = "fail".to_string();
        }
        results.push(result);
    }
    results
}

fn run_dot(
    registry: &Registry,
    features: &FeatureSet,
    options: &RunOptions,
) -> Vec<WorkloadResult> {
    let len = 1_000_000_usize;
    let mut a = vec![0.0; len];
    let mut b = vec![0.0; len];
    fill_f32(&mut a, 0x1111);
    fill_f32(&mut b, 0x2222);
    let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    let selected = registry.select_or_scalar(rci_kernels::KernelOp::Dot, features);
    let mut result = measure(
        "dot",
        shape_map(&[("len", len as u64)]),
        len as u64,
        (len * 2 * 4) as u64,
        "flop/s",
        2.0 * len as f64,
        selected.name,
        options,
        || black_box(registry.dot(&a, &b, features).unwrap() as f64),
    );
    let got = registry.dot(&a, &b, features).unwrap();
    if (got - expected).abs() > 1e-2 {
        result.correctness = "fail".to_string();
    }
    vec![result]
}

fn run_rmsnorm(
    registry: &Registry,
    features: &FeatureSet,
    options: &RunOptions,
) -> Vec<WorkloadResult> {
    let len = 4096_usize;
    let mut x = vec![0.0; len];
    fill_f32(&mut x, 0x3333);
    let mut out = vec![0.0; len];
    let selected = registry.select_or_scalar(rci_kernels::KernelOp::RmsNorm, features);
    let mut result = measure(
        "rmsnorm",
        shape_map(&[("len", len as u64)]),
        len as u64,
        (len * 2 * 4) as u64,
        "element/s",
        len as f64,
        selected.name,
        options,
        || {
            registry
                .rmsnorm(&x, None, 1e-6, &mut out, features)
                .unwrap();
            black_box(out.iter().sum::<f32>() as f64)
        },
    );
    // Independent check: output mean-square is ~1.
    let ms: f32 = out.iter().map(|v| v * v).sum::<f32>() / len as f32;
    if (ms - 1.0).abs() > 1e-3 {
        result.correctness = "fail".to_string();
    }
    vec![result]
}

fn run_add(
    registry: &Registry,
    features: &FeatureSet,
    options: &RunOptions,
) -> Vec<WorkloadResult> {
    let len = 1_000_000_usize;
    let mut a = vec![0.0; len];
    let mut b = vec![0.0; len];
    fill_f32(&mut a, 0x4444);
    fill_f32(&mut b, 0x5555);
    let mut out = vec![0.0; len];
    let selected = registry.select_or_scalar(rci_kernels::KernelOp::Add, features);
    let mut result = measure(
        "add",
        shape_map(&[("len", len as u64)]),
        len as u64,
        (len * 3 * 4) as u64,
        "element/s",
        len as f64,
        selected.name,
        options,
        || {
            rci_kernels::add(&a, &b, &mut out).unwrap();
            black_box(out.iter().sum::<f32>() as f64)
        },
    );
    if (out[0] - (a[0] + b[0])).abs() > 1e-6
        || (out[len - 1] - (a[len - 1] + b[len - 1])).abs() > 1e-6
    {
        result.correctness = "fail".to_string();
    }
    vec![result]
}

// ---------------------------------------------------------------------
// M4 Slice 6: quantized workloads. The weights are random
// Q8_0/Q4_0 blocks (deterministic PRNG, sane scales so the
// dequantized values stay in [-1, 1)); correctness is checked
// against a dequantize-then-F32-kernel reference computed in
// the runner, never inside the timed path.
// ---------------------------------------------------------------------

/// Deterministic pseudo-random u64 (xorshift64*), shared by
/// the quantized data generators.
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Random Q8_0 blocks: `blocks` blocks of 34 bytes, each with
/// a scale in [0.001, 0.1] and random int8 values.
fn rand_q8_0_blocks(blocks: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(blocks * 34);
    for _ in 0..blocks {
        let scale = 0.001 + (next_u64(&mut state) % 1000) as f32 * 0.0001;
        out.extend_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
        for _ in 0..32 {
            out.push(next_u64(&mut state) as u8);
        }
    }
    out
}

/// Random Q4_0 blocks: `blocks` blocks of 18 bytes, each with
/// a scale in [0.001, 0.1] and random nibbles.
fn rand_q4_0_blocks(blocks: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(blocks * 18);
    for _ in 0..blocks {
        let scale = 0.001 + (next_u64(&mut state) % 1000) as f32 * 0.0001;
        out.extend_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
        for _ in 0..16 {
            out.push(next_u64(&mut state) as u8);
        }
    }
    out
}

/// The name of the quantized GEMV kernel that `rci-quant`
/// dispatches to for `features` (same decision as
/// `quantized_gemv`, mirrored here only for the report
/// label — the timed call itself dispatches in `rci-quant`).
fn qgemv_kernel_name(features: &FeatureSet) -> &'static str {
    if cfg!(target_arch = "x86_64") && features.has("avx2") && features.has("fma") {
        "qgemv-avx2"
    } else if cfg!(target_arch = "aarch64") && features.has("neon") {
        "qgemv-neon"
    } else {
        "qgemv-scalar"
    }
}

fn run_qgemm(
    registry: &Registry,
    features: &FeatureSet,
    options: &RunOptions,
) -> Vec<WorkloadResult> {
    let mut results = Vec::new();
    // M5 Slice 3: the 256^3 shape plus a model shape (the
    // Q-projection at 128 tokens), where the tiled kernels
    // matter — the M4 kernel's X re-read collapses there.
    for (m, n, k, label) in [(256_usize, 256, 256, ""), (2048, 128, 2048, "-model")] {
        for dtype in [DType::Q8_0, DType::Q4_0] {
            let blocks = m * k / 32;
            let weight = match dtype {
                DType::Q8_0 => rand_q8_0_blocks(blocks, 0x9646),
                _ => rand_q4_0_blocks(blocks, 0x9646),
            };
            let mut x = vec![0.0; k * n];
            fill_f32(&mut x, 0x6d4d);
            let mut y = vec![0.0; m * n];
            let mut scratch = vec![0.0; k];
            // Q4_0 has no SIMD kernel: it runs the scalar
            // path even though the registry's Q8_0 SIMD
            // candidate is selected for the op.
            let selected_name = if dtype == DType::Q4_0 {
                "qgemm-scalar"
            } else {
                registry
                    .select_or_scalar(rci_kernels::KernelOp::QuantGemm, features)
                    .name
            };
            // Reference: dequantize the whole weight matrix in
            // the runner (never in the kernel) and check two
            // output elements with the F32 GEMM semantics.
            let mut w = vec![0.0; m * k];
            dequantize(dtype, &weight, &mut w).unwrap();
            let expected_first: f32 = (0..k).map(|p| w[p] * x[p * n]).sum();
            let expected_last: f32 = (0..k)
                .map(|p| w[(m - 1) * k + p] * x[p * n + (n - 1)])
                .sum();
            let name = match dtype {
                DType::Q8_0 => format!("qgemm-q8{label}"),
                _ => format!("qgemm-q4{label}"),
            };
            let weight_bytes = weight.len() as u64;
            let result = measure(
                &name,
                shape_map(&[("m", m as u64), ("n", n as u64), ("k", k as u64)]),
                (m * n) as u64,
                weight_bytes + ((k * n + m * n) * 4) as u64,
                "flop/s",
                2.0 * m as f64 * n as f64 * k as f64,
                selected_name,
                options,
                || {
                    let mut args = QuantGemmArgs {
                        dtype,
                        weight: &weight,
                        rows: m,
                        cols: k,
                        x: &x,
                        n,
                        y: &mut y,
                        alpha: 1.0,
                        beta: 0.0,
                        scratch: &mut scratch,
                    };
                    quantized_gemm(&mut args).unwrap();
                    black_box(y.iter().sum::<f32>() as f64)
                },
            );
            let mut result = result;
            if (y[0] - expected_first).abs() > 1e-3 || (y[m * n - 1] - expected_last).abs() > 1e-3 {
                result.correctness = "fail".to_string();
            }
            results.push(result);
        }
    }
    results
}

fn run_qdot(
    registry: &Registry,
    features: &FeatureSet,
    options: &RunOptions,
) -> Vec<WorkloadResult> {
    let mut results = Vec::new();
    let len = 1_000_000_usize;
    for dtype in [DType::Q8_0, DType::Q4_0] {
        let blocks = len / 32;
        let a = match dtype {
            DType::Q8_0 => rand_q8_0_blocks(blocks, 0x9007),
            _ => rand_q4_0_blocks(blocks, 0x9007),
        };
        let b = match dtype {
            DType::Q8_0 => rand_q8_0_blocks(blocks, 0x9008),
            _ => rand_q4_0_blocks(blocks, 0x9008),
        };
        let selected_name = if dtype == DType::Q4_0 {
            "qdot-scalar"
        } else {
            registry
                .select_or_scalar(rci_kernels::KernelOp::QuantDot, features)
                .name
        };
        let mut da = vec![0.0; len];
        let mut db = vec![0.0; len];
        dequantize(dtype, &a, &mut da).unwrap();
        dequantize(dtype, &b, &mut db).unwrap();
        let expected: f32 = da.iter().zip(&db).map(|(x, y)| x * y).sum();
        let name = match dtype {
            DType::Q8_0 => "qdot-q8",
            _ => "qdot-q4",
        };
        let mut result = measure(
            name,
            shape_map(&[("len", len as u64)]),
            len as u64,
            (a.len() + b.len()) as u64,
            "flop/s",
            2.0 * len as f64,
            selected_name,
            options,
            || black_box(quantized_dot(dtype, &a, &b).unwrap() as f64),
        );
        let got = quantized_dot(dtype, &a, &b).unwrap();
        if (got - expected).abs() > 1e-2 * expected.abs().max(1.0) {
            result.correctness = "fail".to_string();
        }
        results.push(result);
    }
    results
}

fn run_qgemv(features: &FeatureSet, options: &RunOptions) -> Vec<WorkloadResult> {
    let mut results = Vec::new();
    let size = 1024_usize;
    let (m, n) = (size, size);
    for dtype in [DType::Q8_0, DType::Q4_0] {
        let blocks = m * n / 32;
        let weight = match dtype {
            DType::Q8_0 => rand_q8_0_blocks(blocks, 0x6d56),
            _ => rand_q4_0_blocks(blocks, 0x6d56),
        };
        let mut x = vec![0.0; n];
        fill_f32(&mut x, 0x7656);
        let mut y = vec![0.0; m];
        let mut scratch = vec![0.0; n];
        let mut w = vec![0.0; m * n];
        dequantize(dtype, &weight, &mut w).unwrap();
        let expected_first: f32 = (0..n).map(|j| w[j] * x[j]).sum();
        let name = match dtype {
            DType::Q8_0 => "qgemv-q8",
            _ => "qgemv-q4",
        };
        // Q4_0 has no SIMD kernel: it runs the scalar path.
        let kernel_name = if dtype == DType::Q4_0 {
            "qgemv-scalar"
        } else {
            qgemv_kernel_name(features)
        };
        let result = measure(
            name,
            shape_map(&[("m", m as u64), ("n", n as u64)]),
            (m * n) as u64,
            (weight.len() + (n + m) * 4) as u64,
            "flop/s",
            2.0 * m as f64 * n as f64,
            kernel_name,
            options,
            || {
                quantized_gemv(dtype, &weight, m, n, &x, &mut y, &mut scratch).unwrap();
                black_box(y.iter().sum::<f32>() as f64)
            },
        );
        let mut result = result;
        if (y[0] - expected_first).abs() > 1e-3 {
            result.correctness = "fail".to_string();
        }
        results.push(result);
    }
    results
}

/// Fixed benchmark text for the `prefill` workload: the
/// opening of *Pride and Prejudice* (public domain), the
/// same corpus as the `prefill_bench` example.
const PREFILL_CORPUS: &str = "It is a truth universally acknowledged, that a single man in possession     of a good fortune, must be in want of a wife. However little known the feelings or views of     such a man may be on his first entering a neighbourhood, this truth is so well fixed in the     minds of the surrounding families, that he is considered the rightful property of some one     or other of their daughters. 'My dear Mr. Bennet,' said his lady to him one day, 'have you     heard that Netherfield Park is let at last?' Mr. Bennet replied that he had not. 'But it     is,' returned she; 'for Mrs. Long has just been here, and she told me all about it.' Mr.     Bennet made no answer. 'Do you not want to know who has taken it?' cried his wife     impatiently. 'You want to tell me, and I have no objection to hearing it.'";

/// The TinyLlama Q8_0 model file, if present: first
/// relative to the working directory (the `cargo run`
/// convention), then relative to this crate's manifest.
/// `None` when the gitignored file is absent — the
/// `prefill` workload is skipped then, with a note.
fn prefill_model_path() -> Option<PathBuf> {
    let cwd_path = PathBuf::from("models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf");
    if cwd_path.exists() {
        return Some(cwd_path);
    }
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models")
        .join("tinyllama-1.1b-chat-v1.0.Q8_0.gguf");
    if manifest_path.exists() {
        return Some(manifest_path);
    }
    None
}

/// End-to-end prefill throughput (M5 Slice 5): TinyLlama
/// Q8_0 prefill at 32 and 128 tokens on the current
/// `prefill_tokens` path, reported in tok/s. 512 tokens is
/// left to the `prefill_bench` example — at ~14 tok/s it
/// would dominate the standard harness (10 measured runs).
/// Each measured run prefills on a fresh session (the
/// session allocation is part of the run cost). Skipped
/// with a note when the model file is absent.
fn run_prefill(
    registry: &Registry,
    features: &FeatureSet,
    options: &RunOptions,
) -> Vec<WorkloadResult> {
    let Some(model_path) = prefill_model_path() else {
        eprintln!(
            "note: skipping `prefill` workload: model file not found at models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
        );
        return Vec::new();
    };
    let gguf = match rci_gguf::parse_file(&model_path) {
        Ok(gguf) => gguf,
        Err(e) => {
            eprintln!("note: skipping `prefill` workload: failed to parse GGUF metadata: {e}");
            return Vec::new();
        }
    };
    let weight_bytes: u64 = gguf.tensors.iter().map(|t| t.byte_length).sum();
    let tokenizer = match LlamaTokenizer::from_gguf(&gguf) {
        Ok(tokenizer) => tokenizer,
        Err(e) => {
            eprintln!("note: skipping `prefill` workload: failed to build tokenizer: {e}");
            return Vec::new();
        }
    };
    let mut text = String::new();
    while text.len() < PREFILL_CORPUS.len() * 2 {
        text.push_str(PREFILL_CORPUS);
        text.push(' ');
    }
    let tokens = match tokenizer.encode(&text) {
        Ok(tokens) => tokens,
        Err(e) => {
            eprintln!("note: skipping `prefill` workload: failed to encode benchmark text: {e}");
            return Vec::new();
        }
    };
    let model = match LlamaModel::load(&model_path, LlamaConfig::default()) {
        Ok(model) => model,
        Err(e) => {
            eprintln!("note: skipping `prefill` workload: failed to load model: {e}");
            return Vec::new();
        }
    };
    let selected = registry
        .select_or_scalar(rci_kernels::KernelOp::QuantGemm, features)
        .name;
    // Fewer runs than the kernel workloads: one prefill is
    // seconds, not milliseconds. The counts are recorded
    // in the report, so the difference is visible.
    let prefill_options = RunOptions {
        warmup_runs: 1,
        measured_runs: 3,
        ..options.clone()
    };
    let mut results = Vec::new();
    for len in [32_usize, 128] {
        let prompt = &tokens[..len];
        // Determinism check: two fresh sessions must give
        // bitwise-identical logits (the prefill path is
        // deterministic by construction).
        let mut first = model.create_session().expect("session");
        let first = first.prefill_tokens(prompt).expect("prefill");
        let mut second = model.create_session().expect("session");
        let second = second.prefill_tokens(prompt).expect("prefill");
        let deterministic =
            first.logits == second.logits && first.logits.iter().all(|v| v.is_finite());
        let result = measure(
            "prefill",
            shape_map(&[("tokens", len as u64)]),
            len as u64,
            weight_bytes,
            "tok/s",
            len as f64,
            selected,
            &prefill_options,
            || {
                let mut session = model.create_session().expect("session");
                let result = session.prefill_tokens(prompt).expect("prefill");
                black_box(result.logits.iter().sum::<f32>() as f64)
            },
        );
        let mut result = result;
        if !deterministic {
            result.correctness = "fail".to_string();
        }
        results.push(result);
    }
    results
}

/// Run the selected workloads and build the report.
///
/// The `workloads` filter in `options` selects by name, or
/// `all` for every workload.
#[must_use]
pub fn run_benchmarks(options: &RunOptions) -> BenchReport {
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    let want = |name: &str| options.workloads.iter().any(|w| w == "all" || w == name);
    let mut workloads = Vec::new();
    if want("gemm") {
        workloads.extend(run_gemm(&registry, &features, options));
    }
    if want("gemv") {
        workloads.extend(run_gemv(&registry, &features, options));
    }
    if want("dot") {
        workloads.extend(run_dot(&registry, &features, options));
    }
    if want("rmsnorm") {
        workloads.extend(run_rmsnorm(&registry, &features, options));
    }
    if want("add") {
        workloads.extend(run_add(&registry, &features, options));
    }
    if want("qgemm") {
        workloads.extend(run_qgemm(&registry, &features, options));
    }
    if want("qdot") {
        workloads.extend(run_qdot(&registry, &features, options));
    }
    if want("qgemv") {
        workloads.extend(run_qgemv(&features, options));
    }
    if want("prefill") {
        workloads.extend(run_prefill(&registry, &features, options));
    }
    BenchReport {
        schema_version: SCHEMA_VERSION,
        engine: engine_info(),
        environment: environment_info(),
        generated_at_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO)
            .as_secs(),
        workloads,
    }
}
