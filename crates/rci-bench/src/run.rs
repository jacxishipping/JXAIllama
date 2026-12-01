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
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rci_kernels::{FeatureSet, GemmCall, GemmDims, GemvCall, Registry};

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
pub const WORKLOAD_NAMES: [&str; 5] = ["gemm", "gemv", "dot", "rmsnorm", "add"];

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
