//! Benchmark report schema for `rci-bench`.
//!
//! The schema follows benchmark protocol §10, adapted to
//! microbenchmarks (no model, no tokens): every result
//! carries the workload shape, the environment it ran in,
//! the selected kernel, and the run counts. Median is the
//! reported latency; best-of-many is never reported as
//! typical.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::environment::{EngineInfo, EnvironmentInfo};

/// Schema version for the JSON report format.
pub const SCHEMA_VERSION: u32 = 1;

/// One measured workload result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkloadResult {
    /// Workload name, e.g. `gemm`.
    pub name: String,
    /// Shape parameters, e.g. `{"m": 128, "n": 128, "k": 128}`.
    pub shape: BTreeMap<String, u64>,
    /// Elements processed per run (for throughput).
    pub elements: u64,
    /// Bytes touched per run (inputs + output).
    pub bytes: u64,
    /// Threads used (1 today; the runtime is single-threaded).
    pub threads: usize,
    /// Kernel selected by the registry at run time.
    pub selected_kernel: String,
    pub warmup_runs: usize,
    pub measured_runs: usize,
    pub median_ns: f64,
    pub min_ns: f64,
    pub max_ns: f64,
    pub mean_ns: f64,
    pub stddev_ns: f64,
    /// Throughput in `throughput_unit` per second.
    pub throughput_per_sec: f64,
    /// Unit of `throughput_per_sec`, e.g. `flop/s`, `element/s`.
    pub throughput_unit: String,
    /// `pass` when the sampled output matched an independent
    /// check, `fail` otherwise.
    pub correctness: String,
    /// Sum of the output elements, so a run can be checked
    /// for having produced real output.
    pub output_checksum: f64,
}

/// A complete benchmark report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchReport {
    pub schema_version: u32,
    pub engine: EngineInfo,
    pub environment: EnvironmentInfo,
    /// Unix time (seconds) when the report was generated.
    pub generated_at_unix: u64,
    pub workloads: Vec<WorkloadResult>,
}

impl BenchReport {
    /// Serialize the report as pretty JSON.
    ///
    /// # Errors
    ///
    /// [`serde_json::Error`] — in practice unreachable for
    /// these types.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Median of a slice of durations in nanoseconds. For an even
/// count the two middle values are averaged.
#[must_use]
pub fn median_ns(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// Mean and population standard deviation of a slice.
#[must_use]
pub fn mean_stddev(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance =
        values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / values.len() as f64;
    (mean, variance.sqrt())
}
