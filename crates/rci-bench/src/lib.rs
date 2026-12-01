//! `rci-bench`: independent benchmark runner and reports.
//!
//! Sprint 01, Day 8. The benchmark harness: Criterion
//! microbenchmarks (in `benches/kernels.rs`), and a
//! repeatable command-line runner (`rci-bench run`) that
//! produces a machine-readable JSON report with workload
//! shapes, environment metadata and the kernel that
//! actually ran, per benchmark protocol §10.

pub mod environment;
pub mod report;
pub mod run;

pub use environment::{BuildFlags, EngineInfo, EnvironmentInfo, engine_info, environment_info};
pub use report::{BenchReport, SCHEMA_VERSION, WorkloadResult, mean_stddev, median_ns};
pub use run::{RunOptions, WORKLOAD_NAMES, run_benchmarks};
