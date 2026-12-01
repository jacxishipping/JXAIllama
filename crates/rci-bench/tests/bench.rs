use rci_bench::{RunOptions, mean_stddev, median_ns, run_benchmarks};
use rci_kernels::{FeatureSet, KernelOp, Registry};

#[test]
fn median_and_mean_stddev() {
    assert_eq!(median_ns(vec![1.0, 2.0, 3.0]), 2.0);
    assert_eq!(median_ns(vec![1.0, 2.0, 3.0, 4.0]), 2.5);
    assert_eq!(median_ns(vec![]), 0.0);
    let (mean, stddev) = mean_stddev(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    assert!((mean - 5.0).abs() < 1e-9);
    assert!((stddev - 2.0).abs() < 1e-9);
}

#[test]
fn run_dot_benchmark_produces_a_valid_report() {
    let options = RunOptions {
        warmup_runs: 1,
        measured_runs: 2,
        threads: 1,
        workloads: vec!["dot".to_string()],
    };
    let report = run_benchmarks(&options);
    assert_eq!(report.schema_version, 1);
    assert_eq!(report.engine.name, "rci");
    assert!(!report.engine.compiler.is_empty());
    assert!(report.environment.logical_cores >= 1);
    assert_eq!(report.workloads.len(), 1);
    let workload = &report.workloads[0];
    assert_eq!(workload.name, "dot");
    assert_eq!(workload.shape["len"], 1_000_000);
    assert_eq!(workload.measured_runs, 2);
    assert_eq!(workload.warmup_runs, 1);
    // The selected kernel is whatever the registry selects
    // for dot on this machine: "dot-avx2" where AVX2/FMA
    // are usable (M3 Slice 2), "dot-scalar" elsewhere.
    // (Before Slice 2 this was hard-coded to "dot-scalar",
    // because no optimized kernel existed yet.)
    let expected_kernel = Registry::default_registry()
        .select_or_scalar(KernelOp::Dot, &FeatureSet::detect())
        .name
        .to_string();
    assert_eq!(workload.selected_kernel, expected_kernel);
    assert_eq!(workload.correctness, "pass");
    assert!(workload.median_ns > 0.0);
    assert!(workload.throughput_per_sec > 0.0);
    assert_eq!(workload.throughput_unit, "flop/s");
    // JSON round-trip. f64 fields compare within tolerance:
    // serde_json's own float parser can be off by 1 ULP for
    // some values (verified in isolation: it serializes
    // 184372648.09640774 correctly, then parses that decimal
    // back as the neighbouring double). The JSON itself is
    // exact; a correctly-rounded reader gets the exact value.
    // Exact f64 equality after a round-trip is therefore not
    // a property the report format can promise.
    let json = report.to_json().unwrap();
    assert!(json.contains("\"schema_version\": 1"));
    assert!(json.contains(&expected_kernel));
    let parsed: rci_bench::BenchReport = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.schema_version, report.schema_version);
    assert_eq!(parsed.engine, report.engine);
    assert_eq!(parsed.environment, report.environment);
    assert_eq!(parsed.generated_at_unix, report.generated_at_unix);
    assert_eq!(parsed.workloads.len(), report.workloads.len());
    let (a, b) = (&parsed.workloads[0], &report.workloads[0]);
    assert_eq!(a.name, b.name);
    assert_eq!(a.shape, b.shape);
    assert_eq!(a.elements, b.elements);
    assert_eq!(a.bytes, b.bytes);
    assert_eq!(a.selected_kernel, b.selected_kernel);
    assert_eq!(a.correctness, b.correctness);
    for (x, y) in [
        (a.median_ns, b.median_ns),
        (a.min_ns, b.min_ns),
        (a.max_ns, b.max_ns),
        (a.mean_ns, b.mean_ns),
        (a.stddev_ns, b.stddev_ns),
        (a.throughput_per_sec, b.throughput_per_sec),
        (a.output_checksum, b.output_checksum),
    ] {
        assert!((x - y).abs() <= 1e-9 * y.abs().max(1.0), "{x} vs {y}");
    }
}

#[test]
fn json_float_round_trip_is_within_one_ulp() {
    // Regression note for the tolerance above: serde_json
    // 1.0.154 serializes this value exactly, but parses it
    // back as the neighbouring double. Pin the behaviour so
    // a future serde_json upgrade that fixes it is visible.
    let v: f64 = 2_000_000.0 / (10_847_596.0 / 1e9);
    let json = serde_json::to_string(&v).unwrap();
    assert_eq!(json, "184372648.09640774");
    let back: f64 = serde_json::from_str(&json).unwrap();
    assert!((back - v).abs() <= f64::EPSILON * v.abs());
}

#[test]
fn unknown_workload_produces_an_empty_report() {
    let options = RunOptions {
        warmup_runs: 0,
        measured_runs: 0,
        threads: 1,
        workloads: vec!["nope".to_string()],
    };
    let report = run_benchmarks(&options);
    assert!(report.workloads.is_empty());
}
