//! Criterion microbenchmarks for the scalar kernels.
//!
//! Foundation defaults are deliberately small (20 samples,
//! 3 seconds per benchmark) so `cargo bench` stays quick
//! on a small machine. Raise them for a real measurement
//! campaign. These benchmarks measure the scalar reference;
//! they are the baseline optimized kernels are compared
//! against in M3–M5.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rci_kernels::{FeatureSet, GemmDims, Registry};

fn fill(data: &mut [f32], seed: u64) {
    let mut state = seed;
    for v in data.iter_mut() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (state >> 11) as f64 / (1_u64 << 53) as f64;
        *v = (u * 2.0 - 1.0) as f32;
    }
}

fn bench_gemm(c: &mut Criterion) {
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    let mut group = c.benchmark_group("gemm");
    for size in [64_usize, 128, 256] {
        let (m, n, k) = (size, size, size);
        let mut a = vec![0.0; m * k];
        let mut b = vec![0.0; k * n];
        fill(&mut a, 0x1234);
        fill(&mut b, 0x5678);
        let mut cc = vec![0.0; m * n];
        group.throughput(Throughput::Elements((2 * m * n * k) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |bencher, _| {
            bencher.iter(|| {
                registry
                    .gemm(
                        rci_kernels::GemmCall {
                            dims: GemmDims { m, n, k },
                            a: &a,
                            b: &b,
                            c: black_box(&mut cc),
                            alpha: 1.0,
                            beta: 0.0,
                        },
                        &features,
                    )
                    .unwrap();
                black_box(cc.iter().sum::<f32>());
            });
        });
    }
    group.finish();
}

fn bench_gemv(c: &mut Criterion) {
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    let mut group = c.benchmark_group("gemv");
    for size in [256_usize, 1024] {
        let (m, n) = (size, size);
        let mut a = vec![0.0; m * n];
        let mut x = vec![0.0; n];
        fill(&mut a, 0x9abc);
        fill(&mut x, 0xdef0);
        let mut y = vec![0.0; m];
        group.throughput(Throughput::Elements((2 * m * n) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |bencher, _| {
            bencher.iter(|| {
                registry
                    .gemv(
                        rci_kernels::GemvCall {
                            m,
                            n,
                            a: &a,
                            x: &x,
                            y: black_box(&mut y),
                            alpha: 1.0,
                            beta: 0.0,
                        },
                        &features,
                    )
                    .unwrap();
                black_box(y.iter().sum::<f32>());
            });
        });
    }
    group.finish();
}

fn bench_dot_rmsnorm_add(c: &mut Criterion) {
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    let mut group = c.benchmark_group("reductions");
    let mut a = vec![0.0; 1_000_000];
    let mut b = vec![0.0; 1_000_000];
    fill(&mut a, 0x1111);
    fill(&mut b, 0x2222);
    group.throughput(Throughput::Elements(1_000_000));
    group.bench_function("dot", |bencher| {
        bencher.iter(|| black_box(registry.dot(&a, &b, &features).unwrap()));
    });
    let mut out = vec![0.0; 1_000_000];
    group.bench_function("add", |bencher| {
        bencher.iter(|| {
            rci_kernels::add(&a, &b, black_box(&mut out)).unwrap();
            black_box(out.iter().sum::<f32>());
        });
    });
    let mut x = vec![0.0; 4096];
    fill(&mut x, 0x3333);
    let mut norm = vec![0.0; 4096];
    group.throughput(Throughput::Elements(4096));
    group.bench_function("rmsnorm", |bencher| {
        bencher.iter(|| {
            registry
                .rmsnorm(&x, None, 1e-6, black_box(&mut norm), &features)
                .unwrap();
            black_box(norm.iter().sum::<f32>());
        });
    });
    group.finish();
}

criterion_group! {
    name = kernels;
    config = Criterion::default()
        .sample_size(20)
        .measurement_time(std::time::Duration::from_secs(3));
    targets = bench_gemm, bench_gemv, bench_dot_rmsnorm_add
}
criterion_main!(kernels);
