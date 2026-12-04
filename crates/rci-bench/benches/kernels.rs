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
use rci_quant::{
    QuantGemmArgs, quantized_dot, quantized_gemm, quantized_gemv, quantized_gemv_with_features,
};
use rci_tensor::DType;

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

// ---------------------------------------------------------------------
// M4: quantized microbenchmarks. The weights are random Q8_0
// blocks (deterministic PRNG, sane scales). The qgemv pair is
// the Slice 4 fused-vs-unfused comparison: the dispatched
// (fused AVX2/NEON) kernel against the forced-scalar rows
// (dequantize into caller scratch), on the same data.
// ---------------------------------------------------------------------

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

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

fn bench_quant(c: &mut Criterion) {
    let mut group = c.benchmark_group("quant");
    // Q8_0 GEMM 256^3 (dispatched: AVX2 on this machine).
    group.throughput(Throughput::Elements(2 * 256 * 256 * 256));
    group.bench_function("qgemm-q8-256", |bencher| {
        let weight = rand_q8_0_blocks(256 * 256 / 32, 0x9646);
        let mut x = vec![0.0; 256 * 256];
        fill(&mut x, 0x6d4d);
        let mut y = vec![0.0; 256 * 256];
        let mut scratch = vec![0.0; 256];
        bencher.iter(|| {
            let mut args = QuantGemmArgs {
                dtype: DType::Q8_0,
                weight: &weight,
                rows: 256,
                cols: 256,
                x: &x,
                n: 256,
                y: &mut y,
                alpha: 1.0,
                beta: 0.0,
                scratch: &mut scratch,
            };
            quantized_gemm(&mut args).unwrap();
            black_box(&y);
        });
    });
    // Q8_0 GEMM 256^3, forced scalar (the Slice 4/6
    // baseline for the fused AVX2 kernel above).
    group.bench_function("qgemm-q8-256-scalar", |bencher| {
        let weight = rand_q8_0_blocks(256 * 256 / 32, 0x9646);
        let mut x = vec![0.0; 256 * 256];
        fill(&mut x, 0x6d4d);
        let mut y = vec![0.0; 256 * 256];
        let mut scratch = vec![0.0; 256];
        let empty = FeatureSet::empty();
        bencher.iter(|| {
            let mut args = QuantGemmArgs {
                dtype: DType::Q8_0,
                weight: &weight,
                rows: 256,
                cols: 256,
                x: &x,
                n: 256,
                y: &mut y,
                alpha: 1.0,
                beta: 0.0,
                scratch: &mut scratch,
            };
            rci_quant::quantized_gemm_with_features(&mut args, &empty).unwrap();
            black_box(&y);
        });
    });
    // Q8_0 dot, 1M elements (dispatched: AVX2 on this machine).
    group.throughput(Throughput::Elements(2 * 1_000_000));
    group.bench_function("qdot-q8-1m", |bencher| {
        let a = rand_q8_0_blocks(1_000_000 / 32, 0x9007);
        let b = rand_q8_0_blocks(1_000_000 / 32, 0x9008);
        bencher.iter(|| black_box(quantized_dot(DType::Q8_0, &a, &b).unwrap()));
    });
    // Q8_0 dot, 1M elements, forced scalar.
    group.bench_function("qdot-q8-1m-scalar", |bencher| {
        let a = rand_q8_0_blocks(1_000_000 / 32, 0x9007);
        let b = rand_q8_0_blocks(1_000_000 / 32, 0x9008);
        let empty = FeatureSet::empty();
        bencher.iter(|| {
            black_box(rci_quant::quantized_dot_with_features(DType::Q8_0, &a, &b, &empty).unwrap())
        });
    });
    // Q8_0 GEMV 1024^2, dispatched (fused) vs forced-scalar.
    group.throughput(Throughput::Elements(2 * 1024 * 1024));
    group.bench_function("qgemv-q8-1024", |bencher| {
        let weight = rand_q8_0_blocks(1024 * 1024 / 32, 0x6d56);
        let mut x = vec![0.0; 1024];
        fill(&mut x, 0x7656);
        let mut y = vec![0.0; 1024];
        let mut scratch = vec![0.0; 1024];
        bencher.iter(|| {
            quantized_gemv(DType::Q8_0, &weight, 1024, 1024, &x, &mut y, &mut scratch).unwrap();
            black_box(&y);
        });
    });
    group.bench_function("qgemv-q8-1024-scalar", |bencher| {
        let weight = rand_q8_0_blocks(1024 * 1024 / 32, 0x6d56);
        let mut x = vec![0.0; 1024];
        fill(&mut x, 0x7656);
        let mut y = vec![0.0; 1024];
        let mut scratch = vec![0.0; 1024];
        let empty = FeatureSet::empty();
        bencher.iter(|| {
            quantized_gemv_with_features(
                DType::Q8_0,
                &weight,
                1024,
                1024,
                &x,
                &mut y,
                &mut scratch,
                &empty,
            )
            .unwrap();
            black_box(&y);
        });
    });
    group.finish();
}

criterion_group! {
    name = kernels;
    config = Criterion::default()
        .sample_size(20)
        .measurement_time(std::time::Duration::from_secs(3));
    targets = bench_gemm, bench_gemv, bench_dot_rmsnorm_add, bench_quant
}
criterion_main!(kernels);
