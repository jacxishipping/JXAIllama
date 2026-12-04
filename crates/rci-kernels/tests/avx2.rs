//! M3 Slice 2: AVX2 differential and dispatch tests.
//!
//! Every AVX2 kernel is checked against its scalar reference
//! (the correctness oracle) on random inputs, hand-computed
//! fixtures, non-multiple-of-8 tails, empty inputs, and the
//! exact shapes the model uses (hidden 2048, FF 5632, vocab
//! 32000, head dim 64).
//!
//! Tolerances (per kernel, from the M3 plan): F32
//! dot/gemv/gemm/rmsnorm — max abs diff ≤ 1e-4 relative to
//! the scalar result's magnitude (accumulation reordering
//! only). The helpers below encode that as
//! `|actual - expected| <= 1e-4 * max(1.0, |expected|)`;
//! the `1.0` floor keeps near-zero results meaningful.

// Only the dispatch fallback test runs off x86-64, and it
// uses the registry methods plus GemmCall — the free
// functions and helpers below are x86-64-only, so they are
// gated the same way as the tests that use them (otherwise
// AArch64 clippy reports them as unused).
use rci_kernels::{FeatureSet, GemmCall, GemmDims, KernelBackend, KernelOp, Registry};

#[cfg(target_arch = "x86_64")]
use rci_kernels::{GemvCall, dot, gemm, gemv, rmsnorm};

#[cfg(target_arch = "x86_64")]
use rci_kernels::{dot_avx2, gemm_avx2, gemv_avx2, rmsnorm_avx2};

/// Deterministic pseudo-random values in [-1, 1); no new
/// dev-dependency, same sequence on every run.
#[cfg(target_arch = "x86_64")]
fn rand_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (state >> 33) as u32;
            (bits as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Tolerance: 1e-4 relative to the scalar result's
/// magnitude, floored at 1.0 (see the module docs).
#[cfg(target_arch = "x86_64")]
fn assert_close(actual: f32, expected: f32) {
    let allowed = 1e-4 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= allowed,
        "actual {actual} vs scalar {expected}: diff {} exceeds allowed {allowed}",
        (actual - expected).abs()
    );
}

#[cfg(target_arch = "x86_64")]
fn assert_close_slice(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let allowed = 1e-4 * e.abs().max(1.0);
        assert!(
            (a - e).abs() <= allowed,
            "index {i}: actual {a} vs scalar {e}: diff {} exceeds allowed {allowed}",
            (a - e).abs()
        );
    }
}

// ---------------------------------------------------------------- dot

#[test]
#[cfg(target_arch = "x86_64")]
fn dot_avx2_matches_scalar_random_and_tails() {
    // Hand-computed fixture.
    assert_eq!(dot_avx2(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(), 32.0);
    // Lengths around the 8-wide lane boundary, random data.
    for len in [1, 2, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 63, 65, 100] {
        let a = rand_vec(len, 0xD07 + len as u64);
        let b = rand_vec(len, 0xB00 + len as u64);
        let expected = dot(&a, &b).unwrap();
        assert_close(dot_avx2(&a, &b).unwrap(), expected);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn dot_avx2_empty_and_mismatch() {
    assert_eq!(dot_avx2(&[], &[]).unwrap(), 0.0);
    assert!(dot_avx2(&[1.0], &[1.0, 2.0]).is_err());
    assert!(dot_avx2(&[1.0, 2.0], &[1.0]).is_err());
}

#[test]
#[cfg(target_arch = "x86_64")]
fn dot_avx2_model_shapes() {
    // Model shapes: hidden 2048, FF 5632, vocab 32000, head dim 64.
    for len in [2048, 5632, 32000, 64] {
        let a = rand_vec(len, 0xD07 + len as u64);
        let b = rand_vec(len, 0xB00 + len as u64);
        let expected = dot(&a, &b).unwrap();
        assert_close(dot_avx2(&a, &b).unwrap(), expected);
    }
}

// ------------------------------------------------------------- rmsnorm

#[test]
#[cfg(target_arch = "x86_64")]
fn rmsnorm_avx2_matches_scalar() {
    // Hand-computed fixture (from the scalar tests).
    let mut out = [0.0; 4];
    rmsnorm_avx2(&[1.0, 2.0, 3.0, 4.0], None, 1e-6, &mut out).unwrap();
    assert_close_slice(&out, &[0.36514835, 0.7302967, 1.095445, 1.4605934]);
    // With weights.
    let mut out = [0.0; 4];
    let mut expected = [0.0; 4];
    rmsnorm_avx2(
        &[1.0, 2.0, 3.0, 4.0],
        Some(&[0.5, 1.0, 1.5, 2.0]),
        1e-6,
        &mut out,
    )
    .unwrap();
    rmsnorm(
        &[1.0, 2.0, 3.0, 4.0],
        Some(&[0.5, 1.0, 1.5, 2.0]),
        1e-6,
        &mut expected,
    )
    .unwrap();
    assert_close_slice(&out, &expected);
    // Tails, random data, with and without weights.
    for len in [1, 2, 7, 8, 9, 15, 16, 17, 31, 33, 100] {
        let x = rand_vec(len, 0x11A + len as u64);
        let w = rand_vec(len, 0x1E15 + len as u64);
        let mut out = vec![0.0; len];
        let mut expected = vec![0.0; len];
        rmsnorm_avx2(&x, None, 1e-5, &mut out).unwrap();
        rmsnorm(&x, None, 1e-5, &mut expected).unwrap();
        assert_close_slice(&out, &expected);
        rmsnorm_avx2(&x, Some(&w), 1e-5, &mut out).unwrap();
        rmsnorm(&x, Some(&w), 1e-5, &mut expected).unwrap();
        assert_close_slice(&out, &expected);
    }
    // All zeros, and empty input.
    let mut out = [9.0; 3];
    rmsnorm_avx2(&[0.0, 0.0, 0.0], None, 1e-6, &mut out).unwrap();
    assert_eq!(out, [0.0; 3]);
    let mut empty: [f32; 0] = [];
    rmsnorm_avx2(&[], None, 1e-6, &mut empty).unwrap();
    // Length errors match the scalar kernel.
    let mut out2 = [0.0; 2];
    assert!(rmsnorm_avx2(&[1.0], Some(&[1.0, 2.0]), 1e-6, &mut out2).is_err());
    assert!(rmsnorm_avx2(&[1.0, 2.0, 3.0], None, 1e-6, &mut out2).is_err());
}

#[test]
#[cfg(target_arch = "x86_64")]
fn rmsnorm_avx2_model_shapes() {
    for len in [2048, 5632, 64] {
        let x = rand_vec(len, 0x11A + len as u64);
        let w = rand_vec(len, 0x1E15 + len as u64);
        let mut out = vec![0.0; len];
        let mut expected = vec![0.0; len];
        rmsnorm_avx2(&x, Some(&w), 1e-5, &mut out).unwrap();
        rmsnorm(&x, Some(&w), 1e-5, &mut expected).unwrap();
        assert_close_slice(&out, &expected);
    }
}

// ---------------------------------------------------------------- gemv

#[test]
#[cfg(target_arch = "x86_64")]
fn gemv_avx2_matches_scalar() {
    // Hand-computed fixture.
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut y = [0.0; 2];
    gemv_avx2(2, 3, &a, &[1.0, 0.0, -1.0], &mut y, 1.0, 0.0).unwrap();
    assert_eq!(y, [-2.0, -2.0]);
    // Random shapes with tails in both dimensions, alpha/beta.
    for (m, n) in [
        (1, 1),
        (2, 7),
        (3, 8),
        (5, 9),
        (7, 15),
        (8, 16),
        (9, 17),
        (13, 31),
    ] {
        let a = rand_vec(m * n, 0x9E11 + (m * n) as u64);
        let x = rand_vec(n, 0x77 + n as u64);
        let mut y = rand_vec(m, 0x55 + m as u64);
        let mut expected = y.clone();
        gemv_avx2(m, n, &a, &x, &mut y, 2.0, 0.5).unwrap();
        gemv(m, n, &a, &x, &mut expected, 2.0, 0.5).unwrap();
        assert_close_slice(&y, &expected);
    }
    // Zero sizes: beta applies to existing y, like scalar.
    let mut y: [f32; 0] = [];
    gemv_avx2(0, 3, &[], &[1.0; 3], &mut y, 1.0, 0.0).unwrap();
    let mut y1 = [4.0];
    gemv_avx2(1, 0, &[], &[], &mut y1, 1.0, 2.0).unwrap();
    assert_eq!(y1, [8.0]);
    // Length errors match the scalar kernel.
    let mut y2 = [0.0; 2];
    assert!(gemv_avx2(2, 3, &[1.0; 5], &[1.0; 3], &mut y2, 1.0, 0.0).is_err());
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemv_avx2_model_shapes() {
    // Model shapes: rows 2048/5632/32000, cols 2048/5632/64.
    for (m, n) in [(2048, 2048), (5632, 2048), (32000, 64), (64, 5632)] {
        let a = rand_vec(m * n, 0x9E11 + (m * n) as u64);
        let x = rand_vec(n, 0x77 + n as u64);
        let mut y = vec![0.0; m];
        let mut expected = vec![0.0; m];
        gemv_avx2(m, n, &a, &x, &mut y, 1.0, 0.0).unwrap();
        gemv(m, n, &a, &x, &mut expected, 1.0, 0.0).unwrap();
        assert_close_slice(&y, &expected);
    }
}

// ---------------------------------------------------------------- gemm

#[test]
#[cfg(target_arch = "x86_64")]
fn gemm_avx2_matches_scalar() {
    // Hand-computed fixture.
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c = [0.0; 4];
    gemm_avx2(GemmDims { m: 2, n: 2, k: 3 }, &a, &b, &mut c, 1.0, 0.0).unwrap();
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    // alpha/beta.
    let mut c2 = [1.0; 4];
    gemm_avx2(GemmDims { m: 2, n: 2, k: 3 }, &a, &b, &mut c2, 2.0, 1.0).unwrap();
    assert_eq!(c2, [117.0, 129.0, 279.0, 309.0]);
    // Random shapes with tails in m, n and k.
    for (m, n, k) in [
        (1, 1, 1),
        (2, 7, 3),
        (3, 8, 5),
        (5, 9, 9),
        (7, 15, 7),
        (9, 17, 11),
        (16, 16, 16),
        (13, 31, 23),
    ] {
        let a = rand_vec(m * k, 0xA + (m * k) as u64);
        let b = rand_vec(k * n, 0xB + (k * n) as u64);
        let mut c = rand_vec(m * n, 0xC + (m * n) as u64);
        let mut expected = c.clone();
        gemm_avx2(GemmDims { m, n, k }, &a, &b, &mut c, 1.5, 0.25).unwrap();
        gemm(GemmDims { m, n, k }, &a, &b, &mut expected, 1.5, 0.25).unwrap();
        assert_close_slice(&c, &expected);
    }
    // Zero sizes: beta applies to existing C, like scalar.
    let mut c0: [f32; 0] = [];
    gemm_avx2(
        GemmDims { m: 0, n: 2, k: 3 },
        &[],
        &[1.0; 6],
        &mut c0,
        1.0,
        0.0,
    )
    .unwrap();
    let mut c2 = [2.0, 3.0];
    gemm_avx2(GemmDims { m: 1, n: 2, k: 0 }, &[], &[], &mut c2, 1.0, 2.0).unwrap();
    assert_eq!(c2, [4.0, 6.0]);
    // Length errors match the scalar kernel.
    let mut c3 = [0.0; 4];
    assert!(
        gemm_avx2(
            GemmDims { m: 2, n: 2, k: 3 },
            &a[..5],
            &b,
            &mut c3,
            1.0,
            0.0
        )
        .is_err()
    );
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemm_avx2_model_shapes() {
    // Square model-ish tiles plus a rectangular tail case.
    for (m, n, k) in [(64, 64, 64), (128, 96, 112), (37, 41, 23)] {
        let a = rand_vec(m * k, 0xA + (m * k) as u64);
        let b = rand_vec(k * n, 0xB + (k * n) as u64);
        let mut c = vec![0.0; m * n];
        let mut expected = vec![0.0; m * n];
        gemm_avx2(GemmDims { m, n, k }, &a, &b, &mut c, 1.0, 0.0).unwrap();
        gemm(GemmDims { m, n, k }, &a, &b, &mut expected, 1.0, 0.0).unwrap();
        assert_close_slice(&c, &expected);
    }
}

// ------------------------------------------------------------ dispatch

#[test]
#[cfg(target_arch = "x86_64")]
fn dispatch_selects_avx2_on_this_machine() {
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    assert!(features.has("avx2"), "expected avx2 usable on this machine");
    assert!(features.has("fma"), "expected fma usable on this machine");
    for op in [KernelOp::Dot, KernelOp::Gemv, KernelOp::RmsNorm] {
        let selected = registry.select_or_scalar(op, &features);
        assert_eq!(selected.backend, KernelBackend::Avx2, "op {op:?}");
        assert!(selected.available);
    }
    // M4: the quantized dot selects AVX2 (Q8_0 kernel).
    let qdot = registry.select_or_scalar(KernelOp::QuantDot, &features);
    assert_eq!(qdot.backend, KernelBackend::Avx2, "op QuantDot");
    assert!(qdot.available);
    // M5 Slice 3: the quantized GEMM selects AVX-512 (the
    // tiled kernel, priority 11, above qgemm-avx2's 10).
    let qgemm = registry.select_or_scalar(KernelOp::QuantGemm, &features);
    assert_eq!(qgemm.backend, KernelBackend::Avx512, "op QuantGemm");
    assert!(qgemm.available);
    // GEMM selects AVX-512 on this machine: gemm-avx512 has
    // priority 20, above gemm-avx2's 10 (M3 Slice 5 wiring).
    let gemm = registry.select_or_scalar(KernelOp::Gemm, &features);
    assert_eq!(gemm.backend, KernelBackend::Avx512, "op Gemm");
    assert!(gemm.available);
    // Record the selection report (visible with --nocapture).
    eprintln!("{}", registry.report(&features).to_text());
    let text = registry.report(&features).to_text();
    assert!(text.contains("dot: dot-avx2 (Avx2)"));
    assert!(text.contains("gemv: gemv-avx2 (Avx2)"));
    assert!(text.contains("gemm: gemm-avx512 (Avx512)"));
    assert!(text.contains("rmsnorm: rmsnorm-avx2 (Avx2)"));
}

#[test]
fn dispatch_falls_back_to_scalar_without_features() {
    let registry = Registry::default_registry();
    let empty = FeatureSet::empty();
    for op in KernelOp::ALL {
        let selected = registry.select_or_scalar(op, &empty);
        assert_eq!(selected.backend, KernelBackend::Scalar, "op {op:?}");
    }
    // Dispatched results with no features equal the scalar results.
    assert_eq!(
        registry
            .dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &empty)
            .unwrap(),
        32.0
    );
    let mut c = [0.0; 4];
    registry
        .gemm(
            GemmCall {
                dims: GemmDims { m: 2, n: 2, k: 3 },
                a: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                b: &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                c: &mut c,
                alpha: 1.0,
                beta: 0.0,
            },
            &empty,
        )
        .unwrap();
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    // With avx2 but no fma, dot/gemm/gemv stay scalar —
    // but rmsnorm needs only avx2, so it selects AVX2.
    let partial = FeatureSet::new(&["avx2"]);
    for op in [KernelOp::Dot, KernelOp::Gemv, KernelOp::Gemm] {
        assert_eq!(
            registry.select_or_scalar(op, &partial).backend,
            KernelBackend::Scalar,
            "op {op:?}"
        );
    }
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        registry
            .select_or_scalar(KernelOp::RmsNorm, &partial)
            .backend,
        KernelBackend::Avx2
    );
    // With fma but no avx2, everything stays scalar.
    let fma_only = FeatureSet::new(&["fma"]);
    for op in [
        KernelOp::Dot,
        KernelOp::Gemv,
        KernelOp::Gemm,
        KernelOp::RmsNorm,
    ] {
        assert_eq!(
            registry.select_or_scalar(op, &fma_only).backend,
            KernelBackend::Scalar,
            "op {op:?}"
        );
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn dispatch_avx2_equals_direct_avx2() {
    // Dispatched results must equal the direct AVX2 calls
    // (same code path, so bitwise equal).
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    let a = rand_vec(100, 0xD07);
    let b = rand_vec(100, 0xB00);
    assert_eq!(
        registry.dot(&a, &b, &features).unwrap(),
        dot_avx2(&a, &b).unwrap()
    );
    let ma = rand_vec(3 * 17, 0xA);
    let mb = rand_vec(17 * 5, 0xB);
    let mut c1 = vec![0.0; 15];
    let mut c2 = vec![0.0; 15];
    registry
        .gemm(
            GemmCall {
                dims: GemmDims { m: 3, n: 5, k: 17 },
                a: &ma,
                b: &mb,
                c: &mut c1,
                alpha: 1.0,
                beta: 0.0,
            },
            &features,
        )
        .unwrap();
    gemm_avx2(GemmDims { m: 3, n: 5, k: 17 }, &ma, &mb, &mut c2, 1.0, 0.0).unwrap();
    assert_eq!(c1, c2);
    let ga = rand_vec(4 * 19, 0x9E11);
    let gx = rand_vec(19, 0x77);
    let mut y1 = vec![0.0; 4];
    let mut y2 = vec![0.0; 4];
    registry
        .gemv(
            GemvCall {
                m: 4,
                n: 19,
                a: &ga,
                x: &gx,
                y: &mut y1,
                alpha: 1.0,
                beta: 0.0,
            },
            &features,
        )
        .unwrap();
    gemv_avx2(4, 19, &ga, &gx, &mut y2, 1.0, 0.0).unwrap();
    assert_eq!(y1, y2);
    let x = rand_vec(37, 0x11A);
    let mut o1 = vec![0.0; 37];
    let mut o2 = vec![0.0; 37];
    registry
        .rmsnorm(&x, None, 1e-5, &mut o1, &features)
        .unwrap();
    rmsnorm_avx2(&x, None, 1e-5, &mut o2).unwrap();
    assert_eq!(o1, o2);
}
