//! M3 Slice 4: NEON differential and dispatch tests.
//!
//! Every NEON kernel is checked against its scalar reference
//! (the correctness oracle) on random inputs, hand-computed
//! fixtures, non-multiple-of-4 tails, empty inputs, and the
//! exact shapes the model uses (hidden 2048, FF 5632, vocab
//! 32000, head dim 64).
//!
//! These tests compile on all targets but RUN only where
//! AArch64 runs: on an x86-64 host they are compile-checked
//! via `cargo check --target aarch64-unknown-linux-gnu`
//! and must not be claimed as run there. The one test that
//! does run on x86-64 is
//! `neon_candidates_not_selectable_on_x86_64`, which proves
//! the NEON candidates can never be selected off AArch64.
//!
//! Tolerances (per kernel, from the M3 plan): F32
//! dot/gemv/gemm/rmsnorm — max abs diff ≤ 1e-4 relative to
//! the scalar result's magnitude (accumulation reordering
//! only). The helpers below encode that as
//! `|actual - expected| <= 1e-4 * max(1.0, |expected|)`;
//! the `1.0` floor keeps near-zero results meaningful.

use rci_kernels::{FeatureSet, GemmCall, GemmDims, KernelBackend, KernelOp, Registry};

#[cfg(target_arch = "aarch64")]
use rci_kernels::{
    GemvCall, dot, dot_neon, gemm, gemm_neon, gemv, gemv_neon, rmsnorm, rmsnorm_neon,
};

/// Deterministic pseudo-random values in [-1, 1); no new
/// dev-dependency, same sequence on every run. Only used by
/// the AArch64 differential tests.
#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
fn assert_close(actual: f32, expected: f32) {
    let allowed = 1e-4 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= allowed,
        "actual {actual} vs scalar {expected}: diff {} exceeds allowed {allowed}",
        (actual - expected).abs()
    );
}

#[cfg(target_arch = "aarch64")]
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
#[cfg(target_arch = "aarch64")]
fn dot_neon_matches_scalar_random_and_tails() {
    // Hand-computed fixture.
    assert_eq!(dot_neon(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(), 32.0);
    // Lengths around the 4-wide lane boundary, random data.
    for len in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65, 100] {
        let a = rand_vec(len, 0xD07 + len as u64);
        let b = rand_vec(len, 0xB00 + len as u64);
        let expected = dot(&a, &b).unwrap();
        assert_close(dot_neon(&a, &b).unwrap(), expected);
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn dot_neon_empty_and_mismatch() {
    assert_eq!(dot_neon(&[], &[]).unwrap(), 0.0);
    assert!(dot_neon(&[1.0], &[1.0, 2.0]).is_err());
    assert!(dot_neon(&[1.0, 2.0], &[1.0]).is_err());
}

#[test]
#[cfg(target_arch = "aarch64")]
fn dot_neon_model_shapes() {
    // Model shapes: hidden 2048, FF 5632, vocab 32000, head dim 64.
    for len in [2048, 5632, 32000, 64] {
        let a = rand_vec(len, 0xD07 + len as u64);
        let b = rand_vec(len, 0xB00 + len as u64);
        let expected = dot(&a, &b).unwrap();
        assert_close(dot_neon(&a, &b).unwrap(), expected);
    }
}

// ------------------------------------------------------------- rmsnorm

#[test]
#[cfg(target_arch = "aarch64")]
fn rmsnorm_neon_matches_scalar() {
    // Hand-computed fixture (from the scalar tests).
    let mut out = [0.0; 4];
    rmsnorm_neon(&[1.0, 2.0, 3.0, 4.0], None, 1e-6, &mut out).unwrap();
    assert_close_slice(&out, &[0.36514835, 0.7302967, 1.095445, 1.4605934]);
    // With weights.
    let mut out = [0.0; 4];
    let mut expected = [0.0; 4];
    rmsnorm_neon(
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
    for len in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 100] {
        let x = rand_vec(len, 0x11A + len as u64);
        let w = rand_vec(len, 0x1E15 + len as u64);
        let mut out = vec![0.0; len];
        let mut expected = vec![0.0; len];
        rmsnorm_neon(&x, None, 1e-5, &mut out).unwrap();
        rmsnorm(&x, None, 1e-5, &mut expected).unwrap();
        assert_close_slice(&out, &expected);
        rmsnorm_neon(&x, Some(&w), 1e-5, &mut out).unwrap();
        rmsnorm(&x, Some(&w), 1e-5, &mut expected).unwrap();
        assert_close_slice(&out, &expected);
    }
    // All zeros, and empty input.
    let mut out = [9.0; 3];
    rmsnorm_neon(&[0.0, 0.0, 0.0], None, 1e-6, &mut out).unwrap();
    assert_eq!(out, [0.0; 3]);
    let mut empty: [f32; 0] = [];
    rmsnorm_neon(&[], None, 1e-6, &mut empty).unwrap();
    // Length errors match the scalar kernel.
    let mut out2 = [0.0; 2];
    assert!(rmsnorm_neon(&[1.0], Some(&[1.0, 2.0]), 1e-6, &mut out2).is_err());
    assert!(rmsnorm_neon(&[1.0, 2.0, 3.0], None, 1e-6, &mut out2).is_err());
}

#[test]
#[cfg(target_arch = "aarch64")]
fn rmsnorm_neon_model_shapes() {
    for len in [2048, 5632, 64] {
        let x = rand_vec(len, 0x11A + len as u64);
        let w = rand_vec(len, 0x1E15 + len as u64);
        let mut out = vec![0.0; len];
        let mut expected = vec![0.0; len];
        rmsnorm_neon(&x, Some(&w), 1e-5, &mut out).unwrap();
        rmsnorm(&x, Some(&w), 1e-5, &mut expected).unwrap();
        assert_close_slice(&out, &expected);
    }
}

// ---------------------------------------------------------------- gemv

#[test]
#[cfg(target_arch = "aarch64")]
fn gemv_neon_matches_scalar() {
    // Hand-computed fixture.
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut y = [0.0; 2];
    gemv_neon(2, 3, &a, &[1.0, 0.0, -1.0], &mut y, 1.0, 0.0).unwrap();
    assert_eq!(y, [-2.0, -2.0]);
    // Random shapes with tails in both dimensions, alpha/beta.
    for (m, n) in [
        (1, 1),
        (2, 3),
        (3, 4),
        (5, 5),
        (7, 7),
        (8, 8),
        (9, 9),
        (13, 31),
    ] {
        let a = rand_vec(m * n, 0x9E11 + (m * n) as u64);
        let x = rand_vec(n, 0x77 + n as u64);
        let mut y = rand_vec(m, 0x55 + m as u64);
        let mut expected = y.clone();
        gemv_neon(m, n, &a, &x, &mut y, 2.0, 0.5).unwrap();
        gemv(m, n, &a, &x, &mut expected, 2.0, 0.5).unwrap();
        assert_close_slice(&y, &expected);
    }
    // Zero sizes: beta applies to existing y, like scalar.
    let mut y: [f32; 0] = [];
    gemv_neon(0, 3, &[], &[1.0; 3], &mut y, 1.0, 0.0).unwrap();
    let mut y1 = [4.0];
    gemv_neon(1, 0, &[], &[], &mut y1, 1.0, 2.0).unwrap();
    assert_eq!(y1, [8.0]);
    // Length errors match the scalar kernel.
    let mut y2 = [0.0; 2];
    assert!(gemv_neon(2, 3, &[1.0; 5], &[1.0; 3], &mut y2, 1.0, 0.0).is_err());
}

#[test]
#[cfg(target_arch = "aarch64")]
fn gemv_neon_model_shapes() {
    // Model shapes: rows 2048/5632/32000, cols 2048/5632/64.
    for (m, n) in [(2048, 2048), (5632, 2048), (32000, 64), (64, 5632)] {
        let a = rand_vec(m * n, 0x9E11 + (m * n) as u64);
        let x = rand_vec(n, 0x77 + n as u64);
        let mut y = vec![0.0; m];
        let mut expected = vec![0.0; m];
        gemv_neon(m, n, &a, &x, &mut y, 1.0, 0.0).unwrap();
        gemv(m, n, &a, &x, &mut expected, 1.0, 0.0).unwrap();
        assert_close_slice(&y, &expected);
    }
}

// ---------------------------------------------------------------- gemm

#[test]
#[cfg(target_arch = "aarch64")]
fn gemm_neon_matches_scalar() {
    // Hand-computed fixture.
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c = [0.0; 4];
    gemm_neon(GemmDims { m: 2, n: 2, k: 3 }, &a, &b, &mut c, 1.0, 0.0).unwrap();
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    // alpha/beta.
    let mut c2 = [1.0; 4];
    gemm_neon(GemmDims { m: 2, n: 2, k: 3 }, &a, &b, &mut c2, 2.0, 1.0).unwrap();
    assert_eq!(c2, [117.0, 129.0, 279.0, 309.0]);
    // Random shapes with tails in m, n and k.
    for (m, n, k) in [
        (1, 1, 1),
        (2, 3, 3),
        (3, 4, 5),
        (5, 5, 9),
        (7, 7, 7),
        (9, 9, 11),
        (16, 16, 16),
        (13, 31, 23),
    ] {
        let a = rand_vec(m * k, 0xA + (m * k) as u64);
        let b = rand_vec(k * n, 0xB + (k * n) as u64);
        let mut c = rand_vec(m * n, 0xC + (m * n) as u64);
        let mut expected = c.clone();
        gemm_neon(GemmDims { m, n, k }, &a, &b, &mut c, 1.5, 0.25).unwrap();
        gemm(GemmDims { m, n, k }, &a, &b, &mut expected, 1.5, 0.25).unwrap();
        assert_close_slice(&c, &expected);
    }
    // Zero sizes: beta applies to existing C, like scalar.
    let mut c0: [f32; 0] = [];
    gemm_neon(
        GemmDims { m: 0, n: 2, k: 3 },
        &[],
        &[1.0; 6],
        &mut c0,
        1.0,
        0.0,
    )
    .unwrap();
    let mut c2 = [2.0, 3.0];
    gemm_neon(GemmDims { m: 1, n: 2, k: 0 }, &[], &[], &mut c2, 1.0, 2.0).unwrap();
    assert_eq!(c2, [4.0, 6.0]);
    // Length errors match the scalar kernel.
    let mut c3 = [0.0; 4];
    assert!(
        gemm_neon(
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
#[cfg(target_arch = "aarch64")]
fn gemm_neon_model_shapes() {
    // Square model-ish tiles plus a rectangular tail case.
    for (m, n, k) in [(64, 64, 64), (128, 96, 112), (37, 41, 23)] {
        let a = rand_vec(m * k, 0xA + (m * k) as u64);
        let b = rand_vec(k * n, 0xB + (k * n) as u64);
        let mut c = vec![0.0; m * n];
        let mut expected = vec![0.0; m * n];
        gemm_neon(GemmDims { m, n, k }, &a, &b, &mut c, 1.0, 0.0).unwrap();
        gemm(GemmDims { m, n, k }, &a, &b, &mut expected, 1.0, 0.0).unwrap();
        assert_close_slice(&c, &expected);
    }
}

// ------------------------------------------------------------ dispatch

#[test]
#[cfg(target_arch = "aarch64")]
fn dispatch_selects_neon_on_aarch64() {
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    assert!(features.has("neon"), "expected neon usable on AArch64");
    for op in [
        KernelOp::Dot,
        KernelOp::Gemv,
        KernelOp::Gemm,
        KernelOp::RmsNorm,
        KernelOp::QuantDot,
        KernelOp::QuantGemm,
    ] {
        let selected = registry.select_or_scalar(op, &features);
        assert_eq!(selected.backend, KernelBackend::Neon, "op {op:?}");
        assert!(selected.available);
    }
    // Record the selection report (visible with --nocapture).
    eprintln!("{}", registry.report(&features).to_text());
    let text = registry.report(&features).to_text();
    assert!(text.contains("dot: dot-neon (Neon)"));
    assert!(text.contains("gemv: gemv-neon (Neon)"));
    assert!(text.contains("gemm: gemm-neon (Neon)"));
    assert!(text.contains("rmsnorm: rmsnorm-neon (Neon)"));
    // The AVX-512 descriptor is still not implemented.
    assert!(text.contains("gemm-avx512"));
}

#[test]
#[cfg(target_arch = "aarch64")]
fn dispatch_neon_equals_direct_neon() {
    // Dispatched results must equal the direct NEON calls
    // (same code path, so bitwise equal).
    let registry = Registry::default_registry();
    let features = FeatureSet::detect();
    let a = rand_vec(100, 0xD07);
    let b = rand_vec(100, 0xB00);
    assert_eq!(
        registry.dot(&a, &b, &features).unwrap(),
        dot_neon(&a, &b).unwrap()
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
    gemm_neon(GemmDims { m: 3, n: 5, k: 17 }, &ma, &mb, &mut c2, 1.0, 0.0).unwrap();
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
    gemv_neon(4, 19, &ga, &gx, &mut y2, 1.0, 0.0).unwrap();
    assert_eq!(y1, y2);
    let x = rand_vec(37, 0x11A);
    let mut o1 = vec![0.0; 37];
    let mut o2 = vec![0.0; 37];
    registry
        .rmsnorm(&x, None, 1e-5, &mut o1, &features)
        .unwrap();
    rmsnorm_neon(&x, None, 1e-5, &mut o2).unwrap();
    assert_eq!(o1, o2);
}

#[test]
#[cfg(not(target_arch = "aarch64"))]
fn neon_candidates_not_selectable_off_aarch64() {
    // The NEON candidates are not in this build, so even a
    // feature set that claims `neon` must select scalar —
    // and the report must say the implementation is not in
    // this build. This runs on x86-64 (and any other
    // non-AArch64 target); it is the mirror of the
    // AArch64-only dispatch tests above.
    let registry = Registry::default_registry();
    let neon_only = FeatureSet::new(&["neon"]);
    for op in [
        KernelOp::Dot,
        KernelOp::Gemv,
        KernelOp::Gemm,
        KernelOp::RmsNorm,
        KernelOp::QuantDot,
        KernelOp::QuantGemm,
    ] {
        let selected = registry.select_or_scalar(op, &neon_only);
        assert_eq!(selected.backend, KernelBackend::Scalar, "op {op:?}");
    }
    for name in [
        "dot-neon",
        "gemv-neon",
        "gemm-neon",
        "rmsnorm-neon",
        "qdot-neon",
        "qgemm-neon",
    ] {
        let candidate = registry
            .candidates_for(match name {
                "dot-neon" => KernelOp::Dot,
                "gemv-neon" => KernelOp::Gemv,
                "gemm-neon" => KernelOp::Gemm,
                "qdot-neon" => KernelOp::QuantDot,
                "qgemm-neon" => KernelOp::QuantGemm,
                _ => KernelOp::RmsNorm,
            })
            .into_iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("candidate {name} missing from the registry"));
        assert!(!candidate.available, "candidate {name}");
        assert_eq!(
            candidate.ineligibility(&neon_only).as_deref(),
            Some("implementation not in this build")
        );
    }
    // Dispatched results with `neon` claimed still equal the
    // scalar results.
    assert_eq!(
        registry
            .dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &neon_only)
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
            &neon_only,
        )
        .unwrap();
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
}
