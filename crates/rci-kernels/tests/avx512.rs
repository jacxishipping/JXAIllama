//! M3 Slice 2 (AVX-512 variant): AVX-512 GEMM differential tests.
//!
//! `gemm_avx512` is checked against the scalar reference
//! (the correctness oracle) on random inputs, a
//! hand-computed fixture, non-multiple-of-16 tails, empty
//! inputs, and the exact shapes the model uses (hidden
//! 2048, FF 5632, vocab 32000). Full square model shapes
//! would be cubic in work, so the model dimensions appear
//! as one side of a rectangular GEMM (as in the AVX2 GEMV
//! model-shape tests) — the 16-wide tail and the model
//! widths are both exercised.
//!
//! Tolerance (from the M3 plan): F32 gemm — max abs diff
//! ≤ 1e-4 relative to the scalar result's magnitude
//! (accumulation reordering only). The helper below encodes
//! that as `|actual - expected| <= 1e-4 * max(1.0,
//! |expected|)`; the `1.0` floor keeps near-zero results
//! meaningful.
//!
//! Dispatch/selection tests are the coordinator's job (the
//! registry wiring for `gemm-avx512` lands after the NEON
//! worker); the one dispatch-adjacent test here checks that
//! `gemm_avx512` matches the currently dispatched GEMM
//! (AVX2 on this machine) within tolerance.

// The whole file is x86-64-only (every test is cfg-gated
// there), so the imports and helpers are gated too —
// otherwise AArch64 clippy reports them as unused.
#[cfg(target_arch = "x86_64")]
use rci_kernels::{FeatureSet, GemmCall, GemmDims, Registry, gemm};

#[cfg(target_arch = "x86_64")]
use rci_kernels::gemm_avx512;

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

#[test]
#[cfg(target_arch = "x86_64")]
fn gemm_avx512_matches_scalar() {
    // Hand-computed fixture (same as the scalar / AVX2 tests).
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c = [0.0; 4];
    gemm_avx512(GemmDims { m: 2, n: 2, k: 3 }, &a, &b, &mut c, 1.0, 0.0).unwrap();
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    // alpha/beta.
    let mut c2 = [1.0; 4];
    gemm_avx512(GemmDims { m: 2, n: 2, k: 3 }, &a, &b, &mut c2, 2.0, 1.0).unwrap();
    assert_eq!(c2, [117.0, 129.0, 279.0, 309.0]);
    // Random shapes with tails in m, n and k; n straddles
    // the 16-wide lane boundary (15/16/17/31/32/33).
    for (m, n, k) in [
        (1, 1, 1),
        (2, 7, 3),
        (3, 8, 5),
        (5, 15, 9),
        (7, 16, 7),
        (9, 17, 11),
        (16, 16, 16),
        (17, 33, 19),
        (13, 31, 23),
        (32, 32, 32),
    ] {
        let a = rand_vec(m * k, 0xA + (m * k) as u64);
        let b = rand_vec(k * n, 0xB + (k * n) as u64);
        let mut c = rand_vec(m * n, 0xC + (m * n) as u64);
        let mut expected = c.clone();
        gemm_avx512(GemmDims { m, n, k }, &a, &b, &mut c, 1.5, 0.25).unwrap();
        gemm(GemmDims { m, n, k }, &a, &b, &mut expected, 1.5, 0.25).unwrap();
        assert_close_slice(&c, &expected);
    }
    // Zero sizes: beta applies to existing C, like scalar.
    let mut c0: [f32; 0] = [];
    gemm_avx512(
        GemmDims { m: 0, n: 2, k: 3 },
        &[],
        &[1.0; 6],
        &mut c0,
        1.0,
        0.0,
    )
    .unwrap();
    let mut c2 = [2.0, 3.0];
    gemm_avx512(GemmDims { m: 1, n: 2, k: 0 }, &[], &[], &mut c2, 1.0, 2.0).unwrap();
    assert_eq!(c2, [4.0, 6.0]);
    // Length errors match the scalar kernel.
    let mut c3 = [0.0; 4];
    assert!(
        gemm_avx512(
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
fn gemm_avx512_model_shapes() {
    // Model dimensions 2048 (hidden), 5632 (FF) and 32000
    // (vocab) as one side of a rectangular GEMM.
    for (m, n, k) in [
        (16, 2048, 64),
        (2048, 16, 64),
        (16, 5632, 64),
        (64, 2048, 128),
        (8, 32000, 64),
        (32000, 8, 16),
    ] {
        let a = rand_vec(m * k, 0xA + (m * k) as u64);
        let b = rand_vec(k * n, 0xB + (k * n) as u64);
        let mut c = vec![0.0; m * n];
        let mut expected = vec![0.0; m * n];
        gemm_avx512(GemmDims { m, n, k }, &a, &b, &mut c, 1.0, 0.0).unwrap();
        gemm(GemmDims { m, n, k }, &a, &b, &mut expected, 1.0, 0.0).unwrap();
        assert_close_slice(&c, &expected);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemm_avx512_matches_dispatched_avx2_gemm() {
    // On this machine avx512f/bw/vl are usable (M3 Slice 1
    // baseline), and the registry currently dispatches GEMM
    // to AVX2 (the gemm-avx512 descriptor is not yet
    // flipped — that is the coordinator's job). The AVX-512
    // result must match the dispatched AVX2 result within
    // tolerance; if the coordinator later flips the
    // descriptor, the dispatched result becomes AVX-512
    // itself and this test still holds (bitwise equal).
    let features = FeatureSet::detect();
    assert!(features.has("avx512f"), "expected avx512f usable");
    assert!(features.has("avx512bw"), "expected avx512bw usable");
    assert!(features.has("avx512vl"), "expected avx512vl usable");
    let registry = Registry::default_registry();
    for (m, n, k) in [(3, 5, 17), (5, 37, 19), (17, 33, 11)] {
        let a = rand_vec(m * k, 0xA + (m * k) as u64);
        let b = rand_vec(k * n, 0xB + (k * n) as u64);
        let mut c_avx512 = vec![0.0; m * n];
        let mut c_dispatched = vec![0.0; m * n];
        gemm_avx512(GemmDims { m, n, k }, &a, &b, &mut c_avx512, 1.0, 0.0).unwrap();
        registry
            .gemm(
                GemmCall {
                    dims: GemmDims { m, n, k },
                    a: &a,
                    b: &b,
                    c: &mut c_dispatched,
                    alpha: 1.0,
                    beta: 0.0,
                },
                &features,
            )
            .unwrap();
        assert_close_slice(&c_avx512, &c_dispatched);
    }
}
