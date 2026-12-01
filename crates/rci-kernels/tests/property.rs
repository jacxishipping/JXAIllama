//! Property tests for `rci-kernels`: scalar kernels against an
//! independent reference computed in the test itself, with a
//! different loop order where that is meaningful.

use proptest::prelude::*;
use rci_kernels::{GemmDims, dot, gemm, gemv, rmsnorm};

fn small_f32() -> impl Strategy<Value = f32> {
    (-2.0_f32..2.0_f32).prop_map(|v| {
        // Avoid denormals / extreme values; keep the test about
        // arithmetic, not float edge cases.
        if v.abs() < 1e-3 { 0.0 } else { v }
    })
}

fn vec_f32(len: usize) -> impl Strategy<Value = Vec<f32>> {
    prop::collection::vec(small_f32(), len)
}

proptest! {
    #[test]
    fn dot_matches_iterator_reference(a in vec_f32(8), b in vec_f32(8)) {
        let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let got = dot(&a, &b).unwrap();
        prop_assert!((got - expected).abs() < 1e-4, "got {got}, expected {expected}");
    }

    #[test]
    fn gemm_matches_reference(m in 0..=4_usize, n in 0..=4_usize, k in 0..=4_usize) {
        let a = vec![0.5_f32; m * k];
        let b = vec![0.25_f32; k * n];
        let mut c = vec![0.0_f32; m * n];
        gemm(GemmDims { m, n, k }, &a, &b, &mut c, 1.0, 0.0).unwrap();
        // Reference with j-outer, i-inner loop order.
        for j in 0..n {
            for i in 0..m {
                let mut acc = 0.0_f32;
                for p in 0..k {
                    acc += a[i * k + p] * b[p * n + j];
                }
                prop_assert!((c[i * n + j] - acc).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn gemv_matches_reference(m in 0..=5_usize, n in 0..=5_usize) {
        let a = vec![0.5_f32; m * n];
        let x = vec![2.0_f32; n];
        let mut y = vec![0.0_f32; m];
        gemv(m, n, &a, &x, &mut y, 1.0, 0.0).unwrap();
        for i in 0..m {
            let expected: f32 = (0..n).map(|j| a[i * n + j] * x[j]).sum();
            prop_assert!((y[i] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn rmsnorm_output_has_unit_mean_square(x in vec_f32(6)) {
        if x.iter().all(|v| *v == 0.0) {
            return Ok(());
        }
        let mut out = vec![0.0_f32; x.len()];
        rmsnorm(&x, None, 1e-6, &mut out).unwrap();
        let ms: f32 = out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32;
        // mean(x^2) / (mean(x^2) + eps) is just below 1.
        prop_assert!((ms - 1.0).abs() < 1e-3, "mean square {ms}");
    }
}
