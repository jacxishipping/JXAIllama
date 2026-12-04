use approx::assert_relative_eq;
use rci_kernels::{
    GemmDims, add, dot, gemm, gemm_tensors, gemv, mul, rmsnorm, rmsnorm_rows, scale, sigmoid, silu,
    silu_mul, sum,
};
use rci_tensor::{DType, Tensor, TensorDesc, TensorShape};

fn approx_eq(a: &[f32], b: &[f32], eps: f32) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert_relative_eq!(x, y, epsilon = eps);
    }
}

#[test]
fn dot_fixture() {
    assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(), 32.0);
    assert_eq!(dot(&[], &[]).unwrap(), 0.0);
    assert!(dot(&[1.0], &[1.0, 2.0]).is_err());
    assert_eq!(sum(&[1.0, 2.0, 3.0]), 6.0);
    assert_eq!(sum(&[]), 0.0);
}

#[test]
fn elementwise_fixtures() {
    let mut out = [0.0; 3];
    add(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &mut out).unwrap();
    assert_eq!(out, [5.0, 7.0, 9.0]);
    mul(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &mut out).unwrap();
    assert_eq!(out, [4.0, 10.0, 18.0]);
    scale(&[1.0, 2.0, 3.0], 2.0, &mut out).unwrap();
    assert_eq!(out, [2.0, 4.0, 6.0]);
    assert!(add(&[1.0], &[1.0, 2.0], &mut out).is_err());
    // Empty inputs are a no-op.
    let mut empty: [f32; 0] = [];
    add(&[], &[], &mut empty).unwrap();
}

#[test]
fn sigmoid_and_silu_fixtures() {
    let mut out = [0.0; 3];
    sigmoid(&[0.0, 1.0, -1.0], &mut out).unwrap();
    approx_eq(&out, &[0.5, 0.7310586, 0.26894143], 1e-6);
    silu(&[0.0, 1.0, -1.0], &mut out).unwrap();
    approx_eq(&out, &[0.0, 0.7310586, -0.26894143], 1e-6);
}

#[test]
fn silu_mul_matches_silu_then_mul() {
    // Fused SwiGLU gate (M5 Slice 4): one pass, same result
    // as `silu` followed by `mul`, including in-place use.
    let gate = [0.0_f32, 1.0, -1.0, 2.0, -2.0];
    let up = [1.0_f32, 2.0, 3.0, 0.5, -0.5];
    let mut fused = gate;
    silu_mul(&mut fused, &up).unwrap();
    let mut tmp = [0.0_f32; 5];
    silu(&gate, &mut tmp).unwrap();
    let mut want = [0.0_f32; 5];
    mul(&tmp, &up, &mut want).unwrap();
    approx_eq(&fused, &want, 1e-6);
    // Length mismatches are errors.
    let mut short = [0.0_f32; 4];
    assert!(silu_mul(&mut short, &up).is_err());
    assert!(silu_mul(&mut fused, &up[..4]).is_err());
    // Empty inputs are a no-op.
    let mut empty: [f32; 0] = [];
    silu_mul(&mut empty, &[]).unwrap();
}

#[test]
fn gemm_fixture() {
    // A 2x3, B 3x2, hand-computed in the Day 4 report.
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c = [0.0; 4];
    gemm(GemmDims { m: 2, n: 2, k: 3 }, &a, &b, &mut c, 1.0, 0.0).unwrap();
    assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    // alpha/beta: C = 2*A*B + 1*C with C starting at ones.
    let mut c2 = [1.0; 4];
    gemm(GemmDims { m: 2, n: 2, k: 3 }, &a, &b, &mut c2, 2.0, 1.0).unwrap();
    assert_eq!(c2, [117.0, 129.0, 279.0, 309.0]);
    assert!(gemm(GemmDims { m: 2, n: 2, k: 3 }, &a[..5], &b, &mut c, 1.0, 0.0).is_err());
}

#[test]
fn gemv_fixture() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut y = [0.0; 2];
    gemv(2, 3, &a, &[1.0, 0.0, -1.0], &mut y, 1.0, 0.0).unwrap();
    assert_eq!(y, [-2.0, -2.0]);
}

#[test]
fn gemm_zero_sizes_are_noops() {
    let mut c: [f32; 0] = [];
    gemm(
        GemmDims { m: 0, n: 2, k: 3 },
        &[],
        &[1.0; 6],
        &mut c,
        1.0,
        0.0,
    )
    .unwrap();
    gemm(
        GemmDims { m: 2, n: 0, k: 3 },
        &[1.0; 6],
        &[],
        &mut c,
        1.0,
        0.0,
    )
    .unwrap();
    // k = 0: no products, beta applies to existing C.
    let mut c2 = [2.0, 3.0];
    gemm(GemmDims { m: 1, n: 2, k: 0 }, &[], &[], &mut c2, 1.0, 2.0).unwrap();
    assert_eq!(c2, [4.0, 6.0]);
    let mut y: [f32; 0] = [];
    gemv(0, 3, &[], &[1.0; 3], &mut y, 1.0, 0.0).unwrap();
}

#[test]
fn rmsnorm_fixtures() {
    let mut out = [0.0; 4];
    rmsnorm(&[1.0, 2.0, 3.0, 4.0], None, 1e-6, &mut out).unwrap();
    approx_eq(&out, &[0.36514835, 0.7302967, 1.095445, 1.4605934], 1e-5);
    rmsnorm(
        &[1.0, 2.0, 3.0, 4.0],
        Some(&[0.5, 1.0, 1.5, 2.0]),
        1e-6,
        &mut out,
    )
    .unwrap();
    approx_eq(&out, &[0.18257418, 0.7302967, 1.6431676, 2.9211868], 1e-5);
    let mut out0 = [9.0; 3];
    rmsnorm(&[0.0, 0.0, 0.0], None, 1e-6, &mut out0).unwrap();
    assert_eq!(out0, [0.0; 3]);
    let mut out2 = [0.0; 2];
    rmsnorm(&[-3.0, 4.0], None, 1e-6, &mut out2).unwrap();
    approx_eq(&out2, &[-0.8485281, 1.1313708], 1e-5);
    // Empty input is a no-op.
    let mut empty: [f32; 0] = [];
    rmsnorm(&[], None, 1e-6, &mut empty).unwrap();
    assert!(rmsnorm(&[1.0], Some(&[1.0, 2.0]), 1e-6, &mut out2).is_err());
}

#[test]
fn rmsnorm_rows_fixture() {
    let x = [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
    let mut out = [0.0; 8];
    rmsnorm_rows(&x, 2, 4, None, 1e-6, &mut out).unwrap();
    approx_eq(
        &out[..4],
        &[0.36514835, 0.7302967, 1.095445, 1.4605934],
        1e-5,
    );
    assert_eq!(&out[4..], &[0.0; 4]);
}

#[test]
fn gemm_tensors_integration() {
    let desc_b =
        TensorDesc::contiguous(DType::F32, TensorShape::new(vec![3, 2]).unwrap(), 1).unwrap();
    let desc_c =
        TensorDesc::contiguous(DType::F32, TensorShape::new(vec![2, 2]).unwrap(), 1).unwrap();
    let mut a2 = Tensor::zeros(
        TensorDesc::contiguous(DType::F32, TensorShape::new(vec![2, 3]).unwrap(), 1).unwrap(),
    )
    .unwrap();
    a2.view_mut()
        .as_f32_mut_slice()
        .unwrap()
        .copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut b = Tensor::zeros(desc_b).unwrap();
    b.view_mut()
        .as_f32_mut_slice()
        .unwrap()
        .copy_from_slice(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let mut c = Tensor::zeros(desc_c).unwrap();
    gemm_tensors(&a2.view(), &b.view(), &mut c.view_mut()).unwrap();
    assert_eq!(
        c.view().as_f32_slice().unwrap(),
        &[58.0, 64.0, 139.0, 154.0]
    );
}
