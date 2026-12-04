//! Integration tests for `rci-quant`: hand-computed block fixtures,
//! truncated-input rejection, and quantized GEMV against a
//! dequantize-then-`rci_kernels::gemv` reference.

use half::f16;
use rci_kernels::FeatureSet;
use rci_quant::{
    QuantError, QuantGemmArgs, dequantize, dequantize_f16, dequantize_q4_0, dequantize_q8_0,
    encoded_bytes, quantized_dot, quantized_dot_f32, quantized_dot_f32_with_features,
    quantized_dot_with_features, quantized_gemm, quantized_gemm_with_features, quantized_gemv,
    quantized_gemv_with_features, row_bytes,
};
use rci_tensor::DType;

#[cfg(target_arch = "x86_64")]
use rci_quant::quantized_gemv_avx2;

#[cfg(target_arch = "x86_64")]
use rci_quant::{gemm_q8_0_avx2_tiled, gemm_q8_0_avx512};

#[cfg(target_arch = "aarch64")]
use rci_quant::quantized_gemv_q8_0_neon;

// ---------------------------------------------------------------------
// Small deterministic PRNG (xorshift64*) so tests need no RNG crate.
// ---------------------------------------------------------------------

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Uniform f32 in [-1, 1).
fn rand_f32(state: &mut u64) -> f32 {
    let v = (next_u64(state) >> 11) as f64 / (1u64 << 53) as f64;
    (v * 2.0 - 1.0) as f32
}

// ---------------------------------------------------------------------
// Test-only encoders: the exact inverse of the documented block
// encoding, so the GEMV reference comparison exercises decode + dot
// rather than the encoder.
// ---------------------------------------------------------------------

/// Encode `values` (a whole number of 32-element blocks) as Q8_0.
fn encode_q8_0(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 32, 0);
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.as_chunks::<32>().0 {
        let max_abs = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
        out.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
        for &v in block {
            let q = (v / scale).round().clamp(-128.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Encode `values` (a whole number of 32-element blocks) as Q4_0.
fn encode_q4_0(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 32, 0);
    let mut out = Vec::with_capacity(values.len() / 32 * 18);
    for block in values.as_chunks::<32>().0 {
        let max_abs = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
        out.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
        for pair in block.as_chunks::<2>().0 {
            let lo = (pair[0] / scale).round() as i32 + 8;
            let hi = (pair[1] / scale).round() as i32 + 8;
            let lo = lo.clamp(0, 15) as u8;
            let hi = hi.clamp(0, 15) as u8;
            out.push(lo | (hi << 4));
        }
    }
    out
}

/// Encode `values` as little-endian F32.
fn encode_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// ---------------------------------------------------------------------
// Size helpers
// ---------------------------------------------------------------------

#[test]
fn encoded_bytes_and_row_bytes() {
    assert_eq!(encoded_bytes(DType::Q8_0, 32), Some(34));
    assert_eq!(encoded_bytes(DType::Q8_0, 64), Some(68));
    assert_eq!(encoded_bytes(DType::Q8_0, 33), None);
    assert_eq!(encoded_bytes(DType::Q8_0, 0), Some(0));
    assert_eq!(encoded_bytes(DType::Q4_0, 32), Some(18));
    assert_eq!(encoded_bytes(DType::Q4_0, 64), Some(36));
    assert_eq!(encoded_bytes(DType::Q4_0, 16), None);
    assert_eq!(encoded_bytes(DType::F16, 10), Some(20));
    assert_eq!(encoded_bytes(DType::F32, 3), Some(12));
    assert_eq!(encoded_bytes(DType::F64, 8), None);
    assert_eq!(encoded_bytes(DType::I8, 8), None);
    assert_eq!(encoded_bytes(DType::Bf16, 8), None);

    assert_eq!(row_bytes(DType::Q8_0, 2048), Some(2048 / 32 * 34));
    assert_eq!(row_bytes(DType::Q4_0, 2048), Some(2048 / 32 * 18));
    assert_eq!(row_bytes(DType::Q8_0, 2047), None);
    assert_eq!(row_bytes(DType::F32, 7), Some(28));
}

// ---------------------------------------------------------------------
// Hand-computed Q8_0 fixtures
// ---------------------------------------------------------------------

#[test]
fn q8_0_block_fixture() {
    // Scale 0.5 (f16 bits 0x3800), then int8 values.
    let mut data = vec![0x00, 0x38];
    let qs: [i8; 32] = [
        0, 1, -1, 127, -128, 2, -2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    data.extend(qs.iter().map(|&q| q as u8));
    let mut out = [0.0_f32; 32];
    dequantize_q8_0(&data, &mut out).unwrap();
    let expected: [f32; 8] = [0.0, 0.5, -0.5, 63.5, -64.0, 1.0, -1.0, 1.5];
    assert_eq!(&out[..8], &expected);
    assert!(out[8..].iter().all(|&v| v == 0.0));
}

#[test]
fn q8_0_negative_and_zero_scale() {
    // Negative scale -2.0 (f16 bits 0xC000).
    let mut data = vec![0x00, 0xC0];
    let qs: [i8; 32] = [
        1, -1, 0, 127, -128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    data.extend(qs.iter().map(|&q| q as u8));
    let mut out = [0.0_f32; 32];
    dequantize_q8_0(&data, &mut out).unwrap();
    assert_eq!(out[0], -2.0);
    assert_eq!(out[1], 2.0);
    assert_eq!(out[2], 0.0);
    assert_eq!(out[3], -254.0);
    assert_eq!(out[4], 256.0);

    // Zero scale: every element is 0.0 regardless of the int8 values.
    let mut data = vec![0x00, 0x00];
    data.extend([
        127_u8, 128, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ]);
    let mut out = [9.9_f32; 32];
    dequantize_q8_0(&data, &mut out).unwrap();
    assert!(out.iter().all(|&v| v == 0.0));
}

#[test]
fn q8_0_two_blocks_via_dispatcher() {
    let mut data = Vec::new();
    // Block 0: scale 1.0 (0x3C00), all q = 1.
    data.extend([0x00, 0x3C]);
    data.extend([1_u8; 32]);
    // Block 1: scale 2.0 (0x4000), all q = -1.
    data.extend([0x00, 0x40]);
    data.extend([0xFF_u8; 32]);
    let mut out = [0.0_f32; 64];
    dequantize(DType::Q8_0, &data, &mut out).unwrap();
    assert!(out[..32].iter().all(|&v| v == 1.0));
    assert!(out[32..].iter().all(|&v| v == -2.0));
}

// ---------------------------------------------------------------------
// Hand-computed Q4_0 fixtures
// ---------------------------------------------------------------------

#[test]
fn q4_0_block_fixture() {
    // Scale 0.25 (f16 bits 0x3400). Packed bytes, low nibble first:
    // byte 0: nibbles 0, 15 -> -2.0, 1.75
    // byte 1: nibbles 8, 7  ->  0.0, -0.25
    // byte 2: nibbles 3, 12 -> -1.25, 1.0
    // remaining bytes 0x00: nibble 0 -> -2.0 each.
    let mut data = vec![0x00, 0x34, 0xF0, 0x78, 0xC3];
    data.extend([0x00_u8; 13]);
    let mut out = [0.0_f32; 32];
    dequantize_q4_0(&data, &mut out).unwrap();
    let expected: [f32; 6] = [-2.0, 1.75, 0.0, -0.25, -1.25, 1.0];
    assert_eq!(&out[..6], &expected);
    assert!(out[6..].iter().all(|&v| v == -2.0));
}

#[test]
fn q4_0_nibble_extremes_and_negative_scale() {
    // Negative scale -1.0 (f16 bits 0xBC00).
    // byte 0: nibbles 8, 0 -> 0.0, 8.0
    // byte 1: nibbles 15, 4 -> -7.0, 4.0
    let mut data = vec![0x00, 0xBC, 0x08, 0x4F];
    data.extend([0x00_u8; 14]);
    let mut out = [0.0_f32; 32];
    dequantize_q4_0(&data, &mut out).unwrap();
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 8.0);
    assert_eq!(out[2], -7.0);
    assert_eq!(out[3], 4.0);
    // Remaining bytes are 0x00 (nibble 0) -> (0 - 8) * -1.0 = 8.0.
    assert!(out[4..].iter().all(|&v| v == 8.0));

    // Zero scale: every element is 0.0.
    let mut data = vec![0x00, 0x00, 0xFF, 0xFF];
    data.extend([0xFF_u8; 14]);
    let mut out = [9.9_f32; 32];
    dequantize_q4_0(&data, &mut out).unwrap();
    assert!(out.iter().all(|&v| v == 0.0));
}

// ---------------------------------------------------------------------
// F16 fixtures
// ---------------------------------------------------------------------

#[test]
fn f16_fixture() {
    // (bits, expected): 1.0, -2.5, 0.0, smallest subnormal 2^-24,
    // -0.0, +inf.
    let pairs: [(u16, f32); 5] = [
        (0x3C00, 1.0),
        (0xC100, -2.5),
        (0x0000, 0.0),
        (0x0001, 2.0_f32.powi(-24)),
        (0x7C00, f32::INFINITY),
    ];
    let mut data = Vec::new();
    for (bits, _) in pairs {
        data.extend_from_slice(&bits.to_le_bytes());
    }
    let mut out = [0.0_f32; 5];
    dequantize_f16(&data, &mut out).unwrap();
    for (i, (_, expected)) in pairs.iter().enumerate() {
        assert_eq!(out[i], *expected, "element {i}");
    }
    // Negative zero keeps its sign.
    let mut out = [1.0_f32; 1];
    dequantize_f16(&0x8000_u16.to_le_bytes(), &mut out).unwrap();
    assert_eq!(out[0], 0.0);
    assert!(out[0].is_sign_negative());
}

// ---------------------------------------------------------------------
// Truncated / invalid input rejection
// ---------------------------------------------------------------------

#[test]
fn truncated_input_is_rejected() {
    // Q8_0: 33 bytes is one short of a block.
    let err = dequantize_q8_0(&[0_u8; 33], &mut [0.0; 32]).unwrap_err();
    assert_eq!(
        err,
        QuantError::InvalidBlockSize {
            dtype: DType::Q8_0,
            what: "encoded data",
            got: 33,
            block_size: 34,
        }
    );
    // Q8_0: two whole blocks of data for a one-block output.
    let err = dequantize_q8_0(&[0_u8; 68], &mut [0.0; 32]).unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "encoded data",
            expected: 34,
            got: 68,
        }
    );
    // Q8_0: output that is not a whole number of blocks.
    let err = dequantize_q8_0(&[0_u8; 34], &mut [0.0; 10]).unwrap_err();
    assert_eq!(
        err,
        QuantError::InvalidBlockSize {
            dtype: DType::Q8_0,
            what: "output elements",
            got: 10,
            block_size: 32,
        }
    );
    // Q4_0: 17 bytes is one short of a block.
    let err = dequantize_q4_0(&[0_u8; 17], &mut [0.0; 32]).unwrap_err();
    assert_eq!(
        err,
        QuantError::InvalidBlockSize {
            dtype: DType::Q4_0,
            what: "encoded data",
            got: 17,
            block_size: 18,
        }
    );
    // F16: odd byte count cannot hold whole elements.
    let err = dequantize_f16(&[0_u8; 3], &mut [0.0; 2]).unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::F16,
            what: "encoded data",
            expected: 4,
            got: 3,
        }
    );
    // Empty input decodes to empty output.
    let mut out: [f32; 0] = [];
    dequantize_q8_0(&[], &mut out).unwrap();
    dequantize_f16(&[], &mut out).unwrap();
}

#[test]
fn unsupported_dtype_is_rejected() {
    for dtype in [DType::F64, DType::Bf16, DType::I8, DType::U8, DType::I32] {
        let err = dequantize(dtype, &[0_u8; 4], &mut [0.0; 1]).unwrap_err();
        assert_eq!(
            err,
            QuantError::UnsupportedDtype {
                dtype,
                operation: "dequantize",
            }
        );
    }
}

// ---------------------------------------------------------------------
// Quantized GEMV vs dequantize-then-gemv reference
// ---------------------------------------------------------------------

/// Run `quantized_gemv` and compare against dequantizing the whole
/// weight and calling the scalar `rci_kernels::gemv` reference.
/// Returns the observed max absolute difference.
///
/// M3 Slice 3: this runs the *scalar* path on purpose, via the
/// forced-scalar dispatch seam (`FeatureSet::empty()`), so the
/// exactness claims below still hold now that the public
/// `quantized_gemv` dispatches Q8_0 to AVX2 on this machine.
/// The dispatched (AVX2) path is checked separately, against
/// this scalar oracle, in the `gemv_q8_0_avx2_*` tests below.
fn gemv_vs_reference(dtype: DType, rows: usize, cols: usize, seed: u64) -> f32 {
    let mut rng = seed;
    let values: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
    let weight = match dtype {
        DType::Q8_0 => encode_q8_0(&values),
        DType::Q4_0 => encode_q4_0(&values),
        DType::F32 => encode_f32(&values),
        _ => unreachable!("test only calls with supported dtypes"),
    };
    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng)).collect();

    let mut y = vec![0.0_f32; rows];
    let mut scratch = vec![0.0_f32; cols];
    quantized_gemv_with_features(
        dtype,
        &weight,
        rows,
        cols,
        &x,
        &mut y,
        &mut scratch,
        &FeatureSet::empty(),
    )
    .unwrap();

    let mut deq = vec![0.0_f32; rows * cols];
    dequantize(dtype, &weight, &mut deq).unwrap();
    let mut y_ref = vec![0.0_f32; rows];
    rci_kernels::gemv(rows, cols, &deq, &x, &mut y_ref, 1.0, 0.0).unwrap();

    y.iter()
        .zip(y_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn gemv_q8_0_matches_reference() {
    // Both paths accumulate each row in the same order over the same
    // decoded values, so agreement is exact (observed max diff 0.0);
    // the bound is 1e-5 as the plan requires.
    let mut worst = 0.0_f32;
    for (rows, cols) in [(1, 32), (3, 64), (5, 96), (2, 128)] {
        worst = worst.max(gemv_vs_reference(DType::Q8_0, rows, cols, 0x1234_5678));
    }
    assert!(worst <= 1e-5, "worst Q8_0 GEMV diff {worst}");
}

#[test]
fn gemv_q4_0_matches_reference() {
    // Same accumulation order as the reference; observed max diff 0.0.
    let mut worst = 0.0_f32;
    for (rows, cols) in [(1, 32), (3, 64), (5, 96), (2, 128)] {
        worst = worst.max(gemv_vs_reference(DType::Q4_0, rows, cols, 0x9e37_79b9));
    }
    assert!(worst <= 1e-5, "worst Q4_0 GEMV diff {worst}");
}

#[test]
fn gemv_f32_matches_reference_exactly() {
    // F32 has no quantization: the dot products are identical, so
    // the outputs must be bitwise equal to `rci_kernels::gemv`.
    for (rows, cols) in [(1, 1), (4, 7), (3, 33), (2, 128)] {
        let mut rng = 0xabcdef01_u64;
        let values: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
        let weight = encode_f32(&values);
        let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng)).collect();
        let mut y = vec![0.0_f32; rows];
        let mut scratch = vec![0.0_f32; cols];
        quantized_gemv(DType::F32, &weight, rows, cols, &x, &mut y, &mut scratch).unwrap();
        let mut y_ref = vec![0.0_f32; rows];
        rci_kernels::gemv(rows, cols, &values, &x, &mut y_ref, 1.0, 0.0).unwrap();
        assert_eq!(y, y_ref, "rows={rows} cols={cols}");
    }
}

#[test]
fn gemv_zero_sizes() {
    // Zero rows: nothing to compute, empty output.
    let mut y: Vec<f32> = vec![];
    let mut scratch = vec![0.0_f32; 32];
    quantized_gemv(DType::F32, &[], 0, 32, &[0.0; 32], &mut y, &mut scratch).unwrap();
    // Zero cols: every dot product is empty, so every output is 0.0.
    let mut y = vec![9.0_f32; 2];
    let mut scratch: Vec<f32> = vec![];
    quantized_gemv(DType::F32, &[], 2, 0, &[], &mut y, &mut scratch).unwrap();
    assert_eq!(y, [0.0, 0.0]);
    quantized_gemv(DType::Q8_0, &[], 2, 0, &[], &mut y, &mut scratch).unwrap();
    assert_eq!(y, [0.0, 0.0]);
}

#[test]
fn gemv_rejects_bad_inputs() {
    let weight_q8 = encode_q8_0(&[0.5_f32; 64]); // 2 rows x 32 cols
    let x = [0.0_f32; 32];
    let mut y = [0.0_f32; 2];
    let mut scratch = [0.0_f32; 32];

    // Quantized cols not a multiple of 32.
    let err = quantized_gemv(
        DType::Q8_0,
        &weight_q8,
        2,
        31,
        &x[..31],
        &mut y,
        &mut scratch,
    )
    .unwrap_err();
    assert_eq!(
        err,
        QuantError::ColsNotMultipleOfBlock {
            dtype: DType::Q8_0,
            cols: 31,
        }
    );
    // Unsupported dtype.
    let err = quantized_gemv(DType::F16, &weight_q8, 2, 32, &x, &mut y, &mut scratch).unwrap_err();
    assert_eq!(
        err,
        QuantError::UnsupportedDtype {
            dtype: DType::F16,
            operation: "quantized_gemv",
        }
    );
    // Weight bytes short by one block.
    let err = quantized_gemv(
        DType::Q8_0,
        &weight_q8[..34],
        2,
        32,
        &x,
        &mut y,
        &mut scratch,
    )
    .unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "weight data",
            expected: 68,
            got: 34,
        }
    );
    // Input vector too short.
    let err = quantized_gemv(
        DType::Q8_0,
        &weight_q8,
        2,
        32,
        &x[..31],
        &mut y,
        &mut scratch,
    )
    .unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "input vector",
            expected: 32,
            got: 31,
        }
    );
    // Output vector wrong length.
    let mut y1 = [0.0_f32; 1];
    let err =
        quantized_gemv(DType::Q8_0, &weight_q8, 2, 32, &x, &mut y1, &mut scratch).unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "output vector",
            expected: 2,
            got: 1,
        }
    );
    // Scratch too short.
    let mut short = [0.0_f32; 16];
    let err = quantized_gemv(DType::Q8_0, &weight_q8, 2, 32, &x, &mut y, &mut short).unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "scratch",
            expected: 32,
            got: 16,
        }
    );
}

// ---------------------------------------------------------------------
// M3 Slice 3: AVX2 Q8_0 GEMV vs the scalar quantized GEMV (oracle)
// ---------------------------------------------------------------------

/// Tolerance: 1e-4 relative to the scalar result's magnitude,
/// floored at 1.0 — the M3 plan tolerance, same convention as
/// the Slice 2 AVX2 tests. AVX2 only reorders accumulation, so
/// differences must stay within this bound.
#[cfg(target_arch = "x86_64")]
fn assert_close_slice(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let allowed = 1e-4 * e.abs().max(1.0);
        assert!(
            (a - e).abs() <= allowed,
            "index {i}: AVX2 {a} vs scalar {e}: diff {} exceeds allowed {allowed}",
            (a - e).abs()
        );
    }
}

/// Run the AVX2 Q8_0 GEMV and the forced-scalar quantized GEMV on
/// the same random weight, and check the AVX2 result against both
/// the scalar oracle and the dequantize-then-`gemv` reference.
/// The full-tensor reference needs a `rows * cols` F32 buffer,
/// so callers with model shapes use
/// [`check_avx2_vs_scalar_only`] instead.
#[cfg(target_arch = "x86_64")]
fn check_avx2_vs_scalar_and_reference(rows: usize, cols: usize, seed: u64) {
    let mut rng = seed;
    let values: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
    let weight = encode_q8_0(&values);
    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng)).collect();

    let mut y_avx2 = vec![0.0_f32; rows];
    let mut y_scalar = vec![0.0_f32; rows];
    let mut scratch = vec![0.0_f32; cols];
    quantized_gemv_avx2(
        DType::Q8_0,
        &weight,
        rows,
        cols,
        &x,
        &mut y_avx2,
        &mut scratch,
    )
    .unwrap();
    quantized_gemv_with_features(
        DType::Q8_0,
        &weight,
        rows,
        cols,
        &x,
        &mut y_scalar,
        &mut scratch,
        &FeatureSet::empty(),
    )
    .unwrap();
    assert_close_slice(&y_avx2, &y_scalar);

    let mut deq = vec![0.0_f32; rows * cols];
    dequantize(DType::Q8_0, &weight, &mut deq).unwrap();
    let mut y_ref = vec![0.0_f32; rows];
    rci_kernels::gemv(rows, cols, &deq, &x, &mut y_ref, 1.0, 0.0).unwrap();
    assert_close_slice(&y_avx2, &y_ref);
}

/// As [`check_avx2_vs_scalar_and_reference`], but without the
/// full-tensor reference — for the model shapes, where the
/// reference would need a `rows * cols` F32 copy.
#[cfg(target_arch = "x86_64")]
fn check_avx2_vs_scalar_only(rows: usize, cols: usize, seed: u64) {
    let mut rng = seed;
    let values: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
    let weight = encode_q8_0(&values);
    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng)).collect();

    let mut y_avx2 = vec![0.0_f32; rows];
    let mut y_scalar = vec![0.0_f32; rows];
    let mut scratch = vec![0.0_f32; cols];
    quantized_gemv_avx2(
        DType::Q8_0,
        &weight,
        rows,
        cols,
        &x,
        &mut y_avx2,
        &mut scratch,
    )
    .unwrap();
    quantized_gemv_with_features(
        DType::Q8_0,
        &weight,
        rows,
        cols,
        &x,
        &mut y_scalar,
        &mut scratch,
        &FeatureSet::empty(),
    )
    .unwrap();
    assert_close_slice(&y_avx2, &y_scalar);
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemv_q8_0_avx2_matches_scalar_random() {
    // Odd row counts and column counts that are multiples of
    // 32 but not of 256 (3 and 5 blocks), plus the single-block
    // case — the block structure leaves no tail to cover, so
    // the variation is in block counts and row counts.
    for (rows, cols) in [(1, 32), (3, 96), (5, 160), (2, 128), (7, 224), (4, 64)] {
        check_avx2_vs_scalar_and_reference(
            rows,
            cols,
            0x51ce_0001 + rows as u64 * 97 + cols as u64,
        );
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemv_q8_0_avx2_matches_scalar_model_shapes() {
    // The exact shapes the model uses: hidden 2048, FF 5632,
    // vocab 32000; columns 2048/5632.
    for (rows, cols) in [(2048, 2048), (5632, 2048), (2048, 5632), (32000, 2048)] {
        check_avx2_vs_scalar_only(rows, cols, 0x51ce_0002 + rows as u64 * 31 + cols as u64);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemv_q8_0_avx2_zero_sizes() {
    // Zero rows: nothing to compute, empty output.
    let mut y: Vec<f32> = vec![];
    let mut scratch = vec![0.0_f32; 32];
    quantized_gemv_avx2(DType::Q8_0, &[], 0, 32, &[0.0; 32], &mut y, &mut scratch).unwrap();
    // Zero cols: every dot product is empty, so every output is 0.0.
    let mut y = vec![9.0_f32; 2];
    let mut scratch: Vec<f32> = vec![];
    quantized_gemv_avx2(DType::Q8_0, &[], 2, 0, &[], &mut y, &mut scratch).unwrap();
    assert_eq!(y, [0.0, 0.0]);
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemv_q8_0_avx2_rejects_bad_inputs() {
    // The AVX2 wrapper validates exactly like `quantized_gemv`.
    let weight_q8 = encode_q8_0(&[0.5_f32; 64]); // 2 rows x 32 cols
    let x = [0.0_f32; 32];
    let mut y = [0.0_f32; 2];
    let mut scratch = [0.0_f32; 32];

    // Quantized cols not a multiple of 32.
    let err = quantized_gemv_avx2(
        DType::Q8_0,
        &weight_q8,
        2,
        31,
        &x[..31],
        &mut y,
        &mut scratch,
    )
    .unwrap_err();
    assert_eq!(
        err,
        QuantError::ColsNotMultipleOfBlock {
            dtype: DType::Q8_0,
            cols: 31,
        }
    );
    // Unsupported dtype (F16 has a decoder but no GEMV path).
    let err =
        quantized_gemv_avx2(DType::F16, &weight_q8, 2, 32, &x, &mut y, &mut scratch).unwrap_err();
    assert_eq!(
        err,
        QuantError::UnsupportedDtype {
            dtype: DType::F16,
            operation: "quantized_gemv",
        }
    );
    // Scratch too short — still rejected even though the AVX2
    // path itself does not write scratch.
    let mut short = [0.0_f32; 16];
    let err =
        quantized_gemv_avx2(DType::Q8_0, &weight_q8, 2, 32, &x, &mut y, &mut short).unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "scratch",
            expected: 32,
            got: 16,
        }
    );
}

#[test]
fn dispatch_scalar_when_features_absent() {
    // With no features — or with AVX2 but no FMA — the
    // dispatched path is the scalar oracle: same accumulation
    // order as the dequantize-then-`gemv` reference, so the
    // outputs agree bitwise. This test runs on every target.
    for features in [FeatureSet::empty(), FeatureSet::new(&["avx2"])] {
        let mut rng = 0x51ce_0003_u64;
        let values: Vec<f32> = (0..3 * 96).map(|_| rand_f32(&mut rng)).collect();
        let weight = encode_q8_0(&values);
        let x: Vec<f32> = (0..96).map(|_| rand_f32(&mut rng)).collect();
        let mut y = vec![0.0_f32; 3];
        let mut scratch = vec![0.0_f32; 96];
        quantized_gemv_with_features(
            DType::Q8_0,
            &weight,
            3,
            96,
            &x,
            &mut y,
            &mut scratch,
            &features,
        )
        .unwrap();

        let mut deq = vec![0.0_f32; 3 * 96];
        dequantize(DType::Q8_0, &weight, &mut deq).unwrap();
        let mut y_ref = vec![0.0_f32; 3];
        rci_kernels::gemv(3, 96, &deq, &x, &mut y_ref, 1.0, 0.0).unwrap();
        assert_eq!(y, y_ref, "features {features:?} must take the scalar path");
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn dispatch_selects_avx2_on_this_machine() {
    // Machine-specific, like the Slice 2 dispatch test: this
    // machine's usable features include avx2+fma.
    let features = FeatureSet::detect();
    assert!(features.has("avx2"), "this machine must have usable avx2");
    assert!(features.has("fma"), "this machine must have usable fma");

    // The public entry point takes the AVX2 kernel: its output
    // is bitwise identical to the direct AVX2 call (same code,
    // same order), while the forced-scalar call matches the
    // reference bitwise (same order as the scalar oracle).
    let mut rng = 0x51ce_0004_u64;
    let values: Vec<f32> = (0..5 * 128).map(|_| rand_f32(&mut rng)).collect();
    let weight = encode_q8_0(&values);
    let x: Vec<f32> = (0..128).map(|_| rand_f32(&mut rng)).collect();
    let mut y_public = vec![0.0_f32; 5];
    let mut y_direct = vec![0.0_f32; 5];
    let mut y_scalar = vec![0.0_f32; 5];
    let mut scratch = vec![0.0_f32; 128];
    quantized_gemv(
        DType::Q8_0,
        &weight,
        5,
        128,
        &x,
        &mut y_public,
        &mut scratch,
    )
    .unwrap();
    quantized_gemv_avx2(
        DType::Q8_0,
        &weight,
        5,
        128,
        &x,
        &mut y_direct,
        &mut scratch,
    )
    .unwrap();
    quantized_gemv_with_features(
        DType::Q8_0,
        &weight,
        5,
        128,
        &x,
        &mut y_scalar,
        &mut scratch,
        &FeatureSet::empty(),
    )
    .unwrap();
    assert_eq!(
        y_public, y_direct,
        "public quantized_gemv must run the AVX2 kernel on this machine"
    );
    assert_close_slice(&y_public, &y_scalar);
}

// ---------------------------------------------------------------------
// M3 Slice 4: NEON Q8_0 GEMV vs the scalar quantized GEMV (oracle)
// ---------------------------------------------------------------------

/// Tolerance: 1e-4 relative to the scalar result's magnitude,
/// floored at 1.0 — the M3 plan tolerance, same convention as
/// the Slice 2 AVX2 tests. NEON only reorders accumulation, so
/// differences must stay within this bound.
#[cfg(target_arch = "aarch64")]
fn assert_close_slice_neon(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let allowed = 1e-4 * e.abs().max(1.0);
        assert!(
            (a - e).abs() <= allowed,
            "index {i}: NEON {a} vs scalar {e}: diff {} exceeds allowed {allowed}",
            (a - e).abs()
        );
    }
}

/// Run the NEON Q8_0 GEMV and the forced-scalar quantized GEMV on
/// the same random weight, and check the NEON result against both
/// the scalar oracle and the dequantize-then-`gemv` reference.
/// The full-tensor reference needs a `rows * cols` F32 buffer,
/// so callers with model shapes use
/// [`check_neon_vs_scalar_only`] instead.
#[cfg(target_arch = "aarch64")]
fn check_neon_vs_scalar_and_reference(rows: usize, cols: usize, seed: u64) {
    let mut rng = seed;
    let values: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
    let weight = encode_q8_0(&values);
    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng)).collect();

    let mut y_neon = vec![0.0_f32; rows];
    let mut y_scalar = vec![0.0_f32; rows];
    let mut scratch = vec![0.0_f32; cols];
    quantized_gemv_q8_0_neon(&weight, rows, cols, &x, &mut y_neon).unwrap();
    quantized_gemv_with_features(
        DType::Q8_0,
        &weight,
        rows,
        cols,
        &x,
        &mut y_scalar,
        &mut scratch,
        &FeatureSet::empty(),
    )
    .unwrap();
    assert_close_slice_neon(&y_neon, &y_scalar);

    let mut deq = vec![0.0_f32; rows * cols];
    dequantize(DType::Q8_0, &weight, &mut deq).unwrap();
    let mut y_ref = vec![0.0_f32; rows];
    rci_kernels::gemv(rows, cols, &deq, &x, &mut y_ref, 1.0, 0.0).unwrap();
    assert_close_slice_neon(&y_neon, &y_ref);
}

/// As [`check_neon_vs_scalar_and_reference`], but without the
/// full-tensor reference — for the model shapes, where the
/// reference would need a `rows * cols` F32 copy.
#[cfg(target_arch = "aarch64")]
fn check_neon_vs_scalar_only(rows: usize, cols: usize, seed: u64) {
    let mut rng = seed;
    let values: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
    let weight = encode_q8_0(&values);
    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut rng)).collect();

    let mut y_neon = vec![0.0_f32; rows];
    let mut y_scalar = vec![0.0_f32; rows];
    let mut scratch = vec![0.0_f32; cols];
    quantized_gemv_q8_0_neon(&weight, rows, cols, &x, &mut y_neon).unwrap();
    quantized_gemv_with_features(
        DType::Q8_0,
        &weight,
        rows,
        cols,
        &x,
        &mut y_scalar,
        &mut scratch,
        &FeatureSet::empty(),
    )
    .unwrap();
    assert_close_slice_neon(&y_neon, &y_scalar);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn gemv_q8_0_neon_matches_scalar_random() {
    // Odd row counts and column counts that are multiples of
    // 32 but not of 256 (3 and 5 blocks), plus the single-block
    // case — the block structure leaves no tail to cover, so
    // the variation is in block counts and row counts.
    for (rows, cols) in [(1, 32), (3, 96), (5, 160), (2, 128), (7, 224), (4, 64)] {
        check_neon_vs_scalar_and_reference(
            rows,
            cols,
            0x51ce_1001 + rows as u64 * 97 + cols as u64,
        );
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn gemv_q8_0_neon_matches_scalar_model_shapes() {
    // The exact shapes the model uses: hidden 2048, FF 5632,
    // vocab 32000; columns 2048/5632 — same shapes as the
    // Slice 3 AVX2 model-shape test.
    for (rows, cols) in [(2048, 2048), (5632, 2048), (2048, 5632), (32000, 2048)] {
        check_neon_vs_scalar_only(rows, cols, 0x51ce_1002 + rows as u64 * 31 + cols as u64);
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn gemv_q8_0_neon_zero_sizes() {
    // Zero rows: nothing to compute, empty output.
    let mut y: Vec<f32> = vec![];
    quantized_gemv_q8_0_neon(&[], 0, 32, &[0.0; 32], &mut y).unwrap();
    // Zero cols: every dot product is empty, so every output is 0.0.
    let mut y = vec![9.0_f32; 2];
    quantized_gemv_q8_0_neon(&[], 2, 0, &[], &mut y).unwrap();
    assert_eq!(y, [0.0, 0.0]);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn gemv_q8_0_neon_rejects_bad_inputs() {
    // The NEON wrapper validates exactly like `quantized_gemv`
    // for Q8_0 (it takes no dtype and no scratch).
    let weight_q8 = encode_q8_0(&[0.5_f32; 64]); // 2 rows x 32 cols
    let x = [0.0_f32; 32];
    let mut y = [0.0_f32; 2];

    // Quantized cols not a multiple of 32.
    let err = quantized_gemv_q8_0_neon(&weight_q8, 2, 31, &x[..31], &mut y).unwrap_err();
    assert_eq!(
        err,
        QuantError::ColsNotMultipleOfBlock {
            dtype: DType::Q8_0,
            cols: 31,
        }
    );
    // Weight too short for the row count.
    let err = quantized_gemv_q8_0_neon(&weight_q8, 3, 32, &x, &mut y).unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "weight data",
            expected: 102,
            got: 68,
        }
    );
    // Input vector too short.
    let err = quantized_gemv_q8_0_neon(&weight_q8, 2, 32, &x[..16], &mut y).unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "input vector",
            expected: 32,
            got: 16,
        }
    );
    // Output vector too short.
    let mut y1 = [0.0_f32; 1];
    let err = quantized_gemv_q8_0_neon(&weight_q8, 2, 32, &x, &mut y1).unwrap_err();
    assert_eq!(
        err,
        QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "output vector",
            expected: 2,
            got: 1,
        }
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
fn dispatch_selects_neon_on_aarch64() {
    // Machine-specific, like the Slice 3 dispatch test: this
    // machine's usable features include neon.
    let features = FeatureSet::detect();
    assert!(features.has("neon"), "AArch64 must have usable neon");

    // The public entry point takes the NEON kernel: its output
    // is bitwise identical to the direct NEON call (same code,
    // same order), while the forced-scalar call matches within
    // the M3 tolerance.
    let mut rng = 0x51ce_1004_u64;
    let values: Vec<f32> = (0..5 * 128).map(|_| rand_f32(&mut rng)).collect();
    let weight = encode_q8_0(&values);
    let x: Vec<f32> = (0..128).map(|_| rand_f32(&mut rng)).collect();
    let mut y_public = vec![0.0_f32; 5];
    let mut y_direct = vec![0.0_f32; 5];
    let mut y_scalar = vec![0.0_f32; 5];
    let mut scratch = vec![0.0_f32; 128];
    quantized_gemv(
        DType::Q8_0,
        &weight,
        5,
        128,
        &x,
        &mut y_public,
        &mut scratch,
    )
    .unwrap();
    quantized_gemv_q8_0_neon(&weight, 5, 128, &x, &mut y_direct).unwrap();
    quantized_gemv_with_features(
        DType::Q8_0,
        &weight,
        5,
        128,
        &x,
        &mut y_scalar,
        &mut scratch,
        &FeatureSet::empty(),
    )
    .unwrap();
    assert_eq!(
        y_public, y_direct,
        "public quantized_gemv must run the NEON kernel on AArch64"
    );
    assert_close_slice_neon(&y_public, &y_scalar);
}

#[test]
#[cfg(not(target_arch = "aarch64"))]
fn dispatch_neon_not_selected_off_aarch64() {
    // The NEON branch is AArch64-only: even a feature set that
    // claims `neon` must take the scalar path off AArch64, so
    // the output agrees bitwise with the dequantize-then-`gemv`
    // reference (same accumulation order as the scalar oracle).
    // This runs on x86-64 (and any other non-AArch64 target).
    let features = FeatureSet::new(&["neon"]);
    let mut rng = 0x51ce_1005_u64;
    let values: Vec<f32> = (0..3 * 96).map(|_| rand_f32(&mut rng)).collect();
    let weight = encode_q8_0(&values);
    let x: Vec<f32> = (0..96).map(|_| rand_f32(&mut rng)).collect();
    let mut y = vec![0.0_f32; 3];
    let mut scratch = vec![0.0_f32; 96];
    quantized_gemv_with_features(
        DType::Q8_0,
        &weight,
        3,
        96,
        &x,
        &mut y,
        &mut scratch,
        &features,
    )
    .unwrap();

    let mut deq = vec![0.0_f32; 3 * 96];
    dequantize(DType::Q8_0, &weight, &mut deq).unwrap();
    let mut y_ref = vec![0.0_f32; 3];
    rci_kernels::gemv(3, 96, &deq, &x, &mut y_ref, 1.0, 0.0).unwrap();
    assert_eq!(y, y_ref, "neon must not be selected off AArch64");
}

// ---------------------------------------------------------------------
// M4 Slice 2: quantized dot products vs the scalar oracle
// ---------------------------------------------------------------------

/// Hand-built Q8_0 block: F16 scale + 32 int8 values, no encoder
/// in the loop, so the expected dot is hand-computable.
fn q8_0_block(scale: f32, values: &[i8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(34);
    out.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
    for &v in values {
        out.push(v as u8);
    }
    out
}

/// Hand-built Q4_0 block: F16 scale + 16 packed nibble bytes.
fn q4_0_block(scale: f32, nibbles: &[u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(18);
    out.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
    for pair in nibbles.as_chunks::<2>().0 {
        out.push(pair[0] | (pair[1] << 4));
    }
    out
}

/// Tolerance for SIMD vs scalar dot: 1e-4 relative to the scalar
/// result's magnitude, floored at 1.0 (same convention as the
/// GEMV tests).
fn assert_close_dot(actual: f32, expected: f32) {
    let allowed = 1e-4 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= allowed,
        "dot {actual} vs scalar {expected}: diff {} exceeds allowed {allowed}",
        (actual - expected).abs()
    );
}

/// F64 reference dot of two decoded vectors: validates the
/// scalar oracle itself, not just SIMD-vs-scalar agreement.
fn dot_f64_reference(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

#[test]
fn dot_q8_0_matches_hand_computed() {
    // Scale 1.0, a = [1, 2, ..., 32], b = [2, 2, ..., 2]:
    // dot = 2 * sum(1..32) = 2 * 528 = 1056.
    let a_values: [i8; 32] = core::array::from_fn(|i| (i + 1) as i8);
    let b_values: [i8; 32] = [2; 32];
    let a = q8_0_block(1.0, &a_values);
    let b = q8_0_block(1.0, &b_values);
    assert_eq!(quantized_dot(DType::Q8_0, &a, &b).unwrap(), 1056.0);
    // Scale 0.5 on both sides: dot = 1056 * 0.25 = 264.
    let a = q8_0_block(0.5, &a_values);
    let b = q8_0_block(0.5, &b_values);
    assert_eq!(quantized_dot(DType::Q8_0, &a, &b).unwrap(), 264.0);
}

#[test]
fn dot_q4_0_matches_hand_computed() {
    // Scale 1.0, nibbles all 8 (value 0) except the first two:
    // nibble 9 -> 1, nibble 7 -> -1; dot with itself = 1 + 1 = 2.
    let mut nibbles = [8_u8; 32];
    nibbles[0] = 9;
    nibbles[1] = 7;
    let a = q4_0_block(1.0, &nibbles);
    assert_eq!(quantized_dot(DType::Q4_0, &a, &a).unwrap(), 2.0);
    // Scale 2.0: values double, dot quadruples: 8.
    let a = q4_0_block(2.0, &nibbles);
    assert_eq!(quantized_dot(DType::Q4_0, &a, &a).unwrap(), 8.0);
}

#[test]
fn dot_f32_matches_hand_computed() {
    // Q8_0 scale 1.0, a = [1, -1, 0, ...] dot F32 [3, 4, 5, ...] = 3 - 4 = -1.
    let mut values = [0_i8; 32];
    values[0] = 1;
    values[1] = -1;
    let a = q8_0_block(1.0, &values);
    let mut x = vec![0.0_f32; 32];
    x[0] = 3.0;
    x[1] = 4.0;
    x[2] = 5.0;
    assert_eq!(quantized_dot_f32(DType::Q8_0, &a, &x).unwrap(), -1.0);
}

#[test]
fn dot_q8_0_matches_f64_reference_random() {
    let mut rng = 0xd07_0001_u64;
    for blocks in [1, 2, 5] {
        let n = blocks * 32;
        let av: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
        let bv: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
        let a = encode_q8_0(&av);
        let b = encode_q8_0(&bv);
        // The scalar oracle is decode-then-dot in F32; the F64
        // reference bounds its rounding error.
        let mut da = vec![0.0_f32; n];
        let mut db = vec![0.0_f32; n];
        dequantize_q8_0(&a, &mut da).unwrap();
        dequantize_q8_0(&b, &mut db).unwrap();
        let want = dot_f64_reference(&da, &db);
        let got = quantized_dot(DType::Q8_0, &a, &b).unwrap();
        let allowed = 1e-4 * want.abs().max(1.0);
        assert!(
            (f64::from(got) - want).abs() <= allowed,
            "blocks {blocks}: dot {got} vs F64 reference {want}"
        );
        // And the Q8_0·F32 path against the same reference.
        let got_f = quantized_dot_f32(DType::Q8_0, &a, &bv).unwrap();
        let want_f = dot_f64_reference(&da, &bv);
        let allowed_f = 1e-4 * want_f.abs().max(1.0);
        assert!(
            (f64::from(got_f) - want_f).abs() <= allowed_f,
            "blocks {blocks}: dot_f32 {got_f} vs F64 reference {want_f}"
        );
    }
}

#[test]
fn dot_q4_0_matches_f64_reference_random() {
    let mut rng = 0xd07_0002_u64;
    for blocks in [1, 3] {
        let n = blocks * 32;
        let av: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
        let bv: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
        let a = encode_q4_0(&av);
        let b = encode_q4_0(&bv);
        let mut da = vec![0.0_f32; n];
        let mut db = vec![0.0_f32; n];
        dequantize_q4_0(&a, &mut da).unwrap();
        dequantize_q4_0(&b, &mut db).unwrap();
        let want = dot_f64_reference(&da, &db);
        let got = quantized_dot(DType::Q4_0, &a, &b).unwrap();
        let allowed = 1e-4 * want.abs().max(1.0);
        assert!(
            (f64::from(got) - want).abs() <= allowed,
            "blocks {blocks}: Q4_0 dot {got} vs F64 reference {want}"
        );
        let got_f = quantized_dot_f32(DType::Q4_0, &a, &bv).unwrap();
        let want_f = dot_f64_reference(&da, &bv);
        let allowed_f = 1e-4 * want_f.abs().max(1.0);
        assert!(
            (f64::from(got_f) - want_f).abs() <= allowed_f,
            "blocks {blocks}: Q4_0 dot_f32 {got_f} vs F64 reference {want_f}"
        );
    }
}

#[test]
fn dot_rejects_bad_inputs() {
    let a = encode_q8_0(&[0.5_f32; 64]);
    let b = encode_q8_0(&[0.5_f32; 64]);
    let x = vec![0.5_f32; 64];
    // Truncated encoded data (not a whole number of blocks).
    assert_eq!(
        quantized_dot(DType::Q8_0, &a[..40], &b),
        Err(QuantError::InvalidBlockSize {
            dtype: DType::Q8_0,
            what: "encoded data (first operand)",
            got: 40,
            block_size: 34,
        })
    );
    // Mismatched block counts.
    assert_eq!(
        quantized_dot(DType::Q8_0, &a, &b[..34]),
        Err(QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "encoded data (second operand)",
            expected: 68,
            got: 34,
        })
    );
    // F32 side the wrong length.
    assert_eq!(
        quantized_dot_f32(DType::Q8_0, &a, &x[..32]),
        Err(QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "F32 vector",
            expected: 64,
            got: 32,
        })
    );
    // Non-quantized dtypes are rejected explicitly.
    for dtype in [DType::F16, DType::F32, DType::Bf16, DType::F64] {
        assert_eq!(
            quantized_dot(dtype, &a, &b),
            Err(QuantError::UnsupportedDtype {
                dtype,
                operation: "quantized_dot",
            })
        );
        assert_eq!(
            quantized_dot_f32(dtype, &a, &x),
            Err(QuantError::UnsupportedDtype {
                dtype,
                operation: "quantized_dot_f32",
            })
        );
    }
    // Empty vectors dot to zero (zero blocks, no error).
    assert_eq!(quantized_dot(DType::Q8_0, &[], &[]).unwrap(), 0.0);
    assert_eq!(quantized_dot_f32(DType::Q8_0, &[], &[]).unwrap(), 0.0);
}

#[test]
fn dot_dispatch_scalar_when_features_absent() {
    // Empty feature set forces the scalar oracle: bitwise
    // agreement with a decode-then-dot reference computed in
    // the test.
    let mut rng = 0xd07_0003_u64;
    let n = 3 * 32;
    let av: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
    let bv: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
    let a = encode_q8_0(&av);
    let b = encode_q8_0(&bv);
    let got = quantized_dot_with_features(DType::Q8_0, &a, &b, &FeatureSet::empty()).unwrap();
    let mut da = vec![0.0_f32; n];
    let mut db = vec![0.0_f32; n];
    dequantize_q8_0(&a, &mut da).unwrap();
    dequantize_q8_0(&b, &mut db).unwrap();
    let mut want = 0.0_f32;
    for i in 0..n {
        want += da[i] * db[i];
    }
    assert_eq!(got, want, "empty features must take the scalar path");
}

#[test]
#[cfg(target_arch = "x86_64")]
fn dot_dispatch_selects_avx2_on_this_machine() {
    let features = FeatureSet::detect();
    assert!(features.has("avx2") && features.has("fma"));
    let mut rng = 0xd07_0004_u64;
    for blocks in [1, 4, 33] {
        let n = blocks * 32;
        let av: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
        let bv: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
        let a = encode_q8_0(&av);
        let b = encode_q8_0(&bv);
        let scalar =
            quantized_dot_with_features(DType::Q8_0, &a, &b, &FeatureSet::empty()).unwrap();
        let got = quantized_dot(DType::Q8_0, &a, &b).unwrap();
        assert_close_dot(got, scalar);
        let scalar_f =
            quantized_dot_f32_with_features(DType::Q8_0, &a, &bv, &FeatureSet::empty()).unwrap();
        let got_f = quantized_dot_f32(DType::Q8_0, &a, &bv).unwrap();
        assert_close_dot(got_f, scalar_f);
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn dot_dispatch_selects_neon_on_aarch64() {
    // Under qemu the virtual CPU reports neon usable; the
    // dispatched NEON dot must match the scalar oracle
    // within tolerance.
    let features = FeatureSet::detect();
    assert!(features.has("neon"));
    let mut rng = 0xd07_0005_u64;
    let n = 4 * 32;
    let av: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
    let bv: Vec<f32> = (0..n).map(|_| rand_f32(&mut rng)).collect();
    let a = encode_q8_0(&av);
    let b = encode_q8_0(&bv);
    let scalar = quantized_dot_with_features(DType::Q8_0, &a, &b, &FeatureSet::empty()).unwrap();
    assert_close_dot(quantized_dot(DType::Q8_0, &a, &b).unwrap(), scalar);
    let scalar_f =
        quantized_dot_f32_with_features(DType::Q8_0, &a, &bv, &FeatureSet::empty()).unwrap();
    assert_close_dot(quantized_dot_f32(DType::Q8_0, &a, &bv).unwrap(), scalar_f);
}

// ---------------------------------------------------------------------
// M4 Slice 3: quantized GEMM vs the scalar oracle
// ---------------------------------------------------------------------

/// F64 reference GEMM: dequantize the whole weight matrix in
/// the *test only* (never in the kernel), then compute
/// `C = alpha * (W x X) + beta * C` in F64. Bounds the
/// scalar oracle's rounding error.
#[allow(clippy::too_many_arguments)]
fn gemm_f64_reference(
    dtype: DType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    n: usize,
    y: &[f32],
    alpha: f32,
    beta: f32,
) -> Vec<f64> {
    let mut w = vec![0.0_f32; rows * cols];
    dequantize(dtype, weight, &mut w).unwrap();
    let mut out = vec![0.0_f64; rows * n];
    for j in 0..rows {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for k in 0..cols {
                acc += f64::from(w[j * cols + k]) * f64::from(x[k * n + c]);
            }
            out[j * n + c] = f64::from(alpha) * acc + f64::from(beta) * f64::from(y[j * n + c]);
        }
    }
    out
}

fn assert_close_gemm(actual: &[f32], expected_f64: &[f64]) {
    assert_eq!(actual.len(), expected_f64.len());
    for (i, (&a, &e)) in actual.iter().zip(expected_f64.iter()).enumerate() {
        let allowed = 1e-4 * e.abs().max(1.0);
        assert!(
            (f64::from(a) - e).abs() <= allowed,
            "index {i}: GEMM {a} vs F64 reference {e}: diff {} exceeds allowed {allowed}",
            (f64::from(a) - e).abs()
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gemm(
    dtype: DType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    alpha: f32,
    beta: f32,
    features: &FeatureSet,
) {
    let mut scratch = vec![0.0_f32; cols];
    let mut args = QuantGemmArgs {
        dtype,
        weight,
        rows,
        cols,
        x,
        n,
        y,
        alpha,
        beta,
        scratch: &mut scratch,
    };
    quantized_gemm_with_features(&mut args, features).unwrap();
}

#[test]
fn gemm_q8_0_matches_hand_computed() {
    // W (2x32): row 0 is the identity-ish pattern — scale 1.0,
    // q = [1, 0, ..., 0]; row 1 is all 2s. X (32x2): column 0
    // is [3, 0, ...], column 1 is [0, 5, 0, ...].
    // C[0][0] = 1*3 = 3, C[0][1] = 1*0 + 0 = 0... wait row 0
    // has q[0] = 1 and the rest 0, so C[0] = [3, 0].
    // Row 1: all q = 2, so C[1][0] = 2*3 = 6, C[1][1] = 2*5 = 10.
    let mut row0 = [0_i8; 32];
    row0[0] = 1;
    let row1 = [2_i8; 32];
    let mut weight = q8_0_block(1.0, &row0);
    weight.extend_from_slice(&q8_0_block(1.0, &row1));
    let mut x = vec![0.0_f32; 32 * 2];
    x[0] = 3.0;
    x[3] = 5.0; // row 1, column 1 of the 32x2 matrix
    let mut y = vec![0.0_f32; 2 * 2];
    run_gemm(
        DType::Q8_0,
        &weight,
        2,
        32,
        &x,
        2,
        &mut y,
        1.0,
        0.0,
        &FeatureSet::empty(),
    );
    assert_eq!(y, vec![3.0, 0.0, 6.0, 10.0]);
    // alpha=2, beta=1 from y = ones: C = 2*C_old + 1.
    let mut y = vec![1.0_f32; 2 * 2];
    run_gemm(
        DType::Q8_0,
        &weight,
        2,
        32,
        &x,
        2,
        &mut y,
        2.0,
        1.0,
        &FeatureSet::empty(),
    );
    assert_eq!(y, vec![7.0, 1.0, 13.0, 21.0]);
}

#[test]
fn gemm_q8_0_and_q4_0_match_f64_reference_random() {
    for (dtype, encode) in [
        (DType::Q8_0, encode_q8_0 as fn(&[f32]) -> Vec<u8>),
        (DType::Q4_0, encode_q4_0 as fn(&[f32]) -> Vec<u8>),
    ] {
        let mut rng = 0x6393_0001_u64;
        for (rows, cols, n) in [(1, 32, 1), (2, 64, 3), (3, 96, 5), (5, 128, 9)] {
            let wv: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
            let weight = encode(&wv);
            let x: Vec<f32> = (0..cols * n).map(|_| rand_f32(&mut rng)).collect();
            let mut y = vec![0.5_f32; rows * n];
            let y0 = y.clone();
            run_gemm(
                dtype,
                &weight,
                rows,
                cols,
                &x,
                n,
                &mut y,
                1.0,
                0.0,
                &FeatureSet::empty(),
            );
            let want = gemm_f64_reference(dtype, &weight, rows, cols, &x, n, &y0, 1.0, 0.0);
            assert_close_gemm(&y, &want);
            // And with alpha/beta and a nonzero starting y.
            let mut y2 = vec![0.25_f32; rows * n];
            let y20 = y2.clone();
            run_gemm(
                dtype,
                &weight,
                rows,
                cols,
                &x,
                n,
                &mut y2,
                2.0,
                0.5,
                &FeatureSet::empty(),
            );
            let want2 = gemm_f64_reference(dtype, &weight, rows, cols, &x, n, &y20, 2.0, 0.5);
            assert_close_gemm(&y2, &want2);
        }
    }
}

// M5 Slice 3: register-tiled GEMM kernels vs the F64 reference
// ---------------------------------------------------------------------

/// Run one GEMM through a direct kernel entry point (the
/// public wrappers in `rci_quant::gemm`, which fall back
/// internally when their features or tile shape are absent).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn run_gemm_direct(
    kernel: fn(&mut QuantGemmArgs<'_>, usize),
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    alpha: f32,
    beta: f32,
) {
    let mut scratch = vec![0.0_f32; cols];
    let rb = row_bytes(DType::Q8_0, cols).unwrap();
    let mut args = QuantGemmArgs {
        dtype: DType::Q8_0,
        weight,
        rows,
        cols,
        x,
        n,
        y,
        alpha,
        beta,
        scratch: &mut scratch,
    };
    kernel(&mut args, rb);
}

/// Tileable shapes through the public dispatch: on this
/// machine the AVX-512 tiled kernel takes the n % 32 == 0
/// shapes and the AVX2 tiled kernel the n % 16 == 0 ones;
/// both must match the F64 reference (and the scalar
/// oracle, via the empty-feature run in the dispatch test).
#[test]
fn gemm_tiled_matches_f64_reference_random() {
    let features = FeatureSet::detect();
    let mut rng = 0x6393_0003_u64;
    for (rows, cols, n) in [
        (4, 64, 32),
        (8, 128, 32),
        (4, 64, 16),
        (12, 96, 48),
        (8, 64, 64),
    ] {
        let wv: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
        let weight = encode_q8_0(&wv);
        let x: Vec<f32> = (0..cols * n).map(|_| rand_f32(&mut rng)).collect();
        let mut y = vec![0.25_f32; rows * n];
        let y0 = y.clone();
        run_gemm(
            DType::Q8_0,
            &weight,
            rows,
            cols,
            &x,
            n,
            &mut y,
            1.5,
            0.5,
            &features,
        );
        let want = gemm_f64_reference(DType::Q8_0, &weight, rows, cols, &x, n, &y0, 1.5, 0.5);
        assert_close_gemm(&y, &want);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemm_avx2_tiled_direct_matches_f64_reference() {
    let mut rng = 0x6393_0004_u64;
    // Tileable (4, 64, 16) plus a non-tileable shape, which
    // the wrapper must route to the M4 kernel without error.
    for (rows, cols, n) in [(4, 64, 16), (8, 128, 32), (3, 64, 17)] {
        let wv: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
        let weight = encode_q8_0(&wv);
        let x: Vec<f32> = (0..cols * n).map(|_| rand_f32(&mut rng)).collect();
        let mut y = vec![0.25_f32; rows * n];
        let y0 = y.clone();
        run_gemm_direct(
            gemm_q8_0_avx2_tiled,
            &weight,
            rows,
            cols,
            &x,
            n,
            &mut y,
            1.5,
            0.5,
        );
        let want = gemm_f64_reference(DType::Q8_0, &weight, rows, cols, &x, n, &y0, 1.5, 0.5);
        assert_close_gemm(&y, &want);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemm_avx512_direct_matches_f64_reference() {
    let mut rng = 0x6393_0005_u64;
    // Tileable (4, 64, 32) plus a non-tileable shape, which
    // the wrapper must route to the AVX2 tiled kernel
    // (and on to the M4 kernel) without error.
    for (rows, cols, n) in [(4, 64, 32), (8, 128, 64), (4, 64, 16)] {
        let wv: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
        let weight = encode_q8_0(&wv);
        let x: Vec<f32> = (0..cols * n).map(|_| rand_f32(&mut rng)).collect();
        let mut y = vec![0.25_f32; rows * n];
        let y0 = y.clone();
        run_gemm_direct(
            gemm_q8_0_avx512,
            &weight,
            rows,
            cols,
            &x,
            n,
            &mut y,
            1.5,
            0.5,
        );
        let want = gemm_f64_reference(DType::Q8_0, &weight, rows, cols, &x, n, &y0, 1.5, 0.5);
        assert_close_gemm(&y, &want);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemm_dispatch_selects_avx512_on_this_machine() {
    let features = FeatureSet::detect();
    assert!(features.has("avx512f") && features.has("fma"));
    let mut rng = 0x6393_0006_u64;
    // Tileable shapes: dispatched (AVX-512) vs scalar oracle.
    for (rows, cols, n) in [(4, 64, 32), (8, 128, 64)] {
        let wv: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
        let weight = encode_q8_0(&wv);
        let x: Vec<f32> = (0..cols * n).map(|_| rand_f32(&mut rng)).collect();
        let mut y_scalar = vec![0.25_f32; rows * n];
        let mut y_dispatched = y_scalar.clone();
        run_gemm(
            DType::Q8_0,
            &weight,
            rows,
            cols,
            &x,
            n,
            &mut y_scalar,
            1.5,
            0.5,
            &FeatureSet::empty(),
        );
        run_gemm(
            DType::Q8_0,
            &weight,
            rows,
            cols,
            &x,
            n,
            &mut y_dispatched,
            1.5,
            0.5,
            &features,
        );
        assert_close_gemm(
            &y_dispatched,
            &y_scalar.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
    }
}

#[test]
fn gemm_rejects_bad_inputs() {
    let weight = encode_q8_0(&[0.5_f32; 2 * 64]);
    let x = vec![0.5_f32; 64 * 2];
    let mut y = vec![0.0_f32; 2 * 2];
    let mut scratch = vec![0.0_f32; 64];
    let mut args = QuantGemmArgs {
        dtype: DType::Q8_0,
        weight: &weight,
        rows: 2,
        cols: 64,
        x: &x,
        n: 2,
        y: &mut y,
        alpha: 1.0,
        beta: 0.0,
        scratch: &mut scratch,
    };
    // cols not a multiple of 32.
    args.cols = 48;
    assert_eq!(
        quantized_gemm(&mut args),
        Err(QuantError::ColsNotMultipleOfBlock {
            dtype: DType::Q8_0,
            cols: 48,
        })
    );
    args.cols = 64;
    // Wrong weight length.
    let short = &weight[..weight.len() - 34];
    args.weight = short;
    assert_eq!(
        quantized_gemm(&mut args),
        Err(QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "weight data",
            expected: 2 * 2 * 34,
            got: short.len(),
        })
    );
    args.weight = &weight;
    // Wrong x length.
    let x_short = &x[..x.len() - 1];
    args.x = x_short;
    assert_eq!(
        quantized_gemm(&mut args),
        Err(QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "input matrix",
            expected: 64 * 2,
            got: x_short.len(),
        })
    );
    args.x = &x;
    // Scratch too small: a fresh args struct with its own
    // buffers, since `args` still holds borrows of `y` and
    // `scratch`.
    let mut small = vec![0.0_f32; 32];
    let mut y_small = vec![0.0_f32; 2 * 2];
    let mut args_small = QuantGemmArgs {
        dtype: DType::Q8_0,
        weight: &weight,
        rows: 2,
        cols: 64,
        x: &x,
        n: 2,
        y: &mut y_small,
        alpha: 1.0,
        beta: 0.0,
        scratch: &mut small,
    };
    assert_eq!(
        quantized_gemm(&mut args_small),
        Err(QuantError::LengthMismatch {
            dtype: DType::Q8_0,
            what: "scratch",
            expected: 64,
            got: 32,
        })
    );
    // F32 weights are rejected: the F32 GEMM is rci-kernels'.
    args.dtype = DType::F32;
    assert_eq!(
        quantized_gemm(&mut args),
        Err(QuantError::UnsupportedDtype {
            dtype: DType::F32,
            operation: "quantized_gemm",
        })
    );
    // Zero sizes are a no-op that still validates lengths:
    // zero rows means zero weight bytes.
    args.dtype = DType::Q8_0;
    args.rows = 0;
    args.weight = &[];
    args.y = &mut [];
    quantized_gemm(&mut args).unwrap();
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gemm_dispatch_selects_avx2_on_this_machine() {
    let features = FeatureSet::detect();
    assert!(features.has("avx2") && features.has("fma"));
    let mut rng = 0x6393_0002_u64;
    for (rows, cols, n) in [(1, 32, 1), (3, 96, 5), (4, 128, 9), (2, 64, 16)] {
        let wv: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
        let weight = encode_q8_0(&wv);
        let x: Vec<f32> = (0..cols * n).map(|_| rand_f32(&mut rng)).collect();
        let mut y_scalar = vec![0.25_f32; rows * n];
        let mut y_avx2 = y_scalar.clone();
        run_gemm(
            DType::Q8_0,
            &weight,
            rows,
            cols,
            &x,
            n,
            &mut y_scalar,
            1.5,
            0.5,
            &FeatureSet::empty(),
        );
        run_gemm(
            DType::Q8_0,
            &weight,
            rows,
            cols,
            &x,
            n,
            &mut y_avx2,
            1.5,
            0.5,
            &features,
        );
        assert_close_gemm(
            &y_avx2,
            &y_scalar.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
        // The public entry point takes the AVX2 path too.
        let mut y_public = vec![0.25_f32; rows * n];
        let mut scratch = vec![0.0_f32; cols];
        let mut args = QuantGemmArgs {
            dtype: DType::Q8_0,
            weight: &weight,
            rows,
            cols,
            x: &x,
            n,
            y: &mut y_public,
            alpha: 1.5,
            beta: 0.5,
            scratch: &mut scratch,
        };
        quantized_gemm(&mut args).unwrap();
        assert_close_gemm(
            &y_public,
            &y_scalar.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn gemm_dispatch_selects_neon_on_aarch64() {
    let features = FeatureSet::detect();
    assert!(features.has("neon"));
    let mut rng = 0x6393_0003_u64;
    for (rows, cols, n) in [(1, 32, 1), (3, 96, 5), (2, 64, 7)] {
        let wv: Vec<f32> = (0..rows * cols).map(|_| rand_f32(&mut rng)).collect();
        let weight = encode_q8_0(&wv);
        let x: Vec<f32> = (0..cols * n).map(|_| rand_f32(&mut rng)).collect();
        let mut y_scalar = vec![0.25_f32; rows * n];
        let mut y_neon = y_scalar.clone();
        run_gemm(
            DType::Q8_0,
            &weight,
            rows,
            cols,
            &x,
            n,
            &mut y_scalar,
            1.5,
            0.5,
            &FeatureSet::empty(),
        );
        run_gemm(
            DType::Q8_0,
            &weight,
            rows,
            cols,
            &x,
            n,
            &mut y_neon,
            1.5,
            0.5,
            &features,
        );
        assert_close_gemm(
            &y_neon,
            &y_scalar.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
    }
}
