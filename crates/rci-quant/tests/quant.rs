//! Integration tests for `rci-quant`: hand-computed block fixtures,
//! truncated-input rejection, and quantized GEMV against a
//! dequantize-then-`rci_kernels::gemv` reference.

use half::f16;
use rci_kernels::FeatureSet;
use rci_quant::{
    QuantError, dequantize, dequantize_f16, dequantize_q4_0, dequantize_q8_0, encoded_bytes,
    quantized_gemv, quantized_gemv_with_features, row_bytes,
};
use rci_tensor::DType;

#[cfg(target_arch = "x86_64")]
use rci_quant::quantized_gemv_avx2;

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
