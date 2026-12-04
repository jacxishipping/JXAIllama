//! rci-quant: Quantization formats, block decoding, conversion.
//!
//! Scalar (reference) decoders for the ggml quantized formats used
//! by GGUF weights — Q8_0, Q4_0 — plus F16 and F32, and a quantized
//! GEMV that dequantizes one output row at a time into a caller
//! scratch buffer so a full-model F32 expansion is never needed.
//! The scalar path is the correctness oracle. M3 Slice 3 adds an
//! AVX2 Q8_0 GEMV ([`quantized_gemv_avx2`], x86-64 only),
//! dispatched from [`quantized_gemv`] when `avx2`+`fma` are usable
//! (see `gemv`); M3 Slice 4 adds a NEON Q8_0 GEMV
//! ([`quantized_gemv_q8_0_neon`], AArch64 only), dispatched from
//! [`quantized_gemv`] when `neon` is usable. Q4_0 stays scalar —
//! see the note in `gemv`. M4 adds quantized dot products
//! ([`quantized_dot`], [`quantized_dot_f32`]) and a quantized
//! GEMM ([`quantized_gemm`]), all with the same dispatch shape.

pub mod decode;
pub mod descriptor;
pub mod dot;
pub mod error;
pub mod gemm;
pub mod gemv;
#[cfg(target_arch = "aarch64")]
pub mod neon;

pub use decode::{
    BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, dequantize, dequantize_f16, dequantize_f32,
    dequantize_q4_0, dequantize_q8_0, encoded_bytes, row_bytes,
};
pub use descriptor::{QuantDescriptor, ValueEncoding, descriptor, descriptor_or_error};
pub use dot::{
    quantized_dot, quantized_dot_f32, quantized_dot_f32_with_features, quantized_dot_with_features,
};
pub use error::QuantError;
pub use gemm::{QuantGemmArgs, quantized_gemm, quantized_gemm_with_features};
#[cfg(target_arch = "x86_64")]
pub use gemm::{gemm_q8_0_avx2_tiled, gemm_q8_0_avx512};
#[cfg(target_arch = "x86_64")]
pub use gemv::quantized_gemv_avx2;
pub use gemv::{quantized_gemv, quantized_gemv_with_features};
#[cfg(target_arch = "aarch64")]
pub use neon::quantized_gemv_q8_0_neon;
