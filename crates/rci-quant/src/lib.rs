//! rci-quant: Quantization formats, block decoding, conversion.
//!
//! Scalar (reference) decoders for the ggml quantized formats used
//! by GGUF weights — Q8_0, Q4_0 — plus F16 and F32, and a quantized
//! GEMV that dequantizes one output row at a time into a caller
//! scratch buffer so a full-model F32 expansion is never needed.
//! No SIMD here (M3); the scalar path is the correctness oracle.

pub mod decode;
pub mod error;
pub mod gemv;

pub use decode::{
    BLOCK_ELEMENTS, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, dequantize, dequantize_f16, dequantize_f32,
    dequantize_q4_0, dequantize_q8_0, encoded_bytes, row_bytes,
};
pub use error::QuantError;
pub use gemv::quantized_gemv;
