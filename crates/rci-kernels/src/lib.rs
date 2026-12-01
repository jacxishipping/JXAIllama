//! `rci-kernels`: scalar and architecture-specific kernels.
//!
//! Sprint 01, Day 4. This crate is the scalar reference backend:
//! every function here is the correctness oracle that optimized
//! (SIMD / quantized) kernels are validated against in M3–M5.
//! Accumulation is sequential and deterministic; SIMD results may
//! differ in accumulation order within the test plan's tolerances.
//!
//! No `unsafe` code in this crate.

pub mod elementwise;
pub mod error;
pub mod gemm;
pub mod reduce;
pub mod registry;
pub mod rmsnorm;

pub use elementwise::{add, add_in_place, mul, scale, sigmoid, silu};
pub use error::KernelError;
pub use gemm::{GemmDims, gemm, gemm_tensors, gemv};
pub use reduce::{dot, mean, sum};
pub use registry::{
    FeatureSet, GemmCall, GemvCall, KernelBackend, KernelCandidate, KernelOp, Registry,
    SelectionEntry, SelectionReport,
};
pub use rmsnorm::{rmsnorm, rmsnorm_rows};
