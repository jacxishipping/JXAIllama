//! `rci-kernels`: scalar and architecture-specific kernels.
//!
//! Sprint 01, Day 4. This crate is the scalar reference backend:
//! every function here is the correctness oracle that optimized
//! (SIMD / quantized) kernels are validated against in M3–M5.
//! Accumulation is sequential and deterministic; SIMD results may
//! differ in accumulation order within the test plan's tolerances.
//!
//! M3 adds AVX2 kernels in [`avx2`] (x86-64 only), AVX-512
//! GEMM in [`avx512`] (x86-64 only), and NEON
//! kernels in [`neon`] (AArch64 only), which use audited
//! `unsafe` blocks — see `docs/UNSAFE_POLICY.md`.
//! All other modules in this crate are safe Rust.

#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
pub mod elementwise;
pub mod error;
pub mod gemm;
#[cfg(target_arch = "aarch64")]
pub mod neon;
pub mod reduce;
pub mod registry;
pub mod rmsnorm;

#[cfg(target_arch = "x86_64")]
pub use avx2::{dot_avx2, gemm_avx2, gemv_avx2, rmsnorm_avx2};
#[cfg(target_arch = "x86_64")]
pub use avx512::gemm_avx512;
pub use elementwise::{add, add_in_place, mul, scale, sigmoid, silu, silu_mul};
pub use error::KernelError;
pub use gemm::{GemmDims, gemm, gemm_tensors, gemv};
#[cfg(target_arch = "aarch64")]
pub use neon::{dot_neon, gemm_neon, gemv_neon, rmsnorm_neon};
pub use reduce::{dot, mean, sum};
pub use registry::{
    FeatureSet, GemmCall, GemvCall, KernelBackend, KernelCandidate, KernelOp, Registry,
    SelectionEntry, SelectionReport,
};
pub use rmsnorm::{rmsnorm, rmsnorm_rows};
