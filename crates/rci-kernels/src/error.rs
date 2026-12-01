//! Kernel errors for `rci-kernels`.

use thiserror::Error;

/// Errors from scalar kernel validation.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KernelError {
    /// An input slice is not the length the dimensions require.
    #[error("length mismatch for {what}: expected {expected} elements, got {got}")]
    LengthMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },

    /// Two inputs that must share a length do not.
    #[error("shape mismatch: {a} has {a_len} elements, {b} has {b_len}")]
    ShapeMismatch {
        a: &'static str,
        a_len: usize,
        b: &'static str,
        b_len: usize,
    },

    /// A dimension product overflows `usize`.
    #[error("dimension overflow for {0}")]
    DimensionOverflow(&'static str),

    /// A tensor argument is not the expected dtype or layout.
    #[error("tensor argument {what} is not a contiguous F32 tensor")]
    TensorArgument { what: &'static str },

    /// A selected kernel candidate has no implementation linked
    /// into this build.
    #[error("selected kernel has no implementation in this build")]
    Unavailable,

    /// A tensor argument does not have the expected shape.
    #[error("tensor argument {what} has shape {actual:?}, expected {expected:?}")]
    TensorShape {
        what: &'static str,
        actual: Vec<usize>,
        expected: Vec<usize>,
    },
}
