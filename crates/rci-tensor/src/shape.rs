//! Tensor shapes and strides for `rci-tensor`.
//!
//! All products use checked arithmetic. A shape whose element
//! count overflows `usize` is an error, never a wrapped value.

use serde::{Deserialize, Serialize};

use crate::error::TensorError;

/// Maximum supported rank. 8 is generous for transformer tensors
/// and bounds the metadata a model file can force us to allocate.
pub const MAX_RANK: usize = 8;

/// Tensor shape: dimensions in row-major order, e.g. `[rows, cols]`.
/// An empty shape `[]` is a scalar (one element).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorShape {
    dims: Vec<usize>,
}

impl TensorShape {
    /// Create a shape, rejecting ranks above [`MAX_RANK`].
    ///
    /// # Errors
    ///
    /// [`TensorError::RankTooLarge`] when `dims.len() > MAX_RANK`.
    pub fn new(dims: Vec<usize>) -> Result<Self, TensorError> {
        if dims.len() > MAX_RANK {
            return Err(TensorError::RankTooLarge { rank: dims.len() });
        }
        Ok(Self { dims })
    }

    /// Create a shape without validation. Only for tests and for
    /// code that has already validated the rank.
    #[must_use]
    pub fn new_unchecked(dims: Vec<usize>) -> Self {
        Self { dims }
    }

    /// Dimensions, row-major.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Rank (number of dimensions).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Total number of elements, or `None` if the product overflows.
    /// A zero-sized dimension gives 0, not an error.
    #[must_use]
    pub fn num_elements(&self) -> Option<usize> {
        self.dims
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
    }

    /// Row-major contiguous strides, in elements: the stride of
    /// the last dimension is 1, each earlier stride is the product
    /// of the dimensions after it. Returns `None` on overflow.
    #[must_use]
    pub fn contiguous_strides(&self) -> Option<Vec<usize>> {
        let mut strides = vec![0; self.dims.len()];
        let mut stride = 1_usize;
        for (i, &dim) in self.dims.iter().enumerate().rev() {
            strides[i] = stride;
            stride = stride.checked_mul(dim)?;
        }
        Some(strides)
    }
}

/// Memory layout of a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorLayout {
    /// Strides are exactly the row-major contiguous strides.
    Contiguous,
    /// Any other (validated) stride set, including broadcast
    /// strides of 0 and views into larger storage.
    Strided,
}

/// Compute the maximum element offset for a shape/stride pair:
/// `sum((dim - 1) * stride)`. Returns `None` on overflow, or
/// `Some(0)` for an empty (zero-element) shape.
#[must_use]
pub fn max_element_offset(shape: &TensorShape, strides: &[usize]) -> Option<usize> {
    if shape.num_elements()? == 0 {
        return Some(0);
    }
    let mut max = 0_usize;
    for (i, &dim) in shape.dims().iter().enumerate() {
        if dim == 0 {
            return Some(0);
        }
        let term = (dim - 1).checked_mul(strides[i])?;
        max = max.checked_add(term)?;
    }
    Some(max)
}
