//! Tensor descriptors for `rci-tensor`.
//!
//! A [`TensorDesc`] is the complete metadata needed to interpret a
//! byte range as a tensor: dtype, shape, strides, layout, alignment
//! and (for quantized types) block metadata. Every byte-length and
//! offset calculation uses checked arithmetic.

use serde::{Deserialize, Serialize};

use crate::dtype::{DType, QuantBlock};
use crate::error::TensorError;
use crate::shape::{TensorLayout, TensorShape, max_element_offset};

/// Maximum alignment a descriptor may require (one page).
pub const MAX_ALIGNMENT: usize = 4096;

/// Complete tensor metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDesc {
    pub dtype: DType,
    pub shape: TensorShape,
    pub strides: Vec<usize>,
    pub layout: TensorLayout,
    /// Required data alignment in bytes; a power of two, 1..=4096.
    pub alignment: usize,
}

impl TensorDesc {
    /// Validate an alignment value.
    ///
    /// # Errors
    ///
    /// [`TensorError::InvalidAlignment`] when it is not a power of
    /// two, is zero, or exceeds [`MAX_ALIGNMENT`].
    pub fn validate_alignment(alignment: usize) -> Result<(), TensorError> {
        if alignment == 0 || alignment > MAX_ALIGNMENT || !alignment.is_power_of_two() {
            return Err(TensorError::InvalidAlignment(alignment));
        }
        Ok(())
    }

    /// Contiguous (row-major) descriptor.
    ///
    /// # Errors
    ///
    /// Invalid alignment, shape overflow, or a quantized shape
    /// that is not a whole number of blocks.
    pub fn contiguous(
        dtype: DType,
        shape: TensorShape,
        alignment: usize,
    ) -> Result<Self, TensorError> {
        Self::validate_alignment(alignment)?;
        let strides = shape
            .contiguous_strides()
            .ok_or_else(|| TensorError::ShapeOverflow {
                shape: shape.dims().to_vec(),
            })?;
        let desc = Self {
            dtype,
            shape,
            strides,
            layout: TensorLayout::Contiguous,
            alignment,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Strided descriptor with explicit strides (in elements).
    /// Quantized dtypes are rejected here: strided quantized
    /// layouts are unsupported in this foundation.
    ///
    /// # Errors
    ///
    /// Invalid alignment, stride-rank mismatch, stride overflow,
    /// or a quantized dtype.
    pub fn strided(
        dtype: DType,
        shape: TensorShape,
        strides: Vec<usize>,
        alignment: usize,
    ) -> Result<Self, TensorError> {
        Self::validate_alignment(alignment)?;
        if dtype.is_quantized() {
            return Err(TensorError::QuantizedMustBeContiguous(dtype));
        }
        if strides.len() != shape.rank() {
            return Err(TensorError::StrideRankMismatch {
                expected: shape.rank(),
                got: strides.len(),
            });
        }
        let layout = match shape.contiguous_strides() {
            Some(contig) if contig == strides => TensorLayout::Contiguous,
            _ => TensorLayout::Strided,
        };
        let desc = Self {
            dtype,
            shape,
            strides,
            layout,
            alignment,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Validate the descriptor's internal consistency.
    ///
    /// # Errors
    ///
    /// Shape overflow, quantized shape mismatch, or stride overflow.
    pub fn validate(&self) -> Result<(), TensorError> {
        if self.strides.len() != self.shape.rank() {
            return Err(TensorError::StrideRankMismatch {
                expected: self.shape.rank(),
                got: self.strides.len(),
            });
        }
        let elements = self
            .shape
            .num_elements()
            .ok_or_else(|| TensorError::ShapeOverflow {
                shape: self.shape.dims().to_vec(),
            })?;
        if let Some(block) = self.dtype.quant_block() {
            if elements % block.elements_per_block != 0 {
                return Err(TensorError::QuantizedShapeMismatch {
                    elements,
                    block: block.elements_per_block,
                    dtype: self.dtype,
                });
            }
        }
        // Stride arithmetic must not overflow.
        if max_element_offset(&self.shape, &self.strides).is_none() {
            return Err(TensorError::StrideOverflow);
        }
        self.byte_length()
            .ok_or(TensorError::ByteLengthUncomputable)?;
        Ok(())
    }

    /// Number of elements, or `None` on overflow.
    #[must_use]
    pub fn num_elements(&self) -> Option<usize> {
        self.shape.num_elements()
    }

    /// Block metadata for quantized dtypes, `None` otherwise.
    #[must_use]
    pub fn quant_block(&self) -> Option<QuantBlock> {
        self.dtype.quant_block()
    }

    /// Whether the strides are exactly the contiguous strides.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.layout == TensorLayout::Contiguous
    }

    /// Required storage in bytes, or `None` if it cannot be
    /// computed (overflow or invalid shape).
    ///
    /// Contiguous: `num_elements * element_size` (or
    /// `num_blocks * block_bytes` for quantized types).
    /// Strided: `(max_element_offset + 1) * element_size`.
    /// Zero-element tensors require 0 bytes.
    #[must_use]
    pub fn byte_length(&self) -> Option<usize> {
        let elements = self.shape.num_elements()?;
        if elements == 0 {
            return Some(0);
        }
        if let Some(block) = self.dtype.quant_block() {
            if elements % block.elements_per_block != 0 {
                return None;
            }
            let blocks = elements / block.elements_per_block;
            return blocks.checked_mul(block.bytes_per_block);
        }
        let size = self.dtype.element_size_bytes()?;
        if self.is_contiguous() {
            return elements.checked_mul(size);
        }
        let max = max_element_offset(&self.shape, &self.strides)?;
        max.checked_add(1)?.checked_mul(size)
    }

    /// Element offset for multi-dimensional indices, or `None`
    /// when an index is out of bounds or the arithmetic overflows.
    /// Does not check the dtype.
    #[must_use]
    pub fn offset_for(&self, indices: &[usize]) -> Option<usize> {
        if indices.len() != self.shape.rank() {
            return None;
        }
        let mut offset = 0_usize;
        for (i, &index) in indices.iter().enumerate() {
            if index >= self.shape.dims()[i] {
                return None;
            }
            offset = offset.checked_add(index.checked_mul(self.strides[i])?)?;
        }
        Some(offset)
    }

    /// Byte offset for multi-dimensional indices.
    #[must_use]
    pub fn byte_offset_for(&self, indices: &[usize]) -> Option<usize> {
        let offset = self.offset_for(indices)?;
        if let Some(block) = self.dtype.quant_block() {
            // Quantized storage has no per-element byte offset;
            // only block-aligned offsets are meaningful.
            if offset % block.elements_per_block != 0 {
                return None;
            }
            let block_index = offset / block.elements_per_block;
            return block_index.checked_mul(block.bytes_per_block);
        }
        offset.checked_mul(self.dtype.element_size_bytes()?)
    }
}
