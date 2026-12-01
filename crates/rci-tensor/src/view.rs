//! Validated tensor views for `rci-tensor`.
//!
//! A view borrows a byte slice and a [`TensorDesc`]. Construction
//! validates byte length and pointer alignment; every access is
//! bounds-checked against the descriptor. Packed quantized blocks
//! are exposed as blocks, never as plain element slices.

use bytemuck::{Pod, try_cast_slice, try_from_bytes};
use half::{bf16, f16};

use crate::desc::TensorDesc;
use crate::dtype::DType;
use crate::error::TensorError;

/// Immutable validated view over borrowed bytes.
#[derive(Clone, Debug)]
pub struct TensorView<'a> {
    desc: TensorDesc,
    bytes: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// Create a view. The byte slice must be at least
    /// `desc.byte_length()` long and its pointer must meet
    /// `desc.alignment`.
    ///
    /// # Errors
    ///
    /// [`TensorError::ByteLengthMismatch`], [`TensorError::Misaligned`]
    /// or a descriptor validation error.
    pub fn new(desc: TensorDesc, bytes: &'a [u8]) -> Result<Self, TensorError> {
        desc.validate()?;
        let required = desc
            .byte_length()
            .ok_or(TensorError::ByteLengthUncomputable)?;
        if bytes.len() < required {
            return Err(TensorError::ByteLengthMismatch {
                expected: required,
                got: bytes.len(),
            });
        }
        if !bytes.is_empty() && !(bytes.as_ptr() as usize).is_multiple_of(desc.alignment) {
            return Err(TensorError::Misaligned {
                required: desc.alignment,
            });
        }
        Ok(Self { desc, bytes })
    }

    /// Descriptor for this view.
    #[must_use]
    pub fn desc(&self) -> &TensorDesc {
        &self.desc
    }

    /// Underlying bytes (at least `desc.byte_length()` long).
    #[must_use]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Typed contiguous slice, or `None` when the dtype, layout
    /// or alignment does not allow it.
    fn typed_slice<T: Pod>(&self, dtype: DType) -> Option<&'a [T]> {
        if self.desc.dtype != dtype || !self.desc.is_contiguous() {
            return None;
        }
        let len = self.desc.byte_length()?;
        try_cast_slice(&self.bytes[..len]).ok()
    }

    /// F32 elements, or `None` for other dtypes / strided tensors.
    #[must_use]
    pub fn as_f32_slice(&self) -> Option<&'a [f32]> {
        self.typed_slice(DType::F32)
    }

    /// F16 elements, or `None` for other dtypes / strided tensors.
    #[must_use]
    pub fn as_f16_slice(&self) -> Option<&'a [f16]> {
        self.typed_slice(DType::F16)
    }

    /// BF16 elements, or `None` for other dtypes / strided tensors.
    #[must_use]
    pub fn as_bf16_slice(&self) -> Option<&'a [bf16]> {
        self.typed_slice(DType::Bf16)
    }

    /// I32 elements, or `None` for other dtypes / strided tensors.
    #[must_use]
    pub fn as_i32_slice(&self) -> Option<&'a [i32]> {
        self.typed_slice(DType::I32)
    }

    /// Raw bytes of one element at `indices`, or `None` when out
    /// of bounds. Quantized tensors return `None` here — use
    /// [`TensorView::quant_block_bytes`] instead.
    #[must_use]
    pub fn element_bytes(&self, indices: &[usize]) -> Option<&'a [u8]> {
        if self.desc.dtype.is_quantized() {
            return None;
        }
        let byte_offset = self.desc.byte_offset_for(indices)?;
        let size = self.desc.dtype.element_size_bytes()?;
        self.bytes.get(byte_offset..byte_offset + size)
    }

    /// One F32 element, or `None` when out of bounds / wrong dtype.
    #[must_use]
    pub fn get_f32(&self, indices: &[usize]) -> Option<f32> {
        if self.desc.dtype != DType::F32 {
            return None;
        }
        let bytes = self.element_bytes(indices)?;
        try_from_bytes::<f32>(bytes).ok().copied()
    }

    /// Raw bytes of one quantized block, or `None` when the dtype
    /// is not quantized or the block index is out of range.
    #[must_use]
    pub fn quant_block_bytes(&self, block_index: usize) -> Option<&'a [u8]> {
        let block = self.desc.dtype.quant_block()?;
        let start = block_index.checked_mul(block.bytes_per_block)?;
        self.bytes.get(start..start + block.bytes_per_block)
    }
}

/// Mutable validated view over borrowed bytes.
#[derive(Debug)]
pub struct TensorViewMut<'a> {
    desc: TensorDesc,
    bytes: &'a mut [u8],
}

impl<'a> TensorViewMut<'a> {
    /// Create a mutable view, with the same validation as
    /// [`TensorView::new`].
    ///
    /// # Errors
    ///
    /// [`TensorError::ByteLengthMismatch`], [`TensorError::Misaligned`]
    /// or a descriptor validation error.
    pub fn new(desc: TensorDesc, bytes: &'a mut [u8]) -> Result<Self, TensorError> {
        desc.validate()?;
        let required = desc
            .byte_length()
            .ok_or(TensorError::ByteLengthUncomputable)?;
        if bytes.len() < required {
            return Err(TensorError::ByteLengthMismatch {
                expected: required,
                got: bytes.len(),
            });
        }
        if !bytes.is_empty() && !(bytes.as_ptr() as usize).is_multiple_of(desc.alignment) {
            return Err(TensorError::Misaligned {
                required: desc.alignment,
            });
        }
        Ok(Self { desc, bytes })
    }

    /// Descriptor for this view.
    #[must_use]
    pub fn desc(&self) -> &TensorDesc {
        &self.desc
    }

    /// Immutable reborrow as a [`TensorView`].
    #[must_use]
    pub fn as_view(&self) -> TensorView<'_> {
        TensorView {
            desc: self.desc.clone(),
            bytes: self.bytes,
        }
    }

    /// Mutable F32 slice, or `None` for other dtypes / strided tensors.
    #[must_use]
    pub fn as_f32_mut_slice(&mut self) -> Option<&mut [f32]> {
        if self.desc.dtype != DType::F32 || !self.desc.is_contiguous() {
            return None;
        }
        let len = self.desc.byte_length()?;
        bytemuck::try_cast_slice_mut(&mut self.bytes[..len]).ok()
    }

    /// Set one F32 element. Returns `false` when out of bounds or
    /// the dtype is not F32.
    pub fn set_f32(&mut self, indices: &[usize], value: f32) -> bool {
        if self.desc.dtype != DType::F32 {
            return false;
        }
        let Some(byte_offset) = self.desc.byte_offset_for(indices) else {
            return false;
        };
        let Some(size) = self.desc.dtype.element_size_bytes() else {
            return false;
        };
        let Some(slot) = self.bytes.get_mut(byte_offset..byte_offset + size) else {
            return false;
        };
        slot.copy_from_slice(&value.to_ne_bytes());
        true
    }
}
