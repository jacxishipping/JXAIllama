//! Owned tensors for `rci-tensor`.
//!
//! An owned [`Tensor`] stores its bytes in an over-allocated
//! buffer so the data slice always starts at an address meeting
//! `desc.alignment`. Allocation is plain safe Rust (a `Vec<u8>`
//! plus a computed offset) — no `unsafe` code is used anywhere in
//! this crate.

use crate::desc::TensorDesc;
use crate::error::TensorError;
use crate::view::{TensorView, TensorViewMut};

/// Owned tensor: descriptor plus aligned storage.
#[derive(Debug)]
pub struct Tensor {
    desc: TensorDesc,
    buffer: Vec<u8>,
    offset: usize,
}

impl Clone for Tensor {
    /// Clone by copying the data into a fresh aligned
    /// allocation. A derived clone would copy the buffer
    /// and its offset verbatim, but the offset is only
    /// correct for the original allocation's base address —
    /// a reallocated clone can land misaligned and then
    /// fail view validation.
    fn clone(&self) -> Self {
        Self::from_bytes(self.desc.clone(), self.data().to_vec())
            .expect("owned tensor always satisfies its own descriptor")
    }
}

impl Tensor {
    /// Allocate a zero-filled tensor with the given descriptor.
    ///
    /// # Errors
    ///
    /// Descriptor validation or byte-length computation failure.
    pub fn zeros(desc: TensorDesc) -> Result<Self, TensorError> {
        desc.validate()?;
        let len = desc
            .byte_length()
            .ok_or(TensorError::ByteLengthUncomputable)?;
        let (buffer, offset) = aligned_alloc(len, desc.alignment);
        Ok(Self {
            desc,
            buffer,
            offset,
        })
    }

    /// Build a tensor from exact bytes, copying them into aligned
    /// storage. The byte vector must be exactly `desc.byte_length()`
    /// long.
    ///
    /// # Errors
    ///
    /// Descriptor validation or [`TensorError::ByteLengthMismatch`].
    pub fn from_bytes(desc: TensorDesc, bytes: Vec<u8>) -> Result<Self, TensorError> {
        desc.validate()?;
        let len = desc
            .byte_length()
            .ok_or(TensorError::ByteLengthUncomputable)?;
        if bytes.len() != len {
            return Err(TensorError::ByteLengthMismatch {
                expected: len,
                got: bytes.len(),
            });
        }
        let (mut buffer, offset) = aligned_alloc(len, desc.alignment);
        buffer[offset..offset + len].copy_from_slice(&bytes);
        Ok(Self {
            desc,
            buffer,
            offset,
        })
    }

    /// Descriptor for this tensor.
    #[must_use]
    pub fn desc(&self) -> &TensorDesc {
        &self.desc
    }

    /// Tensor data bytes.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        let len = self.desc.byte_length().unwrap_or(0);
        &self.buffer[self.offset..self.offset + len]
    }

    /// Mutable tensor data bytes.
    #[must_use]
    pub fn data_mut(&mut self) -> &mut [u8] {
        let len = self.desc.byte_length().unwrap_or(0);
        &mut self.buffer[self.offset..self.offset + len]
    }

    /// Immutable validated view of this tensor.
    #[must_use]
    pub fn view(&self) -> TensorView<'_> {
        TensorView::new(self.desc.clone(), self.data())
            .expect("owned tensor always satisfies its own descriptor")
    }

    /// Mutable validated view of this tensor.
    #[must_use]
    pub fn view_mut(&mut self) -> TensorViewMut<'_> {
        TensorViewMut::new(self.desc.clone(), self.data_mut())
            .expect("owned tensor always satisfies its own descriptor")
    }
}

/// Allocate `len` zero bytes such that the returned slice starts
/// at an address that is a multiple of `alignment`.
/// Returns `(buffer, offset)` where the data is `buffer[offset..]`.
fn aligned_alloc(len: usize, alignment: usize) -> (Vec<u8>, usize) {
    debug_assert!(alignment.is_power_of_two() && alignment >= 1);
    let alloc_len = len.saturating_add(alignment.saturating_sub(1));
    let buffer = vec![0_u8; alloc_len];
    let base = buffer.as_ptr() as usize;
    let offset = (alignment - (base % alignment)) % alignment;
    (buffer, offset)
}
