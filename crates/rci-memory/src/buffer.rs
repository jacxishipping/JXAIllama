//! Aligned owned buffers for `rci-memory`.
//!
//! An [`AlignedBuffer`] is a zero-filled byte allocation whose
//! first byte sits at the requested alignment. It is built by
//! over-allocating a `Vec<u8>` and starting at an aligned
//! offset inside it — safe Rust only, no `unsafe` code.

use crate::error::MemoryError;

/// Maximum supported alignment (matches `rci-tensor`).
pub const MAX_ALIGNMENT: usize = 4096;

/// Validate an alignment: a power of two between 1 and 4096.
///
/// # Errors
///
/// [`MemoryError::InvalidAlignment`] for 0, non-powers of two,
/// or values above 4096.
pub fn check_alignment(alignment: usize) -> Result<(), MemoryError> {
    if alignment == 0 || alignment > MAX_ALIGNMENT || !alignment.is_power_of_two() {
        return Err(MemoryError::InvalidAlignment(alignment));
    }
    Ok(())
}

/// Round `value` up to a multiple of `alignment` (which must
/// already have passed [`check_alignment`]).
#[must_use]
pub fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

/// An owned, zero-filled buffer aligned to `alignment`.
#[derive(Debug)]
pub struct AlignedBuffer {
    storage: Vec<u8>,
    offset: usize,
    len: usize,
    alignment: usize,
}

impl AlignedBuffer {
    /// Allocate `size` zeroed bytes aligned to `alignment`.
    ///
    /// # Errors
    ///
    /// [`MemoryError::InvalidAlignment`] for a bad alignment,
    /// [`MemoryError::SizeOverflow`] if the rounded-up size
    /// overflows `usize`.
    pub fn new(size: usize, alignment: usize) -> Result<Self, MemoryError> {
        check_alignment(alignment)?;
        let capacity = size
            .checked_add(alignment - 1)
            .ok_or(MemoryError::SizeOverflow(size))?;
        let capacity = capacity.max(alignment);
        let storage = vec![0_u8; capacity];
        let base = storage.as_ptr() as usize;
        let offset = align_up(base, alignment) - base;
        Ok(Self {
            storage,
            offset,
            len: size,
            alignment,
        })
    }

    /// Length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The alignment of the first byte.
    #[must_use]
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// The whole buffer as a byte slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.storage[self.offset..self.offset + self.len]
    }

    /// The whole buffer as a mutable byte slice.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.storage[self.offset..self.offset + self.len]
    }

    /// Address of the first byte.
    #[must_use]
    pub fn address(&self) -> usize {
        self.storage.as_ptr() as usize + self.offset
    }
}
