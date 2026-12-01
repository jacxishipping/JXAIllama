//! Scratch workspaces for `rci-memory`.
//!
//! A [`Workspace`] is a fixed-size, bump-allocated scratch
//! buffer: allocations are cheap (a cursor advance), nothing
//! is freed individually, and [`Workspace::reset`] reclaims
//! everything at once — the pattern a single inference pass
//! needs for its activations.

use std::ops::Range;

use crate::buffer::{AlignedBuffer, align_up, check_alignment};
use crate::error::MemoryError;

/// A fixed-size scratch workspace.
#[derive(Debug)]
pub struct Workspace {
    buffer: AlignedBuffer,
    cursor: usize,
    peak_used: usize,
}

impl Workspace {
    /// Create a workspace of `capacity` bytes, aligned to
    /// `alignment`. Sub-allocations may request any alignment
    /// up to `alignment`.
    ///
    /// # Errors
    ///
    /// [`MemoryError::InvalidAlignment`] for a bad alignment,
    /// [`MemoryError::SizeOverflow`] for an overflowing size.
    pub fn new(capacity: usize, alignment: usize) -> Result<Self, MemoryError> {
        Ok(Self {
            buffer: AlignedBuffer::new(capacity, alignment)?,
            cursor: 0,
            peak_used: 0,
        })
    }

    /// Total capacity in bytes.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.buffer.len()
    }

    /// Bytes allocated since the last reset.
    #[must_use]
    pub fn used(&self) -> usize {
        self.cursor
    }

    /// Most bytes used at once since creation.
    #[must_use]
    pub fn peak_used(&self) -> usize {
        self.peak_used
    }

    /// Bytes still available.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.capacity() - self.cursor
    }

    /// Allocate `size` bytes at `alignment`, returning the
    /// byte range inside the workspace. The range's start is
    /// a multiple of `alignment` relative to the workspace
    /// base, which itself is aligned to the workspace
    /// alignment — so the returned slice is aligned in
    /// absolute terms when `alignment` is at most the
    /// workspace alignment.
    ///
    /// # Errors
    ///
    /// [`MemoryError::InvalidAlignment`] when `alignment`
    /// exceeds the workspace alignment,
    /// [`MemoryError::WorkspaceExhausted`] when the workspace
    /// has no room.
    pub fn alloc(&mut self, size: usize, alignment: usize) -> Result<Range<usize>, MemoryError> {
        check_alignment(alignment)?;
        if alignment > self.buffer.alignment() {
            return Err(MemoryError::InvalidAlignment(alignment));
        }
        let start = align_up(self.cursor, alignment);
        let end = start
            .checked_add(size)
            .ok_or(MemoryError::SizeOverflow(size))?;
        if end > self.capacity() {
            return Err(MemoryError::WorkspaceExhausted {
                requested: size,
                remaining: self.remaining(),
            });
        }
        self.cursor = end;
        self.peak_used = self.peak_used.max(end);
        Ok(start..end)
    }

    /// The bytes of a previously allocated range.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] when the range was not
    /// allocated (outside the used region).
    pub fn slice(&self, range: Range<usize>) -> Result<&[u8], MemoryError> {
        if range.start > range.end || range.end > self.cursor {
            return Err(MemoryError::OutOfBounds {
                start: range.start,
                end: range.end,
                len: self.cursor,
            });
        }
        Ok(&self.buffer.as_slice()[range])
    }

    /// The bytes of a previously allocated range, mutably.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] when the range was not
    /// allocated (outside the used region).
    pub fn slice_mut(&mut self, range: Range<usize>) -> Result<&mut [u8], MemoryError> {
        if range.start > range.end || range.end > self.cursor {
            return Err(MemoryError::OutOfBounds {
                start: range.start,
                end: range.end,
                len: self.cursor,
            });
        }
        Ok(&mut self.buffer.as_mut_slice()[range])
    }

    /// Reclaim all allocations at once. Peak usage is kept.
    pub fn reset(&mut self) {
        self.cursor = 0;
    }
}
