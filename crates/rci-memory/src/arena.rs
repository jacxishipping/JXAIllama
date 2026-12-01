//! Arena prototype for `rci-memory`.
//!
//! An [`Arena`] hands out long-lived allocations that are
//! never freed individually; everything is reclaimed when
//! the arena is dropped. Allocations are addressed by
//! [`ArenaHandle`], a stable (chunk, offset, length) triple,
//! so handles stay valid as the arena grows.
//!
//! This is a prototype for the runtime's allocator (M2). It
//! is deliberately simple: chunks start at 64 KiB and double
//! up to 16 MiB; a single allocation larger than a chunk gets
//! its own dedicated chunk.

use crate::buffer::{AlignedBuffer, align_up, check_alignment};
use crate::error::MemoryError;

/// First chunk size: 64 KiB.
pub const ARENA_FIRST_CHUNK: usize = 64 * 1024;
/// Largest chunk size: 16 MiB.
pub const ARENA_MAX_CHUNK: usize = 16 * 1024 * 1024;

/// A handle to one arena allocation. Stable across growth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArenaHandle {
    /// Index of the chunk holding the allocation.
    pub chunk: usize,
    /// Byte offset inside the chunk.
    pub offset: usize,
    /// Length in bytes.
    pub len: usize,
}

/// A chunked bump arena.
#[derive(Debug)]
pub struct Arena {
    chunks: Vec<AlignedBuffer>,
    cursors: Vec<usize>,
    allocated_bytes: usize,
    alignment: usize,
}

impl Arena {
    /// Create an empty arena. Chunks are aligned to
    /// `alignment` (1..=4096, power of two).
    ///
    /// # Errors
    ///
    /// [`MemoryError::InvalidAlignment`] for a bad alignment.
    pub fn new(alignment: usize) -> Result<Self, MemoryError> {
        check_alignment(alignment)?;
        Ok(Self {
            chunks: Vec::new(),
            cursors: Vec::new(),
            allocated_bytes: 0,
            alignment,
        })
    }

    /// Number of chunks allocated so far.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Total bytes in all chunks (capacity, not usage).
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.chunks.iter().map(AlignedBuffer::len).sum()
    }

    /// Total bytes handed out to allocations.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    fn new_chunk(&mut self, size: usize) -> Result<usize, MemoryError> {
        let buffer = AlignedBuffer::new(size, self.alignment)?;
        self.chunks.push(buffer);
        self.cursors.push(0);
        Ok(self.chunks.len() - 1)
    }

    /// Allocate `size` bytes at `alignment`, returning a
    /// handle. `alignment` must be at most the arena's chunk
    /// alignment.
    ///
    /// # Errors
    ///
    /// [`MemoryError::InvalidAlignment`] for a bad or too
    /// large alignment, [`MemoryError::AllocationTooLarge`]
    /// when the request cannot be satisfied.
    pub fn alloc(&mut self, size: usize, alignment: usize) -> Result<ArenaHandle, MemoryError> {
        check_alignment(alignment)?;
        if alignment > self.alignment {
            return Err(MemoryError::InvalidAlignment(alignment));
        }
        if size.checked_add(alignment.saturating_sub(1)).is_none() {
            return Err(MemoryError::AllocationTooLarge(size));
        }
        // Try the current chunk first.
        if let Some(last) = self.chunks.len().checked_sub(1) {
            let cursor = self.cursors[last];
            let start = align_up(cursor, alignment);
            if let Some(end) = start.checked_add(size) {
                if end <= self.chunks[last].len() {
                    self.cursors[last] = end;
                    self.allocated_bytes += size;
                    return Ok(ArenaHandle {
                        chunk: last,
                        offset: start,
                        len: size,
                    });
                }
            }
        }
        // Need a new chunk: doubling, capped, or dedicated.
        let next_size = if size > ARENA_MAX_CHUNK {
            size
        } else if self.chunks.is_empty() {
            ARENA_FIRST_CHUNK.max(size)
        } else {
            let doubled = self
                .chunks
                .last()
                .map_or(ARENA_FIRST_CHUNK, AlignedBuffer::len)
                * 2;
            doubled.min(ARENA_MAX_CHUNK).max(size)
        };
        let chunk = self.new_chunk(next_size)?;
        let start = align_up(0, alignment);
        let end = start + size;
        if end > next_size {
            return Err(MemoryError::AllocationTooLarge(size));
        }
        self.cursors[chunk] = end;
        self.allocated_bytes += size;
        Ok(ArenaHandle {
            chunk,
            offset: start,
            len: size,
        })
    }

    /// The bytes of an allocation, or `None` for a handle
    /// that does not belong to this arena.
    #[must_use]
    pub fn get(&self, handle: ArenaHandle) -> Option<&[u8]> {
        let chunk = self.chunks.get(handle.chunk)?;
        if handle.offset + handle.len > chunk.len() {
            return None;
        }
        Some(&chunk.as_slice()[handle.offset..handle.offset + handle.len])
    }

    /// The bytes of an allocation, mutably, or `None` for a
    /// handle that does not belong to this arena.
    #[must_use]
    pub fn get_mut(&mut self, handle: ArenaHandle) -> Option<&mut [u8]> {
        let chunk = self.chunks.get_mut(handle.chunk)?;
        if handle.offset + handle.len > chunk.len() {
            return None;
        }
        Some(&mut chunk.as_mut_slice()[handle.offset..handle.offset + handle.len])
    }
}
