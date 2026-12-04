//! Memory errors for `rci-memory`.

use thiserror::Error;

/// Errors from memory operations. Resource errors are
/// controlled: they are values, never panics or aborts.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum MemoryError {
    /// An I/O error (file open, mmap, advise).
    #[error("I/O error: {0}")]
    Io(String),

    /// A requested byte range is outside the mapped file or buffer.
    #[error("range {start}..{end} is outside a region of {len} bytes")]
    OutOfBounds {
        start: usize,
        end: usize,
        len: usize,
    },

    /// An alignment is not a power of two, or exceeds the maximum.
    #[error("invalid alignment {0}: must be a power of two between 1 and 4096")]
    InvalidAlignment(usize),

    /// A size overflows `usize` when the allocation is rounded up.
    #[error("size {0} overflows when aligned")]
    SizeOverflow(usize),

    /// The workspace has no room for the requested allocation.
    #[error("workspace exhausted: requested {requested} bytes, {remaining} remaining")]
    WorkspaceExhausted { requested: usize, remaining: usize },

    /// A single arena allocation exceeds the maximum chunk size
    /// and cannot be satisfied as a dedicated chunk either.
    #[error("allocation of {0} bytes exceeds the maximum arena allocation")]
    AllocationTooLarge(usize),

    /// A model does not fit in the available memory.
    #[error("insufficient memory: need {required} bytes, {available} available")]
    InsufficientMemory { required: u64, available: u64 },

    /// A KV block pool cannot grow any further.
    #[error("KV block pool exhausted: capacity is {capacity} blocks")]
    BlockPoolExhausted { capacity: usize },

    /// A KV block pool was created with a zero block size or
    /// a zero capacity.
    #[error(
        "invalid KV block pool: block_floats {block_floats}, capacity {capacity} (both must be non-zero)"
    )]
    InvalidBlockPool {
        block_floats: usize,
        capacity: usize,
    },

    /// A KV block id is out of range or refers to a block
    /// that is already free.
    #[error("invalid KV block id {id}: out of range or already freed")]
    InvalidBlockId { id: usize },
}
