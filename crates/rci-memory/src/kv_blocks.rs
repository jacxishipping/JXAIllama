//! Fixed-size KV cache block pool (M6 Slice 1).
//!
//! A [`KvBlockPool`] owns blocks of F32 storage, each holding
//! [`KV_BLOCK_POSITIONS`] positions of one layer's K or V rows
//! (all KV heads). Blocks are allocated lazily — a pool with a
//! large capacity costs nothing until blocks are actually taken —
//! and returned to a free list on `free`, so a session that only
//! ever holds 512 tokens never allocates the blocks for the
//! remaining context.
//!
//! Exhaustion is a controlled error
//! ([`MemoryError::BlockPoolExhausted`]), never a panic. A block
//! id is only valid while the block is live: freeing a block
//! twice or reading a freed block is an error, not a silent
//! use-after-free.

use crate::error::MemoryError;

/// Positions held by one KV block. 16 positions × 256 floats
/// (TinyLlama's kv_heads × head_dim) × 4 bytes = 16 KiB per
/// block per layer.
pub const KV_BLOCK_POSITIONS: usize = 16;

/// Opaque handle for one live block. Only the pool that issued
/// it can resolve it; ids are never reused while live.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockId(pub(crate) u32);

/// A lazily-grown pool of fixed-size F32 blocks.
#[derive(Debug)]
pub struct KvBlockPool {
    /// Floats per block (`KV_BLOCK_POSITIONS * kv_heads *
    /// head_dim`, fixed at construction).
    block_floats: usize,
    /// Maximum number of blocks this pool will ever hold.
    capacity: usize,
    /// All blocks ever allocated, indexed by [`BlockId`]. A
    /// block's storage is zeroed when it is (re-)allocated, so
    /// no stale data is ever observable.
    blocks: Vec<Box<[f32]>>,
    /// Whether each block in `blocks` is currently live.
    in_use: Vec<bool>,
    /// Free-list stack of block ids (indices into `blocks`).
    free: Vec<u32>,
    /// Live blocks right now.
    live: usize,
    /// Peak live blocks since construction.
    peak: usize,
}

impl KvBlockPool {
    /// Create a pool for blocks of `block_floats` F32 with at
    /// most `capacity` blocks. Nothing is allocated yet.
    ///
    /// Errors with [`MemoryError::InvalidBlockPool`] when
    /// `block_floats` or `capacity` is zero, and with
    /// [`MemoryError::SizeOverflow`] when the total capacity
    /// (`block_floats * capacity` floats, or its byte size)
    /// overflows `usize`.
    pub fn new(block_floats: usize, capacity: usize) -> Result<Self, MemoryError> {
        if block_floats == 0 || capacity == 0 {
            return Err(MemoryError::InvalidBlockPool {
                block_floats,
                capacity,
            });
        }
        let _total_floats = block_floats
            .checked_mul(capacity)
            .ok_or(MemoryError::SizeOverflow(
                block_floats.saturating_mul(capacity),
            ))?;
        // Byte size of the whole pool, for the admission story.
        let _total_bytes = _total_floats
            .checked_mul(size_of::<f32>())
            .ok_or(MemoryError::SizeOverflow(block_floats))?;
        Ok(Self {
            block_floats,
            capacity,
            blocks: Vec::new(),
            in_use: Vec::new(),
            free: Vec::new(),
            live: 0,
            peak: 0,
        })
    }

    /// Floats per block.
    #[must_use]
    pub fn block_floats(&self) -> usize {
        self.block_floats
    }

    /// Maximum number of blocks.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Live (allocated, not freed) blocks right now.
    #[must_use]
    pub fn allocated(&self) -> usize {
        self.live
    }

    /// Blocks available without growing the pool (free-list
    /// entries plus unallocated capacity).
    #[must_use]
    pub fn free_count(&self) -> usize {
        self.free.len() + (self.capacity - self.blocks.len())
    }

    /// Peak live blocks since construction.
    #[must_use]
    pub fn peak(&self) -> usize {
        self.peak
    }

    /// Take a block. Reuses a freed block when one is
    /// available, otherwise grows the pool up to `capacity`.
    /// The returned block is zeroed.
    ///
    /// Errors with [`MemoryError::BlockPoolExhausted`] when
    /// the pool is at capacity with nothing free.
    pub fn allocate(&mut self) -> Result<BlockId, MemoryError> {
        if let Some(id) = self.free.pop() {
            self.in_use[id as usize] = true;
            self.live += 1;
            self.peak = self.peak.max(self.live);
            // Zero on reuse: a freed block's stale data must
            // never be observable.
            self.blocks[id as usize].fill(0.0);
            return Ok(BlockId(id));
        }
        if self.blocks.len() >= self.capacity {
            return Err(MemoryError::BlockPoolExhausted {
                capacity: self.capacity,
            });
        }
        let id = self.blocks.len() as u32;
        self.blocks
            .push(vec![0.0; self.block_floats].into_boxed_slice());
        self.in_use.push(true);
        self.live += 1;
        self.peak = self.peak.max(self.live);
        Ok(BlockId(id))
    }

    /// Return a block to the pool. Errors with
    /// [`MemoryError::InvalidBlockId`] for an out-of-range id
    /// or a block that is already free.
    pub fn free(&mut self, id: BlockId) -> Result<(), MemoryError> {
        let idx = id.0 as usize;
        if idx >= self.blocks.len() || !self.in_use[idx] {
            return Err(MemoryError::InvalidBlockId { id: id.0 as usize });
        }
        self.in_use[idx] = false;
        self.free.push(id.0);
        self.live -= 1;
        Ok(())
    }

    /// A block's storage, or `None` for an out-of-range id or
    /// a freed block.
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&[f32]> {
        let idx = id.0 as usize;
        if idx < self.blocks.len() && self.in_use[idx] {
            Some(&self.blocks[idx])
        } else {
            None
        }
    }

    /// A block's storage mutably, or `None` for an
    /// out-of-range id or a freed block.
    #[must_use]
    pub fn block_mut(&mut self, id: BlockId) -> Option<&mut [f32]> {
        let idx = id.0 as usize;
        if idx < self.blocks.len() && self.in_use[idx] {
            Some(&mut self.blocks[idx])
        } else {
            None
        }
    }
}
