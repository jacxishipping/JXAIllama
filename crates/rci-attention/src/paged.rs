//! Paged KV cache (M6 Slice 1).
//!
//! A [`PagedKvCache`] holds the same per-layer K/V rows as
//! [`KvCache`](super::KvCache), but in fixed-size blocks of
//! [`KV_BLOCK_POSITIONS`] positions taken from a shared
//! [`KvBlockPool`]. Blocks are allocated lazily, on append,
//! and returned to the pool on [`PagedKvCache::reset`], so a
//! session's KV memory grows with its actual length instead
//! of being a full `max_seq` allocation per layer up front.
//!
//! Within a block the layout is the same as [`KvCache`](super::KvCache):
//! position `p` (local to the block), head `h` starts at
//! `((p * kv_heads) + h) * head_dim`. Attention over a paged
//! cache processes one block at a time with
//! [`attend_blocked_into`](super::attend_blocked_into),
//! resuming one [`OnlineSoftmax`](super::OnlineSoftmax)
//! state across the blocks — no gather copy, no
//! materialized score vector.

use rci_core::EngineError;
use rci_memory::{BlockId, KV_BLOCK_POSITIONS, KvBlockPool};

/// Per-layer key/value storage in fixed-size blocks.
///
/// The append contract matches [`KvCache`](super::KvCache):
/// appends must be in increasing position order per layer
/// with no gaps, and appends past `max_seq` are errors.
/// The only new failure is pool exhaustion: when the shared
/// pool is at capacity, `append` returns a controlled
/// [`EngineError::ExecutionFailed`] instead of allocating
/// (the pool's [`MemoryError::BlockPoolExhausted`] is the
/// reason).
#[derive(Debug)]
pub struct PagedKvCache {
    layers: usize,
    max_seq: usize,
    kv_heads: usize,
    head_dim: usize,
    /// Floats per block: `KV_BLOCK_POSITIONS * kv_heads *
    /// head_dim`.
    block_floats: usize,
    /// Blocks per layer in the worst case
    /// (`ceil(max_seq / KV_BLOCK_POSITIONS)`).
    blocks_per_layer: usize,
    /// The shared pool. K and V blocks come from the same
    /// pool (a block is just floats); the capacity bounds
    /// the session's total KV memory.
    pool: KvBlockPool,
    /// `k_blocks[layer][b]` is the block holding positions
    /// `[b * 16, (b + 1) * 16)` of layer `layer`'s K rows.
    k_blocks: Vec<Vec<BlockId>>,
    /// Same for V.
    v_blocks: Vec<Vec<BlockId>>,
    /// `filled[layer]` is the highest appended position + 1.
    filled: Vec<usize>,
}

impl PagedKvCache {
    /// Create an empty paged cache.
    ///
    /// `max_blocks` is the pool capacity: the maximum number
    /// of blocks (K and V together, all layers) this cache
    /// will ever hold. It must be at least 1; a cache whose
    /// capacity is smaller than the worst case
    /// (`layers * ceil(max_seq / 16) * 2`) still works, but
    /// appends past the capacity fail with a controlled
    /// error instead of growing.
    ///
    /// Errors with [`EngineError::InvalidShape`] when any
    /// dimension is zero, when the per-block size
    /// overflows `usize`, or when `max_blocks` is zero.
    pub fn new(
        layers: usize,
        max_seq: usize,
        kv_heads: usize,
        head_dim: usize,
        max_blocks: usize,
    ) -> Result<Self, EngineError> {
        if layers == 0 || max_seq == 0 || kv_heads == 0 || head_dim == 0 {
            return Err(EngineError::InvalidShape {
                what: "PagedKvCache".to_string(),
                shape: vec![layers, max_seq, kv_heads, head_dim],
                reason: "layers, max_seq, kv_heads and head_dim must all be non-zero".to_string(),
            });
        }
        if max_blocks == 0 {
            return Err(EngineError::InvalidShape {
                what: "PagedKvCache".to_string(),
                shape: vec![max_blocks],
                reason: "max_blocks must be non-zero: a cache with no blocks can hold nothing"
                    .to_string(),
            });
        }
        let block_floats = KV_BLOCK_POSITIONS
            .checked_mul(kv_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| EngineError::InvalidShape {
                what: "PagedKvCache".to_string(),
                shape: vec![kv_heads, head_dim],
                reason: "per-block size KV_BLOCK_POSITIONS * kv_heads * head_dim overflows usize"
                    .to_string(),
            })?;
        let blocks_per_layer = max_seq.div_ceil(KV_BLOCK_POSITIONS);
        let pool =
            KvBlockPool::new(block_floats, max_blocks).map_err(|e| EngineError::InvalidShape {
                what: "PagedKvCache".to_string(),
                shape: vec![block_floats, max_blocks],
                reason: e.to_string(),
            })?;
        Ok(Self {
            layers,
            max_seq,
            kv_heads,
            head_dim,
            block_floats,
            blocks_per_layer,
            pool,
            k_blocks: vec![Vec::new(); layers],
            v_blocks: vec![Vec::new(); layers],
            filled: vec![0; layers],
        })
    }

    /// Worst-case blocks for a full cache, for admission
    /// (Slice 2): `layers * ceil(max_seq / 16) * 2` (K and
    /// V). Checked arithmetic; `None` on overflow.
    #[must_use]
    pub fn worst_case_blocks(&self) -> Option<usize> {
        self.layers
            .checked_mul(self.blocks_per_layer)
            .and_then(|n| n.checked_mul(2))
    }

    /// Append one position's K and V for one layer. Same
    /// contract as [`KvCache::append`](super::KvCache::append).
    pub fn append(
        &mut self,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), EngineError> {
        if layer >= self.layers {
            return Err(EngineError::InvalidShape {
                what: "PagedKvCache::append".to_string(),
                shape: vec![layer, pos],
                reason: format!(
                    "layer {layer} out of range: cache has {} layers",
                    self.layers
                ),
            });
        }
        if pos >= self.max_seq {
            return Err(EngineError::InvalidShape {
                what: "PagedKvCache::append".to_string(),
                shape: vec![layer, pos],
                reason: format!("position {pos} out of range: max_seq is {}", self.max_seq),
            });
        }
        let expected = self.kv_heads * self.head_dim;
        if k.len() != expected || v.len() != expected {
            return Err(EngineError::InvalidShape {
                what: "PagedKvCache::append".to_string(),
                shape: vec![k.len(), v.len()],
                reason: format!("k and v must each have length kv_heads * head_dim = {expected}"),
            });
        }
        if pos != self.filled[layer] {
            return Err(EngineError::InvalidShape {
                what: "PagedKvCache::append".to_string(),
                shape: vec![layer, pos],
                reason: format!(
                    "positions must be appended in order with no gaps: next position for layer {layer} is {}, got {pos}",
                    self.filled[layer]
                ),
            });
        }
        let block_idx = pos / KV_BLOCK_POSITIONS;
        let offset_in_block = (pos % KV_BLOCK_POSITIONS) * expected;
        // A new block is needed when this is the first
        // position of a block we have not allocated yet.
        // Allocate K first, then V: if the V allocation
        // fails (pool exhausted) the K block stays allocated
        // for this layer — it is freed on `reset` and the
        // append is reported as failed, so no position is
        // half-visible (filled is only advanced below).
        if block_idx == self.k_blocks[layer].len() {
            let k_id = self
                .pool
                .allocate()
                .map_err(|e| EngineError::ExecutionFailed {
                    op: format!("PagedKvCache::append layer {layer} position {pos}"),
                    reason: e.to_string(),
                })?;
            self.k_blocks[layer].push(k_id);
        }
        if block_idx == self.v_blocks[layer].len() {
            let v_id = self
                .pool
                .allocate()
                .map_err(|e| EngineError::ExecutionFailed {
                    op: format!("PagedKvCache::append layer {layer} position {pos}"),
                    reason: e.to_string(),
                })?;
            self.v_blocks[layer].push(v_id);
        }
        let k_id = self.k_blocks[layer][block_idx];
        let v_id = self.v_blocks[layer][block_idx];
        let k_block = self
            .pool
            .block_mut(k_id)
            .ok_or_else(|| EngineError::ExecutionFailed {
                op: format!("PagedKvCache::append layer {layer} position {pos}"),
                reason: "allocated K block is no longer live (internal error)".to_string(),
            })?;
        k_block[offset_in_block..offset_in_block + expected].copy_from_slice(k);
        let v_block = self
            .pool
            .block_mut(v_id)
            .ok_or_else(|| EngineError::ExecutionFailed {
                op: format!("PagedKvCache::append layer {layer} position {pos}"),
                reason: "allocated V block is no longer live (internal error)".to_string(),
            })?;
        v_block[offset_in_block..offset_in_block + expected].copy_from_slice(v);
        self.filled[layer] += 1;
        Ok(())
    }

    /// The K row for one KV head at one position, or `None`
    /// when the layer, position, or head is out of range, or
    /// the position has not been appended yet.
    pub fn k_row(&self, layer: usize, pos: usize, kv_head: usize) -> Option<&[f32]> {
        self.row(&self.k_blocks, layer, pos, kv_head)
    }

    /// The V row for one KV head at one position, same
    /// contract as [`PagedKvCache::k_row`].
    pub fn v_row(&self, layer: usize, pos: usize, kv_head: usize) -> Option<&[f32]> {
        self.row(&self.v_blocks, layer, pos, kv_head)
    }

    fn row<'a>(
        &'a self,
        blocks: &'a [Vec<BlockId>],
        layer: usize,
        pos: usize,
        kv_head: usize,
    ) -> Option<&'a [f32]> {
        if layer >= self.layers || kv_head >= self.kv_heads || pos >= self.filled[layer] {
            return None;
        }
        let block_idx = pos / KV_BLOCK_POSITIONS;
        let id = blocks[layer].get(block_idx)?;
        let store = self.pool.block(*id)?;
        let offset = ((pos % KV_BLOCK_POSITIONS) * self.kv_heads + kv_head) * self.head_dim;
        Some(&store[offset..offset + self.head_dim])
    }

    /// The whole K store for one block of one layer, for
    /// strided per-head access: head `h`'s row at local
    /// position `p` starts at `(p * kv_heads + h) *
    /// head_dim`. Returns `None` for an out-of-range layer
    /// or a block that has not been allocated yet. The
    /// caller must only read local positions below
    /// [`PagedKvCache::block_positions`].
    pub fn k_block(&self, layer: usize, block_idx: usize) -> Option<&[f32]> {
        let id = self.k_blocks.get(layer)?.get(block_idx)?;
        self.pool.block(*id)
    }

    /// The whole V store for one block of one layer, same
    /// layout as [`PagedKvCache::k_block`].
    pub fn v_block(&self, layer: usize, block_idx: usize) -> Option<&[f32]> {
        let id = self.v_blocks.get(layer)?.get(block_idx)?;
        self.pool.block(*id)
    }

    /// Positions filled in one block of one layer (0 when
    /// the block is not allocated; at most
    /// [`KV_BLOCK_POSITIONS`]).
    #[must_use]
    pub fn block_positions(&self, layer: usize, block_idx: usize) -> usize {
        let filled = self.filled.get(layer).copied().unwrap_or(0);
        let start = block_idx.saturating_mul(KV_BLOCK_POSITIONS);
        filled.saturating_sub(start).min(KV_BLOCK_POSITIONS)
    }

    /// Return every block to the pool and reset all filled
    /// lengths. The cache keeps its dimensions and capacity.
    pub fn reset(&mut self) {
        for layer in 0..self.layers {
            for id in self.k_blocks[layer]
                .drain(..)
                .chain(self.v_blocks[layer].drain(..))
            {
                // Ids come from our own lists, so they are
                // live; ignore the error only if the pool
                // somehow disagrees (defensive, cannot
                // happen).
                let _ = self.pool.free(id);
            }
        }
        self.filled.fill(0);
    }

    /// Number of layers in the cache.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// Maximum sequence length (capacity per layer).
    #[must_use]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Number of KV heads per position.
    #[must_use]
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    /// Head dimension.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Blocks per layer in the worst case.
    #[must_use]
    pub fn blocks_per_layer(&self) -> usize {
        self.blocks_per_layer
    }

    /// Floats per block (`KV_BLOCK_POSITIONS * kv_heads *
    /// head_dim`).
    #[must_use]
    pub fn block_floats(&self) -> usize {
        self.block_floats
    }

    /// Highest appended position + 1 for `layer` (0 when
    /// empty). Returns 0 for an out-of-range layer.
    #[must_use]
    pub fn positions(&self, layer: usize) -> usize {
        self.filled.get(layer).copied().unwrap_or(0)
    }

    /// Live blocks in the pool right now.
    #[must_use]
    pub fn allocated_blocks(&self) -> usize {
        self.pool.allocated()
    }

    /// Peak live blocks since construction.
    #[must_use]
    pub fn peak_blocks(&self) -> usize {
        self.pool.peak()
    }

    /// Pool capacity in blocks.
    #[must_use]
    pub fn pool_capacity(&self) -> usize {
        self.pool.capacity()
    }
}
