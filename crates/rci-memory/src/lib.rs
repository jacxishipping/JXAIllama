//! `rci-memory`: mmap, arenas, workspaces and memory planning.
//!
//! Sprint 01, Day 6. The memory foundation: read-only
//! memory-mapped files, aligned buffers, a scratch workspace,
//! a prototype arena, memory metrics and admission estimates.
//!
//! Only the mmap wrapper uses `unsafe` — memmap2's `map` is
//! an unsafe call because the underlying file could change
//! while mapped. The mapping is read-only and the file is
//! opened by us; every other module is safe Rust.

pub mod admission;
pub mod arena;
pub mod buffer;
pub mod error;
pub mod kv_blocks;
pub mod metrics;
pub mod mmap;
pub mod planner;
pub mod workspace;

pub use admission::{
    ADMISSION_OVERHEAD_BYTES, LoadEstimate, SESSION_MARGIN_BYTES, SessionEstimate, admit_session,
    check_admission, estimate, estimate_session, system_available_bytes,
};
pub use arena::{Arena, ArenaHandle};
pub use buffer::{AlignedBuffer, MAX_ALIGNMENT, align_up, check_alignment};
pub use error::MemoryError;
pub use kv_blocks::{BlockId, KV_BLOCK_POSITIONS, KvBlockPool};
pub use metrics::{MemoryMetrics, MemorySnapshot};
pub use mmap::MappedFile;
pub use planner::{MemoryPlan, MemoryPlanner, PlannedAllocation, PlannerError};
pub use workspace::Workspace;
