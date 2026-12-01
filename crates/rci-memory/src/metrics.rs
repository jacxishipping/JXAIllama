//! Memory metrics for `rci-memory`.
//!
//! A [`MemoryMetrics`] collects the counters the runtime
//! reports: mapped bytes, workspace usage and arena usage.
//! [`MemorySnapshot`] is the point-in-time view.

use serde::{Deserialize, Serialize};

/// A point-in-time memory snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemorySnapshot {
    /// Bytes currently mapped from model files.
    pub mapped_bytes: u64,
    /// Workspace capacity in bytes.
    pub workspace_capacity: u64,
    /// Most workspace bytes used at once.
    pub workspace_peak_used: u64,
    /// Arena capacity in bytes (all chunks).
    pub arena_bytes: u64,
    /// Arena bytes handed out to allocations.
    pub arena_allocated: u64,
}

/// Counters for memory use. Not synchronized: one instance
/// per runtime, updated on the owning thread.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryMetrics {
    mapped_bytes: u64,
    workspace_capacity: u64,
    workspace_peak_used: u64,
    arena_bytes: u64,
    arena_allocated: u64,
}

impl MemoryMetrics {
    /// Create empty metrics.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a newly mapped file of `bytes`.
    pub fn add_mapped(&mut self, bytes: u64) {
        self.mapped_bytes = self.mapped_bytes.saturating_add(bytes);
    }

    /// Record a mapping being released.
    pub fn remove_mapped(&mut self, bytes: u64) {
        self.mapped_bytes = self.mapped_bytes.saturating_sub(bytes);
    }

    /// Record workspace capacity and peak use.
    pub fn record_workspace(&mut self, capacity: u64, peak_used: u64) {
        self.workspace_capacity = capacity;
        self.workspace_peak_used = self.workspace_peak_used.max(peak_used);
    }

    /// Record arena capacity and allocated bytes.
    pub fn record_arena(&mut self, bytes: u64, allocated: u64) {
        self.arena_bytes = bytes;
        self.arena_allocated = allocated;
    }

    /// Take a snapshot of the current counters.
    #[must_use]
    pub fn snapshot(&self) -> MemorySnapshot {
        MemorySnapshot {
            mapped_bytes: self.mapped_bytes,
            workspace_capacity: self.workspace_capacity,
            workspace_peak_used: self.workspace_peak_used,
            arena_bytes: self.arena_bytes,
            arena_allocated: self.arena_allocated,
        }
    }
}
