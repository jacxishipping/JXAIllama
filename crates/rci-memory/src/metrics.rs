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
    /// Peak resident set size of this process (VmHWM from
    /// `/proc/self/status`, Linux only; 0 elsewhere or when
    /// unreadable). This is the measured figure the
    /// admission estimate is checked against — the spec
    /// warns against promising exact RAM from a rough
    /// estimate, so report this next to it.
    pub peak_rss_bytes: u64,
    /// Minor page faults of this process (pages faulted in
    /// from the page cache or demand-zero, Linux only).
    pub page_faults_minor: u64,
    /// Major page faults of this process (pages read from
    /// disk, Linux only). A prefill that re-reads evicted
    /// mmap pages shows up here, not in the estimate.
    pub page_faults_major: u64,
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
    peak_rss_bytes: u64,
    page_faults_minor: u64,
    page_faults_major: u64,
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

    /// Re-read this process's resident size and page faults
    /// from `/proc` (Linux only; a no-op elsewhere, and
    /// leaves the previous values in place when the files
    /// cannot be read or parsed). Call it before
    /// [`MemoryMetrics::snapshot`] when the report needs
    /// current process figures.
    pub fn refresh_process(&mut self) {
        if let Some((rss, minor, major)) = read_process_stats() {
            self.peak_rss_bytes = rss;
            self.page_faults_minor = minor;
            self.page_faults_major = major;
        }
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
            peak_rss_bytes: self.peak_rss_bytes,
            page_faults_minor: self.page_faults_minor,
            page_faults_major: self.page_faults_major,
        }
    }
}

/// Read `(peak_rss_bytes, minor_faults, major_faults)` for
/// this process from `/proc/self/status` (VmHWM) and
/// `/proc/self/stat` (minflt, majflt). Linux only; returns
/// `None` on any read or parse failure, or on other
/// operating systems.
#[cfg(target_os = "linux")]
fn read_process_stats() -> Option<(u64, u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let rss = status
        .lines()
        .find(|line| line.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)?;
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // The comm field (field 2) is parenthesized and may
    // contain spaces, so split after the last ')'.
    let after_comm = stat.rsplit_once(')')?.1;
    let fields: Vec<&str> = after_comm.split_whitespace().collect();
    // After the comm, minflt is the 8th field (field 10
    // overall) and majflt the 10th (field 12 overall).
    let minor = fields.get(7)?.parse::<u64>().ok()?;
    let major = fields.get(9)?.parse::<u64>().ok()?;
    Some((rss, minor, major))
}

/// Non-Linux: no `/proc` process stats.
#[cfg(not(target_os = "linux"))]
fn read_process_stats() -> Option<(u64, u64, u64)> {
    None
}
