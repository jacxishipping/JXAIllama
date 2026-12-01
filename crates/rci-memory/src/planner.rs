//! Lifetime-based workspace planning for `rci-memory`.
//!
//! A [`MemoryPlanner`] assigns each [`PlannedAllocation`] a byte
//! range inside a fixed-capacity workspace. Two allocations
//! whose lifetimes do not overlap (`last_use < first_use`) may
//! share one range; two allocations that are live at the same
//! step never do — the planner asserts that invariant after
//! every plan, and the tests check it observably.
//!
//! Planning is deterministic: allocations are processed in
//! (`first_use`, `name`) order, and a reusable range is chosen
//! by best fit (smallest range that fits, ties broken by the
//! lowest start), so the same input always yields the same
//! ranges. Placement is safe Rust only and every size
//! computation uses checked arithmetic.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use thiserror::Error;

use crate::buffer::{align_up, check_alignment};
use crate::error::MemoryError;

/// One allocation the planner must place in the workspace.
///
/// `first_use` and `last_use` are step numbers in
/// `0..num_steps` (the `num_steps` passed to
/// [`MemoryPlanner::plan`]); the allocation is live from its
/// first use through its last use, inclusive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedAllocation {
    /// Allocation name; unique within one plan.
    pub name: String,
    /// Size in bytes.
    pub size: usize,
    /// Required alignment; at most the planner's alignment.
    pub alignment: usize,
    /// First step the allocation is live.
    pub first_use: usize,
    /// Last step the allocation is live.
    pub last_use: usize,
}

impl PlannedAllocation {
    /// Create an allocation.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        size: usize,
        alignment: usize,
        first_use: usize,
        last_use: usize,
    ) -> Self {
        Self {
            name: name.into(),
            size,
            alignment,
            first_use,
            last_use,
        }
    }
}

/// Errors from [`MemoryPlanner::plan`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum PlannerError {
    /// `first_use` is after `last_use`.
    #[error(
        "invalid lifetime for tensor {name}: first use {first_use} is after last use {last_use}"
    )]
    InvalidLifetime {
        name: String,
        first_use: usize,
        last_use: usize,
    },

    /// A use step is outside `0..steps`.
    #[error("use step {step} for tensor {name} is outside the valid range 0..{steps}")]
    StepOutOfRange {
        name: String,
        step: usize,
        steps: usize,
    },

    /// Two allocations share a name.
    #[error("duplicate allocation {name}: allocation names must be unique within a plan")]
    DuplicateAllocation { name: String },

    /// An underlying memory error (bad alignment, size
    /// overflow, or the workspace capacity being exceeded).
    #[error(transparent)]
    Memory(#[from] MemoryError),
}

/// A planned assignment of allocations to workspace ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    ranges: BTreeMap<String, Range<usize>>,
    peak_bytes: usize,
    capacity: usize,
}

impl MemoryPlan {
    /// Assigned range per allocation name.
    #[must_use]
    pub fn ranges(&self) -> &BTreeMap<String, Range<usize>> {
        &self.ranges
    }

    /// Assigned range for one allocation, or `None`.
    #[must_use]
    pub fn range(&self, name: &str) -> Option<&Range<usize>> {
        self.ranges.get(name)
    }

    /// Most bytes live at once (the high-water mark).
    #[must_use]
    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Workspace capacity this plan was made for.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// Assigns workspace ranges to allocations by lifetime.
///
/// The planner owns no storage: it only computes ranges for a
/// workspace of `capacity` bytes whose base is aligned to
/// `alignment`. Per-allocation alignments must be at most the
/// planner's alignment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPlanner {
    capacity: usize,
    alignment: usize,
}

impl MemoryPlanner {
    /// Create a planner for a workspace of `capacity` bytes
    /// aligned to `alignment`.
    ///
    /// # Errors
    ///
    /// [`MemoryError::InvalidAlignment`] for a bad alignment.
    pub fn new(capacity: usize, alignment: usize) -> Result<Self, MemoryError> {
        check_alignment(alignment)?;
        Ok(Self {
            capacity,
            alignment,
        })
    }

    /// Workspace capacity in bytes.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Workspace alignment in bytes.
    #[must_use]
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Compute ranges for `allocations` over `num_steps` steps
    /// (valid steps are `0..num_steps`).
    ///
    /// # Errors
    ///
    /// [`PlannerError::InvalidLifetime`] when an allocation's
    /// first use is after its last use,
    /// [`PlannerError::StepOutOfRange`] when a use step is
    /// outside `0..num_steps`,
    /// [`PlannerError::DuplicateAllocation`] for a repeated
    /// name, or [`PlannerError::Memory`] for a bad alignment,
    /// a size overflow, or
    /// [`MemoryError::WorkspaceExhausted`] when the peak
    /// exceeds the capacity.
    pub fn plan(
        &self,
        allocations: &[PlannedAllocation],
        num_steps: usize,
    ) -> Result<MemoryPlan, PlannerError> {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for alloc in allocations {
            if !seen.insert(alloc.name.as_str()) {
                return Err(PlannerError::DuplicateAllocation {
                    name: alloc.name.clone(),
                });
            }
            if alloc.first_use > alloc.last_use {
                return Err(PlannerError::InvalidLifetime {
                    name: alloc.name.clone(),
                    first_use: alloc.first_use,
                    last_use: alloc.last_use,
                });
            }
            if alloc.first_use >= num_steps {
                return Err(PlannerError::StepOutOfRange {
                    name: alloc.name.clone(),
                    step: alloc.first_use,
                    steps: num_steps,
                });
            }
            if alloc.last_use >= num_steps {
                return Err(PlannerError::StepOutOfRange {
                    name: alloc.name.clone(),
                    step: alloc.last_use,
                    steps: num_steps,
                });
            }
            check_alignment(alloc.alignment)?;
            if alloc.alignment > self.alignment {
                return Err(PlannerError::Memory(MemoryError::InvalidAlignment(
                    alloc.alignment,
                )));
            }
        }

        // Deterministic processing order.
        let mut order: Vec<&PlannedAllocation> = allocations.iter().collect();
        order.sort_by(|a, b| (a.first_use, a.name.as_str()).cmp(&(b.first_use, b.name.as_str())));

        // Slots are the ranges handed out so far, each with the
        // last-use step of its most recent occupant. A slot can
        // be reused once its last occupant is dead: occupants of
        // one slot are placed in increasing `first_use` order, so
        // the most recent occupant's `last_use` bounds every
        // earlier occupant's.
        let mut slots: Vec<(Range<usize>, usize)> = Vec::new();
        let mut ranges: BTreeMap<String, Range<usize>> = BTreeMap::new();
        let mut cursor: usize = 0;
        for alloc in order {
            // Zero-byte allocations need no storage: they occupy
            // the empty range 0..0, which overlaps nothing.
            if alloc.size == 0 {
                ranges.insert(alloc.name.clone(), 0..0);
                continue;
            }
            // Best-fit reusable slot: smallest range that fits,
            // ties broken by the lowest start.
            let mut best: Option<(usize, usize, usize)> = None;
            for (idx, (range, last_use)) in slots.iter().enumerate() {
                if *last_use >= alloc.first_use {
                    continue;
                }
                let start = align_up(range.start, alloc.alignment);
                let Some(end) = start.checked_add(alloc.size) else {
                    continue;
                };
                if end > range.end {
                    continue;
                }
                let len = range.end - range.start;
                let better = match best {
                    None => true,
                    Some((best_idx, _, _)) => {
                        let best_range = &slots[best_idx].0;
                        let best_len = best_range.end - best_range.start;
                        len < best_len || (len == best_len && range.start < best_range.start)
                    }
                };
                if better {
                    best = Some((idx, start, end));
                }
            }
            let (start, end) = if let Some((idx, start, end)) = best {
                slots[idx].1 = alloc.last_use;
                (start, end)
            } else {
                let start = align_up(cursor, alloc.alignment);
                let end = start
                    .checked_add(alloc.size)
                    .ok_or(MemoryError::SizeOverflow(alloc.size))?;
                if end > self.capacity {
                    return Err(PlannerError::Memory(MemoryError::WorkspaceExhausted {
                        requested: alloc.size,
                        remaining: self.capacity.saturating_sub(cursor),
                    }));
                }
                cursor = end;
                slots.push((start..end, alloc.last_use));
                (start, end)
            };
            ranges.insert(alloc.name.clone(), start..end);
        }

        let plan = MemoryPlan {
            ranges,
            peak_bytes: cursor,
            capacity: self.capacity,
        };
        // Overlapping live ranges must never share storage.
        debug_assert!(
            lifetimes_disjoint(allocations, &plan.ranges),
            "planner assigned overlapping ranges to simultaneously live allocations"
        );
        Ok(plan)
    }
}

/// Whether every pair of allocations whose lifetimes overlap
/// also has disjoint ranges. Lifetimes are inclusive step
/// intervals; they overlap unless one ends before the other
/// begins.
fn lifetimes_disjoint(
    allocations: &[PlannedAllocation],
    ranges: &BTreeMap<String, Range<usize>>,
) -> bool {
    for (i, a) in allocations.iter().enumerate() {
        for b in &allocations[i + 1..] {
            let lives_overlap = !(a.last_use < b.first_use || b.last_use < a.first_use);
            if !lives_overlap {
                continue;
            }
            let ra = &ranges[&a.name];
            let rb = &ranges[&b.name];
            if ra.start < rb.end && rb.start < ra.end {
                return false;
            }
        }
    }
    true
}
