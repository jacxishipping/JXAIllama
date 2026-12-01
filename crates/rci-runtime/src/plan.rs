//! Execution plans for `rci-runtime`.
//!
//! An [`ExecutionPlan`] assigns every tensor of a validated
//! [`Graph`] a byte range inside a fixed-capacity workspace,
//! reusing ranges whose lifetimes do not overlap. Lifetimes
//! come from the graph's topological order:
//!
//! * Step 0 is the point where the graph inputs are available.
//! * The node at topological position `i` (0-based) runs at
//!   step `i + 1` and produces its output at that step.
//! * A tensor's first use is the step it is produced at
//!   (0 for a graph input); its last use is the last step that
//!   consumes it, or the final step (the number of nodes) when
//!   it is a graph output, so outputs stay live until the
//!   graph finishes.
//!
//! The ranges themselves are computed by
//! [`MemoryPlanner`](rci_memory::MemoryPlanner); this module
//! only derives the lifetimes and maps planner errors onto
//! [`EngineError`].

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use rci_core::EngineError;
use rci_memory::{MemoryPlanner, PlannedAllocation, PlannerError};

use crate::graph::{Graph, tensor_inventory};

/// A planned assignment of every tensor in a graph to a byte
/// range inside a fixed-capacity workspace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    ranges: BTreeMap<String, Range<usize>>,
    peak_bytes: usize,
    capacity: usize,
}

impl ExecutionPlan {
    /// Build a plan for a validated graph.
    ///
    /// `capacity` is the workspace size in bytes and
    /// `alignment` the workspace alignment; every tensor's
    /// descriptor alignment must be at most `alignment`.
    ///
    /// # Errors
    ///
    /// [`EngineError::Tensor`] for planner failures (bad
    /// alignment, size overflow, workspace exhaustion),
    /// [`EngineError::InvalidShape`] for an invalid lifetime,
    /// or the graph's own [`EngineError::GraphCycle`] when the
    /// topological order cannot be computed.
    pub fn build(graph: &Graph, capacity: usize, alignment: usize) -> Result<Self, EngineError> {
        let order = graph.topological_order()?;
        let inventory = tensor_inventory(graph);
        let num_steps = order.len() + 1;

        // Step each tensor is produced at: 0 for graph inputs,
        // topological position + 1 for node outputs.
        let mut produced_at: HashMap<String, usize> = HashMap::new();
        for input in graph.inputs() {
            produced_at.insert(input.name.clone(), 0);
        }
        for (pos, &idx) in order.iter().enumerate() {
            produced_at.insert(graph.nodes()[idx].output.clone(), pos + 1);
        }

        // Last step each tensor is used at; a tensor that is
        // never consumed stays live only until its production
        // step, and a graph output stays live until the final
        // step.
        let mut last_use: HashMap<String, usize> = inventory
            .keys()
            .map(|name| (name.clone(), produced_at.get(name).copied().unwrap_or(0)))
            .collect();
        for (pos, &idx) in order.iter().enumerate() {
            let step = pos + 1;
            for input in &graph.nodes()[idx].inputs {
                let entry = last_use.entry(input.clone()).or_insert(step);
                *entry = (*entry).max(step);
            }
        }
        for output in graph.outputs() {
            let entry = last_use.entry(output.clone()).or_insert(order.len());
            *entry = (*entry).max(order.len());
        }

        let mut allocations = Vec::with_capacity(inventory.len());
        for (name, desc) in &inventory {
            let size = desc.byte_length().ok_or_else(|| EngineError::Tensor {
                reason: format!("tensor {name}: byte length cannot be computed"),
            })?;
            allocations.push(PlannedAllocation::new(
                name.clone(),
                size,
                desc.alignment,
                produced_at.get(name).copied().unwrap_or(0),
                last_use.get(name).copied().unwrap_or(0),
            ));
        }

        let planner =
            MemoryPlanner::new(capacity, alignment).map_err(|err| EngineError::Tensor {
                reason: err.to_string(),
            })?;
        let plan = planner
            .plan(&allocations, num_steps)
            .map_err(map_planner_error)?;
        Ok(Self {
            ranges: plan.ranges().clone(),
            peak_bytes: plan.peak_bytes(),
            capacity,
        })
    }

    /// Assigned workspace range per tensor name.
    #[must_use]
    pub fn ranges(&self) -> &BTreeMap<String, Range<usize>> {
        &self.ranges
    }

    /// Assigned workspace range for one tensor, or `None`.
    #[must_use]
    pub fn range(&self, name: &str) -> Option<&Range<usize>> {
        self.ranges.get(name)
    }

    /// Most workspace bytes live at once.
    #[must_use]
    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Workspace capacity this plan was built for.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

fn map_planner_error(err: PlannerError) -> EngineError {
    match err {
        PlannerError::InvalidLifetime {
            name,
            first_use,
            last_use,
        } => EngineError::InvalidShape {
            what: name,
            shape: vec![first_use, last_use],
            reason: format!("first use step {first_use} is after last use step {last_use}"),
        },
        PlannerError::StepOutOfRange { name, step, steps } => EngineError::InvalidShape {
            what: name,
            shape: vec![step, steps],
            reason: format!("use step {step} is outside the valid range 0..{steps}"),
        },
        PlannerError::DuplicateAllocation { name } => EngineError::DuplicateTensor { name },
        PlannerError::Memory(err) => EngineError::Tensor {
            reason: err.to_string(),
        },
    }
}
