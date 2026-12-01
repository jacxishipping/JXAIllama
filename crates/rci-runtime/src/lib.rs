//! `rci-runtime`: Graph execution, sessions, execution plans.
//!
//! M1, slice 1. Execution graph representation, operator
//! registry, and the scalar executor. The memory planner
//! (slice 2), worker pool (slice 3, in `rci-scheduler`),
//! model/tokenizer integration (slice 4) and session lifecycle
//! (slice 5) build on this graph.

pub mod executor;
pub mod graph;
pub mod plan;
pub mod registry;
pub mod session;

pub use executor::{ExecutedBackend, Executor};
pub use graph::{
    Graph, GraphBuilder, GraphInput, Node, OpKind, OpParams, f32_desc, infer_output_desc,
    tensor_inventory,
};
pub use plan::ExecutionPlan;
pub use registry::{OpSpec, OperatorRegistry};
pub use session::{DETERMINISM_TOLERANCE, Session};
