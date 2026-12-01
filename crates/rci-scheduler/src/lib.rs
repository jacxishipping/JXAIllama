//! rci-scheduler: Worker pools, affinity and scheduling.
//!
//! Sprint 01 foundation skeleton. See docs/planning/ for the project pack.

pub mod pool;

pub use pool::{PoolError, WorkerPool};
