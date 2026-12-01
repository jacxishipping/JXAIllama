//! Engine construction for `rci-core`.
//!
//! M1, slice 5. [`Engine`] is the caller-facing runtime
//! context (Implementation Spec §3): it validates the
//! configuration, discovers the hardware it runs on, and
//! owns the worker pool. It does not load models or run
//! graphs itself — that is `rci-runtime`'s job (`Session`),
//! which takes an `&Engine`. Keeping the engine here and
//! the session in `rci-runtime` preserves the dependency
//! direction (`rci-runtime` depends on `rci-core`, never
//! the reverse).

use rci_hardware::{HardwareInfo, discover};
use rci_scheduler::WorkerPool;

use crate::config::EngineConfig;
use crate::error::EngineError;

/// The engine context: validated configuration, discovered
/// hardware, and the worker pool that owns parallelism.
pub struct Engine {
    config: EngineConfig,
    hardware: HardwareInfo,
    pool: WorkerPool,
}

impl Engine {
    /// Construct an engine.
    ///
    /// # Errors
    ///
    /// [`EngineError::InvalidConfig`] for a bad configuration,
    /// [`EngineError::ExecutionFailed`] when the worker pool
    /// cannot be started.
    pub fn new(config: EngineConfig) -> Result<Self, EngineError> {
        config.validate()?;
        let hardware = discover();
        let available = hardware.logical_cores.unwrap_or(1);
        let pool = WorkerPool::new_for_config(config.num_threads, available).map_err(|e| {
            EngineError::ExecutionFailed {
                op: "worker pool".to_string(),
                reason: e.to_string(),
            }
        })?;
        Ok(Self {
            config,
            hardware,
            pool,
        })
    }

    /// The configuration this engine was built with.
    #[must_use]
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Hardware discovered at construction time.
    #[must_use]
    pub fn hardware_info(&self) -> &HardwareInfo {
        &self.hardware
    }

    /// Worker-thread count actually in use.
    #[must_use]
    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    /// The worker pool. Kernels run single-threaded in M1;
    /// the pool is the only source of threads.
    #[must_use]
    pub fn worker_pool(&self) -> &WorkerPool {
        &self.pool
    }
}
