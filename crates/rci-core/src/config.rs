//! Engine configuration for `rci-core`.
//!
//! Implementation Spec §3. `EngineConfig` is the whole
//! caller-controlled surface for constructing an `Engine`:
//! thread count, memory limit, NUMA, autotuning and mmap.
//! Validation happens up front in [`EngineConfig::validate`]
//! so a bad configuration fails at construction, never
//! half-way through execution.

use crate::error::EngineError;

/// Maximum thread count a configuration may request. This is a
/// sanity bound, not a hardware limit: anything above it is
/// almost certainly a caller bug (for example, a byte count
/// passed where a thread count was expected).
pub const MAX_THREADS: usize = 1024;

/// Engine configuration (spec §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    /// Worker-thread count. `None` means "use the available
    /// cores" (see [`EngineConfig::resolved_threads`]).
    pub num_threads: Option<usize>,
    /// Hard memory limit for the engine in bytes. `None` means
    /// no explicit limit (admission estimates still apply).
    pub memory_limit_bytes: Option<u64>,
    /// Whether NUMA placement is enabled. M1 records the
    /// setting; placement itself is M6 work.
    pub numa_enabled: bool,
    /// Whether kernel autotuning may run. M1 records the
    /// setting; tuning itself is M3+ work and is always bounded.
    pub kernel_autotuning: bool,
    /// Whether memory-mapped model loading is allowed.
    pub allow_mmap: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            num_threads: None,
            memory_limit_bytes: None,
            numa_enabled: false,
            kernel_autotuning: false,
            allow_mmap: true,
        }
    }
}

impl EngineConfig {
    /// Validate the configuration.
    ///
    /// # Errors
    ///
    /// [`EngineError::InvalidConfig`] when `num_threads` is
    /// `Some(0)`, exceeds [`MAX_THREADS`], or
    /// `memory_limit_bytes` is `Some(0)`.
    pub fn validate(&self) -> Result<(), EngineError> {
        if let Some(n) = self.num_threads {
            if n == 0 {
                return Err(EngineError::InvalidConfig {
                    reason: "num_threads must be at least 1".to_string(),
                });
            }
            if n > MAX_THREADS {
                return Err(EngineError::InvalidConfig {
                    reason: format!("num_threads {n} exceeds the maximum of {MAX_THREADS}"),
                });
            }
        }
        if let Some(limit) = self.memory_limit_bytes {
            if limit == 0 {
                return Err(EngineError::InvalidConfig {
                    reason: "memory_limit_bytes must be at least 1".to_string(),
                });
            }
        }
        Ok(())
    }

    /// Resolve the thread count against the cores available on
    /// this machine. `None` means "all available cores";
    /// an explicit value is used as-is (after validation).
    /// The result is always at least 1.
    #[must_use]
    pub fn resolved_threads(&self, available_cores: usize) -> usize {
        match self.num_threads {
            Some(n) => n.max(1),
            None => available_cores.max(1),
        }
    }
}
