//! Memory admission estimates for `rci-memory`.
//!
//! Before loading a model, the runtime asks: does it fit?
//! [`estimate`] adds the model's tensor bytes, the workspace
//! the runtime needs, and a fixed overhead for the runtime
//! itself, metadata and the tokenizer, then compares the
//! total with the system's available memory (from
//! `rci-hardware`, i.e. `/proc/meminfo` `MemAvailable`).
//!
//! The estimate is a planning aid, not a guarantee: mmap
//! pages are demand-paged, and the OS may reclaim them.

use crate::error::MemoryError;

/// Fixed overhead added to every estimate: runtime state,
/// metadata, tokenizer and headroom (64 MiB).
pub const ADMISSION_OVERHEAD_BYTES: u64 = 64 * 1024 * 1024;

/// The result of an admission estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadEstimate {
    /// Tensor data bytes the model needs.
    pub model_bytes: u64,
    /// Workspace bytes the runtime needs.
    pub workspace_bytes: u64,
    /// Fixed overhead applied.
    pub overhead_bytes: u64,
    /// Total required bytes.
    pub required_bytes: u64,
    /// Available bytes, if known.
    pub available_bytes: Option<u64>,
    /// Whether the model fits (false when availability is
    /// unknown — the caller must decide).
    pub fits: bool,
    /// `available - required`, negative when it does not fit.
    /// `None` when availability is unknown.
    pub margin_bytes: Option<i128>,
}

/// Available system memory in bytes, or `None` when it
/// cannot be determined.
#[must_use]
pub fn system_available_bytes() -> Option<u64> {
    rci_hardware::discover().available_memory_bytes
}

/// Estimate whether a model fits.
///
/// # Panics
///
/// Never. Arithmetic is checked; overflow saturates the
/// required total at `u64::MAX`.
#[must_use]
pub fn estimate(
    model_bytes: u64,
    workspace_bytes: u64,
    available_bytes: Option<u64>,
) -> LoadEstimate {
    let required_bytes = model_bytes
        .saturating_add(workspace_bytes)
        .saturating_add(ADMISSION_OVERHEAD_BYTES);
    let (fits, margin_bytes) = match available_bytes {
        Some(available) => (
            required_bytes <= available,
            Some(i128::from(available) - i128::from(required_bytes)),
        ),
        None => (false, None),
    };
    LoadEstimate {
        model_bytes,
        workspace_bytes,
        overhead_bytes: ADMISSION_OVERHEAD_BYTES,
        required_bytes,
        available_bytes,
        fits,
        margin_bytes,
    }
}

/// Estimate and reject when the model does not fit and
/// availability is known.
///
/// # Errors
///
/// [`MemoryError::InsufficientMemory`] when the model does
/// not fit in the known available memory. Availability
/// unknown is not an error here — the caller proceeds at
/// its own risk, with `fits == false` in the estimate.
pub fn check_admission(
    model_bytes: u64,
    workspace_bytes: u64,
) -> Result<LoadEstimate, MemoryError> {
    let estimate = estimate(model_bytes, workspace_bytes, system_available_bytes());
    if let Some(available) = estimate.available_bytes {
        if !estimate.fits {
            return Err(MemoryError::InsufficientMemory {
                required: estimate.required_bytes,
                available,
            });
        }
    }
    Ok(estimate)
}
