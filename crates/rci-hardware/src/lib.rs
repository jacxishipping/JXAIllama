//! `rci-hardware`: CPU discovery, topology and feature usability.
//!
//! Sprint 01, Day 2. Discover the machine this process runs on:
//! architecture, CPU identity, SIMD features with advertisement
//! kept apart from OS usability, core counts, caches, NUMA topology
//! and memory — all as a machine-readable report.
//!
//! # Safety
//!
//! This crate contains no `unsafe` code and executes no optional
//! CPU instruction. Feature detection uses CPUID / HWCAP via the
//! standard library and `raw-cpuid` only. Unknown values are
//! `None`, never fabricated.
//!
//! # Example
//!
//! ```
//! let info = rci_hardware::discover();
//! println!("{}", info.to_json().unwrap());
//! ```

pub mod detect;
pub mod linux;
pub mod types;

pub use types::{Architecture, CacheInfo, FeatureInfo, HardwareInfo, NumaNode, OsInfo};

/// Discover the hardware this process runs on.
///
/// Never panics on missing files or unsupported platforms: every
/// value that cannot be established is `None` or an empty list.
#[must_use]
pub fn discover() -> HardwareInfo {
    let architecture = Architecture::current();
    let (vendor, model_name, family, model, stepping) = detect::x86_identity();
    let (physical_cores, sockets, cpuinfo_model) = linux::read_cpuinfo_topology();
    let model_name = model_name.or(cpuinfo_model);
    let logical_cores = std::thread::available_parallelism().ok().map(|n| n.get());
    let threads_per_core = match (logical_cores, physical_cores) {
        (Some(logical), Some(physical)) if physical > 0 => Some(logical / physical),
        _ => None,
    };
    let (total_memory_bytes, available_memory_bytes) = linux::read_memory();
    HardwareInfo {
        architecture,
        vendor,
        model_name,
        family,
        model,
        stepping,
        logical_cores,
        physical_cores,
        threads_per_core,
        sockets,
        features: detect::detect_features(),
        caches: linux::read_caches(),
        numa_nodes: linux::read_numa_nodes(),
        total_memory_bytes,
        available_memory_bytes,
        os: linux::read_os_info(),
    }
}

/// Discover hardware and serialize the report as pretty JSON.
///
/// Returns `None` only if JSON serialization fails.
#[must_use]
pub fn discover_json() -> Option<String> {
    discover().to_json().ok()
}
