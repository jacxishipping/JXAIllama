//! Environment capture for `rci-bench`.
//!
//! Every report records the engine, compiler, build flags,
//! CPU and OS it was measured on. A ratio without this
//! metadata is not a valid performance claim (benchmark
//! protocol §10/§12).

use serde::{Deserialize, Serialize};

/// The engine and build that produced a report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineInfo {
    pub name: String,
    pub version: String,
    /// Git commit, or `"unknown"` when the build ran outside
    /// a git repository (true for Sprint 01: no repo yet).
    pub git_commit: String,
    pub compiler: String,
    pub build_flags: BuildFlags,
}

/// Build flags captured at build time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildFlags {
    pub opt_level: String,
    pub debug: bool,
    pub profile: String,
    pub lto: String,
    pub codegen_units: u32,
}

/// CPU and OS metadata from `rci-hardware`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentInfo {
    pub cpu_model: Option<String>,
    pub logical_cores: usize,
    pub physical_cores: Option<usize>,
    pub sockets: Option<usize>,
    pub os: Option<String>,
    pub kernel: Option<String>,
    pub total_memory_bytes: Option<u64>,
    pub usable_features: Vec<String>,
}

/// Capture the engine info for this build.
#[must_use]
pub fn engine_info() -> EngineInfo {
    EngineInfo {
        name: "rci".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        git_commit: env!("RCI_GIT_COMMIT").to_string(),
        compiler: env!("RCI_RUSTC_VERSION").to_string(),
        build_flags: BuildFlags {
            opt_level: env!("RCI_BUILD_OPT_LEVEL").to_string(),
            debug: env!("RCI_BUILD_DEBUG") == "true",
            profile: env!("RCI_BUILD_PROFILE").to_string(),
            lto: "thin".to_string(),
            codegen_units: 1,
        },
    }
}

/// Capture the CPU/OS environment of this machine.
#[must_use]
pub fn environment_info() -> EnvironmentInfo {
    let info = rci_hardware::discover();
    let usable_features: Vec<String> = info
        .usable_features()
        .into_iter()
        .map(str::to_string)
        .collect();
    EnvironmentInfo {
        cpu_model: info.model_name,
        logical_cores: info.logical_cores.unwrap_or(0),
        physical_cores: info.physical_cores,
        sockets: info.sockets,
        os: info.os.os_name,
        kernel: info.os.kernel_release,
        total_memory_bytes: info.total_memory_bytes,
        usable_features,
    }
}
