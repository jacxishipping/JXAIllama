//! Hardware types for `rci-hardware`.
//!
//! The central distinction in this crate, required by the project
//! spec, is between three different claims about a CPU feature:
//!
//! * **advertised** — the hardware reports the feature (CPUID on
//!   x86-64, HWCAP on AArch64). This says nothing about whether the
//!   OS has enabled the state the feature needs.
//! * **os_usable** — the OS has enabled the feature for this
//!   process. `Some(true)` / `Some(false)` only when that can be
//!   established; `None` when it cannot (for example AMX tile state,
//!   which needs an explicit XCR0 check not implemented yet).
//! * **usable** — the feature may actually be used by a kernel:
//!   advertised *and* OS-usable. A feature is never reported usable
//!   on the basis of advertisement alone.
//!
//! Unknown values are `Option::None`, never fabricated.

use serde::{Deserialize, Serialize};

/// CPU architecture, normalised as in the Implementation Spec.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Architecture {
    X86_64,
    Aarch64,
    Unknown,
}

impl Architecture {
    /// Architecture this binary was compiled for.
    #[must_use]
    pub fn current() -> Self {
        match std::env::consts::ARCH {
            "x86_64" => Self::X86_64,
            "aarch64" => Self::Aarch64,
            _ => Self::Unknown,
        }
    }
}

/// One CPU feature, with its advertisement and usability kept apart.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureInfo {
    /// Feature name, e.g. `"avx2"`, `"neon"`, `"sve"`.
    pub name: String,
    /// Hardware advertises the feature.
    pub advertised: bool,
    /// OS has enabled the feature for this process, when known.
    pub os_usable: Option<bool>,
    /// May a kernel actually use this feature: advertised and
    /// OS-usable. Never true on advertisement alone.
    pub usable: bool,
}

impl FeatureInfo {
    #[must_use]
    pub fn new(name: &str, advertised: bool, os_usable: Option<bool>, usable: bool) -> Self {
        Self {
            name: name.to_string(),
            advertised,
            os_usable,
            usable,
        }
    }
}

/// One cache level, as reported by Linux sysfs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheInfo {
    pub level: u8,
    /// `"Data"`, `"Instruction"` or `"Unified"`, as reported.
    pub kind: String,
    pub size_bytes: Option<u64>,
    pub line_size_bytes: Option<u32>,
}

/// One NUMA node, as reported by Linux sysfs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumaNode {
    pub id: u32,
    pub cpus: Vec<u32>,
    pub total_memory_bytes: Option<u64>,
}

/// Operating system identification, best effort.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsInfo {
    pub kernel_release: Option<String>,
    pub os_name: Option<String>,
    pub os_version: Option<String>,
}

/// Complete hardware report. Machine-readable via `serde_json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub architecture: Architecture,
    pub vendor: Option<String>,
    pub model_name: Option<String>,
    pub family: Option<u32>,
    pub model: Option<u32>,
    pub stepping: Option<u32>,
    pub logical_cores: Option<usize>,
    pub physical_cores: Option<usize>,
    pub threads_per_core: Option<usize>,
    pub sockets: Option<usize>,
    pub features: Vec<FeatureInfo>,
    pub caches: Vec<CacheInfo>,
    pub numa_nodes: Vec<NumaNode>,
    pub total_memory_bytes: Option<u64>,
    pub available_memory_bytes: Option<u64>,
    pub os: OsInfo,
}

impl HardwareInfo {
    /// Look up one feature by name, if it was probed.
    #[must_use]
    pub fn feature(&self, name: &str) -> Option<&FeatureInfo> {
        self.features.iter().find(|f| f.name == name)
    }

    /// Names of every feature reported usable on this machine.
    #[must_use]
    pub fn usable_features(&self) -> Vec<&str> {
        self.features
            .iter()
            .filter(|f| f.usable)
            .map(|f| f.name.as_str())
            .collect()
    }

    /// Serialize the report as pretty JSON.
    ///
    /// # Errors
    ///
    /// Returns the `serde_json` error if serialization fails.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}
