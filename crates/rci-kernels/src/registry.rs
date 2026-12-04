//! Kernel registry for `rci-kernels`.
//!
//! The registry answers one question: for this operation, on
//! this machine, which implementation runs? A candidate is
//! selected only when it is *eligible* (every feature it
//! requires is usable on this machine, per `rci-hardware`)
//! **and** *available* (its code is actually linked into
//! this build). Selection is deterministic — a pure function
//! of the operation, the feature set and the registry — and
//! the scalar candidate is always eligible and available, so
//! dispatch can never fail for lack of a kernel.
//!
//! Sprint 01 registers the scalar implementations and
//! *descriptors* for optimized candidates (AVX2, AVX-512,
//! NEON, SVE) whose code does not exist yet: they are
//! `available: false` and can never be selected, even on a
//! machine with the features. M3–M5 flip them to available
//! as the implementations land. Nothing here claims an
//! optimized kernel ran unless the selected candidate says so.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::KernelError;
use crate::gemm::GemmDims;

/// An operation the registry can dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelOp {
    Add,
    Mul,
    Dot,
    Gemm,
    Gemv,
    RmsNorm,
    Sigmoid,
    Silu,
    /// Quantized dot product (Q8_0·Q8_0, Q4_0·Q4_0,
    /// Q8_0·F32, Q4_0·F32) — the implementation lives in
    /// `rci-quant`; the registry records the dispatch
    /// decision (M4 Slice 3).
    QuantDot,
    /// Quantized matrix-matrix product (Q8_0/Q4_0 weight ×
    /// F32 matrix) — the implementation lives in
    /// `rci-quant`; the registry records the dispatch
    /// decision (M4 Slice 3).
    QuantGemm,
}

impl KernelOp {
    /// All operations the registry knows, in a stable order.
    pub const ALL: [Self; 10] = [
        Self::Add,
        Self::Mul,
        Self::Dot,
        Self::Gemm,
        Self::Gemv,
        Self::RmsNorm,
        Self::Sigmoid,
        Self::Silu,
        Self::QuantDot,
        Self::QuantGemm,
    ];

    /// Human-readable name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Mul => "mul",
            Self::Dot => "dot",
            Self::Gemm => "gemm",
            Self::Gemv => "gemv",
            Self::RmsNorm => "rmsnorm",
            Self::Sigmoid => "sigmoid",
            Self::Silu => "silu",
            Self::QuantDot => "qdot",
            Self::QuantGemm => "qgemm",
        }
    }
}

/// The implementation backend a candidate belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelBackend {
    Scalar,
    Avx2,
    Avx512,
    Neon,
    Sve,
}

/// The set of CPU features usable on a machine. Built from
/// `rci-hardware` for real dispatch, or by hand in tests to
/// simulate machines that lack a feature.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FeatureSet {
    features: BTreeSet<String>,
}

impl FeatureSet {
    /// A set containing exactly these features.
    #[must_use]
    pub fn new(features: &[&str]) -> Self {
        Self {
            features: features.iter().map(|f| f.to_string()).collect(),
        }
    }

    /// No features at all: only the scalar path is eligible.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// The features usable on this machine, right now.
    #[must_use]
    pub fn detect() -> Self {
        let info = rci_hardware::discover();
        let usable = info.usable_features();
        Self::new(&usable)
    }

    /// Whether `feature` is usable.
    #[must_use]
    pub fn has(&self, feature: &str) -> bool {
        self.features.contains(feature)
    }

    /// Features this set is missing from `required`.
    #[must_use]
    pub fn missing(&self, required: &[&'static str]) -> Vec<String> {
        required
            .iter()
            .map(|f| f.to_string())
            .filter(|f| !self.features.contains(f.as_str()))
            .collect()
    }
}

/// One kernel candidate: a descriptor plus the facts that
/// decide whether it can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelCandidate {
    /// Operation this candidate implements.
    pub op: KernelOp,
    /// Unique name, e.g. `gemm-avx2`.
    pub name: &'static str,
    /// Implementation backend.
    pub backend: KernelBackend,
    /// CPU features that must all be usable.
    pub requires: &'static [&'static str],
    /// Higher wins among eligible, available candidates.
    /// Scalar is 0; optimized candidates start at 10.
    pub priority: u32,
    /// Whether the implementation is linked into this build.
    pub available: bool,
}

impl KernelCandidate {
    /// Whether this candidate may be selected for `features`.
    #[must_use]
    pub fn is_eligible(&self, features: &FeatureSet) -> bool {
        self.available && features.missing(self.requires).is_empty()
    }

    /// Why this candidate cannot be selected, or `None` when
    /// it can.
    #[must_use]
    pub fn ineligibility(&self, features: &FeatureSet) -> Option<String> {
        if !self.available {
            return Some("implementation not in this build".to_string());
        }
        let missing = features.missing(self.requires);
        if missing.is_empty() {
            None
        } else {
            Some(format!("missing features: {}", missing.join(", ")))
        }
    }
}

/// One entry of a selection report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionEntry {
    pub op: KernelOp,
    pub candidate: &'static str,
    pub backend: KernelBackend,
    pub eligible: bool,
    pub reason: Option<String>,
}

/// The diagnostic report for a selection: for every
/// operation, what was selected and why the others were not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionReport {
    pub entries: Vec<SelectionEntry>,
}

impl SelectionReport {
    /// Render the report as human-readable text.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for entry in &self.entries {
            out.push_str(&format!(
                "{}: {} ({:?})",
                entry.op.name(),
                entry.candidate,
                entry.backend
            ));
            if !entry.eligible
                && let Some(reason) = &entry.reason
            {
                out.push_str(&format!(" — not selected: {reason}"));
            }
            out.push('\n');
        }
        out
    }
}

/// The kernel registry: every candidate, and the selection
/// rule over them.
#[derive(Clone, Debug)]
pub struct Registry {
    candidates: Vec<KernelCandidate>,
}

impl Registry {
    /// The default registry: scalar implementations for all
    /// operations, plus descriptors for optimized candidates
    /// that are not yet implemented (`available: false`).
    #[must_use]
    pub fn default_registry() -> Self {
        let mut candidates = Vec::new();
        for op in KernelOp::ALL {
            candidates.push(KernelCandidate {
                op,
                name: scalar_name(op),
                backend: KernelBackend::Scalar,
                requires: &[],
                priority: 0,
                available: true,
            });
        }
        // Optimized descriptors, in priority order. The AVX2
        // and AVX-512 candidates are available on x86-64
        // builds, where their code is linked in (M3 Slices
        // 2 and 5); the NEON candidates are available on
        // AArch64 builds, where their code is linked in
        // (M3 Slice 4); off their home architecture they
        // are not in this build, so they can never be
        // selected there. SVE is still a descriptor only —
        // no SVE hardware is available to test on.
        let optimized: [KernelCandidate; 14] = [
            KernelCandidate {
                op: KernelOp::Gemm,
                name: "gemm-avx512",
                backend: KernelBackend::Avx512,
                requires: &["avx512f", "avx512bw", "avx512vl"],
                priority: 20,
                available: cfg!(target_arch = "x86_64"),
            },
            KernelCandidate {
                op: KernelOp::Gemm,
                name: "gemm-avx2",
                backend: KernelBackend::Avx2,
                requires: &["avx2", "fma"],
                priority: 10,
                available: cfg!(target_arch = "x86_64"),
            },
            KernelCandidate {
                op: KernelOp::Gemm,
                name: "gemm-neon",
                backend: KernelBackend::Neon,
                requires: &["neon"],
                priority: 10,
                available: cfg!(target_arch = "aarch64"),
            },
            KernelCandidate {
                op: KernelOp::Dot,
                name: "dot-avx2",
                backend: KernelBackend::Avx2,
                requires: &["avx2", "fma"],
                priority: 10,
                available: cfg!(target_arch = "x86_64"),
            },
            KernelCandidate {
                op: KernelOp::Dot,
                name: "dot-neon",
                backend: KernelBackend::Neon,
                requires: &["neon"],
                priority: 10,
                available: cfg!(target_arch = "aarch64"),
            },
            KernelCandidate {
                op: KernelOp::Gemv,
                name: "gemv-avx2",
                backend: KernelBackend::Avx2,
                requires: &["avx2", "fma"],
                priority: 10,
                available: cfg!(target_arch = "x86_64"),
            },
            KernelCandidate {
                op: KernelOp::Gemv,
                name: "gemv-neon",
                backend: KernelBackend::Neon,
                requires: &["neon"],
                priority: 10,
                available: cfg!(target_arch = "aarch64"),
            },
            KernelCandidate {
                op: KernelOp::RmsNorm,
                name: "rmsnorm-avx2",
                backend: KernelBackend::Avx2,
                requires: &["avx2"],
                priority: 10,
                available: cfg!(target_arch = "x86_64"),
            },
            KernelCandidate {
                op: KernelOp::RmsNorm,
                name: "rmsnorm-neon",
                backend: KernelBackend::Neon,
                requires: &["neon"],
                priority: 10,
                available: cfg!(target_arch = "aarch64"),
            },
            // Quantized ops (M4 Slice 3): the implementations
            // live in rci-quant; these descriptors record the
            // dispatch decision. Q4_0 has no SIMD kernel, so
            // the AVX2/NEON candidates cover Q8_0 only — the
            // scalar candidate always remains for Q4_0.
            KernelCandidate {
                op: KernelOp::QuantDot,
                name: "qdot-avx2",
                backend: KernelBackend::Avx2,
                requires: &["avx2", "fma"],
                priority: 10,
                available: cfg!(target_arch = "x86_64"),
            },
            KernelCandidate {
                op: KernelOp::QuantDot,
                name: "qdot-neon",
                backend: KernelBackend::Neon,
                requires: &["neon"],
                priority: 10,
                available: cfg!(target_arch = "aarch64"),
            },
            KernelCandidate {
                op: KernelOp::QuantGemm,
                name: "qgemm-avx512",
                backend: KernelBackend::Avx512,
                requires: &["avx512f", "fma"],
                priority: 11,
                available: cfg!(target_arch = "x86_64"),
            },
            KernelCandidate {
                op: KernelOp::QuantGemm,
                name: "qgemm-avx2",
                backend: KernelBackend::Avx2,
                requires: &["avx2", "fma"],
                priority: 10,
                available: cfg!(target_arch = "x86_64"),
            },
            KernelCandidate {
                op: KernelOp::QuantGemm,
                name: "qgemm-neon",
                backend: KernelBackend::Neon,
                requires: &["neon"],
                priority: 10,
                available: cfg!(target_arch = "aarch64"),
            },
        ];
        candidates.extend(optimized);
        Self { candidates }
    }

    /// Register an additional candidate. Used by tests and
    /// by later milestones to add real implementations.
    pub fn register(&mut self, candidate: KernelCandidate) {
        self.candidates.push(candidate);
    }

    /// All candidates for an operation, in registration order.
    #[must_use]
    pub fn candidates_for(&self, op: KernelOp) -> Vec<KernelCandidate> {
        self.candidates
            .iter()
            .copied()
            .filter(|c| c.op == op)
            .collect()
    }

    /// The candidate that would run for `op` on `features`:
    /// the highest-priority eligible, available candidate.
    /// Ties are broken by registration order, so selection
    /// is deterministic. Returns `None` only when no
    /// candidate is eligible and available — impossible for
    /// the default registry, whose scalar candidate always
    /// qualifies.
    #[must_use]
    pub fn select(&self, op: KernelOp, features: &FeatureSet) -> Option<KernelCandidate> {
        let mut best: Option<KernelCandidate> = None;
        for candidate in self.candidates.iter().copied() {
            if candidate.op != op || !candidate.is_eligible(features) {
                continue;
            }
            // Strictly greater, so the first candidate wins ties.
            if best.is_none_or(|b| candidate.priority > b.priority) {
                best = Some(candidate);
            }
        }
        best
    }

    /// Like [`Registry::select`], but the scalar candidate is
    /// guaranteed: it always returns a candidate for the
    /// default registry, whatever the features are.
    #[must_use]
    pub fn select_or_scalar(&self, op: KernelOp, features: &FeatureSet) -> KernelCandidate {
        self.select(op, features).unwrap_or(KernelCandidate {
            op,
            name: scalar_name(op),
            backend: KernelBackend::Scalar,
            requires: &[],
            priority: 0,
            available: true,
        })
    }

    /// A diagnostic report: for every operation, the selected
    /// candidate, with every other candidate's reason for not
    /// being selected.
    #[must_use]
    pub fn report(&self, features: &FeatureSet) -> SelectionReport {
        let mut entries = Vec::new();
        for op in KernelOp::ALL {
            let selected = self.select_or_scalar(op, features);
            for candidate in self.candidates_for(op) {
                let is_selected = candidate.name == selected.name;
                entries.push(SelectionEntry {
                    op,
                    candidate: candidate.name,
                    backend: candidate.backend,
                    eligible: is_selected,
                    reason: if is_selected {
                        None
                    } else {
                        candidate.ineligibility(features)
                    },
                });
            }
        }
        SelectionReport { entries }
    }

    /// Dispatch a dot product through the selected candidate.
    /// On x86-64 with `avx2`+`fma` usable this runs the AVX2
    /// kernel; on AArch64 with `neon` usable it runs the NEON
    /// kernel; otherwise it runs the scalar kernel. The
    /// selection is recorded in the report.
    ///
    /// # Errors
    ///
    /// [`KernelError`] from the underlying kernel, or
    /// [`KernelError::Unavailable`] if a selected candidate
    /// has no implementation (cannot happen for the default
    /// registry: an AVX2/NEON candidate is only selectable
    /// where its code is linked in and its features are
    /// usable).
    pub fn dot(&self, a: &[f32], b: &[f32], features: &FeatureSet) -> Result<f32, KernelError> {
        match self.select_or_scalar(KernelOp::Dot, features).backend {
            KernelBackend::Scalar => crate::reduce::dot(a, b),
            KernelBackend::Avx2 => dot_avx2(a, b),
            KernelBackend::Neon => dot_neon(a, b),
            _ => Err(KernelError::Unavailable),
        }
    }

    /// Dispatch a GEMM through the selected candidate.
    ///
    /// # Errors
    ///
    /// As for [`Registry::dot`].
    pub fn gemm(&self, call: GemmCall<'_>, features: &FeatureSet) -> Result<(), KernelError> {
        match self.select_or_scalar(KernelOp::Gemm, features).backend {
            KernelBackend::Scalar => {
                crate::gemm::gemm(call.dims, call.a, call.b, call.c, call.alpha, call.beta)
            }
            KernelBackend::Avx2 => gemm_avx2(call),
            KernelBackend::Avx512 => gemm_avx512(call),
            KernelBackend::Neon => gemm_neon(call),
            _ => Err(KernelError::Unavailable),
        }
    }

    /// Dispatch a GEMV through the selected candidate.
    ///
    /// # Errors
    ///
    /// As for [`Registry::dot`].
    pub fn gemv(&self, call: GemvCall<'_>, features: &FeatureSet) -> Result<(), KernelError> {
        match self.select_or_scalar(KernelOp::Gemv, features).backend {
            KernelBackend::Scalar => crate::gemm::gemv(
                call.m, call.n, call.a, call.x, call.y, call.alpha, call.beta,
            ),
            KernelBackend::Avx2 => gemv_avx2(call),
            KernelBackend::Neon => gemv_neon(call),
            _ => Err(KernelError::Unavailable),
        }
    }

    /// Dispatch RMSNorm through the selected candidate.
    ///
    /// # Errors
    ///
    /// As for [`Registry::dot`].
    pub fn rmsnorm(
        &self,
        x: &[f32],
        weight: Option<&[f32]>,
        eps: f32,
        out: &mut [f32],
        features: &FeatureSet,
    ) -> Result<(), KernelError> {
        match self.select_or_scalar(KernelOp::RmsNorm, features).backend {
            KernelBackend::Scalar => crate::rmsnorm::rmsnorm(x, weight, eps, out),
            KernelBackend::Avx2 => rmsnorm_avx2(x, weight, eps, out),
            KernelBackend::Neon => rmsnorm_neon(x, weight, eps, out),
            _ => Err(KernelError::Unavailable),
        }
    }
}

/// AVX2 dispatch helpers. On x86-64 they call the AVX2
/// kernels in [`crate::avx2`]; on other architectures the
/// AVX2 candidates are `available: false`, so dispatch can
/// never select them there — these stubs are unreachable
/// through the default registry and exist only so the
/// `match` arms above compile on every target.
#[cfg(target_arch = "x86_64")]
fn dot_avx2(a: &[f32], b: &[f32]) -> Result<f32, KernelError> {
    crate::avx2::dot_avx2(a, b)
}

#[cfg(not(target_arch = "x86_64"))]
fn dot_avx2(_a: &[f32], _b: &[f32]) -> Result<f32, KernelError> {
    Err(KernelError::Unavailable)
}

#[cfg(target_arch = "x86_64")]
fn gemm_avx2(call: GemmCall<'_>) -> Result<(), KernelError> {
    crate::avx2::gemm_avx2(call.dims, call.a, call.b, call.c, call.alpha, call.beta)
}

#[cfg(not(target_arch = "x86_64"))]
fn gemm_avx2(_call: GemmCall<'_>) -> Result<(), KernelError> {
    Err(KernelError::Unavailable)
}

/// AVX-512 dispatch helper. On x86-64 it calls the AVX-512
/// GEMM in [`crate::avx512`]; on other architectures the
/// AVX-512 candidate is `available: false`, so dispatch can
/// never select it there — this stub is unreachable through
/// the default registry and exists only so the `match` arm
/// above compiles on every target.
#[cfg(target_arch = "x86_64")]
fn gemm_avx512(call: GemmCall<'_>) -> Result<(), KernelError> {
    crate::avx512::gemm_avx512(call.dims, call.a, call.b, call.c, call.alpha, call.beta)
}

#[cfg(not(target_arch = "x86_64"))]
fn gemm_avx512(_call: GemmCall<'_>) -> Result<(), KernelError> {
    Err(KernelError::Unavailable)
}

#[cfg(target_arch = "x86_64")]
fn gemv_avx2(call: GemvCall<'_>) -> Result<(), KernelError> {
    crate::avx2::gemv_avx2(
        call.m, call.n, call.a, call.x, call.y, call.alpha, call.beta,
    )
}

#[cfg(not(target_arch = "x86_64"))]
fn gemv_avx2(_call: GemvCall<'_>) -> Result<(), KernelError> {
    Err(KernelError::Unavailable)
}

#[cfg(target_arch = "x86_64")]
fn rmsnorm_avx2(
    x: &[f32],
    weight: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    crate::avx2::rmsnorm_avx2(x, weight, eps, out)
}

#[cfg(not(target_arch = "x86_64"))]
fn rmsnorm_avx2(
    _x: &[f32],
    _weight: Option<&[f32]>,
    _eps: f32,
    _out: &mut [f32],
) -> Result<(), KernelError> {
    Err(KernelError::Unavailable)
}

/// NEON dispatch helpers. On AArch64 they call the NEON
/// kernels in [`crate::neon`]; on other architectures the
/// NEON candidates are `available: false`, so dispatch can
/// never select them there — these stubs are unreachable
/// through the default registry and exist only so the
/// `match` arms above compile on every target.
#[cfg(target_arch = "aarch64")]
fn dot_neon(a: &[f32], b: &[f32]) -> Result<f32, KernelError> {
    crate::neon::dot_neon(a, b)
}

#[cfg(not(target_arch = "aarch64"))]
fn dot_neon(_a: &[f32], _b: &[f32]) -> Result<f32, KernelError> {
    Err(KernelError::Unavailable)
}

#[cfg(target_arch = "aarch64")]
fn gemm_neon(call: GemmCall<'_>) -> Result<(), KernelError> {
    crate::neon::gemm_neon(call.dims, call.a, call.b, call.c, call.alpha, call.beta)
}

#[cfg(not(target_arch = "aarch64"))]
fn gemm_neon(_call: GemmCall<'_>) -> Result<(), KernelError> {
    Err(KernelError::Unavailable)
}

#[cfg(target_arch = "aarch64")]
fn gemv_neon(call: GemvCall<'_>) -> Result<(), KernelError> {
    crate::neon::gemv_neon(
        call.m, call.n, call.a, call.x, call.y, call.alpha, call.beta,
    )
}

#[cfg(not(target_arch = "aarch64"))]
fn gemv_neon(_call: GemvCall<'_>) -> Result<(), KernelError> {
    Err(KernelError::Unavailable)
}

#[cfg(target_arch = "aarch64")]
fn rmsnorm_neon(
    x: &[f32],
    weight: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    crate::neon::rmsnorm_neon(x, weight, eps, out)
}

#[cfg(not(target_arch = "aarch64"))]
fn rmsnorm_neon(
    _x: &[f32],
    _weight: Option<&[f32]>,
    _eps: f32,
    _out: &mut [f32],
) -> Result<(), KernelError> {
    Err(KernelError::Unavailable)
}

/// Arguments for a registry-dispatched GEMM.
pub struct GemmCall<'a> {
    pub dims: GemmDims,
    pub a: &'a [f32],
    pub b: &'a [f32],
    pub c: &'a mut [f32],
    pub alpha: f32,
    pub beta: f32,
}

/// Arguments for a registry-dispatched GEMV.
pub struct GemvCall<'a> {
    pub m: usize,
    pub n: usize,
    pub a: &'a [f32],
    pub x: &'a [f32],
    pub y: &'a mut [f32],
    pub alpha: f32,
    pub beta: f32,
}

fn scalar_name(op: KernelOp) -> &'static str {
    match op {
        KernelOp::Add => "add-scalar",
        KernelOp::Mul => "mul-scalar",
        KernelOp::Dot => "dot-scalar",
        KernelOp::Gemm => "gemm-scalar",
        KernelOp::Gemv => "gemv-scalar",
        KernelOp::RmsNorm => "rmsnorm-scalar",
        KernelOp::Sigmoid => "sigmoid-scalar",
        KernelOp::Silu => "silu-scalar",
        KernelOp::QuantDot => "qdot-scalar",
        KernelOp::QuantGemm => "qgemm-scalar",
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::default_registry()
    }
}
