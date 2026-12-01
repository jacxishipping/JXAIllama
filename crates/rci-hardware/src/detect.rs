//! CPU feature detection for `rci-hardware`.
//!
//! Detection never executes an optional instruction. On x86-64 it
//! uses CPUID (via `raw-cpuid`, which only executes CPUID) for
//! advertisement, and `std::arch::is_x86_feature_detected!` for
//! usability — the standard library's check includes the OS XCR0
//! state, so a feature the OS has not enabled is not reported
//! usable. On AArch64 it uses
//! `std::arch::is_aarch64_feature_detected!`, which reads the
//! kernel-provided HWCAP values.
//!
//! Features the standard library cannot assess for OS usability
//! (AMX tile state, which needs an explicit XCR0 check) are
//! reported advertised-only: `os_usable = None`, `usable = false`.
//! That is conservative and deliberate — never claim usability
//! without the OS check.

use crate::types::FeatureInfo;

fn std_feature(name: &str, advertised: bool, std_detected: bool) -> FeatureInfo {
    let os_usable = if std_detected {
        Some(true)
    } else if advertised {
        // Hardware advertises it, but the runtime check (which
        // includes OS state) says it is not usable here.
        Some(false)
    } else {
        None
    };
    FeatureInfo::new(name, advertised, os_usable, std_detected)
}

#[cfg(target_arch = "x86_64")]
fn advertised_only(name: &str, advertised: bool) -> FeatureInfo {
    FeatureInfo::new(name, advertised, None, false)
}

/// Feature probe for the current architecture.
#[must_use]
pub fn detect_features() -> Vec<FeatureInfo> {
    #[cfg(target_arch = "x86_64")]
    {
        detect_x86_features()
    }
    #[cfg(target_arch = "aarch64")]
    {
        detect_aarch64_features()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Vec::new()
    }
}

#[cfg(target_arch = "x86_64")]
fn detect_x86_features() -> Vec<FeatureInfo> {
    use raw_cpuid::CpuId;
    let cpuid = CpuId::new();
    let leaf1 = cpuid.get_feature_info();
    let leaf7 = cpuid.get_extended_feature_info();

    // Advertisement from CPUID, falling back to the std check
    // (which itself implies the hardware is present) when a leaf
    // is unavailable.
    let adv = |cpuid_flag: Option<bool>, std_flag: bool| cpuid_flag.unwrap_or(std_flag);

    let mut out = Vec::new();
    let mut push = |name: &str, advertised: bool, std_detected: bool| {
        out.push(std_feature(name, advertised, std_detected));
    };

    push(
        "sse",
        adv(
            leaf1.as_ref().map(|f| f.has_sse()),
            std::arch::is_x86_feature_detected!("sse"),
        ),
        std::arch::is_x86_feature_detected!("sse"),
    );
    push(
        "sse2",
        adv(
            leaf1.as_ref().map(|f| f.has_sse2()),
            std::arch::is_x86_feature_detected!("sse2"),
        ),
        std::arch::is_x86_feature_detected!("sse2"),
    );
    push(
        "sse3",
        adv(
            leaf1.as_ref().map(|f| f.has_sse3()),
            std::arch::is_x86_feature_detected!("sse3"),
        ),
        std::arch::is_x86_feature_detected!("sse3"),
    );
    push(
        "ssse3",
        adv(
            leaf1.as_ref().map(|f| f.has_ssse3()),
            std::arch::is_x86_feature_detected!("ssse3"),
        ),
        std::arch::is_x86_feature_detected!("ssse3"),
    );
    push(
        "sse4.1",
        adv(
            leaf1.as_ref().map(|f| f.has_sse41()),
            std::arch::is_x86_feature_detected!("sse4.1"),
        ),
        std::arch::is_x86_feature_detected!("sse4.1"),
    );
    push(
        "sse4.2",
        adv(
            leaf1.as_ref().map(|f| f.has_sse42()),
            std::arch::is_x86_feature_detected!("sse4.2"),
        ),
        std::arch::is_x86_feature_detected!("sse4.2"),
    );
    push(
        "popcnt",
        adv(
            leaf1.as_ref().map(|f| f.has_popcnt()),
            std::arch::is_x86_feature_detected!("popcnt"),
        ),
        std::arch::is_x86_feature_detected!("popcnt"),
    );
    push(
        "aes",
        adv(
            leaf1.as_ref().map(|f| f.has_aesni()),
            std::arch::is_x86_feature_detected!("aes"),
        ),
        std::arch::is_x86_feature_detected!("aes"),
    );
    push(
        "pclmulqdq",
        adv(
            leaf1.as_ref().map(|f| f.has_pclmulqdq()),
            std::arch::is_x86_feature_detected!("pclmulqdq"),
        ),
        std::arch::is_x86_feature_detected!("pclmulqdq"),
    );
    push(
        "fma",
        adv(
            leaf1.as_ref().map(|f| f.has_fma()),
            std::arch::is_x86_feature_detected!("fma"),
        ),
        std::arch::is_x86_feature_detected!("fma"),
    );
    push(
        "f16c",
        adv(
            leaf1.as_ref().map(|f| f.has_f16c()),
            std::arch::is_x86_feature_detected!("f16c"),
        ),
        std::arch::is_x86_feature_detected!("f16c"),
    );
    push(
        "avx",
        adv(
            leaf1.as_ref().map(|f| f.has_avx()),
            std::arch::is_x86_feature_detected!("avx"),
        ),
        std::arch::is_x86_feature_detected!("avx"),
    );
    push(
        "bmi1",
        adv(
            leaf7.as_ref().map(|f| f.has_bmi1()),
            std::arch::is_x86_feature_detected!("bmi1"),
        ),
        std::arch::is_x86_feature_detected!("bmi1"),
    );
    push(
        "bmi2",
        adv(
            leaf7.as_ref().map(|f| f.has_bmi2()),
            std::arch::is_x86_feature_detected!("bmi2"),
        ),
        std::arch::is_x86_feature_detected!("bmi2"),
    );
    push(
        "avx2",
        adv(
            leaf7.as_ref().map(|f| f.has_avx2()),
            std::arch::is_x86_feature_detected!("avx2"),
        ),
        std::arch::is_x86_feature_detected!("avx2"),
    );
    push(
        "avx512f",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512f()),
            std::arch::is_x86_feature_detected!("avx512f"),
        ),
        std::arch::is_x86_feature_detected!("avx512f"),
    );
    push(
        "avx512dq",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512dq()),
            std::arch::is_x86_feature_detected!("avx512dq"),
        ),
        std::arch::is_x86_feature_detected!("avx512dq"),
    );
    push(
        "avx512cd",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512cd()),
            std::arch::is_x86_feature_detected!("avx512cd"),
        ),
        std::arch::is_x86_feature_detected!("avx512cd"),
    );
    push(
        "avx512bw",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512bw()),
            std::arch::is_x86_feature_detected!("avx512bw"),
        ),
        std::arch::is_x86_feature_detected!("avx512bw"),
    );
    push(
        "avx512vl",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512vl()),
            std::arch::is_x86_feature_detected!("avx512vl"),
        ),
        std::arch::is_x86_feature_detected!("avx512vl"),
    );
    push(
        "avx512vbmi",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512vbmi()),
            std::arch::is_x86_feature_detected!("avx512vbmi"),
        ),
        std::arch::is_x86_feature_detected!("avx512vbmi"),
    );
    push(
        "avx512vbmi2",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512vbmi2()),
            std::arch::is_x86_feature_detected!("avx512vbmi2"),
        ),
        std::arch::is_x86_feature_detected!("avx512vbmi2"),
    );
    push(
        "avx512vnni",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512vnni()),
            std::arch::is_x86_feature_detected!("avx512vnni"),
        ),
        std::arch::is_x86_feature_detected!("avx512vnni"),
    );
    push(
        "avx512bitalg",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512bitalg()),
            std::arch::is_x86_feature_detected!("avx512bitalg"),
        ),
        std::arch::is_x86_feature_detected!("avx512bitalg"),
    );
    push(
        "avx512vpopcntdq",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512vpopcntdq()),
            std::arch::is_x86_feature_detected!("avx512vpopcntdq"),
        ),
        std::arch::is_x86_feature_detected!("avx512vpopcntdq"),
    );
    push(
        "avx512bf16",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512_bf16()),
            std::arch::is_x86_feature_detected!("avx512bf16"),
        ),
        std::arch::is_x86_feature_detected!("avx512bf16"),
    );
    push(
        "avx512ifma",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512_ifma()),
            std::arch::is_x86_feature_detected!("avx512ifma"),
        ),
        std::arch::is_x86_feature_detected!("avx512ifma"),
    );
    push(
        "avx512fp16",
        adv(
            leaf7.as_ref().map(|f| f.has_avx512_fp16()),
            std::arch::is_x86_feature_detected!("avx512fp16"),
        ),
        std::arch::is_x86_feature_detected!("avx512fp16"),
    );
    push(
        "avxvnni",
        adv(
            leaf7.as_ref().map(|f| f.has_avx_vnni()),
            std::arch::is_x86_feature_detected!("avxvnni"),
        ),
        std::arch::is_x86_feature_detected!("avxvnni"),
    );
    push(
        "gfni",
        adv(
            leaf7.as_ref().map(|f| f.has_gfni()),
            std::arch::is_x86_feature_detected!("gfni"),
        ),
        std::arch::is_x86_feature_detected!("gfni"),
    );
    push(
        "vaes",
        adv(
            leaf7.as_ref().map(|f| f.has_vaes()),
            std::arch::is_x86_feature_detected!("vaes"),
        ),
        std::arch::is_x86_feature_detected!("vaes"),
    );
    push(
        "vpclmulqdq",
        adv(
            leaf7.as_ref().map(|f| f.has_vpclmulqdq()),
            std::arch::is_x86_feature_detected!("vpclmulqdq"),
        ),
        std::arch::is_x86_feature_detected!("vpclmulqdq"),
    );
    push(
        "sha",
        adv(
            leaf7.as_ref().map(|f| f.has_sha()),
            std::arch::is_x86_feature_detected!("sha"),
        ),
        std::arch::is_x86_feature_detected!("sha"),
    );
    // RDRAND has no CPUID leaf in raw-cpuid's public API used here;
    // the std check implies hardware presence, so advertisement
    // follows it and usability is the std result.
    let rdrand = std::arch::is_x86_feature_detected!("rdrand");
    out.push(std_feature("rdrand", rdrand, rdrand));

    // AMX: CPUID advertisement only. The OS tile-state (XCR0)
    // check is not implemented, so these are never reported usable.
    out.push(advertised_only(
        "amx-tile",
        leaf7.as_ref().is_some_and(|f| f.has_amx_tile()),
    ));
    out.push(advertised_only(
        "amx-bf16",
        leaf7.as_ref().is_some_and(|f| f.has_amx_bf16()),
    ));
    out.push(advertised_only(
        "amx-int8",
        leaf7.as_ref().is_some_and(|f| f.has_amx_int8()),
    ));

    out
}

#[cfg(target_arch = "aarch64")]
fn detect_aarch64_features() -> Vec<FeatureInfo> {
    // HWCAP is kernel-provided, so detection already reflects what
    // the OS exposes to this process.
    let mut out = Vec::new();
    for (name, detected) in [
        ("neon", std::arch::is_aarch64_feature_detected!("neon")),
        ("sve", std::arch::is_aarch64_feature_detected!("sve")),
        ("sve2", std::arch::is_aarch64_feature_detected!("sve2")),
        (
            "dotprod",
            std::arch::is_aarch64_feature_detected!("dotprod"),
        ),
        ("i8mm", std::arch::is_aarch64_feature_detected!("i8mm")),
        ("bf16", std::arch::is_aarch64_feature_detected!("bf16")),
        ("fp16", std::arch::is_aarch64_feature_detected!("fp16")),
    ] {
        out.push(std_feature(name, detected, detected));
    }
    out
}

/// `(vendor, model_name, family, model, stepping)` from CPUID.
pub type X86Identity = (
    Option<String>,
    Option<String>,
    Option<u32>,
    Option<u32>,
    Option<u32>,
);

/// x86-64 CPU identity from CPUID, if available.
#[cfg(target_arch = "x86_64")]
#[must_use]
pub fn x86_identity() -> X86Identity {
    use raw_cpuid::CpuId;
    let cpuid = CpuId::new();
    let vendor = cpuid.get_vendor_info().map(|v| v.as_str().to_string());
    let model_name = cpuid
        .get_processor_brand_string()
        .map(|b| b.as_str().to_string());
    let (family, model, stepping) = match cpuid.get_feature_info() {
        Some(f) => (
            Some(u32::from(f.family_id())),
            Some(u32::from(f.model_id())),
            Some(u32::from(f.stepping_id())),
        ),
        None => (None, None, None),
    };
    (vendor, model_name, family, model, stepping)
}

#[cfg(not(target_arch = "x86_64"))]
#[must_use]
pub fn x86_identity() -> X86Identity {
    (None, None, None, None, None)
}
