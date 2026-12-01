use rci_hardware::{Architecture, discover};

#[test]
fn discover_matches_compiled_architecture() {
    let info = discover();
    assert_eq!(info.architecture, Architecture::current());
}

#[test]
fn discover_reports_at_least_one_logical_core() {
    let info = discover();
    assert!(info.logical_cores.unwrap_or(0) >= 1);
}

#[test]
fn usable_features_are_advertised() {
    // The core invariant of this crate: usability is never claimed
    // on advertisement alone, and a usable feature must be advertised.
    let info = discover();
    for feature in &info.features {
        if feature.usable {
            assert!(
                feature.advertised,
                "usable but not advertised: {}",
                feature.name
            );
            assert_eq!(feature.os_usable, Some(true));
        }
        if feature.advertised && feature.os_usable == Some(false) {
            assert!(!feature.usable);
        }
    }
}

#[test]
fn discover_is_deterministic() {
    let mut first = discover();
    let mut second = discover();
    // Available memory changes as the system runs (and as
    // other test processes allocate), so it is not part of
    // the deterministic hardware identity.
    first.available_memory_bytes = None;
    second.available_memory_bytes = None;
    assert_eq!(first, second);
}

#[test]
fn json_round_trips() {
    let info = discover();
    let json = info.to_json().expect("hardware report serializes");
    let parsed: rci_hardware::HardwareInfo =
        serde_json::from_str(&json).expect("hardware report parses");
    assert_eq!(info, parsed);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn x86_reports_vendor_and_model() {
    let info = discover();
    // On any real x86-64 machine CPUID provides these; if they are
    // absent here the test fails loudly instead of fabricating them.
    assert!(info.vendor.is_some(), "x86 vendor unknown");
    assert!(info.model_name.is_some(), "x86 model name unknown");
    assert!(!info.features.is_empty());
    // Baseline features are present on every x86-64 machine.
    assert!(info.feature("sse").is_some_and(|f| f.usable));
    assert!(info.feature("sse2").is_some_and(|f| f.usable));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn amx_is_never_reported_usable_without_os_check() {
    let info = discover();
    for name in ["amx-tile", "amx-bf16", "amx-int8"] {
        if let Some(feature) = info.feature(name) {
            assert!(!feature.usable, "{name} must not be reported usable");
            assert_eq!(feature.os_usable, None);
        }
    }
}
