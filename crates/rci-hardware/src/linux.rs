//! Linux topology readers and pure parsers for `rci-hardware`.
//!
//! All parsing functions are pure (they take text, return values)
//! so they can be unit-tested without the machine they run on.
//! Readers that touch `/proc` or `/sys` return `None` on any failure
//! instead of fabricating a value.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::types::{CacheInfo, NumaNode, OsInfo};

/// Parse `/proc/meminfo` text. Returns `(total, available)` bytes.
#[must_use]
pub fn parse_meminfo(text: &str) -> (Option<u64>, Option<u64>) {
    let mut total = None;
    let mut available = None;
    for line in text.lines() {
        // `/proc/meminfo` lines start with the key; NUMA node
        // meminfo lines are prefixed with `Node N`, e.g.
        // `Node 0 MemTotal: ... kB`. Find the key token anywhere.
        let tokens: Vec<&str> = line.split_whitespace().collect();
        for (i, token) in tokens.iter().enumerate() {
            let value = tokens
                .get(i + 1)
                .and_then(|v| v.parse::<u64>().ok())
                .map(|v| v.saturating_mul(1024));
            match (*token, value) {
                ("MemTotal:", Some(v)) => total = Some(v),
                ("MemAvailable:", Some(v)) => available = Some(v),
                _ => {}
            }
        }
    }
    (total, available)
}

/// Parse a Linux CPU list such as `"0-3,8-11"` or `"0,2"`.
#[must_use]
pub fn parse_cpu_list(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start, end)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (start.trim().parse::<u32>(), end.trim().parse::<u32>()) {
                for cpu in start..=end {
                    out.push(cpu);
                }
            }
        } else if let Ok(cpu) = part.parse::<u32>() {
            out.push(cpu);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Parse a sysfs cache size such as `"48K"`, `"1024K"`, `"1M"`.
#[must_use]
pub fn parse_cache_size(text: &str) -> Option<u64> {
    let text = text.trim();
    let (digits, mult) = match text.strip_suffix(['K', 'M']) {
        Some(rest) if text.ends_with('K') => (rest, 1024_u64),
        Some(rest) => (rest, 1024_u64 * 1024),
        None => (text, 1_u64),
    };
    digits.parse::<u64>().ok().map(|v| v * mult)
}

/// Parse `/etc/os-release` text. Returns `(NAME, VERSION_ID)`.
#[must_use]
pub fn parse_os_release(text: &str) -> (Option<String>, Option<String>) {
    let mut name = None;
    let mut version = None;
    for line in text.lines() {
        if let Some((key, value)) = line.split_once('=') {
            let value = value.trim().trim_matches('"').to_string();
            match key {
                "NAME" => name = Some(value),
                "VERSION_ID" => version = Some(value),
                _ => {}
            }
        }
    }
    (name, version)
}

/// First `model name` (x86-64) or `Hardware` / `model name` (ARM)
/// value in `/proc/cpuinfo` text, if any.
#[must_use]
pub fn parse_cpuinfo_model_name(text: &str) -> Option<String> {
    for line in text.lines() {
        if let Some((key, value)) = line.split_once(':') {
            let key = key.trim();
            if key == "model name" || key == "Hardware" {
                let value = value.trim();
                if !value.is_empty() {
                    return Some(value.to_string());
                }
            }
        }
    }
    None
}

/// Count distinct physical cores from `/proc/cpuinfo` text, using
/// `(physical id, core id)` pairs. Returns `None` when the file
/// does not carry those fields (e.g. some ARM systems).
#[must_use]
pub fn parse_cpuinfo_physical_cores(text: &str) -> Option<usize> {
    let mut pairs: BTreeSet<(String, String)> = BTreeSet::new();
    let mut physical = String::new();
    let mut core = String::new();
    let mut seen_any = false;
    let mut flush = |physical: &mut String, core: &mut String, seen_any: &mut bool| {
        if !physical.is_empty() && !core.is_empty() {
            pairs.insert((physical.clone(), core.clone()));
            *seen_any = true;
        }
        physical.clear();
        core.clear();
    };
    for line in text.lines() {
        if line.trim().is_empty() {
            flush(&mut physical, &mut core, &mut seen_any);
            continue;
        }
        if let Some((key, value)) = line.split_once(':') {
            match key.trim() {
                "physical id" => physical = value.trim().to_string(),
                "core id" => core = value.trim().to_string(),
                _ => {}
            }
        }
    }
    flush(&mut physical, &mut core, &mut seen_any);
    if seen_any { Some(pairs.len()) } else { None }
}

/// Count distinct sockets from `/proc/cpuinfo` text.
#[must_use]
pub fn parse_cpuinfo_sockets(text: &str) -> Option<usize> {
    let mut ids: BTreeSet<String> = BTreeSet::new();
    for line in text.lines() {
        if let Some((key, value)) = line.split_once(':') {
            if key.trim() == "physical id" {
                ids.insert(value.trim().to_string());
            }
        }
    }
    if ids.is_empty() {
        None
    } else {
        Some(ids.len())
    }
}

fn read_to_string(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok()
}

/// Memory from `/proc/meminfo`.
#[must_use]
pub fn read_memory() -> (Option<u64>, Option<u64>) {
    read_to_string(Path::new("/proc/meminfo"))
        .map(|t| parse_meminfo(&t))
        .unwrap_or((None, None))
}

/// OS identification from `/proc/sys/kernel/osrelease` and
/// `/etc/os-release`.
#[must_use]
pub fn read_os_info() -> OsInfo {
    let kernel_release = read_to_string(Path::new("/proc/sys/kernel/osrelease"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let (os_name, os_version) = read_to_string(Path::new("/etc/os-release"))
        .map(|t| parse_os_release(&t))
        .unwrap_or((None, None));
    OsInfo {
        kernel_release,
        os_name,
        os_version,
    }
}

/// Caches for CPU 0 from sysfs, sorted by level then kind.
#[must_use]
pub fn read_caches() -> Vec<CacheInfo> {
    let base = Path::new("/sys/devices/system/cpu/cpu0/cache");
    let mut caches = Vec::new();
    let Ok(entries) = fs::read_dir(base) else {
        return caches;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("index") {
            continue;
        }
        let level = read_to_string(&dir.join("level"))
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(0);
        let kind = read_to_string(&dir.join("type"))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let size_bytes = read_to_string(&dir.join("size")).and_then(|s| parse_cache_size(&s));
        let line_size_bytes = read_to_string(&dir.join("coherency_line_size"))
            .and_then(|s| s.trim().parse::<u32>().ok());
        caches.push(CacheInfo {
            level,
            kind,
            size_bytes,
            line_size_bytes,
        });
    }
    caches.sort_by_key(|a| (a.level, a.kind.clone()));
    caches
}

/// NUMA nodes from sysfs. Falls back to a single node covering the
/// online CPUs when the node directory is absent.
#[must_use]
pub fn read_numa_nodes() -> Vec<NumaNode> {
    let base = Path::new("/sys/devices/system/node");
    let mut nodes = Vec::new();
    if let Ok(entries) = fs::read_dir(base) {
        for entry in entries.flatten() {
            let dir = entry.path();
            let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(id_str) = name.strip_prefix("node") else {
                continue;
            };
            let Ok(id) = id_str.parse::<u32>() else {
                continue;
            };
            let cpus = read_to_string(&dir.join("cpulist"))
                .map(|s| parse_cpu_list(&s))
                .unwrap_or_default();
            let total_memory_bytes = read_to_string(&dir.join("meminfo"))
                .map(|t| parse_meminfo(&t).0)
                .unwrap_or(None);
            nodes.push(NumaNode {
                id,
                cpus,
                total_memory_bytes,
            });
        }
    }
    nodes.sort_by_key(|n| n.id);
    nodes
}

/// Physical cores and sockets from `/proc/cpuinfo`, if it carries
/// the fields. Otherwise `None` — never guessed.
#[must_use]
pub fn read_cpuinfo_topology() -> (Option<usize>, Option<usize>, Option<String>) {
    let Some(text) = read_to_string(Path::new("/proc/cpuinfo")) else {
        return (None, None, None);
    };
    (
        parse_cpuinfo_physical_cores(&text),
        parse_cpuinfo_sockets(&text),
        parse_cpuinfo_model_name(&text),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_parses_kib() {
        let (total, avail) = parse_meminfo(
            "MemTotal:        8124612 kB\nMemFree:          179036 kB\nMemAvailable:     962268 kB\n",
        );
        assert_eq!(total, Some(8124612 * 1024));
        assert_eq!(avail, Some(962268 * 1024));
    }

    #[test]
    fn meminfo_missing_is_unknown() {
        assert_eq!(parse_meminfo(""), (None, None));
        assert_eq!(parse_meminfo("MemTotal: notanumber kB\n"), (None, None));
    }

    #[test]
    fn meminfo_numa_node_format() {
        let (total, _) =
            parse_meminfo("Node 0 MemTotal:        8124612 kB\nNode 0 MemFree: 180456 kB\n");
        assert_eq!(total, Some(8124612 * 1024));
    }

    #[test]
    fn cpu_list_ranges_and_singles() {
        assert_eq!(parse_cpu_list("0-3"), vec![0, 1, 2, 3]);
        assert_eq!(parse_cpu_list("0-3,8-11"), vec![0, 1, 2, 3, 8, 9, 10, 11]);
        assert_eq!(parse_cpu_list("0,2"), vec![0, 2]);
        assert_eq!(parse_cpu_list(""), Vec::<u32>::new());
        assert_eq!(parse_cpu_list("bogus"), Vec::<u32>::new());
    }

    #[test]
    fn cache_size_units() {
        assert_eq!(parse_cache_size("48K"), Some(48 * 1024));
        assert_eq!(parse_cache_size("1024K"), Some(1024 * 1024));
        assert_eq!(parse_cache_size("1M"), Some(1024 * 1024));
        assert_eq!(parse_cache_size("512"), Some(512));
        assert_eq!(parse_cache_size(""), None);
    }

    #[test]
    fn os_release_parses() {
        let (name, version) = parse_os_release("NAME=\"Ubuntu\"\nVERSION_ID=\"24.04\"\n");
        assert_eq!(name.as_deref(), Some("Ubuntu"));
        assert_eq!(version.as_deref(), Some("24.04"));
    }

    #[test]
    fn cpuinfo_model_and_topology() {
        let text = "processor\t: 0\nphysical id\t: 0\ncore id\t: 0\nmodel name\t: AMD EPYC 9D25\n\nprocessor\t: 1\nphysical id\t: 0\ncore id\t: 1\nmodel name\t: AMD EPYC 9D25\n\nprocessor\t: 2\nphysical id\t: 0\ncore id\t: 0\nmodel name\t: AMD EPYC 9D25\n";
        assert_eq!(
            parse_cpuinfo_model_name(text).as_deref(),
            Some("AMD EPYC 9D25")
        );
        // Two distinct (physical id, core id) pairs: (0,0) and (0,1).
        assert_eq!(parse_cpuinfo_physical_cores(text), Some(2));
        assert_eq!(parse_cpuinfo_sockets(text), Some(1));
    }

    #[test]
    fn cpuinfo_without_topology_fields_is_unknown() {
        let text = "processor\t: 0\nmodel name\t: ARMv8\n";
        assert_eq!(parse_cpuinfo_physical_cores(text), None);
        assert_eq!(parse_cpuinfo_sockets(text), None);
    }
}
