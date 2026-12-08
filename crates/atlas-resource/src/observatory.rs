//! M6.1 — Read-only system resource observatory.
//!
//! Collects actual environment information where supported on macOS ARM64 and
//! Linux ARM64, **distinguishing measured values from unavailable ones** (via
//! `Option`). Read-only; no elevated privileges; no personal data or file
//! contents collected. Unavailable metrics are reported as `None`, never faked.

use serde::{Deserialize, Serialize};

/// A snapshot of the computational environment. `None` = unavailable/unmeasured.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemSnapshot {
    /// Logical CPU cores available to the process (measured).
    pub cpu_cores: Option<usize>,
    /// Total physical memory (bytes), if measurable.
    pub total_memory_bytes: Option<u64>,
    /// Available/free memory (bytes), if measurable.
    pub available_memory_bytes: Option<u64>,
    /// Platform string (measured).
    pub platform: String,
    /// Architecture (measured).
    pub arch: String,
}

fn cores() -> Option<usize> {
    std::thread::available_parallelism().ok().map(|n| n.get())
}

#[cfg(target_os = "macos")]
fn total_memory() -> Option<u64> {
    // Read-only sysctl; no privileges required.
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u64>()
        .ok()
}

#[cfg(target_os = "macos")]
fn available_memory() -> Option<u64> {
    // Derive free+inactive pages from vm_stat (read-only).
    let out = std::process::Command::new("vm_stat").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let page_size: u64 = 16384; // Apple Silicon page size
    let mut free_pages = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Pages free:") {
            free_pages += rest
                .trim()
                .trim_end_matches('.')
                .parse::<u64>()
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("Pages inactive:") {
            free_pages += rest
                .trim()
                .trim_end_matches('.')
                .parse::<u64>()
                .unwrap_or(0);
        }
    }
    if free_pages > 0 {
        Some(free_pages * page_size)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
fn total_memory() -> Option<u64> {
    read_meminfo("MemTotal:")
}

#[cfg(target_os = "linux")]
fn available_memory() -> Option<u64> {
    read_meminfo("MemAvailable:")
}

#[cfg(target_os = "linux")]
fn read_meminfo(key: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            // Value is in kB.
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn total_memory() -> Option<u64> {
    None
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn available_memory() -> Option<u64> {
    None
}

/// Captures a snapshot of the current environment.
#[must_use]
pub fn snapshot() -> SystemSnapshot {
    SystemSnapshot {
        cpu_cores: cores(),
        total_memory_bytes: total_memory(),
        available_memory_bytes: available_memory(),
        platform: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_reports_cores_and_arch() {
        let s = snapshot();
        assert!(
            s.cpu_cores.unwrap_or(0) >= 1,
            "must measure at least one core"
        );
        assert!(!s.arch.is_empty());
        assert!(!s.platform.is_empty());
        // Memory may be None on unsupported platforms, but on this host (macOS
        // ARM64) total memory should be measurable.
        if s.platform == "macos" || s.platform == "linux" {
            assert!(
                s.total_memory_bytes.is_some(),
                "expected measurable total memory"
            );
        }
    }

    #[test]
    fn snapshot_serializes() {
        let s = snapshot();
        let j = serde_json::to_string(&s).unwrap();
        let back: SystemSnapshot = serde_json::from_str(&j).unwrap();
        assert_eq!(s, back);
    }
}
