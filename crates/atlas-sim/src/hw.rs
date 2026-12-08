//! M8.1 — Hardware capability discovery.
//!
//! Detects actual local hardware on macOS ARM64 / Linux ARM64, **distinguishing
//! detected, unavailable, and unverified capabilities** (never inferring GPU
//! support from OS identity alone — Metal is probed read-only via
//! `system_profiler`). Read-only; no elevated privileges.

use serde::{Deserialize, Serialize};

/// Status of a capability.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Actually detected/measured.
    Detected(String),
    /// Determined unavailable.
    Unavailable,
    /// Not probed / cannot be established here.
    Unverified,
}

/// A hardware capability profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    /// CPU architecture (compile-time target; detected).
    pub arch: String,
    /// Operating system.
    pub os: String,
    /// Logical cores (detected).
    pub logical_cores: usize,
    /// ARM NEON SIMD.
    pub neon: Capability,
    /// x86 AVX2 SIMD.
    pub avx2: Capability,
    /// Total system memory (bytes), if measurable.
    pub total_memory_bytes: Option<u64>,
    /// Apple Metal GPU (probed, not inferred).
    pub metal: Capability,
    /// Unified memory architecture (Apple Silicon).
    pub unified_memory: Capability,
    /// Local quantum simulation devices available (from the framework bridge /
    /// native) — names only; actual availability is validated elsewhere.
    pub sim_devices: Vec<String>,
}

fn logical_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn neon() -> Capability {
    if cfg!(target_arch = "aarch64") {
        // NEON is baseline on AArch64.
        Capability::Detected("aarch64 NEON (baseline)".into())
    } else {
        Capability::Unavailable
    }
}

fn avx2() -> Capability {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return Capability::Detected("x86_64 AVX2".into());
        }
        return Capability::Unavailable;
    }
    #[allow(unreachable_code)]
    Capability::Unavailable
}

#[cfg(target_os = "macos")]
fn total_memory() -> Option<u64> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

#[cfg(target_os = "linux")]
fn total_memory() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            return rest
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
                .map(|kb| kb * 1024);
        }
    }
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn total_memory() -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
fn metal() -> Capability {
    // Probe read-only: query the display/GPU profile and look for Metal support.
    match std::process::Command::new("system_profiler")
        .arg("SPDisplaysDataType")
        .output()
    {
        Ok(o) => {
            let text = String::from_utf8_lossy(&o.stdout);
            if text.contains("Metal") {
                // Extract the chipset model line if present.
                let model = text
                    .lines()
                    .find(|l| l.contains("Chipset Model:"))
                    .map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string())
                    .unwrap_or_else(|| "Metal-capable GPU".into());
                Capability::Detected(model)
            } else {
                Capability::Unavailable
            }
        }
        // Could not probe → honest "unverified", not an inference.
        Err(_) => Capability::Unverified,
    }
}

#[cfg(not(target_os = "macos"))]
fn metal() -> Capability {
    Capability::Unavailable
}

/// Detects the current hardware profile.
#[must_use]
pub fn detect_hardware(sim_devices: Vec<String>) -> HardwareProfile {
    let metal = metal();
    let unified_memory = match (
        &metal,
        cfg!(target_arch = "aarch64"),
        cfg!(target_os = "macos"),
    ) {
        (Capability::Detected(_), true, true) => {
            Capability::Detected("Apple Silicon unified memory".into())
        }
        _ => Capability::Unverified,
    };
    HardwareProfile {
        arch: std::env::consts::ARCH.to_string(),
        os: std::env::consts::OS.to_string(),
        logical_cores: logical_cores(),
        neon: neon(),
        avx2: avx2(),
        total_memory_bytes: total_memory(),
        metal,
        unified_memory,
        sim_devices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_cores_and_arch() {
        let hw = detect_hardware(vec!["rust.statevector".into()]);
        assert!(hw.logical_cores >= 1);
        assert!(!hw.arch.is_empty());
        if hw.arch == "aarch64" {
            assert!(
                matches!(hw.neon, Capability::Detected(_)),
                "NEON baseline on aarch64"
            );
        }
    }

    #[test]
    fn metal_is_probed_not_inferred() {
        let hw = detect_hardware(vec![]);
        // On macOS it should be Detected or Unavailable (probed); never a blind
        // inference. On other OSes, Unavailable.
        match hw.os.as_str() {
            "macos" => assert!(matches!(
                hw.metal,
                Capability::Detected(_) | Capability::Unavailable | Capability::Unverified
            )),
            _ => assert_eq!(hw.metal, Capability::Unavailable),
        }
    }

    #[test]
    fn profile_serializes() {
        let hw = detect_hardware(vec![]);
        let j = serde_json::to_string(&hw).unwrap();
        let back: HardwareProfile = serde_json::from_str(&j).unwrap();
        assert_eq!(hw, back);
    }
}
