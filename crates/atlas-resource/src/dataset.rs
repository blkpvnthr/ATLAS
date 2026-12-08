//! M6.2 — Dataset characterization engine.
//!
//! Characterizes authorized/generated datasets: size, Shannon entropy, byte
//! cardinality, sparsity, repetition, and an estimated compressibility probe.
//! Supports **bounded sampling** for large data (characterize a prefix) to avoid
//! loading everything. Operates on raw bytes — no personal data interpretation.

use serde::{Deserialize, Serialize};

use crate::compression::{measure, Codec};

/// A dataset profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetProfile {
    /// Total dataset size (bytes).
    pub size_bytes: usize,
    /// Bytes actually inspected (≤ size_bytes when sampled).
    pub sampled_bytes: usize,
    /// Shannon entropy over the byte distribution (bits/byte, 0..8).
    pub entropy_bits_per_byte: f64,
    /// Distinct byte values observed (0..256).
    pub byte_cardinality: usize,
    /// Fraction of zero bytes (a sparsity proxy).
    pub zero_fraction: f64,
    /// Estimated compressibility (LZ4 ratio on the sample; >1 = compressible).
    pub estimated_compressibility: f64,
}

/// Shannon entropy (bits/byte) of a byte slice.
#[must_use]
pub fn shannon_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let n = data.len() as f64;
    -counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            p * p.log2()
        })
        .sum::<f64>()
}

/// Characterizes a dataset, inspecting at most `sample_cap` bytes.
#[must_use]
pub fn characterize(data: &[u8], sample_cap: usize) -> DatasetProfile {
    let sample = &data[..data.len().min(sample_cap.max(1))];
    let mut seen = [false; 256];
    let mut zeros = 0usize;
    for &b in sample {
        seen[b as usize] = true;
        if b == 0 {
            zeros += 1;
        }
    }
    let cardinality = seen.iter().filter(|&&s| s).count();
    let compressibility = if sample.is_empty() {
        1.0
    } else {
        measure(Codec::Lz4, sample).ratio
    };
    DatasetProfile {
        size_bytes: data.len(),
        sampled_bytes: sample.len(),
        entropy_bits_per_byte: shannon_entropy(sample),
        byte_cardinality: cardinality,
        zero_fraction: if sample.is_empty() {
            0.0
        } else {
            zeros as f64 / sample.len() as f64
        },
        estimated_compressibility: compressibility,
    }
}

/// Deterministically generates a synthetic dataset of a given flavor for
/// experiments (no external data; fully reproducible).
#[must_use]
pub fn synthesize(flavor: &str, size: usize) -> Vec<u8> {
    match flavor {
        "repetitive" => (0..size).map(|i| b"ABCD"[i % 4]).collect(),
        "sparse" => (0..size)
            .map(|i| if i % 8 == 0 { (i % 251) as u8 } else { 0 })
            .collect(),
        "random" => {
            let mut v = vec![0u8; size];
            let mut s: u64 = 0xDEAD_BEEF;
            for b in v.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (s >> 33) as u8;
            }
            v
        }
        // "structured": CSV-like records.
        _ => {
            let mut v = Vec::with_capacity(size);
            let mut i = 0u32;
            while v.len() < size {
                v.extend_from_slice(format!("{},{},{}\n", i, i % 100, i * 3 % 7).as_bytes());
                i += 1;
            }
            v.truncate(size);
            v
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entropy_bounds() {
        // All-same byte → entropy 0; uniform random → near 8.
        assert!((shannon_entropy(&[7u8; 1000])).abs() < 1e-9);
        let rnd = synthesize("random", 65536);
        assert!(
            shannon_entropy(&rnd) > 7.5,
            "random entropy {}",
            shannon_entropy(&rnd)
        );
    }

    #[test]
    fn repetitive_is_compressible_random_is_not() {
        let rep = characterize(&synthesize("repetitive", 100_000), 100_000);
        let rnd = characterize(&synthesize("random", 100_000), 100_000);
        assert!(
            rep.estimated_compressibility > 5.0,
            "rep ratio {}",
            rep.estimated_compressibility
        );
        assert!(
            rnd.estimated_compressibility < 1.2,
            "rnd ratio {}",
            rnd.estimated_compressibility
        );
        assert!(rep.entropy_bits_per_byte < rnd.entropy_bits_per_byte);
    }

    #[test]
    fn sparse_has_high_zero_fraction() {
        let p = characterize(&synthesize("sparse", 80_000), 80_000);
        assert!(p.zero_fraction > 0.8, "zero fraction {}", p.zero_fraction);
    }

    #[test]
    fn bounded_sampling_limits_inspection() {
        let data = synthesize("structured", 1_000_000);
        let p = characterize(&data, 10_000);
        assert_eq!(p.size_bytes, 1_000_000);
        assert_eq!(p.sampled_bytes, 10_000);
    }
}
