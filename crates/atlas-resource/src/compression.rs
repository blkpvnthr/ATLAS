//! M6.5 — Autonomous compression optimization with **real codecs**.
//!
//! Benchmarks LZ4 and Gzip (pure-Rust backends) on authorized/generated data,
//! measuring compression ratio, compress/decompress latency, and throughput,
//! and **validates lossless reconstruction by comparing decompressed bytes to
//! the original**. Selects the best codec for a configurable objective.
//!
//! Honesty: this is classical compression measured end-to-end. Quantum
//! algorithms may select among codecs/parameters (a small combinatorial choice),
//! but quantum-state compression is NOT claimed to improve classical dataset
//! compression. Original data is never mutated.

use std::io::Write;
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Available codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Codec {
    /// No compression (baseline).
    Store,
    /// LZ4 (fast).
    Lz4,
    /// Gzip (level 6).
    Gzip,
}

impl Codec {
    /// All codecs.
    #[must_use]
    pub fn all() -> &'static [Codec] {
        &[Codec::Store, Codec::Lz4, Codec::Gzip]
    }

    /// Stable name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Codec::Store => "store",
            Codec::Lz4 => "lz4",
            Codec::Gzip => "gzip",
        }
    }

    /// Compresses `data`.
    #[must_use]
    pub fn compress(self, data: &[u8]) -> Vec<u8> {
        match self {
            Codec::Store => data.to_vec(),
            Codec::Lz4 => lz4_flex::compress_prepend_size(data),
            Codec::Gzip => {
                let mut enc =
                    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
                enc.write_all(data).expect("gzip write");
                enc.finish().expect("gzip finish")
            }
        }
    }

    /// Decompresses `blob`.
    ///
    /// # Errors
    /// Returns an error string on malformed input.
    pub fn decompress(self, blob: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            Codec::Store => Ok(blob.to_vec()),
            Codec::Lz4 => lz4_flex::decompress_size_prepended(blob).map_err(|e| e.to_string()),
            Codec::Gzip => {
                use std::io::Read;
                let mut dec = flate2::read::GzDecoder::new(blob);
                let mut out = Vec::new();
                dec.read_to_end(&mut out).map_err(|e| e.to_string())?;
                Ok(out)
            }
        }
    }
}

/// Measured result for one codec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodecMeasurement {
    /// Codec.
    pub codec: Codec,
    /// Original size (bytes).
    pub original_bytes: usize,
    /// Compressed size (bytes).
    pub compressed_bytes: usize,
    /// Compression ratio (original / compressed; higher = better).
    pub ratio: f64,
    /// Compression latency (ms).
    pub compress_ms: f64,
    /// Decompression latency (ms).
    pub decompress_ms: f64,
    /// Compression throughput (MiB/s).
    pub compress_mib_s: f64,
    /// Whether decompression exactly reproduced the original (lossless check).
    pub lossless: bool,
}

/// Benchmarks a codec on `data`, verifying lossless reconstruction.
#[must_use]
pub fn measure(codec: Codec, data: &[u8]) -> CodecMeasurement {
    let t0 = Instant::now();
    let blob = codec.compress(data);
    let compress_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let restored = codec.decompress(&blob);
    let decompress_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let lossless = matches!(&restored, Ok(r) if r.as_slice() == data);
    let mib = data.len() as f64 / (1024.0 * 1024.0);
    CodecMeasurement {
        codec,
        original_bytes: data.len(),
        compressed_bytes: blob.len(),
        ratio: data.len() as f64 / blob.len().max(1) as f64,
        compress_ms,
        decompress_ms,
        compress_mib_s: if compress_ms > 0.0 {
            mib / (compress_ms / 1000.0)
        } else {
            f64::INFINITY
        },
        lossless,
    }
}

/// Objective for codec selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionObjective {
    /// Maximize ratio (storage savings).
    MaxRatio,
    /// Minimize compress latency.
    MinLatency,
    /// Balance ratio and latency.
    Balanced,
}

/// Benchmarks all codecs and selects the best for `objective`.
/// Only lossless codecs are eligible.
#[must_use]
pub fn optimize(data: &[u8], objective: CompressionObjective) -> (Vec<CodecMeasurement>, Codec) {
    let measurements: Vec<CodecMeasurement> =
        Codec::all().iter().map(|&c| measure(c, data)).collect();
    let eligible: Vec<&CodecMeasurement> = measurements.iter().filter(|m| m.lossless).collect();
    let best = eligible
        .iter()
        .max_by(|a, b| {
            let score = |m: &CodecMeasurement| match objective {
                CompressionObjective::MaxRatio => m.ratio,
                CompressionObjective::MinLatency => -m.compress_ms,
                // Balanced: reward ratio, penalize latency (normalized).
                CompressionObjective::Balanced => m.ratio - 0.01 * m.compress_ms,
            };
            score(a).partial_cmp(&score(b)).unwrap()
        })
        .map(|m| m.codec)
        .unwrap_or(Codec::Store);
    (measurements, best)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compressible_data() -> Vec<u8> {
        // Repetitive data → highly compressible.
        let mut v = Vec::new();
        for i in 0..20_000u32 {
            v.extend_from_slice(format!("record-{},value-{};", i % 50, i % 7).as_bytes());
        }
        v
    }

    #[test]
    fn all_codecs_are_lossless() {
        let data = compressible_data();
        for &c in Codec::all() {
            let m = measure(c, &data);
            assert!(m.lossless, "{} must be lossless", c.name());
        }
    }

    #[test]
    fn compression_reduces_size_on_repetitive_data() {
        let data = compressible_data();
        let lz4 = measure(Codec::Lz4, &data);
        let gz = measure(Codec::Gzip, &data);
        assert!(lz4.ratio > 1.5, "lz4 ratio {}", lz4.ratio);
        assert!(
            gz.ratio > lz4.ratio,
            "gzip should compress better than lz4 here"
        );
    }

    #[test]
    fn max_ratio_selects_gzip_min_latency_selects_fast() {
        let data = compressible_data();
        let (_m, best_ratio) = optimize(&data, CompressionObjective::MaxRatio);
        assert_eq!(best_ratio, Codec::Gzip, "max-ratio should pick gzip");
        let (_m2, best_lat) = optimize(&data, CompressionObjective::MinLatency);
        // store (no work) or lz4 should win on latency, never gzip.
        assert_ne!(best_lat, Codec::Gzip, "min-latency must not pick gzip");
    }

    #[test]
    fn incompressible_data_handled_losslessly() {
        // Pseudo-random (deterministic) bytes: poorly compressible but lossless.
        let mut data = vec![0u8; 8192];
        let mut s: u64 = 0x1234_5678;
        for b in data.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        for &c in Codec::all() {
            assert!(measure(c, &data).lossless);
        }
    }
}
