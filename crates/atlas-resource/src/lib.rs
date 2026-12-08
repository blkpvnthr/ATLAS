//! # atlas-resource
//!
//! ATLAS autonomous resource optimization (M6): a read-only system observatory,
//! dataset characterization, and classical-reference optimizers for
//! compression, memory allocation, storage placement, workload scheduling, and
//! caching, unified by a resource-optimization cycle.
//!
//! - [`observatory`] (M6.1): read-only environment snapshot (measured vs None).
//! - [`dataset`] (M6.2): entropy/sparsity/cardinality/compressibility profiling.
//! - [`compression`] (M6.5): **real** LZ4/Gzip codecs with lossless validation.
//! - [`allocation`] (M6.3): exact DP + greedy knapsack (QUBO path in atlas-workload).
//! - [`placement`] (M6.4): storage tiering (greedy + exhaustive optimum).
//! - [`scheduling`] (M6.6): dependency-aware list scheduling + makespan.
//! - [`cache`] (M6.7): LRU/LFU vs Bélády-optimal hit rates.
//! - [`unified`] (M6.8): the integrated cycle producing a verified recommendation.
//!
//! Operates in **recommendation / controlled-experiment mode only**: no dataset
//! is moved or modified, no production resource is mutated, originals are
//! preserved, and compression is validated lossless by byte comparison.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod allocation;
pub mod cache;
pub mod compression;
pub mod dataset;
pub mod observatory;
pub mod placement;
pub mod quantum;
pub mod scheduling;
pub mod unified;

pub use allocation::{allocate_dp, allocate_greedy, AllocItem, Allocation};
pub use cache::{simulate as cache_simulate, CachePolicy, CacheResult};
pub use compression::{
    measure, optimize as compression_optimize, Codec, CodecMeasurement, CompressionObjective,
};
pub use dataset::{characterize, synthesize, DatasetProfile};
pub use observatory::{snapshot, SystemSnapshot};
pub use placement::{place_exhaustive, place_greedy, PlacedDataset, Placement, StorageTier};
pub use scheduling::{schedule, Policy, Schedule, Task};
pub use unified::{run_cycle, ResourceReport, ResourceWorkload};
