//! M6.8 — Unified autonomous resource optimization cycle.
//!
//! Ties the resource optimizers into one recommendation bundle following the
//! mandated cycle: observe → characterize → optimize each dimension → verify →
//! recommend. Interactions are surfaced (e.g. a compression choice changes the
//! effective dataset size feeding allocation). Recommendation mode only; no
//! production resource is mutated; hard constraints are never silently violated.

use serde::{Deserialize, Serialize};

use crate::allocation::{allocate_dp, allocate_greedy, AllocItem, Allocation};
use crate::cache::{simulate, CachePolicy, CacheResult};
use crate::compression::{optimize as compress_optimize, CodecMeasurement, CompressionObjective};
use crate::dataset::{characterize, DatasetProfile};
use crate::observatory::{snapshot, SystemSnapshot};
use crate::placement::{place_greedy, PlacedDataset, Placement, StorageTier};
use crate::scheduling::{schedule, Policy, Schedule, Task};

/// Inputs for one resource-optimization cycle.
#[derive(Debug, Clone)]
pub struct ResourceWorkload {
    /// Raw dataset bytes to characterize + compress.
    pub data: Vec<u8>,
    /// Allocation candidates.
    pub alloc_items: Vec<AllocItem>,
    /// Memory budget.
    pub memory_budget: u64,
    /// Datasets to place.
    pub datasets: Vec<PlacedDataset>,
    /// Storage tiers.
    pub tiers: Vec<StorageTier>,
    /// Tasks to schedule.
    pub tasks: Vec<Task>,
    /// Scheduling workers.
    pub workers: usize,
    /// Cache access trace.
    pub cache_trace: Vec<usize>,
    /// Cache capacity.
    pub cache_capacity: usize,
}

/// A full resource-optimization recommendation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceReport {
    /// Environment snapshot.
    pub system: SystemSnapshot,
    /// Dataset profile.
    pub dataset: DatasetProfile,
    /// Codec measurements + chosen codec name.
    pub compression: Vec<CodecMeasurement>,
    /// Chosen codec name.
    pub chosen_codec: String,
    /// Memory allocation (exact DP) + greedy-vs-optimal gap.
    pub allocation: Allocation,
    /// Greedy allocation utility (for comparison).
    pub greedy_allocation_utility: f64,
    /// Storage placement.
    pub placement: Placement,
    /// Priority schedule.
    pub schedule: Schedule,
    /// Cache hit rate under LRU.
    pub cache_lru: CacheResult,
    /// Cache hit rate under LFU.
    pub cache_lfu: CacheResult,
    /// Cache hit rate under Bélády's optimal (clairvoyant) policy.
    pub cache_optimal: CacheResult,
    /// Verification notes (feasibility + integrity).
    pub verification: Vec<String>,
}

/// Runs the unified resource-optimization cycle (steps 1–12 of M6.8). Steps
/// 13–16 (isolated experiment, predicted/observed comparison, evidence
/// persistence, qualified-memory update) are handled by `atlas-meta` + the CLI.
#[must_use]
pub fn run_cycle(w: &ResourceWorkload) -> ResourceReport {
    // 1. Observe.
    let system = snapshot();
    // 2. Characterize.
    let dataset = characterize(&w.data, 1 << 20);
    // 3–10. Optimize each dimension.
    let (compression, codec) = compress_optimize(&w.data, CompressionObjective::Balanced);
    let allocation = allocate_dp(&w.alloc_items, w.memory_budget);
    let greedy_allocation_utility = allocate_greedy(&w.alloc_items, w.memory_budget).utility;
    let placement = place_greedy(&w.datasets, &w.tiers);
    let schedule = schedule(&w.tasks, w.workers, Policy::Priority);
    let cache_lru = simulate(&w.cache_trace, w.cache_capacity, CachePolicy::Lru);
    let cache_lfu = simulate(&w.cache_trace, w.cache_capacity, CachePolicy::Lfu);
    let cache_optimal = simulate(&w.cache_trace, w.cache_capacity, CachePolicy::Belady);

    // 11. Verify correctness + feasibility (no silent constraint violation).
    let mut verification = Vec::new();
    verification.push(format!(
        "allocation feasible={} (used {}/{})",
        allocation.feasible, allocation.memory_used, w.memory_budget
    ));
    verification.push(format!(
        "allocation optimal (DP) ≥ greedy: {}",
        allocation.utility >= greedy_allocation_utility - 1e-9
    ));
    verification.push(format!("placement feasible={}", placement.feasible));
    verification.push(format!(
        "compression lossless (all codecs): {}",
        compression.iter().all(|m| m.lossless)
    ));
    verification.push(format!(
        "cache: Bélády ≥ LRU and ≥ LFU: {}",
        cache_optimal.hit_rate >= cache_lru.hit_rate - 1e-9
            && cache_optimal.hit_rate >= cache_lfu.hit_rate - 1e-9
    ));

    ResourceReport {
        system,
        dataset,
        compression,
        chosen_codec: codec.name().to_string(),
        allocation,
        greedy_allocation_utility,
        placement,
        schedule,
        cache_lru,
        cache_lfu,
        cache_optimal,
        verification,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::synthesize;

    fn workload() -> ResourceWorkload {
        ResourceWorkload {
            data: synthesize("structured", 200_000),
            alloc_items: vec![
                AllocItem {
                    name: "cache".into(),
                    mem_cost: 3,
                    utility: 4.0,
                },
                AllocItem {
                    name: "buffer".into(),
                    mem_cost: 2,
                    utility: 3.0,
                },
                AllocItem {
                    name: "index".into(),
                    mem_cost: 4,
                    utility: 5.0,
                },
            ],
            memory_budget: 6,
            datasets: vec![
                PlacedDataset {
                    name: "hot".into(),
                    size: 2,
                    access_freq: 50.0,
                },
                PlacedDataset {
                    name: "cold".into(),
                    size: 2,
                    access_freq: 1.0,
                },
            ],
            tiers: vec![
                StorageTier {
                    name: "ssd".into(),
                    capacity: 2,
                    latency_ms: 0.1,
                    cost_per_byte: 1.0,
                },
                StorageTier {
                    name: "hdd".into(),
                    capacity: 10,
                    latency_ms: 5.0,
                    cost_per_byte: 0.1,
                },
            ],
            tasks: vec![
                Task {
                    id: 0,
                    duration: 2.0,
                    priority: 1.0,
                    deps: vec![],
                },
                Task {
                    id: 1,
                    duration: 1.0,
                    priority: 2.0,
                    deps: vec![0],
                },
            ],
            workers: 2,
            cache_trace: (0..100).map(|i| i % 5).collect(),
            cache_capacity: 3,
        }
    }

    #[test]
    fn cycle_produces_feasible_verified_report() {
        let r = run_cycle(&workload());
        assert!(r.allocation.feasible);
        assert!(r.placement.feasible);
        assert!(r.compression.iter().all(|m| m.lossless));
        assert!(r.cache_optimal.hit_rate >= r.cache_lru.hit_rate - 1e-9);
        assert!(r.system.cpu_cores.unwrap_or(0) >= 1);
        // No silent constraint violation: every verification line present.
        assert_eq!(r.verification.len(), 5);
    }

    #[test]
    fn report_serializes() {
        let r = run_cycle(&workload());
        let j = serde_json::to_string(&r).unwrap();
        assert!(j.contains("chosen_codec"));
    }
}
