//! M6 unified resource-optimization demonstration (deliverable #21).
//!
//! Runs the unified resource-optimization cycle on a synthesized workload,
//! prints a verified recommendation, and persists the full report. All in
//! recommendation / controlled-experiment mode — no production resource is
//! touched, originals preserved, compression validated lossless.

use atlas_resource::{
    allocation::AllocItem,
    dataset::synthesize,
    placement::{PlacedDataset, StorageTier},
    run_cycle,
    scheduling::Task,
    ResourceWorkload,
};

/// Runs the M6 demonstration, writing artifacts under `out`.
pub fn run(out: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out)?;
    let workload = ResourceWorkload {
        data: synthesize("structured", 500_000),
        alloc_items: vec![
            AllocItem {
                name: "page-cache".into(),
                mem_cost: 4,
                utility: 6.0,
            },
            AllocItem {
                name: "query-buffer".into(),
                mem_cost: 3,
                utility: 4.0,
            },
            AllocItem {
                name: "index".into(),
                mem_cost: 5,
                utility: 7.0,
            },
            AllocItem {
                name: "scratch".into(),
                mem_cost: 2,
                utility: 2.0,
            },
        ],
        memory_budget: 9,
        datasets: vec![
            PlacedDataset {
                name: "orders".into(),
                size: 3,
                access_freq: 120.0,
            },
            PlacedDataset {
                name: "logs".into(),
                size: 4,
                access_freq: 5.0,
            },
            PlacedDataset {
                name: "archive".into(),
                size: 5,
                access_freq: 0.5,
            },
        ],
        tiers: vec![
            StorageTier {
                name: "nvme".into(),
                capacity: 4,
                latency_ms: 0.05,
                cost_per_byte: 2.0,
            },
            StorageTier {
                name: "ssd".into(),
                capacity: 8,
                latency_ms: 0.3,
                cost_per_byte: 0.5,
            },
            StorageTier {
                name: "hdd".into(),
                capacity: 32,
                latency_ms: 6.0,
                cost_per_byte: 0.05,
            },
        ],
        tasks: vec![
            Task {
                id: 0,
                duration: 3.0,
                priority: 2.0,
                deps: vec![],
            },
            Task {
                id: 1,
                duration: 2.0,
                priority: 5.0,
                deps: vec![],
            },
            Task {
                id: 2,
                duration: 4.0,
                priority: 1.0,
                deps: vec![0],
            },
            Task {
                id: 3,
                duration: 1.0,
                priority: 3.0,
                deps: vec![1, 2],
            },
        ],
        workers: 2,
        cache_trace: (0..300)
            .map(|i| if i % 4 == 0 { i % 9 } else { i % 3 })
            .collect(),
        cache_capacity: 4,
    };

    let report = run_cycle(&workload);

    println!("[atlas] M6 unified resource optimization (recommendation mode)\n");
    println!(
        "  system: {} cores, total mem {}",
        report
            .system
            .cpu_cores
            .map(|c| c.to_string())
            .unwrap_or_else(|| "?".into()),
        report
            .system
            .total_memory_bytes
            .map(|b| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64))
            .unwrap_or_else(|| "unavailable".into())
    );
    println!(
        "  dataset: {} bytes, entropy {:.2} bits/byte, est. compressibility {:.2}x",
        report.dataset.size_bytes,
        report.dataset.entropy_bits_per_byte,
        report.dataset.estimated_compressibility
    );
    println!("  compression → chosen codec: {}", report.chosen_codec);
    for m in &report.compression {
        println!(
            "      {:<6} ratio {:>5.2}x  compress {:>7.3}ms  lossless {}",
            m.codec.name(),
            m.ratio,
            m.compress_ms,
            m.lossless
        );
    }
    println!(
        "  memory allocation: utility {:.1} (greedy {:.1}), mem {}/{}, feasible {}",
        report.allocation.utility,
        report.greedy_allocation_utility,
        report.allocation.memory_used,
        workload.memory_budget,
        report.allocation.feasible
    );
    println!(
        "  storage placement cost {:.3}, feasible {}",
        report.placement.cost, report.placement.feasible
    );
    println!("  schedule makespan {:.1}", report.schedule.makespan);
    println!(
        "  cache hit rate: LRU {:.3}  LFU {:.3}  Bélády(opt) {:.3}",
        report.cache_lru.hit_rate, report.cache_lfu.hit_rate, report.cache_optimal.hit_rate
    );
    println!("\n  verification:");
    for v in &report.verification {
        println!("    ✓ {v}");
    }

    std::fs::write(
        out.join("resource_report.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    println!(
        "\n-- artifacts --\n  {}",
        out.join("resource_report.json").display()
    );
    Ok(())
}
