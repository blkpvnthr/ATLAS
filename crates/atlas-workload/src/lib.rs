//! # atlas-workload
//!
//! The first ATLAS end-to-end scientific workload: **constrained computational
//! memory allocation**. See [`orchestrator::run_workload`] for the full pipeline
//! (formulation → QUBO/Ising → backend selection → canonical circuit →
//! multi-framework execution → gradients → cross-framework verification →
//! telemetry → solution reconstruction → classical comparison).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod memory;
pub mod orchestrator;

pub use memory::{MemoryAllocationWorkload, MemoryItem};
pub use orchestrator::{
    run_workload, BackendExecutionRecord, Candidate, ClassicalReference,
    CrossFrameworkVerification, GradientRecord, WorkloadConfig, WorkloadReport,
};

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_observatory::EventPayload;

    #[test]
    fn native_only_workload_runs_end_to_end() {
        let workload = MemoryAllocationWorkload::demo();
        let config = WorkloadConfig {
            qaoa_depth: 2,
            ..Default::default()
        };
        let mut events: Vec<EventPayload> = Vec::new();
        let report = run_workload(&workload, &config, &mut |e| events.push(e)).unwrap();

        // Pipeline produced a report and telemetry.
        assert!(report.num_qubo_vars >= report.num_items);
        assert!(!events.is_empty(), "telemetry must be published");

        // Classical reference must be feasible and non-trivial.
        assert!(report.classical_reference.feasible);
        assert!(report.classical_reference.utility > 0.0);

        // A feasible recommendation should be reconstructable.
        let rec = report.recommendation.expect("a feasible candidate");
        assert!(rec.feasible);
        assert!(rec.memory_used <= workload.budget);

        // Native self-fidelity is 1 and native expectation is finite.
        let native = report
            .verification
            .executions
            .iter()
            .find(|e| e.backend_id == "rust.statevector")
            .unwrap();
        assert_eq!(native.fidelity_vs_native, Some(1.0));

        // Telemetry includes genuine state evolution events.
        let has_amplitudes = events
            .iter()
            .any(|e| matches!(e, EventPayload::Amplitudes { .. }));
        let has_entanglement = events
            .iter()
            .any(|e| matches!(e, EventPayload::EntanglementMetrics { .. }));
        assert!(has_amplitudes && has_entanglement);
    }

    #[test]
    fn classical_reference_is_the_true_optimum() {
        // For the demo workload, verify the classical optimum by exhaustive check.
        let workload = MemoryAllocationWorkload::demo();
        let config = WorkloadConfig {
            qaoa_depth: 1,
            ..Default::default()
        };
        let mut sink = |_e: EventPayload| {};
        let report = run_workload(&workload, &config, &mut sink).unwrap();

        // Brute force the original knapsack independently.
        let n = workload.num_items();
        let mut best_util: f64 = -1.0;
        for mask in 0..(1u32 << n) {
            let sel: Vec<bool> = (0..n).map(|i| (mask >> i) & 1 == 1).collect();
            if workload.memory_used(&sel) <= workload.budget {
                best_util = best_util.max(workload.total_utility(&sel));
            }
        }
        assert!(
            (report.classical_reference.utility - best_util).abs() < 1e-9,
            "classical ref {} vs true {}",
            report.classical_reference.utility,
            best_util
        );
    }
}
