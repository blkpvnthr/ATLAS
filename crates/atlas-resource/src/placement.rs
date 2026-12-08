//! M6.4 — Storage placement / tiering optimization.
//!
//! Assigns datasets to storage tiers minimizing
//! `Σ access_freq·latency(tier) + Σ size·cost_per_byte(tier)` subject to tier
//! capacities. Classical greedy (hottest-to-fastest) validated against exact
//! exhaustive search for small instances. Recommendation mode only — no data is
//! moved or modified.

use serde::{Deserialize, Serialize};

/// A dataset to place.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacedDataset {
    /// Name.
    pub name: String,
    /// Size (bytes).
    pub size: u64,
    /// Access frequency (accesses per unit time).
    pub access_freq: f64,
}

/// A storage tier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StorageTier {
    /// Name.
    pub name: String,
    /// Capacity (bytes).
    pub capacity: u64,
    /// Access latency (ms).
    pub latency_ms: f64,
    /// Cost per byte.
    pub cost_per_byte: f64,
}

/// A placement (dataset index → tier index).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Placement {
    /// `assignment[d]` = tier for dataset `d` (None = unplaced).
    pub assignment: Vec<Option<usize>>,
    /// Total cost.
    pub cost: f64,
    /// Whether all datasets were placed within capacity.
    pub feasible: bool,
}

fn placement_cost(
    datasets: &[PlacedDataset],
    tiers: &[StorageTier],
    assign: &[Option<usize>],
) -> (f64, bool) {
    let mut used = vec![0u64; tiers.len()];
    let mut cost = 0.0;
    let mut feasible = true;
    for (d, a) in assign.iter().enumerate() {
        match a {
            Some(t) => {
                used[*t] += datasets[d].size;
                cost += datasets[d].access_freq * tiers[*t].latency_ms
                    + datasets[d].size as f64 * tiers[*t].cost_per_byte;
            }
            None => feasible = false,
        }
    }
    for (t, &u) in used.iter().enumerate() {
        if u > tiers[t].capacity {
            feasible = false;
        }
    }
    (cost, feasible)
}

/// Greedy placement: assign datasets (hottest first) to the lowest-latency tier
/// with remaining capacity.
#[must_use]
pub fn place_greedy(datasets: &[PlacedDataset], tiers: &[StorageTier]) -> Placement {
    let mut order: Vec<usize> = (0..datasets.len()).collect();
    order.sort_by(|&a, &b| {
        datasets[b]
            .access_freq
            .partial_cmp(&datasets[a].access_freq)
            .unwrap()
    });
    let mut tier_order: Vec<usize> = (0..tiers.len()).collect();
    tier_order.sort_by(|&a, &b| {
        tiers[a]
            .latency_ms
            .partial_cmp(&tiers[b].latency_ms)
            .unwrap()
    });

    let mut used = vec![0u64; tiers.len()];
    let mut assignment = vec![None; datasets.len()];
    for d in order {
        for &t in &tier_order {
            if used[t] + datasets[d].size <= tiers[t].capacity {
                used[t] += datasets[d].size;
                assignment[d] = Some(t);
                break;
            }
        }
    }
    let (cost, feasible) = placement_cost(datasets, tiers, &assignment);
    Placement {
        assignment,
        cost,
        feasible,
    }
}

/// Exhaustive optimal placement (small instances only: `tiers^datasets`).
#[must_use]
pub fn place_exhaustive(datasets: &[PlacedDataset], tiers: &[StorageTier]) -> Placement {
    let d = datasets.len();
    let t = tiers.len();
    let total = (t as u64).pow(d as u32);
    let mut best: Option<Placement> = None;
    for code in 0..total {
        let mut assign = vec![None; d];
        let mut c = code;
        for a in assign.iter_mut() {
            *a = Some((c % t as u64) as usize);
            c /= t as u64;
        }
        let (cost, feasible) = placement_cost(datasets, tiers, &assign);
        if feasible && best.as_ref().map(|b| cost < b.cost).unwrap_or(true) {
            best = Some(Placement {
                assignment: assign,
                cost,
                feasible,
            });
        }
    }
    best.unwrap_or(Placement {
        assignment: vec![None; d],
        cost: f64::INFINITY,
        feasible: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (Vec<PlacedDataset>, Vec<StorageTier>) {
        let datasets = vec![
            PlacedDataset {
                name: "hot".into(),
                size: 2,
                access_freq: 100.0,
            },
            PlacedDataset {
                name: "warm".into(),
                size: 2,
                access_freq: 10.0,
            },
            PlacedDataset {
                name: "cold".into(),
                size: 2,
                access_freq: 1.0,
            },
        ];
        let tiers = vec![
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
        ];
        (datasets, tiers)
    }

    #[test]
    fn greedy_places_hot_on_fast_tier() {
        let (d, t) = setup();
        let p = place_greedy(&d, &t);
        assert!(p.feasible);
        assert_eq!(p.assignment[0], Some(0), "hottest should go to SSD");
    }

    #[test]
    fn greedy_cost_is_close_to_optimal() {
        let (d, t) = setup();
        let greedy = place_greedy(&d, &t);
        let opt = place_exhaustive(&d, &t);
        assert!(opt.feasible);
        assert!(greedy.cost >= opt.cost - 1e-9, "greedy below optimal?");
        // For this instance greedy is optimal.
        assert!(
            (greedy.cost - opt.cost).abs() < 1e-9,
            "greedy {} opt {}",
            greedy.cost,
            opt.cost
        );
    }
}
