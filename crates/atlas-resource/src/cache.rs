//! M6.7 — Cache retention / eviction recommendation.
//!
//! Simulates LRU, LFU, and Bélády's optimal (clairvoyant) eviction over an
//! access trace and reports hit rates. Bélády is the theoretical upper bound;
//! LRU/LFU are the classical baselines. Recommendation mode only. A strategy is
//! only called beneficial if its measured hit rate supports it.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Eviction policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CachePolicy {
    /// Least-recently-used.
    Lru,
    /// Least-frequently-used.
    Lfu,
    /// Bélády optimal (requires the full future trace).
    Belady,
}

/// Hit-rate result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CacheResult {
    /// Policy.
    pub policy: CachePolicy,
    /// Cache hits.
    pub hits: usize,
    /// Total accesses.
    pub accesses: usize,
    /// Hit rate in [0,1].
    pub hit_rate: f64,
}

/// Simulates `policy` over `trace` with the given `capacity` (items).
#[must_use]
pub fn simulate(trace: &[usize], capacity: usize, policy: CachePolicy) -> CacheResult {
    let cap = capacity.max(1);
    let mut cache: Vec<usize> = Vec::with_capacity(cap);
    let mut last_used: HashMap<usize, usize> = HashMap::new();
    let mut freq: HashMap<usize, usize> = HashMap::new();
    let mut hits = 0usize;

    for (step, &item) in trace.iter().enumerate() {
        *freq.entry(item).or_insert(0) += 1;
        last_used.insert(item, step);
        if cache.contains(&item) {
            hits += 1;
            continue;
        }
        if cache.len() >= cap {
            let evict_pos = match policy {
                CachePolicy::Lru => cache
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, it)| *last_used.get(it).unwrap_or(&0))
                    .map(|(i, _)| i)
                    .unwrap(),
                CachePolicy::Lfu => cache
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, it)| *freq.get(it).unwrap_or(&0))
                    .map(|(i, _)| i)
                    .unwrap(),
                CachePolicy::Belady => {
                    // Evict the item whose next use is farthest in the future.
                    let next_use = |it: usize| -> usize {
                        trace[step + 1..]
                            .iter()
                            .position(|&x| x == it)
                            .map(|p| step + 1 + p)
                            .unwrap_or(usize::MAX)
                    };
                    cache
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, &it)| next_use(it))
                        .map(|(i, _)| i)
                        .unwrap()
                }
            };
            cache.swap_remove(evict_pos);
        }
        cache.push(item);
    }
    let accesses = trace.len();
    CacheResult {
        policy,
        hits,
        accesses,
        hit_rate: if accesses > 0 {
            hits as f64 / accesses as f64
        } else {
            0.0
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn belady_is_an_upper_bound() {
        // A trace with locality + scans.
        let trace: Vec<usize> = (0..200)
            .map(|i| if i % 5 == 0 { i % 7 } else { i % 3 })
            .collect();
        let cap = 3;
        let lru = simulate(&trace, cap, CachePolicy::Lru).hit_rate;
        let lfu = simulate(&trace, cap, CachePolicy::Lfu).hit_rate;
        let opt = simulate(&trace, cap, CachePolicy::Belady).hit_rate;
        assert!(opt >= lru - 1e-9, "belady {opt} < lru {lru}");
        assert!(opt >= lfu - 1e-9, "belady {opt} < lfu {lfu}");
    }

    #[test]
    fn full_capacity_is_all_hits_after_warmup() {
        let trace = vec![1, 2, 3, 1, 2, 3, 1, 2, 3];
        let r = simulate(&trace, 3, CachePolicy::Lru);
        // 3 compulsory misses, rest hits.
        assert_eq!(r.hits, 6);
    }

    #[test]
    fn capacity_one_thrashes_on_alternation() {
        let trace = vec![1, 2, 1, 2, 1, 2];
        let r = simulate(&trace, 1, CachePolicy::Lru);
        assert_eq!(r.hits, 0, "alternating trace with cap 1 should never hit");
    }
}
