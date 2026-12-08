//! M6.6 — Workload scheduling (dependency-aware list scheduling).
//!
//! Schedules tasks with durations, priorities, and dependencies onto a fixed
//! number of identical workers, honoring precedence, and reports makespan.
//! Compares priority list scheduling against FIFO. Controlled synthetic
//! workloads only — OS scheduling policies are never altered.

use serde::{Deserialize, Serialize};

/// A task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    /// Stable id.
    pub id: usize,
    /// Execution duration.
    pub duration: f64,
    /// Priority (higher = scheduled earlier when ready).
    pub priority: f64,
    /// Dependency task ids that must finish first.
    pub deps: Vec<usize>,
}

/// A schedule result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Schedule {
    /// Completion time per task (indexed by task id order in input).
    pub finish: Vec<f64>,
    /// Makespan (max finish time).
    pub makespan: f64,
}

/// How ready tasks are ordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// First-in-first-out by task id.
    Fifo,
    /// Highest priority first.
    Priority,
}

/// List-schedules `tasks` onto `workers` identical resources honoring deps.
#[must_use]
pub fn schedule(tasks: &[Task], workers: usize, policy: Policy) -> Schedule {
    let n = tasks.len();
    let id_to_idx: std::collections::HashMap<usize, usize> =
        tasks.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
    let mut finish = vec![f64::INFINITY; n];
    let mut done = vec![false; n];
    let mut worker_free = vec![0.0f64; workers.max(1)];
    let mut remaining = n;

    while remaining > 0 {
        // Ready tasks: not done, all deps done.
        let mut ready: Vec<usize> = (0..n)
            .filter(|&i| !done[i])
            .filter(|&i| {
                tasks[i]
                    .deps
                    .iter()
                    .all(|d| id_to_idx.get(d).map(|&j| done[j]).unwrap_or(true))
            })
            .collect();
        if ready.is_empty() {
            // Cyclic/unschedulable remainder — break to avoid infinite loop.
            break;
        }
        match policy {
            Policy::Fifo => ready.sort_by_key(|&i| tasks[i].id),
            Policy::Priority => {
                ready.sort_by(|&a, &b| tasks[b].priority.partial_cmp(&tasks[a].priority).unwrap())
            }
        }
        // Assign each ready task to the earliest-free worker, respecting that a
        // task cannot start before its deps finish.
        for i in ready {
            let dep_ready = tasks[i]
                .deps
                .iter()
                .filter_map(|d| id_to_idx.get(d))
                .map(|&j| finish[j])
                .fold(0.0, f64::max);
            let w = (0..worker_free.len())
                .min_by(|&a, &b| worker_free[a].partial_cmp(&worker_free[b]).unwrap())
                .unwrap();
            let start = worker_free[w].max(dep_ready);
            finish[i] = start + tasks[i].duration;
            worker_free[w] = finish[i];
            done[i] = true;
            remaining -= 1;
        }
    }
    let makespan = finish
        .iter()
        .copied()
        .filter(|f| f.is_finite())
        .fold(0.0, f64::max);
    Schedule { finish, makespan }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain() -> Vec<Task> {
        // a → b → c (strict chain) plus independent d,e.
        vec![
            Task {
                id: 0,
                duration: 2.0,
                priority: 1.0,
                deps: vec![],
            },
            Task {
                id: 1,
                duration: 2.0,
                priority: 1.0,
                deps: vec![0],
            },
            Task {
                id: 2,
                duration: 2.0,
                priority: 1.0,
                deps: vec![1],
            },
            Task {
                id: 3,
                duration: 1.0,
                priority: 5.0,
                deps: vec![],
            },
            Task {
                id: 4,
                duration: 1.0,
                priority: 5.0,
                deps: vec![],
            },
        ]
    }

    #[test]
    fn respects_dependencies() {
        let t = chain();
        let s = schedule(&t, 2, Policy::Priority);
        // c cannot finish before a+b+c durations on the chain.
        assert!(s.finish[2] >= 6.0 - 1e-9, "chain finish {}", s.finish[2]);
        assert!(s.makespan >= 6.0 - 1e-9);
    }

    #[test]
    fn more_workers_reduce_makespan() {
        let t = chain();
        let one = schedule(&t, 1, Policy::Priority).makespan;
        let three = schedule(&t, 3, Policy::Priority).makespan;
        assert!(three <= one, "more workers should not increase makespan");
        // With 1 worker, makespan = sum of all durations = 8.
        assert!((one - 8.0).abs() < 1e-9, "one-worker makespan {one}");
    }

    #[test]
    fn all_tasks_scheduled() {
        let t = chain();
        let s = schedule(&t, 2, Policy::Fifo);
        assert!(s.finish.iter().all(|f| f.is_finite()));
    }
}
