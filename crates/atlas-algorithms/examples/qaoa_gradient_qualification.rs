//! QAOA gradient-descent qualification harness (CP6 §5).
//!
//! Deterministic, in-process benchmark that qualifies the `qaoa_gradient`
//! optimization path against (a) the exact classical oracle (`BruteForce` /
//! diagonal ground state) and (b) the Nelder–Mead QAOA reference, over MULTIPLE
//! problem instances (rings, random MaxCut, random Ising) and multiple seeds.
//!
//! It also:
//!   * verifies the parameter-shift gradient numerically against central finite
//!     differences at several random points (the single most important check);
//!   * studies learning-rate / initialization / step-rule sensitivity using an
//!     independent local gradient-descent reference built on the SAME production
//!     gradient (`Qaoa::parameter_gradient`); and
//!   * exercises p=1 vs p>1.
//!
//! Run with:
//!   cargo run --release --example qaoa_gradient_qualification -p atlas-algorithms
//!
//! Zero external cost; exact statevector simulation only.

use std::collections::BTreeMap;
use std::time::Instant;

use atlas_algorithms::{
    gradient::gradient_norm, qaoa::NullObserver, Qaoa, StatevectorBackend, VariationalMethod,
};
use atlas_opt::{qubo_to_ising, BruteForce, ClassicalSolver, Ising, Qubo};
use atlas_quantum::DiagonalHamiltonian;
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

const QAOA_MAX_QUBITS: usize = 12;

/// A labelled problem instance: the Ising cost Hamiltonian plus its exact
/// ground energy (from brute force over the equivalent QUBO).
struct Instance {
    label: String,
    ising: Ising,
    ground_energy: f64,
}

/// Build an Instance from a QUBO (ground energy via exact brute force).
fn instance_from_qubo(label: String, q: &Qubo) -> Instance {
    let ground_energy = BruteForce::default().solve(q).unwrap().energy;
    Instance {
        label,
        ising: qubo_to_ising(q),
        ground_energy,
    }
}

/// Ring MaxCut as a minimization QUBO: minimize -cut where cut = Σ (x_i + x_j - 2 x_i x_j).
fn ring_maxcut_qubo(n: usize) -> Qubo {
    let mut q = Qubo::zeros(n);
    for i in 0..n {
        let j = (i + 1) % n;
        let (a, b) = if i < j { (i, j) } else { (j, i) };
        // -cut contribution: -(x_a + x_b - 2 x_a x_b)
        q.add_linear(a, -1.0).unwrap();
        q.add_linear(b, -1.0).unwrap();
        q.add_quadratic(a, b, 2.0).unwrap();
    }
    q
}

/// Random MaxCut (Erdos–Renyi, edge prob p) as a minimization QUBO.
fn random_maxcut_qubo(n: usize, p: f64, rng: &mut ChaCha20Rng) -> Qubo {
    let mut q = Qubo::zeros(n);
    for i in 0..n {
        for j in (i + 1)..n {
            if rng.gen::<f64>() < p {
                q.add_linear(i, -1.0).unwrap();
                q.add_linear(j, -1.0).unwrap();
                q.add_quadratic(i, j, 2.0).unwrap();
            }
        }
    }
    q
}

/// Random Ising directly (h, J ~ U[-1,1], ~50% couplings present), stored as an
/// equivalent minimization QUBO so brute force gives the ground energy.
fn random_ising_qubo(n: usize, rng: &mut ChaCha20Rng) -> Qubo {
    // Build Ising then convert back? Simpler: build a QUBO with random linear and
    // quadratic coefficients (this is an arbitrary diagonal cost, equivalent in
    // generality to a random Ising after transform).
    let mut q = Qubo::zeros(n);
    for i in 0..n {
        q.add_linear(i, rng.gen_range(-1.0..1.0)).unwrap();
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if rng.gen::<f64>() < 0.6 {
                q.add_quadratic(i, j, rng.gen_range(-1.0..1.0)).unwrap();
            }
        }
    }
    q
}

/// Relative optimality gap matching `solver.rs`: |(E - E*)| / max(|E*|, 1).
fn gap(e: f64, ground: f64) -> f64 {
    let denom = ground.abs().max(1.0);
    ((e - ground) / denom).abs()
}

/// Expectation of the canonical ansatz at `params` (uses the public ansatz).
fn expectation_at(qa: &Qaoa, ising: &Ising, ham: &DiagonalHamiltonian, params: &[f64]) -> f64 {
    let circ = qa.ansatz_circuit(ising, params);
    let backend = StatevectorBackend;
    use atlas_algorithms::Backend;
    let sv = backend.execute(&circ).unwrap();
    ham.expectation(&sv)
}

/// Central finite-difference gradient of the full (γ,β) objective at `params`.
fn fd_gradient(
    qa: &Qaoa,
    ising: &Ising,
    ham: &DiagonalHamiltonian,
    params: &[f64],
    eps: f64,
) -> Vec<f64> {
    let mut g = vec![0.0; params.len()];
    for k in 0..params.len() {
        let mut pp = params.to_vec();
        let mut pm = params.to_vec();
        pp[k] += eps;
        pm[k] -= eps;
        g[k] = (expectation_at(qa, ising, ham, &pp) - expectation_at(qa, ising, ham, &pm))
            / (2.0 * eps);
    }
    g
}

/// Bitstring energy (Ising) of the argmax-probability basis state of the final
/// state at `params` — mirrors how `QaoaResult::best_bitstring` is formed.
fn bitstring_energy_at(qa: &Qaoa, ising: &Ising, params: &[f64]) -> f64 {
    let circ = qa.ansatz_circuit(ising, params);
    let backend = StatevectorBackend;
    use atlas_algorithms::Backend;
    let sv = backend.execute(&circ).unwrap();
    let probs: Vec<f64> = sv.amps.iter().map(|a| a.norm_sqr()).collect();
    let k = probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap();
    ising.energy_index(k)
}

/// Grid-search seed for p=1 (mirrors `Qaoa::seed_params`, exposed locally so the
/// local reference GD starts from the SAME point production uses).
fn grid_seed_p1(qa: &Qaoa, ising: &Ising, ham: &DiagonalHamiltonian) -> Vec<f64> {
    use std::f64::consts::PI;
    let steps = qa.grid_steps.max(2);
    let mut best = (f64::INFINITY, 0.0, 0.0);
    for gi in 0..steps {
        let gamma = 2.0 * PI * (gi as f64) / (steps as f64);
        for bi in 0..steps {
            let beta = PI * (bi as f64) / (steps as f64);
            let v = expectation_at(qa, ising, ham, &[gamma, beta]);
            if v < best.0 {
                best = (v, gamma, beta);
            }
        }
    }
    vec![best.1, best.2]
}

/// Local fixed-step GD reference (mirrors the PRODUCTION loop exactly), but
/// tracks the best-seen iterate as well as the last iterate. `iters` and
/// `final_gnorm` are retained for diagnostics though not every section prints
/// them.
#[allow(dead_code)]
struct LocalGd {
    last_exp: f64,
    best_exp: f64,
    last_params: Vec<f64>,
    best_params: Vec<f64>,
    iters: usize,
    final_gnorm: f64,
}

fn local_gd_fixed(
    qa: &Qaoa,
    ising: &Ising,
    ham: &DiagonalHamiltonian,
    start: &[f64],
    lr: f64,
    steps: usize,
) -> LocalGd {
    let mut params = start.to_vec();
    let mut best_exp = f64::INFINITY;
    let mut best_params = params.clone();
    let mut iters = 0;
    let mut final_gnorm = 0.0;
    for _ in 0..steps {
        let value = expectation_at(qa, ising, ham, &params);
        let grad = qa.parameter_gradient(ising, ham, &StatevectorBackend, &params).unwrap();
        let gnorm = gradient_norm(&grad);
        final_gnorm = gnorm;
        if value < best_exp {
            best_exp = value;
            best_params = params.clone();
        }
        iters += 1;
        if gnorm < 1e-8 {
            break;
        }
        for (p, g) in params.iter_mut().zip(grad.iter()) {
            *p -= lr * g;
        }
    }
    // The "last iterate" is the params after the final step; evaluate it.
    let final_eval = expectation_at(qa, ising, ham, &params);
    if final_eval < best_exp {
        best_exp = final_eval;
        best_params = params.clone();
    }
    LocalGd {
        last_exp: final_eval,
        best_exp,
        last_params: params,
        best_params,
        iters,
        final_gnorm,
    }
}

/// Local backtracking (Armijo) GD reference: deterministic, monotone-decreasing,
/// returns the best-seen iterate. `lr` is the initial trial step.
fn local_gd_backtrack(
    qa: &Qaoa,
    ising: &Ising,
    ham: &DiagonalHamiltonian,
    start: &[f64],
    lr0: f64,
    steps: usize,
) -> LocalGd {
    let mut params = start.to_vec();
    let mut best_exp = f64::INFINITY;
    let mut best_params = params.clone();
    let mut iters = 0;
    let mut final_gnorm = 0.0;
    let c = 1e-4; // Armijo constant
    let shrink = 0.5;
    for _ in 0..steps {
        let value = expectation_at(qa, ising, ham, &params);
        let grad = qa.parameter_gradient(ising, ham, &StatevectorBackend, &params).unwrap();
        let gnorm = gradient_norm(&grad);
        final_gnorm = gnorm;
        if value < best_exp {
            best_exp = value;
            best_params = params.clone();
        }
        iters += 1;
        if gnorm < 1e-8 {
            break;
        }
        let gg = gnorm * gnorm;
        // Backtracking line search along -grad.
        let mut step = lr0;
        let mut accepted = false;
        for _ in 0..30 {
            let trial: Vec<f64> = params
                .iter()
                .zip(grad.iter())
                .map(|(p, g)| p - step * g)
                .collect();
            let fv = expectation_at(qa, ising, ham, &trial);
            if fv <= value - c * step * gg {
                params = trial;
                accepted = true;
                break;
            }
            step *= shrink;
        }
        if !accepted {
            break; // step underflow → converged
        }
    }
    let final_eval = expectation_at(qa, ising, ham, &params);
    if final_eval < best_exp {
        best_exp = final_eval;
        best_params = params.clone();
    }
    LocalGd {
        last_exp: final_eval,
        best_exp,
        last_params: params,
        best_params,
        iters,
        final_gnorm,
    }
}

fn build_instances() -> Vec<Instance> {
    let mut out = Vec::new();
    // Rings (even n → known optimum cut = n → ground energy = -n).
    for &n in &[4usize, 6, 8, 10, 12] {
        out.push(instance_from_qubo(
            format!("ring_maxcut_n{n}"),
            &ring_maxcut_qubo(n),
        ));
    }
    // Random MaxCut, p=0.5, several seeds.
    for &n in &[6usize, 8, 10, 12] {
        for seed in 1u64..=3 {
            let mut rng = ChaCha20Rng::seed_from_u64(1000 + n as u64 * 10 + seed);
            out.push(instance_from_qubo(
                format!("rand_maxcut_n{n}_s{seed}"),
                &random_maxcut_qubo(n, 0.5, &mut rng),
            ));
        }
    }
    // Random Ising/QUBO, several seeds.
    for &n in &[4usize, 6, 8, 10] {
        for seed in 1u64..=3 {
            let mut rng = ChaCha20Rng::seed_from_u64(7000 + n as u64 * 10 + seed);
            out.push(instance_from_qubo(
                format!("rand_ising_n{n}_s{seed}"),
                &random_ising_qubo(n, &mut rng),
            ));
        }
    }
    out
}

fn main() {
    let backend = StatevectorBackend;
    let instances = build_instances();

    // ============================================================
    // SECTION 1: Gradient correctness (parameter-shift vs finite difference)
    // ============================================================
    println!("## SECTION 1: GRADIENT CORRECTNESS (parameter-shift vs central finite-difference)");
    println!("instance,n,point,max_abs_err_vs_fd");
    let eps = 1e-6;
    let mut global_max_err: f64 = 0.0;
    // A handful of representative instances across the families.
    let grad_check_labels = [
        "ring_maxcut_n4",
        "ring_maxcut_n8",
        "rand_maxcut_n6_s1",
        "rand_maxcut_n10_s2",
        "rand_ising_n6_s1",
        "rand_ising_n10_s3",
    ];
    for inst in instances.iter().filter(|i| grad_check_labels.contains(&i.label.as_str())) {
        let ham = DiagonalHamiltonian::from_ising(inst.ising.clone());
        // p=1 and p=2 points.
        for (depth, points) in [
            (1usize, vec![vec![0.3, 0.7], vec![1.1, 2.4], vec![5.0, 0.2], vec![2.0, 1.5]]),
            (2usize, vec![vec![0.3, 0.9, 0.7, 0.2], vec![1.4, 2.1, 0.6, 1.9]]),
        ] {
            let qa = Qaoa {
                depth,
                ..Default::default()
            };
            for (pi, pt) in points.iter().enumerate() {
                let psr = qa.parameter_gradient(&inst.ising, &ham, &backend, pt).unwrap();
                let fd = fd_gradient(&qa, &inst.ising, &ham, pt, eps);
                let max_err = psr
                    .iter()
                    .zip(fd.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                global_max_err = global_max_err.max(max_err);
                println!(
                    "{},{},p{}_pt{},{:.3e}",
                    inst.label, inst.ising.n, depth, pi, max_err
                );
            }
        }
    }
    println!("GRADIENT_CORRECTNESS_GLOBAL_MAX_ABS_ERR,{:.3e}", global_max_err);
    println!();

    // ============================================================
    // SECTION 2: Exact vs Nelder–Mead vs qaoa_gradient (PRODUCTION configs)
    // ============================================================
    println!("## SECTION 2: EXACT vs NELDER-MEAD vs QAOA_GRADIENT (production configs, p=1)");
    println!("instance,n,ground,nm_gap,nm_runtime_ms,gd_seed_exp,gd_min_traj_exp,gd_final_exp,gd_overshoot,gd_bitstring_gap,gd_iters,gd_final_gnorm,gd_runtime_ms");
    for inst in instances.iter().filter(|i| i.ising.n <= QAOA_MAX_QUBITS) {
        // Nelder–Mead (production default).
        let nm = Qaoa {
            depth: 1,
            method: VariationalMethod::NelderMead,
            ..Default::default()
        };
        let t0 = Instant::now();
        let nm_res = nm.run(&inst.ising, &backend, &mut NullObserver).unwrap();
        let nm_ms = t0.elapsed().as_secs_f64() * 1e3;
        let nm_gap = gap(nm_res.best_bitstring_energy, inst.ground_energy);

        // qaoa_gradient (production: lr=0.1, steps=80).
        let gd = Qaoa {
            depth: 1,
            method: VariationalMethod::GradientDescent {
                learning_rate: 0.1,
                steps: 80,
            },
            ..Default::default()
        };
        let t1 = Instant::now();
        let gd_res = gd.run(&inst.ising, &backend, &mut NullObserver).unwrap();
        let gd_ms = t1.elapsed().as_secs_f64() * 1e3;
        let gd_seed_exp = *gd_res.convergence.first().unwrap();
        let gd_min_traj = gd_res
            .convergence
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let gd_final_exp = gd_res.best_expectation;
        let overshoot = gd_final_exp > gd_min_traj + 1e-9;
        let gd_bit_gap = gap(gd_res.best_bitstring_energy, inst.ground_energy);
        let gd_final_gnorm = *gd_res.grad_norm_trace.last().unwrap_or(&f64::NAN);

        println!(
            "{},{},{:.4},{:.4e},{:.4e},{:.4},{:.4},{:.4},{},{:.4e},{},{:.3e},{:.4e}",
            inst.label,
            inst.ising.n,
            inst.ground_energy,
            nm_gap,
            nm_ms,
            gd_seed_exp,
            gd_min_traj,
            gd_final_exp,
            overshoot as u8,
            gd_bit_gap,
            gd_res.convergence.len(),
            gd_final_gnorm,
            gd_ms,
        );
    }
    println!();

    // ============================================================
    // SECTION 3: Learning-rate & step-rule study (local reference GD from the
    // grid seed), reporting last-iterate vs best-seen expectation gap to ground.
    // ============================================================
    println!("## SECTION 3: LEARNING-RATE / STEP-RULE STUDY (local GD from grid seed, 80 steps)");
    println!("instance,n,seed_exp,lr,fixed_last_exp,fixed_best_exp,fixed_bit_gap_last,fixed_bit_gap_best,backtrack_best_exp,backtrack_bit_gap");
    let study_labels = [
        "ring_maxcut_n6",
        "ring_maxcut_n10",
        "rand_maxcut_n8_s1",
        "rand_maxcut_n12_s2",
        "rand_ising_n6_s2",
        "rand_ising_n10_s1",
    ];
    for inst in instances.iter().filter(|i| study_labels.contains(&i.label.as_str())) {
        let ham = DiagonalHamiltonian::from_ising(inst.ising.clone());
        let qa = Qaoa {
            depth: 1,
            ..Default::default()
        };
        let seed = grid_seed_p1(&qa, &inst.ising, &ham);
        let seed_exp = expectation_at(&qa, &inst.ising, &ham, &seed);
        // Backtracking (initial step 0.5) — same for all lr rows; compute once.
        let bt = local_gd_backtrack(&qa, &inst.ising, &ham, &seed, 0.5, 80);
        let bt_bit_gap = gap(
            bitstring_energy_at(&qa, &inst.ising, &bt.best_params),
            inst.ground_energy,
        );
        for &lr in &[0.01, 0.05, 0.1, 0.2, 0.5] {
            let r = local_gd_fixed(&qa, &inst.ising, &ham, &seed, lr, 80);
            let bit_gap_last = gap(
                bitstring_energy_at(&qa, &inst.ising, &r.last_params),
                inst.ground_energy,
            );
            let bit_gap_best = gap(
                bitstring_energy_at(&qa, &inst.ising, &r.best_params),
                inst.ground_energy,
            );
            println!(
                "{},{},{:.4},{},{:.4},{:.4},{:.4e},{:.4e},{:.4},{:.4e}",
                inst.label,
                inst.ising.n,
                seed_exp,
                lr,
                r.last_exp,
                r.best_exp,
                bit_gap_last,
                bit_gap_best,
                bt.best_exp,
                bt_bit_gap,
            );
        }
    }
    println!();

    // ============================================================
    // SECTION 4: Initialization / seed sensitivity (GD from K random starts).
    // ============================================================
    println!("## SECTION 4: INITIALIZATION SENSITIVITY (production fixed-step GD lr=0.1 from random starts)");
    println!("instance,n,start_idx,start_exp,last_exp,best_exp,bit_gap_last,bit_gap_best");
    use std::f64::consts::PI;
    for inst in instances.iter().filter(|i| {
        ["ring_maxcut_n8", "rand_maxcut_n10_s1", "rand_ising_n8_s1"].contains(&i.label.as_str())
    }) {
        let ham = DiagonalHamiltonian::from_ising(inst.ising.clone());
        let qa = Qaoa {
            depth: 1,
            ..Default::default()
        };
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        for s in 0..8 {
            let start = vec![rng.gen_range(0.0..2.0 * PI), rng.gen_range(0.0..PI)];
            let start_exp = expectation_at(&qa, &inst.ising, &ham, &start);
            let r = local_gd_fixed(&qa, &inst.ising, &ham, &start, 0.1, 80);
            let bit_gap_last = gap(
                bitstring_energy_at(&qa, &inst.ising, &r.last_params),
                inst.ground_energy,
            );
            let bit_gap_best = gap(
                bitstring_energy_at(&qa, &inst.ising, &r.best_params),
                inst.ground_energy,
            );
            println!(
                "{},{},{},{:.4},{:.4},{:.4},{:.4e},{:.4e}",
                inst.label, inst.ising.n, s, start_exp, r.last_exp, r.best_exp, bit_gap_last, bit_gap_best
            );
        }
    }
    println!();

    // ============================================================
    // SECTION 5: Circuit depth p=1 vs p=2 vs p=3 (Nelder–Mead and GD).
    // ============================================================
    println!("## SECTION 5: CIRCUIT DEPTH (expectation gap to ground; NM vs GD, lr=0.1 steps=120)");
    println!("instance,n,depth,nm_exp,nm_gap_exp,gd_final_exp,gd_gap_exp");
    for inst in instances.iter().filter(|i| {
        ["ring_maxcut_n8", "rand_maxcut_n10_s1", "rand_ising_n8_s1"].contains(&i.label.as_str())
    }) {
        for depth in 1usize..=3 {
            let nm = Qaoa {
                depth,
                method: VariationalMethod::NelderMead,
                ..Default::default()
            };
            let nm_res = nm.run(&inst.ising, &backend, &mut NullObserver).unwrap();
            let gd = Qaoa {
                depth,
                method: VariationalMethod::GradientDescent {
                    learning_rate: 0.1,
                    steps: 120,
                },
                ..Default::default()
            };
            let gd_res = gd.run(&inst.ising, &backend, &mut NullObserver).unwrap();
            // Expectation "gap" relative to the true ground energy (an achievable
            // lower bound for ⟨H⟩ since the ground state is a product-diagonal
            // eigenstate). Note ⟨H⟩ ≥ ground always.
            let gref = inst.ground_energy;
            let denom = gref.abs().max(1.0);
            println!(
                "{},{},{},{:.4},{:.4e},{:.4},{:.4e}",
                inst.label,
                inst.ising.n,
                depth,
                nm_res.best_expectation,
                ((nm_res.best_expectation - gref) / denom).abs(),
                gd_res.best_expectation,
                ((gd_res.best_expectation - gref) / denom).abs(),
            );
        }
    }
    println!();

    // ============================================================
    // SECTION 6: Determinism check (two runs identical).
    // ============================================================
    println!("## SECTION 6: DETERMINISM (two identical GD runs must match bit-for-bit)");
    let inst = instances.iter().find(|i| i.label == "rand_maxcut_n10_s1").unwrap();
    let gd = Qaoa {
        depth: 1,
        method: VariationalMethod::GradientDescent {
            learning_rate: 0.1,
            steps: 80,
        },
        ..Default::default()
    };
    let r1 = gd.run(&inst.ising, &backend, &mut NullObserver).unwrap();
    let r2 = gd.run(&inst.ising, &backend, &mut NullObserver).unwrap();
    println!(
        "determinism_params_equal={},determinism_exp_equal={}",
        r1.best_params == r2.best_params,
        r1.best_expectation == r2.best_expectation
    );

    // Silence unused warnings for BTreeMap import if feature-gated away.
    let _ = BTreeMap::<usize, usize>::new();
}
