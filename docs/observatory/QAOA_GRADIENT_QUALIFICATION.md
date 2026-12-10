# QAOA Gradient-Descent Qualification (CP6 §5)

**Scope.** Qualify the `qaoa_gradient` optimization path in the ATLAS Rust
compute service against (a) the exact classical oracle (`BruteForce` / diagonal
ground state) and (b) the reference Nelder–Mead `qaoa` path, across multiple
problem families and seeds. Verify gradient correctness numerically, analyse
every §5 dimension, and return an explicit ACCEPT/IMPROVE determination.

**Code under test.**
- `crates/atlas-optimize/src/solver.rs` (~149–199): the `qaoa_gradient` branch
  — QAOA `depth: 1`, `VariationalMethod::GradientDescent { learning_rate: 0.1,
  steps: 80 }`, parameter-shift gradients, native statevector, `QAOA_MAX_QUBITS = 12`.
- `crates/atlas-algorithms/src/qaoa.rs`: `Qaoa`, `VariationalMethod`,
  `parameter_gradient`, `grad_norm_trace`, `run(...)`.
- `crates/atlas-algorithms/src/gradient.rs`: `parameter_shift_gradient`,
  `finite_difference_gradient`.
- `crates/atlas-opt`: `qubo_to_ising`, `BruteForce` (exact oracle), `Qubo`,
  `SimulatedAnnealing`.

**Reproducibility.** All numbers below are produced in-process, deterministically,
by `crates/atlas-algorithms/examples/qaoa_gradient_qualification.rs`:

```
cargo run --release --example qaoa_gradient_qualification -p atlas-algorithms
```

Backend: exact `StatevectorBackend` (f64). Zero external cost; simulation only
(`ATLAS_ALLOW_PHYSICAL=0`). Two live cross-checks were also performed against the
running `atlas-serve` on `127.0.0.1:8099` (`$0` fail-closed) — see §7.

---

## 1. Determination

**IMPROVE — applied.** The gradient mathematics are **correct**, but the
production path had one concrete, mathematically-justified defect: the
gradient-descent loop **returned the last iterate instead of the best-seen
iterate**. Fixed-step gradient descent on the non-convex QAOA energy landscape is
not monotone; with a bounded step budget the final iterate frequently overshoots
the minimum and can be worse than an earlier iterate (and even worse than the
grid seed). On a majority of non-trivial instances this made `qaoa_gradient`
return a materially worse — sometimes completely wrong — bitstring than the
Nelder–Mead reference.

The fix (one block in `qaoa.rs`) tracks the argmin of `⟨H_C⟩` over all evaluated
iterates and returns that point. It is deterministic, adds no hyperparameter,
changes **none** of the per-iteration descent dynamics / convergence trace /
gradient-norm trace (only the *returned* point), and matches the Nelder–Mead
branch, which already returns its best simplex vertex. After the fix the
`qaoa_gradient` bitstring optimality gap **equals the Nelder–Mead reference on all
28 benchmark instances**.

---

## 2. Gradient correctness (the single most important check)

Exact parameter-shift gradient (`Qaoa::parameter_gradient`, which chain-rules the
per-gate `½[E(θ+π/2) − E(θ−π/2)]` partials onto the `(γ, β)` angles) was compared
against an **independent central finite-difference** of the full objective
`E(γ,β) = ⟨ψ(γ,β)|H_C|ψ(γ,β)⟩` (step `ε = 1e-6`), evaluated through the public
`ansatz_circuit`. 36 checks across ring MaxCut, random MaxCut and random Ising, at
`p = 1` and `p = 2`, at several `(γ,β)` points including large angles.

| statistic | value |
|---|---|
| **global max abs error (param-shift vs central FD)** | **2.375e-8** |
| typical error, n ≤ 8 | 4e-10 – 3e-9 |
| max error, n = 10 (larger gradient magnitudes) | 1.3e-8 – 2.4e-8 |

The residual is consistent with finite-difference rounding (`O(ε²)` truncation +
`O(ε_machine/ε)` rounding), **not** a gradient error. **Verdict: the
parameter-shift gradient and its chain-rule aggregation are correct.** (This also
reproduces the existing unit tests `parameter_shift_matches_finite_difference`,
`single_rx_gradient_matches_analytic`, and
`qaoa_parameter_gradient_matches_finite_difference`.)

---

## 3. Exact vs Nelder–Mead vs qaoa_gradient (production configs, p = 1)

Optimality gap = `|E_returned − E_exact| / max(|E_exact|, 1)` (the `solver.rs`
formula), where `E_returned` is the Ising energy of the returned argmax-probability
bitstring. `overshoot` = the returned expectation is worse than the best point on
the recorded descent trajectory (i.e. the last iterate is not the best iterate).

### Before the fix (returns last iterate)

| instance | n | NM gap | **GD bitstring gap** | overshoot | GD final ‖∇‖ |
|---|---|---|---|---|---|
| ring_maxcut_n4…n12 | 4–12 | 0.0 | 0.0 | 0 | ~0 |
| rand_maxcut_n6_s1 | 6 | 0.0 | 0.0 | 0 | 9.9e-9 |
| rand_maxcut_n6_s2 | 6 | 0.0 | 0.0 | **1** | 4.88 |
| rand_maxcut_n6_s3 | 6 | 0.0 | 0.0 | 0 | 8.1e-9 |
| **rand_maxcut_n8_s1** | 8 | 0.0 | **0.1429** | **1** | 7.4e-9 |
| **rand_maxcut_n8_s2** | 8 | 0.0 | **1.0000** | **1** | 7.25 |
| rand_maxcut_n8_s3 | 8 | 0.0 | 0.0 | **1** | 5.96 |
| **rand_maxcut_n10_s1** | 10 | 0.0 | **0.9231** | **1** | 9.20 |
| **rand_maxcut_n10_s2** | 10 | 0.0 | **0.1500** | **1** | 3.3e-3 |
| **rand_maxcut_n10_s3** | 10 | 0.0 | **1.0000** | **1** | 8.32 |
| rand_maxcut_n12_s1 | 12 | 0.0 | 0.0 | **1** | 3.97 |
| **rand_maxcut_n12_s2** | 12 | 0.0 | **0.2174** | **1** | 3.74 |
| **rand_maxcut_n12_s3** | 12 | 0.0 | **0.2400** | 0 | 8.2e-9 |
| rand_ising_n6_s1 | 6 | 0.0818 | 0.0818 | 0 | 8.8e-9 |
| rand_ising_n8_s3 | 8 | 0.1798 | 0.1798 | 0 | 7.5e-9 |
| rand_ising_n10_s1 | 10 | 0.5212 | 0.5212 | 0 | 8.6e-9 |
| other rand_ising | 4–10 | ~0 | ~0 | 0 | <1e-8 |

**Summary (before):** 10 / 28 instances overshoot; **7 instances return a
strictly worse bitstring than the Nelder–Mead reference** (gaps up to **1.0** —
i.e. a completely wrong solution) on instances where NM achieves gap 0. This
directly confirms Report §5: "convergence quality inferior to the Nelder–Mead
qaoa."

### After the fix (returns best-seen iterate)

| instance | n | NM gap | **GD bitstring gap** | overshoot |
|---|---|---|---|---|
| all ring_maxcut | 4–12 | 0.0 | **0.0** | 0 |
| all rand_maxcut (12 instances) | 6–12 | 0.0 | **0.0** | 0 |
| rand_ising_n6_s1 | 6 | 0.0818 | **0.0818** | 0 |
| rand_ising_n8_s3 | 8 | 0.1798 | **0.1798** | 0 |
| rand_ising_n10_s1 | 10 | 0.5212 | **0.5212** | 0 |
| other rand_ising | 4–10 | ~0 | ~0 | 0 |

**Summary (after):** 0 / 28 overshoot-induced quality loss. `qaoa_gradient`'s
bitstring gap now **equals the Nelder–Mead reference on every instance.** The only
non-zero gaps that remain are the three random-Ising cases where **both** methods
hit the same value — these are intrinsic `p = 1` QAOA expressibility limits (the
most-probable `p=1` state is not the ground state), *not* optimizer defects. They
are removed by increasing depth (§6, dimension 8).

### Runtime (release, ms)

| instance | NM | GD | note |
|---|---|---|---|
| ring_maxcut_n4 | 0.47 | 0.38 | GD breaks at step 1 (grid seed already optimal, ‖∇‖≈0) |
| ring_maxcut_n12 | 149 | 141 | sparse (n edges) + GD converges in 1 step |
| rand_maxcut_n10_s2 | 61 | 598 | dense graph, GD runs all 80 steps |
| rand_maxcut_n12_s2 | 289 | 3331 | dense graph, GD runs all 80 steps |

GD cost is `steps × (eval + parameter_shift)`, and each parameter-shift gradient
costs `2 × n_parametric_gates` circuit executions. On **dense** graphs (random
`p=0.5`, ~`n²/4` couplings) GD is ~10× slower than NM; on **sparse** graphs
(rings) it is comparable because the grid seed hits `‖∇‖ < 1e-8` and the loop
breaks at step 1. This is an inherent property of parameter-shift GD, not a
defect — see dimension 5.

---

## 4. Learning-rate / step-rule study (local reference GD from the grid seed)

An independent local GD (built on the **same** production gradient,
`Qaoa::parameter_gradient`) was run from the production grid seed for 80 steps,
reporting the bitstring gap for both the **last** iterate and the **best-seen**
iterate, across learning rates, plus a deterministic **backtracking (Armijo)**
variant. Representative rows:

| instance | lr | gap (last) | **gap (best-seen)** | backtracking gap |
|---|---|---|---|---|
| rand_maxcut_n8_s1 | 0.01 | 0.0 | 0.0 | 0.0 |
| rand_maxcut_n8_s1 | 0.10 | **0.1429** | **0.0** | 0.0 |
| rand_maxcut_n8_s1 | 0.50 | **0.1429** | **0.0** | 0.0 |
| rand_maxcut_n12_s2 | 0.05 | 1.0000 | **0.0** | 0.0 |
| rand_maxcut_n12_s2 | 0.10 | 0.2174 | **0.0** | 0.0 |
| rand_maxcut_n12_s2 | 0.20 | 0.3478 | **0.0** | 0.0 |
| rand_ising_n6_s2 | 0.50 | 0.2344 | **0.0248** (= p=1 limit) | 0.0248 |
| rand_ising_n10_s1 | 0.50 | 5.17 | **0.5212** (= p=1 limit) | 0.5212 |

**Key finding.** Returning the **best-seen** iterate yields the optimal bitstring
(gap 0, or the shared `p=1` limit) **across every learning rate from 0.01 to
0.50**, whereas returning the last iterate fails for `lr ≥ 0.1`. The defect was
*which iterate is returned*, not the learning rate. With best-seen, the path is
**robust to learning-rate choice**, so the existing `lr = 0.1` needs no change.

The backtracking variant additionally drives `⟨H_C⟩` marginally **below** the grid
seed (e.g. rand_maxcut_n8_s1: −11.342 vs seed −11.252) while also reaching gap 0,
but it adds a hyperparameter and extra per-step circuit evaluations for a benefit
(~0.1 in `⟨H⟩` out of ~11) that does not change the returned **solution**. Per the
project's simplicity-wins standard it was **evaluated but not adopted**; best-seen
tracking alone fully resolves the correctness defect.

---

## 5. Initialization / seed sensitivity

- **The production path has no RNG.** The `p=1` seed is a deterministic 24×24
  grid search over `(γ,β)`; gradient descent is deterministic. Two identical runs
  are **bit-identical** (`best_params` and `best_expectation` equal) — verified in
  the harness (Section 6) and in the new test
  `qaoa_gradient_preserves_traces_and_determinism`.
- **Random-init sensitivity exists but is not on the production path.** Starting
  GD from 8 random `(γ,β)` points (local reference) shows the expected
  non-convex-landscape behaviour: the *last* iterate is erratic, and a minority of
  starts fall into a different basin even for best-seen (e.g. rand_ising_n8_s1,
  3/8 random starts → gap 0.965). This is precisely why the deterministic grid
  seed matters: it is a strong, reproducible initializer that, combined with
  best-seen, lands on the reference optimum.
- **Across all problem-generation seeds** (3 per `(family, n)`), post-fix
  `qaoa_gradient` matches the Nelder–Mead reference bitstring gap on every
  instance (§3).

---

## 6. Analysis of each §5 dimension

1. **Initialization strategies.** `p=1` grid search (24×24) is a strong,
   deterministic seed; `p>1` uses a linear ramp. Grid-seed + best-seen is robust;
   pure random init is basin-sensitive (§5). *No change needed.*
2. **Learning-rate selection.** With best-seen, quality is invariant to `lr ∈
   [0.01, 0.5]` (§4). `lr = 0.1` retained. *No change needed.*
3. **Gradient correctness.** Verified numerically: max abs error **2.375e-8** vs
   central FD (§2). *Correct.*
4. **Parameter-shift calculation.** Chain-rule aggregation of per-gate `½[E(θ+π/2)
   − E(θ−π/2)]` onto `(γ,β)` is exact (§2) and matches analytic single-gate
   derivatives. *Correct.*
5. **Optimizer selection.** Fixed-step GD is adequate *once best-seen is
   returned*. It is, however, more expensive than Nelder–Mead on dense circuits
   (§3 runtime) and does not beat NM on `⟨H⟩`. Its distinct value is the genuine
   per-iteration `gradient_norm` telemetry the Observatory consumes — not superior
   solutions. *Documented; fixed-step retained.*
6. **Adaptive step sizes.** Backtracking line search evaluated (§4): a marginal
   `⟨H⟩` gain, no change to the returned solution, at the cost of a new parameter
   and extra evaluations. *Evaluated, not adopted (simplicity).* 
7. **Convergence tolerances.** The loop breaks on `‖∇‖ < 1e-8`. On dense random
   instances the fixed step keeps `‖∇‖` at `O(1–10)`, so this rarely triggers and
   the loop runs the full `steps` — best-seen is what guarantees a good returned
   point. The pre-existing `1e-8` tolerance is **preserved unchanged**. (A future
   objective-plateau tolerance could cut wasted steps but is not required for
   correctness.)
8. **Circuit depth (p=1 vs p>1).** The code supports arbitrary depth. After the
   fix, GD's expectation gap **improves with depth** (ring_n8: p1 0.250 → p2 0.202
   → p3 0.210; rand_maxcut_n10_s1: 0.251 → 0.175 → 0.165; rand_ising_n8_s1: 0.282
   → 0.267 → 0.152), whereas **before** the fix GD *degraded* with depth (ring_n8:
   0.250 → 0.457 → 0.528) because the un-returned last iterate diverged in the
   larger parameter space. Nelder–Mead still leads slightly at `p>1` (it uses 400
   refine iterations vs the cruder ramp seed). Production uses `p=1`; this is
   informational, but confirms the method is now sane at higher depth.
9. **Numerical stability.** Exact f64 statevector; deterministic; gradient agrees
   with FD to ~1e-8; no NaN/Inf observed. *Stable.*
10. **Seed sensitivity.** None on the production (RNG-free, grid-seeded) path:
    bit-identical across runs and consistent across all problem seeds (§5).

---

## 7. Live cross-check (running atlas-serve, 127.0.0.1:8099)

Two instances were submitted to the live service (`Authorization: Bearer dev`,
async submit → poll `/api/v1/runs/{id}`), confirming the fixed path through the
real HTTP transport at `$0`:

| objective | selected_algorithm | objective_value | optimality_gap | cost_usd |
|---|---|---|---|---|
| `registered max_cut_ring n=8` | `qaoa_gradient` | **8.0** (= n) | **0.0** | 0.0 |
| `qubo linear=[-1,-1,-1] quad=[(0,1,.5),(1,2,.5)] minimize` | `qaoa_gradient` | **−2.0** | **0.0** | 0.0 |

Both returned `best_params` (the `[γ,β]` angles) and `provenance = deterministic
classical optimization … exact simulation`. `termination_reason` was
`max_steps_reached` (the descent reaches the step cap on these instances even
though best-seen captures the optimum early — accurate, not a defect).

---

## 8. The change applied

**File:** `crates/atlas-algorithms/src/qaoa.rs`, `Qaoa::run`, `GradientDescent`
branch. The loop now tracks `best_x`/`best_val` (argmin of `⟨H_C⟩` over every
evaluated iterate, initialised to the seed) and returns `best_x` instead of the
final `params`. Per-iteration `observer` emissions, the `convergence` trace, and
the `grad_norm_trace` are **unchanged** — only the returned point changes. This
mirrors the Nelder–Mead branch, which already returns its best simplex vertex.

**Why it is safe / justified:**
- It is standard optimizer hygiene — an optimizer must return the best point it
  evaluated, never an un-evaluated post-step point.
- It is deterministic and preserves all existing numerical tolerances (`1e-8`
  gradient-norm break retained; no FD/PSR tolerance touched).
- It strictly cannot worsen the result: the returned point is `≤` the seed in
  `⟨H_C⟩`, hence `≤` the pre-fix last iterate on average and never worse than the
  best evaluated iterate.

**New regression tests** (all green):
- `qaoa.rs :: qaoa_gradient_returns_best_seen_not_last_iterate` — on an
  overshooting instance, asserts the returned expectation equals the trajectory
  minimum and is no worse than the seed, and that the instance is genuinely
  non-monotone (would fail pre-fix).
- `qaoa.rs :: qaoa_gradient_recovers_optimum_where_fixed_step_overshoots` — on two
  instances with a pre-fix gap of 1.0, asserts the exact classical optimum is now
  recovered.
- `qaoa.rs :: qaoa_gradient_matches_nelder_mead_reference_bitstring` — GD and NM
  return the same bitstring energy.
- `qaoa.rs :: qaoa_gradient_preserves_traces_and_determinism` — traces still
  produced per step; runs are bit-identical.
- `solver.rs :: qaoa_gradient_production_path_recovers_optimum_on_overshooting_instance`
  — the production `solve()` dispatch reports gap `< 1e-9` on the n=8 instance
  that previously produced gap ≈ 1.0.

---

## 9. Test result

Full workspace `cargo test`:

| | passed | failed | ignored |
|---|---|---|---|
| baseline (pre-change) | 264 | 0 | 0 |
| **after change** | **269** | **0** | **0** |

+5 new tests, **0 regressions**. The qualification harness lives at
`crates/atlas-algorithms/examples/qaoa_gradient_qualification.rs` (an example — it
is not part of the test count and does not run under `cargo test`).

---

## 10. Conclusion

- **Gradient correctness:** VERIFIED (max abs error 2.375e-8 vs central FD).
- **Defect:** the GD loop returned the last (overshot) iterate — 10/28 instances
  non-monotone, 7/28 returning a materially worse bitstring than the reference
  (gaps up to 1.0).
- **Determination:** **IMPROVE — applied.** Return the best-seen iterate (one
  block, no new hyperparameter, determinism and all tolerances preserved).
- **Result:** post-fix `qaoa_gradient` matches the Nelder–Mead reference bitstring
  gap on all 28 instances; the method now also improves with circuit depth.
- **Residual honesty:** `qaoa_gradient` is not superior to Nelder–Mead on `p=1`
  solution quality and is more expensive on dense circuits; its justified role is
  genuine per-iteration `gradient_norm` telemetry for the Observatory. The
  remaining non-zero gaps on a few random-Ising instances are intrinsic `p=1`
  expressibility limits shared with the reference, removed by greater depth.
