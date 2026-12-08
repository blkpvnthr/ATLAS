"""Positive-control integration harness for the ATLAS connector (§18).

Exercises the full connector path against a running `atlas-serve`:

1. Health + zero-cost attestation.
2. A feature-selection problem with a KNOWN optimum (two dominant features under
   a cardinality-2 constraint) solved EXACTLY by ATLAS — asserts the known
   subset is returned and cost is $0.00.
3. The identical QUBO solved by QAOA — reports the optimality gap vs exact
   (quantum-vs-classical comparison; no advantage is claimed).

This is a plumbing/positive-control check, not a scientific qualification. Run:

    python -m atlas_client.positive_control            # against 127.0.0.1:8099
"""

from __future__ import annotations

import sys

from .connector import AtlasConnector, feature_selection_request


def main(base_url: str = "http://127.0.0.1:8099") -> int:
    c = AtlasConnector(base_url=base_url)
    health = c.health()
    assert health["external_cost_budget_usd"] == 0.0, "zero-cost budget violated"
    print(f"[ok] health: {health['status']}, budget ${health['external_cost_budget_usd']:.2f}")

    # Known optimum: features 1 and 3 dominate; cardinality 2 -> select {1,3}.
    relevance = [0.1, 5.0, 0.2, 3.0, 0.05]
    req = feature_selection_request(relevance, cardinality=2, lambda_cardinality=100.0)

    exact = c.optimize(req)
    assert exact["status"] == "completed", exact
    obs = exact["result"]["observables"]
    assert obs["selected_algorithm"] == "exact", obs["selected_algorithm"]
    assert obs["convergence"] == "optimal"
    assert exact["result"]["cost_usd"] == 0.0
    chosen = sorted(obs["solution"]["selected_features"])
    assert chosen == [1, 3], f"expected [1,3], got {chosen}"
    print(f"[ok] exact feature selection -> {chosen} (optimal, $0.00)")

    # Same problem via QAOA; report the gap vs exact.
    qreq = feature_selection_request(
        relevance, cardinality=2, lambda_cardinality=100.0, permitted_algorithms=["qaoa"]
    )
    q = c.optimize(qreq)
    qobs = q["result"]["observables"]
    gap = qobs.get("optimality_gap")
    print(
        f"[ok] qaoa feature selection -> {sorted(qobs['solution']['selected_features'])}, "
        f"algorithm={qobs['selected_algorithm']}, optimality_gap={gap}"
    )

    tel = c.telemetry()
    print(f"[ok] telemetry: {tel['total_runs']} runs, {tel['available_slots']} slots free")
    print("[PASS] ATLAS connector positive control")
    return 0


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8099"
    sys.exit(main(url))
