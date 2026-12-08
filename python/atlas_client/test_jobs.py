"""Durable job-registry acceptance (§8/§17) against a live `atlas-serve`.

Verifies: a feature-selection job runs to COMPLETED and is durably persisted;
idempotent re-submission returns the same recorded result (no second run);
restart recovery reconstructs terminal state from a fresh registry sharing the
same SQLite file; evidence integrity holds; and the hard fail-closed invariants
reject physical/paid jobs. Run with the service up:

    python -m atlas_client.test_jobs            # 127.0.0.1:8099
"""

from __future__ import annotations

import sys
import tempfile
import os

from .connector import AtlasConnector
from .jobs import JobRegistry, OptimizationJob, RunState


def _job(jid: str) -> OptimizationJob:
    return OptimizationJob(
        research_job_id=jid,
        experiment_id="E56-durable",
        workload="feature_selection",
        objective={
            "type": "feature_selection",
            "relevance": [0.1, 5.0, 0.2, 3.0, 0.05],
            "cardinality": 2,
            "lambda_cardinality": 100.0,
        },
        dataset_fingerprint="synthetic-seed7",
        permitted_algorithms=["exact"],
        resource_budget={"max_vars": 16, "wall_s": 10},
        train_boundary={"train": [0, 600], "validation": [600, 1000]},
        reproducibility={"seed": 7},
    )


def main(base_url: str = "http://127.0.0.1:8099") -> int:
    conn = AtlasConnector(base_url=base_url)
    assert conn.health()["external_cost_budget_usd"] == 0.0

    db = os.path.join(tempfile.mkdtemp(), "atlas_jobs.sqlite")
    reg = JobRegistry(db, connector=conn)

    # 1) Submit → completed + durable.
    r = reg.submit(_job("job-1"))
    assert r.state == RunState.COMPLETED.value, r
    assert sorted(r.candidate_solution) == [1, 3], r.candidate_solution
    assert r.optimality_gap == 0.0 and r.cost_usd == 0.0
    assert r.evidence_hash, "evidence hash persisted"
    print(f"[ok] durable job-1 → {r.state}, selected {sorted(r.candidate_solution)}, gap {r.optimality_gap}")

    # 2) Idempotent re-submit → same recorded result (identical content key).
    before = conn.telemetry()["total_runs"]
    r2 = reg.submit(_job("job-1"))
    after = conn.telemetry()["total_runs"]
    assert r2.evidence_hash == r.evidence_hash
    assert after == before, "idempotent re-submit must not launch a second run"
    print("[ok] idempotent re-submit returned the recorded result (no new run)")

    # 3) Evidence integrity + persisted lookup.
    assert reg.verify_evidence("job-1")
    assert reg.get("job-1")["state"] == RunState.COMPLETED.value
    reg.close()

    # 4) Restart recovery: a fresh registry over the same DB reads terminal state.
    reg2 = JobRegistry(db, connector=conn)
    rec = reg2.get("job-1")
    assert rec and rec["state"] == RunState.COMPLETED.value
    assert not reg2.recover(), "already terminal → nothing to recover"
    print("[ok] restart recovery: terminal state reconstructed from SQLite")

    # 5) Fail-closed invariants: physical/paid job is REJECTED locally (no submit).
    bad = _job("job-bad")
    bad.allow_physical = True
    bad.max_budget_usd = 10.0
    rr = reg2.submit(bad)
    assert rr.state == RunState.REJECTED.value and "physical" in rr.note
    print(f"[ok] fail-closed: physical/paid job REJECTED ({rr.note.split(';')[0]})")
    reg2.close()

    print("[PASS] durable job registry")
    return 0


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8099"
    sys.exit(main(url))
