"""Durable research-optimization job registry (M8.1 §8).

A persistent, restart-recoverable orchestrator for submitting bounded
research-optimization jobs to the live ATLAS service (`atlas-serve`) and durably
recording authoritative requests, results, and evidence references — independent
of any transient event bus. Built as an ATLAS client library so C-Engine (or any
app) imports it; ATLAS runs as its own process and never sees raw data.

Design (aligned with the C-Engine `pmtde/m9/atlas_contract.py` model so the two
seams reconcile into one): the `RunState` lifecycle mirrors `atlas-service`'s
RunRecord; `OptimizationJob` carries the submit fields (idempotency, resource
budget, train/validation boundary, reproducibility) and the hard zero-cost /
simulation-only invariants (`allow_physical=False`, `max_budget_usd=0.0`).

Persistence is stdlib `sqlite3` (no third-party deps). Guarantees:
- **Idempotent submission** — a repeat idempotency key returns the recorded run.
- **Durable terminal states** — authoritative request/result/evidence persisted.
- **Duplicate detection** — same job content ⇒ same key ⇒ one run.
- **Restart recovery** — non-terminal jobs are re-polled against the service.
- **Evidence integrity** — the content hash is stored and re-checkable.
- **Fail-closed** — a non-zero budget or physical request is rejected locally;
  an unreachable service yields `BLOCKED`, never a fabricated result.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional

from .connector import AtlasConnector, AtlasError

JOB_CONTRACT_VERSION = "atlas-jobs-1.0.0"


class RunState(str, Enum):
    """Lifecycle, mirroring atlas-service RunRecord (+ C-Engine-side BLOCKED)."""

    SUBMITTED = "submitted"
    VALIDATING = "validating"
    QUEUED = "queued"
    RUNNING = "running"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    BLOCKED = "blocked"  # no reachable ATLAS service

    @property
    def terminal(self) -> bool:
        return self in {
            RunState.COMPLETED,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.REJECTED,
            RunState.BLOCKED,
        }


@dataclass
class OptimizationJob:
    """A versioned research-optimization submission (§7 submit fields)."""

    research_job_id: str
    experiment_id: str
    objective: dict  # a declarative atlas-optimize objective (e.g. feature_selection)
    workload: str = "feature_selection"
    dataset_fingerprint: str = ""
    feature_schema_version: str = ""
    permitted_algorithms: list = field(default_factory=list)
    resource_budget: dict = field(default_factory=dict)  # cpu_s / mem_mb / max_vars / wall_s
    train_boundary: dict = field(default_factory=dict)  # train/validation ranges (no leakage)
    reproducibility: dict = field(default_factory=dict)  # seed, commit, versions
    correlation_id: str = ""
    allow_physical: bool = False  # HARD: must stay False (ATLAS sim-only)
    max_budget_usd: float = 0.0  # HARD: must stay 0.0

    def idempotency_key(self) -> str:
        payload = json.dumps(
            {
                "j": self.research_job_id,
                "e": self.experiment_id,
                "d": self.dataset_fingerprint,
                "w": self.workload,
                "o": self.objective,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    def validate(self) -> tuple[bool, list]:
        """Local fail-closed validation (physical/paid forbidden; budgets present)."""
        errs: list[str] = []
        if self.allow_physical:
            errs.append("physical execution forbidden (ATLAS simulation-only, $0 policy)")
        if self.max_budget_usd != 0.0:
            errs.append("non-zero budget forbidden (no paid backend authorized)")
        if not self.objective:
            errs.append("missing objective")
        if not self.train_boundary:
            errs.append("missing train/validation boundary (no final-holdout leakage allowed)")
        return (len(errs) == 0, errs)

    def to_request(self) -> dict:
        """Map to the atlas-optimize OptimizationRequest wire shape."""
        return {
            "workload": self.workload,
            "experiment_id": self.experiment_id,
            "objective": self.objective,
            "permitted_algorithms": self.permitted_algorithms or [],
            "dataset_fingerprint": self.dataset_fingerprint or None,
            "budgets": {"external_spend_usd": 0.0},
            "idempotency_key": self.idempotency_key(),
        }


@dataclass
class OptimizationResult:
    """Durable authoritative result (§7 result fields)."""

    research_job_id: str
    state: str
    selected_algorithm: Optional[str] = None
    candidate_solution: Any = None
    objective_value: Optional[float] = None
    constraints_satisfied: Optional[bool] = None
    optimality_gap: Optional[float] = None
    convergence: Optional[str] = None
    backend: Optional[str] = None
    provenance: str = "simulated"
    evidence_hash: Optional[str] = None
    cost_usd: float = 0.0
    note: str = ""


class JobRegistry:
    """Durable SQLite-backed registry wrapping a live ATLAS service."""

    def __init__(self, db_path: str, connector: Optional[AtlasConnector] = None) -> None:
        self.db_path = db_path
        self.connector = connector or AtlasConnector()
        self._db = sqlite3.connect(db_path)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS jobs (
                   idem TEXT PRIMARY KEY,
                   research_job_id TEXT,
                   run_id TEXT,
                   state TEXT,
                   job_json TEXT,
                   result_json TEXT,
                   evidence_hash TEXT,
                   created REAL,
                   updated REAL
               )"""
        )
        self._db.commit()

    # -- internal ----------------------------------------------------------
    def _write(self, idem: str, job: OptimizationJob, run_id: str, state: RunState,
               result: Optional[OptimizationResult]) -> None:
        now = time.time()
        row = self._db.execute("SELECT created FROM jobs WHERE idem=?", (idem,)).fetchone()
        created = row[0] if row else now
        self._db.execute(
            """INSERT OR REPLACE INTO jobs
               (idem, research_job_id, run_id, state, job_json, result_json, evidence_hash, created, updated)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                idem,
                job.research_job_id,
                run_id,
                state.value,
                json.dumps(asdict(job)),
                json.dumps(asdict(result)) if result else None,
                result.evidence_hash if result else None,
                created,
                now,
            ),
        )
        self._db.commit()

    def _row(self, idem: str) -> Optional[sqlite3.Row]:
        cur = self._db.execute(
            "SELECT idem, research_job_id, run_id, state, result_json, evidence_hash FROM jobs WHERE idem=?",
            (idem,),
        )
        return cur.fetchone()

    def _finish_from_record(self, job: OptimizationJob, idem: str, run_id: str, rec: dict) -> OptimizationResult:
        status = rec.get("status", "failed")
        res = (rec.get("result") or {})
        obs = res.get("observables") or {}
        result = OptimizationResult(
            research_job_id=job.research_job_id,
            state=status,
            selected_algorithm=obs.get("selected_algorithm"),
            candidate_solution=(obs.get("solution") or {}).get("selected_features"),
            objective_value=obs.get("objective_value"),
            constraints_satisfied=obs.get("constraints_satisfied"),
            optimality_gap=obs.get("optimality_gap"),
            convergence=obs.get("convergence"),
            backend=res.get("executing_backend"),
            provenance="simulated",
            evidence_hash=res.get("evidence_hash"),
            cost_usd=res.get("cost_usd", 0.0),
            note=res.get("provenance", ""),
        )
        self._write(idem, job, run_id, RunState(status) if status in RunState._value2member_map_ else RunState.FAILED, result)
        return result

    # -- public ------------------------------------------------------------
    def submit(self, job: OptimizationJob, max_s: float = 30.0) -> OptimizationResult:
        """Submit (idempotently) and wait for a terminal state; durably recorded."""
        idem = job.idempotency_key()
        existing = self._row(idem)
        if existing is not None and existing[3] in {s.value for s in RunState if s.terminal}:
            # Duplicate of an already-finished job → return the recorded result.
            if existing[4]:
                data = json.loads(existing[4])
                return OptimizationResult(**data)

        ok, errs = job.validate()
        if not ok:
            result = OptimizationResult(
                research_job_id=job.research_job_id,
                state=RunState.REJECTED.value,
                note="; ".join(errs),
            )
            self._write(idem, job, "", RunState.REJECTED, result)
            return result

        # Submit to the live ATLAS service; unreachable ⇒ BLOCKED (never fabricated).
        try:
            run_id = self.connector.submit_optimization(job.to_request())
        except AtlasError as e:
            result = OptimizationResult(
                research_job_id=job.research_job_id,
                state=RunState.BLOCKED.value,
                note=f"ATLAS service unreachable: {e}",
            )
            self._write(idem, job, "", RunState.BLOCKED, result)
            return result

        self._write(idem, job, run_id, RunState.RUNNING, None)
        rec = self.connector.wait_for(run_id, max_s=max_s)
        return self._finish_from_record(job, idem, run_id, rec)

    def get(self, research_job_id: str) -> Optional[dict]:
        cur = self._db.execute(
            "SELECT research_job_id, run_id, state, result_json, evidence_hash FROM jobs WHERE research_job_id=?",
            (research_job_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return {
            "research_job_id": row[0],
            "run_id": row[1],
            "state": row[2],
            "result": json.loads(row[3]) if row[3] else None,
            "evidence_hash": row[4],
        }

    def recover(self, max_s: float = 15.0) -> list[OptimizationResult]:
        """On restart: re-poll any non-terminal jobs against the service."""
        cur = self._db.execute(
            "SELECT idem, run_id, job_json FROM jobs WHERE state NOT IN (?,?,?,?,?)",
            tuple(s.value for s in RunState if s.terminal),
        )
        out: list[OptimizationResult] = []
        for idem, run_id, job_json in cur.fetchall():
            if not run_id:
                continue
            job = OptimizationJob(**json.loads(job_json))
            try:
                rec = self.connector.wait_for(run_id, max_s=max_s)
                out.append(self._finish_from_record(job, idem, run_id, rec))
            except AtlasError:
                continue
        return out

    def verify_evidence(self, research_job_id: str) -> bool:
        """Evidence integrity: a recorded result must carry a non-empty hash."""
        rec = self.get(research_job_id)
        return bool(rec and rec.get("evidence_hash"))

    def close(self) -> None:
        self._db.close()
