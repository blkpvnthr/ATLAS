"""Transport-independent ATLAS optimization connector (C-Engine Phase E, §17).

Speaks the ATLAS `/api/v1` HTTP contract to a *separately running* `atlas-serve`
process. Supports capability discovery, optimization-job submission, status
polling, cancellation, result + evidence retrieval, and resource telemetry.

Design constraints honored:
- **Process isolation**: pure HTTP to a loopback/authorized endpoint; ATLAS runs
  as its own process. Never imported into C-Engine's brokerage execution path.
- **Zero-cost**: refuses to submit any request carrying a nonzero external spend.
- **No credentials**: a bearer token is accepted but no brokerage secrets are
  handled here.
- **Stdlib only**: no third-party dependencies.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable


class AtlasError(RuntimeError):
    """An error from the ATLAS service or the connector."""


class AtlasConnector:
    """A client for a running `atlas-serve` instance."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8099",
        token: str = "dev",
        timeout: float = 30.0,
    ) -> None:
        self.base = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    # -- low-level ---------------------------------------------------------
    def _request(self, method: str, path: str, body: dict | None = None) -> Any:
        url = f"{self.base}/api/v1{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("authorization", f"Bearer {self.token}")
        if data is not None:
            req.add_header("content-type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:  # pragma: no cover - network path
            detail = e.read().decode(errors="replace")
            raise AtlasError(f"{method} {path} -> HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:  # pragma: no cover - network path
            raise AtlasError(f"{method} {path} -> {e.reason} (is atlas-serve running?)") from e

    # -- discovery ---------------------------------------------------------
    def health(self) -> dict:
        """Engine health + zero-cost attestation."""
        return self._request("GET", "/health")

    def capabilities(self) -> dict:
        """Optimization-workload capabilities."""
        return self._request("GET", "/optimize/capabilities")

    def telemetry(self) -> dict:
        """Queue/worker telemetry."""
        return self._request("GET", "/telemetry")

    # -- optimization lifecycle -------------------------------------------
    def submit_optimization(self, request: dict) -> str:
        """Submit an optimization request; returns the run id.

        Refuses nonzero external-spend requests locally (defense in depth; the
        service also rejects them).
        """
        spend = request.get("budgets", {}).get("external_spend_usd", 0.0)
        if spend not in (0, 0.0):
            raise AtlasError("zero-cost policy: external_spend_usd must be 0.0")
        resp = self._request("POST", "/optimize", request)
        return resp["run_id"]

    def get_run(self, run_id: str) -> dict:
        """Fetch a run record."""
        return self._request("GET", f"/runs/{run_id}")

    def cancel(self, run_id: str) -> dict:
        """Request cancellation of a run."""
        return self._request("POST", f"/runs/{run_id}/cancel", {})

    def wait_for(
        self,
        run_id: str,
        poll_s: float = 0.05,
        max_s: float = 30.0,
        on_status: Callable[[str], None] | None = None,
    ) -> dict:
        """Poll until the run reaches a terminal state; returns the record."""
        terminal = {"completed", "failed", "cancelled", "rejected"}
        deadline = time.monotonic() + max_s
        last = None
        while time.monotonic() < deadline:
            rec = self.get_run(run_id)
            status = rec.get("status")
            if status != last and on_status:
                on_status(status)
            last = status
            if status in terminal:
                return rec
            time.sleep(poll_s)
        raise AtlasError(f"run {run_id} did not finish within {max_s}s")

    def optimize(self, request: dict, max_s: float = 30.0) -> dict:
        """Submit and wait; returns the terminal run record."""
        return self.wait_for(self.submit_optimization(request), max_s=max_s)


def feature_selection_request(
    relevance: list[float],
    *,
    redundancy: list[list[float]] | None = None,
    cost: list[float] | None = None,
    lambda_redundancy: float = 0.0,
    lambda_cost: float = 0.0,
    cardinality: int | None = None,
    lambda_cardinality: float = 0.0,
    mandatory: list[int] | None = None,
    excluded: list[int] | None = None,
    permitted_algorithms: list[str] | None = None,
    experiment_id: str | None = None,
    dataset_fingerprint: str | None = None,
) -> dict:
    """Build a feature-selection OptimizationRequest.

    The caller (e.g. C-Engine) computes ``relevance``/``redundancy``/``cost``
    from *authorized training observations only*; ATLAS never sees raw data.
    """
    objective: dict[str, Any] = {"type": "feature_selection", "relevance": relevance}
    if redundancy is not None:
        objective["redundancy"] = redundancy
    if cost is not None:
        objective["cost"] = cost
    objective["lambda_redundancy"] = lambda_redundancy
    objective["lambda_cost"] = lambda_cost
    if cardinality is not None:
        objective["cardinality"] = cardinality
        objective["lambda_cardinality"] = lambda_cardinality or 100.0
    if mandatory:
        objective["mandatory"] = mandatory
    if excluded:
        objective["excluded"] = excluded
    req: dict[str, Any] = {
        "workload": "feature_selection",
        "objective": objective,
        "budgets": {"external_spend_usd": 0.0},
    }
    if permitted_algorithms:
        req["permitted_algorithms"] = permitted_algorithms
    if experiment_id:
        req["experiment_id"] = experiment_id
    if dataset_fingerprint:
        req["dataset_fingerprint"] = dataset_fingerprint
    return req
