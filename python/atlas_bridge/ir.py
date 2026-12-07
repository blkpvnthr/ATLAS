"""Canonical ATLAS circuit IR parsing.

The canonical IR is exactly the JSON produced by the Rust ``atlas_quantum::Circuit``
serializer: ``{"n_qubits": N, "gates": [{"op": "...", ...}, ...]}``. Gate ops and
field names match the Rust ``Gate`` enum (serde ``tag = "op"``, snake_case):

    h/x/y/z/s/t {q}
    rx/ry/rz {q, theta}
    phase {q, lambda}
    cx {control, target}
    cz {q0, q1}
    rzz {q0, q1, theta}

``rzz`` is expanded here into ``cx; rz; cx`` so every framework adapter only needs
an unambiguous base gate set (this decomposition is exactly equal to e^{-i θ ZZ/2},
matching the Rust native kernel and verified in the Rust test-suite).
"""

from __future__ import annotations

from typing import Any


SINGLE_NOPARAM = {"h", "x", "y", "z", "s", "t"}
SINGLE_THETA = {"rx", "ry", "rz"}


def parse_circuit(circuit: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    """Return ``(n_qubits, gates)`` with rzz expanded to cx/rz/cx."""
    n = int(circuit["n_qubits"])
    gates: list[dict[str, Any]] = []
    for g in circuit["gates"]:
        op = g["op"]
        if op == "rzz":
            q0, q1, theta = int(g["q0"]), int(g["q1"]), float(g["theta"])
            gates.append({"op": "cx", "control": q0, "target": q1})
            gates.append({"op": "rz", "q": q1, "theta": theta})
            gates.append({"op": "cx", "control": q0, "target": q1})
        else:
            gates.append(g)
    return n, gates
