"""ATLAS quantum execution worker.

The Rust runtime invokes this as a subprocess, passing one JSON *execution
request* on stdin (or via ``--request <path>``) and reading one JSON *execution
response* on stdout. This is the standardized interoperability contract between
the Rust-native runtime and the Python quantum SDKs.

Request schema (contract v1)::

    {
      "contract_version": 1,
      "backend_id": "qiskit.aer" | "cirq.simulator" | "cirq.qsim"
                    | "pennylane.default_qubit" | "pennylane.lightning_qubit",
      "request": "statevector" | "expectation" | "sample" | "qaoa_gradient"
                 | "capabilities",
      "circuit": { "n_qubits": N, "gates": [...] },          # canonical IR
      "hamiltonian": { "n": N, "h": [...], "J": [[i,j,v]...], "offset": x },
      "parameters": { "gammas": [...], "betas": [...] },      # qaoa_gradient
      "diff_method": "parameter-shift" | "adjoint" | "finite-diff" | "backprop",
      "shots": 1024,                                          # sample
      "max_qubits": 24                                        # resource budget
    }

Every response carries ``ok``, ``provenance``, and (on failure) a structured
``error``. Nothing here fabricates state: all numbers come from real framework
execution.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any

import numpy as np

from . import adapters, common, ir

CONTRACT_VERSION = 1

_PENNYLANE_DEVICE = {
    "pennylane.default_qubit": "default.qubit",
    "pennylane.default_mixed": "default.mixed",
    "pennylane.lightning_qubit": "lightning.qubit",
}


_IMPORT_ERRORS: dict[str, str] = {}


def _framework_version(name: str) -> str:
    try:
        import importlib

        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "unknown"))
    except BaseException as e:  # noqa: BLE001  (capture SystemExit etc. too)
        _IMPORT_ERRORS[name] = f"{type(e).__name__}: {str(e)[:200]}"
        return "absent"


def _error(backend: str, code: str, message: str) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "backend_id": backend,
        "ok": False,
        "error": {"code": code, "message": message},
    }


def capabilities() -> dict[str, Any]:
    """Probe installed frameworks, devices, and supported backends."""
    frameworks = {
        "qiskit": _framework_version("qiskit"),
        "qiskit_aer": _framework_version("qiskit_aer"),
        "cirq": _framework_version("cirq"),
        "qsimcirq": _framework_version("qsimcirq"),
        "pennylane": _framework_version("pennylane"),
        "numpy": _framework_version("numpy"),
        "scipy": _framework_version("scipy"),
    }
    # Probe PennyLane devices individually (honest availability).
    devices: dict[str, Any] = {}
    try:
        import pennylane as qml

        for d in [
            "default.qubit",
            "default.mixed",
            "lightning.qubit",
            "lightning.gpu",
            "lightning.kokkos",
            "lightning.tensor",
        ]:
            try:
                qml.device(d, wires=1)
                devices[d] = {"available": True}
            except Exception as e:  # noqa: BLE001
                devices[d] = {"available": False, "reason": str(e).splitlines()[0][:120]}
    except Exception as e:  # noqa: BLE001
        devices["_pennylane_import"] = {"available": False, "reason": str(e)}

    backends = {
        "qiskit.aer": frameworks["qiskit_aer"] != "absent",
        "cirq.simulator": frameworks["cirq"] != "absent",
        "cirq.qsim": frameworks["qsimcirq"] != "absent",
        "pennylane.default_qubit": devices.get("default.qubit", {}).get("available", False),
        "pennylane.lightning_qubit": devices.get("lightning.qubit", {}).get("available", False),
    }
    return {
        "contract_version": CONTRACT_VERSION,
        "ok": True,
        "frameworks": frameworks,
        "pennylane_devices": devices,
        "operational_backends": backends,
        "pennylane_diff_methods": ["parameter-shift", "adjoint", "finite-diff", "backprop"],
        "request_kinds": ["statevector", "expectation", "sample", "qaoa_gradient", "capabilities"],
        "import_errors": dict(_IMPORT_ERRORS),
    }


def handle(req: dict[str, Any]) -> dict[str, Any]:
    backend = req.get("backend_id", "")
    kind = req.get("request", "")

    if kind == "capabilities":
        return capabilities()

    circuit = req.get("circuit")
    if circuit is None and kind != "qaoa_gradient":
        return _error(backend, "bad_request", "missing 'circuit'")

    ham = req.get("hamiltonian")
    max_qubits = req.get("max_qubits")

    try:
        # --- qaoa_gradient is PennyLane-only and needs no explicit circuit ---
        if kind == "qaoa_gradient":
            if not backend.startswith("pennylane."):
                return _error(backend, "unsupported", "qaoa_gradient requires a pennylane backend")
            device = _PENNYLANE_DEVICE.get(backend)
            if device is None:
                return _error(backend, "unsupported", f"unknown pennylane backend {backend!r}")
            n = int(ham["n"])
            if max_qubits is not None and n > int(max_qubits):
                return _error(backend, "resource_limit", f"{n} qubits exceeds budget {max_qubits}")
            params = req.get("parameters", {})
            gammas = [float(x) for x in params.get("gammas", [])]
            betas = [float(x) for x in params.get("betas", [])]
            diff_method = req.get("diff_method", "parameter-shift")
            value, grad = adapters.pennylane_qaoa_gradient(
                n, ham, gammas, betas, device, diff_method
            )
            return {
                "contract_version": CONTRACT_VERSION,
                "backend_id": backend,
                "framework": "pennylane",
                "framework_version": _framework_version("pennylane"),
                "ok": True,
                "expectation": value,
                "gradient": grad,
                "provenance": {
                    "simulated": True,
                    "physical": False,
                    "representation": "statevector",
                    "precision": "complex128",
                    "exact": diff_method != "finite-diff",
                    "device": device,
                    "diff_method": diff_method,
                },
            }

        n, gates = ir.parse_circuit(circuit)
        if max_qubits is not None and n > int(max_qubits):
            return _error(backend, "resource_limit", f"{n} qubits exceeds budget {max_qubits}")

        framework = backend.split(".")[0]
        device_label = backend
        representation = "statevector"
        exact = True
        sv: np.ndarray | None = None
        probabilities: list[float] | None = None
        expectation: float | None = None
        samples: dict[str, int] | None = None

        if backend == "qiskit.aer":
            if kind == "sample":
                shots = int(req.get("shots", 1024))
                samples = adapters.qiskit_sample(n, gates, shots)
                exact = False
            else:
                sv = adapters.qiskit_statevector(n, gates)
        elif backend in ("cirq.simulator", "cirq.qsim"):
            use_qsim = backend == "cirq.qsim"
            sv = adapters.cirq_statevector(n, gates, use_qsim)
            if use_qsim:
                # qsim accumulates in single precision internally.
                exact = False
                representation = "statevector(single-precision)"
        elif backend in _PENNYLANE_DEVICE:
            device = _PENNYLANE_DEVICE[backend]
            sv = adapters.pennylane_statevector(n, gates, device)
            device_label = device
        else:
            return _error(backend, "unsupported", f"unknown backend {backend!r}")

        if sv is not None:
            probabilities = (np.abs(sv) ** 2).astype(float).tolist()
            if ham is not None and kind in ("expectation", "statevector"):
                expectation = common.diagonal_expectation(np.asarray(probabilities), ham, n)

        resp: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "backend_id": backend,
            "framework": framework,
            "framework_version": _framework_version(
                "qiskit" if framework == "qiskit" else framework
            ),
            "ok": True,
            "provenance": {
                "simulated": True,
                "physical": False,
                "representation": representation,
                "precision": "complex128",
                "exact": exact,
                "device": device_label,
            },
        }
        if sv is not None and kind == "statevector":
            resp["statevector"] = common.statevector_payload(sv)
        if probabilities is not None:
            resp["probabilities"] = probabilities
        if expectation is not None:
            resp["expectation"] = expectation
        if samples is not None:
            resp["samples"] = samples
        return resp

    except Exception as e:  # noqa: BLE001
        return _error(
            backend,
            "execution_error",
            f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}",
        )


def _serve() -> int:
    """Persistent worker loop (M5.1.1).

    Reads newline-delimited JSON requests from stdin and writes one
    newline-delimited JSON response per request to stdout, keeping framework
    imports warm across requests (they stay cached in ``sys.modules``). A
    ``{"request": "shutdown"}`` message or EOF exits gracefully.
    """
    # Announce readiness so the Rust runtime can detect a healthy start.
    sys.stdout.write(json.dumps({"ready": True, "contract_version": CONTRACT_VERSION}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:  # noqa: PERF203
            sys.stdout.write(json.dumps(_error("", "bad_json", str(e))) + "\n")
            sys.stdout.flush()
            continue
        if req.get("request") == "shutdown":
            sys.stdout.write(json.dumps({"ok": True, "shutdown": True}) + "\n")
            sys.stdout.flush()
            return 0
        resp = handle(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ATLAS quantum execution worker")
    parser.add_argument("--request", help="path to a JSON request file (default: stdin)")
    parser.add_argument("--serve", action="store_true", help="run the persistent worker loop")
    args = parser.parse_args(argv)

    if args.serve:
        return _serve()

    if args.request:
        with open(args.request, "r", encoding="utf-8") as fh:
            req = json.load(fh)
    else:
        req = json.load(sys.stdin)

    resp = handle(req)
    json.dump(resp, sys.stdout)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return 0 if resp.get("ok", False) else 2


if __name__ == "__main__":
    raise SystemExit(main())
