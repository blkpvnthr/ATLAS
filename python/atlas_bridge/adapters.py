"""Operational framework adapters.

Each adapter builds a native framework circuit from the canonical IR, executes
it, and returns results in ATLAS canonical (little-endian) ordering. Supported
request kinds: ``statevector``, ``expectation``, ``sample``. The PennyLane adapter
additionally supports ``qaoa_gradient`` (objective + gradient via a selectable
differentiation method).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import common, ir


# --------------------------------------------------------------------------- #
# Qiskit (qiskit.aer)
# --------------------------------------------------------------------------- #
def _build_qiskit(n: int, gates: list[dict[str, Any]]):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    for g in gates:
        op = g["op"]
        if op == "h":
            qc.h(g["q"])
        elif op == "x":
            qc.x(g["q"])
        elif op == "y":
            qc.y(g["q"])
        elif op == "z":
            qc.z(g["q"])
        elif op == "s":
            qc.s(g["q"])
        elif op == "t":
            qc.t(g["q"])
        elif op == "rx":
            qc.rx(g["theta"], g["q"])
        elif op == "ry":
            qc.ry(g["theta"], g["q"])
        elif op == "rz":
            qc.rz(g["theta"], g["q"])
        elif op == "phase":
            qc.p(g["lambda"], g["q"])
        elif op == "cx":
            qc.cx(g["control"], g["target"])
        elif op == "cz":
            qc.cz(g["q0"], g["q1"])
        elif op == "cp":
            qc.cp(g["lambda"], g["control"], g["target"])
        else:
            raise ValueError(f"qiskit adapter: unsupported op {op!r}")
    return qc


def qiskit_statevector(n: int, gates: list[dict[str, Any]]) -> np.ndarray:
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    qc = _build_qiskit(n, gates)
    qc.save_statevector()  # provided by qiskit_aer
    sim = AerSimulator(method="statevector")
    result = sim.run(transpile(qc, sim)).result()
    sv = result.get_statevector()
    # Qiskit statevector is little-endian — matches ATLAS canonical ordering.
    return np.asarray(sv, dtype=complex)


def qiskit_sample(n: int, gates: list[dict[str, Any]], shots: int) -> dict[str, int]:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator

    base = _build_qiskit(n, gates)
    qc = QuantumCircuit(n, n)
    qc.compose(base, inplace=True)
    qc.measure(range(n), range(n))
    sim = AerSimulator()
    result = sim.run(transpile(qc, sim), shots=shots).result()
    counts = result.get_counts()
    # Qiskit bitstrings are big-endian text (qubit n-1 .. 0); convert to int index.
    out: dict[str, int] = {}
    for bitstr, c in counts.items():
        clean = bitstr.replace(" ", "")
        index = int(clean, 2)  # qubit 0 is the rightmost char -> LSB -> canonical
        out[str(index)] = out.get(str(index), 0) + int(c)
    return out


# --------------------------------------------------------------------------- #
# Cirq (cirq.simulator, cirq.qsim)
# --------------------------------------------------------------------------- #
def _build_cirq(n: int, gates: list[dict[str, Any]]):
    import cirq

    qubits = [cirq.LineQubit(i) for i in range(n)]
    circuit = cirq.Circuit()
    for g in gates:
        op = g["op"]
        if op == "h":
            circuit.append(cirq.H(qubits[g["q"]]))
        elif op == "x":
            circuit.append(cirq.X(qubits[g["q"]]))
        elif op == "y":
            circuit.append(cirq.Y(qubits[g["q"]]))
        elif op == "z":
            circuit.append(cirq.Z(qubits[g["q"]]))
        elif op == "s":
            circuit.append(cirq.S(qubits[g["q"]]))
        elif op == "t":
            circuit.append(cirq.T(qubits[g["q"]]))
        elif op == "rx":
            circuit.append(cirq.rx(g["theta"]).on(qubits[g["q"]]))
        elif op == "ry":
            circuit.append(cirq.ry(g["theta"]).on(qubits[g["q"]]))
        elif op == "rz":
            circuit.append(cirq.rz(g["theta"]).on(qubits[g["q"]]))
        elif op == "phase":
            # diag(1, e^{i λ}) with no extra global phase.
            lam = g["lambda"]
            circuit.append(cirq.ZPowGate(exponent=lam / math.pi, global_shift=0.0).on(qubits[g["q"]]))
        elif op == "cx":
            circuit.append(cirq.CNOT(qubits[g["control"]], qubits[g["target"]]))
        elif op == "cz":
            circuit.append(cirq.CZ(qubits[g["q0"]], qubits[g["q1"]]))
        elif op == "cp":
            # Controlled phase diag(1,1,1,e^{iλ}) = CZPowGate(exponent=λ/π).
            circuit.append(
                cirq.CZPowGate(exponent=g["lambda"] / math.pi, global_shift=0.0).on(
                    qubits[g["control"]], qubits[g["target"]]
                )
            )
        else:
            raise ValueError(f"cirq adapter: unsupported op {op!r}")
    return circuit, qubits


def cirq_statevector(n: int, gates: list[dict[str, Any]], use_qsim: bool) -> np.ndarray:
    import cirq

    circuit, qubits = _build_cirq(n, gates)
    if use_qsim:
        import qsimcirq

        sim = qsimcirq.QSimSimulator()
    else:
        sim = cirq.Simulator(dtype=np.complex128)
    result = sim.simulate(circuit, qubit_order=qubits)
    vec = np.asarray(result.final_state_vector, dtype=complex)
    # Cirq places qubit_order[0] as MSB (big-endian) -> reindex to canonical.
    return common.big_endian_to_canonical(vec, n)


# --------------------------------------------------------------------------- #
# PennyLane (pennylane.default_qubit, pennylane.lightning_qubit, ...)
# --------------------------------------------------------------------------- #
def _apply_pennylane_gates(gates: list[dict[str, Any]]):
    import pennylane as qml

    for g in gates:
        op = g["op"]
        if op == "h":
            qml.Hadamard(wires=g["q"])
        elif op == "x":
            qml.PauliX(wires=g["q"])
        elif op == "y":
            qml.PauliY(wires=g["q"])
        elif op == "z":
            qml.PauliZ(wires=g["q"])
        elif op == "s":
            qml.S(wires=g["q"])
        elif op == "t":
            qml.T(wires=g["q"])
        elif op == "rx":
            qml.RX(g["theta"], wires=g["q"])
        elif op == "ry":
            qml.RY(g["theta"], wires=g["q"])
        elif op == "rz":
            qml.RZ(g["theta"], wires=g["q"])
        elif op == "phase":
            qml.PhaseShift(g["lambda"], wires=g["q"])
        elif op == "cx":
            qml.CNOT(wires=[g["control"], g["target"]])
        elif op == "cz":
            qml.CZ(wires=[g["q0"], g["q1"]])
        elif op == "cp":
            qml.ControlledPhaseShift(g["lambda"], wires=[g["control"], g["target"]])
        else:
            raise ValueError(f"pennylane adapter: unsupported op {op!r}")


def pennylane_statevector(n: int, gates: list[dict[str, Any]], device: str) -> np.ndarray:
    import pennylane as qml

    dev = qml.device(device, wires=n)

    @qml.qnode(dev)
    def circuit():
        _apply_pennylane_gates(gates)
        return qml.state()

    vec = np.asarray(circuit(), dtype=complex)
    # PennyLane wire 0 is MSB (big-endian) -> reindex to canonical.
    return common.big_endian_to_canonical(vec, n)


def _pennylane_hamiltonian(ham: dict[str, Any], n: int):
    import pennylane as qml

    coeffs: list[float] = []
    ops = []
    offset = float(ham.get("offset", 0.0))
    if offset != 0.0:
        coeffs.append(offset)
        ops.append(qml.Identity(0))
    for q in range(n):
        hq = float(ham["h"][q])
        if hq != 0.0:
            coeffs.append(hq)
            ops.append(qml.PauliZ(q))
    for i, j, jij in ham["J"]:
        if float(jij) != 0.0:
            coeffs.append(float(jij))
            ops.append(qml.PauliZ(int(i)) @ qml.PauliZ(int(j)))
    if not coeffs:
        coeffs.append(0.0)
        ops.append(qml.Identity(0))
    return qml.Hamiltonian(coeffs, ops)


def pennylane_qaoa_gradient(
    n: int,
    ham: dict[str, Any],
    gammas: list[float],
    betas: list[float],
    device: str,
    diff_method: str,
) -> tuple[float, list[float]]:
    """Return ``(objective, gradient)`` of ⟨H_C⟩ w.r.t. [γ..., β...].

    The QAOA ansatz is reconstructed from the Ising Hamiltonian so PennyLane's
    autodiff can flow through the variational angles — this is genuine operational
    differentiation, directly comparable to the Rust parameter-shift reference.
    """
    import pennylane as qml
    from pennylane import numpy as pnp

    depth = len(gammas)
    hamiltonian = _pennylane_hamiltonian(ham, n)
    dev = qml.device(device, wires=n)

    @qml.qnode(dev, diff_method=diff_method)
    def cost(params):
        for q in range(n):
            qml.Hadamard(wires=q)
        for layer in range(depth):
            g = params[layer]
            for q in range(n):
                hq = float(ham["h"][q])
                if hq != 0.0:
                    qml.RZ(2.0 * g * hq, wires=q)
            for i, j, jij in ham["J"]:
                if float(jij) != 0.0:
                    qml.CNOT(wires=[int(i), int(j)])
                    qml.RZ(2.0 * g * float(jij), wires=int(j))
                    qml.CNOT(wires=[int(i), int(j)])
            b = params[depth + layer]
            for q in range(n):
                qml.RX(2.0 * b, wires=q)
        return qml.expval(hamiltonian)

    params = pnp.array(list(gammas) + list(betas), requires_grad=True)
    value = float(cost(params))
    grad = qml.grad(cost)(params)
    return value, [float(x) for x in np.asarray(grad).ravel()]
