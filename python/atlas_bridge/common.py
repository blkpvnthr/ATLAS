"""Shared utilities: endianness normalization, fidelity, and diagonal energies.

ATLAS canonical convention is **little-endian**: basis index ``i`` has qubit ``q``
bit equal to ``(i >> q) & 1``. Qiskit is little-endian (no reindex). Cirq and
PennyLane place wire/qubit 0 as the *most significant* bit (big-endian), so their
statevectors are reindexed by reversing the n-bit index.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def reverse_bits(index: int, n: int) -> int:
    """Reverse the low ``n`` bits of ``index``."""
    out = 0
    for _ in range(n):
        out = (out << 1) | (index & 1)
        index >>= 1
    return out


def big_endian_to_canonical(vec: np.ndarray, n: int) -> np.ndarray:
    """Reorder a big-endian (wire 0 = MSB) statevector to ATLAS little-endian."""
    perm = np.array([reverse_bits(i, n) for i in range(1 << n)], dtype=np.int64)
    out = np.empty_like(vec)
    out[np.arange(1 << n)] = vec[perm]
    return out


def fidelity(a: np.ndarray, b: np.ndarray) -> float:
    """State fidelity ``|<a|b>|^2`` (global-phase invariant)."""
    overlap = np.vdot(a, b)
    return float(np.abs(overlap) ** 2)


def ising_energy_index(ham: dict[str, Any], index: int, n: int) -> float:
    """Diagonal Ising energy of basis state ``index`` (spin s_q = 1 - 2*bit_q)."""
    e = float(ham.get("offset", 0.0))
    h = ham["h"]
    for q in range(n):
        s = -1.0 if (index >> q) & 1 else 1.0
        e += float(h[q]) * s
    for i, j, jij in ham["J"]:
        si = -1.0 if (index >> i) & 1 else 1.0
        sj = -1.0 if (index >> j) & 1 else 1.0
        e += float(jij) * si * sj
    return e


def diagonal_expectation(probabilities: np.ndarray, ham: dict[str, Any], n: int) -> float:
    """Expectation of a diagonal Ising Hamiltonian from basis probabilities."""
    energies = np.array([ising_energy_index(ham, i, n) for i in range(1 << n)])
    return float(np.dot(probabilities, energies))


def statevector_payload(vec: np.ndarray) -> dict[str, list[float]]:
    """Serialize a complex statevector as parallel real/imag arrays."""
    return {"real": vec.real.astype(float).tolist(), "imag": vec.imag.astype(float).tolist()}
