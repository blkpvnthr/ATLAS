"""ATLAS multi-framework quantum execution bridge.

This package provides *operational* execution adapters that the Rust ATLAS
runtime invokes over a standardized JSON interoperability contract (see
``worker.py``). Each adapter translates the canonical ATLAS circuit IR into a
specific framework (Qiskit, Cirq, PennyLane), executes it, and returns results
normalized to ATLAS conventions (little-endian basis ordering, global-phase
invariant comparisons).

The Rust native statevector simulator remains the independent reference; these
adapters are genuine alternative operational backends, not mocks.
"""

CONTRACT_VERSION = 1

__all__ = ["CONTRACT_VERSION"]
