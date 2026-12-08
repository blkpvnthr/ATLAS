"""ATLAS optimization connector (client side).

A dependency-free (stdlib-only) Python client for the versioned, transport-
independent ATLAS optimization contract. Intended to be consumed by C-Engine
(or any other application) as a **separate process** over authenticated local
HTTP — ATLAS is never embedded in the caller's address space, and no brokerage
credentials ever flow through this client.

See :class:`AtlasConnector`.
"""

from .connector import AtlasConnector, AtlasError, feature_selection_request
from .jobs import JobRegistry, OptimizationJob, OptimizationResult, RunState

__all__ = [
    "AtlasConnector",
    "AtlasError",
    "feature_selection_request",
    "JobRegistry",
    "OptimizationJob",
    "OptimizationResult",
    "RunState",
]
