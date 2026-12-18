"""Component 5: SPH Simulation Adapter."""

from impacttrace.sph.interface import SPHAdapter, WorkerExecutionContext
from impacttrace.sph.swift_adapter import SwiftPlanetaryAdapter, swift_adapter

__all__ = [
    "SPHAdapter",
    "SwiftPlanetaryAdapter",
    "WorkerExecutionContext",
    "swift_adapter",
]
