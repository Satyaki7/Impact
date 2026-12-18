"""Component 5: Location-neutral SPH Simulation Adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from impacttrace.schemas.collision import CollisionConfiguration
from impacttrace.schemas.simulation import OutputManifest, RunBundle, SPHRunRequest


@dataclass
class WorkerExecutionContext:
    """Location-neutral execution context (local CPU worker or future remote/HPC worker)."""

    worker_id: str
    scratch_dir: Path
    max_threads: int = 4
    swift_executable: str | None = None
    on_log: Callable[[str], None] | None = None
    is_cancelled: Callable[[], bool] | None = None


class SPHAdapter(ABC):
    """Abstract interface for external SPH solvers (SWIFT, OpenSPH, etc.)."""

    solver_id: str
    solver_version: str

    @abstractmethod
    def prepare(
        self,
        config: CollisionConfiguration,
        request: SPHRunRequest,
        scratch_dir: Path,
    ) -> RunBundle:
        """Generate code-specific initial conditions, solver config, and validate IC invariants."""

    @abstractmethod
    def launch(
        self,
        bundle: RunBundle,
        request: SPHRunRequest,
        ctx: WorkerExecutionContext,
    ) -> OutputManifest:
        """Invoke the external solver (or handle prepare-only / import modes) without fabricating outputs."""

    @abstractmethod
    def inspect_outputs(self, bundle: RunBundle, scratch_dir: Path) -> OutputManifest:
        """Scan solver output directory and build a checksummed OutputManifest."""
