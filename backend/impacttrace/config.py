"""Central configuration for ImpactTrace backend, standalone asset paths, and storage."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_project_root() -> Path:
    # backend/impacttrace/config.py -> backend -> ImpactTrace
    """Resolve the ImpactTrace repository root directory from this module's path.

    Returns:
        Path to the top-level ImpactTrace project directory.
    """
    return Path(__file__).resolve().parents[2]


def _default_workspace_root() -> Path:
    """Resolve the parent directory containing the ImpactTrace project folder.

    Returns:
        Parent directory path used only as a legacy fallback when bundled assets are absent.
    """
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    project_root: Path = field(default_factory=_default_project_root)
    workspace_root: Path = field(default_factory=_default_workspace_root)
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "IMPACTTRACE_DATA_DIR",
                str(_default_project_root() / "data"),
            )
        )
    )
    db_url: str = field(
        default_factory=lambda: os.environ.get(
            "IMPACTTRACE_DB_URL",
            f"sqlite:///{(_default_project_root() / 'data' / 'impacttrace.db').as_posix()}",
        )
    )
    max_concurrent_jobs: int = 2
    default_sph_max_particles_cpu: int = 100_000
    swift_executable: str | None = field(
        default_factory=lambda: os.environ.get("IMPACTTRACE_SWIFT_BIN")
    )

    # --- Standalone in-repository packaged paths ---
    @property
    def backend_dir(self) -> Path:
        """Return the absolute path to the Python backend directory (`ImpactTrace/backend`)."""
        return self.project_root / "backend"

    @property
    def vendor_dir(self) -> Path:
        """Return the directory containing vendored scientific Python modules (`WoMa`, `SEAGen`)."""
        return self.backend_dir / "vendor"

    @property
    def package_data_dir(self) -> Path:
        """Return the packaged scientific data root (`backend/impacttrace/data`)."""
        return self.backend_dir / "impacttrace" / "data"

    @property
    def eos_data_dir(self) -> Path:
        """Return the Equation of State table directory, honoring `IMPACTTRACE_EOS_DIR` if set."""
        override = os.environ.get("IMPACTTRACE_EOS_DIR")
        return Path(override) if override else (self.package_data_dir / "eos")

    @property
    def model_artifacts_dir(self) -> Path:
        """Return the bundled ML datasets and checkpoint directory, honoring `IMPACTTRACE_MODELS_DIR` if set."""
        override = os.environ.get("IMPACTTRACE_MODELS_DIR")
        return Path(override) if override else (self.package_data_dir / "model_artifacts")

    # --- Runtime writable directories ---
    @property
    def artifact_dir(self) -> Path:
        """Return the writable directory for generated run artifacts under `data_dir`."""
        return self.data_dir / "artifacts"

    @property
    def model_cache_dir(self) -> Path:
        """Return the writable cache directory for serialized CPU-trained ML models."""
        return self.data_dir / "model_cache"

    @property
    def job_scratch_dir(self) -> Path:
        """Return the writable scratch directory where per-job HDF5 snapshots and logs are written."""
        return self.data_dir / "jobs"

    # --- Standalone-first scientific asset resolvers ---
    def dou_dataset_path(self, filename: str) -> Path:
        """Locate a bundled PlanetCollisionDataset CSV file by filename.

        Args:
            filename: CSV filename such as `datasetL.csv`, `datasetC.csv`, or `datasetS.csv`.

        Returns:
            Path to the bundled dataset CSV inside `model_artifacts/dou/`.
        """
        bundled = self.model_artifacts_dir / "dou" / filename
        if bundled.exists():
            return bundled
        return self.workspace_root / "PlanetCollisionDataset" / "dataset" / filename

    @property
    def shard_table_path(self) -> Path:
        """Return the path to the bundled SHARD 6D water-bearing SPH lookup table (`SPH.table`)."""
        bundled = self.model_artifacts_dir / "shard" / "SPH.table"
        if bundled.exists():
            return bundled
        return self.workspace_root / "shard" / "SPH.table"

    @property
    def winter_checkpoint_path(self) -> Path:
        """Return the path to the bundled Winter et al. (2023) ResNet checkpoint (`.pt`)."""
        bundled = self.model_artifacts_dir / "winter_resnet" / "model_ema_res_pre-trained.pt"
        if bundled.exists():
            return bundled
        return self.workspace_root / "csv" / "misc" / "model_ema_res_pre-trained.pt"

    @property
    def dou_repo_dir(self) -> Path:
        """Return the directory holding PlanetCollisionDataset CSV files."""
        bundled = self.model_artifacts_dir / "dou"
        return bundled if bundled.exists() else (self.workspace_root / "PlanetCollisionDataset")

    @property
    def woma_repo_dir(self) -> Path:
        """Return the importable root directory for vendored WoMa modules."""
        bundled = self.vendor_dir / "woma"
        return self.vendor_dir if bundled.exists() else (self.workspace_root / "WoMa")

    @property
    def seagen_repo_dir(self) -> Path:
        """Return the importable root directory for vendored SEAGen modules."""
        bundled = self.vendor_dir / "seagen"
        return self.vendor_dir if bundled.exists() else (self.workspace_root / "seagen")

    @property
    def shard_repo_dir(self) -> Path:
        """Return the directory containing the bundled SHARD `SPH.table` artifact."""
        bundled = self.model_artifacts_dir / "shard"
        return bundled if bundled.exists() else (self.workspace_root / "shard")

    @property
    def swift_repo_dir(self) -> Path:
        """Return the optional external SWIFT checkout directory, if configured."""
        return self.workspace_root / "SWIFT"

    @property
    def csv_repo_dir(self) -> Path:
        """Return the directory containing the bundled Winter ResNet model artifact."""
        bundled = self.model_artifacts_dir / "winter_resnet"
        return bundled if bundled.exists() else (self.workspace_root / "csv")

    def ensure_directories(self) -> None:
        """Ensure directories.
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
        self.job_scratch_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
