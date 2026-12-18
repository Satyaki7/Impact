"""Health check, startup hardware/GPU probe, and EOS catalog endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from impacttrace.hardware import HardwareCapabilities, get_hardware_capabilities
from impacttrace.prediction.engine import prediction_engine
from impacttrace.profiles.eos_registry import list_eos

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, Any]:
    """Return service health, registered models, and active CPU/CUDA compute backend.

    Returns:
        JSON dictionary with service status, model/dataset counts, and detected GPU/CPU mode.
    """
    hw = get_hardware_capabilities()
    return {
        "status": "ok",
        "service": "ImpactTrace Scientific Backend",
        "version": "0.1.0",
        "components": 12,
        "models_registered": len(prediction_engine.list_models()),
        "datasets_registered": len(prediction_engine.list_datasets()),
        "compute_backend": hw.compute_backend,
        "gpu_detected": hw.gpu_detected,
        "gpu_name": hw.gpu_name,
        "cuda_available": hw.cuda_available,
        "vram_total_gb": hw.vram_total_gb,
        "max_recommended_particles": hw.max_recommended_particles,
    }


@router.get("/system/hardware", response_model=HardwareCapabilities)
def get_system_hardware() -> HardwareCapabilities:
    """Return full startup hardware capabilities (CPU, RAM, disk, NVIDIA GPU/VRAM, particle budgets).

    Returns:
        `HardwareCapabilities` model describing the active backend and safe tier limits.
    """
    return get_hardware_capabilities()


@router.get("/eos")
def get_eos_catalog() -> list[dict[str, Any]]:
    """Return all registered planetary Equations of State (Tillotson, M-ANEOS, AQUA).

    Returns:
        List of EOS metadata dictionaries with material IDs and citations.
    """
    return list_eos()
