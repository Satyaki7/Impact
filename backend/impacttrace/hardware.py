"""Startup hardware detection and automatic CPU/CUDA compute backend selection.

This module inspects the host machine once at application startup (FastAPI lifespan
or CLI initialization) to detect:
- CPU logical/physical core counts and available system RAM (via `psutil`).
- Available disk space for HDF5 simulation snapshots.
- NVIDIA GPU presence, model name, total/free VRAM, and CUDA runtime availability
  via `numba.cuda`, `cupy`, and `nvidia-smi`.

When a CUDA-capable GPU is available, ImpactTrace automatically switches its default
SPH execution backend from `cpu` (multi-core Numba Solver v2) to `cuda` (GPU-accelerated
Planetary SPH) and calculates safe VRAM/RAM particle ceilings (scaling up to 1,000,000
particles on RTX 3050 8 GB / higher GPUs).
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Any, Literal

from pydantic import BaseModel, Field

from impacttrace.config import settings
from impacttrace.logging_config import get_logger, log_event

logger = get_logger("hardware")

# Exact per-particle device VRAM budget (bytes):
# pos(24) + vel(24) + acc(24) + vel_half(24) + mass/rho/h/omega/P/u/u_half/cs/T/phi(80)
# + mat_id/body_id/cell_hash/next_p(16) + multipole/scratch(48) = ~240 bytes/particle.
BYTES_PER_PARTICLE_VRAM: float = 240.0
BYTES_PER_PARTICLE_HOST_RAM: float = 220.0
MAX_CUDA_PARTICLES_CAP: int = 1_000_000


class HardwareCapabilities(BaseModel):
    """Snapshot of detected host CPU, RAM, disk, and NVIDIA CUDA GPU capabilities."""

    compute_backend: Literal["cuda", "cpu"] = "cpu"
    cpu_model: str = "Unknown CPU"
    cpu_logical_threads: int = 4
    cpu_physical_cores: int = 2
    configured_cpu_threads: int = 4
    cpu_freq_mhz: float = 0.0
    total_ram_gb: float = 8.0
    available_ram_gb: float = 4.0
    free_disk_gb: float = 20.0
    gpu_detected: bool = False
    gpu_name: str | None = None
    cuda_available: bool = False
    cuda_provider: Literal["numba_cuda", "cupy", "torch_cuda", "none"] = "none"
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    compute_capability: str | None = None
    max_particles_by_vram: int = 0
    max_particles_by_ram: int = 100_000
    max_recommended_particles: int = 100_000
    tier_particle_budgets: dict[str, int] = Field(default_factory=dict)
    startup_summary: str = ""
    notes: list[str] = Field(default_factory=list)


_CACHED_HW: HardwareCapabilities | None = None


def _query_nvidia_smi() -> dict[str, Any] | None:
    """Query `nvidia-smi` for GPU name, total/free VRAM (GB), and compute capability.

    Returns:
        Dictionary with GPU metadata if an NVIDIA GPU is present, else `None`.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 4:
            return None
        return {
            "gpu_name": parts[0],
            "vram_total_gb": round(float(parts[1]) / 1024.0, 2),
            "vram_free_gb": round(float(parts[2]) / 1024.0, 2),
            "compute_capability": parts[3],
        }
    except Exception:
        return None


def _bootstrap_windows_cuda_dlls() -> None:
    """Register standard Windows CUDA Toolkit & pip-installed NVIDIA DLL folders before probing CUDA.

    On Windows, Python 3.8+ does not search PATH for DLLs unless explicitly added via
    `os.add_dll_directory`. Many RTX 3050 laptops have NVIDIA drivers + `CUDA_PATH` or
    pip `nvidia-cuda-*` / `torch/lib` wheels installed, which `numba.cuda` misses without this.
    """
    if os.name != "nt":
        return
    candidates: list[str] = []
    cuda_path = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if cuda_path:
        candidates.append(os.path.join(cuda_path, "bin"))
        candidates.append(os.path.join(cuda_path, "nvvm", "bin"))

    # Scan standard NVIDIA CUDA Toolkit install directories
    toolkit_root = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if os.path.isdir(toolkit_root):
        try:
            for ver in sorted(os.listdir(toolkit_root), reverse=True):
                candidates.append(os.path.join(toolkit_root, ver, "bin"))
                candidates.append(os.path.join(toolkit_root, ver, "nvvm", "bin"))
        except Exception:
            pass

    # Scan pip-installed nvidia/* and torch/lib wheels inside the active venv / site-packages
    try:
        import site

        site_dirs = list(site.getsitepackages())
        user_site = site.getusersitepackages()
        if user_site:
            site_dirs.append(user_site)
        for sp in site_dirs:
            nv_root = os.path.join(sp, "nvidia")
            if os.path.isdir(nv_root):
                for pkg in os.listdir(nv_root):
                    for sub in ("bin", "lib", os.path.join("nvvm", "bin")):
                        candidates.append(os.path.join(nv_root, pkg, sub))
            candidates.append(os.path.join(sp, "torch", "lib"))
    except Exception:
        pass

    cur_path = os.environ.get("PATH", "")
    added: list[str] = []
    for d in candidates:
        if os.path.isdir(d):
            try:
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(d)
            except Exception:
                pass
            if d not in cur_path and d not in added:
                added.append(d)
    if added:
        os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + cur_path


def _probe_cuda_runtime() -> tuple[
    bool,
    Literal["numba_cuda", "cupy", "torch_cuda", "none"],
    dict[str, Any],
    list[str],
]:
    """Check whether Numba CUDA, CuPy, or PyTorch CUDA can execute kernels on a live NVIDIA GPU.

    Returns:
        Tuple of `(cuda_available, cuda_provider, gpu_info_dict, probe_errors)`.
    """
    _bootstrap_windows_cuda_dlls()
    info: dict[str, Any] = {}
    errors: list[str] = []

    try:
        from numba import cuda  # type: ignore

        if cuda.is_available():
            # Verify live GPU execution & memory allocation (not just driver visibility)
            probe_arr = cuda.device_array(16, dtype="float32")
            _ = probe_arr.copy_to_host()
            dev = cuda.get_current_device()
            cc = getattr(dev, "compute_capability", None)
            info["gpu_name"] = dev.name.decode("utf-8") if isinstance(dev.name, bytes) else str(dev.name)
            if cc:
                info["compute_capability"] = f"{cc[0]}.{cc[1]}"
            try:
                ctx = cuda.current_context()
                free_b, total_b = ctx.get_memory_info()
                info["vram_free_gb"] = round(free_b / (1024**3), 2)
                info["vram_total_gb"] = round(total_b / (1024**3), 2)
            except Exception:
                pass
            return True, "numba_cuda", info, errors
        errors.append("numba.cuda.is_available() returned False (missing CUDA Toolkit / nvvm.dll or numba-cuda).")
    except Exception as exc:
        errors.append(f"numba.cuda probe failed: {exc}")

    try:
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() > 0:
            free_b, total_b = cp.cuda.runtime.memGetInfo()
            props = cp.cuda.runtime.getDeviceProperties(0)
            name = props.get("name", b"NVIDIA CUDA GPU")
            info["gpu_name"] = name.decode("utf-8") if isinstance(name, bytes) else str(name)
            info["vram_free_gb"] = round(free_b / (1024**3), 2)
            info["vram_total_gb"] = round(total_b / (1024**3), 2)
            return True, "cupy", info, errors
    except Exception as exc:
        errors.append(f"cupy probe failed: {exc}")

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = str(props.name)
            info["compute_capability"] = f"{props.major}.{props.minor}"
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["vram_free_gb"] = round(free_b / (1024**3), 2)
            info["vram_total_gb"] = round(total_b / (1024**3), 2)
            return True, "torch_cuda", info, errors
    except Exception as exc:
        errors.append(f"torch.cuda probe failed: {exc}")

    return False, "none", info, errors


def compute_cuda_tier_budgets(
    vram_total_gb: float,
    vram_free_gb: float,
    available_ram_gb: float,
    free_disk_gb: float,
) -> tuple[int, int, dict[str, int]]:
    """Compute safe VRAM/RAM/disk-bounded particle budgets for CUDA fidelity tiers.

    Specifically calibrated for NVIDIA RTX 3050 (4 GB Laptop / 6 GB / 8 GB Desktop)
    and higher GPUs, scaling smoothly up to 1,000,000 particles in Research Mode
    without risking GPU out-of-memory (OOM) errors.

    Args:
        vram_total_gb: Total installed GPU VRAM in gigabytes.
        vram_free_gb: Currently free GPU VRAM in gigabytes.
        available_ram_gb: Available host system RAM in gigabytes.
        free_disk_gb: Free local disk space in gigabytes.

    Returns:
        Tuple of `(max_by_vram, max_by_ram, {"high": N, "higher": N, "research": N})`.
    """
    effective_vram_gb = vram_free_gb if vram_free_gb > 0.5 else max(0.0, vram_total_gb * 0.78)
    # Reserve OS/display compositor headroom on desktop/laptop GPUs
    vram_reserve_gb = max(0.75, vram_total_gb * 0.18)
    usable_vram_bytes = max(0.0, (effective_vram_gb - vram_reserve_gb) * (1024**3))
    # Account for spatial-hash/octree overhead (~1.6x safety factor)
    max_by_vram = int(min(MAX_CUDA_PARTICLES_CAP, usable_vram_bytes / (BYTES_PER_PARTICLE_VRAM * 1.6)))

    # Host RAM ceiling (accounting for realistic SEAGen + NumPy + HDF5 + post-processing peak ~2.6 KB/particle).
    # On 8 GB laptops with ~1 GB free RAM, reserve 400 MB for OS/FastAPI so Python never swaps to disk.
    if available_ram_gb <= 3.0:
        usable_ram_bytes = max(96.0 * (1024**2), (available_ram_gb - 0.40) * (1024**3) * 0.65)
        max_by_ram = int(min(MAX_CUDA_PARTICLES_CAP, usable_ram_bytes / 2600.0))
    else:
        usable_ram_bytes = max(256.0 * (1024**2), (available_ram_gb - 2.0) * (1024**3) * 0.65)
        max_by_ram = int(min(MAX_CUDA_PARTICLES_CAP, usable_ram_bytes / (BYTES_PER_PARTICLE_HOST_RAM * 2.5)))

    # Disk ceiling for Research Mode (91 snapshots * ~72 bytes/particle compressed)
    usable_disk_bytes = max(128.0 * (1024**2), free_disk_gb * (1024**3) * 0.25)
    max_by_disk_research = int(usable_disk_bytes / (72.0 * 92.0))

    # Enforce strict physical ceiling: never allow a nominal minimum floor to exceed physical capacity!
    physical_cap = min(max_by_vram, max_by_ram, max_by_disk_research, MAX_CUDA_PARTICLES_CAP)
    hard_cap = max(0, physical_cap)

    # RTX 3050 / GPU tier targets scaled by VRAM class and bounded strictly by physical_cap:
    # - 4 GB RTX 3050 Laptop: ~60k High / ~175k Higher / ~500k Research (capped by free VRAM/RAM/disk)
    # - 6 GB RTX 3050 Laptop: ~90k High / ~262k Higher / ~750k Research
    # - 8 GB+ RTX 3050/3060+: ~120k High / ~350k Higher / 1,000,000 Research
    vram_scale = min(1.0, max(0.45, vram_total_gb / 8.0))
    budgets = {
        "high": int(min(hard_cap, round(120_000 * vram_scale / 1000.0) * 1000)),
        "higher": int(min(hard_cap, round(350_000 * vram_scale / 1000.0) * 1000)),
        "research": int(min(hard_cap, round(1_000_000 * vram_scale / 1000.0) * 1000)),
    }
    return max_by_vram, max_by_ram, budgets


def compute_cpu_tier_budgets(
    configured_threads: int,
    cpu_freq_mhz: float,
    available_ram_gb: float,
    free_disk_gb: float,
) -> tuple[int, dict[str, int]]:
    """Compute safe CPU-thread, clock-speed, RAM, and disk-bounded particle budgets.

    Called automatically when no CUDA GPU is detected so ImpactTrace adapts cleanly
    to low-power laptops (4 threads / 8 GB RAM) as well as high-core workstations
    (16–32 threads / 32+ GB RAM).

    Args:
        configured_threads: Number of Numba worker threads assigned to SPH compute.
        cpu_freq_mhz: Detected CPU clock frequency in MHz (0 if unavailable).
        available_ram_gb: Available host system RAM in gigabytes.
        free_disk_gb: Free local disk space in gigabytes.

    Returns:
        Tuple of `(max_by_ram, {"high": N, "higher": N, "research": N})`.
    """
    usable_ram_mb = max(256.0, min(available_ram_gb * 1024.0 * 0.60, max(256.0, (available_ram_gb - 1.5) * 1024.0)))
    max_by_ram = int(min(120_000, max(4_000, (usable_ram_mb - 90.0) / 1.8 * 1000.0)))
    usable_disk_bytes = max(128.0 * (1024**2), free_disk_gb * (1024**3) * 0.25)
    max_by_disk = int(usable_disk_bytes / (72.0 * 92.0))
    hard_cap = max(3_000, min(max_by_ram, max_by_disk, settings.default_sph_max_particles_cpu))

    # Scale CPU throughput relative to an 8-thread @ 3.0 GHz baseline
    freq_factor = max(0.65, min(1.5, (cpu_freq_mhz / 3000.0) if cpu_freq_mhz > 500.0 else 1.0))
    core_factor = max(0.35, min(2.5, (configured_threads / 8.0) ** 0.75 * freq_factor))

    budgets = {
        "high": int(min(hard_cap, max(2_500, round(8_500 * core_factor / 500.0) * 500))),
        "higher": int(min(hard_cap, max(4_000, round(15_000 * core_factor / 500.0) * 500))),
        "research": int(min(hard_cap, max(6_000, round(24_000 * core_factor / 500.0) * 500))),
    }
    return max_by_ram, budgets


def _configure_numba_cpu_threads(target_threads: int) -> int:
    """Configure Numba's thread pool size for CPU SPH execution without starving the OS.

    Args:
        target_threads: Desired worker thread count.

    Returns:
        Actual active Numba thread count.
    """
    try:
        import numba  # type: ignore

        clamped = max(1, min(target_threads, int(numba.config.NUMBA_NUM_THREADS)))
        numba.set_num_threads(clamped)
        return int(numba.get_num_threads())
    except Exception:
        return max(1, target_threads)


def detect_hardware_capabilities(force_refresh: bool = False) -> HardwareCapabilities:
    """Run startup hardware probe for CPU, RAM, disk, and NVIDIA CUDA GPU.

    Args:
        force_refresh: If True, bypass the process-level cache and re-probe hardware.

    Returns:
        Populated `HardwareCapabilities` describing the active compute backend.
    """
    global _CACHED_HW
    if _CACHED_HW is not None and not force_refresh:
        return _CACHED_HW

    threads = os.cpu_count() or 4
    phys_cores = max(1, threads // 2)
    cpu_model = platform.processor() or platform.machine() or "Generic CPU"
    cpu_freq_mhz = 0.0
    total_ram_gb = 8.0
    avail_ram_gb = 4.0
    free_disk_gb = 20.0

    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        total_ram_gb = round(vm.total / (1024**3), 2)
        avail_ram_gb = round(vm.available / (1024**3), 2)
        phys_cores = psutil.cpu_count(logical=False) or phys_cores
        freq = psutil.cpu_freq()
        if freq and (freq.max or freq.current):
            cpu_freq_mhz = round(float(freq.max or freq.current), 1)
    except Exception:
        pass

    # Reserve 1 logical thread for OS / FastAPI responsiveness on >=4-thread CPUs
    desired_cpu_threads = max(1, threads - 1) if threads >= 4 else threads
    configured_cpu_threads = _configure_numba_cpu_threads(desired_cpu_threads)

    try:
        target_dir = settings.data_dir if settings.data_dir.exists() else settings.project_root
        free_disk_gb = round(shutil.disk_usage(target_dir).free / (1024**3), 2)
    except Exception:
        pass

    smi_info = _query_nvidia_smi()
    cuda_ok, cuda_prov, rt_info, probe_errors = _probe_cuda_runtime()

    gpu_name = rt_info.get("gpu_name") or (smi_info.get("gpu_name") if smi_info else None)
    vram_total_gb = float(rt_info.get("vram_total_gb") or (smi_info.get("vram_total_gb") if smi_info else 0.0))
    vram_free_gb = float(rt_info.get("vram_free_gb") or (smi_info.get("vram_free_gb") if smi_info else 0.0))
    compute_cap = rt_info.get("compute_capability") or (smi_info.get("compute_capability") if smi_info else None)
    gpu_detected = gpu_name is not None

    force_env = os.environ.get("IMPACTTRACE_FORCE_BACKEND", "").strip().lower()
    notes: list[str] = []

    if force_env == "cpu":
        compute_backend: Literal["cuda", "cpu"] = "cpu"
        notes.append("Backend forced to CPU via IMPACTTRACE_FORCE_BACKEND=cpu.")
    elif cuda_ok and vram_total_gb >= 2.0:
        compute_backend = "cuda"
        notes.append(
            f"CUDA GPU acceleration enabled automatically ({gpu_name}, {vram_total_gb:.1f} GB VRAM via {cuda_prov})."
        )
    else:
        compute_backend = "cpu"
        if gpu_detected and not cuda_ok:
            msg = (
                f"NVIDIA GPU detected ({gpu_name}, {vram_total_gb:.1f} GB VRAM), but no Python CUDA runtime "
                f"is active ({'; '.join(probe_errors[:2])}). "
                "Run: pip install numba-cuda nvidia-cuda-nvcc-cu12 nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 "
                "to activate automatic GPU acceleration; falling back to multi-core CPU."
            )
            notes.append(msg)
            logger.warning(msg)
        else:
            notes.append(
                f"No NVIDIA CUDA GPU detected; running in multi-core CPU mode ({threads} threads, {avail_ram_gb:.1f} GB RAM free)."
            )

    if compute_backend == "cuda":
        max_vram, max_ram, tier_budgets = compute_cuda_tier_budgets(
            vram_total_gb, vram_free_gb, avail_ram_gb, free_disk_gb
        )
        max_rec = tier_budgets["research"]
        summary = (
            f"CUDA GPU Mode ({gpu_name}, {vram_total_gb:.1f} GB VRAM, {avail_ram_gb:.1f} GB RAM free) — "
            f"High: {tier_budgets['high']:,} | Higher: {tier_budgets['higher']:,} | Research: {tier_budgets['research']:,} particles"
        )
    else:
        max_vram = 0
        max_ram, tier_budgets = compute_cpu_tier_budgets(
            configured_cpu_threads, cpu_freq_mhz, avail_ram_gb, free_disk_gb
        )
        max_rec = tier_budgets["research"]
        freq_tag = f" @ {cpu_freq_mhz/1000.0:.2f} GHz" if cpu_freq_mhz > 0 else ""
        summary = (
            f"Multi-Core CPU Mode ({cpu_model}, {phys_cores}C/{threads}T{freq_tag}, "
            f"{configured_cpu_threads} Numba worker threads, {avail_ram_gb:.1f} GB RAM free) — "
            f"High: {tier_budgets['high']:,} | Higher: {tier_budgets['higher']:,} | Research: {tier_budgets['research']:,} particles"
        )

    hw = HardwareCapabilities(
        compute_backend=compute_backend,
        cpu_model=cpu_model,
        cpu_logical_threads=threads,
        cpu_physical_cores=phys_cores,
        configured_cpu_threads=configured_cpu_threads,
        cpu_freq_mhz=cpu_freq_mhz,
        total_ram_gb=total_ram_gb,
        available_ram_gb=avail_ram_gb,
        free_disk_gb=free_disk_gb,
        gpu_detected=gpu_detected,
        gpu_name=gpu_name,
        cuda_available=cuda_ok,
        cuda_provider=cuda_prov,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        compute_capability=compute_cap,
        max_particles_by_vram=max_vram,
        max_particles_by_ram=max_ram,
        max_recommended_particles=max_rec,
        tier_particle_budgets=tier_budgets,
        startup_summary=summary,
        notes=notes,
    )
    _CACHED_HW = hw

    log_event(
        logger,
        20,
        f"Startup Hardware Check: {summary}",
        compute_backend=compute_backend,
        gpu_name=gpu_name,
        vram_total_gb=vram_total_gb,
        available_ram_gb=avail_ram_gb,
        cpu_threads=threads,
    )
    return hw


def get_hardware_capabilities() -> HardwareCapabilities:
    """Return cached startup hardware capabilities, running the probe if needed."""
    return detect_hardware_capabilities(force_refresh=False)
