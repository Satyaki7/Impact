"""Structured logging, array-statistics summaries, and performance timing for ImpactTrace.

Features:
- Human-readable structured console output + persistent JSONL log file (`data/logs/impacttrace.jsonl`)
  and rotating plain-text log (`data/logs/impacttrace.log`).
- Context variables (`experiment_id`, `job_id`, `component`) attached automatically to every record.
- Configurable verbosity via `IMPACTTRACE_DEBUG=1` or `configure_logging(debug=True)`.
- `summarize_array()` helper so large particle arrays are NEVER dumped raw to the terminal —
  logs shape, dtype, units, min, max, mean, std, p05/p50/p95, and NaN/Inf count.
- `timed_stage()` context manager logging stage start, duration (ms), inputs, and outputs.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import numpy as np

from impacttrace.config import settings


_ctx_experiment_id: ContextVar[str | None] = ContextVar("impacttrace_experiment_id", default=None)
_ctx_job_id: ContextVar[str | None] = ContextVar("impacttrace_job_id", default=None)
_configured = False


@contextmanager
def log_context(
    experiment_id: str | None = None,
    job_id: str | None = None,
) -> Iterator[None]:
    """Attach experiment_id and/or job_id to all log records inside this block."""
    t_exp = _ctx_experiment_id.set(experiment_id) if experiment_id is not None else None
    t_job = _ctx_job_id.set(job_id) if job_id is not None else None
    try:
        yield
    finally:
        if t_exp is not None:
            _ctx_experiment_id.reset(t_exp)
        if t_job is not None:
            _ctx_job_id.reset(t_job)


def summarize_array(
    name: str,
    arr: np.ndarray,
    unit: str = "",
    sample_count: int = 0,
) -> dict[str, Any]:
    """Build a compact, terminal-safe statistical summary of a large scientific array."""
    a = np.asarray(arr)
    finite_mask = np.isfinite(a)
    n_invalid = int(a.size - np.count_nonzero(finite_mask))
    valid = a[finite_mask]
    if valid.size == 0:
        return {
            "name": name,
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "unit": unit,
            "invalid_count": n_invalid,
            "status": "all_invalid_or_empty",
        }

    # For vector arrays (N, 3), summarize Euclidean norm
    if a.ndim == 2 and a.shape[1] == 3:
        mag = np.linalg.norm(a, axis=1)
        mag_valid = mag[np.isfinite(mag)]
        stats_arr = mag_valid
        stat_label = "magnitude"
    else:
        stats_arr = valid.ravel()
        stat_label = "scalar"

    p05, p50, p95 = np.percentile(stats_arr, [5, 50, 95])
    summary: dict[str, Any] = {
        "name": name,
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "unit": unit,
        "metric": stat_label,
        "min": float(np.min(stats_arr)),
        "p05": float(p05),
        "median": float(p50),
        "mean": float(np.mean(stats_arr)),
        "std": float(np.std(stats_arr)),
        "p95": float(p95),
        "max": float(np.max(stats_arr)),
        "invalid_count": n_invalid,
    }
    if sample_count > 0 and a.shape[0] > 0:
        summary["sample"] = np.asarray(a[:sample_count]).tolist()
    return summary


class _StructuredJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        """Format a log record into structured console text or compact JSON with experiment/job context.

        Args:
            record: Standard library `LogRecord` carrying optional `structured_fields`.

        Returns:
            Formatted single-line log string.
        """
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "experiment_id": _ctx_experiment_id.get(),
            "job_id": _ctx_job_id.get(),
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "structured", None)
        if isinstance(extra_data, dict):
            payload.update(extra_data)
        if record.exc_info:
            payload["traceback"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class _ReadableConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        """Format a log record into structured console text or compact JSON with experiment/job context.

        Args:
            record: Standard library `LogRecord` carrying optional `structured_fields`.

        Returns:
            Formatted single-line log string.
        """
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        comp = record.name.replace("impacttrace.", "")
        ctx_parts = []
        exp_id = _ctx_experiment_id.get()
        job_id = _ctx_job_id.get()
        if exp_id:
            ctx_parts.append(f"exp={exp_id[:8]}")
        if job_id:
            ctx_parts.append(f"job={job_id[:8]}")
        ctx_str = f" [{' '.join(ctx_parts)}]" if ctx_parts else ""

        line = f"{ts} | {record.levelname:7s} | {comp:22s}{ctx_str} | {record.getMessage()}"
        extra_data = getattr(record, "structured", None)
        if isinstance(extra_data, dict) and extra_data:
            kv = " ".join(
                f"{k}={json.dumps(v, default=str) if isinstance(v, (dict, list)) else v}"
                for k, v in extra_data.items()
                if v is not None
            )
            if kv:
                line = f"{line} | {kv}"
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


def configure_logging(debug: bool | None = None, log_dir: Path | None = None) -> None:
    """Initialize structured console + file logging for ImpactTrace."""
    global _configured
    is_debug = (
        debug
        if debug is not None
        else os.environ.get("IMPACTTRACE_DEBUG", "0").strip().lower() in ("1", "true", "yes")
    )
    level = logging.DEBUG if is_debug else logging.INFO

    root = logging.getLogger("impacttrace")
    root.setLevel(level)
    root.propagate = False

    if _configured:
        for h in root.handlers:
            h.setLevel(level)
        return

    target_dir = log_dir or (settings.data_dir / "logs")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Console handler (stderr so stdout stays clean when piping JSON)
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level)
    console.setFormatter(_ReadableConsoleFormatter())
    root.addHandler(console)

    # Persistent human-readable rotating log
    txt_file = RotatingFileHandler(
        target_dir / "impacttrace.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    txt_file.setLevel(logging.DEBUG)
    txt_file.setFormatter(_ReadableConsoleFormatter())
    root.addHandler(txt_file)

    # Persistent structured JSONL log
    json_file = RotatingFileHandler(
        target_dir / "impacttrace.jsonl",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    json_file.setLevel(logging.DEBUG)
    json_file.setFormatter(_StructuredJsonFormatter())
    root.addHandler(json_file)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Retrieve a namespaced logger under the `impacttrace.*` logging hierarchy.

    Args:
        name: Dot-separated subsystem name (e.g., `sph.solver`, `api.http`).

    Returns:
        Configured `logging.Logger` instance.
    """
    if not _configured:
        configure_logging()
    return logging.getLogger(name if name.startswith("impacttrace") else f"impacttrace.{name}")


def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    **fields: Any,
) -> None:
    """Emit a structured log event with explicit scientific/operational fields."""
    logger.log(level, message, extra={"structured": fields})


@contextmanager
def timed_stage(
    logger: logging.Logger,
    operation: str,
    **inputs: Any,
) -> Iterator[dict[str, Any]]:
    """Log start, execution duration, outputs, and errors for a scientific pipeline stage."""
    t0 = time.perf_counter()
    outputs: dict[str, Any] = {}
    log_event(logger, logging.INFO, f"START {operation}", operation=operation, status="started", **inputs)
    try:
        yield outputs
    except Exception as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.exception(
            f"FAILED {operation} ({dt_ms} ms): {exc}",
            extra={"structured": {"operation": operation, "duration_ms": dt_ms, "status": "failed"}},
        )
        raise
    else:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log_event(
            logger,
            logging.INFO,
            f"DONE {operation} ({dt_ms} ms)",
            operation=operation,
            duration_ms=dt_ms,
            status="succeeded",
            **outputs,
        )
