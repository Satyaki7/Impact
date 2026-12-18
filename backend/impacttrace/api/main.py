"""FastAPI application entrypoint for ImpactTrace with structured request/response logging."""

from __future__ import annotations

import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from impacttrace.api.routes import router
from impacttrace.config import settings
from impacttrace.hardware import detect_hardware_capabilities
from impacttrace.logging_config import configure_logging, get_logger, log_event
from impacttrace.schemas.common import ImpactTraceError


logger = get_logger("api.http")


def create_app(debug: bool | None = None) -> FastAPI:
    """Create and configure the ImpactTrace FastAPI application instance.

    Runs the startup hardware probe to detect CPU cores, system RAM, disk headroom,
    and NVIDIA CUDA GPU availability, automatically switching compute settings to
    CUDA when a supported GPU is present.

    Args:
        debug: Optional override to enable verbose debug logging.

    Returns:
        Configured FastAPI application with CORS, request logging, and `/api/v1` routes.
    """
    settings.ensure_directories()
    configure_logging(debug=debug)
    detect_hardware_capabilities()

    app = FastAPI(
        title="ImpactTrace Scientific API",
        version="0.2.0",
        description=(
            "Interactive Planetary Collision Simulation & Prediction Platform. "
            "Combines real multi-core Planetary SPH (Price 2012 + Balsara 1995 + WoMa Tillotson EOS), "
            "external SWIFT adapter, ML collision models, and all 12 architectural components."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        """Async HTTP middleware that times each request and emits structured completion logs (excluding SSE streams).

        Args:
            request: Incoming Starlette/FastAPI `Request`.
            call_next: Next ASGI handler in the middleware chain.

        Returns:
            HTTP `Response` from the downstream route.
        """
        t0 = time.perf_counter()
        response = await call_next(request)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not request.url.path.endswith("/events"):
            log_event(
                logger,
                20,
                f"{request.method} {request.url.path} -> {response.status_code} ({dt_ms} ms)",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=dt_ms,
            )
        return response

    @app.exception_handler(ImpactTraceError)
    async def impacttrace_error_handler(_request: Request, exc: ImpactTraceError):
        """Translate domain `ImpactTraceError` exceptions into structured JSON `ErrorEnvelope` responses.

        Args:
            _request: Incoming FastAPI `Request`.
            exc: Raised `ImpactTraceError`.

        Returns:
            `JSONResponse` with `exc.http_status` and serialized `ErrorEnvelope`.
        """
        log_event(
            logger,
            30,
            f"Domain error {exc.envelope.error_code.value}: {exc.envelope.message}",
            error_code=exc.envelope.error_code.value,
            field_paths=exc.envelope.field_paths,
        )
        return JSONResponse(
            status_code=exc.http_status,
            content=exc.envelope.model_dump(mode="json"),
        )

    app.include_router(router)
    return app


app = create_app()
