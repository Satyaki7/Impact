"""FastAPI REST + SSE interface for ImpactTrace."""

from impacttrace.api.main import app, create_app

__all__ = ["app", "create_app"]
