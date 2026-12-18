"""Component 10 & 6: SQLAlchemy 2.0 persistence layer (SQLite dev / PostgreSQL-ready).

Stores both reproducible Experiments and SimulationJobs so completed SPH runs,
provenance, and links to HDF5 snapshot artifacts survive backend restarts.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from impacttrace.config import settings


class Base(DeclarativeBase):
    pass


class ExperimentRow(Base):
    __tablename__ = "experiments"

    experiment_id = Column(String(36), primary_key=True)
    workspace_id = Column(String(64), nullable=False, default="local-default", index=True)
    owner_id = Column(String(64), nullable=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, nullable=False, default="")
    tags_json = Column(Text, nullable=False, default="[]")
    parent_experiment_id = Column(String(36), nullable=True)
    config_hash = Column(String(64), nullable=False, index=True)
    configuration_json = Column(Text, nullable=False)
    result_json = Column(Text, nullable=True)
    notes = Column(Text, nullable=False, default="")
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class SimulationJobRow(Base):
    __tablename__ = "simulation_jobs"

    job_id = Column(String(36), primary_key=True)
    experiment_title = Column(String(200), nullable=False)
    experiment_id = Column(String(36), nullable=True, index=True)
    solver_id = Column(String(64), nullable=False)
    state = Column(String(32), nullable=False, index=True)
    progress = Column(Float, nullable=False, default=0.0)
    job_json = Column(Text, nullable=False)
    config_json = Column(Text, nullable=True)
    result_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def create_db_session_factory(db_url: str | None = None) -> sessionmaker[Session]:
    """Create a SQLAlchemy engine and session factory, initializing `experiments` and `simulation_jobs` tables if absent.

    Args:
        db_url: Optional SQLAlchemy URL (defaults to `settings.db_url`).

    Returns:
        Configured `sessionmaker[Session]` factory.
    """
    settings.ensure_directories()
    url = db_url or settings.db_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
