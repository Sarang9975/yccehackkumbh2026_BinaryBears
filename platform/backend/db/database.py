"""PostgreSQL-first database engine with transparent local SQLite dev fallback."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Generator, List

from sqlalchemy import create_engine, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.schema import CreateIndex, CreateTable

BACKEND_DIR = Path(__file__).resolve().parents[1]
PLATFORM_DIR = BACKEND_DIR.parent
CACHE_DIR = PLATFORM_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SQLITE_FALLBACK_PATH = CACHE_DIR / "research_platform.db"


class Base(DeclarativeBase):
    """Shared SQLAlchemy 2.0 declarative base."""


def _redact_url(url: str) -> str:
    return re.sub(r"://([^:@/]+):([^@/]+)@", r"://\1:***@", url)


def _create_configured_engine():
    env_url = os.environ.get("DATABASE_URL", "").strip()
    is_pg_live = False
    dialect_label = "sqlite_fallback"
    active_url = f"sqlite:///{SQLITE_FALLBACK_PATH.as_posix()}"
    fallback_reason: str | None = None

    if env_url and env_url.startswith(("postgresql", "postgres")):
        norm_url = env_url.replace("postgres://", "postgresql+psycopg2://", 1)
        if norm_url.startswith("postgresql://"):
            norm_url = norm_url.replace("postgresql://", "postgresql+psycopg2://", 1)
        try:
            pg_engine = create_engine(
                norm_url,
                pool_pre_ping=True,
                connect_args={"connect_timeout": 3},
                future=True,
            )
            with pg_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return pg_engine, "postgresql", True, norm_url, None
        except Exception as exc:
            fallback_reason = f"Configured PostgreSQL unreachable ({exc.__class__.__name__}); using local SQLite fallback."
    elif env_url.startswith("sqlite"):
        active_url = env_url
        fallback_reason = "Explicit SQLite URL configured."
    else:
        fallback_reason = (
            "DATABASE_URL not set to a live PostgreSQL instance; using local SQLite fallback. "
            "Set DATABASE_URL=postgresql+psycopg2://pathosim:pathosim@localhost:5432/pathosim "
            "or launch `docker compose up -d postgres` for live PostgreSQL."
        )

    sqlite_engine = create_engine(
        active_url,
        connect_args={"check_same_thread": False},
        future=True,
    )
    return sqlite_engine, dialect_label, is_pg_live, active_url, fallback_reason


engine, DATABASE_DIALECT, IS_POSTGRESQL_LIVE, ACTIVE_DATABASE_URL, FALLBACK_REASON = _create_configured_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> None:
    """Create all ORM tables if not already present."""
    from . import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_db_status() -> Dict[str, Any]:
    """Return transparent persistence status for health and audit endpoints."""
    return {
        "database_dialect": DATABASE_DIALECT,
        "is_postgresql_live": IS_POSTGRESQL_LIVE,
        "database_url_redacted": _redact_url(ACTIVE_DATABASE_URL),
        "fallback_note": FALLBACK_REASON,
        "postgresql_schema_path": "platform/backend/db/schema_postgres.sql",
    }


def compile_postgresql_ddl() -> List[str]:
    """Compile every ORM table and index against the native PostgreSQL dialect."""
    from . import models  # noqa: F401

    pg_dialect = postgresql.dialect()
    statements: List[str] = []
    for table in Base.metadata.sorted_tables:
        ddl = str(CreateTable(table).compile(dialect=pg_dialect)).strip() + ";"
        statements.append(ddl)
        for index in table.indexes:
            idx_ddl = str(CreateIndex(index).compile(dialect=pg_dialect)).strip() + ";"
            statements.append(idx_ddl)
    return statements

