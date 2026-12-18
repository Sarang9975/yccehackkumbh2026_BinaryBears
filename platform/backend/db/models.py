"""SQLAlchemy 2.0 ORM models (PostgreSQL JSONB native + SQLite fallback compatible)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base

JSONType = JSON().with_variant(JSONB(), "postgresql")

VALID_EPISTEMIC_STATUSES = (
    "EXPERIMENTAL_VALIDATED",
    "LITERATURE_REPORTED",
    "COMPUTATIONAL_VERIFIED",
    "ILLUSTRATIVE_DEMO",
    "REQUIRES_VALIDATION",
)

VALID_NODE_TYPES = (
    "document",
    "dataset_version",
    "structure_asset",
    "simulation_run",
    "observation",
    "annotation",
)

VALID_RELATION_TYPES = (
    "DERIVED_FROM",
    "SUPPORTED_BY",
    "CONTRADICTED_BY",
    "USES_DATASET",
    "USES_STRUCTURE",
    "GENERATED_BY_SIMULATION",
    "CITES",
    "ANNOTATES",
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Dataset(Base):
    """Logical biological sequence dataset with source tracking and license metadata."""

    __tablename__ = "datasets"

    dataset_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    slug: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    organism: Mapped[str] = mapped_column(String(256), default="Unspecified", nullable=False)
    source_uri: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    source_license: Mapped[str] = mapped_column(String(128), default="Unspecified", nullable=False)
    tags_json: Mapped[List[str]] = mapped_column(JSONType, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    versions: Mapped[List["DatasetVersion"]] = relationship(
        "DatasetVersion",
        back_populates="dataset",
        cascade="all, delete-orphan",
        order_by="DatasetVersion.version_number.asc()",
    )


class DatasetVersion(Base):
    """Immutable SHA-256 content-addressed sequence dataset snapshot with descriptive stats."""

    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "version_number", name="uq_dataset_version_number"),
        Index("ix_dataset_versions_sha256", "content_sha256"),
    )

    version_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("datasets.dataset_id", ondelete="CASCADE"), index=True, nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_version_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("dataset_versions.version_id", ondelete="SET NULL"), nullable=True
    )
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    detected_alphabet: Mapped[str] = mapped_column(String(32), nullable=False)
    record_count: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicate_sequence_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    change_note: Mapped[str] = mapped_column(Text, default="Initial ingest", nullable=False)
    source_filename: Mapped[str] = mapped_column(String(256), default="", nullable=False)
    summary_metrics_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    records_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSONType, default=list, nullable=False)
    validation_warnings_json: Mapped[List[str]] = mapped_column(JSONType, default=list, nullable=False)
    rocrate_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    elsig_node_id: Mapped[Optional[str]] = mapped_column(String(96), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset: Mapped["Dataset"] = relationship("Dataset", back_populates="versions")


class SimulationRun(Base):
    """Deterministic SciPy numerical simulation run persisted for reproducibility."""

    __tablename__ = "simulation_runs"
    __table_args__ = (
        Index("ix_simulation_runs_system_created", "system_id", "created_at"),
        Index("ix_simulation_runs_hash", "run_hash"),
    )

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    system_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    label: Mapped[str] = mapped_column(String(256), default="", nullable=False)
    method: Mapped[str] = mapped_column(String(32), nullable=False)
    rtol: Mapped[float] = mapped_column(Float, nullable=False)
    atol: Mapped[float] = mapped_column(Float, nullable=False)
    epistemic_status: Mapped[str] = mapped_column(String(48), default="COMPUTATIONAL_VERIFIED", nullable=False)
    parameters_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    initial_conditions_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    t_span_json: Mapped[List[float]] = mapped_column(JSONType, default=list, nullable=False)
    solver_stats_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    summary_metrics_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    validation_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    elapsed_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    elsig_node_id: Mapped[Optional[str]] = mapped_column(String(96), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class EvidenceNode(Base):
    """First-class node in the Evidence-Linked Scientific Intelligence Graph (ELSIG)."""

    __tablename__ = "evidence_nodes"
    __table_args__ = (
        CheckConstraint("confidence >= 0.0 AND confidence <= 1.0", name="ck_evidence_node_confidence"),
        CheckConstraint("uncertainty >= 0.0 AND uncertainty <= 1.0", name="ck_evidence_node_uncertainty"),
        Index("ix_evidence_nodes_type_status", "node_type", "epistemic_status"),
    )

    node_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    node_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(320), nullable=False)
    summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    epistemic_status: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.8, nullable=False)
    uncertainty: Mapped[float] = mapped_column(Float, default=0.2, nullable=False)
    source_uri: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    citation_key: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    license: Mapped[str] = mapped_column(String(128), default="Unspecified", nullable=False)
    artifact_ref_id: Mapped[Optional[str]] = mapped_column(String(96), nullable=True)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class EvidenceEdge(Base):
    """W3C PROV-O aligned directed provenance/evidence edge between ELSIG nodes."""

    __tablename__ = "evidence_edges"
    __table_args__ = (
        CheckConstraint("weight >= 0.0 AND weight <= 1.0", name="ck_evidence_edge_weight"),
        UniqueConstraint("source_node_id", "target_node_id", "relation_type", name="uq_evidence_edge_triple"),
        Index("ix_evidence_edges_source", "source_node_id"),
        Index("ix_evidence_edges_target", "target_node_id"),
    )

    edge_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    source_node_id: Mapped[str] = mapped_column(
        String(96), ForeignKey("evidence_nodes.node_id", ondelete="CASCADE"), nullable=False
    )
    target_node_id: Mapped[str] = mapped_column(
        String(96), ForeignKey("evidence_nodes.node_id", ondelete="CASCADE"), nullable=False
    )
    relation_type: Mapped[str] = mapped_column(String(40), index=True, nullable=False)
    weight: Mapped[float] = mapped_column(Float, default=0.85, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class VerifiedReference(Base):
    """Auditable verified reference register for papers, patents, repos, and commercial platforms."""

    __tablename__ = "verified_references"

    ref_id: Mapped[str] = mapped_column(String(96), primary_key=True)
    category: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(360), nullable=False)
    authors_or_org: Mapped[str] = mapped_column(String(256), nullable=False)
    year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    identifier: Mapped[str] = mapped_column(String(160), default="", nullable=False)
    url: Mapped[str] = mapped_column(String(512), nullable=False)
    license: Mapped[str] = mapped_column(String(160), default="Unspecified", nullable=False)
    commercial_use_status: Mapped[str] = mapped_column(String(128), default="Verify terms", nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    verified_at: Mapped[str] = mapped_column(String(32), default="", nullable=False)

