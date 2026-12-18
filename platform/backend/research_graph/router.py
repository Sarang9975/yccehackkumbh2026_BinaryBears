"""FastAPI router for the Evidence-Linked Scientific Intelligence Graph (/api/v1/graph/*)."""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from db.database import CACHE_DIR, get_db, init_db
from db.models import (
    VALID_EPISTEMIC_STATUSES,
    VALID_NODE_TYPES,
    VALID_RELATION_TYPES,
    EvidenceEdge,
    EvidenceNode,
    VerifiedReference,
)
from .engine import (
    VALID_RETRIEVAL_MODES,
    compute_graph_stats,
    get_node_lineage,
    query_elsig_graph,
    serialize_edge,
    serialize_node,
    serialize_reference,
)
from .seed import REPO_ROOT, register_artifact_node, seed_research_graph

BENCHMARK_RESULTS_PATH = CACHE_DIR / "elsig_benchmark_results.json"

router = APIRouter(prefix="/api/v1/graph", tags=["ELSIG Research Graph"])


class CreateNodeRequest(BaseModel):
    node_id: Optional[str] = Field(default=None, max_length=96)
    node_type: str
    title: str = Field(..., min_length=1, max_length=320)
    summary: str = Field(default="")
    epistemic_status: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source_uri: str = Field(default="", max_length=512)
    citation_key: str = Field(default="", max_length=128)
    license: str = Field(default="Unspecified", max_length=128)
    artifact_ref_id: Optional[str] = Field(default=None, max_length=96)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("node_type")
    @classmethod
    def _validate_node_type(cls, value: str) -> str:
        if value not in VALID_NODE_TYPES:
            raise ValueError(f"node_type must be one of {VALID_NODE_TYPES}")
        return value

    @field_validator("epistemic_status")
    @classmethod
    def _validate_epistemic_status(cls, value: str) -> str:
        if value not in VALID_EPISTEMIC_STATUSES:
            raise ValueError(f"epistemic_status must be one of {VALID_EPISTEMIC_STATUSES}")
        return value


class CreateEdgeRequest(BaseModel):
    edge_id: Optional[str] = Field(default=None, max_length=96)
    source_node_id: str = Field(..., min_length=1, max_length=96)
    target_node_id: str = Field(..., min_length=1, max_length=96)
    relation_type: str
    weight: float = Field(default=0.85, ge=0.0, le=1.0)
    rationale: str = Field(default="")

    @field_validator("relation_type")
    @classmethod
    def _validate_relation_type(cls, value: str) -> str:
        if value not in VALID_RELATION_TYPES:
            raise ValueError(f"relation_type must be one of {VALID_RELATION_TYPES}")
        return value


class GraphQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: str = Field(default="elsig_hybrid")
    top_k: int = Field(default=8, ge=1, le=50)
    include_illustrative: bool = Field(default=True)

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, value: str) -> str:
        if value not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {VALID_RETRIEVAL_MODES}")
        return value


def _ensure_seeded(db: Session) -> None:
    """Seed verified references and initial ELSIG graph automatically if tables are empty."""
    node_count = db.scalar(select(func.count()).select_from(EvidenceNode)) or 0
    ref_count = db.scalar(select(func.count()).select_from(VerifiedReference)) or 0
    if node_count == 0 or ref_count == 0:
        seed_research_graph(db)


@router.get("/overview")
def graph_overview(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return all ELSIG nodes, W3C PROV-O edges, and summary epistemic/provenance metrics."""
    _ensure_seeded(db)
    nodes = list(db.scalars(select(EvidenceNode).order_by(EvidenceNode.node_id.asc())).all())
    edges = list(db.scalars(select(EvidenceEdge).order_by(EvidenceEdge.edge_id.asc())).all())
    return {
        "nodes": [serialize_node(n) for n in nodes],
        "edges": [serialize_edge(e) for e in edges],
        "stats": compute_graph_stats(nodes, edges),
    }


@router.post("/nodes", status_code=status.HTTP_201_CREATED)
def create_node(req: CreateNodeRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Create and persist a new ELSIG node."""
    node_id = (req.node_id or "").strip() or f"{req.node_type[:4]}_{uuid.uuid4().hex[:10]}"
    if db.get(EvidenceNode, node_id) is not None:
        raise HTTPException(status_code=409, detail=f"Node '{node_id}' already exists.")

    unc = req.uncertainty if req.uncertainty is not None else round(1.0 - float(req.confidence), 4)
    node = EvidenceNode(
        node_id=node_id,
        node_type=req.node_type,
        title=req.title,
        summary=req.summary,
        epistemic_status=req.epistemic_status,
        confidence=float(req.confidence),
        uncertainty=float(unc),
        source_uri=req.source_uri,
        citation_key=req.citation_key,
        license=req.license,
        artifact_ref_id=req.artifact_ref_id,
        metadata_json=dict(req.metadata),
    )
    db.add(node)
    db.commit()
    db.refresh(node)
    return serialize_node(node)


@router.post("/edges", status_code=status.HTTP_201_CREATED)
def create_edge(req: CreateEdgeRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Create and persist a directed W3C PROV-O edge between two existing ELSIG nodes."""
    if req.source_node_id == req.target_node_id:
        raise HTTPException(status_code=400, detail="Self-loop edges are not permitted.")
    if db.get(EvidenceNode, req.source_node_id) is None:
        raise HTTPException(status_code=404, detail=f"Source node '{req.source_node_id}' not found.")
    if db.get(EvidenceNode, req.target_node_id) is None:
        raise HTTPException(status_code=404, detail=f"Target node '{req.target_node_id}' not found.")

    dup = db.execute(
        select(EvidenceEdge).where(
            EvidenceEdge.source_node_id == req.source_node_id,
            EvidenceEdge.target_node_id == req.target_node_id,
            EvidenceEdge.relation_type == req.relation_type,
        )
    ).scalar_one_or_none()
    if dup is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Edge ({req.source_node_id} -[{req.relation_type}]-> {req.target_node_id}) already exists.",
        )

    edge_id = (req.edge_id or "").strip() or f"edge_{uuid.uuid4().hex[:10]}"
    if db.get(EvidenceEdge, edge_id) is not None:
        raise HTTPException(status_code=409, detail=f"Edge ID '{edge_id}' already exists.")

    edge = EvidenceEdge(
        edge_id=edge_id,
        source_node_id=req.source_node_id,
        target_node_id=req.target_node_id,
        relation_type=req.relation_type,
        weight=float(req.weight),
        rationale=req.rationale,
    )
    db.add(edge)
    db.commit()
    db.refresh(edge)
    return serialize_edge(edge)


@router.get("/nodes/{node_id}/lineage")
def node_lineage(
    node_id: str,
    depth: int = Query(2, ge=1, le=6),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Traverse multi-hop upstream/downstream provenance lineage with epistemic warnings."""
    _ensure_seeded(db)
    lineage = get_node_lineage(db, node_id=node_id, depth=depth)
    if lineage is None:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found.")
    return lineage


@router.post("/query")
def query_graph(req: GraphQueryRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Query the ELSIG graph using `bm25`, `semantic_svd`, or `elsig_hybrid` retrieval."""
    _ensure_seeded(db)
    return query_elsig_graph(
        db=db,
        query=req.query,
        mode=req.mode,
        top_k=req.top_k,
        include_illustrative=req.include_illustrative,
    )


@router.get("/references")
def list_references(
    category: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return the verified reference register with category counts and optional category filter."""
    _ensure_seeded(db)
    all_refs = list(db.scalars(select(VerifiedReference).order_by(VerifiedReference.category.asc(), VerifiedReference.ref_id.asc())).all())
    categories: Dict[str, int] = {}
    for ref in all_refs:
        categories[ref.category] = categories.get(ref.category, 0) + 1

    filtered = [r for r in all_refs if category is None or r.category == category]
    return {
        "total": len(filtered),
        "categories": categories,
        "items": [serialize_reference(r) for r in filtered],
    }


@router.get("/experiments")
def get_retrieval_experiments() -> Dict[str, Any]:
    """Return reproducible retrieval benchmark results comparing bm25, semantic_svd, and elsig_hybrid."""
    if BENCHMARK_RESULTS_PATH.exists():
        return json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))

    # Compute on-the-fly if cache file has not yet been generated
    benchmarks_dir = REPO_ROOT / "benchmarks"
    if str(benchmarks_dir) not in sys.path:
        sys.path.insert(0, str(benchmarks_dir))
    try:
        from elsig_retrieval_benchmark import run_benchmark  # type: ignore

        return run_benchmark(save_path=BENCHMARK_RESULTS_PATH)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Benchmark results not yet available and on-demand execution failed: {exc}",
        ) from exc


__all__ = [
    "router",
    "register_artifact_node",
    "seed_research_graph",
    "init_db",
]
