"""Comprehensive pytest suite for the ELSIG Research Graph backend module."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Generator

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from db.database import Base, compile_postgresql_ddl, get_db  # noqa: E402
from db.models import (  # noqa: E402
    VALID_EPISTEMIC_STATUSES,
    VALID_NODE_TYPES,
    VALID_RELATION_TYPES,
    EvidenceEdge,
    EvidenceNode,
    VerifiedReference,
)
from research_graph import (  # noqa: E402
    compute_epistemic_multiplier,
    get_node_lineage,
    query_elsig_graph,
    register_artifact_node,
    router as graph_router,
    seed_research_graph,
)


@pytest.fixture()
def isolated_db(tmp_path: Path) -> Generator[Session, None, None]:
    """Create a fresh isolated SQLite database for each test."""
    db_file = tmp_path / "test_elsig.db"
    test_engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        test_engine.dispose()


class _SyncASGIClient:
    """Version-safe sync ASGI wrapper compatible with FastAPI 0.104 + httpx 0.28+."""

    def __init__(self, app: FastAPI) -> None:
        self._app = app

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        async def _call() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                return await ac.request(method, url, **kwargs)

        return asyncio.run(_call())

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)


@pytest.fixture()
def client(isolated_db: Session) -> Generator[_SyncASGIClient, None, None]:
    """Mount the ELSIG router onto a clean FastAPI app backed by the isolated test DB."""
    app = FastAPI()
    app.include_router(graph_router)

    def _override_get_db() -> Generator[Session, None, None]:
        yield isolated_db

    app.dependency_overrides[get_db] = _override_get_db
    yield _SyncASGIClient(app)


def test_seed_idempotency_and_coverage(isolated_db: Session) -> None:
    first = seed_research_graph(isolated_db)
    assert first["references_added"] == 36
    assert first["nodes_added"] == 28
    assert first["edges_added"] == 44

    # Second run must be completely idempotent
    second = seed_research_graph(isolated_db)
    assert second == {"references_added": 0, "nodes_added": 0, "edges_added": 0}

    nodes = list(isolated_db.scalars(select(EvidenceNode)).all())
    edges = list(isolated_db.scalars(select(EvidenceEdge)).all())
    refs = list(isolated_db.scalars(select(VerifiedReference)).all())

    assert len(nodes) == 28
    assert len(edges) == 44
    assert len(refs) == 36

    # All 6 node types, 5 epistemic statuses, and 8 PROV-O relation types must be represented
    assert set(n.node_type for n in nodes) == set(VALID_NODE_TYPES)
    assert set(n.epistemic_status for n in nodes) == set(VALID_EPISTEMIC_STATUSES)
    assert set(e.relation_type for e in edges) == set(VALID_RELATION_TYPES)


def test_postgresql_ddl_compiles_for_elsig_tables() -> None:
    ddl_statements = compile_postgresql_ddl()
    joined = "\n".join(ddl_statements)
    assert "CREATE TABLE evidence_nodes" in joined
    assert "CREATE TABLE evidence_edges" in joined
    assert "CREATE TABLE verified_references" in joined
    assert "JSONB" in joined


def test_graph_overview_endpoint_contract(client: _SyncASGIClient) -> None:
    resp = client.get("/api/v1/graph/overview")
    assert resp.status_code == 200
    body = resp.json()

    assert set(body.keys()) == {"nodes", "edges", "stats"}
    assert body["stats"]["node_count"] == 28
    assert body["stats"]["edge_count"] == 44
    assert 0.5 < body["stats"]["provenance_grounded_ratio"] < 1.0
    assert 0.7 < body["stats"]["mean_confidence"] < 1.0

    sample_node = body["nodes"][0]
    for required_key in (
        "node_id",
        "node_type",
        "title",
        "summary",
        "epistemic_status",
        "confidence",
        "uncertainty",
        "source_uri",
        "citation_key",
        "license",
        "artifact_ref_id",
        "metadata",
        "created_at",
    ):
        assert required_key in sample_node


def test_create_nodes_and_edges_crud_and_validation(client: _SyncASGIClient) -> None:
    # Seed via overview first
    assert client.get("/api/v1/graph/overview").status_code == 200

    # Create node with explicit ID and implicit uncertainty
    r_node = client.post(
        "/api/v1/graph/nodes",
        json={
            "node_id": "obs_test_claim_001",
            "node_type": "observation",
            "title": "Test Reproducibility Claim",
            "summary": "Verified test observation linked to W3C PROV-O.",
            "epistemic_status": "COMPUTATIONAL_VERIFIED",
            "confidence": 0.91,
            "source_uri": "https://www.w3.org/TR/prov-o/",
            "citation_key": "TestClaim2026",
            "license": "MIT License",
            "metadata": {"test_tag": "unit"},
        },
    )
    assert r_node.status_code == 201
    created = r_node.json()
    assert created["node_id"] == "obs_test_claim_001"
    assert created["uncertainty"] == pytest.approx(0.09, abs=1e-4)
    assert created["metadata"]["test_tag"] == "unit"

    # Duplicate node_id must return 409
    r_dup = client.post(
        "/api/v1/graph/nodes",
        json={
            "node_id": "obs_test_claim_001",
            "node_type": "observation",
            "title": "Duplicate",
            "epistemic_status": "COMPUTATIONAL_VERIFIED",
            "confidence": 0.8,
        },
    )
    assert r_dup.status_code == 409

    # Auto-generated node_id works
    r_auto = client.post(
        "/api/v1/graph/nodes",
        json={
            "node_type": "annotation",
            "title": "Auto-ID Annotation",
            "epistemic_status": "LITERATURE_REPORTED",
            "confidence": 0.85,
        },
    )
    assert r_auto.status_code == 201
    assert r_auto.json()["node_id"].startswith("anno_")

    # Invalid epistemic_status fails schema validation (422)
    r_bad = client.post(
        "/api/v1/graph/nodes",
        json={
            "node_type": "observation",
            "title": "Bad Status",
            "epistemic_status": "UNVERIFIED_HYPE",
            "confidence": 0.9,
        },
    )
    assert r_bad.status_code == 422

    # Valid directed edge creation (201)
    r_edge = client.post(
        "/api/v1/graph/edges",
        json={
            "source_node_id": "obs_test_claim_001",
            "target_node_id": "doc_provo_2013",
            "relation_type": "SUPPORTED_BY",
            "weight": 0.93,
            "rationale": "Unit test provenance link.",
        },
    )
    assert r_edge.status_code == 201
    assert r_edge.json()["relation_type"] == "SUPPORTED_BY"

    # Duplicate edge triple returns 409
    r_edge_dup = client.post(
        "/api/v1/graph/edges",
        json={
            "source_node_id": "obs_test_claim_001",
            "target_node_id": "doc_provo_2013",
            "relation_type": "SUPPORTED_BY",
            "weight": 0.93,
        },
    )
    assert r_edge_dup.status_code == 409

    # Self-loop returns 400
    r_self = client.post(
        "/api/v1/graph/edges",
        json={
            "source_node_id": "obs_test_claim_001",
            "target_node_id": "obs_test_claim_001",
            "relation_type": "DERIVED_FROM",
        },
    )
    assert r_self.status_code == 400

    # Nonexistent target returns 404
    r_missing = client.post(
        "/api/v1/graph/edges",
        json={
            "source_node_id": "obs_test_claim_001",
            "target_node_id": "nonexistent_node",
            "relation_type": "CITES",
        },
    )
    assert r_missing.status_code == 404


def test_register_artifact_node_helper_for_cross_module_linking(isolated_db: Session) -> None:
    seed_research_graph(isolated_db)
    node = register_artifact_node(
        isolated_db,
        node_id="ds_ver_test_fasta_v2",
        node_type="dataset_version",
        title="Ingested FASTA Snapshot v2",
        summary="Test dataset version registered by data_infra.",
        epistemic_status="COMPUTATIONAL_VERIFIED",
        confidence=0.95,
        source_uri="internal://datasets/test/v2",
        artifact_ref_id="ver_test_002",
        metadata={"sha256": "abc123"},
        links=[
            {"target_node_id": "doc_biopython_2009", "relation_type": "DERIVED_FROM", "weight": 0.9},
            {"target_node_id": "doc_rocrate_2022", "relation_type": "SUPPORTED_BY", "weight": 0.9},
        ],
    )
    assert node.node_id == "ds_ver_test_fasta_v2"

    # Calling again is idempotent
    node2 = register_artifact_node(
        isolated_db,
        node_id="ds_ver_test_fasta_v2",
        node_type="dataset_version",
        title="Ingested FASTA Snapshot v2",
        summary="Test dataset version registered by data_infra.",
        links=[{"target_node_id": "doc_biopython_2009", "relation_type": "DERIVED_FROM"}],
    )
    assert node2.node_id == "ds_ver_test_fasta_v2"

    lineage = get_node_lineage(isolated_db, "ds_ver_test_fasta_v2", depth=2)
    assert lineage is not None
    up_ids = {n["node_id"] for n in lineage["upstream_nodes"]}
    assert "doc_biopython_2009" in up_ids
    assert "doc_rocrate_2022" in up_ids
    # 2-hop upstream from doc_rocrate_2022 -> doc_provo_2013
    assert "doc_provo_2013" in up_ids


def test_lineage_traversal_epistemic_warnings_and_attenuation(client: _SyncASGIClient) -> None:
    # 1. Validated experimental benchmark node should have high propagated confidence & no illustrative warnings
    r_valid = client.get("/api/v1/graph/nodes/obs_bloom_dms_escape_benchmark/lineage?depth=2")
    assert r_valid.status_code == 200
    valid_data = r_valid.json()
    assert valid_data["root_node"]["node_id"] == "obs_bloom_dms_escape_benchmark"
    up_ids = {n["node_id"] for n in valid_data["upstream_nodes"]}
    dn_ids = {n["node_id"] for n in valid_data["downstream_nodes"]}
    assert {"ds_bloom_rbd_dms_v1", "doc_evescape_2023", "struct_pdb_6vyb"}.issubset(up_ids)
    assert "obs_precutoff_omicron_eval" in dn_ids
    assert valid_data["propagated_confidence"] >= 0.85
    assert not any("ILLUSTRATIVE_DEMO" in w for w in valid_data["epistemic_warnings"])

    # 2. Contradicted illustrative claim must trigger severe confidence attenuation & explicit warnings
    r_demo = client.get("/api/v1/graph/nodes/obs_uncalibrated_organ_severity_demo/lineage?depth=3")
    assert r_demo.status_code == 200
    demo_data = r_demo.json()
    assert demo_data["propagated_confidence"] < 0.20
    joined_warnings = " | ".join(demo_data["epistemic_warnings"])
    assert "ILLUSTRATIVE_DEMO" in joined_warnings
    assert "CONTRADICTED_BY" in joined_warnings
    assert "sim_legacy_tropism_heuristic" in joined_warnings
    assert "CC BY-SA" in joined_warnings

    # 3. GISAID-linked temporal evaluation must flag upstream REQUIRES_VALIDATION and GISAID license warning
    r_gisaid = client.get("/api/v1/graph/nodes/obs_precutoff_omicron_eval/lineage?depth=2")
    assert r_gisaid.status_code == 200
    gisaid_warnings = " | ".join(r_gisaid.json()["epistemic_warnings"])
    assert "REQUIRES_VALIDATION" in gisaid_warnings
    assert "GISAID" in gisaid_warnings

    # 4. Unknown node returns 404
    assert client.get("/api/v1/graph/nodes/does_not_exist/lineage").status_code == 404


def test_retrieval_modes_and_epistemic_gating(client: _SyncASGIClient) -> None:
    stress_query = "human tissue receptor expression pulmonary organ tropism severity forecast"

    for mode in ("bm25", "semantic_svd", "elsig_hybrid"):
        r = client.post(
            "/api/v1/graph/query",
            json={
                "query": stress_query,
                "mode": mode,
                "top_k": 5,
                "include_illustrative": True,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["mode"] == mode
        assert body["elapsed_ms"] >= 0.0
        assert len(body["results"]) == 5
        first = body["results"][0]
        assert "final_score" in first
        assert set(first["score_components"].keys()) >= {
            "lexical_bm25",
            "semantic_svd",
            "graph_propagation",
            "epistemic_multiplier",
        }
        assert isinstance(first["supporting_neighbors"], list)
        assert isinstance(first["contradicting_neighbors"], list)

    # Specifically verify epistemic gating: elsig_hybrid must demote ILLUSTRATIVE_DEMO below primary HPA/GTEx evidence
    r_hybrid = client.post(
        "/api/v1/graph/query",
        json={"query": stress_query, "mode": "elsig_hybrid", "top_k": 5, "include_illustrative": True},
    )
    top_ids = [item["node"]["node_id"] for item in r_hybrid.json()["results"]]
    top_statuses = [item["node"]["epistemic_status"] for item in r_hybrid.json()["results"]]
    assert top_ids[0] in {"doc_hpa_gtex_atlas", "ds_hpa_gtex_baseline_v1"}
    assert top_statuses[0] == "LITERATURE_REPORTED"

    # Verify include_illustrative=False removes all ILLUSTRATIVE_DEMO nodes
    r_filtered = client.post(
        "/api/v1/graph/query",
        json={"query": stress_query, "mode": "elsig_hybrid", "top_k": 10, "include_illustrative": False},
    )
    assert r_filtered.status_code == 200
    assert all(
        item["node"]["epistemic_status"] != "ILLUSTRATIVE_DEMO"
        for item in r_filtered.json()["results"]
    )

    # Invalid retrieval mode returns 422
    r_invalid = client.post(
        "/api/v1/graph/query",
        json={"query": "SciPy RK45", "mode": "invalid_mode", "top_k": 5},
    )
    assert r_invalid.status_code == 422


def test_epistemic_multiplier_monotonicity() -> None:
    m_exp = compute_epistemic_multiplier("EXPERIMENTAL_VALIDATED", 0.95)
    m_comp = compute_epistemic_multiplier("COMPUTATIONAL_VERIFIED", 0.95)
    m_lit = compute_epistemic_multiplier("LITERATURE_REPORTED", 0.95)
    m_req = compute_epistemic_multiplier("REQUIRES_VALIDATION", 0.60)
    m_demo = compute_epistemic_multiplier("ILLUSTRATIVE_DEMO", 0.45)
    assert m_exp > m_comp > m_lit > m_req > m_demo > 0.0


def test_verified_references_endpoint(client: _SyncASGIClient) -> None:
    r_all = client.get("/api/v1/graph/references")
    assert r_all.status_code == 200
    data = r_all.json()
    assert data["total"] == 36
    assert data["categories"]["patent"] == 3
    assert data["categories"]["dataset_source"] == 4
    assert data["categories"]["commercial_platform"] == 6

    # Filter by patent category and verify exact granted USPTO numbers
    r_pat = client.get("/api/v1/graph/references?category=patent")
    assert r_pat.status_code == 200
    pat_data = r_pat.json()
    assert pat_data["total"] == 3
    pat_ids = {item["identifier"] for item in pat_data["items"]}
    assert pat_ids == {"US11334593B2", "US10872067B2", "US11714792B2"}


def test_experiments_endpoint_returns_measured_comparison(client: _SyncASGIClient) -> None:
    r = client.get("/api/v1/graph/experiments")
    assert r.status_code == 200
    exp = r.json()
    assert exp["corpus"]["node_count"] == 28
    assert exp["corpus"]["query_count"] == 12

    summary = exp["summary_by_mode"]
    assert set(summary.keys()) == {"bm25", "semantic_svd", "elsig_hybrid"}
    for mode_metrics in summary.values():
        for key in (
            "ndcg_at_5",
            "mrr",
            "recall_at_5",
            "provenance_grounded_precision_at_5",
            "epistemic_safety_rate",
            "mean_latency_ms",
        ):
            assert key in mode_metrics

    # ELSIG hybrid must outperform both baselines on NDCG@5, Provenance-Grounded Precision@5, and Epistemic Safety
    assert summary["elsig_hybrid"]["ndcg_at_5"] > summary["bm25"]["ndcg_at_5"]
    assert summary["elsig_hybrid"]["ndcg_at_5"] > summary["semantic_svd"]["ndcg_at_5"]
    assert (
        summary["elsig_hybrid"]["provenance_grounded_precision_at_5"]
        > summary["bm25"]["provenance_grounded_precision_at_5"]
    )
    assert summary["elsig_hybrid"]["epistemic_safety_rate"] > summary["bm25"]["epistemic_safety_rate"]
    assert summary["elsig_hybrid"]["epistemic_safety_stress_rate"] == 1.0


def test_empty_graph_query_edge_case(isolated_db: Session) -> None:
    res = query_elsig_graph(isolated_db, "anything", mode="elsig_hybrid", top_k=5)
    assert res["results"] == []
    assert res["mode"] == "elsig_hybrid"


def test_identifier_exact_retrieval(client: _SyncASGIClient) -> None:
    for query_text, expected_top1 in (
        ("PDB 6VYB open conformation spike", "struct_pdb_6vyb"),
        ("US11714792B2 Palantir dynamic ontology", "doc_patent_ontology_landscape"),
        ("RK45 damped driven harmonic oscillator", "sim_harmonic_oscillator_rk45"),
    ):
        r = client.post(
            "/api/v1/graph/query",
            json={"query": query_text, "mode": "elsig_hybrid", "top_k": 3},
        )
        assert r.status_code == 200
        top1 = r.json()["results"][0]["node"]["node_id"]
        assert top1 == expected_top1


def test_lineage_traversal_handles_cycles_safely(isolated_db: Session) -> None:
    seed_research_graph(isolated_db)
    # Create a 2-node directed cycle between two new nodes
    register_artifact_node(
        isolated_db,
        node_id="cycle_node_a",
        node_type="observation",
        title="Cycle Node A",
        summary="Cycle safety test node A.",
        epistemic_status="COMPUTATIONAL_VERIFIED",
        confidence=0.9,
    )
    register_artifact_node(
        isolated_db,
        node_id="cycle_node_b",
        node_type="observation",
        title="Cycle Node B",
        summary="Cycle safety test node B.",
        epistemic_status="COMPUTATIONAL_VERIFIED",
        confidence=0.85,
        links=[{"target_node_id": "cycle_node_a", "relation_type": "DERIVED_FROM"}],
    )
    isolated_db.add(
        EvidenceEdge(
            edge_id="edge_cycle_a_to_b",
            source_node_id="cycle_node_a",
            target_node_id="cycle_node_b",
            relation_type="SUPPORTED_BY",
            weight=0.8,
            rationale="Intentional cycle for BFS termination verification.",
        )
    )
    isolated_db.commit()

    lineage = get_node_lineage(isolated_db, "cycle_node_a", depth=6)
    assert lineage is not None
    assert {n["node_id"] for n in lineage["upstream_nodes"]} == {"cycle_node_b"}
    assert {n["node_id"] for n in lineage["downstream_nodes"]} == {"cycle_node_b"}
    assert len(lineage["edges"]) == 2


def test_experiments_endpoint_on_demand_fallback(
    client: _SyncASGIClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rg_router_mod = sys.modules["research_graph.router"]

    missing_cache = tmp_path / "on_demand_elsig_bench.json"
    monkeypatch.setattr(rg_router_mod, "BENCHMARK_RESULTS_PATH", missing_cache)
    r = client.get("/api/v1/graph/experiments")
    assert r.status_code == 200
    assert missing_cache.exists()
    assert r.json()["summary_by_mode"]["elsig_hybrid"]["epistemic_safety_rate"] == 1.0

