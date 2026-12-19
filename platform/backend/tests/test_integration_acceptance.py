"""Independent End-to-End Integration & Acceptance Test Suite (Agent 5 Reviewer).

Tests the integrated PathoSim FastAPI application (`main.app`) across:
  1. System governance, honest PostgreSQL/SQLite dialect reporting, PG DDL parity, and license audit
  2. Cross-module ELSIG provenance workflow (Biopython FASTA v1->v2 + SciPy simulation -> ELSIG graph)
  3. Public RCSB PDB structure catalog, hydropathy/B-factor PDBs, C-alpha distances, and HPA/GTEx tissues
  4. Preserved legacy EVEscape / PathoSim endpoints (/api/health, /api/pathogens, /api/tropism, /api/simulate-ode, etc.)
  5. Reproducible benchmark artifacts in platform/cache/
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from db import Base, compile_postgresql_ddl, get_db  # noqa: E402
from data_infra import seed_datasets  # noqa: E402
from math_engine import seed_baseline_simulations  # noqa: E402
from research_graph import seed_research_graph  # noqa: E402


class _ASGITestClient:
    """Sync wrapper over httpx.ASGITransport (Starlette 0.27 + httpx 0.28 compatible)."""

    def __init__(self, app: Any) -> None:
        self._app = app

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        async def _call() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(_call())

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)


@pytest.fixture()
def integrated_client(tmp_path: Path):
    """Provide an isolated SQLite-backed FastAPI app seeded exactly like production startup."""
    db_file = tmp_path / "acceptance_isolated.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    with TestingSessionLocal() as db:
        seed_research_graph(db)
        seed_datasets(db)
        seed_baseline_simulations(db)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    main.app.dependency_overrides[get_db] = _override_get_db
    try:
        yield _ASGITestClient(main.app)
    finally:
        main.app.dependency_overrides.clear()
        engine.dispose()


def test_system_health_and_postgresql_ddl_parity(integrated_client: _ASGITestClient) -> None:
    resp = integrated_client.get("/api/v1/system/health")
    assert resp.status_code == 200
    health = resp.json()
    assert health["status"] == "ok"
    assert health["database_dialect"] in {"postgresql", "sqlite_fallback"}
    assert isinstance(health["is_postgresql_live"], bool)
    if health["database_dialect"] == "sqlite_fallback":
        assert health["is_postgresql_live"] is False
    assert health["counts"]["datasets"] >= 4
    assert health["counts"]["dataset_versions"] >= 5
    assert health["counts"]["simulation_runs"] >= 3
    assert health["counts"]["evidence_nodes"] >= 30
    assert health["counts"]["evidence_edges"] >= 40
    assert health["counts"]["verified_references"] >= 30

    ddl_statements = compile_postgresql_ddl()
    ddl_joined = "\n".join(ddl_statements)
    for table in (
        "datasets",
        "dataset_versions",
        "simulation_runs",
        "evidence_nodes",
        "evidence_edges",
        "verified_references",
    ):
        assert f"CREATE TABLE {table}" in ddl_joined
    assert "JSONB" in ddl_joined

    schema_sql = (BACKEND_DIR / "db" / "schema_postgres.sql").read_text(encoding="utf-8")
    for table in (
        "datasets",
        "dataset_versions",
        "simulation_runs",
        "evidence_nodes",
        "evidence_edges",
        "verified_references",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in schema_sql


def test_license_audit_flags_gisaid_and_hpa_risks(integrated_client: _ASGITestClient) -> None:
    resp = integrated_client.get("/api/v1/system/license-audit")
    assert resp.status_code == 200
    data = resp.json()
    assert data["commercial_blockers_flagged"] >= 1
    assert data["share_alike_obligations_flagged"] >= 1
    by_name = {item["name"]: item for item in data["items"]}
    gisaid = next(v for k, v in by_name.items() if "GISAID" in k)
    assert gisaid["commercial_use_allowed"] is False
    hpa = next(v for k, v in by_name.items() if "Human Protein Atlas" in k)
    assert hpa["copyleft_risk"] == "share_alike_data"


def test_cross_module_elsig_provenance_end_to_end(integrated_client: _ASGITestClient) -> None:
    # 1. Ingest FASTA v1
    fasta_v1 = ">prot_alpha|organism=Test_org|gene=alpha\nMVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH\n"
    r1 = integrated_client.post(
        "/api/v1/datasets/ingest",
        json={
            "name": "Acceptance Test Panel",
            "source_license": "MIT",
            "source_uri": "https://example.org/panel",
            "fasta_text": fasta_v1,
            "change_note": "Initial v1",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    ds_id = d1["dataset"]["dataset_id"]
    v1_id = d1["version"]["version_id"]
    v1_node = d1["elsig_node_id"]
    assert v1_node

    # 2. Ingest FASTA v2 -> verify diff + RO-Crate 1.1
    fasta_v2 = (
        fasta_v1
        + ">prot_beta|organism=Test_org|gene=beta\nMALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKT\n"
    )
    r2 = integrated_client.post(
        "/api/v1/datasets/ingest",
        json={
            "parent_dataset_id": ds_id,
            "fasta_text": fasta_v2,
            "change_note": "Added prot_beta",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    v2_id = d2["version"]["version_id"]
    v2_node = d2["elsig_node_id"]
    assert v2_node and v2_node != v1_node

    diff_resp = integrated_client.get(f"/api/v1/datasets/{ds_id}/diff?from_version={v1_id}&to_version={v2_id}")
    assert diff_resp.status_code == 200
    diff_data = diff_resp.json()
    assert "prot_beta|organism=Test_org|gene=beta" in diff_data["added_ids"]
    assert diff_data["unchanged_count"] == 1

    crate_resp = integrated_client.get(f"/api/v1/datasets/{ds_id}/versions/{v2_id}/rocrate")
    assert crate_resp.status_code == 200
    crate = crate_resp.json()
    assert crate["@context"] == "https://w3id.org/ro/crate/1.1/context"

    # 3. Run & persist a mathematical simulation
    sim_resp = integrated_client.post(
        "/api/v1/simulations/run",
        json={
            "system_id": "damped_harmonic_oscillator",
            "parameters": {"mass": 1.0, "damping": 0.25, "stiffness": 4.0, "drive_amp": 1.2, "drive_freq": 1.5},
            "initial_conditions": {"x0": 1.0, "v0": 0.0},
            "t_span": [0.0, 10.0],
            "n_points": 200,
            "method": "RK45",
            "rtol": 1e-6,
            "atol": 1e-9,
            "persist": True,
            "label": "Acceptance DHO Run",
        },
    )
    assert sim_resp.status_code == 200
    sim = sim_resp.json()
    assert sim["validation"]["passed"] is True
    assert sim["validation"]["max_abs_error"] < 1e-5
    assert sim["epistemic_status"] == "COMPUTATIONAL_VERIFIED"
    sim_node = sim["elsig_node_id"]
    assert sim_node

    # 4. Link a new observation node to both dataset v2 and simulation run
    obs_resp = integrated_client.post(
        "/api/v1/graph/nodes",
        json={
            "node_type": "observation",
            "title": "Acceptance Cross-Artifact Observation",
            "summary": "Verified linkage between Acceptance Test Panel v2 and DHO analytical run.",
            "epistemic_status": "COMPUTATIONAL_VERIFIED",
            "confidence": 0.91,
            "source_uri": "urn:acceptance:obs",
            "license": "MIT",
        },
    )
    assert obs_resp.status_code == 201
    obs_id = obs_resp.json()["node_id"]

    e1 = integrated_client.post(
        "/api/v1/graph/edges",
        json={"source_node_id": obs_id, "target_node_id": v2_node, "relation_type": "USES_DATASET", "weight": 0.95},
    )
    e2 = integrated_client.post(
        "/api/v1/graph/edges",
        json={"source_node_id": obs_id, "target_node_id": sim_node, "relation_type": "GENERATED_BY_SIMULATION", "weight": 0.95},
    )
    assert e1.status_code == 201 and e2.status_code == 201

    lineage_resp = integrated_client.get(f"/api/v1/graph/nodes/{obs_id}/lineage?depth=3")
    assert lineage_resp.status_code == 200
    lineage = lineage_resp.json()
    upstream_ids = {n["node_id"] for n in lineage["upstream_nodes"]}
    assert v2_node in upstream_ids
    assert v1_node in upstream_ids  # 2-hop traversal through v2 -> DERIVED_FROM -> v1
    assert sim_node in upstream_ids

    # 5. Query all 3 ELSIG retrieval modes & check epistemic gating
    for mode in ("bm25", "semantic_svd", "elsig_hybrid"):
        q = integrated_client.post(
            "/api/v1/graph/query",
            json={
                "query": "human tissue receptor expression pulmonary organ tropism severity forecast",
                "mode": mode,
                "top_k": 5,
                "include_illustrative": True,
            },
        )
        assert q.status_code == 200
        res = q.json()["results"]
        assert len(res) >= 1
        if mode == "elsig_hybrid":
            assert res[0]["node"]["epistemic_status"] != "ILLUSTRATIVE_DEMO"


def test_public_structures_and_tissue_expression_endpoints(integrated_client: _ASGITestClient) -> None:
    cat = integrated_client.get("/api/v1/structures")
    assert cat.status_code == 200
    cat_data = cat.json()
    assert cat_data["count"] == 10
    assert cat_data["license"] == "CC0 1.0 Universal"

    pdb_resp = integrated_client.get("/api/v1/structures/6vyb/pdb?mode=hydropathy")
    assert pdb_resp.status_code == 200
    assert "ATOM" in pdb_resp.text

    # Resolved residue pair on 6VYB
    dist_ok = integrated_client.post(
        "/api/v1/structures/6vyb/distance",
        json={"chain_a": "A", "resi_a": 417, "chain_b": "A", "resi_b": 501},
    )
    assert dist_ok.status_code == 200
    assert 15.0 < dist_ok.json()["distance_angstrom"] < 30.0

    # Unresolved flexible-loop residue 484 in cryo-EM 6VYB returns explicit 404
    dist_miss = integrated_client.post(
        "/api/v1/structures/6vyb/distance",
        json={"chain_a": "A", "resi_a": 484, "chain_b": "A", "resi_b": 501},
    )
    assert dist_miss.status_code == 404

    tis = integrated_client.get("/api/v1/anatomy/tissues")
    assert tis.status_code == 200
    t_data = tis.json()
    assert t_data["epistemic_status"] == "LITERATURE_REPORTED"
    assert len(t_data["organs"]) == 5
    assert len(t_data["genes"]) == 13
    assert "heatmap" in str(t_data["plotly_heatmap"]["data"][0]["type"])


def test_preserved_legacy_evescape_endpoints_intact(integrated_client: _ASGITestClient) -> None:
    assert integrated_client.get("/api/health").status_code == 200

    p = integrated_client.get("/api/pathogens")
    assert p.status_code == 200
    assert len(p.json()) == 6

    sample = integrated_client.get("/api/sample-fasta/sars2")
    assert sample.status_code == 200
    assert "fasta_text" in sample.json()

    tr = integrated_client.post(
        "/api/tropism",
        json={"pathogen": "sars2_spike", "mutations": ["E484K", "N501Y", "P681R"], "viability_factor": 1.0},
    )
    assert tr.status_code == 200
    assert len(tr.json()["organs"]) == 5

    ode_lo = integrated_client.post(
        "/api/simulate-ode",
        json={"receptor_affinity": 0.5, "antibody_neutralization": 0.5, "escape_fraction": 0.6, "include_msw": False},
    )
    ode_hi = integrated_client.post(
        "/api/simulate-ode",
        json={"receptor_affinity": 1.5, "antibody_neutralization": 0.5, "escape_fraction": 0.6, "include_msw": False},
    )
    assert ode_lo.status_code == 200 and ode_hi.status_code == 200
    assert ode_hi.json()["mutant_metrics"]["lung"]["peak_log10"] > ode_lo.json()["mutant_metrics"]["lung"]["peak_log10"]

    cm = integrated_client.get("/api/countermeasures/sars2_spike?mutations=E484K,N501Y")
    assert cm.status_code == 200
    assert len(cm.json()["durable_targets"]) >= 1

    pdb = integrated_client.get("/api/structure/sars2_spike/pdb?mode=escape")
    assert pdb.status_code == 200
    assert "ATOM" in pdb.text

    bm = integrated_client.get("/api/benchmarks")
    assert bm.status_code == 200
    assert bm.json()["temporal_holdout_omicron"]["ensemble_pre_cutoff"]["auroc"] > 0.7


def test_reproducible_benchmark_artifacts_valid() -> None:
    elsig_bm_path = REPO_ROOT / "platform" / "cache" / "elsig_benchmark_results.json"
    math_bm_path = REPO_ROOT / "platform" / "cache" / "math_benchmark_results.json"
    assert elsig_bm_path.exists()
    assert math_bm_path.exists()

    elsig_bm = json.loads(elsig_bm_path.read_text(encoding="utf-8"))
    by_mode = elsig_bm["summary_by_mode"]
    assert by_mode["elsig_hybrid"]["ndcg_at_5"] > by_mode["bm25"]["ndcg_at_5"]
    assert by_mode["elsig_hybrid"]["epistemic_safety_rate"] == 1.0

    math_bm = json.loads(math_bm_path.read_text(encoding="utf-8"))
    assert len(math_bm["dho_regime_verification"]) == 15
    assert len(math_bm["thermal_mode_verification"]) == 15
    assert len(math_bm["lorenz_verification"]) == 5
    assert all(row["passed"] for row in math_bm["dho_regime_verification"])
    assert all(row["passed"] for row in math_bm["thermal_mode_verification"])
    assert all(row["passed"] for row in math_bm["lorenz_verification"])
