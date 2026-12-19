"""Comprehensive pytest suite for PathoSim Data Infrastructure (Agent 2).

Covers:
- Biopython FASTA parsing, validation, and descriptive statistics (real SPIKE_SARS2.fasta, DNA, RNA, mixed)
- Ambiguous amino acids, alignment gaps, and malformed/empty FASTA rejection
- Header metadata extraction (SwissProt, TrEMBL, NCBI RefSeq/GenBank/GI/bracketed KV, custom)
- Deterministic canonical SHA-256 content addressing and duplicate sequence/ID detection
- SQLAlchemy immutable dataset versioning, parent lineage, no-op duplicate ingest, and structural diffing
- W3C PROV-O / RO-Crate 1.1 JSON-LD manifest validation
- Automatic ELSIG dataset_version node and DERIVED_FROM edge creation
- Idempotent seeding from real data/sequences/*.fasta
- End-to-end FastAPI router HTTP tests via TestClient
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Generator

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
SEQUENCES_DIR = REPO_ROOT / "data" / "sequences"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from db import Base, Dataset, DatasetVersion, EvidenceEdge, EvidenceNode, compile_postgresql_ddl, get_db
from data_infra import (
    ROCRATE_1_1_CONTEXT,
    compute_content_sha256,
    diff_dataset_versions,
    get_dataset_versions,
    get_version_detail,
    get_version_rocrate,
    ingest_dataset_version,
    list_datasets,
    parse_fasta_header,
    router as datasets_router,
    seed_datasets,
    validate_and_analyze_fasta,
)


@pytest.fixture()
def db_session(tmp_path: Path) -> Generator[Session, None, None]:
    """Isolated SQLite database per test so repository cache DB is never mutated."""
    db_file = tmp_path / "test_data_infra.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


class _ASGISyncAdapter:
    """Synchronous HTTP adapter over httpx.ASGITransport for FastAPI 0.104 + httpx 0.28 compatibility."""

    def __init__(self, app: FastAPI) -> None:
        self._app = app

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        async def _send() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
                follow_redirects=True,
            ) as ac:
                return await ac.request(method, url, **kwargs)

        return asyncio.run(_send())

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)


@pytest.fixture()
def client(db_session: Session) -> Generator[Any, None, None]:
    """Isolated FastAPI app mounting only the Data Infrastructure router with test DB."""
    app = FastAPI()
    app.include_router(datasets_router)

    def _override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    except TypeError:
        # Starlette 0.27 + httpx 0.28 removed `app=` kwarg from httpx.Client
        yield _ASGISyncAdapter(app)
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 1. FASTA Parsing, Validation, Alphabet Detection & Descriptive Analytics
# ---------------------------------------------------------------------------


def test_real_spike_sars2_protein_fasta_analytics() -> None:
    spike_path = SEQUENCES_DIR / "SPIKE_SARS2.fasta"
    assert spike_path.exists(), f"Missing repo FASTA: {spike_path}"
    fasta_text = spike_path.read_text(encoding="utf-8")

    res = validate_and_analyze_fasta(fasta_text, alphabet_hint="auto")
    assert res["valid"] is True
    assert res["detected_alphabet"] == "protein"
    assert res["record_count"] == 1
    assert res["duplicate_sequence_count"] == 0
    assert res["errors"] == []
    assert len(res["content_sha256"]) == 64

    rec = res["records"][0]
    assert rec["record_id"] == "sp|P0DTC2|SPIKE_SARS2"
    assert rec["accession"] == "P0DTC2"
    assert rec["database"] == "SwissProt"
    assert rec["organism"] == "Severe acute respiratory syndrome coronavirus 2"
    assert rec["gene_name"] == "S"
    assert rec["metadata_kv"]["OX"] == "2697049"
    assert rec["metadata_kv"]["PE"] == "1"
    assert rec["metadata_kv"]["SV"] == "1"
    assert rec["length"] == 1273
    assert rec["canonical_count"] == 1273
    assert rec["ambiguous_count"] == 0
    assert rec["gc_percent"] is None

    # Biopython ProtParam verified reference properties for P0DTC2 (1273 aa)
    assert 141000.0 <= rec["molecular_weight_da"] <= 141350.0
    assert 0.08 <= rec["aromaticity"] <= 0.14
    assert 30.0 <= rec["instability_index"] <= 36.0
    assert 6.0 <= rec["isoelectric_point"] <= 6.5
    assert -0.15 <= rec["gravy"] <= 0.0
    assert 4.0 <= rec["shannon_entropy"] <= 4.33
    assert abs(sum(rec["composition"].values()) - 1.0) < 1e-4

    # Summary metrics & Plotly dark obsidian theme checks
    summary = res["summary_metrics"]
    assert summary["total_residues"] == 1273
    assert summary["min_length"] == 1273
    assert summary["max_length"] == 1273
    assert summary["mean_length"] == 1273.0
    assert summary["median_length"] == 1273.0
    assert summary["mean_gc_percent"] is None
    assert summary["mean_molecular_weight_da"] == rec["molecular_weight_da"]

    figs = res["plotly_figures"]
    for fig_key in ("composition_bar", "length_histogram", "property_scatter"):
        assert fig_key in figs
        assert figs[fig_key]["layout"]["paper_bgcolor"] == "#09090B"
        assert figs[fig_key]["layout"]["plot_bgcolor"] == "#09090B"


def test_dna_fasta_gc_percent_and_ambiguous_iupac() -> None:
    # Sequence 1: 12 nt -> 6 GC + 6 AT => exact 50.0% GC, AT/GC ratio = 1.0
    # Sequence 2: 8 canonical (6 GC + 2 AT) + 2 ambiguous 'N' => exact 75.0% GC after ambiguous removal
    dna_fasta = (
        ">ref|NC_045512.2| Synthetic calibration fragment [Severe acute respiratory syndrome coronavirus 2]\n"
        "ATGCGCATATGC\n"
        ">gb|MN908947.3| GC-rich ambiguous fragment [Homo sapiens]\n"
        "GGCCGGATNN\n"
    )
    res = validate_and_analyze_fasta(dna_fasta, alphabet_hint="auto")
    assert res["valid"] is True
    assert res["detected_alphabet"] == "dna"
    assert res["record_count"] == 2

    rec1, rec2 = res["records"]
    assert rec1["alphabet"] == "dna"
    assert rec1["gc_percent"] == pytest.approx(50.0, abs=1e-4)
    assert rec1["at_au_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert rec1["ambiguous_count"] == 0
    assert rec1["molecular_weight_da"] is None
    assert rec1["gravy"] is None

    assert rec2["alphabet"] == "dna"
    assert rec2["length"] == 10
    assert rec2["canonical_count"] == 8
    assert rec2["ambiguous_count"] == 2
    assert rec2["gc_percent"] == pytest.approx(75.0, abs=1e-4)
    assert rec2["at_au_ratio"] == pytest.approx(2 / 6, abs=1e-3)

    assert res["summary_metrics"]["mean_gc_percent"] == pytest.approx(62.5, abs=1e-4)
    assert res["summary_metrics"]["mean_molecular_weight_da"] is None


def test_rna_fasta_detection_and_analytics() -> None:
    # 10 nt RNA: 4 G/C + 6 A/U => 40.0% GC, AU/GC = 1.5
    rna_fasta = ">rna_transcript_01 organism=Saccharomyces_cerevisiae gene=ACT1\nAUGCUAUUCG\n"
    res = validate_and_analyze_fasta(rna_fasta, alphabet_hint="auto")
    assert res["valid"] is True
    assert res["detected_alphabet"] == "rna"
    rec = res["records"][0]
    assert rec["alphabet"] == "rna"
    assert rec["gc_percent"] == pytest.approx(40.0, abs=1e-4)
    assert rec["at_au_ratio"] == pytest.approx(1.5, abs=1e-4)
    assert rec["organism"] == "Saccharomyces_cerevisiae"
    assert rec["gene_name"] == "ACT1"


def test_mixed_alphabet_and_hint_enforcement() -> None:
    mixed_fasta = (
        ">prot_1\nMFVFLVLLPLVSSQCVNLTTR\n"
        ">dna_1\nATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG\n"
    )
    auto_res = validate_and_analyze_fasta(mixed_fasta, alphabet_hint="auto")
    assert auto_res["valid"] is True
    assert auto_res["detected_alphabet"] == "mixed"
    assert any("Mixed biological alphabets" in w for w in auto_res["warnings"])

    # Enforcing DNA hint must reject protein characters (E, F, I, L, P, Q)
    dna_only_res = validate_and_analyze_fasta(mixed_fasta, alphabet_hint="dna")
    assert dna_only_res["valid"] is False
    assert any("invalid DNA character" in e for e in dna_only_res["errors"])

    # Enforcing RNA hint must reject DNA thymine 'T'
    dna_as_rna = validate_and_analyze_fasta(">d1\nACGTACGT\n", alphabet_hint="rna")
    assert dna_as_rna["valid"] is False
    assert any("invalid RNA character" in e for e in dna_as_rna["errors"])


@pytest.mark.parametrize(
    "bad_fasta,expected_substr",
    [
        ("", "empty"),
        ("   \n\t\n  ", "empty"),
        ("MFVFLVLLPLVSSQ\n", "expected '>' header"),
        (">\nACDEFGHIK\n", "empty header identifier"),
        (">empty_seq_record\n\n>valid_rec\nACDEFGHIK\n", "Empty sequence"),
        (">trailing_empty\n", "Empty sequence"),
        (">bad_inline\nACDE>FGHI\n", "unexpected '>'"),
        (">illegal_chars\nACDEF1234!@#\n", "illegal non-IUPAC"),
    ],
)
def test_malformed_and_empty_fasta_rejected(bad_fasta: str, expected_substr: str) -> None:
    res = validate_and_analyze_fasta(bad_fasta)
    assert res["valid"] is False
    assert res["record_count"] == 0
    assert any(expected_substr.lower() in err.lower() for err in res["errors"]), res["errors"]


def test_ambiguous_amino_acids_and_alignment_gaps_handled_with_warnings() -> None:
    fasta_text = ">prot_ambig\nACDEFG-X-BZ-U-O-HIKLM*\n"
    res = validate_and_analyze_fasta(fasta_text, alphabet_hint="protein")
    assert res["valid"] is True
    assert res["detected_alphabet"] == "protein"
    rec = res["records"][0]
    # Gaps removed -> clean seq = ACDEFGXBZUOHIKLM* (17 chars: 11 canonical + 6 ambiguous)
    assert rec["length"] == 17
    assert rec["canonical_count"] == 11
    assert rec["ambiguous_count"] == 6
    assert rec["molecular_weight_da"] is not None
    assert rec["gravy"] is not None
    assert any("alignment gap" in w.lower() for w in res["warnings"])
    assert any("excluded from Biopython ProteinAnalysis" in w for w in res["warnings"])

    # All-ambiguous protein should remain valid without crashing ProtParam
    all_x = validate_and_analyze_fasta(">all_x\nXXXXXX\n", alphabet_hint="protein")
    assert all_x["valid"] is True
    assert all_x["records"][0]["molecular_weight_da"] is None
    assert all_x["records"][0]["ambiguous_count"] == 6


# ---------------------------------------------------------------------------
# 2. Rich Header Metadata Extraction
# ---------------------------------------------------------------------------


def test_header_metadata_parsing_variants() -> None:
    sp = parse_fasta_header(
        ">sp|P0DTC2|SPIKE_SARS2 Spike glycoprotein OS=Severe acute respiratory syndrome coronavirus 2 OX=2697049 GN=S PE=1 SV=1"
    )
    assert sp["database"] == "SwissProt"
    assert sp["accession"] == "P0DTC2"
    assert sp["description"] == "Spike glycoprotein"
    assert sp["organism"] == "Severe acute respiratory syndrome coronavirus 2"
    assert sp["gene_name"] == "S"
    assert sp["metadata_kv"]["entry_name"] == "SPIKE_SARS2"

    tr = parse_fasta_header(
        ">tr|Q2N0S6|Q2N0S6_9HIV1 Envelope glycoprotein gp160 OS=Human immunodeficiency virus 1 OX=11676 GN=env PE=1 SV=1"
    )
    assert tr["database"] == "TrEMBL"
    assert tr["accession"] == "Q2N0S6"
    assert tr["organism"] == "Human immunodeficiency virus 1"
    assert tr["gene_name"] == "env"

    ref = parse_fasta_header(
        ">ref|YP_009724390.1| surface glycoprotein [Severe acute respiratory syndrome coronavirus 2]"
    )
    assert ref["database"] == "RefSeq"
    assert ref["accession"] == "YP_009724390.1"
    assert ref["description"] == "surface glycoprotein"
    assert ref["organism"] == "Severe acute respiratory syndrome coronavirus 2"

    gi_gb = parse_fasta_header(
        ">gi|1796318598|gb|QHD43416.1| surface glycoprotein [Severe acute respiratory syndrome coronavirus 2]"
    )
    assert gi_gb["database"] == "GenBank"
    assert gi_gb["accession"] == "QHD43416.1"
    assert gi_gb["metadata_kv"]["gi"] == "1796318598"
    assert gi_gb["organism"] == "Severe acute respiratory syndrome coronavirus 2"

    bracket_kv = parse_fasta_header(
        ">lcl|NC_045512.2_cds_1 [gene=ORF1ab] [protein=ORF1ab polyprotein] [organism=SARS-CoV-2]"
    )
    assert bracket_kv["database"] == "NCBI-Local"
    assert bracket_kv["gene_name"] == "ORF1ab"
    assert bracket_kv["organism"] == "SARS-CoV-2"
    assert bracket_kv["description"] == "ORF1ab polyprotein"

    custom = parse_fasta_header(
        ">lab_clone_04|organism=Escherichia_coli|gene=lacZ|batch=2026Q1 Beta-galactosidase fragment"
    )
    assert custom["database"] == "Custom"
    assert custom["accession"] == "lab_clone_04"
    assert custom["organism"] == "Escherichia_coli"
    assert custom["gene_name"] == "lacZ"
    assert custom["metadata_kv"]["batch"] == "2026Q1"
    assert custom["description"] == "Beta-galactosidase fragment"

    simple = parse_fasta_header(">A0A2Z5U3Z0_9INFA")
    assert simple["record_id"] == "A0A2Z5U3Z0_9INFA"
    assert simple["database"] == "Custom"


# ---------------------------------------------------------------------------
# 3. Deterministic SHA-256 Content Addressing & Duplicate Detection
# ---------------------------------------------------------------------------


def test_deterministic_sha256_canonicalization_and_duplicate_detection() -> None:
    fasta_a = ">seq_b\nACDEFGHIKL\nMNPQRSTVWY\n>seq_a\nMFVFLVLLPLVSSQCVNLTTR\n"
    fasta_b = ">seq_a\r\nmfvflvllplvssqcvnlttr\r\n>seq_b\r\nacdefghiklmnpqrstvwy\r\n"
    fasta_mut = ">seq_a\nMFVFLVLLPLVSSQCVNLTTA\n>seq_b\nACDEFGHIKLMNPQRSTVWY\n"

    res_a = validate_and_analyze_fasta(fasta_a)
    res_b = validate_and_analyze_fasta(fasta_b)
    res_mut = validate_and_analyze_fasta(fasta_mut)

    assert res_a["content_sha256"] == res_b["content_sha256"]
    assert res_a["content_sha256"] != res_mut["content_sha256"]
    assert res_a["content_sha256"] == compute_content_sha256(
        [("seq_a", "MFVFLVLLPLVSSQCVNLTTR"), ("seq_b", "ACDEFGHIKLMNPQRSTVWY")]
    )

    # Duplicate sequences & duplicate record IDs
    dup_fasta = (
        ">iso_1\nACDEFGHIKLMNPQRSTVWY\n"
        ">iso_2\nACDEFGHIKLMNPQRSTVWY\n"
        ">iso_1\nMFVFLVLLPLVSSQCVNLTTR\n"
    )
    dup_res = validate_and_analyze_fasta(dup_fasta)
    assert dup_res["valid"] is True
    assert dup_res["duplicate_sequence_count"] == 1
    assert any("Duplicate record_id 'iso_1'" in w for w in dup_res["warnings"])
    assert any("duplicate identical sequence" in w for w in dup_res["warnings"])


# ---------------------------------------------------------------------------
# 4. Versioning, Diffing, RO-Crate 1.1 & ELSIG Lineage Persistence
# ---------------------------------------------------------------------------


def test_multiversion_lineage_diff_rocrate_and_elsig(db_session: Session) -> None:
    v1_fasta = (
        ">sp|P00001|SEQ_ONE Alpha protein OS=Model organism GN=ALP\n"
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n"
        ">sp|P00002|SEQ_TWO Beta protein OS=Model organism GN=BET\n"
        "MFVFLVLLPLVSSQCVNLTTRTQLPPAYTNSFTRGVYYPD\n"
        ">sp|P00003|SEQ_THREE Gamma protein OS=Model organism GN=GAM\n"
        "GAVLIMFWPSTCYNQDEKRHGAVLIMFWPSTCYNQDEKRH\n"
    )
    # v2 modifies SEQ_TWO (+5 aa), removes SEQ_THREE, adds SEQ_FOUR, keeps SEQ_ONE unchanged
    v2_fasta = (
        ">sp|P00001|SEQ_ONE Alpha protein OS=Model organism GN=ALP\n"
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n"
        ">sp|P00002|SEQ_TWO Beta protein OS=Model organism GN=BET\n"
        "MFVFLVLLPLVSSQCVNLTTRTQLPPAYTNSFTRGVYYPDAAAAA\n"
        ">sp|P00004|SEQ_FOUR Delta protein OS=Model organism GN=DEL\n"
        "WWWWYYYYFFFFCCCCMMMMLLLLIIIIVVVVAAAAGGGG\n"
    )

    ing1 = ingest_dataset_version(
        db_session,
        fasta_text=v1_fasta,
        name="Synthetic Calibration Panel",
        description="Unit test protein panel",
        source_uri="https://example.org/calibration-panel",
        source_license="CC0 1.0",
        tags=["test", "calibration"],
        change_note="Initial v1 snapshot",
        source_filename="panel_v1.fasta",
    )
    assert ing1["duplicate_noop"] is False
    ds_id = ing1["dataset"]["dataset_id"]
    v1_id = ing1["version"]["version_id"]
    v1_node_id = ing1["elsig_node_id"]
    assert ing1["version"]["version_number"] == 1
    assert ing1["version"]["parent_version_id"] is None

    # No-op duplicate ingest (identical content reordered) should not mint a new version
    v1_reordered = (
        ">sp|P00003|SEQ_THREE Gamma protein OS=Model organism GN=GAM\n"
        "GAVLIMFWPSTCYNQDEKRHGAVLIMFWPSTCYNQDEKRH\n"
        ">sp|P00001|SEQ_ONE Alpha protein OS=Model organism GN=ALP\n"
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n"
        ">sp|P00002|SEQ_TWO Beta protein OS=Model organism GN=BET\n"
        "MFVFLVLLPLVSSQCVNLTTRTQLPPAYTNSFTRGVYYPD\n"
    )
    noop = ingest_dataset_version(
        db_session,
        fasta_text=v1_reordered,
        parent_dataset_id=ds_id,
        change_note="Duplicate upload",
    )
    assert noop["duplicate_noop"] is True
    assert noop["version"]["version_id"] == v1_id
    assert noop["version"]["version_number"] == 1
    assert any("No-op duplicate ingest" in w for w in noop["validation"]["warnings"])

    # Ingest v2 linked to parent dataset
    ing2 = ingest_dataset_version(
        db_session,
        fasta_text=v2_fasta,
        parent_dataset_id=ds_id,
        change_note="Updated SEQ_TWO, removed SEQ_THREE, added SEQ_FOUR",
        source_filename="panel_v2.fasta",
    )
    assert ing2["duplicate_noop"] is False
    v2_id = ing2["version"]["version_id"]
    v2_node_id = ing2["elsig_node_id"]
    assert ing2["version"]["version_number"] == 2
    assert ing2["version"]["parent_version_id"] == v1_id

    # Verify structural diff between v1 and v2
    diff = diff_dataset_versions(db_session, ds_id, v1_id, v2_id)
    assert diff["content_changed"] is True
    assert diff["added_ids"] == ["sp|P00004|SEQ_FOUR"]
    assert diff["removed_ids"] == ["sp|P00003|SEQ_THREE"]
    assert diff["unchanged_count"] == 1
    assert len(diff["modified_ids"]) == 1
    mod = diff["modified_ids"][0]
    assert mod["record_id"] == "sp|P00002|SEQ_TWO"
    assert mod["old_length"] == 40
    assert mod["new_length"] == 45
    assert mod["length_delta"] == 5
    assert mod["old_sha256"] != mod["new_sha256"]
    assert diff["metric_deltas"]["record_count"] == 0
    assert diff["metric_deltas"]["total_residues"] == 5

    # Verify RO-Crate 1.1 JSON-LD manifest for v2
    rocrate = get_version_rocrate(db_session, ds_id, v2_id)
    assert rocrate["@context"] == ROCRATE_1_1_CONTEXT
    graph_by_id = {entity["@id"]: entity for entity in rocrate["@graph"]}
    assert "ro-crate-metadata.json" in graph_by_id
    assert graph_by_id["ro-crate-metadata.json"]["conformsTo"]["@id"] == "https://w3id.org/ro/crate/1.1"
    root = graph_by_id["./"]
    assert "Dataset" in root["@type"]
    assert root["sha256"] == ing2["version"]["content_sha256"]
    assert root["license"] == "CC0 1.0"
    assert root["url"] == "https://example.org/calibration-panel"
    assert root["prov:wasDerivedFrom"]["@id"] == f"urn:pathosim:dataset:{ds_id}:version:{v1_id}"
    assert "#software-biopython" in graph_by_id
    assert "#software-pathosim-data-infra" in graph_by_id

    # Verify ELSIG persistence: both dataset_version nodes and DERIVED_FROM edge exist
    node_v1 = db_session.get(EvidenceNode, v1_node_id)
    node_v2 = db_session.get(EvidenceNode, v2_node_id)
    assert node_v1 is not None and node_v1.node_type == "dataset_version"
    assert node_v2 is not None and node_v2.node_type == "dataset_version"
    assert node_v1.artifact_ref_id == v1_id
    assert node_v2.artifact_ref_id == v2_id

    edge = db_session.execute(
        select(EvidenceEdge).where(
            EvidenceEdge.source_node_id == v2_node_id,
            EvidenceEdge.target_node_id == v1_node_id,
            EvidenceEdge.relation_type == "DERIVED_FROM",
        )
    ).scalar_one_or_none()
    assert edge is not None
    assert edge.weight == 1.0


# ---------------------------------------------------------------------------
# 5. Real Repository Seeder Idempotency & Multi-Version Lineage
# ---------------------------------------------------------------------------


def test_seeder_real_fastas_and_idempotency(db_session: Session) -> None:
    first = seed_datasets(db_session)
    assert first["seeded_datasets"] == 4
    assert first["seeded_versions"] == 5

    # Re-running seeder must be strictly idempotent
    second = seed_datasets(db_session)
    assert second["seeded_datasets"] == 0
    assert second["seeded_versions"] == 0
    assert second["skipped_versions"] == 5

    all_ds = list_datasets(db_session)
    assert len(all_ds) == 4

    panel_versions = get_dataset_versions(db_session, "public-viral-glycoprotein-panel")
    assert panel_versions["version_count"] == 2
    v1, v2 = panel_versions["versions"]
    assert v1["record_count"] == 3
    assert v2["record_count"] == 6
    assert v2["parent_version_id"] == v1["version_id"]

    diff = diff_dataset_versions(
        db_session,
        "public-viral-glycoprotein-panel",
        v1["version_id"],
        v2["version_id"],
    )
    assert diff["unchanged_count"] == 3
    assert sorted(diff["added_ids"]) == [
        "sp|Q9IH62|GLYCP_NIPAV",
        "sp|Q9IH63|FUS_NIPAV",
        "tr|Q2N0S6|Q2N0S6_9HIV1",
    ]
    assert diff["removed_ids"] == []
    assert diff["modified_ids"] == []

    # Verify all 5 versions registered as ELSIG nodes and v2 -> v1 DERIVED_FROM edge exists
    elsig_nodes = db_session.execute(
        select(EvidenceNode).where(EvidenceNode.node_type == "dataset_version")
    ).scalars().all()
    assert len(elsig_nodes) == 5

    elsig_edges = db_session.execute(
        select(EvidenceEdge).where(EvidenceEdge.relation_type == "DERIVED_FROM")
    ).scalars().all()
    assert len(elsig_edges) == 1
    assert elsig_edges[0].source_node_id == v2["elsig_node_id"]
    assert elsig_edges[0].target_node_id == v1["elsig_node_id"]


# ---------------------------------------------------------------------------
# 6. FastAPI Router End-to-End HTTP Tests
# ---------------------------------------------------------------------------


def test_fastapi_router_endpoints(client: TestClient) -> None:
    # 1. POST /validate (valid DNA)
    val_resp = client.post(
        "/api/v1/datasets/validate",
        json={"fasta_text": ">dna_probe\nATGCGCATATGC\n", "alphabet_hint": "auto"},
    )
    assert val_resp.status_code == 200
    val_data = val_resp.json()
    assert val_data["valid"] is True
    assert val_data["detected_alphabet"] == "dna"
    assert val_data["summary_metrics"]["mean_gc_percent"] == pytest.approx(50.0, abs=1e-4)

    # 2. POST /validate (malformed input)
    bad_val = client.post(
        "/api/v1/datasets/validate",
        json={"fasta_text": "NOT_A_FASTA_HEADER\nACGT\n"},
    )
    assert bad_val.status_code == 200
    assert bad_val.json()["valid"] is False
    assert len(bad_val.json()["errors"]) >= 1

    # 3. POST /ingest (malformed FASTA -> 400)
    bad_ing = client.post(
        "/api/v1/datasets/ingest",
        json={"fasta_text": "MISSING_GT\nACDEFG\n", "name": "Bad Dataset"},
    )
    assert bad_ing.status_code == 400

    # 4. POST /ingest (valid v1)
    ing1_resp = client.post(
        "/api/v1/datasets/ingest",
        json={
            "fasta_text": ">p1\nACDEFGHIKLMNPQRSTVWY\n>p2\nMFVFLVLLPLVSSQCVNLTTR\n",
            "name": "Router Test Panel",
            "source_uri": "https://www.uniprot.org/",
            "source_license": "CC BY 4.0",
            "tags": ["api-test"],
            "change_note": "v1 via HTTP",
        },
    )
    assert ing1_resp.status_code == 200
    ing1 = ing1_resp.json()
    ds_id = ing1["dataset"]["dataset_id"]
    v1_id = ing1["version"]["version_id"]
    assert ing1["elsig_node_id"].startswith("dsver_")

    # 5. POST /ingest-file (multipart upload appending v2 using real SPIKE_SARS2.fasta)
    spike_bytes = (SEQUENCES_DIR / "SPIKE_SARS2.fasta").read_bytes()
    ing2_resp = client.post(
        "/api/v1/datasets/ingest-file",
        files={"file": ("SPIKE_SARS2.fasta", spike_bytes, "text/plain")},
        data={
            "parent_dataset_id": ds_id,
            "change_note": "Uploaded SPIKE_SARS2.fasta via multipart",
            "alphabet_hint": "protein",
        },
    )
    assert ing2_resp.status_code == 200
    ing2 = ing2_resp.json()
    v2_id = ing2["version"]["version_id"]
    assert ing2["version"]["version_number"] == 2
    assert ing2["version"]["parent_version_id"] == v1_id
    assert ing2["version"]["source_filename"] == "SPIKE_SARS2.fasta"

    # 6. GET /api/v1/datasets
    list_resp = client.get("/api/v1/datasets")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["total"] == 1
    assert list_data["datasets"][0]["dataset_id"] == ds_id
    assert list_data["datasets"][0]["version_count"] == 2

    # 7. GET /api/v1/datasets/{dataset_id}/versions
    vers_resp = client.get(f"/api/v1/datasets/{ds_id}/versions")
    assert vers_resp.status_code == 200
    assert vers_resp.json()["version_count"] == 2

    # 8. GET /api/v1/datasets/{dataset_id}/versions/{version_id}
    detail_resp = client.get(f"/api/v1/datasets/{ds_id}/versions/{v2_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["record_count"] == 1
    assert detail["records"][0]["accession"] == "P0DTC2"
    assert set(detail["plotly_figures"].keys()) == {
        "composition_bar",
        "length_histogram",
        "property_scatter",
    }

    # 9. GET /api/v1/datasets/{dataset_id}/diff
    diff_resp = client.get(
        f"/api/v1/datasets/{ds_id}/diff",
        params={"from_version": v1_id, "to_version": v2_id},
    )
    assert diff_resp.status_code == 200
    diff = diff_resp.json()
    assert diff["added_ids"] == ["sp|P0DTC2|SPIKE_SARS2"]
    assert sorted(diff["removed_ids"]) == ["p1", "p2"]
    assert diff["unchanged_count"] == 0

    # 10. GET /api/v1/datasets/{dataset_id}/versions/{version_id}/rocrate
    rc_resp = client.get(f"/api/v1/datasets/{ds_id}/versions/{v2_id}/rocrate")
    assert rc_resp.status_code == 200
    rc = rc_resp.json()
    assert rc["@context"] == ROCRATE_1_1_CONTEXT
    assert any(e.get("@id") == "./" for e in rc["@graph"])

    # 11. Unknown dataset / version -> 404
    assert client.get("/api/v1/datasets/nonexistent/versions").status_code == 404
    assert client.get(f"/api/v1/datasets/{ds_id}/versions/ver_missing").status_code == 404
    assert (
        client.post(
            "/api/v1/datasets/ingest",
            json={"fasta_text": ">a\nACGT\n", "parent_dataset_id": "ds_missing"},
        ).status_code
        == 404
    )

    # 12. Invalid UTF-8 file upload -> 400
    bad_utf8 = client.post(
        "/api/v1/datasets/ingest-file",
        files={"file": ("corrupt.fasta", b"\xff\xfe\x00\x80", "application/octet-stream")},
    )
    assert bad_utf8.status_code == 400

    # 13. Shorthand version resolution ('latest', 'v1', 'v2') & slug lookup
    latest_resp = client.get("/api/v1/datasets/router-test-panel/versions/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["version_number"] == 2
    shorthand_diff = client.get(
        "/api/v1/datasets/router-test-panel/diff",
        params={"from_version": "v1", "to_version": "v2"},
    )
    assert shorthand_diff.status_code == 200
    assert shorthand_diff.json()["added_ids"] == ["sp|P0DTC2|SPIKE_SARS2"]


def test_rollback_reingest_and_slug_auto_versioning(db_session: Session) -> None:
    s1 = ">rec_a\nACDEFGHIKLMNPQRSTVWY\n"
    s2 = ">rec_a\nMFVFLVLLPLVSSQCVNLTTR\n"

    r1 = ingest_dataset_version(db_session, fasta_text=s1, name="Slug Lineage Test")
    r2 = ingest_dataset_version(db_session, fasta_text=s2, name="Slug Lineage Test")
    # Re-ingesting v1 content after v2 creates v3 (rollback) rather than mutating v1
    r3 = ingest_dataset_version(db_session, fasta_text=s1, name="Slug Lineage Test", change_note="Rollback to v1")

    assert r1["dataset"]["dataset_id"] == r2["dataset"]["dataset_id"] == r3["dataset"]["dataset_id"]
    assert r1["version"]["version_number"] == 1
    assert r2["version"]["version_number"] == 2
    assert r3["version"]["version_number"] == 3
    assert r3["duplicate_noop"] is False
    assert r3["version"]["parent_version_id"] == r2["version"]["version_id"]
    assert any("rollback" in w.lower() for w in r3["validation"]["warnings"])


def test_postgresql_ddl_compilation_includes_dataset_tables() -> None:
    ddl = "\n".join(compile_postgresql_ddl())
    assert "CREATE TABLE datasets" in ddl
    assert "CREATE TABLE dataset_versions" in ddl
    assert "JSONB" in ddl
    assert "uq_dataset_version_number" in ddl
