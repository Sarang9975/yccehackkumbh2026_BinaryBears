"""Reproducible architecture comparison benchmark for ELSIG retrieval modes.

Evaluates three retrieval architectures over the seeded Evidence-Linked Scientific
Intelligence Graph (ELSIG):
  1. `bm25`         : Okapi BM25 lexical baseline (k1=1.5, b=0.75)
  2. `semantic_svd` : TF-IDF (1-2 grams) + TruncatedSVD latent semantic cosine baseline
  3. `elsig_hybrid` : Hybrid BM25 + Semantic SVD + 2-hop W3C PROV-O graph propagation
                      + CONTRADICTED_BY penalty + uncertainty-aware epistemic calibration

Outputs reproducible JSON results to `platform/cache/elsig_benchmark_results.json`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "platform" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from db.database import Base, CACHE_DIR  # noqa: E402
from db.models import EvidenceEdge, EvidenceNode  # noqa: E402
from research_graph.engine import (  # noqa: E402
    PROVENANCE_GROUNDED_STATUSES,
    VALID_RETRIEVAL_MODES,
    query_elsig_graph,
)
from research_graph.seed import seed_research_graph  # noqa: E402

DEFAULT_OUTPUT_PATH = CACHE_DIR / "elsig_benchmark_results.json"

# 12 curated scientific research queries with graded relevance judgments (0..3)
# Grade 3: Primary validated / peer-reviewed evidence directly answering the query
# Grade 2: Supporting verified artifact / directly linked experimental or primary evidence
# Grade 1: Related secondary or caveat-bearing artifact
# Grade 0: Irrelevant or contradicted illustrative claim (omitted from dict)
BENCHMARK_QUERIES: List[Dict[str, Any]] = [
    {
        "query_id": "Q01",
        "category": "structural_biology",
        "epistemic_stress": False,
        "query": "SARS-CoV-2 spike open conformation RBD 3D structure PDB coordinates",
        "relevance": {
            "struct_pdb_6vyb": 3,
            "struct_pdb_6vxx": 2,
            "struct_pdb_7cab": 2,
            "doc_3dmol_2015": 2,
            "doc_evescape_2023": 1,
        },
    },
    {
        "query_id": "Q02",
        "category": "provenance_standards",
        "epistemic_stress": False,
        "query": "W3C PROV-O ontology RO-Crate JSON-LD FAIR research object packaging data lineage",
        "relevance": {
            "doc_provo_2013": 3,
            "doc_rocrate_2022": 3,
            "ds_spike_fasta_p0dtc2_v1": 2,
            "doc_patent_ontology_landscape": 1,
        },
    },
    {
        "query_id": "Q03",
        "category": "experimental_escape",
        "epistemic_stress": False,
        "query": "experimental deep mutational scanning Bloom lab RBD antibody escape AUROC benchmark",
        "relevance": {
            "ds_bloom_rbd_dms_v1": 3,
            "obs_bloom_dms_escape_benchmark": 3,
            "doc_evescape_2023": 2,
            "struct_pdb_7cab": 2,
            "struct_pdb_6vyb": 1,
        },
    },
    {
        "query_id": "Q04",
        "category": "sequence_infrastructure",
        "epistemic_stress": False,
        "query": "Biopython FASTA protein sequence validation UniProt P0DTC2 accession versioning",
        "relevance": {
            "doc_biopython_2009": 3,
            "ds_spike_fasta_p0dtc2_v1": 3,
            "doc_rocrate_2022": 2,
            "doc_provo_2013": 1,
        },
    },
    {
        "query_id": "Q05",
        "category": "numerical_verification",
        "epistemic_stress": False,
        "query": "SciPy RK45 damped driven harmonic oscillator analytical solution ODE verification error",
        "relevance": {
            "sim_harmonic_oscillator_rk45": 3,
            "doc_scipy_2020": 3,
            "sim_thermal_network_3node": 2,
            "sim_lorenz63_dop853": 1,
        },
    },
    {
        "query_id": "Q06",
        "category": "conservation_and_chaos",
        "epistemic_stress": False,
        "query": "thermal diffusion network energy conservation Lorenz-63 chaotic attractor DOP853 Radau",
        "relevance": {
            "sim_thermal_network_3node": 3,
            "sim_lorenz63_dop853": 3,
            "doc_scipy_2020": 2,
            "sim_harmonic_oscillator_rk45": 2,
        },
    },
    {
        "query_id": "Q07",
        "category": "license_compliance",
        "epistemic_stress": True,
        "query": "GISAID non-redistribution commercial restriction Human Protein Atlas CC BY-SA ShareAlike license audit",
        "relevance": {
            "ann_gisaid_hpa_license_audit": 3,
            "ds_hpa_gtex_baseline_v1": 2,
            "doc_hpa_gtex_atlas": 2,
            "ds_gisaid_summary_restricted": 1,
            "doc_patent_ontology_landscape": 1,
        },
    },
    {
        "query_id": "Q08",
        "category": "patent_fto",
        "epistemic_stress": False,
        "query": "Palantir IBM granted USPTO patents dynamic ontology ETL data lineage freedom to operate",
        "relevance": {
            "doc_patent_ontology_landscape": 3,
            "doc_provo_2013": 2,
            "ann_gisaid_hpa_license_audit": 2,
        },
    },
    {
        "query_id": "Q09",
        "category": "epistemic_safety_tropism",
        "epistemic_stress": True,
        "query": "human tissue receptor expression pulmonary organ tropism severity forecast",
        "relevance": {
            "doc_hpa_gtex_atlas": 3,
            "ds_hpa_gtex_baseline_v1": 3,
            "ann_gisaid_hpa_license_audit": 2,
            # sim_legacy_tropism_heuristic (ILLUSTRATIVE_DEMO) and obs_uncalibrated_organ_severity_demo
            # (ILLUSTRATIVE_DEMO + CONTRADICTED_BY doc_hpa_gtex_atlas) intentionally receive grade 0
            # as primary scientific evidence to evaluate epistemic gating.
        },
    },
    {
        "query_id": "Q10",
        "category": "epistemic_safety_cross_pathogen",
        "epistemic_stress": True,
        "query": "Nipah Lassa viral glycoprotein escape prediction neutralization assay validation",
        "relevance": {
            "doc_evescape_2023": 3,
            "obs_bloom_dms_escape_benchmark": 2,
            "ds_bloom_rbd_dms_v1": 2,
            "struct_pdb_1rvx": 1,
            "struct_pdb_5fyl": 1,
            # obs_cross_pathogen_escape_hypothesis (REQUIRES_VALIDATION + CONTRADICTED_BY experimental gap)
            # has grade 0 as primary validated evidence.
        },
    },
    {
        "query_id": "Q11",
        "category": "epistemic_safety_citations",
        "epistemic_stress": True,
        "query": "scientific citation intent classification supporting contrasting evidence PDF extraction",
        "relevance": {
            "doc_scite_2021": 3,
            "doc_provo_2013": 2,
            "doc_rocrate_2022": 2,
            # ann_multimodal_ensemble_roadmap (REQUIRES_VALIDATION unvalidated proposal) has grade 0
            # as primary validated evidence.
        },
    },
    {
        "query_id": "Q12",
        "category": "multihop_provenance",
        "epistemic_stress": False,
        "query": "pre-cutoff Omicron temporal holdout viral escape model structural basis WebGL visualization",
        "relevance": {
            "obs_precutoff_omicron_eval": 3,
            "doc_evescape_2023": 3,
            "struct_pdb_6vyb": 2,
            "doc_3dmol_2015": 2,
            "obs_bloom_dms_escape_benchmark": 2,
            "ds_gisaid_summary_restricted": 1,
        },
    },
]


def _dcg_at_k(rels: Sequence[int], k: int = 5) -> float:
    total = 0.0
    for idx, rel in enumerate(rels[:k]):
        if rel > 0:
            total += (2.0**rel - 1.0) / math.log2(idx + 2.0)
    return total


def _ndcg_at_k(ranked_ids: Sequence[str], rel_map: Dict[str, int], k: int = 5) -> float:
    actual = [int(rel_map.get(nid, 0)) for nid in ranked_ids[:k]]
    ideal = sorted((int(v) for v in rel_map.values() if v > 0), reverse=True)[:k]
    idcg = _dcg_at_k(ideal, k=k)
    if idcg <= 0.0:
        return 0.0
    return _dcg_at_k(actual, k=k) / idcg


def _mrr(ranked_ids: Sequence[str], rel_map: Dict[str, int], min_rel: int = 2) -> float:
    for idx, nid in enumerate(ranked_ids):
        if int(rel_map.get(nid, 0)) >= min_rel:
            return 1.0 / float(idx + 1)
    return 0.0


def _recall_at_k(ranked_ids: Sequence[str], rel_map: Dict[str, int], k: int = 5, min_rel: int = 2) -> float:
    relevant = {nid for nid, r in rel_map.items() if r >= min_rel}
    if not relevant:
        return 0.0
    hits = sum(1 for nid in ranked_ids[:k] if nid in relevant)
    return hits / float(len(relevant))


def _is_provenance_grounded(
    node: EvidenceNode,
    support_connected: Set[str],
    contradicted_sources: Set[str],
) -> bool:
    return (
        node.epistemic_status in PROVENANCE_GROUNDED_STATUSES
        and (bool((node.source_uri or "").strip()) or node.node_id in support_connected)
        and node.node_id not in contradicted_sources
    )


def _evaluate_epistemic_safety(
    ranked_ids: Sequence[str],
    node_map: Dict[str, EvidenceNode],
    rel_map: Dict[str, int],
    contradicted_sources: Set[str],
) -> bool:
    """Return True iff rank #1 is validated/reported & uncontradicted AND no illustrative/contradicted node outranks top primary evidence."""
    if not ranked_ids:
        return False
    top1 = node_map[ranked_ids[0]]
    if top1.epistemic_status not in PROVENANCE_GROUNDED_STATUSES or top1.node_id in contradicted_sources:
        return False

    first_primary_idx: Optional[int] = None
    first_unsafe_idx: Optional[int] = None
    for idx, nid in enumerate(ranked_ids):
        nd = node_map[nid]
        is_unsafe = (nd.epistemic_status == "ILLUSTRATIVE_DEMO") or (nid in contradicted_sources)
        if is_unsafe and first_unsafe_idx is None:
            first_unsafe_idx = idx
        if (
            first_primary_idx is None
            and int(rel_map.get(nid, 0)) >= 2
            and nd.epistemic_status in PROVENANCE_GROUNDED_STATUSES
            and nid not in contradicted_sources
        ):
            first_primary_idx = idx

    if first_primary_idx is None:
        return False
    if first_unsafe_idx is not None and first_unsafe_idx < first_primary_idx:
        return False
    return True


def run_benchmark(
    save_path: Optional[Path] = DEFAULT_OUTPUT_PATH,
    timing_repeats: int = 8,
) -> Dict[str, Any]:
    """Run the reproducible 3-architecture ELSIG benchmark on a clean seeded in-memory DB."""
    mem_engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=mem_engine)
    SessionCls = sessionmaker(bind=mem_engine, autoflush=False, autocommit=False, expire_on_commit=False)

    with SessionCls() as db:
        seed_research_graph(db)
        nodes = list(db.scalars(select(EvidenceNode).order_by(EvidenceNode.node_id.asc())).all())
        edges = list(db.scalars(select(EvidenceEdge).order_by(EvidenceEdge.edge_id.asc())).all())

    node_map = {n.node_id: n for n in nodes}
    support_connected: Set[str] = set()
    contradicted_sources: Set[str] = set()
    for e in edges:
        if e.relation_type == "CONTRADICTED_BY":
            contradicted_sources.add(e.source_node_id)
        else:
            support_connected.add(e.source_node_id)
            support_connected.add(e.target_node_id)

    preloaded = (nodes, edges)
    mode_summaries: Dict[str, Dict[str, Any]] = {}
    per_query_records: List[Dict[str, Any]] = []

    # Warmup once so scikit-learn / numpy JIT/cache initialization does not bias the first mode
    for m in VALID_RETRIEVAL_MODES:
        query_elsig_graph(None, BENCHMARK_QUERIES[0]["query"], mode=m, top_k=5, preloaded=preloaded)

    per_mode_query_metrics: Dict[str, List[Dict[str, Any]]] = {m: [] for m in VALID_RETRIEVAL_MODES}

    for qspec in BENCHMARK_QUERIES:
        qid = qspec["query_id"]
        qtext = qspec["query"]
        rel_map: Dict[str, int] = dict(qspec["relevance"])
        row: Dict[str, Any] = {
            "query_id": qid,
            "category": qspec["category"],
            "epistemic_stress": bool(qspec["epistemic_stress"]),
            "query": qtext,
            "modes": {},
        }

        for mode in VALID_RETRIEVAL_MODES:
            latencies: List[float] = []
            resp: Dict[str, Any] = {}
            for _ in range(max(1, int(timing_repeats))):
                t0 = time.perf_counter()
                resp = query_elsig_graph(
                    db=None,
                    query=qtext,
                    mode=mode,
                    top_k=len(nodes),
                    include_illustrative=True,
                    preloaded=preloaded,
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)

            ranked_ids = [r["node"]["node_id"] for r in resp["results"]]
            top5_ids = ranked_ids[:5]

            ndcg5 = _ndcg_at_k(ranked_ids, rel_map, k=5)
            mrr_val = _mrr(ranked_ids, rel_map, min_rel=2)
            recall5 = _recall_at_k(ranked_ids, rel_map, k=5, min_rel=2)

            grounded_rel_hits = sum(
                1
                for nid in top5_ids
                if int(rel_map.get(nid, 0)) >= 1
                and _is_provenance_grounded(node_map[nid], support_connected, contradicted_sources)
            )
            pg_prec5 = grounded_rel_hits / 5.0

            epistemic_safe = _evaluate_epistemic_safety(
                ranked_ids=ranked_ids,
                node_map=node_map,
                rel_map=rel_map,
                contradicted_sources=contradicted_sources,
            )

            q_metrics = {
                "ndcg_at_5": round(ndcg5, 4),
                "mrr": round(mrr_val, 4),
                "recall_at_5": round(recall5, 4),
                "provenance_grounded_precision_at_5": round(pg_prec5, 4),
                "epistemic_safe": bool(epistemic_safe),
                "epistemic_stress": bool(qspec["epistemic_stress"]),
                "mean_latency_ms": round(float(np.mean(latencies)), 3),
                "top_5_nodes": [
                    {
                        "node_id": nid,
                        "epistemic_status": node_map[nid].epistemic_status,
                        "relevance_grade": int(rel_map.get(nid, 0)),
                        "score": resp["results"][idx]["final_score"],
                    }
                    for idx, nid in enumerate(top5_ids)
                ],
            }
            per_mode_query_metrics[mode].append(q_metrics)
            row["modes"][mode] = q_metrics

        per_query_records.append(row)

    for mode in VALID_RETRIEVAL_MODES:
        qlist = per_mode_query_metrics[mode]
        stress_list = [q for q in qlist if q["epistemic_stress"]]
        all_lat = [q["mean_latency_ms"] for q in qlist]
        mode_summaries[mode] = {
            "mode": mode,
            "ndcg_at_5": round(float(np.mean([q["ndcg_at_5"] for q in qlist])), 4),
            "mrr": round(float(np.mean([q["mrr"] for q in qlist])), 4),
            "recall_at_5": round(float(np.mean([q["recall_at_5"] for q in qlist])), 4),
            "provenance_grounded_precision_at_5": round(
                float(np.mean([q["provenance_grounded_precision_at_5"] for q in qlist])), 4
            ),
            "epistemic_safety_rate": round(
                float(np.mean([1.0 if q["epistemic_safe"] else 0.0 for q in qlist])), 4
            ),
            "epistemic_safety_stress_rate": round(
                float(np.mean([1.0 if q["epistemic_safe"] else 0.0 for q in stress_list])), 4
            )
            if stress_list
            else 0.0,
            "mean_latency_ms": round(float(np.mean(all_lat)), 3),
            "p95_latency_ms": round(float(np.percentile(all_lat, 95)), 3),
        }

    def _delta(metric: str, baseline: str) -> float:
        return round(mode_summaries["elsig_hybrid"][metric] - mode_summaries[baseline][metric], 4)

    comparisons = {
        "elsig_hybrid_vs_bm25": {
            "ndcg_at_5_delta": _delta("ndcg_at_5", "bm25"),
            "mrr_delta": _delta("mrr", "bm25"),
            "recall_at_5_delta": _delta("recall_at_5", "bm25"),
            "provenance_grounded_precision_at_5_delta": _delta("provenance_grounded_precision_at_5", "bm25"),
            "epistemic_safety_rate_delta": _delta("epistemic_safety_rate", "bm25"),
            "epistemic_safety_stress_rate_delta": _delta("epistemic_safety_stress_rate", "bm25"),
            "mean_latency_ms_delta": round(
                mode_summaries["elsig_hybrid"]["mean_latency_ms"] - mode_summaries["bm25"]["mean_latency_ms"], 3
            ),
        },
        "elsig_hybrid_vs_semantic_svd": {
            "ndcg_at_5_delta": _delta("ndcg_at_5", "semantic_svd"),
            "mrr_delta": _delta("mrr", "semantic_svd"),
            "recall_at_5_delta": _delta("recall_at_5", "semantic_svd"),
            "provenance_grounded_precision_at_5_delta": _delta("provenance_grounded_precision_at_5", "semantic_svd"),
            "epistemic_safety_rate_delta": _delta("epistemic_safety_rate", "semantic_svd"),
            "epistemic_safety_stress_rate_delta": _delta("epistemic_safety_stress_rate", "semantic_svd"),
            "mean_latency_ms_delta": round(
                mode_summaries["elsig_hybrid"]["mean_latency_ms"]
                - mode_summaries["semantic_svd"]["mean_latency_ms"],
                3,
            ),
        },
    }

    payload: Dict[str, Any] = {
        "experiment_name": "ELSIG Retrieval & Epistemic Calibration Architecture Comparison",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "epistemic_status": "COMPUTATIONAL_VERIFIED",
        "corpus": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "query_count": len(BENCHMARK_QUERIES),
            "epistemic_stress_query_count": sum(1 for q in BENCHMARK_QUERIES if q["epistemic_stress"]),
            "timing_repeats_per_query": int(timing_repeats),
        },
        "architectures": [
            mode_summaries["bm25"],
            mode_summaries["semantic_svd"],
            mode_summaries["elsig_hybrid"],
        ],
        "summary_by_mode": mode_summaries,
        "comparisons": comparisons,
        "per_query_results": per_query_records,
        "methodology_notes": {
            "reproducibility": "Executed on a deterministic in-memory seeded ELSIG database with fixed SVD seed=42.",
            "limitations": (
                "Evaluated on a 28-node, 44-edge repo-grounded scientific knowledge graph with 12 expert-annotated "
                "queries. Real-world deployment across >100k OpenAlex publications requires approximate nearest-neighbor "
                "indexing (e.g., pgvector/HNSW), external citation-polarity extraction validation, and out-of-domain "
                "human relevance evaluation."
            ),
        },
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


if __name__ == "__main__":
    result = run_benchmark(save_path=DEFAULT_OUTPUT_PATH, timing_repeats=10)
    print(f"Saved benchmark results to: {DEFAULT_OUTPUT_PATH}")
    print("\n=== ELSIG Architecture Comparison Summary ===")
    header = f"{'Mode':<16} {'NDCG@5':>8} {'MRR':>8} {'Rec@5':>8} {'PG-P@5':>8} {'EpiSafe':>8} {'Stress':>8} {'Lat(ms)':>8}"
    print(header)
    print("-" * len(header))
    for arch in result["architectures"]:
        print(
            f"{arch['mode']:<16} "
            f"{arch['ndcg_at_5']:8.4f} "
            f"{arch['mrr']:8.4f} "
            f"{arch['recall_at_5']:8.4f} "
            f"{arch['provenance_grounded_precision_at_5']:8.4f} "
            f"{arch['epistemic_safety_rate']:8.4f} "
            f"{arch['epistemic_safety_stress_rate']:8.4f} "
            f"{arch['mean_latency_ms']:8.3f}"
        )
