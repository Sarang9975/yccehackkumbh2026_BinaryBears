"""Core ELSIG provenance lineage traversal and 3-mode retrieval engine (BM25, Semantic SVD, ELSIG Hybrid)."""
from __future__ import annotations

import math
import re
import time
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sqlalchemy import select
from sqlalchemy.orm import Session

from db.models import EvidenceEdge, EvidenceNode, VerifiedReference

VALID_RETRIEVAL_MODES = ("bm25", "semantic_svd", "elsig_hybrid")

EPISTEMIC_BASE_MULTIPLIER: Dict[str, float] = {
    "EXPERIMENTAL_VALIDATED": 1.00,
    "COMPUTATIONAL_VERIFIED": 0.98,
    "LITERATURE_REPORTED": 0.92,
    "REQUIRES_VALIDATION": 0.68,
    "ILLUSTRATIVE_DEMO": 0.45,
}

PROVENANCE_GROUNDED_STATUSES = {
    "EXPERIMENTAL_VALIDATED",
    "COMPUTATIONAL_VERIFIED",
    "LITERATURE_REPORTED",
}

POSITIVE_RELATION_WEIGHTS: Dict[str, float] = {
    "SUPPORTED_BY": 1.00,
    "DERIVED_FROM": 0.95,
    "USES_DATASET": 0.92,
    "USES_STRUCTURE": 0.92,
    "GENERATED_BY_SIMULATION": 0.90,
    "CITES": 0.85,
    "ANNOTATES": 0.75,
}

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in",
    "into", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
    "using", "via", "was", "were", "with",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def serialize_node(node: EvidenceNode) -> Dict[str, Any]:
    """Serialize an EvidenceNode ORM row to the OpenAPI v1 contract shape."""
    return {
        "node_id": node.node_id,
        "node_type": node.node_type,
        "title": node.title,
        "summary": node.summary,
        "epistemic_status": node.epistemic_status,
        "confidence": round(float(node.confidence), 4),
        "uncertainty": round(float(node.uncertainty), 4),
        "source_uri": node.source_uri,
        "citation_key": node.citation_key,
        "license": node.license,
        "artifact_ref_id": node.artifact_ref_id,
        "metadata": dict(node.metadata_json or {}),
        "created_at": node.created_at.isoformat() if node.created_at else "",
    }


def serialize_edge(edge: EvidenceEdge) -> Dict[str, Any]:
    """Serialize an EvidenceEdge ORM row to the OpenAPI v1 contract shape."""
    return {
        "edge_id": edge.edge_id,
        "source_node_id": edge.source_node_id,
        "target_node_id": edge.target_node_id,
        "relation_type": edge.relation_type,
        "weight": round(float(edge.weight), 4),
        "rationale": edge.rationale,
        "created_at": edge.created_at.isoformat() if edge.created_at else "",
    }


def serialize_reference(ref: VerifiedReference) -> Dict[str, Any]:
    """Serialize a VerifiedReference ORM row."""
    return {
        "ref_id": ref.ref_id,
        "category": ref.category,
        "title": ref.title,
        "authors_or_org": ref.authors_or_org,
        "year": ref.year,
        "identifier": ref.identifier,
        "url": ref.url,
        "license": ref.license,
        "commercial_use_status": ref.commercial_use_status,
        "notes": ref.notes,
        "verified_at": ref.verified_at,
    }


def compute_epistemic_multiplier(epistemic_status: str, confidence: float) -> float:
    """Compute uncertainty-aware epistemic calibration multiplier in [0, 1]."""
    base = EPISTEMIC_BASE_MULTIPLIER.get(epistemic_status, 0.65)
    conf = max(0.0, min(1.0, float(confidence)))
    return float(base * (0.5 + 0.5 * conf))


def _flatten_metadata_values(obj: Any) -> List[str]:
    out: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            out.extend(_flatten_metadata_values(v))
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            out.extend(_flatten_metadata_values(item))
    elif obj is not None and not isinstance(obj, bool):
        out.append(str(obj))
    return out


def build_node_document_text(node: EvidenceNode) -> str:
    """Construct the indexed text representation for an ELSIG node."""
    meta_tokens = " ".join(_flatten_metadata_values(node.metadata_json or {}))
    parts = [
        node.title,
        node.title,  # Upweight title terms mildly
        node.summary,
        node.citation_key,
        node.node_type.replace("_", " "),
        node.license,
        meta_tokens,
    ]
    return " ".join(p for p in parts if p)


def tokenize_scientific(text: str) -> List[str]:
    """Tokenize scientific text preserving compound identifiers (e.g. prov-o, 6vyb, rk45) and sub-parts."""
    raw = _TOKEN_RE.findall((text or "").lower())
    tokens: List[str] = []
    for tok in raw:
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        # Also index sub-tokens split on hyphens/underscores/dots for robust lexical recall
        if any(sep in tok for sep in ("-", "_", ".")):
            for sub in re.split(r"[-_.]", tok):
                if len(sub) >= 2 and sub not in _STOPWORDS and sub != tok:
                    tokens.append(sub)
    return tokens


def compute_graph_stats(
    nodes: Sequence[EvidenceNode],
    edges: Sequence[EvidenceEdge],
) -> Dict[str, Any]:
    """Compute summary statistics for GET /api/v1/graph/overview."""
    by_type: Dict[str, int] = {}
    by_status: Dict[str, int] = {}
    for n in nodes:
        by_type[n.node_type] = by_type.get(n.node_type, 0) + 1
        by_status[n.epistemic_status] = by_status.get(n.epistemic_status, 0) + 1

    support_connected: Set[str] = set()
    contradicted_sources: Set[str] = set()
    for e in edges:
        if e.relation_type == "CONTRADICTED_BY":
            contradicted_sources.add(e.source_node_id)
        else:
            support_connected.add(e.source_node_id)
            support_connected.add(e.target_node_id)

    grounded = 0
    for n in nodes:
        is_trusted_status = n.epistemic_status in PROVENANCE_GROUNDED_STATUSES
        has_provenance = bool((n.source_uri or "").strip()) or (n.node_id in support_connected)
        not_contradicted = n.node_id not in contradicted_sources
        if is_trusted_status and has_provenance and not_contradicted:
            grounded += 1

    node_count = len(nodes)
    mean_conf = float(np.mean([n.confidence for n in nodes])) if node_count else 0.0
    grounded_ratio = (grounded / node_count) if node_count else 0.0

    return {
        "node_count": node_count,
        "edge_count": len(edges),
        "by_type": by_type,
        "by_epistemic_status": by_status,
        "provenance_grounded_ratio": round(grounded_ratio, 4),
        "mean_confidence": round(mean_conf, 4),
    }


def _load_graph(db: Session) -> Tuple[List[EvidenceNode], List[EvidenceEdge]]:
    nodes = list(db.scalars(select(EvidenceNode).order_by(EvidenceNode.node_id.asc())).all())
    edges = list(db.scalars(select(EvidenceEdge).order_by(EvidenceEdge.edge_id.asc())).all())
    return nodes, edges


def get_node_lineage(
    db: Session,
    node_id: str,
    depth: int = 2,
) -> Optional[Dict[str, Any]]:
    """Traverse multi-hop W3C PROV-O upstream & downstream lineage with confidence propagation & epistemic warnings."""
    depth = max(1, min(6, int(depth)))
    nodes, edges = _load_graph(db)
    node_map: Dict[str, EvidenceNode] = {n.node_id: n for n in nodes}
    if node_id not in node_map:
        return None

    root = node_map[node_id]

    outgoing: Dict[str, List[EvidenceEdge]] = {nid: [] for nid in node_map}
    incoming: Dict[str, List[EvidenceEdge]] = {nid: [] for nid in node_map}
    for e in edges:
        if e.source_node_id in outgoing and e.target_node_id in incoming:
            outgoing[e.source_node_id].append(e)
            incoming[e.target_node_id].append(e)

    # Upstream BFS: follow outgoing edges (what root depends on / derives from / uses / is supported or contradicted by)
    upstream_hops: Dict[str, int] = {}
    upstream_edges: Dict[str, EvidenceEdge] = {}
    q_up: deque[Tuple[str, int]] = deque([(node_id, 0)])
    visited_up: Set[str] = {node_id}
    while q_up:
        curr, h = q_up.popleft()
        if h >= depth:
            continue
        for e in outgoing.get(curr, []):
            upstream_edges[e.edge_id] = e
            nxt = e.target_node_id
            if nxt not in visited_up:
                visited_up.add(nxt)
                upstream_hops[nxt] = h + 1
                q_up.append((nxt, h + 1))

    # Downstream BFS: follow incoming edges (what derives from / cites / uses / annotates root)
    downstream_hops: Dict[str, int] = {}
    downstream_edges: Dict[str, EvidenceEdge] = {}
    q_dn: deque[Tuple[str, int]] = deque([(node_id, 0)])
    visited_dn: Set[str] = {node_id}
    while q_dn:
        curr, h = q_dn.popleft()
        if h >= depth:
            continue
        for e in incoming.get(curr, []):
            downstream_edges[e.edge_id] = e
            prev = e.source_node_id
            if prev not in visited_dn:
                visited_dn.add(prev)
                downstream_hops[prev] = h + 1
                q_dn.append((prev, h + 1))

    all_traversed_edges: Dict[str, EvidenceEdge] = {**upstream_edges, **downstream_edges}

    # Propagated confidence & epistemic warnings
    warnings: List[str] = []
    root_eff = float(root.confidence) * EPISTEMIC_BASE_MULTIPLIER.get(root.epistemic_status, 0.7)
    prop_conf = root_eff

    if root.epistemic_status == "ILLUSTRATIVE_DEMO":
        warnings.append(
            f"Root node '{root.node_id}' is marked ILLUSTRATIVE_DEMO (confidence={root.confidence:.2f}); "
            "do not present outputs as experimentally validated findings."
        )
    elif root.epistemic_status == "REQUIRES_VALIDATION":
        warnings.append(
            f"Root node '{root.node_id}' is marked REQUIRES_VALIDATION (confidence={root.confidence:.2f}); "
            "external prospective validation is required."
        )

    # Check license warnings on root
    root_lic_lower = (root.license or "").lower()
    if "gisaid" in root_lic_lower:
        warnings.append(
            f"License Governance Warning: '{root.node_id}' references GISAID-restricted data "
            "(strict non-redistribution and commercial restriction under GISAID DAA)."
        )
    if "by-sa" in root_lic_lower or "sharealike" in root_lic_lower:
        warnings.append(
            f"License Governance Warning: '{root.node_id}' carries CC BY-SA ShareAlike obligations on derivative tables."
        )

    # Identify direct and upstream CONTRADICTED_BY edges
    contradiction_targets_of_root: Set[str] = set()
    for e in upstream_edges.values():
        if e.relation_type == "CONTRADICTED_BY":
            tgt = node_map[e.target_node_id]
            src = node_map[e.source_node_id]
            if e.source_node_id == node_id:
                contradiction_targets_of_root.add(e.target_node_id)
                prop_conf *= max(0.35, 1.0 - 0.40 * float(e.weight))
                warnings.append(
                    f"Direct Contradiction: '{src.node_id}' is CONTRADICTED_BY '{tgt.node_id}' "
                    f"({tgt.title}): {e.rationale}"
                )
            else:
                prop_conf *= max(0.65, 1.0 - 0.18 * float(e.weight))
                warnings.append(
                    f"Upstream Contradiction: dependency '{src.node_id}' is CONTRADICTED_BY '{tgt.node_id}': "
                    f"{e.rationale}"
                )

    # Attenuate confidence based on weak upstream dependencies (excluding refuting nodes on CONTRADICTED_BY edges)
    weakest_attenuation = 1.0
    for up_id, hop in sorted(upstream_hops.items(), key=lambda kv: (kv[1], kv[0])):
        if up_id in contradiction_targets_of_root:
            continue
        up_node = node_map[up_id]
        up_eff = float(up_node.confidence) * EPISTEMIC_BASE_MULTIPLIER.get(up_node.epistemic_status, 0.7)

        if up_node.epistemic_status == "ILLUSTRATIVE_DEMO":
            warnings.append(
                f"Upstream Epistemic Warning (hop {hop}): depends on ILLUSTRATIVE_DEMO node "
                f"'{up_node.node_id}' ({up_node.title})."
            )
        elif up_node.epistemic_status == "REQUIRES_VALIDATION":
            warnings.append(
                f"Upstream Validation Gap (hop {hop}): depends on REQUIRES_VALIDATION node "
                f"'{up_node.node_id}' ({up_node.title})."
            )
        elif up_node.confidence < 0.60:
            warnings.append(
                f"Low-Confidence Dependency (hop {hop}): upstream node '{up_node.node_id}' has "
                f"confidence={up_node.confidence:.2f}."
            )

        up_lic_lower = (up_node.license or "").lower()
        if "gisaid" in up_lic_lower:
            warnings.append(
                f"Upstream License Blocker (hop {hop}): '{up_node.node_id}' is governed by GISAID DAA "
                "(commercial use & redistribution prohibited)."
            )
        if "by-sa" in up_lic_lower or "sharealike" in up_lic_lower:
            warnings.append(
                f"Upstream Copyleft Notice (hop {hop}): '{up_node.node_id}' uses CC BY-SA ShareAlike license."
            )

        if up_eff < root_eff:
            hop_decay = 0.85 ** (hop - 1)
            gap = root_eff - up_eff
            factor = max(0.35, 1.0 - hop_decay * gap * 0.65)
            weakest_attenuation = min(weakest_attenuation, factor)

    prop_conf = max(0.0, min(1.0, prop_conf * weakest_attenuation))

    # Deduplicate warnings preserving order
    dedup_warnings = list(dict.fromkeys(warnings))

    upstream_serialized = []
    for uid, hop in sorted(upstream_hops.items(), key=lambda kv: (kv[1], kv[0])):
        item = serialize_node(node_map[uid])
        item["hop_distance"] = hop
        upstream_serialized.append(item)

    downstream_serialized = []
    for did, hop in sorted(downstream_hops.items(), key=lambda kv: (kv[1], kv[0])):
        item = serialize_node(node_map[did])
        item["hop_distance"] = hop
        downstream_serialized.append(item)

    return {
        "root_node": serialize_node(root),
        "upstream_nodes": upstream_serialized,
        "downstream_nodes": downstream_serialized,
        "edges": [serialize_edge(e) for e in sorted(all_traversed_edges.values(), key=lambda x: x.edge_id)],
        "propagated_confidence": round(prop_conf, 4),
        "epistemic_warnings": dedup_warnings,
    }


def _score_bm25(
    query_tokens: List[str],
    doc_tokens_list: List[List[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Compute Okapi BM25 scores normalized to [0, 1]."""
    n_docs = len(doc_tokens_list)
    if n_docs == 0 or not query_tokens:
        return np.zeros(n_docs, dtype=np.float64)

    doc_lens = np.array([len(d) for d in doc_tokens_list], dtype=np.float64)
    avgdl = float(np.mean(doc_lens)) if n_docs > 0 else 1.0
    avgdl = max(avgdl, 1.0)

    term_freqs = [Counter(d) for d in doc_tokens_list]
    doc_freq: Counter[str] = Counter()
    for tf in term_freqs:
        for term in tf.keys():
            doc_freq[term] += 1

    scores = np.zeros(n_docs, dtype=np.float64)
    unique_q = list(dict.fromkeys(query_tokens))
    for term in unique_q:
        df = doc_freq.get(term, 0)
        if df == 0:
            continue
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for idx, tf in enumerate(term_freqs):
            f = tf.get(term, 0)
            if f == 0:
                continue
            denom = f + k1 * (1.0 - b + b * (doc_lens[idx] / avgdl))
            scores[idx] += idf * (f * (k1 + 1.0) / max(denom, 1e-9))

    max_s = float(np.max(scores))
    if max_s > 0.0:
        scores = scores / max_s
    return scores


def _score_semantic_svd(
    query_text: str,
    corpus_texts: List[str],
) -> np.ndarray:
    """Compute TF-IDF (1-2 grams) + TruncatedSVD latent semantic cosine similarity in [0, 1]."""
    n_docs = len(corpus_texts)
    if n_docs == 0 or not (query_text or "").strip():
        return np.zeros(n_docs, dtype=np.float64)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9._-]*\b",
    )
    tfidf_docs = vectorizer.fit_transform(corpus_texts)
    tfidf_q = vectorizer.transform([query_text])

    n_features = tfidf_docs.shape[1]
    if n_docs >= 4 and n_features >= 4:
        n_comp = min(18, n_docs - 1, n_features - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        doc_vecs = svd.fit_transform(tfidf_docs)
        q_vec = svd.transform(tfidf_q)[0]
    else:
        doc_vecs = tfidf_docs.toarray()
        q_vec = tfidf_q.toarray()[0]

    q_norm = float(np.linalg.norm(q_vec))
    if q_norm < 1e-12:
        return np.zeros(n_docs, dtype=np.float64)

    doc_norms = np.linalg.norm(doc_vecs, axis=1)
    denom = np.maximum(doc_norms * q_norm, 1e-12)
    sims = (doc_vecs @ q_vec) / denom
    sims = np.clip(sims, 0.0, 1.0)

    # Normalize gently only if max similarity > 0 so scale aligns with [0, 1] without distorting flat zeros
    max_sim = float(np.max(sims))
    if max_sim > 0.0:
        sims = sims / max_sim
    return sims


def _compute_graph_propagation_and_penalties(
    nodes: Sequence[EvidenceNode],
    edges: Sequence[EvidenceEdge],
    base_relevance: np.ndarray,
    epistemic_mults: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run 2-hop provenance-weighted graph propagation (NetworkX) and compute CONTRADICTED_BY penalties."""
    n = len(nodes)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    idx_by_id = {node.node_id: i for i, node in enumerate(nodes)}
    g = nx.DiGraph()
    for node in nodes:
        g.add_node(node.node_id)

    contra_penalties = np.zeros(n, dtype=np.float64)

    for e in edges:
        src_i = idx_by_id.get(e.source_node_id)
        tgt_i = idx_by_id.get(e.target_node_id)
        if src_i is None or tgt_i is None:
            continue

        if e.relation_type == "CONTRADICTED_BY":
            # source node is contradicted by target node
            contra_penalties[src_i] += 0.40 * float(e.weight) * float(epistemic_mults[tgt_i])
            continue

        rel_mult = POSITIVE_RELATION_WEIGHTS.get(e.relation_type, 0.80)
        w = float(e.weight) * rel_mult

        # Forward provenance credit: dependent node (source) transfers credit to primary evidence (target)
        fwd_w = w * 0.90 * float(epistemic_mults[tgt_i])
        if g.has_edge(e.source_node_id, e.target_node_id):
            g[e.source_node_id][e.target_node_id]["weight"] += fwd_w
        else:
            g.add_edge(e.source_node_id, e.target_node_id, weight=fwd_w)

        # Reverse confirmatory reinforcement: primary evidence (target) supports derived observation (source)
        # scaled by target's epistemic credibility so illustrative parents never boost claims
        rev_w = w * 0.45 * float(epistemic_mults[tgt_i]) * float(epistemic_mults[src_i])
        if g.has_edge(e.target_node_id, e.source_node_id):
            g[e.target_node_id][e.source_node_id]["weight"] += rev_w
        else:
            g.add_edge(e.target_node_id, e.source_node_id, weight=rev_w)

    contra_penalties = np.clip(contra_penalties, 0.0, 0.65)

    # Build row-normalized transition matrix M where M[u, v] = probability of flowing from u to v
    trans = np.zeros((n, n), dtype=np.float64)
    for u, v, data in g.edges(data=True):
        ui, vi = idx_by_id[u], idx_by_id[v]
        trans[ui, vi] = float(data.get("weight", 0.0))

    row_sums = trans.sum(axis=1, keepdims=True)
    nonzero_rows = row_sums[:, 0] > 1e-12
    trans[nonzero_rows] = trans[nonzero_rows] / row_sums[nonzero_rows]

    # Seed vector weighted by epistemic credibility of the source node
    seed_vec = base_relevance * epistemic_mults
    hop1 = trans.T @ seed_vec
    hop2 = trans.T @ hop1
    prop = 0.72 * hop1 + 0.28 * hop2

    max_p = float(np.max(prop))
    if max_p > 1e-12:
        prop = prop / max_p

    return prop, contra_penalties


def query_elsig_graph(
    db: Optional[Session],
    query: str,
    mode: str = "elsig_hybrid",
    top_k: int = 8,
    include_illustrative: bool = True,
    preloaded: Optional[Tuple[Sequence[EvidenceNode], Sequence[EvidenceEdge]]] = None,
) -> Dict[str, Any]:
    """Execute retrieval over ELSIG nodes using `bm25`, `semantic_svd`, or `elsig_hybrid`."""
    if mode not in VALID_RETRIEVAL_MODES:
        raise ValueError(f"Unsupported mode {mode!r}. Expected one of {VALID_RETRIEVAL_MODES}.")

    t0 = time.perf_counter()
    if preloaded is not None:
        nodes = list(preloaded[0])
        edges = list(preloaded[1])
    elif db is not None:
        nodes, edges = _load_graph(db)
    else:
        nodes, edges = [], []

    n = len(nodes)
    if n == 0:
        return {
            "query": query,
            "mode": mode,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "results": [],
        }

    node_map = {nd.node_id: nd for nd in nodes}
    corpus_texts = [build_node_document_text(nd) for nd in nodes]

    zeros = np.zeros(n, dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)

    if mode == "bm25":
        doc_tokens = [tokenize_scientific(txt) for txt in corpus_texts]
        q_tokens = tokenize_scientific(query)
        bm25_scores = _score_bm25(q_tokens, doc_tokens)
        svd_scores = zeros
        graph_prop = zeros
        epistemic_mults = ones
        contra_penalties = zeros
        final_scores = bm25_scores
    elif mode == "semantic_svd":
        bm25_scores = zeros
        svd_scores = _score_semantic_svd(query, corpus_texts)
        graph_prop = zeros
        epistemic_mults = ones
        contra_penalties = zeros
        final_scores = svd_scores
    else:
        doc_tokens = [tokenize_scientific(txt) for txt in corpus_texts]
        q_tokens = tokenize_scientific(query)
        bm25_scores = _score_bm25(q_tokens, doc_tokens)
        svd_scores = _score_semantic_svd(query, corpus_texts)
        epistemic_mults = np.array(
            [compute_epistemic_multiplier(nd.epistemic_status, nd.confidence) for nd in nodes],
            dtype=np.float64,
        )
        base_rel = 0.55 * bm25_scores + 0.45 * svd_scores
        graph_prop, contra_penalties = _compute_graph_propagation_and_penalties(
            nodes, edges, base_rel, epistemic_mults
        )
        combined = 0.44 * bm25_scores + 0.28 * svd_scores + 0.28 * graph_prop
        final_scores = combined * epistemic_mults * (1.0 - contra_penalties)

    # Pre-index neighbors for transparent provenance explanations in response
    supporting_map: Dict[str, List[Dict[str, Any]]] = {nd.node_id: [] for nd in nodes}
    contradicting_map: Dict[str, List[Dict[str, Any]]] = {nd.node_id: [] for nd in nodes}
    for e in edges:
        src = node_map.get(e.source_node_id)
        tgt = node_map.get(e.target_node_id)
        if src is None or tgt is None:
            continue
        if e.relation_type == "CONTRADICTED_BY":
            contradicting_map[src.node_id].append(
                {
                    "node_id": tgt.node_id,
                    "title": tgt.title,
                    "relation_type": e.relation_type,
                    "rationale": e.rationale,
                }
            )
        else:
            supporting_map[src.node_id].append(
                {
                    "node_id": tgt.node_id,
                    "title": tgt.title,
                    "relation_type": e.relation_type,
                }
            )
            supporting_map[tgt.node_id].append(
                {
                    "node_id": src.node_id,
                    "title": src.title,
                    "relation_type": e.relation_type,
                }
            )

    order = np.argsort(-final_scores, kind="mergesort")
    results: List[Dict[str, Any]] = []
    for idx in order:
        nd = nodes[int(idx)]
        if not include_illustrative and nd.epistemic_status == "ILLUSTRATIVE_DEMO":
            continue
        results.append(
            {
                "node": serialize_node(nd),
                "final_score": round(float(final_scores[int(idx)]), 4),
                "score_components": {
                    "lexical_bm25": round(float(bm25_scores[int(idx)]), 4),
                    "semantic_svd": round(float(svd_scores[int(idx)]), 4),
                    "graph_propagation": round(float(graph_prop[int(idx)]), 4),
                    "epistemic_multiplier": round(float(epistemic_mults[int(idx)]), 4),
                    "contradiction_penalty": round(float(contra_penalties[int(idx)]), 4),
                },
                "supporting_neighbors": supporting_map[nd.node_id][:6],
                "contradicting_neighbors": contradicting_map[nd.node_id],
            }
        )
        if len(results) >= max(1, int(top_k)):
            break

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "query": query,
        "mode": mode,
        "elapsed_ms": elapsed_ms,
        "results": results,
    }
