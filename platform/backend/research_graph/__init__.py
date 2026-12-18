"""Evidence-Linked Scientific Intelligence Graph (ELSIG) backend module."""
from .engine import (
    EPISTEMIC_BASE_MULTIPLIER,
    VALID_RETRIEVAL_MODES,
    compute_epistemic_multiplier,
    compute_graph_stats,
    get_node_lineage,
    query_elsig_graph,
    serialize_edge,
    serialize_node,
    serialize_reference,
)
from .router import router
from .seed import register_artifact_node, seed_research_graph

__all__ = [
    "router",
    "seed_research_graph",
    "register_artifact_node",
    "get_node_lineage",
    "query_elsig_graph",
    "compute_graph_stats",
    "compute_epistemic_multiplier",
    "EPISTEMIC_BASE_MULTIPLIER",
    "VALID_RETRIEVAL_MODES",
    "serialize_node",
    "serialize_edge",
    "serialize_reference",
]
