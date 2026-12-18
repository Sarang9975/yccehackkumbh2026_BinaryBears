"""AegisSci Biological Sequence Data Infrastructure Module.

Strictly scoped to FASTA parsing, format validation, metadata extraction, descriptive sequence
statistics, deterministic SHA-256 content-addressed versioning, structural diffing,
W3C PROV-O / RO-Crate 1.1 provenance manifests, and ELSIG lineage linking.
"""
from .parser import (
    build_dataset_plotly_figures,
    compute_content_sha256,
    parse_fasta_header,
    validate_and_analyze_fasta,
)
from .rocrate import ROCRATE_1_1_CONTEXT, build_rocrate_manifest
from .router import router
from .seed import seed_datasets
from .versioning import (
    DatasetNotFoundError,
    FastaValidationError,
    VersionNotFoundError,
    diff_dataset_versions,
    get_dataset_versions,
    get_version_detail,
    get_version_rocrate,
    ingest_dataset_version,
    list_datasets,
)

__all__ = [
    "router",
    "seed_datasets",
    "validate_and_analyze_fasta",
    "parse_fasta_header",
    "build_dataset_plotly_figures",
    "compute_content_sha256",
    "build_rocrate_manifest",
    "ROCRATE_1_1_CONTEXT",
    "ingest_dataset_version",
    "list_datasets",
    "get_dataset_versions",
    "get_version_detail",
    "diff_dataset_versions",
    "get_version_rocrate",
    "FastaValidationError",
    "DatasetNotFoundError",
    "VersionNotFoundError",
]
