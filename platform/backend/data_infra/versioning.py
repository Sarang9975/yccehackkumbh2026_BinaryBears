"""SQLAlchemy 2.0 persistence, immutable SHA-256 dataset versioning, diffing, and ELSIG linking."""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

try:
    from db import Dataset, DatasetVersion, EvidenceEdge, EvidenceNode
    from db.models import VALID_EPISTEMIC_STATUSES, utcnow
except ImportError:
    _backend_root = str(Path(__file__).resolve().parents[1])
    if _backend_root not in sys.path:
        sys.path.insert(0, _backend_root)
    from db import Dataset, DatasetVersion, EvidenceEdge, EvidenceNode
    from db.models import VALID_EPISTEMIC_STATUSES, utcnow

from .parser import build_dataset_plotly_figures, validate_and_analyze_fasta
from .rocrate import build_rocrate_manifest

DIFF_NUMERIC_METRICS = (
    "total_residues",
    "canonical_residues",
    "ambiguous_residues",
    "min_length",
    "max_length",
    "mean_length",
    "median_length",
    "mean_shannon_entropy",
    "mean_gc_percent",
    "mean_at_au_ratio",
    "mean_molecular_weight_da",
    "mean_aromaticity",
    "mean_instability_index",
    "mean_isoelectric_point",
    "mean_gravy",
)


class FastaValidationError(ValueError):
    """Raised when FASTA input fails strict format or alphabet validation."""

    def __init__(self, errors: List[str], validation: Dict[str, Any]):
        super().__init__("; ".join(errors) if errors else "FASTA validation failed.")
        self.errors = errors
        self.validation = validation


class DatasetNotFoundError(LookupError):
    """Raised when a requested dataset_id or slug does not exist."""


class VersionNotFoundError(LookupError):
    """Raised when a requested version_id does not exist for a dataset."""


def _iso_dt(dt: Optional[datetime]) -> str:
    if dt is None:
        return datetime.now(timezone.utc).isoformat()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")
    return (slug[:112] or f"dataset-{uuid4().hex[:8]}")


def _infer_organism(records: List[Dict[str, Any]]) -> str:
    orgs = sorted({str(r["organism"]).strip() for r in records if r.get("organism")})
    if not orgs:
        return "Unspecified"
    if len(orgs) == 1:
        return orgs[0][:256]
    if len(orgs) <= 3:
        return ", ".join(orgs)[:256]
    return f"Multi-organism panel ({len(orgs)} taxa)"


def _resolve_epistemic(epistemic_status: Optional[str], source_uri: str) -> tuple[str, float, float]:
    if epistemic_status and epistemic_status in VALID_EPISTEMIC_STATUSES:
        status = epistemic_status
    elif source_uri and source_uri.strip():
        status = "LITERATURE_REPORTED"
    else:
        status = "COMPUTATIONAL_VERIFIED"

    if status in ("EXPERIMENTAL_VALIDATED", "LITERATURE_REPORTED"):
        return status, 0.92, 0.08
    if status == "COMPUTATIONAL_VERIFIED":
        return status, 0.85, 0.15
    return status, 0.70, 0.30


def _serialize_version_summary(ver: DatasetVersion) -> Dict[str, Any]:
    return {
        "version_id": ver.version_id,
        "dataset_id": ver.dataset_id,
        "version_number": ver.version_number,
        "parent_version_id": ver.parent_version_id,
        "content_sha256": ver.content_sha256,
        "detected_alphabet": ver.detected_alphabet,
        "record_count": ver.record_count,
        "duplicate_sequence_count": ver.duplicate_sequence_count,
        "change_note": ver.change_note,
        "source_filename": ver.source_filename,
        "elsig_node_id": ver.elsig_node_id,
        "validation_warnings": list(ver.validation_warnings_json or []),
        "summary_metrics": dict(ver.summary_metrics_json or {}),
        "created_at": _iso_dt(ver.created_at),
    }


def _serialize_dataset(ds: Dataset, versions: Optional[List[DatasetVersion]] = None) -> Dict[str, Any]:
    vers = versions if versions is not None else list(ds.versions or [])
    vers_sorted = sorted(vers, key=lambda v: v.version_number)
    latest = vers_sorted[-1] if vers_sorted else None
    return {
        "dataset_id": ds.dataset_id,
        "slug": ds.slug,
        "name": ds.name,
        "description": ds.description,
        "organism": ds.organism,
        "source_uri": ds.source_uri,
        "source_license": ds.source_license,
        "tags": list(ds.tags_json or []),
        "version_count": len(vers_sorted),
        "latest_version_id": latest.version_id if latest else None,
        "latest_version_number": latest.version_number if latest else 0,
        "latest_content_sha256": latest.content_sha256 if latest else None,
        "latest_alphabet": latest.detected_alphabet if latest else None,
        "latest_record_count": latest.record_count if latest else 0,
        "latest_elsig_node_id": latest.elsig_node_id if latest else None,
        "latest_version": _serialize_version_summary(latest) if latest else None,
        "created_at": _iso_dt(ds.created_at),
        "updated_at": _iso_dt(ds.updated_at),
    }


def _find_dataset(db: Session, dataset_ref: str) -> Dataset:
    stmt = (
        select(Dataset)
        .options(selectinload(Dataset.versions))
        .where((Dataset.dataset_id == dataset_ref) | (Dataset.slug == dataset_ref))
    )
    ds = db.execute(stmt).scalar_one_or_none()
    if ds is None:
        raise DatasetNotFoundError(f"Dataset '{dataset_ref}' not found.")
    return ds


def _resolve_version(dataset: Dataset, version_ref: str) -> DatasetVersion:
    versions = sorted(dataset.versions, key=lambda v: v.version_number)
    if not versions:
        raise VersionNotFoundError(f"Dataset '{dataset.dataset_id}' has no versions.")

    ref = (version_ref or "").strip()
    if ref.lower() == "latest":
        return versions[-1]

    for ver in versions:
        if ver.version_id == ref:
            return ver

    # Friendly shorthand: "1" or "v1"
    m = re.match(r"^v?(\d+)$", ref.lower())
    if m:
        num = int(m.group(1))
        for ver in versions:
            if ver.version_number == num:
                return ver

    raise VersionNotFoundError(
        f"Version '{version_ref}' not found in dataset '{dataset.dataset_id}'."
    )


def _upsert_elsig_node_and_edge(
    db: Session,
    dataset: Dataset,
    version: DatasetVersion,
    parent_version: Optional[DatasetVersion],
    epistemic_status: str,
    confidence: float,
    uncertainty: float,
) -> str:
    """Create or update the ELSIG `dataset_version` node and optional `DERIVED_FROM` edge."""
    node_id = version.elsig_node_id or f"dsver_{version.version_id}"
    version.elsig_node_id = node_id

    total_residues = int((version.summary_metrics_json or {}).get("total_residues") or 0)
    summary_text = (
        f"Immutable {version.detected_alphabet} FASTA dataset snapshot v{version.version_number}: "
        f"{version.record_count} sequence record(s), {total_residues} total residues, "
        f"SHA-256 {version.content_sha256[:16]}... "
        f"Change note: {version.change_note}."
    )
    node_meta = {
        "dataset_id": dataset.dataset_id,
        "dataset_slug": dataset.slug,
        "version_id": version.version_id,
        "version_number": version.version_number,
        "parent_version_id": version.parent_version_id,
        "content_sha256": version.content_sha256,
        "detected_alphabet": version.detected_alphabet,
        "record_count": version.record_count,
        "total_residues": total_residues,
        "change_note": version.change_note,
        "source_filename": version.source_filename,
    }

    existing_node = db.get(EvidenceNode, node_id)
    if existing_node is None:
        node = EvidenceNode(
            node_id=node_id,
            node_type="dataset_version",
            title=f"{dataset.name} (v{version.version_number})"[:320],
            summary=summary_text,
            epistemic_status=epistemic_status,
            confidence=confidence,
            uncertainty=uncertainty,
            source_uri=dataset.source_uri[:512],
            citation_key=f"{dataset.slug}-v{version.version_number}"[:128],
            license=dataset.source_license[:128],
            artifact_ref_id=version.version_id,
            metadata_json=node_meta,
            created_at=version.created_at or utcnow(),
        )
        db.add(node)
        db.flush()
    else:
        existing_node.title = f"{dataset.name} (v{version.version_number})"[:320]
        existing_node.summary = summary_text
        existing_node.metadata_json = node_meta
        db.flush()

    if parent_version is not None:
        parent_node_id = parent_version.elsig_node_id or f"dsver_{parent_version.version_id}"
        if db.get(EvidenceNode, parent_node_id) is None:
            # Ensure parent node exists before linking edge
            _upsert_elsig_node_and_edge(
                db=db,
                dataset=dataset,
                version=parent_version,
                parent_version=None,
                epistemic_status=epistemic_status,
                confidence=confidence,
                uncertainty=uncertainty,
            )

        existing_edge_stmt = select(EvidenceEdge).where(
            EvidenceEdge.source_node_id == node_id,
            EvidenceEdge.target_node_id == parent_node_id,
            EvidenceEdge.relation_type == "DERIVED_FROM",
        )
        existing_edge = db.execute(existing_edge_stmt).scalar_one_or_none()
        if existing_edge is None:
            edge = EvidenceEdge(
                edge_id=f"edge_der_{version.version_id}"[:96],
                source_node_id=node_id,
                target_node_id=parent_node_id,
                relation_type="DERIVED_FROM",
                weight=1.0,
                rationale=(
                    f"Immutable dataset snapshot v{version.version_number} derived from "
                    f"v{parent_version.version_number} ({version.change_note})."
                ),
                created_at=version.created_at or utcnow(),
            )
            db.add(edge)
            db.flush()

    return node_id


def ingest_dataset_version(
    db: Session,
    *,
    fasta_text: str,
    name: Optional[str] = None,
    slug: Optional[str] = None,
    description: str = "",
    organism: Optional[str] = None,
    source_uri: str = "",
    source_license: str = "Unspecified",
    tags: Optional[List[str]] = None,
    parent_dataset_id: Optional[str] = None,
    alphabet_hint: str = "auto",
    change_note: str = "Initial ingest",
    source_filename: str = "",
    epistemic_status: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate FASTA text and persist an immutable DatasetVersion + ELSIG lineage node."""
    validation = validate_and_analyze_fasta(
        fasta_text, alphabet_hint=alphabet_hint, include_plotly=True
    )
    if not validation["valid"]:
        raise FastaValidationError(validation["errors"], validation=validation)

    # Resolve target Dataset (existing via parent_dataset_id or matching slug, or brand new)
    dataset: Optional[Dataset] = None
    if parent_dataset_id and parent_dataset_id.strip():
        dataset = _find_dataset(db, parent_dataset_id.strip())
    else:
        candidate_slug = _slugify(slug) if (slug and slug.strip()) else (
            _slugify(name) if (name and name.strip()) else None
        )
        if candidate_slug:
            stmt = (
                select(Dataset)
                .options(selectinload(Dataset.versions))
                .where(Dataset.slug == candidate_slug)
            )
            dataset = db.execute(stmt).scalar_one_or_none()

    if dataset is None:
        resolved_name = (name or "").strip() or (
            Path(source_filename).stem if source_filename else "Untitled Sequence Dataset"
        )
        resolved_slug = _slugify(slug) if (slug and slug.strip()) else _slugify(resolved_name)
        # Ensure slug uniqueness if auto-derived
        if db.execute(select(Dataset.dataset_id).where(Dataset.slug == resolved_slug)).scalar_one_or_none():
            resolved_slug = f"{resolved_slug[:100]}-{uuid4().hex[:6]}"

        resolved_org = (organism or "").strip() or _infer_organism(validation["records"])
        dataset = Dataset(
            dataset_id=f"ds_{uuid4().hex[:12]}",
            slug=resolved_slug,
            name=resolved_name[:256],
            description=(description or "").strip(),
            organism=resolved_org[:256],
            source_uri=(source_uri or "").strip()[:512],
            source_license=(source_license or "Unspecified").strip()[:128],
            tags_json=list(tags or []),
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        db.add(dataset)
        db.flush()
        existing_versions: List[DatasetVersion] = []
    else:
        existing_versions = sorted(dataset.versions, key=lambda v: v.version_number)

    latest_version: Optional[DatasetVersion] = existing_versions[-1] if existing_versions else None
    ep_status, ep_conf, ep_uncert = _resolve_epistemic(epistemic_status, dataset.source_uri)

    # Detect no-op duplicate ingest by SHA-256 against latest immutable snapshot
    if latest_version is not None and latest_version.content_sha256 == validation["content_sha256"]:
        noop_warning = (
            f"No-op duplicate ingest detected: canonical SHA-256 "
            f"{latest_version.content_sha256[:16]}... is identical to latest version "
            f"v{latest_version.version_number} ({latest_version.version_id}); "
            f"returning existing immutable snapshot."
        )
        validation["warnings"] = list(validation["warnings"]) + [noop_warning]

        parent_of_latest = None
        if latest_version.parent_version_id:
            parent_of_latest = next(
                (v for v in existing_versions if v.version_id == latest_version.parent_version_id),
                None,
            )
        elsig_node_id = _upsert_elsig_node_and_edge(
            db=db,
            dataset=dataset,
            version=latest_version,
            parent_version=parent_of_latest,
            epistemic_status=ep_status,
            confidence=ep_conf,
            uncertainty=ep_uncert,
        )
        db.commit()
        return {
            "dataset": _serialize_dataset(dataset, existing_versions),
            "version": _serialize_version_summary(latest_version),
            "validation": validation,
            "elsig_node_id": elsig_node_id,
            "duplicate_noop": True,
        }

    # Check if an earlier non-latest version shared this SHA-256 (rollback / re-ingest)
    prior_match = next(
        (v for v in existing_versions if v.content_sha256 == validation["content_sha256"]),
        None,
    )
    if prior_match is not None:
        validation["warnings"] = list(validation["warnings"]) + [
            f"Content SHA-256 matches earlier version v{prior_match.version_number} "
            f"({prior_match.version_id}); recording new immutable snapshot (re-ingest/rollback)."
        ]

    next_version_number = (latest_version.version_number + 1) if latest_version else 1
    version_id = f"ver_{uuid4().hex[:12]}"
    elsig_node_id = f"dsver_{version_id}"
    now = utcnow()
    note = (change_note or "").strip() or (
        "Initial ingest" if next_version_number == 1 else f"Version v{next_version_number} update"
    )

    rocrate = build_rocrate_manifest(
        dataset_id=dataset.dataset_id,
        dataset_slug=dataset.slug,
        dataset_name=dataset.name,
        dataset_description=dataset.description,
        organism=dataset.organism,
        source_uri=dataset.source_uri,
        source_license=dataset.source_license,
        version_id=version_id,
        version_number=next_version_number,
        content_sha256=validation["content_sha256"],
        detected_alphabet=validation["detected_alphabet"],
        record_count=validation["record_count"],
        duplicate_sequence_count=validation["duplicate_sequence_count"],
        summary_metrics=validation["summary_metrics"],
        change_note=note,
        source_filename=source_filename,
        parent_version_id=latest_version.version_id if latest_version else None,
        parent_version_number=latest_version.version_number if latest_version else None,
        parent_content_sha256=latest_version.content_sha256 if latest_version else None,
        elsig_node_id=elsig_node_id,
        epistemic_status=ep_status,
        created_at=now,
    )

    new_version = DatasetVersion(
        version_id=version_id,
        dataset_id=dataset.dataset_id,
        version_number=next_version_number,
        parent_version_id=latest_version.version_id if latest_version else None,
        content_sha256=validation["content_sha256"],
        detected_alphabet=validation["detected_alphabet"],
        record_count=validation["record_count"],
        duplicate_sequence_count=validation["duplicate_sequence_count"],
        change_note=note,
        source_filename=(source_filename or "")[:256],
        summary_metrics_json=validation["summary_metrics"],
        records_json=validation["records"],
        validation_warnings_json=validation["warnings"],
        rocrate_json=rocrate,
        elsig_node_id=elsig_node_id,
        created_at=now,
    )
    db.add(new_version)
    dataset.updated_at = now
    db.flush()

    _upsert_elsig_node_and_edge(
        db=db,
        dataset=dataset,
        version=new_version,
        parent_version=latest_version,
        epistemic_status=ep_status,
        confidence=ep_conf,
        uncertainty=ep_uncert,
    )

    db.commit()
    all_versions = existing_versions + [new_version]

    return {
        "dataset": _serialize_dataset(dataset, all_versions),
        "version": _serialize_version_summary(new_version),
        "validation": validation,
        "elsig_node_id": elsig_node_id,
        "duplicate_noop": False,
    }


def list_datasets(db: Session) -> List[Dict[str, Any]]:
    """Return all datasets with latest version metadata, version counts, and SHA-256 digests."""
    stmt = (
        select(Dataset)
        .options(selectinload(Dataset.versions))
        .order_by(Dataset.updated_at.desc(), Dataset.created_at.desc())
    )
    datasets = db.execute(stmt).scalars().all()
    return [_serialize_dataset(ds) for ds in datasets]


def get_dataset_versions(db: Session, dataset_id: str) -> Dict[str, Any]:
    """Return dataset header and chronological version history."""
    ds = _find_dataset(db, dataset_id)
    versions_sorted = sorted(ds.versions, key=lambda v: v.version_number)
    return {
        "dataset": _serialize_dataset(ds, versions_sorted),
        "dataset_id": ds.dataset_id,
        "version_count": len(versions_sorted),
        "versions": [_serialize_version_summary(v) for v in versions_sorted],
    }


def get_version_detail(db: Session, dataset_id: str, version_id: str) -> Dict[str, Any]:
    """Return full version analytics, per-record metrics, and Plotly descriptive figures."""
    ds = _find_dataset(db, dataset_id)
    ver = _resolve_version(ds, version_id)
    records = list(ver.records_json or [])
    summary = dict(ver.summary_metrics_json or {})
    figures = build_dataset_plotly_figures(records, summary, ver.detected_alphabet)

    return {
        "dataset": _serialize_dataset(ds),
        **_serialize_version_summary(ver),
        "records": records,
        "plotly_figures": figures,
        "rocrate_url": f"/api/v1/datasets/{ds.dataset_id}/versions/{ver.version_id}/rocrate",
    }


def diff_dataset_versions(
    db: Session,
    dataset_id: str,
    from_version_id: str,
    to_version_id: str,
) -> Dict[str, Any]:
    """Compute structural sequence-level and metric-level diff between two immutable versions."""
    ds = _find_dataset(db, dataset_id)
    v_from = _resolve_version(ds, from_version_id)
    v_to = _resolve_version(ds, to_version_id)

    from_map: Dict[str, Dict[str, Any]] = {}
    for rec in v_from.records_json or []:
        from_map.setdefault(str(rec["record_id"]), rec)

    to_map: Dict[str, Dict[str, Any]] = {}
    for rec in v_to.records_json or []:
        to_map.setdefault(str(rec["record_id"]), rec)

    from_ids = set(from_map.keys())
    to_ids = set(to_map.keys())

    added_ids = sorted(to_ids - from_ids)
    removed_ids = sorted(from_ids - to_ids)

    modified_ids: List[Dict[str, Any]] = []
    unchanged_count = 0
    for rid in sorted(from_ids & to_ids):
        old_rec = from_map[rid]
        new_rec = to_map[rid]
        if old_rec.get("sequence_sha256") != new_rec.get("sequence_sha256"):
            old_len = int(old_rec.get("length") or 0)
            new_len = int(new_rec.get("length") or 0)
            modified_ids.append(
                {
                    "record_id": rid,
                    "old_length": old_len,
                    "new_length": new_len,
                    "length_delta": new_len - old_len,
                    "old_sha256": old_rec.get("sequence_sha256"),
                    "new_sha256": new_rec.get("sequence_sha256"),
                    "old_alphabet": old_rec.get("alphabet"),
                    "new_alphabet": new_rec.get("alphabet"),
                }
            )
        else:
            unchanged_count += 1

    from_metrics = dict(v_from.summary_metrics_json or {})
    to_metrics = dict(v_to.summary_metrics_json or {})
    metric_deltas: Dict[str, Optional[float]] = {
        "record_count": v_to.record_count - v_from.record_count,
        "duplicate_sequence_count": v_to.duplicate_sequence_count - v_from.duplicate_sequence_count,
    }
    for key in DIFF_NUMERIC_METRICS:
        old_v = from_metrics.get(key)
        new_v = to_metrics.get(key)
        if isinstance(old_v, (int, float)) and isinstance(new_v, (int, float)):
            delta = new_v - old_v
            metric_deltas[key] = int(delta) if isinstance(old_v, int) and isinstance(new_v, int) else round(float(delta), 6)
        else:
            metric_deltas[key] = None

    return {
        "dataset_id": ds.dataset_id,
        "from_version": _serialize_version_summary(v_from),
        "to_version": _serialize_version_summary(v_to),
        "content_changed": v_from.content_sha256 != v_to.content_sha256,
        "added_ids": added_ids,
        "removed_ids": removed_ids,
        "modified_ids": modified_ids,
        "unchanged_count": unchanged_count,
        "metric_deltas": metric_deltas,
    }


def get_version_rocrate(db: Session, dataset_id: str, version_id: str) -> Dict[str, Any]:
    """Return the W3C PROV-O / RO-Crate 1.1 JSON-LD manifest for a dataset version."""
    ds = _find_dataset(db, dataset_id)
    ver = _resolve_version(ds, version_id)
    if ver.rocrate_json:
        return dict(ver.rocrate_json)

    parent_ver = None
    if ver.parent_version_id:
        parent_ver = next((v for v in ds.versions if v.version_id == ver.parent_version_id), None)

    manifest = build_rocrate_manifest(
        dataset_id=ds.dataset_id,
        dataset_slug=ds.slug,
        dataset_name=ds.name,
        dataset_description=ds.description,
        organism=ds.organism,
        source_uri=ds.source_uri,
        source_license=ds.source_license,
        version_id=ver.version_id,
        version_number=ver.version_number,
        content_sha256=ver.content_sha256,
        detected_alphabet=ver.detected_alphabet,
        record_count=ver.record_count,
        duplicate_sequence_count=ver.duplicate_sequence_count,
        summary_metrics=dict(ver.summary_metrics_json or {}),
        change_note=ver.change_note,
        source_filename=ver.source_filename,
        parent_version_id=parent_ver.version_id if parent_ver else None,
        parent_version_number=parent_ver.version_number if parent_ver else None,
        parent_content_sha256=parent_ver.content_sha256 if parent_ver else None,
        elsig_node_id=ver.elsig_node_id,
        created_at=ver.created_at,
    )
    ver.rocrate_json = manifest
    db.commit()
    return manifest
