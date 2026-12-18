"""W3C PROV-O & RO-Crate 1.1 JSON-LD Provenance Manifest Generator for DatasetVersion snapshots."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import Bio

ROCRATE_1_1_CONTEXT = "https://w3id.org/ro/crate/1.1/context"
ROCRATE_1_1_PROFILE = "https://w3id.org/ro/crate/1.1"
PATHOSIM_DATA_INFRA_VERSION = "2.0.0"


def _iso_utc(dt: Optional[datetime]) -> str:
    if dt is None:
        dt = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _prop_val(name: str, value: Any, unit_text: Optional[str] = None) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "@type": "PropertyValue",
        "name": name,
        "value": value,
    }
    if unit_text:
        item["unitText"] = unit_text
    return item


def build_rocrate_manifest(
    *,
    dataset_id: str,
    dataset_slug: str,
    dataset_name: str,
    dataset_description: str,
    organism: str,
    source_uri: str,
    source_license: str,
    version_id: str,
    version_number: int,
    content_sha256: str,
    detected_alphabet: str,
    record_count: int,
    duplicate_sequence_count: int,
    summary_metrics: Dict[str, Any],
    change_note: str,
    source_filename: str,
    parent_version_id: Optional[str] = None,
    parent_version_number: Optional[int] = None,
    parent_content_sha256: Optional[str] = None,
    elsig_node_id: Optional[str] = None,
    epistemic_status: str = "LITERATURE_REPORTED",
    created_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Build a standards-compliant RO-Crate 1.1 JSON-LD manifest with W3C PROV-O links."""
    ts = _iso_utc(created_at)
    file_entity_id = (
        source_filename.strip()
        if source_filename and source_filename.strip()
        else f"{dataset_slug}_v{version_number}.fasta"
    )
    version_urn = f"urn:pathosim:dataset:{dataset_id}:version:{version_id}"
    total_residues = int(summary_metrics.get("total_residues") or 0)
    mean_length = summary_metrics.get("mean_length")
    mean_entropy = summary_metrics.get("mean_shannon_entropy")
    mean_gc = summary_metrics.get("mean_gc_percent")
    mean_mw = summary_metrics.get("mean_molecular_weight_da")

    descriptive_summary = (
        f"{dataset_description.strip()} " if dataset_description.strip() else ""
    ) + (
        f"Immutable snapshot v{version_number} ({detected_alphabet}, {record_count} record(s), "
        f"{total_residues} residues, SHA-256 {content_sha256[:16]}...). "
        f"Change note: {change_note}."
    )

    additional_properties: List[Dict[str, Any]] = [
        _prop_val("dataset_id", dataset_id),
        _prop_val("version_id", version_id),
        _prop_val("version_number", version_number),
        _prop_val("content_sha256", content_sha256),
        _prop_val("detected_alphabet", detected_alphabet),
        _prop_val("record_count", record_count, "sequences"),
        _prop_val("duplicate_sequence_count", duplicate_sequence_count, "sequences"),
        _prop_val("total_residues", total_residues, "residues"),
        _prop_val("organism", organism or "Unspecified"),
        _prop_val("epistemic_status", epistemic_status),
        _prop_val("change_note", change_note),
    ]
    if mean_length is not None:
        additional_properties.append(_prop_val("mean_length", mean_length, "residues"))
    if mean_entropy is not None:
        additional_properties.append(_prop_val("mean_shannon_entropy", mean_entropy, "bits"))
    if mean_gc is not None:
        additional_properties.append(_prop_val("mean_gc_percent", mean_gc, "percent"))
    if mean_mw is not None:
        additional_properties.append(_prop_val("mean_molecular_weight_da", mean_mw, "Da"))
    if elsig_node_id:
        additional_properties.append(_prop_val("elsig_node_id", elsig_node_id))

    root_entity: Dict[str, Any] = {
        "@id": "./",
        "@type": ["Dataset", "prov:Entity"],
        "identifier": version_urn,
        "name": f"{dataset_name} (v{version_number})",
        "description": descriptive_summary.strip(),
        "version": str(version_number),
        "datePublished": ts,
        "license": source_license or "Unspecified",
        "sha256": content_sha256,
        "hasPart": [{"@id": file_entity_id}],
        "prov:wasGeneratedBy": {"@id": "#ingest-activity"},
        "additionalProperty": additional_properties,
    }
    if source_uri:
        root_entity["url"] = source_uri
        root_entity["isBasedOn"] = source_uri

    graph: List[Dict[str, Any]] = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": {"@id": ROCRATE_1_1_PROFILE},
            "about": {"@id": "./"},
        },
        root_entity,
        {
            "@id": file_entity_id,
            "@type": ["File", "prov:Entity"],
            "name": file_entity_id,
            "encodingFormat": "text/x-fasta",
            "sha256": content_sha256,
            "contentSize": str(total_residues),
            "description": (
                f"Canonicalized {detected_alphabet} FASTA sequence collection "
                f"({record_count} records, {total_residues} total residues)."
            ),
        },
    ]

    activity_objects: List[Dict[str, str]] = []

    if parent_version_id:
        parent_urn = f"urn:pathosim:dataset:{dataset_id}:version:{parent_version_id}"
        root_entity["prov:wasDerivedFrom"] = {"@id": parent_urn}
        activity_objects.append({"@id": parent_urn})

        parent_entity: Dict[str, Any] = {
            "@id": parent_urn,
            "@type": ["Dataset", "prov:Entity"],
            "identifier": parent_urn,
            "name": (
                f"{dataset_name} (v{parent_version_number})"
                if parent_version_number is not None
                else f"{dataset_name} (parent {parent_version_id})"
            ),
        }
        if parent_version_number is not None:
            parent_entity["version"] = str(parent_version_number)
        if parent_content_sha256:
            parent_entity["sha256"] = parent_content_sha256
        graph.append(parent_entity)
    elif source_uri:
        source_entity_id = "#external-source"
        root_entity["prov:wasDerivedFrom"] = {"@id": source_entity_id}
        activity_objects.append({"@id": source_entity_id})
        graph.append(
            {
                "@id": source_entity_id,
                "@type": ["CreativeWork", "prov:Entity"],
                "name": source_uri,
                "url": source_uri,
                "license": source_license or "Unspecified",
            }
        )

    ingest_activity: Dict[str, Any] = {
        "@id": "#ingest-activity",
        "@type": ["CreateAction", "prov:Activity"],
        "name": "Biopython FASTA Validation, Descriptive Analytics & Immutable Versioning",
        "description": (
            "Strictly descriptive biological sequence format validation, header metadata extraction, "
            "canonical SHA-256 content addressing, and provenance graph registration."
        ),
        "endTime": ts,
        "actionStatus": "http://schema.org/CompletedActionStatus",
        "instrument": [
            {"@id": "#software-pathosim-data-infra"},
            {"@id": "#software-biopython"},
        ],
        "prov:wasAssociatedWith": [
            {"@id": "#software-pathosim-data-infra"},
            {"@id": "#software-biopython"},
        ],
        "result": {"@id": "./"},
    }
    if activity_objects:
        ingest_activity["object"] = activity_objects

    graph.extend(
        [
            ingest_activity,
            {
                "@id": "#software-pathosim-data-infra",
                "@type": ["SoftwareApplication", "prov:SoftwareAgent"],
                "name": "PathoSim Data Infrastructure",
                "version": PATHOSIM_DATA_INFRA_VERSION,
                "description": (
                    "Reproducible FASTA validation, descriptive sequence statistics, "
                    "immutable SHA-256 versioning, diffing, and RO-Crate 1.1 export."
                ),
            },
            {
                "@id": "#software-biopython",
                "@type": ["SoftwareApplication", "prov:SoftwareAgent"],
                "name": "Biopython",
                "version": getattr(Bio, "__version__", "unknown"),
                "url": "https://biopython.org/",
                "license": "BSD-3-Clause / Biopython License",
                "description": "Bio.SeqIO, Bio.SeqUtils.gc_fraction, and Bio.SeqUtils.ProtParam.",
            },
        ]
    )

    return {
        "@context": ROCRATE_1_1_CONTEXT,
        "@graph": graph,
    }
