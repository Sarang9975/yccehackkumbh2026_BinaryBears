"""Idempotent seeder ingesting real public UniProt FASTA files from data/sequences/ into versioned datasets."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

try:
    from db import Dataset
except ImportError:
    _backend_root = str(Path(__file__).resolve().parents[1])
    if _backend_root not in sys.path:
        sys.path.insert(0, _backend_root)
    from db import Dataset

from .parser import validate_and_analyze_fasta
from .versioning import ingest_dataset_version

REPO_ROOT = Path(__file__).resolve().parents[3]
SEQUENCES_DIR = REPO_ROOT / "data" / "sequences"


def _combine_fastas(seq_dir: Path, filenames: List[str]) -> str:
    chunks: List[str] = []
    for fname in filenames:
        fpath = seq_dir / fname
        if fpath.exists():
            text = fpath.read_text(encoding="utf-8").strip()
            if text:
                chunks.append(text)
    return "\n".join(chunks) + "\n" if chunks else ""


def seed_datasets(
    db: Session,
    sequences_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Idempotently ingest real public FASTA files from data/sequences/ with full SHA-256 & ELSIG lineage."""
    seq_dir = Path(sequences_dir) if sequences_dir is not None else SEQUENCES_DIR
    if not seq_dir.exists():
        return {
            "seeded_datasets": 0,
            "seeded_versions": 0,
            "skipped_versions": 0,
            "warning": f"Sequences directory not found: {seq_dir}",
        }

    seed_specs: List[Dict[str, Any]] = [
        {
            "slug": "public-viral-glycoprotein-panel",
            "name": "Public Viral Glycoprotein Reference Panel",
            "description": (
                "Curated multi-family public UniProt viral surface glycoprotein reference panel "
                "ingested from local repository FASTA files (data/sequences/) for descriptive sequence "
                "analytics, immutable SHA-256 versioning, version diffing, and RO-Crate 1.1 provenance."
            ),
            "organism": "Multi-organism viral reference panel (UniProtKB)",
            "source_uri": "https://www.uniprot.org/ (local mirror: data/sequences/)",
            "source_license": "CC BY 4.0 (UniProtKB) / MIT (EVEscape Repository)",
            "tags": ["uniprot", "glycoprotein", "reference-panel", "multi-version"],
            "versions": [
                {
                    "files": [
                        "SPIKE_SARS2.fasta",
                        "A0A2Z5U3Z0_9INFA.fasta",
                        "GLYC_LASSJ.fasta",
                    ],
                    "source_filename": "data/sequences/SPIKE_SARS2+A0A2Z5U3Z0_9INFA+GLYC_LASSJ.fasta",
                    "change_note": (
                        "Initial v1 reference panel: SARS-CoV-2 Spike (P0DTC2), "
                        "Influenza A H1 HA (A0A2Z5U3Z0), and Lassa GPC (P08669)."
                    ),
                },
                {
                    "files": [
                        "SPIKE_SARS2.fasta",
                        "A0A2Z5U3Z0_9INFA.fasta",
                        "GLYC_LASSJ.fasta",
                        "FUS_NIPAV.fasta",
                        "GLYCP_NIPAV.fasta",
                        "Q2N0S6_9HIV1.fasta",
                    ],
                    "source_filename": "data/sequences/all_viral_glycoproteins_v2.fasta",
                    "change_note": (
                        "Expanded v2 panel: appended Nipah F0 (Q9IH63), Nipah G (Q9IH62), "
                        "and HIV-1 Env gp160 (Q2N0S6) from data/sequences/."
                    ),
                },
            ],
        },
        {
            "slug": "uniprot-spike-sars2",
            "name": "SARS-CoV-2 Spike Glycoprotein (UniProt P0DTC2)",
            "description": (
                "Canonical UniProtKB/Swiss-Prot reference sequence P0DTC2 (SPIKE_SARS2, 1273 aa) "
                "from data/sequences/SPIKE_SARS2.fasta."
            ),
            "organism": "Severe acute respiratory syndrome coronavirus 2",
            "source_uri": "https://www.uniprot.org/uniprotkb/P0DTC2 (local: data/sequences/SPIKE_SARS2.fasta)",
            "source_license": "CC BY 4.0 (UniProtKB) / MIT (EVEscape Repository)",
            "tags": ["uniprot", "swissprot", "P0DTC2", "sars-cov-2"],
            "versions": [
                {
                    "files": ["SPIKE_SARS2.fasta"],
                    "source_filename": "data/sequences/SPIKE_SARS2.fasta",
                    "change_note": "Ingested canonical UniProt Swiss-Prot P0DTC2 FASTA (data/sequences/SPIKE_SARS2.fasta).",
                }
            ],
        },
        {
            "slug": "uniprot-influenza-h1-ha",
            "name": "Influenza A H1N1 Hemagglutinin (UniProt A0A2Z5U3Z0)",
            "description": (
                "Public Influenza A H1N1 Hemagglutinin reference sequence (A0A2Z5U3Z0_9INFA, 565 aa) "
                "from data/sequences/A0A2Z5U3Z0_9INFA.fasta."
            ),
            "organism": "Influenza A virus (H1N1)",
            "source_uri": "https://www.uniprot.org/uniprotkb/A0A2Z5U3Z0 (local: data/sequences/A0A2Z5U3Z0_9INFA.fasta)",
            "source_license": "CC BY 4.0 (UniProtKB) / MIT (EVEscape Repository)",
            "tags": ["uniprot", "influenza", "A0A2Z5U3Z0", "hemagglutinin"],
            "versions": [
                {
                    "files": ["A0A2Z5U3Z0_9INFA.fasta"],
                    "source_filename": "data/sequences/A0A2Z5U3Z0_9INFA.fasta",
                    "change_note": "Ingested public Influenza H1 HA FASTA (data/sequences/A0A2Z5U3Z0_9INFA.fasta).",
                }
            ],
        },
        {
            "slug": "uniprot-nipah-glycoproteins",
            "name": "Nipah Virus Glycoproteins F0 & G (UniProt Q9IH63 / Q9IH62)",
            "description": (
                "Paired UniProtKB/Swiss-Prot Nipah virus surface glycoprotein reference sequences "
                "(FUS_NIPAV Q9IH63 and GLYCP_NIPAV Q9IH62) from data/sequences/."
            ),
            "organism": "Nipah virus",
            "source_uri": "https://www.uniprot.org/uniprotkb/Q9IH62 (local: data/sequences/FUS_NIPAV.fasta, GLYCP_NIPAV.fasta)",
            "source_license": "CC BY 4.0 (UniProtKB) / MIT (EVEscape Repository)",
            "tags": ["uniprot", "swissprot", "nipah", "Q9IH63", "Q9IH62"],
            "versions": [
                {
                    "files": ["FUS_NIPAV.fasta", "GLYCP_NIPAV.fasta"],
                    "source_filename": "data/sequences/FUS_NIPAV+GLYCP_NIPAV.fasta",
                    "change_note": "Ingested Nipah virus F0 (Q9IH63) and G (Q9IH62) reference FASTAs.",
                }
            ],
        },
    ]

    created_datasets = 0
    created_versions = 0
    skipped_versions = 0
    dataset_ids: Dict[str, str] = {}

    for spec in seed_specs:
        existing_ds = db.execute(
            select(Dataset)
            .options(selectinload(Dataset.versions))
            .where(Dataset.slug == spec["slug"])
        ).scalar_one_or_none()
        existed_before = existing_ds is not None
        known_hashes = (
            {v.content_sha256 for v in existing_ds.versions}
            if existing_ds is not None
            else set()
        )
        current_dataset_id = existing_ds.dataset_id if existing_ds is not None else None

        any_version_created_for_ds = False
        for ver_spec in spec["versions"]:
            fasta_text = _combine_fastas(seq_dir, ver_spec["files"])
            if not fasta_text.strip():
                continue

            # Pre-check canonical SHA-256 for strict multi-version idempotency
            preview = validate_and_analyze_fasta(fasta_text, alphabet_hint="protein", include_plotly=False)
            if not preview["valid"]:
                continue

            if preview["content_sha256"] in known_hashes:
                skipped_versions += 1
                continue

            res = ingest_dataset_version(
                db,
                fasta_text=fasta_text,
                name=spec["name"],
                slug=spec["slug"],
                description=spec["description"],
                organism=spec["organism"],
                source_uri=spec["source_uri"],
                source_license=spec["source_license"],
                tags=spec["tags"],
                parent_dataset_id=current_dataset_id,
                alphabet_hint="protein",
                change_note=ver_spec["change_note"],
                source_filename=ver_spec["source_filename"],
                epistemic_status="LITERATURE_REPORTED",
            )
            current_dataset_id = res["dataset"]["dataset_id"]
            known_hashes.add(res["version"]["content_sha256"])
            if not res.get("duplicate_noop"):
                created_versions += 1
                any_version_created_for_ds = True
            else:
                skipped_versions += 1

        if not existed_before and any_version_created_for_ds:
            created_datasets += 1
        if current_dataset_id:
            dataset_ids[spec["slug"]] = current_dataset_id

    return {
        "seeded_datasets": created_datasets,
        "seeded_versions": created_versions,
        "skipped_versions": skipped_versions,
        "dataset_ids": dataset_ids,
    }
