"""FastAPI router for AegisSci Data Infrastructure (/api/v1/datasets/*)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

try:
    from db import get_db
except ImportError:
    _backend_root = str(Path(__file__).resolve().parents[1])
    if _backend_root not in sys.path:
        sys.path.insert(0, _backend_root)
    from db import get_db

from .parser import validate_and_analyze_fasta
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

router = APIRouter(prefix="/api/v1/datasets", tags=["Data Infrastructure"])


class ValidateFastaRequest(BaseModel):
    fasta_text: str = Field(..., description="Raw FASTA text to validate and analyze descriptively.")
    alphabet_hint: str = Field(
        default="auto",
        description="Optional alphabet constraint: 'auto', 'protein', 'dna', or 'rna'.",
    )


class IngestDatasetRequest(BaseModel):
    fasta_text: str = Field(..., description="Raw FASTA content to validate and snapshot.")
    name: Optional[str] = Field(default=None, description="Human-readable dataset name.")
    slug: Optional[str] = Field(default=None, description="Optional URL-safe logical dataset slug.")
    description: str = Field(default="", description="Dataset description and provenance notes.")
    organism: Optional[str] = Field(default=None, description="Organism or taxonomic scope.")
    source_uri: str = Field(default="", description="Source database URL or local artifact path.")
    source_license: str = Field(default="Unspecified", description="Upstream data license.")
    tags: List[str] = Field(default_factory=list, description="Search/categorization tags.")
    parent_dataset_id: Optional[str] = Field(
        default=None,
        description="Existing dataset_id or slug to append a new immutable version to.",
    )
    alphabet_hint: str = Field(default="auto", description="Alphabet hint: auto | protein | dna | rna.")
    change_note: str = Field(default="Initial ingest", description="Version change note.")
    source_filename: str = Field(default="", description="Original FASTA filename.")


@router.get("")
def api_list_datasets(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """List all versioned datasets with latest version metadata, counts, and SHA-256 digests."""
    items = list_datasets(db)
    return {
        "total": len(items),
        "datasets": items,
    }


@router.post("/validate")
def api_validate_fasta(req: ValidateFastaRequest) -> Dict[str, Any]:
    """Validate FASTA formatting, extract header metadata, and compute descriptive sequence analytics."""
    return validate_and_analyze_fasta(
        req.fasta_text,
        alphabet_hint=req.alphabet_hint,
        include_plotly=True,
    )


@router.post("/ingest")
def api_ingest_dataset(
    req: IngestDatasetRequest,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Ingest FASTA text as a new dataset or immutable child version and register in ELSIG."""
    try:
        return ingest_dataset_version(
            db,
            fasta_text=req.fasta_text,
            name=req.name,
            slug=req.slug,
            description=req.description,
            organism=req.organism,
            source_uri=req.source_uri,
            source_license=req.source_license,
            tags=req.tags,
            parent_dataset_id=req.parent_dataset_id,
            alphabet_hint=req.alphabet_hint,
            change_note=req.change_note,
            source_filename=req.source_filename,
        )
    except FastaValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "FASTA validation failed.",
                "errors": exc.errors,
                "warnings": exc.validation.get("warnings", []),
            },
        ) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/ingest-file")
async def api_ingest_dataset_file(
    file: UploadFile = File(...),
    name: Optional[str] = Form(None),
    slug: Optional[str] = Form(None),
    description: str = Form(""),
    organism: Optional[str] = Form(None),
    source_uri: str = Form(""),
    source_license: str = Form("Unspecified"),
    tags: str = Form(""),
    parent_dataset_id: Optional[str] = Form(None),
    alphabet_hint: str = Form("auto"),
    change_note: str = Form("File upload ingest"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Ingest an uploaded FASTA file into an immutable SHA-256 versioned dataset."""
    raw_bytes = await file.read()
    try:
        fasta_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message": "Uploaded file is not valid UTF-8 text.", "errors": [str(exc)]},
        ) from exc

    parsed_tags = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    filename = file.filename or "uploaded.fasta"
    resolved_name = name or (Path(filename).stem if not parent_dataset_id else None)

    try:
        return ingest_dataset_version(
            db,
            fasta_text=fasta_text,
            name=resolved_name,
            slug=slug,
            description=description,
            organism=organism,
            source_uri=source_uri,
            source_license=source_license,
            tags=parsed_tags,
            parent_dataset_id=parent_dataset_id,
            alphabet_hint=alphabet_hint,
            change_note=change_note,
            source_filename=filename,
        )
    except FastaValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "FASTA validation failed.",
                "errors": exc.errors,
                "warnings": exc.validation.get("warnings", []),
            },
        ) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}/versions")
def api_get_dataset_versions(
    dataset_id: str,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return chronological immutable version history for a dataset."""
    try:
        return get_dataset_versions(db, dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}/versions/{version_id}")
def api_get_version_detail(
    dataset_id: str,
    version_id: str,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return full version descriptive analytics, per-sequence metrics, and Plotly figures."""
    try:
        return get_version_detail(db, dataset_id, version_id)
    except (DatasetNotFoundError, VersionNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}/diff")
def api_diff_dataset_versions(
    dataset_id: str,
    from_version: str = Query(..., description="Baseline version_id (or version number / 'v1')."),
    to_version: str = Query(..., description="Target version_id (or version number / 'v2' / 'latest')."),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return structural diff (added/removed/modified IDs, unchanged count, metric deltas) between versions."""
    try:
        return diff_dataset_versions(db, dataset_id, from_version, to_version)
    except (DatasetNotFoundError, VersionNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}/versions/{version_id}/rocrate")
def api_get_version_rocrate(
    dataset_id: str,
    version_id: str,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return W3C PROV-O / RO-Crate 1.1 JSON-LD provenance manifest for a dataset version."""
    try:
        return get_version_rocrate(db, dataset_id, version_id)
    except (DatasetNotFoundError, VersionNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
