"""System telemetry, database dialect transparency, and third-party license audit router."""
from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from config import PATHOGEN_REGISTRY
from db import (
    Dataset,
    DatasetVersion,
    EvidenceEdge,
    EvidenceNode,
    SimulationRun,
    VerifiedReference,
    get_db,
    get_db_status,
)
from esm_engine import ESM2Engine

router = APIRouter(prefix="/api/v1/system", tags=["System & Governance"])

LICENSE_AUDIT_INVENTORY: List[Dict[str, Any]] = [
    {
        "name": "EVEscape (Upstream Repository)",
        "category": "codebase",
        "license": "MIT License",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://github.com/OATML-Markslab/EVEscape",
        "notes": "Upstream code is MIT-licensed; verify third-party datasets (especially GISAID summaries) separately.",
    },
    {
        "name": "FastAPI / Starlette / Pydantic",
        "category": "backend_framework",
        "license": "MIT License",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://github.com/tiangolo/fastapi",
        "notes": "Permissive commercial-safe API stack.",
    },
    {
        "name": "SQLAlchemy 2.0 & Alembic",
        "category": "database_orm",
        "license": "MIT License",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://github.com/sqlalchemy/sqlalchemy",
        "notes": "Permissive ORM targeting PostgreSQL 16+.",
    },
    {
        "name": "PostgreSQL",
        "category": "database",
        "license": "PostgreSQL License",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://www.postgresql.org/about/licence/",
        "notes": "Permissive BSD/MIT-like open-source license.",
    },
    {
        "name": "Biopython",
        "category": "bioinformatics",
        "license": "Biopython License / BSD-3-Clause",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://github.com/biopython/biopython",
        "notes": "Used strictly for FASTA parsing, validation, and descriptive sequence analysis.",
    },
    {
        "name": "SciPy & NumPy",
        "category": "scientific_computing",
        "license": "BSD-3-Clause",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://github.com/scipy/scipy",
        "notes": "Core numerical ODE/DAE integrators and QMC sensitivity estimators.",
    },
    {
        "name": "Next.js & React",
        "category": "frontend_framework",
        "license": "MIT License",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://github.com/vercel/next.js",
        "notes": "Modern App Router web interface.",
    },
    {
        "name": "3Dmol.js",
        "category": "molecular_visualization",
        "license": "BSD-3-Clause",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://github.com/3dmol/3Dmol.js",
        "notes": "WebGL macromolecular structure viewer.",
    },
    {
        "name": "Three.js",
        "category": "3d_visualization",
        "license": "MIT License",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://github.com/mrdoob/three.js",
        "notes": "WebGL engine powering the interactive 3D human anatomical visualization.",
    },
    {
        "name": "Plotly.js",
        "category": "scientific_plotting",
        "license": "MIT License",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://github.com/plotly/plotly.js",
        "notes": "Interactive scientific charts, heatmaps, phase portraits, and convergence plots.",
    },
    {
        "name": "RCSB PDB Public Structures (data/structures/*.pdb)",
        "category": "scientific_dataset",
        "license": "CC0 1.0 Universal",
        "commercial_use_allowed": True,
        "attribution_required": False,
        "copyleft_risk": "none",
        "source_url": "https://www.rcsb.org/",
        "notes": "Public-domain experimental crystal/cryo-EM structures; citing primary PDB IDs is scientific best practice.",
    },
    {
        "name": "NIH HuBMAP Human Reference Atlas (HRA) 3D Organ GLBs",
        "category": "anatomical_assets",
        "license": "CC BY 4.0",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "none",
        "source_url": "https://humanatlas.io/3d-reference-library",
        "notes": "Commercial use allowed with required attribution to NIH HuBMAP HRA.",
    },
    {
        "name": "Human Protein Atlas (HPA v23) Reference Expression",
        "category": "scientific_dataset",
        "license": "CC BY-SA 3.0",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "share_alike_data",
        "source_url": "https://www.proteinatlas.org/about/licence",
        "notes": "CAUTION: ShareAlike obligation requires derivative HPA data tables to remain under CC BY-SA 3.0 if redistributed.",
    },
    {
        "name": "GTEx Portal v8 Summary Tissue Expression",
        "category": "scientific_dataset",
        "license": "GTEx Open-Access Summary Terms",
        "commercial_use_allowed": True,
        "attribution_required": True,
        "copyleft_risk": "terms_review",
        "source_url": "https://gtexportal.org/",
        "notes": "Aggregate tissue expression summaries are open-access; individual-level dbGaP genotypes are strictly restricted.",
    },
    {
        "name": "GISAID Summary Tables (results/summaries_with_gisaid/)",
        "category": "legacy_scientific_dataset",
        "license": "GISAID Data Access Agreement (EpiCoV Terms)",
        "commercial_use_allowed": False,
        "attribution_required": True,
        "copyleft_risk": "restricted_non_redistributable",
        "source_url": "https://gisaid.org/terms-of-use/",
        "notes": "CRITICAL COMMERCIAL RESTRICTION: GISAID-derived files in upstream EVEscape must be excluded from commercial SaaS redistribution unless explicitly licensed under GISAID terms.",
    },
]


@router.get("/health")
def system_health(db: Session = Depends(get_db)) -> Dict[str, Any]:
    db_status = get_db_status()
    esm = ESM2Engine.get_instance()
    counts = {
        "datasets": int(db.scalar(select(func.count()).select_from(Dataset)) or 0),
        "dataset_versions": int(db.scalar(select(func.count()).select_from(DatasetVersion)) or 0),
        "simulation_runs": int(db.scalar(select(func.count()).select_from(SimulationRun)) or 0),
        "evidence_nodes": int(db.scalar(select(func.count()).select_from(EvidenceNode)) or 0),
        "evidence_edges": int(db.scalar(select(func.count()).select_from(EvidenceEdge)) or 0),
        "verified_references": int(db.scalar(select(func.count()).select_from(VerifiedReference)) or 0),
    }
    return {
        "status": "ok",
        "platform": "PathoSim Scientific Research Platform",
        "version": "2.0.0",
        **db_status,
        "legacy_esm2_mode": esm.backend_mode,
        "legacy_pathogens_loaded": len(PATHOGEN_REGISTRY),
        "counts": counts,
    }


@router.get("/license-audit")
def license_audit() -> Dict[str, Any]:
    restricted = [item for item in LICENSE_AUDIT_INVENTORY if not item["commercial_use_allowed"]]
    share_alike = [item for item in LICENSE_AUDIT_INVENTORY if item["copyleft_risk"] == "share_alike_data"]
    return {
        "total_items": len(LICENSE_AUDIT_INVENTORY),
        "commercial_blockers_flagged": len(restricted),
        "share_alike_obligations_flagged": len(share_alike),
        "items": LICENSE_AUDIT_INVENTORY,
    }

