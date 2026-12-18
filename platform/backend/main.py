"""FastAPI backend for PathoSim Scientific Research Platform (with EVEscape baseline models)."""
from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CACHE_DIR, PATHOGEN_REGISTRY, REPO_ROOT, SAMPLE_DATA_DIR
from countermeasure_advisor import analyze_countermeasures, compute_site_trap_table
from data_infra import router as datasets_router, seed_datasets
from data_loader import get_wt_sequence, load_pathogen_sites_df
from db import SessionLocal, init_db
from esm_engine import ESM2Engine
from forecaster import get_top_mutations, parse_blind_fasta, score_strain_mutations
from math_engine import router as simulations_router, seed_baseline_simulations
from ode_simulator import simulate_within_host_ode
from research_graph import router as research_graph_router, seed_research_graph
from structures_service import router as structures_router
from system_router import router as system_router
from tropism_mapper import map_organ_tropism

def bootstrap_platform(warmup_esm: bool = False) -> Dict[str, Any]:
    """Initialize PostgreSQL/SQLAlchemy schema and idempotently seed verified platform data."""
    init_db()
    db = SessionLocal()
    try:
        graph_summary = seed_research_graph(db)
        dataset_summary = seed_datasets(db)
        sim_summary = seed_baseline_simulations(db)
    finally:
        db.close()
    if warmup_esm:
        ESM2Engine.get_instance()
    return {
        "research_graph": graph_summary,
        "datasets": dataset_summary,
        "simulations": sim_summary,
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bootstrap_platform(warmup_esm=True)
    yield


app = FastAPI(
    title="PathoSim // Scientific Research Intelligence Platform",
    version="2.0.0",
    lifespan=lifespan,
    description=(
        "Evidence-Linked Scientific Intelligence Graph (ELSIG), reproducible biological sequence data infrastructure, "
        "3D molecular & anatomical visualization APIs, reusable SciPy numerical simulation framework, "
        "and integrated PathoSim / EVEscape research workflows."
    ),
)

_cors_origins_env = os.environ.get(
    "PATHOSIM_CORS_ORIGINS",
    os.environ.get(
        "AEGISSCI_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    ),
)
_cors_origins = [o.strip() for o in _cors_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount new v1 modular scientific platform routers
app.include_router(system_router)
app.include_router(research_graph_router)
app.include_router(datasets_router)
app.include_router(structures_router)
app.include_router(simulations_router)


class FastaAnalyzeRequest(BaseModel):
    fasta_text: str
    pathogen: str = "auto"


class TropismRequest(BaseModel):
    pathogen: str = "sars2_spike"
    mutations: List[str] = Field(default_factory=list)
    viability_factor: float = 1.0


class OdeRequest(BaseModel):
    receptor_affinity: float = 1.0
    antibody_neutralization: float = 0.65
    escape_fraction: float = 0.55
    viability_factor: float = 1.0
    preexisting_immunity: float = 0.25
    inoculum_log10: float = 3.5
    antibiotic_dose: float = 0.0
    fold_mic: float = 1.0
    organ_tropism: Optional[Dict[str, float]] = None
    duration_days: float = 21.0
    include_msw: bool = True


def _parse_mut_strings(mut_strings: List[str], wt_seq: str) -> List[tuple[str, int, str]]:
    out: List[tuple[str, int, str]] = []
    for s in mut_strings:
        s = s.strip().upper()
        if len(s) >= 3 and s[0].isalpha() and s[-1].isalpha() and s[1:-1].isdigit():
            pos = int(s[1:-1])
            wt = s[0]
            mut = s[-1]
            if 1 <= pos <= len(wt_seq):
                out.append((wt_seq[pos - 1], pos, mut))
    return out


@app.get("/api/health")
def health() -> Dict[str, Any]:
    esm = ESM2Engine.get_instance()
    return {
        "status": "ok",
        "esm2_mode": esm.backend_mode,
        "esm2_model": esm.model_name,
        "device": str(esm.device),
        "pathogens_loaded": len(PATHOGEN_REGISTRY),
    }


@app.get("/api/pathogens")
def list_pathogens() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for pid, cfg in PATHOGEN_REGISTRY.items():
        wt_seq = get_wt_sequence(pid)
        items.append(
            {
                "id": pid,
                "name": cfg["name"],
                "short_name": cfg["short_name"],
                "organism": cfg["organism"],
                "kind": cfg["kind"],
                "uniprot_id": cfg["uniprot_id"],
                "sequence_length": len(wt_seq),
                "conformations": list(cfg["pdb_files"].keys()),
                "default_conformation": cfg["default_conformation"],
                "key_receptors": cfg["key_receptors"],
                "domains": cfg["domains"],
            }
        )
    return items


@app.get("/api/mutations/{pathogen}")
def list_top_mutations(
    pathogen: str,
    limit: int = Query(120, ge=10, le=500),
    domain: Optional[str] = None,
) -> Dict[str, Any]:
    if pathogen not in PATHOGEN_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown pathogen: {pathogen}")
    return {
        "pathogen": pathogen,
        "mutations": get_top_mutations(pathogen, limit=limit, domain_filter=domain),
    }


@app.get("/api/sample-fasta/{kind}")
def get_sample_fasta(kind: str) -> Dict[str, str]:
    sample_map = {
        "sars2": ("blind_test_mutants.fasta", "sars2_spike"),
        "mtb_amr": ("blind_test_mtb_amr.fasta", "mtb_rpob_amr"),
        "flu_h1": ("blind_test_flu_h1.fasta", "flu_h1"),
        "hiv_env": ("blind_test_hiv_env.fasta", "hiv_env"),
    }
    if kind not in sample_map:
        raise HTTPException(status_code=404, detail=f"Unknown sample FASTA kind: {kind}")
    fname, pathogen = sample_map[kind]
    path = SAMPLE_DATA_DIR / fname
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample FASTA not generated yet")
    return {
        "kind": kind,
        "pathogen": pathogen,
        "filename": path.name,
        "fasta_text": path.read_text(encoding="utf-8"),
    }


def _run_fasta_pipeline(fasta_text: str, pathogen: str) -> Dict[str, Any]:
    parsed = parse_blind_fasta(fasta_text, pathogen=pathogen)
    if not parsed:
        raise HTTPException(status_code=400, detail="No valid FASTA records found in input.")

    analyzed_strains: List[Dict[str, Any]] = []
    for rec in parsed:
        pid = rec["pathogen"]
        muts = rec["mutations"]
        scored = score_strain_mutations(pid, muts)
        tropism = map_organ_tropism(
            pid,
            muts,
            viability_factor=scored["ode_preset"]["viability_factor"],
        )
        # Convert 0-100 organ tropism scores into relative ODE multipliers centered at WT
        organ_mults = {
            o["organ"]: round(max(0.4, min(2.2, o["mutant_score"] / max(o["wt_score"], 1.0))), 3)
            for o in tropism["organs"]
        }
        ode_preset = {
            "receptor_affinity": tropism["pathway_profile"]["receptor_affinity_mult"],
            "antibody_neutralization": 0.65 if pid != "mtb_rpob_amr" else 0.25,
            "escape_fraction": scored["ode_preset"]["escape_fraction"],
            "viability_factor": scored["ode_preset"]["viability_factor"],
            "antibiotic_dose": 1.8 if pid == "mtb_rpob_amr" else 0.0,
            "fold_mic": scored["ode_preset"]["fold_mic"],
            "organ_tropism": organ_mults,
        }
        analyzed_strains.append(
            {
                "strain_id": rec["strain_id"],
                "description": rec["description"],
                "pathogen": pid,
                "sequence_length": rec["sequence_length"],
                "mutation_codes": [f"{w}{p}{m}" for w, p, m in muts],
                **scored,
                "tropism": tropism,
                "ode_preset": ode_preset,
            }
        )

    # Sort descending by strain_threat_score so threats rise cleanly to the top
    analyzed_strains.sort(key=lambda s: s["strain_threat_score"], reverse=True)
    primary_pid = analyzed_strains[0]["pathogen"]
    threats_count = sum(1 for s in analyzed_strains if s["is_threat"])
    decoys_count = len(analyzed_strains) - threats_count

    return {
        "detected_pathogen": primary_pid,
        "total_strains": len(analyzed_strains),
        "threats_flagged": threats_count,
        "decoys_filtered": decoys_count,
        "strains": analyzed_strains,
    }


@app.post("/api/analyze-fasta")
async def analyze_fasta_json(req: FastaAnalyzeRequest) -> Dict[str, Any]:
    return _run_fasta_pipeline(req.fasta_text, req.pathogen)


@app.post("/api/analyze-fasta-file")
async def analyze_fasta_file(
    file: UploadFile = File(...),
    pathogen: str = Form("auto"),
) -> Dict[str, Any]:
    content = (await file.read()).decode("utf-8", errors="ignore")
    return _run_fasta_pipeline(content, pathogen)


@app.post("/api/tropism")
def compute_tropism(req: TropismRequest) -> Dict[str, Any]:
    if req.pathogen not in PATHOGEN_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown pathogen: {req.pathogen}")
    wt_seq = get_wt_sequence(req.pathogen)
    muts = _parse_mut_strings(req.mutations, wt_seq)
    return map_organ_tropism(req.pathogen, muts, viability_factor=req.viability_factor)


@app.post("/api/simulate-ode")
def simulate_ode(req: OdeRequest) -> Dict[str, Any]:
    return simulate_within_host_ode(
        receptor_affinity=req.receptor_affinity,
        antibody_neutralization=req.antibody_neutralization,
        escape_fraction=req.escape_fraction,
        viability_factor=req.viability_factor,
        preexisting_immunity=req.preexisting_immunity,
        inoculum_log10=req.inoculum_log10,
        antibiotic_dose=req.antibiotic_dose,
        fold_mic=req.fold_mic,
        organ_tropism=req.organ_tropism,
        duration_days=req.duration_days,
        include_msw=req.include_msw,
    )


@app.get("/api/countermeasures/{pathogen}")
def get_countermeasures(
    pathogen: str,
    mutations: Optional[str] = Query(None, description="Comma-separated mutations e.g. E484K,N501Y"),
) -> Dict[str, Any]:
    if pathogen not in PATHOGEN_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown pathogen: {pathogen}")
    mut_positions: List[int] = []
    if mutations:
        wt_seq = get_wt_sequence(pathogen)
        parsed = _parse_mut_strings(mutations.split(","), wt_seq)
        mut_positions = [p for _, p, _ in parsed]
    return analyze_countermeasures(pathogen, mutant_positions=mut_positions)


@app.get("/api/structure/{pathogen}/pdb", response_class=PlainTextResponse)
def get_annotated_pdb(
    pathogen: str,
    mode: str = Query("escape", pattern="^(escape|trap)$"),
    conformation: Optional[str] = Query(None),
) -> str:
    """Serve PDB text with B-factor column dynamically populated by EVEscape or Evolutionary Trap scores (0..100)."""
    if pathogen not in PATHOGEN_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown pathogen: {pathogen}")
    cfg = PATHOGEN_REGISTRY[pathogen]
    conf = conformation or cfg["default_conformation"]
    pdb_path = cfg["pdb_files"].get(conf) or next(iter(cfg["pdb_files"].values()))
    if not pdb_path.exists():
        raise HTTPException(status_code=404, detail="PDB file not found")

    if mode == "trap":
        site_df = compute_site_trap_table(pathogen)
        score_map = dict(zip(site_df["i"].astype(int), site_df["trap_score"].astype(float)))
    else:
        site_df = load_pathogen_sites_df(pathogen).dropna(subset=["evescape"])
        vals = site_df["evescape"].astype(float)
        lo, hi = float(vals.min()), float(vals.max())
        norm = ((vals - lo) / max(hi - lo, 1e-6)) * 100.0
        score_map = dict(zip(site_df["i"].astype(int), norm))

    out_lines: List[str] = []
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 66:
                try:
                    resseq = int(line[22:26])
                    b_val = score_map.get(resseq, 25.0)
                    b_val = max(0.0, min(99.99, float(b_val)))
                    # PDB columns 61-66 (0-indexed 60:66) hold the B-factor
                    line = line[:60] + f"{b_val:6.2f}" + line[66:]
                except ValueError:
                    pass
            out_lines.append(line)
    return "".join(out_lines)


@app.get("/api/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    eval_json = CACHE_DIR / "eval_metrics.json"
    eval_md = REPO_ROOT / "EVAL_REPORT.md"
    if not eval_json.exists():
        raise HTTPException(status_code=404, detail="Evaluation metrics not generated yet. Run run_temporal_eval.py.")
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    data["eval_report_md"] = eval_md.read_text(encoding="utf-8") if eval_md.exists() else ""
    return data
