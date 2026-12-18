"""Public RCSB PDB Structure Catalog, Descriptive Structural Analytics & Reference Tissue Expression API."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from config import PATHOGEN_REGISTRY, REPO_ROOT
from countermeasure_advisor import compute_site_trap_table
from data_loader import load_pathogen_sites_df
from tropism_mapper import HPA_GTEX_RECEPTOR_TABLE, ORGAN_LABELS

STRUCTURES_DIR = REPO_ROOT / "data" / "structures"

# Kyte-Doolittle hydropathy index (1982) for 3-letter PDB residue names
KD_HYDROPATHY_3: Dict[str, float] = {
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5,
    "MET": 1.9, "ALA": 1.8, "GLY": -0.4, "THR": -0.7, "SER": -0.8,
    "TRP": -0.9, "TYR": -1.3, "PRO": -1.6, "HIS": -3.2, "GLU": -3.5,
    "GLN": -3.5, "ASP": -3.5, "ASN": -3.5, "LYS": -3.9, "ARG": -4.5,
}

# Mapping from structure filename stem to PDB ID and linked pathogen dataset if available
STRUCTURE_LINKS: Dict[str, Dict[str, str]] = {
    "6vyb": {"pdb_id": "6VYB", "linked_pathogen_id": "sars2_spike", "conformation": "Open (1-RBD up)"},
    "6vxx": {"pdb_id": "6VXX", "linked_pathogen_id": "sars2_spike", "conformation": "Closed (3-RBD down)"},
    "7bnn": {"pdb_id": "7BNN", "linked_pathogen_id": "sars2_spike", "conformation": "D614G Prefusion"},
    "7cab": {"pdb_id": "7CAB", "linked_pathogen_id": "sars2_spike", "conformation": "RBD-Antibody Complex"},
    "1rvx_no_HETATM": {"pdb_id": "1RVX", "linked_pathogen_id": "flu_h1", "conformation": "1934 H1 Hemagglutinin"},
    "5FYL_Env_trimer": {"pdb_id": "5FYL", "linked_pathogen_id": "hiv_env", "conformation": "BG505 SOSIP.664 Trimer"},
    "7tfo_env": {"pdb_id": "7TFO", "linked_pathogen_id": "hiv_env", "conformation": "HIV-1 Env Trimer"},
    "7puy_no_hetatm": {"pdb_id": "7PUY", "linked_pathogen_id": "lassa_gp", "conformation": "Prefusion GPC Trimer"},
    "7tyo_7txz_no_hetatm": {"pdb_id": "7TYO", "linked_pathogen_id": "nipah_g", "conformation": "G Ectodomain Tetramer"},
    "5evm_no_hetatm": {"pdb_id": "5EVM", "linked_pathogen_id": "", "conformation": "Nipah Fusion Protein F"},
}

GENE_ANNOTATIONS: Dict[str, Dict[str, str]] = {
    "ACE2": {"full_name": "Angiotensin Converting Enzyme 2", "function": "Carboxypeptidase; renin-angiotensin regulation & epithelial receptor"},
    "TMPRSS2": {"full_name": "Transmembrane Serine Protease 2", "function": "Type II transmembrane epithelial serine protease"},
    "CTSL": {"full_name": "Cathepsin L", "function": "Lysosomal/endosomal cysteine protease involved in protein degradation"},
    "FURIN": {"full_name": "Furin (Paired Basic Amino Acid Cleaving Enzyme)", "function": "Golgi/surface proprotein convertase cleaving polybasic motifs"},
    "NRP1": {"full_name": "Neuropilin 1", "function": "Cell-surface vascular & axonal guidance co-receptor"},
    "ST6GAL1": {"full_name": "ST6 Beta-Galactoside Alpha-2,6-Sialyltransferase 1", "function": "Catalyzes alpha-2,6 sialylation of N-glycans"},
    "ST3GAL4": {"full_name": "ST3 Beta-Galactoside Alpha-2,3-Sialyltransferase 4", "function": "Catalyzes alpha-2,3 sialylation of glycoproteins/glycolipids"},
    "CD4": {"full_name": "CD4 Molecule", "function": "T-helper lymphocyte surface glycoprotein co-receptor"},
    "CCR5": {"full_name": "C-C Motif Chemokine Receptor 5", "function": "Leukocyte chemotaxis G-protein coupled receptor"},
    "CXCR4": {"full_name": "C-X-C Motif Chemokine Receptor 4", "function": "Stromal-derived factor-1 chemokine GPCR"},
    "DAG1": {"full_name": "Dystroglycan 1", "function": "Extracellular matrix laminin-binding adhesion complex"},
    "EFNB2": {"full_name": "Ephrin B2", "function": "Transmembrane endothelial & neural signaling ligand"},
    "TLR2": {"full_name": "Toll-Like Receptor 2", "function": "Innate immune pattern-recognition receptor on myeloid cells"},
}

router = APIRouter(prefix="/api/v1", tags=["Structures & Anatomy"])


class DistanceRequest(BaseModel):
    chain_a: str = "A"
    resi_a: int
    chain_b: str = "A"
    resi_b: int


@lru_cache(maxsize=32)
def _parse_pdb_summary(pdb_path_str: str) -> Dict[str, Any]:
    path = Path(pdb_path_str)
    stem = path.stem
    link_info = STRUCTURE_LINKS.get(stem, {})
    pdb_id = link_info.get("pdb_id") or stem[:4].upper()
    classification = "MACROMOLECULAR STRUCTURE"
    deposition_date = "Unknown"
    title_parts: List[str] = []
    chains_residues: Dict[str, set[int]] = {}
    atom_count = 0
    bfactors: List[float] = []
    hydropathies: List[float] = []
    ca_coords: List[Tuple[float, float, float]] = []

    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("HEADER"):
                cls_str = line[10:50].strip()
                if cls_str:
                    classification = cls_str
                date_str = line[50:59].strip()
                if date_str:
                    deposition_date = date_str
                id_str = line[62:66].strip()
                if id_str and len(id_str) == 4:
                    pdb_id = id_str.upper()
            elif line.startswith("TITLE"):
                chunk = line[10:80].strip()
                if chunk:
                    title_parts.append(chunk)
            elif line.startswith("ATOM") and len(line) >= 54:
                atom_count += 1
                chain = line[21].strip() or "A"
                atom_name = line[12:16].strip()
                resn = line[17:20].strip().upper()
                try:
                    resseq = int(line[22:26])
                except ValueError:
                    continue
                chains_residues.setdefault(chain, set()).add(resseq)
                if atom_name == "CA":
                    try:
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])
                        ca_coords.append((x, y, z))
                    except ValueError:
                        pass
                    if len(line) >= 66:
                        try:
                            bfactors.append(float(line[60:66]))
                        except ValueError:
                            pass
                    if resn in KD_HYDROPATHY_3:
                        hydropathies.append(KD_HYDROPATHY_3[resn])

    title = " ".join(title_parts).strip() or f"RCSB PDB Structure {pdb_id}"
    chain_summaries = []
    total_residues = 0
    for ch in sorted(chains_residues.keys()):
        res_set = sorted(chains_residues[ch])
        total_residues += len(res_set)
        chain_summaries.append(
            {
                "chain": ch,
                "residue_count": len(res_set),
                "min_resi": res_set[0] if res_set else 0,
                "max_resi": res_set[-1] if res_set else 0,
            }
        )

    b_arr = np.array(bfactors, dtype=float) if bfactors else np.array([0.0])
    h_arr = np.array(hydropathies, dtype=float) if hydropathies else np.array([0.0])
    bbox = None
    if ca_coords:
        arr = np.array(ca_coords, dtype=float)
        mins = arr.min(axis=0)
        maxs = arr.max(axis=0)
        bbox = {
            "x_span_angstrom": round(float(maxs[0] - mins[0]), 2),
            "y_span_angstrom": round(float(maxs[1] - mins[1]), 2),
            "z_span_angstrom": round(float(maxs[2] - mins[2]), 2),
        }

    return {
        "structure_id": stem.lower(),
        "pdb_id": pdb_id,
        "filename": path.name,
        "file_size_kb": round(path.stat().st_size / 1024.0, 1),
        "title": title,
        "classification": classification,
        "deposition_date": deposition_date,
        "conformation_note": link_info.get("conformation", "Experimental PDB assembly"),
        "chains": [c["chain"] for c in chain_summaries],
        "chain_details": chain_summaries,
        "residue_count": total_residues,
        "atom_count": atom_count,
        "bfactor_stats": {
            "min": round(float(np.min(b_arr)), 2),
            "median": round(float(np.median(b_arr)), 2),
            "max": round(float(np.max(b_arr)), 2),
            "mean": round(float(np.mean(b_arr)), 2),
        },
        "hydropathy_mean_kd": round(float(np.mean(h_arr)), 3),
        "bounding_box": bbox,
        "linked_pathogen_id": link_info.get("linked_pathogen_id", "") or None,
        "source_url": f"https://www.rcsb.org/structure/{pdb_id}",
        "license": "CC0 1.0 Universal (RCSB PDB Public Domain)",
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
    }


def _resolve_structure_path(structure_id: str) -> Path:
    sid = structure_id.lower().strip()
    if not STRUCTURES_DIR.exists():
        raise HTTPException(status_code=404, detail="Structures directory not found")
    for p in sorted(STRUCTURES_DIR.glob("*.pdb")):
        if p.stem.lower() == sid or p.stem.lower().startswith(sid + "_") or p.stem[:4].lower() == sid:
            return p
    raise HTTPException(status_code=404, detail=f"Structure '{structure_id}' not found")


def list_all_structures() -> List[Dict[str, Any]]:
    if not STRUCTURES_DIR.exists():
        return []
    return [_parse_pdb_summary(str(p)) for p in sorted(STRUCTURES_DIR.glob("*.pdb"))]


@router.get("/structures")
def get_structures_catalog() -> Dict[str, Any]:
    items = list_all_structures()
    return {
        "count": len(items),
        "source_repository": "RCSB Protein Data Bank (local mirror in data/structures/)",
        "license": "CC0 1.0 Universal",
        "structures": items,
    }


@router.get("/structures/{structure_id}/analysis")
def get_structure_analysis(structure_id: str) -> Dict[str, Any]:
    path = _resolve_structure_path(structure_id)
    summary = _parse_pdb_summary(str(path))
    linked_pid = summary.get("linked_pathogen_id")
    domains = PATHOGEN_REGISTRY[linked_pid]["domains"] if linked_pid and linked_pid in PATHOGEN_REGISTRY else []
    return {
        **summary,
        "domains": domains,
    }


@router.get("/structures/{structure_id}/pdb", response_class=PlainTextResponse)
def get_structure_pdb_text(
    structure_id: str,
    mode: str = Query("bfactor", pattern="^(bfactor|hydropathy|chain|evescape|trap)$"),
) -> str:
    path = _resolve_structure_path(structure_id)
    summary = _parse_pdb_summary(str(path))
    linked_pid = summary.get("linked_pathogen_id")

    if mode == "bfactor":
        return path.read_text(encoding="utf-8", errors="ignore")

    score_map: Dict[int, float] = {}
    if mode in {"evescape", "trap"} and linked_pid and linked_pid in PATHOGEN_REGISTRY:
        if mode == "trap":
            site_df = compute_site_trap_table(linked_pid)
            score_map = dict(zip(site_df["i"].astype(int), site_df["trap_score"].astype(float)))
        else:
            site_df = load_pathogen_sites_df(linked_pid).dropna(subset=["evescape"])
            vals = site_df["evescape"].astype(float)
            lo, hi = float(vals.min()), float(vals.max())
            norm = ((vals - lo) / max(hi - lo, 1e-6)) * 100.0
            score_map = dict(zip(site_df["i"].astype(int), norm))

    chain_idx_map = {ch: idx for idx, ch in enumerate(summary["chains"])}
    n_chains = max(len(chain_idx_map), 1)
    out_lines: List[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 66:
                try:
                    resseq = int(line[22:26])
                    resn = line[17:20].strip().upper()
                    ch = line[21].strip() or "A"
                    if mode == "hydropathy":
                        # Map Kyte-Doolittle [-4.5, +4.5] -> [0, 99.99]
                        kd = KD_HYDROPATHY_3.get(resn, 0.0)
                        b_val = ((kd + 4.5) / 9.0) * 99.99
                    elif mode == "chain":
                        b_val = (chain_idx_map.get(ch, 0) / max(n_chains - 1, 1)) * 90.0 + 5.0
                    elif score_map:
                        b_val = score_map.get(resseq, 25.0)
                    else:
                        b_val = float(line[60:66])
                    b_val = max(0.0, min(99.99, float(b_val)))
                    line = line[:60] + f"{b_val:6.2f}" + line[66:]
                except ValueError:
                    pass
            out_lines.append(line)
    return "".join(out_lines)


@router.post("/structures/{structure_id}/distance")
def measure_residue_distance(structure_id: str, req: DistanceRequest) -> Dict[str, Any]:
    path = _resolve_structure_path(structure_id)
    ca_map: Dict[Tuple[str, int], Tuple[str, np.ndarray]] = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                ch = line[21].strip() or "A"
                try:
                    resseq = int(line[22:26])
                    resn = line[17:20].strip()
                    pt = np.array(
                        [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                        dtype=np.float64,
                    )
                    ca_map[(ch, resseq)] = (resn, pt)
                except ValueError:
                    continue

    key_a = (req.chain_a.strip() or "A", req.resi_a)
    key_b = (req.chain_b.strip() or "A", req.resi_b)
    if key_a not in ca_map:
        raise HTTPException(status_code=404, detail=f"C-alpha atom not found for Chain {key_a[0]} residue {key_a[1]}")
    if key_b not in ca_map:
        raise HTTPException(status_code=404, detail=f"C-alpha atom not found for Chain {key_b[0]} residue {key_b[1]}")

    resn_a, pt_a = ca_map[key_a]
    resn_b, pt_b = ca_map[key_b]
    dist = float(np.linalg.norm(pt_a - pt_b))
    return {
        "structure_id": structure_id,
        "residue_a": f"{resn_a}{key_a[1]} (Chain {key_a[0]})",
        "residue_b": f"{resn_b}{key_b[1]} (Chain {key_b[0]})",
        "distance_angstrom": round(dist, 3),
        "coords_a": [round(float(v), 3) for v in pt_a],
        "coords_b": [round(float(v), 3) for v in pt_b],
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
    }


@router.get("/anatomy/tissues")
def get_tissue_expression_atlas() -> Dict[str, Any]:
    """Return reference baseline human tissue expression profiles for 3D anatomy & Plotly exploration."""
    organs_order = ["nasal", "lung", "gut", "cns", "liver"]
    genes = sorted(list(HPA_GTEX_RECEPTOR_TABLE["lung"].keys()))
    z_matrix = [[HPA_GTEX_RECEPTOR_TABLE[org][g] for org in organs_order] for g in genes]

    tissues = []
    for org in organs_order:
        expr = HPA_GTEX_RECEPTOR_TABLE[org]
        sorted_genes = sorted(expr.items(), key=lambda kv: kv[1], reverse=True)
        tissues.append(
            {
                "organ": org,
                "label": ORGAN_LABELS[org],
                "model_glb_path": f"/models/{'larynx' if org == 'nasal' else ('brain' if org == 'cns' else org)}.glb",
                "expression_ntpm": expr,
                "top_expressed_genes": [{"gene": g, "ntpm": v} for g, v in sorted_genes[:5]],
                "mean_panel_ntpm": round(float(np.mean(list(expr.values()))), 2),
            }
        )

    plotly_heatmap = {
        "data": [
            {
                "type": "heatmap",
                "x": [ORGAN_LABELS[o] for o in organs_order],
                "y": genes,
                "z": z_matrix,
                "colorscale": "Tealgrn",
                "hovertemplate": "Gene: %{y}<br>Tissue: %{x}<br>Expression: %{z:.1f} nTPM<extra></extra>",
                "colorbar": {"title": "nTPM"},
            }
        ],
        "layout": {
            "title": "Reference Baseline Tissue Expression Panel (nTPM)",
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(9,9,11,0.6)",
            "font": {"color": "#E4E4E7", "family": "JetBrains Mono, monospace", "size": 11},
            "margin": {"l": 90, "r": 25, "t": 42, "b": 70},
        },
    }

    return {
        "epistemic_status": "LITERATURE_REPORTED",
        "provenance": {
            "primary_sources": [
                {
                    "name": "Human Protein Atlas (HPA) v23",
                    "url": "https://www.proteinatlas.org/",
                    "license": "CC BY-SA 3.0",
                },
                {
                    "name": "GTEx Portal v8 Consensus Tissue Expression",
                    "url": "https://gtexportal.org/",
                    "license": "Open Access Summary Statistics (dbGaP/GTEx Terms)",
                },
                {
                    "name": "NIH HuBMAP Human Reference Atlas (HRA) 3D Organ Models",
                    "url": "https://humanatlas.io/3d-reference-library",
                    "license": "CC BY 4.0",
                },
            ],
            "validation_note": (
                "Expression values represent curated baseline reference transcript levels (nTPM) for exploratory "
                "anatomical visualization. Downstream pathogen tropism scores in the preserved legacy PathoSim module "
                "are computational heuristics requiring experimental validation."
            ),
        },
        "organs": tissues,
        "genes": [
            {"symbol": g, **GENE_ANNOTATIONS.get(g, {"full_name": g, "function": "Reference gene marker"})}
            for g in genes
        ],
        "plotly_heatmap": plotly_heatmap,
    }

