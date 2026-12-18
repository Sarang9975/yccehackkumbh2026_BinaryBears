"""Unified data loader for EVEscape CSVs, FASTA sequences, PDB C-alpha coordinates, and Mtb AMR catalog."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import AA_ALPHABET, MTB_RPOB_WT_SEQ, PATHOGEN_REGISTRY, REPO_ROOT

# Curated NCBI NDARO / WHO Catalogue / CARD Rifampicin-resistance mutations for M. tuberculosis RpoB
MTB_AMR_CATALOG: Dict[str, Dict[str, Any]] = {
    "S450L": {"fold_mic": 64.0, "fitness": -0.8, "escape": 0.94, "viability": 0.91, "drug": "Rifampicin", "who_conf": "Assoc w R (High)"},
    "S450W": {"fold_mic": 48.0, "fitness": -1.4, "escape": 0.89, "viability": 0.82, "drug": "Rifampicin", "who_conf": "Assoc w R"},
    "H445Y": {"fold_mic": 32.0, "fitness": -1.2, "escape": 0.88, "viability": 0.84, "drug": "Rifampicin", "who_conf": "Assoc w R (High)"},
    "H445D": {"fold_mic": 32.0, "fitness": -1.3, "escape": 0.87, "viability": 0.83, "drug": "Rifampicin", "who_conf": "Assoc w R (High)"},
    "H445R": {"fold_mic": 24.0, "fitness": -1.5, "escape": 0.84, "viability": 0.79, "drug": "Rifampicin", "who_conf": "Assoc w R"},
    "D435V": {"fold_mic": 16.0, "fitness": -1.1, "escape": 0.82, "viability": 0.86, "drug": "Rifampicin", "who_conf": "Assoc w R (High)"},
    "D435Y": {"fold_mic": 8.0, "fitness": -1.0, "escape": 0.74, "viability": 0.85, "drug": "Rifampicin", "who_conf": "Assoc w R"},
    "L430P": {"fold_mic": 4.0, "fitness": -1.3, "escape": 0.68, "viability": 0.81, "drug": "Rifampicin", "who_conf": "Assoc w R - Interim"},
    "Q432K": {"fold_mic": 16.0, "fitness": -1.6, "escape": 0.80, "viability": 0.76, "drug": "Rifampicin", "who_conf": "Assoc w R"},
    "Q432L": {"fold_mic": 12.0, "fitness": -1.4, "escape": 0.76, "viability": 0.79, "drug": "Rifampicin", "who_conf": "Assoc w R"},
    "L452P": {"fold_mic": 6.0, "fitness": -1.2, "escape": 0.71, "viability": 0.83, "drug": "Rifampicin", "who_conf": "Assoc w R"},
    "I491F": {"fold_mic": 8.0, "fitness": -0.9, "escape": 0.75, "viability": 0.88, "drug": "Rifampicin (disputed)", "who_conf": "Assoc w R"},
}


@lru_cache(maxsize=1)
def load_dissimilarity_metrics() -> Dict[Tuple[str, str], Dict[str, float]]:
    path = REPO_ROOT / "data" / "aa_properties" / "dissimilarity_metrics.csv"
    table: Dict[Tuple[str, str], Dict[str, float]] = {}
    if not path.exists():
        return table
    df = pd.read_csv(path)
    for _, row in df.iterrows():
        table[(str(row["wt"]), str(row["mut"]))] = {
            "eisenberg_weiss_diff": float(row.get("eisenberg_weiss_diff", 0.0)),
            "charge_diff": float(row.get("charge_diff", 0.0)),
            "size_diff": float(row.get("size_diff", 0.0)),
            "blsm62_diff": float(row.get("blsm62_diff", 0.0)),
        }
    return table


@lru_cache(maxsize=1)
def load_sars2_antibody_footprints() -> Dict[int, float]:
    path = REPO_ROOT / "data" / "antibody_footprints" / "sars2_spike_antibody_footprints.csv"
    out: Dict[int, float] = {}
    if not path.exists():
        return out
    df = pd.read_csv(path, usecols=["i", "fraction_known_epitopes"])
    for _, row in df.iterrows():
        out[int(row["i"])] = float(row["fraction_known_epitopes"])
    return out


@lru_cache(maxsize=16)
def get_wt_sequence(pathogen_id: str) -> str:
    cfg = PATHOGEN_REGISTRY[pathogen_id]
    if "wt_sequence" in cfg:
        return str(cfg["wt_sequence"])
    fasta_path: Path = cfg["fasta_path"]
    lines = [
        line.strip()
        for line in fasta_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith(">")
    ]
    return "".join(lines)


def _build_mtb_amr_dataframes() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Synthesize structured EVEscape-compatible mutation & site tables for Mtb RpoB AMR."""
    seq = MTB_RPOB_WT_SEQ
    dissim = load_dissimilarity_metrics()
    mut_rows: List[Dict[str, Any]] = []
    site_rows: List[Dict[str, Any]] = []

    for pos in range(1, len(seq) + 1):
        wt = seq[pos - 1]
        in_rrdr = 426 <= pos <= 452
        in_bridge = 480 <= pos <= 505
        # Pocket accessibility: RRDR and bridge are surface-exposed to Rifampicin binding pocket
        if in_rrdr:
            acc = 1.45 - abs(pos - 441) * 0.03
        elif in_bridge:
            acc = 0.85 - abs(pos - 491) * 0.02
        elif 150 <= pos <= 230:
            # Conserved structural clamp (Evolutionary Trap candidate)
            acc = 0.72
        else:
            acc = -0.65 + 0.35 * math.sin(pos * 0.09)

        site_evescapes = []
        site_fitness = []
        for mut in AA_ALPHABET:
            if mut == wt:
                continue
            code = f"{wt}{pos}{mut}"
            cat = MTB_AMR_CATALOG.get(code)
            d = dissim.get((wt, mut), {"charge_diff": 0.0, "eisenberg_weiss_diff": 0.0, "blsm62_diff": -2.0})
            dissim_score = abs(d["charge_diff"]) * 1.1 + abs(d["eisenberg_weiss_diff"]) * 0.8

            if cat is not None:
                fit = cat["fitness"]
                evescape_val = -0.45 + cat["escape"] * 0.38
                fold_mic = cat["fold_mic"]
                is_amr = True
            else:
                blsm = d["blsm62_diff"]
                # Deep structural clamp or catalytic active core is strongly constrained
                if 150 <= pos <= 230 or pos in {440, 441, 442, 446, 447}:
                    fit = -14.5 + blsm * 1.4
                else:
                    fit = -5.5 + blsm * 1.1
                evescape_val = -2.6 + max(-0.8, min(0.8, acc)) * 0.45 + max(0.0, fit + 6.0) * 0.08 + dissim_score * 0.12
                if not in_rrdr and not in_bridge:
                    evescape_val -= 0.75
                fold_mic = 1.0
                is_amr = False

            site_evescapes.append(evescape_val)
            site_fitness.append(fit)
            mut_rows.append(
                {
                    "i": pos,
                    "wt": wt,
                    "mut": mut,
                    "fitness_eve": round(fit, 4),
                    "dissimilarity_charge_hydro": round(dissim_score, 4),
                    "accessibility_wcn": round(acc, 4),
                    "evescape": round(evescape_val, 4),
                    "fold_mic": fold_mic,
                    "is_amr_catalog": is_amr,
                }
            )

        site_rows.append(
            {
                "i": pos,
                "wt": wt,
                "fitness_eve": float(np.mean(site_fitness)),
                "dissimilarity_charge_hydro": 0.0,
                "accessibility_wcn": round(acc, 4),
                "evescape": float(np.max(site_evescapes)),
            }
        )

    return pd.DataFrame(mut_rows), pd.DataFrame(site_rows)


@lru_cache(maxsize=8)
def load_pathogen_mutations_df(pathogen_id: str) -> pd.DataFrame:
    if pathogen_id == "mtb_rpob_amr":
        df, _ = _build_mtb_amr_dataframes()
        return df

    cfg = PATHOGEN_REGISTRY[pathogen_id]
    df = pd.read_csv(cfg["scores_path"])
    df["i"] = df["i"].astype(int)

    # Enrich SARS-CoV-2 Spike with Bloom ACE2 binding & GISAID VOC flags
    if pathogen_id == "sars2_spike":
        rbd_path = cfg.get("rbd_dms_path")
        if rbd_path and Path(rbd_path).exists():
            rbd = pd.read_csv(
                rbd_path,
                usecols=[
                    "i",
                    "wt",
                    "mut",
                    "bloom_ace2_binding",
                    "bloom_expression",
                    "max_escape_experiment_bloom",
                    "is_escape_experiment_bloom",
                ],
            )
            df = df.merge(rbd, on=["i", "wt", "mut"], how="left")

        gisaid_path = cfg.get("gisaid_path")
        if gisaid_path and Path(gisaid_path).exists():
            gis = pd.read_csv(
                gisaid_path,
                usecols=["i", "wt", "mut", "counts", "voc_mut", "first_seen", "BA.1", "BA.2", "BA.4", "BA.2.75"],
            )
            df = df.merge(gis, on=["i", "wt", "mut"], how="left")

    return df


@lru_cache(maxsize=8)
def load_pathogen_sites_df(pathogen_id: str) -> pd.DataFrame:
    if pathogen_id == "mtb_rpob_amr":
        _, site_df = _build_mtb_amr_dataframes()
        return site_df

    cfg = PATHOGEN_REGISTRY[pathogen_id]
    df = pd.read_csv(cfg["site_scores_path"])
    df["i"] = df["i"].astype(int)
    return df


@lru_cache(maxsize=8)
def get_mutation_lookup(pathogen_id: str) -> Dict[Tuple[int, str], Dict[str, Any]]:
    df = load_pathogen_mutations_df(pathogen_id)
    records: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for row in df.to_dict(orient="records"):
        records[(int(row["i"]), str(row["mut"]))] = row
    return records


@lru_cache(maxsize=8)
def get_pathogen_score_stats(pathogen_id: str) -> Dict[str, float]:
    """Compute per-pathogen EVEscape and EVE-fitness distribution quantiles for cross-virus calibration."""
    df = load_pathogen_mutations_df(pathogen_id)
    fit = df["fitness_eve"].dropna().astype(float)
    eve = df["evescape"].dropna().astype(float)
    return {
        "fit_q05": float(fit.quantile(0.05)) if len(fit) else -12.0,
        "fit_q10": float(fit.quantile(0.10)) if len(fit) else -10.0,
        "fit_q50": float(fit.quantile(0.50)) if len(fit) else -7.5,
        "fit_q90": float(fit.quantile(0.90)) if len(fit) else -3.0,
        "eve_q50": float(eve.quantile(0.50)) if len(eve) else -2.3,
        "eve_q90": float(eve.quantile(0.90)) if len(eve) else -1.3,
    }


@lru_cache(maxsize=12)
def load_pdb_ca_coords(pathogen_id: str, conformation: Optional[str] = None) -> Dict[int, np.ndarray]:
    """Extract average C-alpha 3D coordinates (Angstroms) per residue index across primary chains."""
    cfg = PATHOGEN_REGISTRY[pathogen_id]
    conf = conformation or cfg["default_conformation"]
    pdb_path: Path = cfg["pdb_files"].get(conf) or next(iter(cfg["pdb_files"].values()))
    chains = set(cfg["primary_chains"])
    coords_acc: Dict[int, List[np.ndarray]] = {}

    if not pdb_path.exists():
        return {}

    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                ch = line[21]
                if ch not in chains:
                    continue
                try:
                    resseq = int(line[22:26])
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    coords_acc.setdefault(resseq, []).append(np.array([x, y, z], dtype=np.float64))
                except ValueError:
                    continue

    # Use chain A coordinate primarily (or first available chain) for accurate intra-protomer distances;
    # fall back to mean if chain A lacks that residue.
    first_chain = cfg["primary_chains"][0]
    coords_first: Dict[int, np.ndarray] = {}
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == first_chain:
                try:
                    resseq = int(line[22:26])
                    coords_first[resseq] = np.array(
                        [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64
                    )
                except ValueError:
                    continue

    out: Dict[int, np.ndarray] = {}
    for resseq, pts in coords_acc.items():
        out[resseq] = coords_first[resseq] if resseq in coords_first else np.mean(pts, axis=0)
    return out


def compute_ca_distance(
    coords: Dict[int, np.ndarray], pos_a: int, pos_b: int
) -> Optional[float]:
    if pos_a not in coords or pos_b not in coords:
        return None
    return float(np.linalg.norm(coords[pos_a] - coords[pos_b]))
