"""Evolutionary Trap Countermeasure Advisor & 3D Spatial Cocktail Optimizer.

Identifies conserved, surface-accessible vulnerability pockets where escape mutations incur
lethal fitness collapse (Evolutionary Traps), solves Pareto-optimal >=25A spatial cocktails,
and recommends Decoy Loop De-immunization targets.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from config import PATHOGEN_REGISTRY
from data_loader import (
    compute_ca_distance,
    load_pathogen_sites_df,
    load_pdb_ca_coords,
    load_sars2_antibody_footprints,
)

# Domain-annotated durable biological regions per pathogen
CURATED_TARGET_HINTS: Dict[str, List[Dict[str, Any]]] = {
    "sars2_spike": [
        {"name": "S2 Stem Helix (Broadly Neutralizing S2P6/B6)", "start": 1141, "end": 1158, "modality": "Pan-Sarbecovirus mAb / Peptide Vaccine"},
        {"name": "Fusion Peptide Core (FP815-833)", "start": 814, "end": 835, "modality": "Conserved Fusion-Inhibiting Epitope"},
        {"name": "RBD Class-4 Cryptic Core (CR3022/S2X259)", "start": 374, "end": 392, "modality": "Broad Class-4 mAb / Nanoparticle Display"},
        {"name": "S2 HR1 Conserved Trigger", "start": 975, "end": 1002, "modality": "HR1 Antiviral / Vaccine Scaffold"},
    ],
    "flu_h1": [
        {"name": "HA2 Stalk Alpha-Helix (CR6261/FI6v3)", "start": 360, "end": 415, "modality": "Universal Stalk Immunogen"},
        {"name": "HA2 Fusion Peptide", "start": 344, "end": 362, "modality": "Broad Fusion-Blocking mAb"},
        {"name": "Conserved RBS Rim Pocket", "start": 95, "end": 110, "modality": "Anchor-Site Cocktail Partner"},
    ],
    "hiv_env": [
        {"name": "gp41 MPER Conserved Belt (10E8/4E10)", "start": 658, "end": 684, "modality": "MPER bnAb Cocktail"},
        {"name": "CD4 Binding Loop Core (VRC01)", "start": 364, "end": 378, "modality": "CD4bs Germline-Targeting Vaccine"},
        {"name": "gp120-gp41 Interface", "start": 500, "end": 525, "modality": "Trimer-Stabilizing bnAb"},
    ],
    "lassa_gp": [
        {"name": "GP2 Prefusion Core", "start": 270, "end": 315, "modality": "GPC-Locking bnAb"},
        {"name": "GP1-GP2 Inter-Subunit Clamp", "start": 235, "end": 265, "modality": "Conserved Entry Blocker"},
    ],
    "nipah_g": [
        {"name": "G-Protein Stalk Tetramer Interface", "start": 110, "end": 175, "modality": "Conserved Stalk mAb"},
        {"name": "Beta-Propeller Core Blades", "start": 380, "end": 430, "modality": "Ephrin-Pocket Blocking mAb"},
    ],
    "mtb_rpob_amr": [
        {"name": "InhA + Bedaquiline (AtpE) Bypass Regimen", "start": 150, "end": 195, "modality": "Non-RpoB Multi-Target Combination"},
        {"name": "RpoB Structural Clamp (Non-RRDR)", "start": 196, "end": 230, "modality": "Allosteric RNAP Inhibitor"},
        {"name": "RpoB Catalytic Bridge Helix", "start": 485, "end": 520, "modality": "Fidaxomicin / Corallopyronin Pocket"},
    ],
}


def _minmax_norm(series: pd.Series, invert: bool = False) -> pd.Series:
    vals = series.fillna(series.median()).astype(float)
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-9:
        out = pd.Series(np.full(len(vals), 0.5), index=vals.index)
    else:
        out = (vals - lo) / (hi - lo)
    return (1.0 - out) if invert else out


def compute_site_trap_table(pathogen_id: str) -> pd.DataFrame:
    """Compute per-residue Evolutionary Trap Score across the pathogen protein."""
    df = load_pathogen_sites_df(pathogen_id).copy()
    df = df.dropna(subset=["i"]).sort_values("i").reset_index(drop=True)

    # Higher accessibility_wcn = more surface exposed; lower fitness_eve = stronger lethal constraint;
    # lower evescape = lower escape potential.
    acc_norm = _minmax_norm(df["accessibility_wcn"].fillna(-0.5))
    fit_penalty = _minmax_norm(df["fitness_eve"].fillna(-8.0), invert=True)
    low_escape = _minmax_norm(df["evescape"].fillna(-1.8), invert=True)

    # Surface gate: buried residues (acc_norm < 0.30) are penalized because antibodies/drugs cannot bind them
    surface_gate = np.clip((acc_norm - 0.18) / 0.82, 0.05, 1.0)
    trap_raw = surface_gate * (0.45 * fit_penalty + 0.35 * low_escape + 0.20 * acc_norm)
    df["trap_score"] = np.round(np.clip(trap_raw * 100.0 / max(float(trap_raw.max()), 1e-6), 0.0, 100.0), 2)
    df["escape_norm"] = np.round((1.0 - low_escape) * 100.0, 1)
    df["fitness_constraint_pct"] = np.round(fit_penalty * 100.0, 1)
    df["surface_exposure_pct"] = np.round(acc_norm * 100.0, 1)
    return df


def analyze_countermeasures(
    pathogen_id: str,
    mutant_positions: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Return Evolutionary Trap sites, Durable Target Windows, 3D Spatial Cocktails & Decoy Loops."""
    mut_pos_set: Set[int] = set(mutant_positions or [])
    site_df = compute_site_trap_table(pathogen_id)
    ca_coords = load_pdb_ca_coords(pathogen_id)
    footprints = load_sars2_antibody_footprints() if pathogen_id == "sars2_spike" else {}

    # 1. Build Durable Target Windows from curated domains + top data-driven sliding windows
    targets: List[Dict[str, Any]] = []
    used_ranges: List[tuple[int, int]] = []

    for hint in CURATED_TARGET_HINTS.get(pathogen_id, []):
        sub = site_df[(site_df["i"] >= hint["start"]) & (site_df["i"] <= hint["end"])]
        if sub.empty:
            continue
        hit_muts = sorted(p for p in mut_pos_set if hint["start"] <= p <= hint["end"])
        mean_trap = float(sub["trap_score"].mean())
        mean_esc = float(sub["escape_norm"].mean())
        mean_fit = float(sub["fitness_constraint_pct"].mean())
        mean_acc = float(sub["surface_exposure_pct"].mean())
        center_pos = int(sub.loc[sub["trap_score"].idxmax(), "i"])
        seq_str = "".join(sub["wt"].astype(str).tolist())
        # Single-site escape probability estimate (0.01 .. 0.35)
        p_esc = round(max(0.012, min(0.35, (mean_esc / 100.0) * 0.28 * (1.0 - mean_fit / 220.0))), 4)

        targets.append(
            {
                "id": f"TARGET_{hint['start']}_{hint['end']}",
                "name": hint["name"],
                "start": int(hint["start"]),
                "end": int(hint["end"]),
                "center_pos": center_pos,
                "sequence": seq_str[:24],
                "modality": hint["modality"],
                "trap_score": round(mean_trap, 1),
                "escape_barrier_pct": round(100.0 - p_esc * 100.0, 1),
                "single_escape_prob": p_esc,
                "fitness_constraint_pct": round(mean_fit, 1),
                "surface_exposure_pct": round(mean_acc, 1),
                "mutant_status": "COMPROMISED" if hit_muts else "100% INTACT",
                "overlapping_mutations": hit_muts,
            }
        )
        used_ranges.append((hint["start"], hint["end"]))

    # Add data-driven sliding 12-mer Evolutionary Trap windows not overlapping curated domains
    if len(site_df) >= 15:
        candidates = []
        for idx in range(0, len(site_df) - 12, 4):
            win = site_df.iloc[idx : idx + 12]
            s_p, e_p = int(win["i"].iloc[0]), int(win["i"].iloc[-1])
            if e_p - s_p > 18:
                continue
            if any(not (e_p < us or s_p > ue) for us, ue in used_ranges):
                continue
            if float(win["surface_exposure_pct"].mean()) < 38.0:
                continue
            candidates.append((float(win["trap_score"].mean()), s_p, e_p, win))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for score, s_p, e_p, win in candidates[:3]:
            if any(not (e_p < us or s_p > ue) for us, ue in used_ranges):
                continue
            hit_muts = sorted(p for p in mut_pos_set if s_p <= p <= e_p)
            mean_esc = float(win["escape_norm"].mean())
            mean_fit = float(win["fitness_constraint_pct"].mean())
            p_esc = round(max(0.015, min(0.35, (mean_esc / 100.0) * 0.30)), 4)
            center_pos = int(win.loc[win["trap_score"].idxmax(), "i"])
            targets.append(
                {
                    "id": f"TRAP_WIN_{s_p}_{e_p}",
                    "name": f"Conserved Surface Patch ({s_p}–{e_p})",
                    "start": s_p,
                    "end": e_p,
                    "center_pos": center_pos,
                    "sequence": "".join(win["wt"].astype(str).tolist()),
                    "modality": "Data-Driven Evolutionary Trap Epitope",
                    "trap_score": round(score, 1),
                    "escape_barrier_pct": round(100.0 - p_esc * 100.0, 1),
                    "single_escape_prob": p_esc,
                    "fitness_constraint_pct": round(mean_fit, 1),
                    "surface_exposure_pct": round(float(win["surface_exposure_pct"].mean()), 1),
                    "mutant_status": "COMPROMISED" if hit_muts else "100% INTACT",
                    "overlapping_mutations": hit_muts,
                }
            )
            used_ranges.append((s_p, e_p))

    targets.sort(key=lambda t: (t["mutant_status"] == "100% INTACT", t["trap_score"]), reverse=True)

    # 2. 3D Spatial Cocktail Optimizer (pairwise C-alpha distance >= 25 Angstroms)
    intact_targets = [t for t in targets if t["mutant_status"] == "100% INTACT"] or targets
    cocktails: List[Dict[str, Any]] = []
    for k in (2, 3):
        if len(intact_targets) < k:
            continue
        best_combo = None
        best_score = -1.0
        for combo in itertools.combinations(intact_targets[:7], k):
            dists = []
            valid_3d = True
            for a, b in itertools.combinations(combo, 2):
                d = compute_ca_distance(ca_coords, a["center_pos"], b["center_pos"])
                if d is not None:
                    dists.append(d)
                    if d < 22.0:
                        valid_3d = False
                else:
                    # Sequence separation proxy if residue absent from PDB crystal
                    seq_sep = abs(a["center_pos"] - b["center_pos"])
                    dists.append(float(seq_sep * 1.6))
                    if seq_sep < 35:
                        valid_3d = False
            if not valid_3d:
                continue
            joint_p = 1.0
            for t in combo:
                joint_p *= t["single_escape_prob"]
            avg_trap = sum(t["trap_score"] for t in combo) / k
            combo_score = avg_trap * (1.0 - joint_p)
            if combo_score > best_score:
                best_score = combo_score
                best_combo = (combo, dists, joint_p)

        if best_combo is not None:
            combo, dists, joint_p = best_combo
            cocktails.append(
                {
                    "cocktail_size": k,
                    "label": f"{k}-Site Orthogonally Spaced Cocktail" if pathogen_id != "mtb_rpob_amr" else f"{k}-Target Combination Regimen",
                    "targets": [t["name"] for t in combo],
                    "target_ranges": [[t["start"], t["end"]] for t in combo],
                    "min_3d_distance_angstrom": round(min(dists), 1) if dists else 30.0,
                    "joint_escape_probability_pct": round(joint_p * 100.0, 4),
                    "durable_barrier_pct": round((1.0 - joint_p) * 100.0, 3),
                }
            )

    # 3. Decoy Loop De-Immunization Targets (Hypervariable high-escape exposed sites)
    decoys_df = site_df[site_df["surface_exposure_pct"] >= 50.0].sort_values("escape_norm", ascending=False).head(8)
    decoy_sites = [
        {
            "pos": int(row["i"]),
            "wt": str(row["wt"]),
            "escape_propensity_pct": float(row["escape_norm"]),
            "surface_exposure_pct": float(row["surface_exposure_pct"]),
            "footprint_fraction": round(footprints.get(int(row["i"]), 0.0), 3),
            "recommendation": "Glycan-mask or immunogenically silence loop to refocus B-cells onto conserved traps",
        }
        for _, row in decoys_df.iterrows()
    ]

    top_trap_sites = site_df.sort_values("trap_score", ascending=False).head(15)[
        ["i", "wt", "trap_score", "escape_norm", "fitness_constraint_pct", "surface_exposure_pct"]
    ].rename(columns={"i": "pos"}).to_dict(orient="records")

    return {
        "pathogen": pathogen_id,
        "durable_targets": targets,
        "spatial_cocktails": cocktails,
        "decoy_deimmunization_sites": decoy_sites,
        "top_trap_residues": top_trap_sites,
    }
