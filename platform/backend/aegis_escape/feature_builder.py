"""4-Modality Multi-Paradigm Feature Tensor Builder for AegisEscape-ThermoGraph.

Fuses 5 orthogonal foundation-model / biophysical paradigms with ZERO label leakage:
  Modality 0 (Evolutionary PLMs): EVE VAE + ESM2-8M + ESM2-150M + Cross-Scale PLM Discrepancy
  Modality 1 (Multi-Conf 3D Inverse Folding & Thermodynamics):
      Vanilla ProteinMPNN + SolubleMPNN + ThermoMPNN ddG across all cryo-EM conformations
      + Conformational Breathing Frustration (Open-vs-Closed deltas & variance)
  Modality 2 (3D Spatial Epitope-Patch Geometric Graph):
      Trimer WCN/HSE-up/CN/Inter-chain/B-factor + Gaussian-RBF 12A 3D Epitope-Patch Field
  Modality 3 (Antigenic Remodeling, Glycan Shielding & Cross-Paradigm Discrepancy Tensor):
      Charge/Hydro/Volume/Pro-Gly/Aromatic + N-X-[S/T] Glycan Gain/Loss + Evo-Thermo Discrepancy
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import CACHE_DIR, REPO_ROOT
from data_loader import get_wt_sequence, load_dissimilarity_metrics
from aegis_escape.precompute_features import PATHOGEN_CONFORMATIONS
from aegis_escape.struct_geom import (
    _extract_chain_geometry,
    build_rbf_contact_aggregation,
    compute_biophys_deltas,
    compute_glycosylation_delta,
    extract_ca_coords,
)

EVO_COLS = [
    "fitness_eve",
    "evescape",
    "esm8_llr",
    "esm8_ent",
    "esm150_llr",
    "esm150_ent",
    "esm150_wt_lp",
    "plm_scale_delta",
    "plm_ent_delta",
    "eve_esm_consensus",
]

THERMO_COLS = [
    "mpnn_llr_mean",
    "mpnn_llr_min",
    "mpnn_llr_std",
    "mpnn_ent_mean",
    "mpnn_conf_delta",
    "sol_llr_mean",
    "sol_ent_mean",
    "sol_van_diff",
    "sol_van_ent_diff",
    "ddg_mean",
    "ddg_max",
    "ddg_std",
    "ddg_site_tol",
    "ddg_conf_delta",
    "struct_resolved_frac",
]

GRAPH_COLS = [
    "accessibility_wcn",
    "wcn_trimer",
    "wcn_intra",
    "trimer_burial_ratio",
    "hse_up",
    "hse_ratio",
    "cn_8",
    "cn_12",
    "inter_min_dist",
    "inter_cn10",
    "bfactor_z",
    "hse_conf_delta",
    "patch_ddg_tol",
    "patch_mpnn_ent",
    "patch_esm150_ent",
    "patch_hse_up",
]

BIO_COLS = [
    "dissimilarity_charge_hydro",
    "vol_diff",
    "abs_vol_diff",
    "chg_diff",
    "abs_chg_diff",
    "pro_gly_shift",
    "arom_shift",
    "polar_shift",
    "glycan_gain",
    "glycan_loss",
    "evo_thermo_discrepancy",
    "struct_evo_discrepancy",
    "escape_frustration_index",
]


def _zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    mu = float(np.nanmean(a)) if np.any(np.isfinite(a)) else 0.0
    sd = float(np.nanstd(a)) if np.any(np.isfinite(a)) else 1.0
    if sd < 1e-8:
        return np.zeros_like(a)
    return np.nan_to_num((a - mu) / sd, nan=0.0, posinf=4.0, neginf=-4.0)


def _load_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


class MultiParadigmCache:
    """Lazy singleton loader for precomputed ESM2-8M, ESM2-150M, ProteinMPNN, SolubleMPNN, ThermoMPNN."""

    _instance: Optional["MultiParadigmCache"] = None

    def __init__(self) -> None:
        self.esm8 = _load_json_safe(CACHE_DIR / "esm2_cache.json")
        self.esm150 = _load_json_safe(CACHE_DIR / "esm2_t30_150M_UR50D_cache.json")
        self.mpnn = _load_json_safe(CACHE_DIR / "protein_mpnn_mc_cache.json")
        self.thermo = _load_json_safe(CACHE_DIR / "thermompnn_mc_cache.json")
        self._geom_cache: Dict[str, Dict[int, Dict[str, float]]] = {}
        self._ca_cache: Dict[str, Dict[int, np.ndarray]] = {}

    @classmethod
    def get_instance(cls, reload: bool = False) -> "MultiParadigmCache":
        if cls._instance is None or reload:
            cls._instance = cls()
        return cls._instance

    def get_conformation_geometry(
        self, pid: str, conf: Dict[str, Any], wt_seq: str
    ) -> Dict[int, Dict[str, float]]:
        key = f"{pid}:{conf['name']}"
        if key not in self._geom_cache:
            self._geom_cache[key] = _extract_chain_geometry(
                conf["pdb"], conf["chains"], conf["target"], wt_seq=wt_seq
            )
        return self._geom_cache[key]

    def get_primary_ca_coords(self, pid: str, wt_seq: str) -> Dict[int, np.ndarray]:
        if pid not in self._ca_cache:
            confs = PATHOGEN_CONFORMATIONS.get(pid, [])
            merged: Dict[int, np.ndarray] = {}
            # Prefer open / high-resolution conformations first, fill gaps from secondary conformations
            for conf in confs:
                cc = extract_ca_coords(conf["pdb"], conf["target"], wt_seq=wt_seq)
                for pos, xyz in cc.items():
                    if pos not in merged:
                        merged[pos] = xyz
            self._ca_cache[pid] = merged
        return self._ca_cache[pid]


def build_multimodal_features(
    pathogen_id: str,
    df: pd.DataFrame,
    reload_cache: bool = False,
) -> Dict[str, Any]:
    """Build 4-modality numpy arrays (X_evo, X_thermo, X_graph, X_bio) aligned to `df` rows.

    `df` must contain columns: ['i', 'wt', 'mut', 'fitness_eve', 'accessibility_wcn',
    'dissimilarity_charge_hydro', 'evescape'].
    """
    cache = MultiParadigmCache.get_instance(reload=reload_cache)
    wt_seq = get_wt_sequence(pathogen_id)
    confs = PATHOGEN_CONFORMATIONS.get(pathogen_id, [])
    dissim_map = load_dissimilarity_metrics()

    # Load per-conformation dicts from caches
    van_maps: List[Dict[str, Dict[str, float]]] = []
    sol_maps: List[Dict[str, Dict[str, float]]] = []
    thm_maps: List[Dict[str, Dict[str, float]]] = []
    geo_maps: List[Dict[int, Dict[str, float]]] = []

    for conf in confs:
        stem = conf["pdb"].stem
        ch_str = "-".join(conf["chains"])
        tg_str = "-".join(conf["target"])
        van_key = f"{stem}:{ch_str}>{tg_str}:o4"
        sol_key = f"soluble:{stem}:{ch_str}>{tg_str}:o4"
        thm_key = f"thermo:{stem}:{ch_str}>{tg_str}"
        van_maps.append(cache.mpnn.get(van_key, {}))
        sol_maps.append(cache.mpnn.get(sol_key, {}))
        thm_maps.append(cache.thermo.get(thm_key, {}))
        geo_maps.append(cache.get_conformation_geometry(pathogen_id, conf, wt_seq))

    n_confs = max(len(confs), 1)
    n_rows = len(df)

    # Pre-build site-level 3D Epitope-Patch RBF node features over unique positions
    unique_pos = sorted({int(p) for p in df["i"].values})
    pos_to_uidx = {p: idx for idx, p in enumerate(unique_pos)}
    ca_coords = cache.get_primary_ca_coords(pathogen_id, wt_seq)

    site_node_feats = np.zeros((len(unique_pos), 4), dtype=np.float64)
    # Columns: [ddg_site_tol, mpnn_ent_mean, esm150_ent, hse_up]
    for uidx, pos in enumerate(unique_pos):
        pstr = str(pos)
        ddg_tols = [m[pstr]["_mean_ddg"] for m in thm_maps if pstr in m]
        mp_ents = [m[pstr]["_entropy"] for m in van_maps if pstr in m]
        hse_ups = [g[pos]["hse_up"] for g in geo_maps if pos in g]
        e150 = cache.esm150.get(f"{pathogen_id}:{pos}") or cache.esm8.get(f"{pathogen_id}:{pos}") or {}
        site_node_feats[uidx, 0] = float(np.mean(ddg_tols)) if ddg_tols else 0.5
        site_node_feats[uidx, 1] = float(np.mean(mp_ents)) if mp_ents else 2.4
        site_node_feats[uidx, 2] = float(e150.get("_entropy", 2.0))
        site_node_feats[uidx, 3] = float(np.mean(hse_ups)) if hse_ups else 8.0

    # 3D Spatial Epitope-Patch Gaussian-RBF Message-Passing (12A cutoff, sigma=6A)
    patch_feats = build_rbf_contact_aggregation(
        unique_pos, site_node_feats, ca_coords, cutoff=12.0, sigma=6.0
    )

    # Allocate raw feature matrices
    evo_mat = np.zeros((n_rows, len(EVO_COLS)), dtype=np.float64)
    thm_mat = np.zeros((n_rows, len(THERMO_COLS)), dtype=np.float64)
    grp_mat = np.zeros((n_rows, len(GRAPH_COLS)), dtype=np.float64)
    bio_mat = np.zeros((n_rows, len(BIO_COLS)), dtype=np.float64)

    positions_arr = df["i"].astype(int).values
    wt_arr = df["wt"].astype(str).values
    mut_arr = df["mut"].astype(str).values
    eve_arr = pd.to_numeric(df["fitness_eve"], errors="coerce").fillna(-5.0).values
    acc_arr = pd.to_numeric(df["accessibility_wcn"], errors="coerce").fillna(0.0).values
    dis_arr = pd.to_numeric(df["dissimilarity_charge_hydro"], errors="coerce").fillna(0.0).values
    evsc_arr = pd.to_numeric(df["evescape"], errors="coerce").fillna(-2.0).values

    for r in range(n_rows):
        pos = int(positions_arr[r])
        pstr = str(pos)
        wt = wt_arr[r]
        mut = mut_arr[r]
        k_site = f"{pathogen_id}:{pos}"

        # --- Modality 0: Multi-Scale Evolutionary PLMs ---
        s8 = cache.esm8.get(k_site, {})
        s150 = cache.esm150.get(k_site, {})
        llr8 = float(s8.get(mut, -2.5))
        ent8 = float(s8.get("_entropy", 2.0))
        llr150 = float(s150.get(mut, llr8))
        ent150 = float(s150.get("_entropy", ent8))
        wtlp150 = float(s150.get("_wt_lp", -1.5))

        evo_mat[r, 0] = eve_arr[r]
        evo_mat[r, 1] = evsc_arr[r]
        evo_mat[r, 2] = llr8
        evo_mat[r, 3] = ent8
        evo_mat[r, 4] = llr150
        evo_mat[r, 5] = ent150
        evo_mat[r, 6] = wtlp150
        evo_mat[r, 7] = llr150 - llr8
        evo_mat[r, 8] = ent150 - ent8
        # evo_mat[r, 9] filled post-loop with standardized consensus

        # --- Modality 1: Multi-Conformation Inverse Folding + ThermoMPNN ddG ---
        v_llrs, v_ents = [], []
        s_llrs, s_ents = [], []
        t_ddgs, t_tols = [], []
        resolved_cnt = 0

        for ci in range(len(confs)):
            vm = van_maps[ci].get(pstr)
            sm = sol_maps[ci].get(pstr)
            tm = thm_maps[ci].get(pstr)
            if vm is not None:
                resolved_cnt += 1
                v_llrs.append(float(vm.get(mut, -2.0)))
                v_ents.append(float(vm.get("_entropy", 2.4)))
            if sm is not None:
                s_llrs.append(float(sm.get(mut, -2.0)))
                s_ents.append(float(sm.get("_entropy", 2.4)))
            if tm is not None:
                t_ddgs.append(float(tm.get(mut, 0.5)))
                t_tols.append(float(tm.get("_mean_ddg", 0.5)))

        mp_mean = float(np.mean(v_llrs)) if v_llrs else -1.8
        mp_min = float(np.min(v_llrs)) if v_llrs else -2.2
        mp_std = float(np.std(v_llrs)) if len(v_llrs) >= 2 else 0.0
        mp_ent = float(np.mean(v_ents)) if v_ents else 2.5

        # Conformational delta: open (conf 1) - closed (conf 0) when >=2 conformations exist
        if len(confs) >= 2 and pstr in van_maps[0] and pstr in van_maps[1]:
            mp_conf_delta = float(van_maps[1][pstr].get(mut, 0.0) - van_maps[0][pstr].get(mut, 0.0))
        else:
            mp_conf_delta = 0.0

        sol_mean = float(np.mean(s_llrs)) if s_llrs else mp_mean
        sol_ent = float(np.mean(s_ents)) if s_ents else mp_ent

        ddg_mean = float(np.mean(t_ddgs)) if t_ddgs else 0.45
        ddg_max = float(np.max(t_ddgs)) if t_ddgs else 0.65
        ddg_std = float(np.std(t_ddgs)) if len(t_ddgs) >= 2 else 0.0
        ddg_tol = float(np.mean(t_tols)) if t_tols else 0.55

        if len(confs) >= 2 and pstr in thm_maps[0] and pstr in thm_maps[1]:
            ddg_conf_delta = float(thm_maps[1][pstr].get(mut, 0.0) - thm_maps[0][pstr].get(mut, 0.0))
        else:
            ddg_conf_delta = 0.0

        thm_mat[r, 0] = mp_mean
        thm_mat[r, 1] = mp_min
        thm_mat[r, 2] = mp_std
        thm_mat[r, 3] = mp_ent
        thm_mat[r, 4] = mp_conf_delta
        thm_mat[r, 5] = sol_mean
        thm_mat[r, 6] = sol_ent
        thm_mat[r, 7] = sol_mean - mp_mean
        thm_mat[r, 8] = sol_ent - mp_ent
        thm_mat[r, 9] = ddg_mean
        thm_mat[r, 10] = ddg_max
        thm_mat[r, 11] = ddg_std
        thm_mat[r, 12] = ddg_tol
        thm_mat[r, 13] = ddg_conf_delta
        thm_mat[r, 14] = float(resolved_cnt) / float(n_confs)

        # --- Modality 2: 3D Trimer Geometry + 3D Epitope-Patch RBF Field ---
        gs = [g[pos] for g in geo_maps if pos in g]
        if gs:
            wcn_t = float(np.mean([g["wcn_trimer"] for g in gs]))
            wcn_i = float(np.mean([g["wcn_intra"] for g in gs]))
            hse_u = float(np.mean([g["hse_up"] for g in gs]))
            hse_r = float(np.mean([g["hse_ratio"] for g in gs]))
            cn8 = float(np.mean([g["cn_8"] for g in gs]))
            cn12 = float(np.mean([g["cn_12"] for g in gs]))
            imd = float(np.mean([g["inter_min_dist"] for g in gs]))
            icn10 = float(np.mean([g["inter_cn10"] for g in gs]))
            bfz = float(np.mean([g["bfactor_z"] for g in gs]))
        else:
            # Unresolved disordered cryo-EM surface loop: highly exposed & mobile!
            wcn_t, wcn_i = 0.06, 0.06
            hse_u, hse_r = 4.0, 0.25
            cn8, cn12 = 3.5, 11.0
            imd, icn10, bfz = 25.0, 0.0, 1.5

        if len(confs) >= 2 and pos in geo_maps[0] and pos in geo_maps[1]:
            hse_conf_delta = float(geo_maps[1][pos]["hse_up"] - geo_maps[0][pos]["hse_up"])
        else:
            hse_conf_delta = 0.0

        pf = patch_feats[pos_to_uidx[pos]]
        grp_mat[r, 0] = acc_arr[r]
        grp_mat[r, 1] = wcn_t
        grp_mat[r, 2] = wcn_i
        grp_mat[r, 3] = (wcn_t - wcn_i) / max(wcn_t, 1e-4)
        grp_mat[r, 4] = hse_u
        grp_mat[r, 5] = hse_r
        grp_mat[r, 6] = cn8
        grp_mat[r, 7] = cn12
        grp_mat[r, 8] = imd
        grp_mat[r, 9] = icn10
        grp_mat[r, 10] = bfz
        grp_mat[r, 11] = hse_conf_delta
        grp_mat[r, 12] = pf[0]  # patch_ddg_tol
        grp_mat[r, 13] = pf[1]  # patch_mpnn_ent
        grp_mat[r, 14] = pf[2]  # patch_esm150_ent
        grp_mat[r, 15] = pf[3]  # patch_hse_up

        # --- Modality 3: Biophysical Antigenic Remodeling & Glycan Shielding ---
        bp = compute_biophys_deltas(wt, mut)
        g_gain, g_loss = compute_glycosylation_delta(wt_seq, pos, mut)
        d_val = dis_arr[r]
        if d_val == 0.0 and (wt, mut) in dissim_map:
            dm = dissim_map[(wt, mut)]
            d_val = abs(dm["charge_diff"]) * 1.1 + abs(dm["eisenberg_weiss_diff"]) * 0.8

        bio_mat[r, 0] = d_val
        bio_mat[r, 1] = bp["vol_diff"]
        bio_mat[r, 2] = bp["abs_vol_diff"]
        bio_mat[r, 3] = bp["chg_diff"]
        bio_mat[r, 4] = bp["abs_chg_diff"]
        bio_mat[r, 5] = bp["pro_gly_shift"]
        bio_mat[r, 6] = bp["arom_shift"]
        bio_mat[r, 7] = bp["polar_shift"]
        bio_mat[r, 8] = g_gain
        bio_mat[r, 9] = g_loss

    # Post-loop cross-paradigm discrepancy tensors (standardized strictly across the input protein)
    z_eve = _zscore(evo_mat[:, 0])
    z_e150 = _zscore(evo_mat[:, 4])
    z_mpnn = _zscore(thm_mat[:, 0])
    z_sol_ent = _zscore(thm_mat[:, 6])
    z_ddg = _zscore(thm_mat[:, 9])
    z_ddg_tol = _zscore(thm_mat[:, 12])
    z_chg_vol = _zscore(bio_mat[:, 2] + bio_mat[:, 4])

    evo_mat[:, 9] = 0.5 * (z_eve + z_e150)
    bio_mat[:, 10] = (-z_ddg) - z_eve          # evo_thermo_discrepancy
    bio_mat[:, 11] = z_mpnn - z_e150           # struct_evo_discrepancy
    bio_mat[:, 12] = z_sol_ent - z_ddg_tol + 0.5 * z_chg_vol  # escape_frustration_index

    return {
        "X_evo": evo_mat,
        "X_thermo": thm_mat,
        "X_graph": grp_mat,
        "X_bio": bio_mat,
        "feature_names": {
            "evo": EVO_COLS,
            "thermo": THERMO_COLS,
            "graph": GRAPH_COLS,
            "bio": BIO_COLS,
        },
        "site_positions": unique_pos,
        "ca_coords": ca_coords,
    }
