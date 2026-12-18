"""EPIFIELD: Epistatic Panel-Informed Field Learning for viral antibody escape.

This module implements a new supervision + architecture + fusion framework that is
deliberately distinct from the prior AegisEscape-ThermoGraph ensemble:

1. **Panel-Meta Supervision (PMS).**  Instead of reducing antibody escape DMS data to a
   single binary label, we treat every mutation's multi-antibody escape profile
   ``P(x) = (P_1(x), ..., P_M(x))`` as a distributional training target.  PanelMetaEnsemble
   learns tail/breadth functionals of that profile, principally the log-tail
   ``Phi_max(P) = log(1 + max_m P_m)`` and the log-breadth ``Phi_mean(P) = mean_m log(1 + P_m)``.
   The functional is invariant to the number and identity of antibodies in a panel, which is
   what enables transfer across assays with different panels.

2. **EHEF-Panel (Epistatic Hypergraph Escape Field Network).**  An end-to-end neural
   architecture where every residue site is a hyperedge containing its candidate
   substitutions.  Substitutions attend within their site (set attention), a learned query
   pools the site field, and a 3D C-alpha contact graph with distance-RBF edge bias propagates
   epistatic fields across sites.  Multi-task heads decode the continuous antibody profile,
   the scalar log-tail functional, and a binary escape logit.

3. **Rank-calibrated fusion.**  Heterogeneous score streams (panel-meta, binary, zero-shot
   prior, neural) are calibrated with label-free rank-Gaussian normalization.  Fixed
   pre-specified rank fusion is the primary predictor; a source-calibrated LODO meta-learner
   is exposed as an ablation.

Leakage contract
----------------
* For a target assay, target panel columns are never read by any predictor.
* For cross-assay transfer, only the *source* assay panel and source binary labels are used
  to fit models.  Target labels are used only by the evaluator.
* For Omicron/post-cutoff temporal evaluation, models are fit on the DMS experimental
  datasets only; GISAID labels are used only by the evaluator.
* ESM2 / ProteinMPNN / SolubleMPNN / ThermoMPNN / EVE foundation scores are precomputed
  inputs produced by the existing repository pipeline; this module trains the EPIFIELD
  panel-meta models and EHEF-Panel neural weights on top of them.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from config import REPO_ROOT
from aegis_escape.feature_builder import (
    BIO_COLS,
    EVO_COLS,
    GRAPH_COLS,
    THERMO_COLS,
    build_multimodal_features,
)
from data_loader import get_wt_sequence

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}

FEATURE_NAMES: List[str] = (
    [f"evo:{c}" for c in EVO_COLS]
    + [f"thm:{c}" for c in THERMO_COLS]
    + [f"grp:{c}" for c in GRAPH_COLS]
    + [f"bio:{c}" for c in BIO_COLS]
)
FEATURE_INDEX: Dict[str, int] = {n: j for j, n in enumerate(FEATURE_NAMES)}


def modality_ablation_slices() -> List[Tuple[str, np.ndarray]]:
    """Cumulative feature-modality subsets with names reflecting their true column counts."""
    groups: Dict[str, List[int]] = {"evo": [], "thm": [], "grp": [], "bio": []}
    for j, name in enumerate(FEATURE_NAMES):
        groups[name.split(":", 1)[0]].append(j)
    evo = np.asarray(groups["evo"], dtype=np.int64)
    evo_thermo = np.asarray(groups["evo"] + groups["thm"], dtype=np.int64)
    evo_thermo_graph = np.asarray(
        groups["evo"] + groups["thm"] + groups["grp"], dtype=np.int64
    )
    all_cols = np.arange(len(FEATURE_NAMES), dtype=np.int64)
    return [
        (f"evo_only_{len(evo)}", evo),
        (f"evo_thermo_{len(evo_thermo)}", evo_thermo),
        (f"evo_thermo_graph_{len(evo_thermo_graph)}", evo_thermo_graph),
        (f"all_{len(all_cols)}", all_cols),
    ]


DATASET_NAMES = ["bloom", "xie", "flu", "hiv"]
# Both RBD DMS tables are on the same SARS-CoV-2 RBD variant library but have independent
# antibody panels and binary escape labels.
DATASET_META: Dict[str, Dict[str, Any]] = {
    "bloom": {
        "pathogen": "sars2_spike",
        "virus": "sars2",
        "dms_csv": "results/summaries_with_scores/spike_rbd_evescape.csv",
        "panel_csv": "results/summaries/rbd_experiments_and_scores.csv",
        "label_col": "is_escape_experiment_bloom",
        "panel_suffix": "_Bloom",
        "panel_prefix": None,
    },
    "xie": {
        "pathogen": "sars2_spike",
        "virus": "sars2",
        "dms_csv": "results/summaries_with_scores/spike_rbd_evescape.csv",
        "panel_csv": "results/summaries/rbd_experiments_and_scores.csv",
        "label_col": "is_escape_experiment_xie",
        "panel_suffix": "_Xie",
        "panel_prefix": None,
    },
    "flu": {
        "pathogen": "flu_h1",
        "virus": "flu",
        "dms_csv": "results/summaries_with_scores/flu_h1_evescape.csv",
        "panel_csv": "results/summaries/h1_experiments_and_scores.csv",
        "label_col": "is_escape_experiment",
        "panel_suffix": None,
        "panel_prefix": "antibody_",
    },
    "hiv": {
        "pathogen": "hiv_env",
        "virus": "hiv",
        "dms_csv": "results/summaries_with_scores/hiv_env_evescape.csv",
        "panel_csv": "results/summaries/bg505_experiments_and_scores.csv",
        "label_col": "is_escape_experiment",
        "panel_suffix": None,
        "panel_prefix": "summary_",
    },
}

# Biophysical zero-shot prior formulas.  Each is a signed combination of rank-Gaussian
# feature marginals; they are defined from the EVEscape/EVE + inverse-folding +
# thermodynamic + accessibility feature families already present in the repository, without
# using any DMS labels.  The bouquet averages all eight formulas with equal weight.
PRIOR_FORMULAS: Dict[str, Dict[str, float]] = {
    "eve": {"evo:evescape": 1.0},
    "evs_minus_mpnn_ent": {"evo:evescape": 1.0, "thm:mpnn_ent_mean": -0.5},
    "evs_minus_mpnn_ent_ddg": {
        "evo:evescape": 1.0,
        "thm:mpnn_ent_mean": -0.5,
        "thm:ddg_site_tol": -0.5,
    },
    "evs_plus_mpnn_llr": {"evo:evescape": 1.0, "thm:mpnn_llr_mean": 0.5},
    "evs_minus_mpnn_llr": {"evo:evescape": 1.0, "thm:mpnn_llr_mean": -0.5},
    "evs_plus_llr_plus_acc": {
        "evo:evescape": 1.0,
        "thm:mpnn_llr_mean": 0.5,
        "grp:accessibility_wcn": 0.5,
    },
    "evs_minus_ent_plus_acc": {
        "evo:evescape": 1.0,
        "thm:mpnn_ent_mean": -0.5,
        "grp:accessibility_wcn": 0.5,
    },
    "eve_fitness_acc_dis": {
        "evo:fitness_eve": 1.0,
        "grp:accessibility_wcn": 1.0,
        "bio:dissimilarity_charge_hydro": 1.0,
    },
}


# ---------------------------------------------------------------------------
# Metrics, rank calibration, data loading
# ---------------------------------------------------------------------------


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Return AUROC and AUPRC (rounded to 4 decimals) for binary escape labels."""
    y = np.asarray(y_true).astype(int).ravel()
    s = np.nan_to_num(np.asarray(scores, dtype=float).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return {"auroc": 0.5, "auprc": float(y.mean()) if len(y) else 0.0, "n": int(len(y)), "n_pos": int(y.sum())}
    return {
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "auprc": round(float(average_precision_score(y, s)), 4),
        "n": int(len(y)),
        "n_pos": int(y.sum()),
    }


def rank_gaussian(X: np.ndarray) -> np.ndarray:
    """Column-wise rank-Gaussian (inverse normal CDF) transform.

    Uses only feature marginals (no labels).  Constant columns map to zero.  Accepts 1-D
    or 2-D arrays and preserves NaN-free float32 output.
    """
    arr = np.asarray(X, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"rank_gaussian expects 1-D or 2-D array, got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.isfinite(arr).all():
        arr = np.isfinite(arr) * arr
    n = arr.shape[0]
    out = np.zeros_like(arr, dtype=np.float64)
    if n > 0:
        for j in range(arr.shape[1]):
            col = arr[:, j]
            if float(np.std(col)) < 1e-12:
                continue
            r = rankdata(col, method="average")
            out[:, j] = norm.ppf(np.clip((r - 0.5) / n, 1e-4, 1.0 - 1e-4))
    out = out.astype(np.float32)
    return out[:, 0] if was_1d else out


def rank_normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Monotone rank-Gaussian calibration of a score stream (label-free)."""
    return rank_gaussian(np.asarray(scores, dtype=np.float64))


def zscore_scores(scores: np.ndarray) -> np.ndarray:
    a = np.asarray(scores, dtype=np.float64)
    sd = float(np.std(a))
    if sd < 1e-12:
        return np.zeros_like(a)
    return (a - float(np.mean(a))) / sd


def rank_fuse(weighted_streams: Sequence[Tuple[float, np.ndarray]]) -> np.ndarray:
    """Weighted rank fusion of heterogeneous score streams.

    Every stream is converted to a rank-Gaussian scale inside the evaluation set before
    linear combination.  This is monotone-invariant to each stream's arbitrary units.
    """
    out = None
    total = 0.0
    for weight, stream in weighted_streams:
        if weight == 0.0:
            continue
        s = rank_normalize_scores(stream)
        out = weight * s if out is None else out + weight * s
        total += float(weight)
    if out is None:
        raise ValueError("rank_fuse received no non-zero streams")
    return out / max(total, 1e-12)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mutation_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["i"].astype(int).astype(str)
        + ":"
        + df["wt"].astype(str)
        + ">"
        + df["mut"].astype(str)
    )


def _stack_features(feats: Dict[str, np.ndarray]) -> np.ndarray:
    return np.hstack(
        [feats["X_evo"], feats["X_thermo"], feats["X_graph"], feats["X_bio"]]
    ).astype(np.float32)


def _clean_mutation_frame(df: pd.DataFrame, label_col: Optional[str] = None) -> pd.DataFrame:
    out = df.copy()
    out["i"] = out["i"].astype(int)
    out["wt"] = out["wt"].astype(str)
    out["mut"] = out["mut"].astype(str)
    if label_col is not None:
        out = out.dropna(subset=["evescape", label_col]).copy()
    return out.reset_index(drop=True)


def _select_panel_columns(df: pd.DataFrame, meta: Dict[str, Any]) -> List[str]:
    cols: List[str] = []
    for c in df.columns:
        if meta["panel_suffix"] is not None and c.endswith(meta["panel_suffix"]):
            cols.append(c)
        elif (
            meta["panel_prefix"] is not None
            and c.startswith(meta["panel_prefix"])
        ):
            cols.append(c)
    if not cols:
        raise ValueError(f"No panel columns found for metadata {meta}")
    return cols


def _align_panel_to_dms(dms_df: pd.DataFrame, panel_df: pd.DataFrame, cols: List[str]) -> np.ndarray:
    """Align panel rows to DMS mutation rows by (site, WT, mutant); fail loudly on mismatch."""
    p = panel_df.copy()
    p["i"] = p["i"].astype(int)
    p["wt"] = p["wt"].astype(str)
    p["mut"] = p["mut"].astype(str)
    p["_key"] = _mutation_key(p)
    if p["_key"].duplicated().any():
        raise ValueError("Panel table contains duplicate mutation keys")
    values = p.set_index("_key")[cols].astype(float)
    keys = _mutation_key(dms_df)
    missing = ~keys.isin(values.index)
    if bool(missing.any()):
        raise ValueError(f"{int(missing.sum())} DMS rows have no matching panel row")
    return values.loc[keys.values].to_numpy(dtype=np.float32)


def prior_formula_scores(
    X_raw: np.ndarray, formulas: Optional[Dict[str, Dict[str, float]]] = None
) -> Dict[str, np.ndarray]:
    """Compute rank-calibrated biophysical zero-shot prior formulas from raw features.

    Only feature columns are used; no panel columns and no labels enter this function.
    """
    formulas = PRIOR_FORMULAS if formulas is None else formulas
    Z = rank_gaussian(X_raw)
    out: Dict[str, np.ndarray] = {}
    for name, weights in formulas.items():
        combo = np.zeros(Z.shape[0], dtype=np.float64)
        for feat, w in weights.items():
            if feat not in FEATURE_INDEX:
                raise KeyError(f"Unknown feature {feat!r} in prior formula {name!r}")
            combo += float(w) * Z[:, FEATURE_INDEX[feat]]
        out[name] = rank_normalize_scores(combo)
    return out


def prior_bouquet_score(X_raw: np.ndarray) -> np.ndarray:
    """Equal-weight rank bouquet over all pre-specified biophysical prior formulas."""
    scores = prior_formula_scores(X_raw)
    return rank_normalize_scores(np.mean([rank_normalize_scores(v) for v in scores.values()], axis=0))


def _build_gisaid_view(root: Path, X_full: np.ndarray, feature_cache_path: Path) -> Dict[str, Any]:
    """Load GISAID holdout fresh from CSV and align its rows to full-spike features.

    Important: the CSV is parsed directly (not from the prototype pickle) so that missing
    ``first_seen`` values remain NaN and the post-cutoff label mask is exact.
    """
    g_path = root / "results" / "summaries_with_gisaid" / "spike_dist_one_scores_gisaid.csv"
    gdf = pd.read_csv(g_path).dropna(subset=["evescape"]).copy().reset_index(drop=True)
    gdf["i"] = gdf["i"].astype(int)
    gdf["wt"] = gdf["wt"].astype(str)
    gdf["mut"] = gdf["mut"].astype(str)

    full_df = pd.read_csv(feature_cache_path)
    full_keys = {
        (int(r.i), str(r.wt), str(r.mut)): j for j, r in enumerate(full_df.itertuples())
    }
    keys = [(int(r.i), str(r.wt), str(r.mut)) for r in gdf.itertuples()]
    missing = [k for k in keys if k not in full_keys]
    if missing:
        raise ValueError(f"{len(missing)} GISAID rows missing from full-spike table")
    g_rows = np.array([full_keys[k] for k in keys], dtype=np.int64)
    X_g = X_full[g_rows].astype(np.float32)

    pre_cols = ["B.1.1.7", "B.1.351", "B.1.617.2", "P.1"]
    omi_cols = ["BA.1", "BA.2", "BA.4", "BA.2.12.1", "BA.2.75"]
    missing_cols = [c for c in pre_cols + omi_cols if c not in gdf.columns]
    if missing_cols:
        raise ValueError(f"GISAID table missing VOC columns: {missing_cols}")
    is_pre_voc = gdf[pre_cols].fillna(False).astype(bool).any(axis=1).to_numpy()
    is_omicron = gdf[omi_cols].fillna(False).astype(bool).any(axis=1).to_numpy()
    first_seen = gdf["first_seen"]
    first_seen_str = first_seen.astype(str)
    notna = first_seen.notna().to_numpy()

    # Omicron VOC holdout matching the prior Aegis benchmark definition: all rows not
    # belonging to any of the four pre-VOC lineages (label = any Omicron lineage).
    omicron_holdout_mask = ~is_pre_voc
    y_omicron_holdout = is_omicron[omicron_holdout_mask].astype(int)

    # Post-cutoff high-frequency emergence task (evaluated only on post-cutoff rows).
    post_cutoff_mask = (~notna) | (first_seen_str.to_numpy() >= "2021-11")
    y_post_all = (
        notna
        & (first_seen_str.to_numpy() >= "2021-11")
        & (gdf["counts"].fillna(0).to_numpy() >= 100)
    ).astype(int)

    return {
        "df": gdf,
        "X": X_g,
        "g_rows": g_rows,
        "is_pre_voc": is_pre_voc,
        "is_omicron": is_omicron,
        "omicron_holdout_mask": omicron_holdout_mask,
        "y_omicron": y_omicron_holdout,
        "post_cutoff_mask": post_cutoff_mask,
        "y_post_all": y_post_all,
        "path": g_path,
    }


def load_epifield_datasets(
    root: Optional[Path] = None,
    build_full_spike_features: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Build all EPIFIELD datasets and features from repository CSV inputs.

    Returns a dictionary with:
      ``dms``: per-dataset X (raw 54 features), sites, y, panel, panel_columns, df, pathogen, virus;
      ``gisaid``: aligned full-spike feature matrix and exact holdout masks/labels;
      ``full``: full-spike table metadata and raw features;
      ``manifest``: input file SHA-256 hashes and shapes for provenance.
    """
    root = Path(root or REPO_ROOT)
    if verbose:
        print("[EPIFIELD] loading DMS datasets and building/loading multimodal features ...", flush=True)

    # Build full-spike feature table once.  We use the existing repository feature builder
    # (precomputed foundation-model caches) rather than fitting new PLM weights.
    full_path = root / "results" / "summaries_with_scores" / "full_spike_evescape.csv"
    full_df_raw = pd.read_csv(full_path)
    full_df = full_df_raw.copy()
    full_df["i"] = full_df["i"].astype(int)
    full_df["wt"] = full_df["wt"].astype(str)
    full_df["mut"] = full_df["mut"].astype(str)
    full_df = full_df.reset_index(drop=True)

    cache_dir = root / "platform" / "cache" / "epifield"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Cache the cleaned full-spike table used for GISAID key alignment; features are still
    # produced by build_multimodal_features below.
    clean_full_csv = cache_dir / "_full_spike_clean.csv"
    need_write = True
    if clean_full_csv.exists():
        try:
            cached_clean = pd.read_csv(clean_full_csv)
            if (
                len(cached_clean) == len(full_df)
                and "evescape" in cached_clean.columns
                and (cached_clean["i"].astype(int).values == full_df["i"].values).all()
            ):
                full_df = cached_clean
                full_df["i"] = full_df["i"].astype(int)
                full_df["wt"] = full_df["wt"].astype(str)
                full_df["mut"] = full_df["mut"].astype(str)
                need_write = False
        except Exception:
            need_write = True
    if need_write:
        full_df.to_csv(clean_full_csv, index=False)

    if build_full_spike_features:
        feats_full = build_multimodal_features("sars2_spike", full_df)
        X_full = _stack_features(feats_full)
    else:
        raise ValueError("build_full_spike_features=False is not supported; features are required")
    if X_full.shape[0] != len(full_df) or X_full.shape[1] != len(FEATURE_NAMES):
        raise RuntimeError(f"Unexpected full-spike feature shape {X_full.shape}")

    manifest_files: Dict[str, Dict[str, Any]] = {
        str(full_path.relative_to(root)): {"sha256": _sha256(full_path)}
    }

    dms: Dict[str, Dict[str, Any]] = {}
    # Build RBD features once and reuse for bloom + xie (same mutation library, independent
    # antibody panels / labels).
    rbd_meta = DATASET_META["bloom"]
    rbd_dms_path = root / rbd_meta["dms_csv"]
    rbd_panel_path = root / rbd_meta["panel_csv"]
    manifest_files[str(rbd_dms_path.relative_to(root))] = {"sha256": _sha256(rbd_dms_path)}
    manifest_files[str(rbd_panel_path.relative_to(root))] = {"sha256": _sha256(rbd_panel_path)}
    rbd_dms_raw = pd.read_csv(rbd_dms_path)
    rbd_panel_df = pd.read_csv(rbd_panel_path)
    rbd_cache: Dict[str, Any] = {}
    for name in ("bloom", "xie"):
        meta = DATASET_META[name]
        df = _clean_mutation_frame(rbd_dms_raw, meta["label_col"])
        if not rbd_cache:
            feats = build_multimodal_features(meta["pathogen"], df)
            rbd_cache["X"] = _stack_features(feats)
            rbd_cache["df_key"] = _mutation_key(df).values
            rbd_cache["X_key"] = rbd_cache["df_key"]
        if len(rbd_cache["df_key"]) != len(df) or not np.array_equal(_mutation_key(df).values, rbd_cache["X_key"]):
            raise RuntimeError("Bloom/Xie RBD libraries differ; cannot reuse features")
        X = rbd_cache["X"]
        # Rebuild index mapping if one dataset dropped rows differently (should not happen).
        if len(df) != X.shape[0]:
            raise RuntimeError("RBD feature row count mismatch")
        cols = _select_panel_columns(rbd_panel_df, meta)
        panel = _align_panel_to_dms(df, rbd_panel_df, cols)
        y = df[meta["label_col"]].astype(int).to_numpy()
        dms[name] = {
            "name": name,
            "pathogen": meta["pathogen"],
            "virus": meta["virus"],
            "df": df,
            "X": X,
            "X_rank": rank_gaussian(X),
            "sites": df["i"].astype(int).to_numpy(),
            "y": y,
            "panel": panel,
            "panel_columns": cols,
            "label_col": meta["label_col"],
        }
        if verbose:
            print(f"  DMS {name:5s}: n={len(y):5d} pos={int(y.sum()):4d} panel_m={len(cols):3d}", flush=True)

    for name in ("flu", "hiv"):
        meta = DATASET_META[name]
        dms_path = root / meta["dms_csv"]
        panel_path = root / meta["panel_csv"]
        manifest_files[str(dms_path.relative_to(root))] = {"sha256": _sha256(dms_path)}
        manifest_files[str(panel_path.relative_to(root))] = {"sha256": _sha256(panel_path)}
        df = _clean_mutation_frame(pd.read_csv(dms_path), meta["label_col"])
        feats = build_multimodal_features(meta["pathogen"], df)
        X = _stack_features(feats)
        panel_df = pd.read_csv(panel_path)
        cols = _select_panel_columns(panel_df, meta)
        panel = _align_panel_to_dms(df, panel_df, cols)
        y = df[meta["label_col"]].astype(int).to_numpy()
        dms[name] = {
            "name": name,
            "pathogen": meta["pathogen"],
            "virus": meta["virus"],
            "df": df,
            "X": X,
            "X_rank": rank_gaussian(X),
            "sites": df["i"].astype(int).to_numpy(),
            "y": y,
            "panel": panel,
            "panel_columns": cols,
            "label_col": meta["label_col"],
        }
        if verbose:
            print(f"  DMS {name:5s}: n={len(y):5d} pos={int(y.sum()):4d} panel_m={len(cols):3d}", flush=True)

    gisaid = _build_gisaid_view(root, X_full, clean_full_csv)
    gisaid_path = gisaid["path"]
    manifest_files[str(gisaid_path.relative_to(root))] = {"sha256": _sha256(gisaid_path)}
    ho = gisaid["omicron_holdout_mask"]
    post = gisaid["post_cutoff_mask"]
    if verbose:
        print(
            f"  GISAID rows={len(gisaid['df'])} | Omicron holdout n={int(ho.sum())} "
            f"pos={int(gisaid['y_omicron'].sum())} | post-cutoff n={int(post.sum())} "
            f"pos={int(gisaid['y_post_all'][post].sum())}",
            flush=True,
        )
    gisaid["X_full_rank"] = rank_gaussian(X_full)
    manifest = {
        "files": manifest_files,
        "feature_names": FEATURE_NAMES,
        "feature_dim": len(FEATURE_NAMES),
        "dms_counts": {
            k: {
                "n": int(len(v["y"])),
                "n_pos": int(v["y"].sum()),
                "panel_m": int(v["panel"].shape[1]),
                "n_sites": int(len(np.unique(v["sites"]))),
            }
            for k, v in dms.items()
        },
        "gisaid": {
            "n": int(len(gisaid["df"])),
            "omicron_holdout_n": int(ho.sum()),
            "omicron_holdout_pos": int(gisaid["y_omicron"].sum()),
            "post_cutoff_n": int(post.sum()),
            "post_cutoff_pos": int(gisaid["y_post_all"][post].sum()),
        },
    }
    return {
        "dms": dms,
        "full": {"df": full_df, "X": X_full},
        "gisaid": gisaid,
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Panel-Meta Supervision: functional targets and tree ensembles
# ---------------------------------------------------------------------------


def panel_functional(P: np.ndarray, mode: str = "logmax") -> np.ndarray:
    """Permutation-invariant functionals of a multi-antibody escape profile P (n, M)."""
    P = np.asarray(P, dtype=np.float64)
    L = np.log1p(np.clip(P, 0.0, None))
    if mode == "logmax":
        return L.max(axis=1)
    if mode == "logmean":
        return L.mean(axis=1)
    if mode == "logq95":
        return np.quantile(L, 0.95, axis=1)
    if mode == "logq90":
        return np.quantile(L, 0.90, axis=1)
    if mode == "rawmax":
        return P.max(axis=1)
    if mode == "rawmean":
        return P.mean(axis=1)
    if mode == "maxrank":
        out = np.zeros_like(P, dtype=np.float64)
        for j in range(P.shape[1]):
            out[:, j] = (rankdata(P[:, j]) - 0.5) / P.shape[0]
        return out.max(axis=1)
    if mode == "top10rank":
        out = np.zeros_like(P, dtype=np.float64)
        for j in range(P.shape[1]):
            out[:, j] = (rankdata(P[:, j]) - 0.5) / P.shape[0]
        k = max(1, int(0.1 * P.shape[1]))
        return np.sort(out, axis=1)[:, -k:].mean(axis=1)
    raise ValueError(f"Unknown panel functional {mode!r}")


class PanelMetaEnsemble:
    """ExtraTrees/RandomForest ensemble trained on panel-meta tail/breadth functionals.

    Five regressors:
      * three ExtraTrees models on log-tail ``log(1 + max_m P_m)`` with different depths
        (10/8, 14/4, unconstrained/8),
      * one RandomForest on log-tail (12/6),
      * one ExtraTrees on log-breadth ``mean_m log(1 + P_m)`` (12/6).

    Prediction averages rank-Gaussian-calibrated model outputs.  Raw predictions are also
    retained for functional ablation reporting.
    """

    def __init__(
        self,
        n_estimators: int = 400,
        seed: int = 42,
        n_jobs: int = -1,
        specs: Optional[List[Tuple[str, str, str, Optional[int], int]]] = None,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.seed = int(seed)
        self.n_jobs = n_jobs
        # (name, family, functional, max_depth, min_samples_leaf)
        self.specs = specs or [
            ("et_logmax_d10_l8", "et", "logmax", 10, 8),
            ("et_logmax_d14_l4", "et", "logmax", 14, 4),
            ("et_logmax_dNone_l8", "et", "logmax", None, 8),
            ("rf_logmax_d12_l6", "rf", "logmax", 12, 6),
            ("et_logmean_d12_l6", "et", "logmean", 12, 6),
        ]
        self.models_: List[Tuple[str, str, Any]] = []
        self.feature_dim_: Optional[int] = None
        self.is_fitted_ = False

    def fit(self, X: np.ndarray, P: np.ndarray) -> "PanelMetaEnsemble":
        X = np.asarray(X, dtype=np.float32)
        self.feature_dim_ = int(X.shape[1])
        self.models_ = []
        targets = {mode: panel_functional(P, mode) for mode in {"logmax", "logmean"}}
        for name, family, functional, depth, leaf in self.specs:
            kwargs = dict(
                n_estimators=self.n_estimators,
                max_depth=depth,
                min_samples_leaf=leaf,
                max_features=0.7 if family == "et" else 0.5,
                random_state=self.seed,
                n_jobs=self.n_jobs,
            )
            Est = ExtraTreesRegressor if family == "et" else RandomForestRegressor
            model = Est(**kwargs).fit(X, targets[functional])
            self.models_.append((name, functional, model))
        self.is_fitted_ = True
        return self

    def predict_components(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("PanelMetaEnsemble is not fitted")
        X = np.asarray(X, dtype=np.float32)
        return {name: np.asarray(m.predict(X), dtype=np.float64) for name, _, m in self.models_}

    def predict(self, X: np.ndarray) -> np.ndarray:
        comps = self.predict_components(X)
        return rank_normalize_scores(
            np.mean([rank_normalize_scores(v) for v in comps.values()], axis=0)
        )

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "class": "PanelMetaEnsemble",
                "n_estimators": self.n_estimators,
                "seed": self.seed,
                "specs": self.specs,
                "feature_dim": self.feature_dim_,
                "models": [(name, functional, model) for name, functional, model in self.models_],
            },
            path,
            compress=3,
        )

    @classmethod
    def load(cls, path: Path) -> "PanelMetaEnsemble":
        blob = joblib.load(path)
        if blob.get("class") != "PanelMetaEnsemble":
            raise ValueError(f"Not a PanelMetaEnsemble artifact: {path}")
        obj = cls(
            n_estimators=blob["n_estimators"],
            seed=blob["seed"],
            specs=blob["specs"],
            n_jobs=1,
        )
        obj.feature_dim_ = blob.get("feature_dim")
        obj.models_ = list(blob["models"])
        obj.is_fitted_ = True
        return obj


class BinaryEscapeEnsemble:
    """Two ExtraTrees classifiers on source binary escape labels (same family as prior Aegis)."""

    def __init__(self, n_estimators: int = 350, seed: int = 42, n_jobs: int = -1) -> None:
        self.n_estimators = int(n_estimators)
        self.seed = int(seed)
        self.n_jobs = n_jobs
        self.models_: List[ExtraTreesClassifier] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinaryEscapeEnsemble":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        self.models_ = []
        for depth, leaf, seed in [(12, 6, self.seed), (16, 5, self.seed + 35)]:
            m = ExtraTreesClassifier(
                n_estimators=self.n_estimators,
                max_depth=depth,
                min_samples_leaf=leaf,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=self.n_jobs,
            )
            m.fit(X, y)
            self.models_.append(m)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("BinaryEscapeEnsemble is not fitted")
        X = np.asarray(X, dtype=np.float32)
        probs = [
            rank_normalize_scores(m.predict_proba(X)[:, 1])
            for m in self.models_
        ]
        return rank_normalize_scores(np.mean(probs, axis=0))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "class": "BinaryEscapeEnsemble",
                "n_estimators": self.n_estimators,
                "seed": self.seed,
                "models": self.models_,
            },
            path,
            compress=3,
        )

    @classmethod
    def load(cls, path: Path) -> "BinaryEscapeEnsemble":
        blob = joblib.load(path)
        if blob.get("class") != "BinaryEscapeEnsemble":
            raise ValueError(f"Not a BinaryEscapeEnsemble artifact: {path}")
        obj = cls(n_estimators=blob["n_estimators"], seed=blob["seed"], n_jobs=1)
        obj.models_ = list(blob["models"])
        return obj


# ---------------------------------------------------------------------------
# EHEF-Panel neural architecture
# ---------------------------------------------------------------------------


class SetAttentionBlock(nn.Module):
    """Permutation-equivariant self-attention across substitutions inside one site hyperedge."""

    def __init__(self, d: int, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d)
        )

    def forward(self, x: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        # x: (N_sites, K_tokens, D), tok_mask: (N_sites, K_tokens) bool
        h = self.ln1(x)
        out, _ = self.attn(h, h, h, key_padding_mask=~tok_mask, need_weights=False)
        x = x + self.drop(out)
        x = x + self.ffn(self.ln2(x))
        return x * tok_mask.unsqueeze(-1).to(x.dtype)


class GraphFieldBlock(nn.Module):
    """3D C-alpha contact-graph attention with distance-RBF edge bias for site fields."""

    def __init__(self, d: int, heads: int = 4, dropout: float = 0.2, n_rbf: int = 8) -> None:
        super().__init__()
        self.d = d
        self.h = heads
        self.dh = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3)
        self.o = nn.Linear(d, d)
        self.edge_mlp = nn.Sequential(
            nn.Linear(n_rbf, heads * 2), nn.GELU(), nn.Linear(heads * 2, heads)
        )
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d)
        )

    def forward(
        self,
        x: torch.Tensor,
        node_mask: torch.Tensor,
        edge_rbf: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        n, dim = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(n, 3, self.h, self.dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        logits = torch.einsum("ihd,jhd->hij", q, k) / math.sqrt(self.dh)
        bias = self.edge_mlp(edge_rbf).permute(2, 0, 1)  # (H, N, N)
        logits = logits + bias
        valid = (node_mask[:, None] * node_mask[None, :]) > 0.5
        logits = logits.masked_fill(~(edge_mask & valid)[None], -1e9)
        att = self.drop(torch.softmax(logits, dim=-1))
        out = torch.einsum("hij,jhd->ihd", att, v).reshape(n, dim)
        x = x + self.drop(self.o(out))
        x = x + self.ffn(self.ln2(x))
        return x * node_mask[:, None]


class EHEFPanel(nn.Module):
    """Epistatic Hypergraph Escape Field Network with panel-meta multi-task heads.

    Forward inputs are a batch prepared by :func:`prepare_ehef_batch`:
      ``x`` (N_sites, K, F), ``tok_mask`` (N_sites, K), ``wt_idx`` (N_sites,),
      ``mut_idx`` (N_sites, K), ``node_mask`` (N_sites,), ``edge_mask`` (N_sites, N_sites),
      ``edge_rbf`` (N_sites, N_sites, 8).
    Outputs per-substitution profile, scalar tail, and binary logit for a dataset head name.
    """

    def __init__(
        self,
        d_in: int,
        profile_dims: Dict[str, int],
        d: int = 64,
        heads: int = 4,
        n_set: int = 2,
        n_graph: int = 2,
        dropout: float = 0.25,
        use_set: bool = True,
        use_graph: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d = int(d)
        self.heads = int(heads)
        self.n_set = int(n_set)
        self.n_graph = int(n_graph)
        self.dropout = float(dropout)
        self.use_set = bool(use_set)
        self.use_graph = bool(use_graph)
        self.profile_dims = {str(k): int(v) for k, v in profile_dims.items()}

        self.in_norm = nn.LayerNorm(d_in)
        self.in_mlp = nn.Sequential(
            nn.Linear(d_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout)
        )
        self.wt_emb = nn.Embedding(20, d)
        self.mut_emb = nn.Embedding(20, d)
        nn.init.normal_(self.wt_emb.weight, std=0.02)
        nn.init.normal_(self.mut_emb.weight, std=0.02)
        self.set_blocks = (
            nn.ModuleList([SetAttentionBlock(d, heads, dropout) for _ in range(n_set)])
            if use_set
            else nn.ModuleList()
        )
        self.site_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.site_pool = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.site_ln = nn.LayerNorm(d)
        self.graph_blocks = (
            nn.ModuleList([GraphFieldBlock(d, heads, dropout) for _ in range(n_graph)])
            if use_graph
            else nn.ModuleList()
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(d * 5, d * 2),
            nn.LayerNorm(d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.profile_heads = nn.ModuleDict({k: nn.Linear(d, m) for k, m in self.profile_dims.items()})
        self.scalar_heads = nn.ModuleDict({k: nn.Linear(d, 1) for k in self.profile_dims})
        self.binary_heads = nn.ModuleDict({k: nn.Linear(d, 1) for k in self.profile_dims})

    def encode_tokens(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.in_norm(batch["x"])
        h0 = (
            self.in_mlp(x)
            + self.wt_emb(batch["wt_idx"])[:, None, :]
            + self.mut_emb(batch["mut_idx"])
        )
        h0 = h0 * batch["tok_mask"].unsqueeze(-1).to(h0.dtype)
        h = h0
        for blk in self.set_blocks:
            h = blk(h, batch["tok_mask"])
        n_sites = h.shape[0]
        if self.use_set:
            q = self.site_query.expand(n_sites, 1, self.d)
            hln = self.site_ln(h)
            z, _ = self.site_pool(
                q, hln, hln, key_padding_mask=~batch["tok_mask"], need_weights=False
            )
            z = z.squeeze(1)
        else:
            denom = batch["tok_mask"].float().sum(1, keepdim=True).clamp(min=1.0)
            z = (h * batch["tok_mask"].unsqueeze(-1).to(h.dtype)).sum(1) / denom
        for blk in self.graph_blocks:
            z = blk(z, batch["node_mask"], batch["edge_rbf"], batch["edge_mask"])
        zfield = z[:, None, :].expand_as(h)
        feat = torch.cat([h, h0, zfield, h * zfield, h - zfield], dim=-1)
        emb = self.out_mlp(feat)
        return emb, z

    def forward(self, batch: Dict[str, torch.Tensor], ds_name: str) -> Dict[str, torch.Tensor]:
        if ds_name not in self.profile_dims:
            raise KeyError(f"No head for dataset {ds_name!r}")
        emb, _ = self.encode_tokens(batch)
        tok_mask = batch["tok_mask"].to(emb.dtype)
        prof = self.profile_heads[ds_name](emb) * tok_mask.unsqueeze(-1)
        scalar = self.scalar_heads[ds_name](emb).squeeze(-1) * tok_mask
        logit = self.binary_heads[ds_name](emb).squeeze(-1) * tok_mask
        return {"profile": prof, "scalar": scalar, "logit": logit}


# ------------------------- batch/tensor preparation -------------------------


def build_edge_arrays(
    coords: np.ndarray, valid_sites: np.ndarray, k: int = 12, cutoff: float = 12.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Build 12-Angstrom C-alpha contact adjacency and 8 Gaussian distance-RBF features."""
    n = len(coords)
    centers = np.linspace(4.0, 18.0, 8, dtype=np.float32)
    sigma = 2.2
    dist = np.full((n, n), 1e6, dtype=np.float32)
    ok = (~np.isnan(coords).any(axis=1)) & np.asarray(valid_sites, dtype=bool)
    for i in range(n):
        if not ok[i]:
            continue
        d = np.linalg.norm(coords - coords[i], axis=1)
        d[~ok] = 1e6
        d[i] = 0.0
        dist[i] = d
    edge_mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        if not ok[i]:
            edge_mask[i, i] = True
            continue
        order = np.argsort(dist[i])
        cnt = 0
        for j in order:
            if j == i:
                edge_mask[i, j] = True
                continue
            if dist[i, j] <= cutoff and cnt < k:
                edge_mask[i, j] = True
                cnt += 1
            elif cnt >= k:
                break
    rbf = np.exp(-((dist[:, :, None] - centers[None, None, :]) ** 2) / (2.0 * sigma**2))
    rbf = rbf.astype(np.float32)
    rbf[~edge_mask] = 0.0
    return edge_mask, rbf


def prepare_ehef_batch(pid: str, df: pd.DataFrame, X: np.ndarray) -> Dict[str, Any]:
    """Pack a mutation table into site-hyperedge & 3D contact-graph tensors.

    ``X`` must have rows aligned to ``df``.  Site ids are grouped; all candidate
    substitutions at a site become the tokens of one site hyperedge.  A mapping
    ``row_to_site``/``row_to_tok`` allows row-level labels and predictions.
    """
    X = np.asarray(X, dtype=np.float32)
    sites = sorted(df["i"].astype(int).unique().tolist())
    site_to_idx = {s: j for j, s in enumerate(sites)}
    site_idx = df["i"].astype(int).map(site_to_idx).to_numpy()
    n_sites = len(sites)
    groups: Dict[int, List[int]] = {j: [] for j in range(n_sites)}
    for r, sj in enumerate(site_idx):
        groups[int(sj)].append(r)
    k_tok = max(len(v) for v in groups.values())
    n_feat = X.shape[1]
    x_arr = np.zeros((n_sites, k_tok, n_feat), dtype=np.float32)
    mut_idx = np.zeros((n_sites, k_tok), dtype=np.int64)
    tok_mask = np.zeros((n_sites, k_tok), dtype=bool)
    wt_idx = np.zeros(n_sites, dtype=np.int64)
    row_to_site = np.zeros(len(df), dtype=np.int64)
    row_to_tok = np.zeros(len(df), dtype=np.int64)
    for sj, s in enumerate(sites):
        rows = groups[sj]
        wt_val = str(df.iloc[rows[0]]["wt"])
        wt_idx[sj] = AA_IDX.get(wt_val, 0)
        for k, r in enumerate(rows):
            x_arr[sj, k] = X[r]
            mut_idx[sj, k] = AA_IDX.get(str(df.iloc[r]["mut"]), 0)
            tok_mask[sj, k] = True
            row_to_site[r] = sj
            row_to_tok[r] = k

    from aegis_escape.feature_builder import MultiParadigmCache

    wt_seq = get_wt_sequence(pid)
    ca = MultiParadigmCache.get_instance().get_primary_ca_coords(pid, wt_seq)
    coords = np.full((n_sites, 3), np.nan, dtype=np.float32)
    for sj, s in enumerate(sites):
        if s in ca:
            coords[sj] = ca[s]
    edge_mask, edge_rbf = build_edge_arrays(coords, ~np.isnan(coords).any(axis=1))
    return {
        "x": torch.from_numpy(x_arr),
        "tok_mask": torch.from_numpy(tok_mask),
        "mut_idx": torch.from_numpy(mut_idx),
        "wt_idx": torch.from_numpy(wt_idx),
        "node_mask": torch.ones(n_sites, dtype=torch.float32),
        "edge_mask": torch.from_numpy(edge_mask),
        "edge_rbf": torch.from_numpy(edge_rbf),
        "row_to_site": row_to_site,
        "row_to_tok": row_to_tok,
        "sites": np.asarray(sites, dtype=np.int64),
        "n_sites": n_sites,
    }


def batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def prep_profile_targets(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize log1p(panel) per antibody using source panel statistics."""
    L = np.log1p(np.clip(np.asarray(P, dtype=np.float64), 0.0, None))
    mu = L.mean(axis=0, keepdims=True)
    sd = L.std(axis=0, keepdims=True) + 1e-8
    return ((L - mu) / sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def scatter_target(
    batch: Dict[str, Any], rows: np.ndarray, values: np.ndarray
) -> torch.Tensor:
    """Scatter row-level targets (n_rows, C) onto (N_sites, K_tokens, C) tensor."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    target = torch.zeros(
        (batch["n_sites"], batch["x"].shape[1], values.shape[1]), dtype=torch.float32
    )
    rows = np.asarray(rows, dtype=np.int64)
    s = batch["row_to_site"][rows]
    t = batch["row_to_tok"][rows]
    target[torch.from_numpy(s.copy()), torch.from_numpy(t.copy())] = torch.from_numpy(
        values.astype(np.float32)
    )
    return target


def aggregate_profile_predictions(
    profile_tokens: np.ndarray,
    batch: Dict[str, Any],
    rows: np.ndarray,
    mode: str,
    mu: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    """Aggregate per-antibody profile predictions at site rows into a scalar escape score.

    ``profile_tokens`` is (N_sites, K, M) standardized log1p predictions.  Modes:
    ``zmax``/``zmean``/``ztopk10`` on standardized values, or ``rawmax``/``rawmean``/
    ``rawtopk10`` after inverting standardization to log1p scale and exponentiating.
    """
    rows = np.asarray(rows, dtype=np.int64)
    s = batch["row_to_site"][rows]
    t = batch["row_to_tok"][rows]
    vals = profile_tokens[s, t]
    if mode == "zmax":
        return vals.max(axis=1)
    if mode == "zmean":
        return vals.mean(axis=1)
    if mode == "ztopk10":
        k = max(1, int(0.1 * vals.shape[1]))
        return np.sort(vals, axis=1)[:, -k:].mean(axis=1)
    if mode in ("rawmax", "rawmean", "rawtopk10", "rawmax10"):
        logp = np.clip(vals * sd[None, :] + mu[None, :], -5.0, 20.0)
        raw = np.expm1(logp)
        if mode == "rawmax":
            return raw.max(axis=1)
        if mode == "rawmean":
            return raw.mean(axis=1)
        k = max(1, int(0.1 * vals.shape[1]))
        return np.sort(raw, axis=1)[:, -k:].mean(axis=1)
    raise ValueError(f"Unknown profile aggregation mode {mode!r}")


def make_training_dataset(
    name: str,
    df: pd.DataFrame,
    X_rank: np.ndarray,
    panel: np.ndarray,
    y: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Precompute a device-resident multi-task training package for one DMS dataset."""
    batch = prepare_ehef_batch(DATASET_META[name]["pathogen"], df, X_rank)
    P_norm, mu, sd = prep_profile_targets(panel)
    maxlog = np.log1p(np.clip(panel.astype(np.float64), 0.0, None)).max(axis=1)
    max_mu = float(maxlog.mean())
    max_sd = float(maxlog.std() + 1e-8)
    max_z = ((maxlog - max_mu) / max_sd).astype(np.float32)
    rows = np.arange(len(y))
    y_tensor = scatter_target(batch, rows, P_norm)
    s_tensor = scatter_target(batch, rows, max_z[:, None]).squeeze(-1)
    b_tensor = scatter_target(batch, rows, y.astype(np.float32)[:, None]).squeeze(-1)
    pos = max(float(np.sum(y)), 1.0)
    neg = max(float(len(y) - np.sum(y)), 1.0)
    pos_weight = float(min(30.0, math.sqrt(neg / pos)))
    return {
        "name": name,
        "batch": batch_to_device(batch, device),
        "profile_target": y_tensor.to(device),
        "scalar_target": s_tensor.to(device),
        "binary_target": b_tensor.to(device),
        "pos_weight": pos_weight,
        "mu": mu.squeeze(0),
        "sd": sd.squeeze(0),
        "max_mu": max_mu,
        "max_sd": max_sd,
        "tok_mask": batch["tok_mask"].to(device),
    }


def train_ehef_panel(
    ds_list: Sequence[Dict[str, Any]],
    device: torch.device,
    epochs: int = 20,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    d: int = 64,
    heads: int = 4,
    n_set: int = 2,
    n_graph: int = 2,
    dropout: float = 0.25,
    seed: int = 42,
    profile_weight: float = 1.0,
    scalar_weight: float = 1.0,
    binary_weight: float = 0.3,
    use_set: bool = True,
    use_graph: bool = True,
    verbose: bool = True,
) -> Tuple[EHEFPanel, Dict[str, Any]]:
    """Train EHEF-Panel multi-task on source DMS datasets and return model + norm stats."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    d_in = int(ds_list[0]["batch"]["x"].shape[-1])
    profile_dims = {ds["name"]: int(ds["profile_target"].shape[-1]) for ds in ds_list}
    model = EHEFPanel(
        d_in,
        profile_dims,
        d=d,
        heads=heads,
        n_set=n_set,
        n_graph=n_graph,
        dropout=dropout,
        use_set=use_set,
        use_graph=use_graph,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1))
    t0 = __import__("time").time()
    for ep in range(int(epochs)):
        model.train()
        opt.zero_grad()
        ep_loss = 0.0
        parts: List[float] = []
        for ds in ds_list:
            out = model(ds["batch"], ds["name"])
            mask = ds["tok_mask"]
            mask_f = mask.to(out["profile"].dtype).unsqueeze(-1)
            lp = F.smooth_l1_loss(
                out["profile"] * mask_f,
                ds["profile_target"] * mask_f,
                beta=1.0,
            )
            ls = F.smooth_l1_loss(out["scalar"][mask], ds["scalar_target"][mask], beta=1.0)
            lb = F.binary_cross_entropy_with_logits(
                out["logit"][mask],
                ds["binary_target"][mask],
                pos_weight=torch.tensor(ds["pos_weight"], device=device),
            )
            loss = (
                profile_weight * lp + scalar_weight * ls + binary_weight * lb
            ) / max(len(ds_list), 1)
            loss.backward()
            ep_loss += float(loss.detach()) * max(len(ds_list), 1)
            parts.append(float(loss.detach()) * max(len(ds_list), 1))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if verbose and (ep == 0 or ep == int(epochs) - 1 or (ep + 1) % 5 == 0):
            print(
                f"  [EHEF-Panel] epoch {ep+1:03d}/{epochs} loss={ep_loss:.4f} "
                f"parts={[round(p, 4) for p in parts]} elapsed={__import__('time').time()-t0:.1f}s",
                flush=True,
            )
    model.eval()
    stats: Dict[str, Any] = {
        "epochs": int(epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "d": int(d),
        "heads": int(heads),
        "n_set": int(n_set),
        "n_graph": int(n_graph),
        "dropout": float(dropout),
        "seed": int(seed),
        "profile_weight": float(profile_weight),
        "scalar_weight": float(scalar_weight),
        "binary_weight": float(binary_weight),
        "use_set": bool(use_set),
        "use_graph": bool(use_graph),
        "datasets": [ds["name"] for ds in ds_list],
        "norm": {
            ds["name"]: {
                "mu": np.asarray(ds["mu"], dtype=np.float32),
                "sd": np.asarray(ds["sd"], dtype=np.float32),
                "max_mu": float(ds["max_mu"]),
                "max_sd": float(ds["max_sd"]),
                "pos_weight": float(ds["pos_weight"]),
                "profile_m": int(ds["profile_target"].shape[-1]),
            }
            for ds in ds_list
        },
        "elapsed_sec": round(__import__("time").time() - t0, 2),
    }
    return model, stats


def predict_ehef_panel(
    model: EHEFPanel,
    batch: Dict[str, Any],
    ds_name: str,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Run EHEF-Panel on a raw/prepared batch and return CPU numpy token predictions."""
    model.eval()
    b = batch_to_device(batch, device)
    with torch.no_grad():
        out = model(b, ds_name)
    return {k: v.detach().cpu().numpy() for k, v in out.items()}


def _to_serializable_norm(norm: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in norm.items():
        out[k] = {
            kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()
        }
    return out


def _norm_from_serializable(norm: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in norm.items():
        out[k] = {
            "mu": np.asarray(v["mu"], dtype=np.float32),
            "sd": np.asarray(v["sd"], dtype=np.float32),
            "max_mu": float(v["max_mu"]),
            "max_sd": float(v["max_sd"]),
            "pos_weight": float(v.get("pos_weight", 1.0)),
            "profile_m": int(v["profile_m"]),
        }
    return out


def save_ehef_checkpoint(
    path: Path, model: EHEFPanel, stats: Dict[str, Any], extra: Optional[Dict[str, Any]] = None
) -> None:
    """Persist a real trained EHEF-Panel checkpoint with architecture + normalization."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "epifield_ehef_panel_v1",
        "state_dict": model.state_dict(),
        "config": {
            "d_in": model.d_in,
            "profile_dims": model.profile_dims,
            "d": model.d,
            "heads": model.heads,
            "n_set": model.n_set,
            "n_graph": model.n_graph,
            "dropout": model.dropout,
            "use_set": model.use_set,
            "use_graph": model.use_graph,
        },
        "norm": _to_serializable_norm(stats["norm"]),
        "train_stats": {
            k: v for k, v in stats.items() if k != "norm"
        },
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_ehef_checkpoint(path: Path, device: Optional[torch.device] = None) -> Tuple[EHEFPanel, Dict[str, Any]]:
    """Load EHEF-Panel weights and reconstruct the exact architecture and normalizers."""
    device = device or torch.device("cpu")
    payload = torch.load(path, map_location=device)
    if payload.get("format") != "epifield_ehef_panel_v1":
        raise ValueError(f"Unexpected checkpoint format in {path}")
    cfg = payload["config"]
    model = EHEFPanel(
        d_in=cfg["d_in"],
        profile_dims=cfg["profile_dims"],
        d=cfg["d"],
        heads=cfg["heads"],
        n_set=cfg["n_set"],
        n_graph=cfg["n_graph"],
        dropout=cfg["dropout"],
        use_set=cfg["use_set"],
        use_graph=cfg["use_graph"],
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    meta = {
        "config": cfg,
        "norm": _norm_from_serializable(payload["norm"]),
        "train_stats": payload.get("train_stats", {}),
        "extra": payload.get("extra", {}),
    }
    return model, meta


# ---------------------------------------------------------------------------
# Source-calibrated rank fusion (ablation / optional meta-learner)
# ---------------------------------------------------------------------------


def fit_source_calibrated_meta(
    rank_feature_blocks: Sequence[np.ndarray],
    y_blocks: Sequence[np.ndarray],
    C: float = 1.0,
    seed: int = 42,
) -> Tuple[LogisticRegression, Dict[str, Any]]:
    """Fit a balanced L2 logistic meta-learner over source OOF/LODO stream ranks."""
    F = np.vstack([np.asarray(b, dtype=np.float64) for b in rank_feature_blocks])
    y = np.concatenate([np.asarray(b).astype(int) for b in y_blocks])
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=4000, random_state=seed)
    lr.fit(F, y)
    return lr, {"n": int(len(y)), "n_pos": int(y.sum()), "C": float(C)}


def predict_source_calibrated_meta(lr: LogisticRegression, rank_features: np.ndarray) -> np.ndarray:
    return lr.decision_function(np.asarray(rank_features, dtype=np.float64))
