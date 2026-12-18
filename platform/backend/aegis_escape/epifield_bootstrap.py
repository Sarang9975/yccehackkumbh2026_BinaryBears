"""Paired bootstrap uncertainty for key EPIFIELD benchmark comparisons.

Reads the saved ``epifield_predictions.npz`` / ``epifield_benchmark.json`` from the
benchmark output directory and the repository DMS/GISAID CSVs directly (no feature
reconstruction), reconstructs binary labels with the exact benchmark cleaning/masking
rules, and reports paired row-bootstrap percentile intervals for AUROC/AUPRC deltas.

Usage:
    python platform/backend/aegis_escape/epifield_bootstrap.py \
        --out-dir platform/cache/epifield --n-boot 1000 --seed 20261219
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import CACHE_DIR, REPO_ROOT  # noqa: E402


def _dms_label_frame(rel_csv: str, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(REPO_ROOT / rel_csv)
    return df.dropna(subset=["evescape", label_col]).reset_index(drop=True)


def load_labels_and_evescape() -> Dict[str, Dict[str, np.ndarray]]:
    """Reconstruct exact DMS and GISAID label vectors from repository CSVs."""
    specs = {
        "bloom": ("results/summaries_with_scores/spike_rbd_evescape.csv", "is_escape_experiment_bloom"),
        "xie": ("results/summaries_with_scores/spike_rbd_evescape.csv", "is_escape_experiment_xie"),
        "flu": ("results/summaries_with_scores/flu_h1_evescape.csv", "is_escape_experiment"),
        "hiv": ("results/summaries_with_scores/hiv_env_evescape.csv", "is_escape_experiment"),
    }
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for name, (rel, col) in specs.items():
        df = _dms_label_frame(rel, col)
        out[name] = {
            "y": df[col].astype(int).to_numpy(),
            "evescape": df["evescape"].astype(float).to_numpy(),
        }

    g = pd.read_csv(
        REPO_ROOT / "results/summaries_with_gisaid/spike_dist_one_scores_gisaid.csv"
    ).dropna(subset=["evescape"]).copy().reset_index(drop=True)
    g["i"] = g["i"].astype(int)
    g["wt"] = g["wt"].astype(str)
    g["mut"] = g["mut"].astype(str)

    pre_cols = ["B.1.1.7", "B.1.351", "B.1.617.2", "P.1"]
    omi_cols = ["BA.1", "BA.2", "BA.4", "BA.2.12.1", "BA.2.75"]
    is_pre_voc = g[pre_cols].fillna(False).astype(bool).any(axis=1).to_numpy()
    is_omicron = g[omi_cols].fillna(False).astype(bool).any(axis=1).to_numpy()
    first_seen = g["first_seen"]
    first_seen_str = first_seen.astype(str)
    notna = first_seen.notna().to_numpy()

    omicron_mask = ~is_pre_voc
    y_omicron = is_omicron[omicron_mask].astype(int)
    post_mask = (~notna) | (first_seen_str.to_numpy() >= "2021-11")
    y_post_all = (
        notna
        & (first_seen_str.to_numpy() >= "2021-11")
        & (g["counts"].fillna(0).to_numpy() >= 100)
    ).astype(int)
    y_post = y_post_all[post_mask]
    eve_post = g["evescape"].astype(float).to_numpy()[post_mask]
    out["gisaid"] = {
        "y_omicron": y_omicron,
        "evescape_omicron": g["evescape"].astype(float).to_numpy()[omicron_mask],
        "y_post": y_post,
        "evescape_post": eve_post,
    }
    return out


def _metrics(y: np.ndarray, s: np.ndarray) -> Tuple[float, float]:
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def _pct_ci(vals: np.ndarray) -> Tuple[float, float]:
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def paired_bootstrap(
    y: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261219,
) -> Dict[str, object]:
    """Paired row bootstrap of AUROC/AUPRC for scores ``a`` minus ``b``."""
    y = np.asarray(y).astype(int)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(y)
    p_a = _metrics(y, a)
    p_b = _metrics(y, b)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, 6), dtype=float)
    done = 0
    attempts = 0
    while done < n_boot:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        a_auc, a_ap = _metrics(yb, a[idx])
        b_auc, b_ap = _metrics(yb, b[idx])
        boots[done] = [a_auc, a_ap, b_auc, b_ap, a_auc - b_auc, a_ap - b_ap]
        done += 1
    return {
        "n": int(n),
        "n_pos": int(y.sum()),
        "n_boot": int(n_boot),
        "a": {"auroc": round(p_a[0], 4), "auprc": round(p_a[1], 4)},
        "b": {"auroc": round(p_b[0], 4), "auprc": round(p_b[1], 4)},
        "delta_a_minus_b": {
            "auroc": round(p_a[0] - p_b[0], 4),
            "auprc": round(p_a[1] - p_b[1], 4),
        },
        "ci95_delta_auroc": list(_pct_ci(boots[:, 4])),
        "ci95_delta_auprc": list(_pct_ci(boots[:, 5])),
        "ci95_a_auroc": list(_pct_ci(boots[:, 0])),
        "ci95_a_auprc": list(_pct_ci(boots[:, 1])),
        "ci95_b_auroc": list(_pct_ci(boots[:, 2])),
        "ci95_b_auprc": list(_pct_ci(boots[:, 3])),
    }


def main() -> Dict[str, object]:
    ap = argparse.ArgumentParser(description="Paired bootstrap CIs for EPIFIELD comparisons.")
    ap.add_argument("--out-dir", default=str(CACHE_DIR / "epifield"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    z = np.load(out_dir / "epifield_predictions.npz")
    rep = json.loads((out_dir / "epifield_benchmark.json").read_text(encoding="utf-8"))
    labels = load_labels_and_evescape()

    # Sanity-check that reconstructed labels agree with benchmark-reported counts.
    checks = {
        "cross_bloom_to_xie": (labels["xie"]["y"], 3819, 227),
        "cross_xie_to_bloom": (labels["bloom"]["y"], 3819, 635),
        "omicron": (labels["gisaid"]["y_omicron"], 10019, 42),
        "post": (labels["gisaid"]["y_post"], 8293, 891),
        "lovo_bloom": (labels["bloom"]["y"], 3819, 635),
        "lovo_xie": (labels["xie"]["y"], 3819, 227),
        "lovo_flu": (labels["flu"]["y"], 10735, 161),
        "lovo_hiv": (labels["hiv"]["y"], 12730, 76),
    }
    for name, (y, n, npos) in checks.items():
        if len(y) != n or int(y.sum()) != npos:
            raise RuntimeError(f"Label reconstruction mismatch for {name}: {len(y)}/{int(y.sum())}")

    # Verify reported benchmark baseline counts as an extra consistency guard.
    assert rep["cross_assay"]["bloom->xie"]["n"] == 3819
    assert rep["temporal_holdout"]["omicron_pre_cutoff_holdout"]["n_pos"] == 42
    assert rep["temporal_holdout"]["post_2021_11_high_freq_holdout"]["n_pos"] == 891

    specs = [
        (
            "cross_bloom_to_xie__panel_vs_evescape",
            labels["xie"]["y"],
            z["cross__bloom_to_xie__panel"],
            z["cross__bloom_to_xie__eve"],
        ),
        (
            "cross_xie_to_bloom__panel_vs_evescape",
            labels["bloom"]["y"],
            z["cross__xie_to_bloom__panel"],
            z["cross__xie_to_bloom__eve"],
        ),
        (
            "omicron__fusion_vs_evescape",
            labels["gisaid"]["y_omicron"],
            z["omicron__epifield_fusion_bin0.5_panel_rbd0.5"],
            z["omicron__evescape"],
        ),
        (
            "omicron__fusion_vs_binary_all_dms",
            labels["gisaid"]["y_omicron"],
            z["omicron__epifield_fusion_bin0.5_panel_rbd0.5"],
            z["omicron__binary_all_dms"],
        ),
        (
            "post__fusion_vs_evescape",
            labels["gisaid"]["y_post"],
            z["post__epifield_fusion_bin0.5_panel_rbd0.5"],
            z["post__evescape"],
        ),
        (
            "post__lodo_meta_vs_fusion",
            labels["gisaid"]["y_post"],
            z["post__source_calibrated_meta_lodo"],
            z["post__epifield_fusion_bin0.5_panel_rbd0.5"],
        ),
        (
            "lovo4_bloom__fusion_vs_evescape",
            labels["bloom"]["y"],
            z["lovo4__bloom__fusion"],
            labels["bloom"]["evescape"],
        ),
        (
            "lovo4_xie__fusion_vs_evescape",
            labels["xie"]["y"],
            z["lovo4__xie__fusion"],
            labels["xie"]["evescape"],
        ),
        (
            "lovo4_flu__fusion_vs_evescape",
            labels["flu"]["y"],
            z["lovo4__flu__fusion"],
            labels["flu"]["evescape"],
        ),
        (
            "lovo4_hiv__fusion_vs_evescape",
            labels["hiv"]["y"],
            z["lovo4__hiv__fusion"],
            labels["hiv"]["evescape"],
        ),
    ]

    results = {}
    for name, y, a, b in specs:
        results[name] = paired_bootstrap(y, a, b, n_boot=args.n_boot, seed=args.seed)
        r = results[name]
        print(
            f"{name:42s} a={r['a']['auroc']:.4f}/{r['a']['auprc']:.4f} "
            f"b={r['b']['auroc']:.4f}/{r['b']['auprc']:.4f} "
            f"dAUROC={r['delta_a_minus_b']['auroc']:+.4f} {r['ci95_delta_auroc']} "
            f"dAUPRC={r['delta_a_minus_b']['auprc']:+.4f} {r['ci95_delta_auprc']}",
            flush=True,
        )

    payload = {
        "method": (
            "Paired non-stratified row bootstrap with replacement; percentile 95% intervals; "
            "delta = a - b; labels reconstructed from the same repository CSVs and masks as "
            "run_epifield_benchmark.py; scores read from saved epifield_predictions.npz."
        ),
        "seed": int(args.seed),
        "n_boot": int(args.n_boot),
        "comparisons": results,
    }
    out_path = out_dir / "epifield_bootstrap_ci.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"saved {out_path}", flush=True)
    return payload


if __name__ == "__main__":
    main()
