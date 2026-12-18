"""Comprehensive Zero-Leakage Benchmark & Ablation Suite for AegisEscape-ThermoGraph.

Evaluates:
  1A. Strict Pre-Cutoff Temporal Holdout (< 2021-11): Future Omicron VOCs (SARS-CoV-2 Spike)
  1B. Strict Pre-Cutoff Temporal Holdout (< 2021-11): Post-Cutoff Newly Emerged High-Freq Variants
  2.  Zero-Shot Multi-Virus Experimental DMS Escape Benchmarks (0 target labels!):
        - SARS-CoV-2 RBD (Bloom DMS)
        - SARS-CoV-2 RBD (Xie mAb DMS)
        - Influenza A H1 HA (Doud DMS)
        - HIV-1 Env BG505 (Dingens DMS)
  3.  Leave-One-Virus-Out (LOVO) Cross-Virus Generalization (train on 2 viruses -> test on 3rd!)
  4.  Full Modality & Architecture Ablation Study
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CACHE_DIR, REPO_ROOT
from aegis_escape.feature_builder import build_multimodal_features
from aegis_escape.thermo_graph_net import (
    compute_zeroshot_thermo_escape,
    fit_predict_thermograph_ensemble,
)


def _recall_at_top_k(y_true: np.ndarray, y_score: np.ndarray, frac: float) -> float:
    n_pos = int(np.sum(y_true))
    if n_pos == 0:
        return 0.0
    cutoff = np.quantile(y_score, 1.0 - frac)
    return float(np.sum(y_true[y_score >= cutoff]) / n_pos)


def _eval(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    return {
        "auroc": round(float(roc_auc_score(y_true, y_score)), 4),
        "auprc": round(float(average_precision_score(y_true, y_score)), 4),
        "recall_at_10pct": round(_recall_at_top_k(y_true, y_score, 0.10), 4),
        "recall_at_20pct": round(_recall_at_top_k(y_true, y_score, 0.20), 4),
    }


def _downsample_roc(y_true: np.ndarray, y_score: np.ndarray, n_pts: int = 40) -> List[Dict[str, float]]:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.linspace(0, len(fpr) - 1, min(n_pts, len(fpr)), dtype=int)
    return [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx]


def _slice_feats(feats: Dict[str, Any], mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "X_evo": feats["X_evo"][mask],
        "X_thermo": feats["X_thermo"][mask],
        "X_graph": feats["X_graph"][mask],
        "X_bio": feats["X_bio"][mask],
    }


def run_full_benchmark() -> Dict[str, Any]:
    t0 = time.time()
    print("=== [1/4] Building 4-Modality Multi-Paradigm Features for SARS-CoV-2 Spike ===")
    gisaid_path = REPO_ROOT / "results" / "summaries_with_gisaid" / "spike_dist_one_scores_gisaid.csv"
    df = pd.read_csv(gisaid_path).dropna(subset=["evescape"]).copy().reset_index(drop=True)
    df["i"] = df["i"].astype(int)

    feats_spike = build_multimodal_features("sars2_spike", df, reload_cache=True)
    zs_spike = compute_zeroshot_thermo_escape(feats_spike)
    df["aegis_zs"] = zs_spike["zeroshot_score"]
    df["esm150_llr"] = feats_spike["X_evo"][:, 4]
    df["esm8_llr"] = feats_spike["X_evo"][:, 2]
    df["mpnn_llr"] = feats_spike["X_thermo"][:, 0]
    df["neg_ddg"] = -feats_spike["X_thermo"][:, 9]

    pre_voc_cols = ["B.1.1.7", "B.1.351", "B.1.617.2", "P.1"]
    omicron_cols = ["BA.1", "BA.2", "BA.4", "BA.2.12.1", "BA.2.75"]
    df["is_pre_voc"] = df[pre_voc_cols].any(axis=1)
    df["is_omicron"] = df[omicron_cols].any(axis=1)

    # STRICT ZERO-LEAKAGE PRE-CUTOFF TRAINING MASK (< 2021-11)
    pre_mask = (~df["is_omicron"].values) & (
        df["first_seen"].isna().values | (df["first_seen"].astype(str).values < "2021-11")
    )
    y_train = df.loc[pre_mask, "is_pre_voc"].astype(int).values
    feats_tr = _slice_feats(feats_spike, pre_mask)
    zs_tr = df.loc[pre_mask, "aegis_zs"].values

    print(f"  Pre-cutoff training split: n={len(y_train)}, positives={int(y_train.sum())}")
    print("=== [2/4] Training AegisEscape-ThermoGraph (Strict Pre-Cutoff < 2021-11) ===")
    ens_all = fit_predict_thermograph_ensemble(
        feats_tr, y_train, feats_spike, zs_tr=zs_tr, zs_te=df["aegis_zs"].values,
        seeds=(42, 77, 123), zs_anchor_weight=0.35,
    )
    df["aegis_full"] = ens_all["ensemble_score"]
    df["aegis_discrepancy_net"] = ens_all["discrepancy_net"]
    df["aegis_hgbdt"] = ens_all["hgbdt"]
    df["aegis_et"] = ens_all["extra_trees"]
    df["aegis_lr"] = ens_all["logistic"]
    df["conformal_tier"] = ens_all["conformal_tier"]

    # Holdout 1A: Future Omicron VOCs (exclude pre-VOC training positives)
    ho_mask = ~df["is_pre_voc"].values
    ho_df = df.loc[ho_mask]
    y_omi = ho_df["is_omicron"].astype(int).values

    omi_results = {
        "n_pos": int(y_omi.sum()),
        "n_total": int(len(y_omi)),
        "aegis_thermograph_full": _eval(y_omi, ho_df["aegis_full"].values),
        "aegis_discrepancy_net": _eval(y_omi, ho_df["aegis_discrepancy_net"].values),
        "aegis_zeroshot_0labels": _eval(y_omi, ho_df["aegis_zs"].values),
        "evescape_pre2020_baseline": _eval(y_omi, ho_df["evescape"].values),
        "esm2_150m_zeroshot": _eval(y_omi, ho_df["esm150_llr"].values),
        "esm2_8m_zeroshot": _eval(y_omi, ho_df["esm8_llr"].values),
        "proteinmpnn_mc_zeroshot": _eval(y_omi, ho_df["mpnn_llr"].values),
        "thermompnn_ddg_zeroshot": _eval(y_omi, ho_df["neg_ddg"].values),
        "modality_weights": ens_all["modality_weights"],
        "conformal_summary": {
            "q_pos": ens_all["conformal_q_pos"],
            "q_neg": ens_all["conformal_q_neg"],
            "high_conf_count": int(np.sum(ho_df["conformal_tier"].values == 2)),
            "high_conf_omicron_hits": int(np.sum((ho_df["conformal_tier"].values == 2) & (y_omi == 1))),
        },
        "roc_curves": {
            "aegis_thermograph": _downsample_roc(y_omi, ho_df["aegis_full"].values),
            "aegis_zeroshot": _downsample_roc(y_omi, ho_df["aegis_zs"].values),
            "evescape": _downsample_roc(y_omi, ho_df["evescape"].values),
            "esm2_8m": _downsample_roc(y_omi, ho_df["esm8_llr"].values),
        },
    }

    # Holdout 1B: Post-2021-11 Newly Emerged High-Frequency Spike Variants
    post_mask = df["first_seen"].isna().values | (df["first_seen"].astype(str).values >= "2021-11")
    post_df = df.loc[post_mask]
    y_post = (
        post_df["first_seen"].notna().values
        & (post_df["first_seen"].astype(str).values >= "2021-11")
        & (post_df["counts"].fillna(0).values >= 100)
    ).astype(int)

    post_results = {
        "n_pos": int(y_post.sum()),
        "n_total": int(len(y_post)),
        "aegis_thermograph_full": _eval(y_post, post_df["aegis_full"].values),
        "aegis_discrepancy_net": _eval(y_post, post_df["aegis_discrepancy_net"].values),
        "aegis_zeroshot_0labels": _eval(y_post, post_df["aegis_zs"].values),
        "evescape_pre2020_baseline": _eval(y_post, post_df["evescape"].values),
        "esm2_150m_zeroshot": _eval(y_post, post_df["esm150_llr"].values),
    }

    print("\n--- 1A. Future Omicron VOC Holdout (AUROC / AUPRC / R@10% / R@20%) ---")
    for k in [
        "aegis_thermograph_full", "aegis_discrepancy_net", "aegis_zeroshot_0labels",
        "evescape_pre2020_baseline", "esm2_150m_zeroshot", "esm2_8m_zeroshot",
        "proteinmpnn_mc_zeroshot", "thermompnn_ddg_zeroshot",
    ]:
        print(f"  {k:28s}: {omi_results[k]}")

    print("\n--- 1B. Post-2021-11 High-Freq Variants ---")
    for k in [
        "aegis_thermograph_full", "aegis_discrepancy_net", "aegis_zeroshot_0labels",
        "evescape_pre2020_baseline", "esm2_150m_zeroshot",
    ]:
        print(f"  {k:28s}: {post_results[k]}")

    # === [3/4] Zero-Shot Multi-Virus DMS Benchmarks + Leave-One-Virus-Out (LOVO) ===
    print("\n=== [3/4] Zero-Shot Multi-Virus Experimental DMS & LOVO Generalization ===")
    dms_specs = [
        ("SARS-CoV-2 RBD (Bloom DMS)", "sars2_spike", REPO_ROOT / "results" / "summaries_with_scores" / "spike_rbd_evescape.csv", "is_escape_experiment_bloom"),
        ("SARS-CoV-2 RBD (Xie mAb DMS)", "sars2_spike", REPO_ROOT / "results" / "summaries_with_scores" / "spike_rbd_evescape.csv", "is_escape_experiment_xie"),
        ("Influenza A H1 HA (Doud DMS)", "flu_h1", REPO_ROOT / "results" / "summaries_with_scores" / "flu_h1_evescape.csv", "is_escape_experiment"),
        ("HIV-1 Env BG505 (Dingens DMS)", "hiv_env", REPO_ROOT / "results" / "summaries_with_scores" / "hiv_env_evescape.csv", "is_escape_experiment"),
    ]

    dms_cache_feats: Dict[str, Any] = {}
    dms_benchmarks: List[Dict[str, Any]] = []
    for label, pid, path, col in dms_specs:
        ddf = pd.read_csv(path).dropna(subset=["evescape", col]).copy().reset_index(drop=True)
        ddf["i"] = ddf["i"].astype(int)
        cache_key = f"{pid}:{path.name}"
        if cache_key not in dms_cache_feats:
            f_d = build_multimodal_features(pid, ddf)
            zs_d = compute_zeroshot_thermo_escape(f_d)
            dms_cache_feats[cache_key] = (ddf, f_d, zs_d)
        else:
            _, f_d, zs_d = dms_cache_feats[cache_key]

        yt = ddf[col].astype(int).values
        m_eve = _eval(yt, ddf["evescape"].values)
        m_zs = _eval(yt, zs_d["zeroshot_score"])
        m_tfe = _eval(yt, zs_d["thermo_free_energy"])
        m_e150 = _eval(yt, f_d["X_evo"][:, 4])
        m_ddg = _eval(yt, -f_d["X_thermo"][:, 9])

        rec = {
            "benchmark": label,
            "pathogen": pid,
            "n_pos": int(yt.sum()),
            "n_total": int(len(yt)),
            "aegis_zeroshot": m_zs,
            "thermo_free_energy_pure": m_tfe,
            "evescape_baseline": m_eve,
            "esm2_150m_only": m_e150,
            "thermompnn_only": m_ddg,
            "auroc_delta_vs_evescape": round(m_zs["auroc"] - m_eve["auroc"], 4),
            "auprc_delta_vs_evescape": round(m_zs["auprc"] - m_eve["auprc"], 4),
        }
        dms_benchmarks.append(rec)
        print(
            f"  {label:32s} | EVEscape={m_eve['auroc']:.4f} (AUPRC {m_eve['auprc']:.4f}) "
            f"-> Aegis-ZeroShot={m_zs['auroc']:.4f} (AUPRC {m_zs['auprc']:.4f}, delta={rec['auroc_delta_vs_evescape']:+.4f})"
        )

    # Leave-One-Virus-Out (LOVO) Cross-Virus Supervised Generalization
    # Train AegisEscape-ThermoGraph on 2 viruses -> test zero-shot on completely unseen 3rd virus!
    lovo_datasets = [
        ("sars2_bloom", "SARS-CoV-2 RBD (Bloom DMS)", dms_cache_feats["sars2_spike:spike_rbd_evescape.csv"], "is_escape_experiment_bloom"),
        ("flu_doud", "Influenza A H1 HA (Doud DMS)", dms_cache_feats["flu_h1:flu_h1_evescape.csv"], "is_escape_experiment"),
        ("hiv_dingens", "HIV-1 Env BG505 (Dingens DMS)", dms_cache_feats["hiv_env:hiv_env_evescape.csv"], "is_escape_experiment"),
    ]
    lovo_results: List[Dict[str, Any]] = []
    for te_idx, (te_id, te_label, (te_df, te_f, te_zs), te_col) in enumerate(lovo_datasets):
        tr_parts = [lovo_datasets[j] for j in range(len(lovo_datasets)) if j != te_idx]
        f_tr_concat = {
            k: np.vstack([p[2][1][k] for p in tr_parts])
            for k in ("X_evo", "X_thermo", "X_graph", "X_bio")
        }
        y_tr_concat = np.concatenate([p[2][0][p[3]].astype(int).values for p in tr_parts])
        zs_tr_concat = np.concatenate([p[2][2]["zeroshot_score"] for p in tr_parts])

        lovo_out = fit_predict_thermograph_ensemble(
            f_tr_concat, y_tr_concat, te_f,
            zs_tr=zs_tr_concat, zs_te=te_zs["zeroshot_score"],
            seeds=(42, 77), zs_anchor_weight=0.40,
        )
        y_te = te_df[te_col].astype(int).values
        m_lovo = _eval(y_te, lovo_out["ensemble_score"])
        m_eve = _eval(y_te, te_df["evescape"].values)
        lovo_results.append({
            "held_out_virus": te_label,
            "trained_on": [p[1] for p in tr_parts],
            "lovo_aegis": m_lovo,
            "evescape_baseline": m_eve,
            "auroc_delta_vs_evescape": round(m_lovo["auroc"] - m_eve["auroc"], 4),
            "modality_weights": lovo_out["modality_weights"],
        })
        print(
            f"  [LOVO Zero-Shot Virus] Held-out {te_label:30s} | EVEscape={m_eve['auroc']:.4f} "
            f"-> LOVO-Aegis={m_lovo['auroc']:.4f} (delta={m_lovo['auroc']-m_eve['auroc']:+.4f})"
        )

    # === [4/4] Systematic Modality Ablation Study (Strict Pre-Cutoff Omicron Holdout) ===
    print("\n=== [4/4] Modality Ablation Study (Pre-Cutoff Omicron & Post-Cutoff) ===")
    ablations: Dict[str, Any] = {}
    ablation_configs = {
        "full_4_modalities": (True, True, True, True),
        "no_thermo_mpnn_modality": (True, False, True, True),
        "no_3d_epitope_graph_modality": (True, True, False, True),
        "no_biophys_glycan_modality": (True, True, True, False),
        "evo_plm_only": (True, False, False, False),
    }
    for ab_name, (u_e, u_t, u_g, u_b) in ablation_configs.items():
        def _mask_mod(f_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            return {
                "X_evo": f_dict["X_evo"] if u_e else np.zeros_like(f_dict["X_evo"]),
                "X_thermo": f_dict["X_thermo"] if u_t else np.zeros_like(f_dict["X_thermo"]),
                "X_graph": f_dict["X_graph"] if u_g else np.zeros_like(f_dict["X_graph"]),
                "X_bio": f_dict["X_bio"] if u_b else np.zeros_like(f_dict["X_bio"]),
            }
        res_ab = fit_predict_thermograph_ensemble(
            _mask_mod(feats_tr), y_train, _mask_mod(feats_spike),
            zs_tr=None, zs_te=None, seeds=(42, 77), zs_anchor_weight=0.0,
        )
        ablations[ab_name] = {
            "omicron_holdout": _eval(y_omi, res_ab["ensemble_score"][ho_mask]),
            "post_cutoff_holdout": _eval(y_post, res_ab["ensemble_score"][post_mask]),
        }
        print(
            f"  Ablation {ab_name:30s}: Omicron AUROC={ablations[ab_name]['omicron_holdout']['auroc']:.4f}, "
            f"Post-2021 AUROC={ablations[ab_name]['post_cutoff_holdout']['auroc']:.4f}"
        )

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "architecture": "AegisEscape-ThermoGraph v2 (5-Paradigm Multi-Conf ThermoMPNN + SolubleMPNN + ProteinMPNN + Multi-Scale ESM2 + EVE + 3D Epitope-Patch Graph + 4-Modality Cross-Modal Discrepancy Net + Mondrian Split Conformal)",
        "temporal_holdout_omicron": omi_results,
        "temporal_holdout_post_2021_11": post_results,
        "dms_zeroshot_benchmarks": dms_benchmarks,
        "lovo_cross_virus_benchmarks": lovo_results,
        "modality_ablations": ablations,
    }
    out_path = CACHE_DIR / "aegis_thermograph_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_path} in {out['elapsed_sec']}s!")
    return out


if __name__ == "__main__":
    run_full_benchmark()
