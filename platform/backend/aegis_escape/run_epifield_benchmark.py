"""Reproducible EPIFIELD benchmark: trains real artifacts and evaluates leakage-free protocols.

Protocols
---------
1. Cross-assay antibody-panel transfer: Bloom RBD <-> Xie RBD.
2. Omicron VOC holdout (GISAID rows not in any of the four pre-VOC lineages;
   label = any Omicron lineage; 10,019 rows, 42 positives).  Matches the prior
   Aegis holdout definition; EPIFIELD trains only on DMS data (no GISAID rows).
3. Post-2021-11 high-frequency variant emergence holdout (exact mask, 891 positives).
4. Leave-one-virus-out (LOVO) cross-virus generalization.
5. Zero-shot biophysical priors and ablation studies (panel functional, feature modality,
   EHEF-Panel architecture, rank-fusion weight sensitivity).

Usage
-----
    python platform/backend/aegis_escape/run_epifield_benchmark.py \
        --out-dir platform/cache/epifield --epochs 20 --device cuda --seed 42

All reported metrics are computed by this script from freshly loaded repository CSVs.
Trained artifacts (joblib tree ensembles and PyTorch EHEF-Panel checkpoints) are saved in
``<out-dir>/models`` together with a SHA-256 manifest.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import CACHE_DIR, REPO_ROOT  # noqa: E402
from aegis_escape.epifield import (  # noqa: E402
    DATASET_META,
    DATASET_NAMES,
    FEATURE_INDEX,
    FEATURE_NAMES,
    BinaryEscapeEnsemble,
    PanelMetaEnsemble,
    aggregate_profile_predictions,
    evaluate_scores,
    fit_source_calibrated_meta,
    load_ehef_checkpoint,
    load_epifield_datasets,
    make_training_dataset,
    modality_ablation_slices,
    panel_functional,
    predict_ehef_panel,
    predict_source_calibrated_meta,
    prepare_ehef_batch,
    prior_bouquet_score,
    prior_formula_scores,
    rank_fuse,
    rank_gaussian,
    rank_normalize_scores,
    save_ehef_checkpoint,
    train_ehef_panel,
)


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_manifest(models_dir: Path) -> List[Dict[str, Any]]:
    items = []
    for p in sorted(models_dir.glob("*")):
        if p.is_file():
            items.append(
                {
                    "file": p.name,
                    "bytes": int(p.stat().st_size),
                    "sha256": _sha256(p),
                }
            )
    return items


def _fit_single_functional_et(
    X: np.ndarray, P: np.ndarray, mode: str, seed: int = 42
) -> ExtraTreesRegressor:
    target = panel_functional(P, mode)
    return ExtraTreesRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=6,
        max_features=0.7,
        random_state=seed,
        n_jobs=-1,
    ).fit(np.asarray(X, dtype=np.float32), target)


def _neural_scores_for_batch(
    model,
    stats: Dict[str, Any],
    batch: Dict[str, Any],
    head_name: str,
    rows: np.ndarray,
    device: torch.device,
    modes: Sequence[str] = ("rawmean", "rawmax", "rawtopk10", "zmax", "zmean", "ztopk10"),
) -> Dict[str, np.ndarray]:
    """Return scalar head, binary logit, and profile aggregations for selected rows."""
    out = predict_ehef_panel(model, batch, head_name, device)
    rows = np.asarray(rows, dtype=np.int64)
    s = batch["row_to_site"][rows]
    t = batch["row_to_tok"][rows]
    norm = stats["norm"][head_name]
    result: Dict[str, np.ndarray] = {
        "scalar": out["scalar"][s, t].astype(np.float64),
        "logit": out["logit"][s, t].astype(np.float64),
    }
    for mode in modes:
        result[f"profile_{mode}"] = aggregate_profile_predictions(
            out["profile"], batch, rows, mode, norm["mu"], norm["sd"]
        ).astype(np.float64)
    return result


def _mean_rank_streams(streams: Sequence[np.ndarray]) -> np.ndarray:
    return rank_fuse([(1.0 / max(len(streams), 1), s) for s in streams])


def main() -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description="Train and benchmark EPIFIELD models.")
    ap.add_argument("--out-dir", default=str(CACHE_DIR / "epifield"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=400)
    ap.add_argument("--neural-ablations", action="store_true", help="train no-set/no-graph EHEF ablations")
    ap.add_argument("--skip-cross-neural", action="store_true")
    ap.add_argument("--skip-all4-neural", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"[EPIFIELD] out_dir={out_dir} device={device} seed={args.seed} epochs={args.epochs}", flush=True)

    # ------------------------------------------------------------------
    # [1] Data + zero-shot baselines
    # ------------------------------------------------------------------
    ds = load_epifield_datasets(verbose=True)
    dms = ds["dms"]
    gisaid = ds["gisaid"]
    names = DATASET_NAMES
    preds: Dict[str, np.ndarray] = {}
    idx_eve = FEATURE_INDEX["evo:evescape"]

    print("\n[1/6] computing zero-shot baselines ...", flush=True)
    baselines: Dict[str, Any] = {"dms": {}, "omicron": {}, "post_cutoff": {}}
    for name in names:
        X = dms[name]["X"]
        y = dms[name]["y"]
        forms = prior_formula_scores(X)
        bouq = prior_bouquet_score(X)
        baselines["dms"][name] = {
            "evescape": evaluate_scores(y, X[:, idx_eve]),
            "prior_bouquet_8": evaluate_scores(y, bouq),
            "prior_formulas": {k: evaluate_scores(y, v) for k, v in forms.items()},
        }

    ho = gisaid["omicron_holdout_mask"]
    post = gisaid["post_cutoff_mask"]
    y_omi = gisaid["y_omicron"]
    y_post = gisaid["y_post_all"][post]
    X_g = gisaid["X"]
    X_ho = X_g[ho]
    X_post = X_g[post]
    bouq_ho = prior_bouquet_score(X_ho)
    bouq_post = prior_bouquet_score(X_post)
    baselines["omicron"] = {
        "evescape": evaluate_scores(y_omi, X_ho[:, idx_eve]),
        "prior_bouquet_8": evaluate_scores(y_omi, bouq_ho),
    }
    baselines["post_cutoff"] = {
        "evescape": evaluate_scores(y_post, X_post[:, idx_eve]),
        "prior_bouquet_8": evaluate_scores(y_post, bouq_post),
    }
    print(f"  EVEscape Omicron: {baselines['omicron']['evescape']}", flush=True)
    print(f"  EVEscape post-cutoff: {baselines['post_cutoff']['evescape']}", flush=True)

    # ------------------------------------------------------------------
    # [2] Cross-assay RBD transfer: Bloom <-> Xie
    # ------------------------------------------------------------------
    print("\n[2/6] cross-assay RBD transfer (Bloom <-> Xie) ...", flush=True)
    cross: Dict[str, Any] = {}
    cross_sources = [("bloom", "xie"), ("xie", "bloom")]

    for tr, te in cross_sources:
        t0 = time.time()
        key = f"{tr}->{te}"
        Xtr, Xte = dms[tr]["X"], dms[te]["X"]
        Ptr = dms[tr]["panel"]
        ytr, yte = dms[tr]["y"], dms[te]["y"]

        panel_model = PanelMetaEnsemble(
            n_estimators=args.n_estimators, seed=args.seed, n_jobs=-1
        ).fit(Xtr, Ptr)
        panel_path = models_dir / f"panel_meta_{tr}_to_{te}.joblib"
        panel_model.save(panel_path)
        p_panel = panel_model.predict(Xte)
        panel_comps = panel_model.predict_components(Xte)
        comp_metrics = {k: evaluate_scores(yte, v) for k, v in panel_comps.items()}
        logmax_vals = [v for k, v in panel_comps.items() if k.startswith(("et_logmax", "rf_logmax"))]
        p_logmax_only = _mean_rank_streams(logmax_vals)

        binary_model = BinaryEscapeEnsemble(
            n_estimators=350, seed=args.seed, n_jobs=-1
        ).fit(Xtr, ytr)
        binary_path = models_dir / f"binary_{tr}_to_{te}.joblib"
        binary_model.save(binary_path)
        p_bin = binary_model.predict(Xte)
        p_eve = Xte[:, idx_eve]
        p_bouq = prior_bouquet_score(Xte)
        p_fusion_eve = rank_fuse([(0.8, p_panel), (0.2, p_eve)])

        # functional ablation (single ET model per functional, same source)
        func_metrics: Dict[str, Any] = {}
        for mode in ("logmax", "logmean", "logq95", "rawmax"):
            m = _fit_single_functional_et(Xtr, Ptr, mode, seed=args.seed)
            func_metrics[mode] = evaluate_scores(yte, m.predict(Xte))

        # feature-modality ablation (single ET on logmax target)
        feat_subset_metrics: Dict[str, Any] = {}
        for sub_name, cols in modality_ablation_slices():
            m = ExtraTreesRegressor(
                n_estimators=400,
                max_depth=10,
                min_samples_leaf=8,
                max_features=0.7,
                random_state=args.seed,
                n_jobs=-1,
            ).fit(Xtr[:, cols], panel_functional(Ptr, "logmax"))
            feat_subset_metrics[sub_name] = evaluate_scores(yte, m.predict(Xte[:, cols]))

        preds[f"cross__{tr}_to_{te}__panel"] = p_panel
        preds[f"cross__{tr}_to_{te}__binary"] = p_bin
        preds[f"cross__{tr}_to_{te}__eve"] = p_eve
        preds[f"cross__{tr}_to_{te}__bouquet"] = p_bouq
        preds[f"cross__{tr}_to_{te}__fusion_panel_eve"] = p_fusion_eve

        # EHEF-Panel neural source-only model
        neural_info: Dict[str, Any] = {}
        neural_path = models_dir / f"ehef_panel_{tr}_to_{te}.pt"
        if not args.skip_cross_neural:
            ds_tr = make_training_dataset(
                tr, dms[tr]["df"], dms[tr]["X_rank"], Ptr, ytr, device
            )
            print(f"  training EHEF-Panel {key} ({args.epochs} epochs) ...", flush=True)
            model, stats = train_ehef_panel(
                [ds_tr],
                device,
                epochs=args.epochs,
                seed=args.seed,
                verbose=True,
            )
            save_ehef_checkpoint(
                neural_path,
                model,
                stats,
                extra={
                    "source": tr,
                    "target": te,
                    "leakage_note": "fit only on source assay panel/labels; target labels evaluation only",
                },
            )
            # Evaluate zero-shot on target assay rows (same RBD mutation library).  Source
            # head name is used; features are rank-Gaussian normalized (label-free).
            batch_te = prepare_ehef_batch(
                DATASET_META[te]["pathogen"], dms[te]["df"], dms[te]["X_rank"]
            )
            rows = np.arange(len(yte))
            scores = _neural_scores_for_batch(model, stats, batch_te, tr, rows, device)
            neural_info = {
                "checkpoint": neural_path.name,
                "train_stats": {k: v for k, v in stats.items() if k != "norm"},
                **{f"profile_{m}": evaluate_scores(yte, scores[f"profile_{m}"])
                   for m in ("rawmean", "rawmax", "rawtopk10", "zmax", "zmean", "ztopk10")},
                "scalar": evaluate_scores(yte, scores["scalar"]),
                "binary": evaluate_scores(yte, scores["logit"]),
                "head_fusion_scalar_profile_rawmean": evaluate_scores(
                    yte, rank_fuse([(0.5, scores["scalar"]), (0.5, scores["profile_rawmean"])])
                ),
            }
            for k, v in scores.items():
                preds[f"cross__{tr}_to_{te}__neural__{k}"] = v
            del model, ds_tr
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if args.neural_ablations and tr == "bloom":
                arch_ab: Dict[str, Any] = {}
                for ab_name, use_set, use_graph in [
                    ("no_set_attention", False, True),
                    ("no_contact_graph", True, False),
                ]:
                    print(f"  training EHEF-Panel ablation {ab_name} ({key}) ...", flush=True)
                    ds_ab = make_training_dataset(
                        tr, dms[tr]["df"], dms[tr]["X_rank"], Ptr, ytr, device
                    )
                    m_ab, st_ab = train_ehef_panel(
                        [ds_ab],
                        device,
                        epochs=args.epochs,
                        seed=args.seed,
                        use_set=use_set,
                        use_graph=use_graph,
                        verbose=True,
                    )
                    ab_path = models_dir / f"ehef_panel_{ab_name}_{tr}_to_{te}.pt"
                    save_ehef_checkpoint(
                        ab_path,
                        m_ab,
                        st_ab,
                        extra={"source": tr, "target": te, "ablation": ab_name},
                    )
                    sc_ab = _neural_scores_for_batch(m_ab, st_ab, batch_te, tr, rows, device)
                    arch_ab[ab_name] = {
                        "checkpoint": ab_path.name,
                        "profile_rawmean": evaluate_scores(yte, sc_ab["profile_rawmean"]),
                        "scalar": evaluate_scores(yte, sc_ab["scalar"]),
                        "binary": evaluate_scores(yte, sc_ab["logit"]),
                    }
                    del m_ab, ds_ab
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                neural_info["architecture_ablations"] = arch_ab

        cross[key] = {
            "target": te,
            "n": int(len(yte)),
            "n_pos": int(yte.sum()),
            "epifield_panel_meta": evaluate_scores(yte, p_panel),
            "panel_meta_logmax_only": evaluate_scores(yte, p_logmax_only),
            "panel_meta_components": comp_metrics,
            "binary_supervised": evaluate_scores(yte, p_bin),
            "evescape_baseline": evaluate_scores(yte, p_eve),
            "prior_bouquet_8": evaluate_scores(yte, p_bouq),
            "rank_fusion_panel_0.8_eve_0.2": evaluate_scores(yte, p_fusion_eve),
            "ehef_panel_neural": neural_info,
            "ablation_functional": func_metrics,
            "ablation_feature_modalities": feat_subset_metrics,
            "artifacts": {
                "panel": panel_path.name,
                "binary": binary_path.name,
                "neural": neural_path.name if neural_path.exists() else None,
            },
            "elapsed_sec": round(time.time() - t0, 2),
        }
        print(
            f"  {key}: panel={cross[key]['epifield_panel_meta']} "
            f"binary={cross[key]['binary_supervised']} eve={cross[key]['evescape_baseline']} "
            f"({round(time.time()-t0,1)}s)",
            flush=True,
        )
        if neural_info:
            print(
                f"    EHEF-Panel neural profile_rawmean={neural_info['profile_rawmean']} "
                f"scalar={neural_info['scalar']} binary={neural_info['binary']}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # [3] Full-source models for temporal holdouts and LOVO
    # ------------------------------------------------------------------
    print("\n[3/6] fitting full-source panel-meta models and all-DMS binary model ...", flush=True)
    t0 = time.time()
    panel_models: Dict[str, PanelMetaEnsemble] = {}
    for name in names:
        m = PanelMetaEnsemble(
            n_estimators=args.n_estimators, seed=args.seed, n_jobs=-1
        ).fit(dms[name]["X"], dms[name]["panel"])
        m.save(models_dir / f"panel_meta_{name}.joblib")
        panel_models[name] = m
    print(f"  fitted {len(panel_models)} full panel-meta ensembles in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    X_all_src = np.vstack([dms[n]["X"] for n in names])
    y_all_src = np.concatenate([dms[n]["y"] for n in names])
    binary_all = BinaryEscapeEnsemble(
        n_estimators=350, seed=args.seed, n_jobs=-1
    ).fit(X_all_src, y_all_src)
    binary_all.save(models_dir / "binary_all_dms.joblib")
    print(f"  fitted all-DMS binary ensemble in {time.time()-t0:.1f}s", flush=True)

    # Feature-modality ablation for Omicron panel-meta using bloom/xie source models.
    print("  running panel feature-modality ablation on Omicron ...", flush=True)
    panel_modality_ab: Dict[str, Any] = {}
    for sub_name, cols in modality_ablation_slices():
        streams = []
        for src_name in ("bloom", "xie"):
            m = ExtraTreesRegressor(
                n_estimators=400,
                max_depth=10,
                min_samples_leaf=8,
                max_features=0.7,
                random_state=args.seed,
                n_jobs=-1,
            ).fit(dms[src_name]["X"][:, cols], panel_functional(dms[src_name]["panel"], "logmax"))
            streams.append(m.predict(X_ho[:, cols]))
        panel_modality_ab[sub_name] = evaluate_scores(y_omi, _mean_rank_streams(streams))

    # Panel functional ablation on Omicron, averaging independent bloom/xie source fits.
    print("  running panel functional ablation on Omicron ...", flush=True)
    panel_functional_ab: Dict[str, Any] = {}
    for mode in ("logmax", "logmean", "logq95", "rawmax"):
        streams = []
        for src_name in ("bloom", "xie"):
            m = _fit_single_functional_et(
                dms[src_name]["X"], dms[src_name]["panel"], mode, seed=args.seed
            )
            streams.append(m.predict(X_ho))
        panel_functional_ab[mode] = evaluate_scores(y_omi, _mean_rank_streams(streams))

    # ------------------------------------------------------------------
    # [4] Temporal holdouts: Omicron VOC holdout + post-cutoff variants
    # ------------------------------------------------------------------
    print("\n[4/6] temporal holdouts (Omicron VOC + post-2021-11 high-frequency) ...", flush=True)
    temporal: Dict[str, Any] = {}

    # Streams computed separately on each protocol's target rows for label-free calibration.
    def build_target_streams(X_target: np.ndarray) -> Dict[str, Any]:
        panel_by_ds = {
            n: rank_normalize_scores(panel_models[n].predict(X_target)) for n in names
        }
        panel_rbd = _mean_rank_streams([panel_by_ds["bloom"], panel_by_ds["xie"]])
        panel_nonrbd = _mean_rank_streams([panel_by_ds["flu"], panel_by_ds["hiv"]])
        panel_all = _mean_rank_streams([panel_by_ds[n] for n in names])
        p_bin = binary_all.predict(X_target)
        p_eve = X_target[:, idx_eve]
        p_bouq = prior_bouquet_score(X_target)
        streams = {
            "panel_bloom": panel_by_ds["bloom"],
            "panel_xie": panel_by_ds["xie"],
            "panel_flu": panel_by_ds["flu"],
            "panel_hiv": panel_by_ds["hiv"],
            "panel_rbd": panel_rbd,
            "panel_nonrbd": panel_nonrbd,
            "panel_all": panel_all,
            "binary_all_dms": p_bin,
            "evescape": p_eve,
            "prior_bouquet_8": p_bouq,
            "epifield_fusion_bin0.5_panel_rbd0.5": rank_fuse(
                [(0.5, p_bin), (0.5, panel_rbd)]
            ),
            "fusion_bin0.6_panel_rbd0.4": rank_fuse([(0.6, p_bin), (0.4, panel_rbd)]),
            "fusion_bin0.4_panel_rbd0.6": rank_fuse([(0.4, p_bin), (0.6, panel_rbd)]),
            "fusion_panel_rbd0.8_eve0.2": rank_fuse([(0.8, panel_rbd), (0.2, p_eve)]),
            "fusion_bin0.4_panel_rbd0.4_eve0.2": rank_fuse(
                [(0.4, p_bin), (0.4, panel_rbd), (0.2, p_eve)]
            ),
        }
        return {"streams": streams, "panel_by_ds": panel_by_ds}

    omi_streams_bundle = build_target_streams(X_ho)
    post_streams_bundle = build_target_streams(X_post)
    for k, v in omi_streams_bundle["streams"].items():
        preds[f"omicron__{k}"] = v
    for k, v in post_streams_bundle["streams"].items():
        preds[f"post__{k}"] = v

    omi_stream_metrics = {
        k: evaluate_scores(y_omi, v) for k, v in omi_streams_bundle["streams"].items()
    }
    post_stream_metrics = {
        k: evaluate_scores(y_post, v) for k, v in post_streams_bundle["streams"].items()
    }

    # EHEF-Panel all-4 multi-task neural model
    neural_all_info: Dict[str, Any] = {}
    if not args.skip_all4_neural:
        print("  training EHEF-Panel all-DMS multi-task model ...", flush=True)
        train_sets = [
            make_training_dataset(
                n, dms[n]["df"], dms[n]["X_rank"], dms[n]["panel"], dms[n]["y"], device
            )
            for n in names
        ]
        neural_all, neural_all_stats = train_ehef_panel(
            train_sets, device, epochs=args.epochs, seed=args.seed, verbose=True
        )
        neural_all_path = models_dir / "ehef_panel_all4.pt"
        save_ehef_checkpoint(
            neural_all_path,
            neural_all,
            neural_all_stats,
            extra={
                "datasets": names,
                "leakage_note": "fit on DMS panels/labels only; GISAID labels evaluation only",
            },
        )
        # Build full-spike evaluation batch once, using rank-Gaussian features over the full
        # spike table (label-free).
        full_df = ds["full"]["df"]
        batch_full = prepare_ehef_batch(
            "sars2_spike", full_df, gisaid["X_full_rank"]
        )
        g_rows = gisaid["g_rows"]
        rows_ho = g_rows[ho]
        rows_post = g_rows[post]

        def neural_target_scores(rows: np.ndarray) -> Dict[str, Any]:
            per_head: Dict[str, Dict[str, np.ndarray]] = {}
            for n in names:
                per_head[n] = _neural_scores_for_batch(
                    neural_all, neural_all_stats, batch_full, n, rows, device
                )
            out: Dict[str, np.ndarray] = {}
            for mode in ("rawmean", "rawmax", "rawtopk10", "zmax", "zmean", "ztopk10"):
                out[f"profile_{mode}_rbd"] = _mean_rank_streams(
                    [per_head[n][f"profile_{mode}"] for n in ("bloom", "xie")]
                )
                out[f"profile_{mode}_all4"] = _mean_rank_streams(
                    [per_head[n][f"profile_{mode}"] for n in names]
                )
            out["scalar_rbd"] = _mean_rank_streams([per_head[n]["scalar"] for n in ("bloom", "xie")])
            out["scalar_all4"] = _mean_rank_streams([per_head[n]["scalar"] for n in names])
            out["binary_rbd"] = _mean_rank_streams([per_head[n]["logit"] for n in ("bloom", "xie")])
            out["binary_all4"] = _mean_rank_streams([per_head[n]["logit"] for n in names])
            out["head_fusion_rbd"] = rank_fuse(
                [(0.5, out["scalar_rbd"]), (0.5, out["profile_rawmean_rbd"])]
            )
            out["head_fusion_all4"] = rank_fuse(
                [(0.5, out["scalar_all4"]), (0.5, out["profile_rawmean_all4"])]
            )
            return out

        print("  scoring EHEF-Panel all-DMS model on temporal holdouts ...", flush=True)
        neural_omi = neural_target_scores(rows_ho)
        neural_post = neural_target_scores(rows_post)
        neural_all_info = {
            "checkpoint": neural_all_path.name,
            "train_stats": {k: v for k, v in neural_all_stats.items() if k != "norm"},
            "omicron": {k: evaluate_scores(y_omi, v) for k, v in neural_omi.items()},
            "post_cutoff": {k: evaluate_scores(y_post, v) for k, v in neural_post.items()},
            "architecture": {
                "d_in": neural_all.d_in,
                "d": neural_all.d,
                "heads": neural_all.heads,
                "n_set": neural_all.n_set,
                "n_graph": neural_all.n_graph,
                "profile_dims": neural_all.profile_dims,
                "trainable_params": int(sum(p.numel() for p in neural_all.parameters())),
            },
        }
        for k, v in neural_omi.items():
            preds[f"omicron__neural__{k}"] = v
        for k, v in neural_post.items():
            preds[f"post__neural__{k}"] = v
        del neural_all, train_sets, batch_full
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Source-calibrated LODO rank-fusion meta-learner (ablation / optional calibration).
    print("  fitting source-calibrated LODO rank meta-learner ...", flush=True)
    lodo_blocks: List[np.ndarray] = []
    lodo_y: List[np.ndarray] = []
    lodo_records: Dict[str, Any] = {}
    lodo_stream_names = ["rbd_panel", "nonrbd_panel", "binary", "evescape"]
    for held in names:
        src = [s for s in names if s != held]
        b_m = BinaryEscapeEnsemble(
            n_estimators=350, seed=args.seed, n_jobs=-1
        ).fit(np.vstack([dms[s]["X"] for s in src]), np.concatenate([dms[s]["y"] for s in src]))
        pbin = b_m.predict(dms[held]["X"])
        rbd_src = [s for s in src if DATASET_META[s]["virus"] == "sars2"]
        non_src = [s for s in src if DATASET_META[s]["virus"] != "sars2"]
        prbd = (
            _mean_rank_streams([panel_models[s].predict(dms[held]["X"]) for s in rbd_src])
            if rbd_src
            else _mean_rank_streams([panel_models[s].predict(dms[held]["X"]) for s in non_src])
        )
        pnon = (
            _mean_rank_streams([panel_models[s].predict(dms[held]["X"]) for s in non_src])
            if non_src
            else prbd
        )
        peve = dms[held]["X"][:, idx_eve]
        block = np.column_stack(
            [
                rank_normalize_scores(prbd),
                rank_normalize_scores(pnon),
                rank_normalize_scores(pbin),
                rank_normalize_scores(peve),
            ]
        )
        lodo_blocks.append(block)
        lodo_y.append(dms[held]["y"])
        lodo_records[held] = {
            "sources": src,
            "pre_meta_streams": {
                "rbd_panel": evaluate_scores(dms[held]["y"], block[:, 0]),
                "nonrbd_panel": evaluate_scores(dms[held]["y"], block[:, 1]),
                "binary": evaluate_scores(dms[held]["y"], block[:, 2]),
                "evescape": evaluate_scores(dms[held]["y"], block[:, 3]),
            },
        }
    meta_model, meta_fit_info = fit_source_calibrated_meta(
        lodo_blocks, lodo_y, C=1.0, seed=args.seed
    )
    F_oof = np.vstack(lodo_blocks)
    y_oof = np.concatenate(lodo_y)
    p_oof_meta = predict_source_calibrated_meta(meta_model, F_oof)
    lodo_meta_report = {
        "fit": meta_fit_info,
        "stream_order": lodo_stream_names,
        "coefficients": {k: float(v) for k, v in zip(lodo_stream_names, meta_model.coef_[0])},
        "intercept": float(meta_model.intercept_[0]),
        "per_heldout_source": lodo_records,
        "pooled_oof": {
            "meta": evaluate_scores(y_oof, p_oof_meta),
            **{
                k: evaluate_scores(y_oof, F_oof[:, i])
                for i, k in enumerate(lodo_stream_names)
            },
        },
    }
    joblib.dump(
        {"class": "source_calibrated_meta", "model": meta_model, "stream_order": lodo_stream_names},
        models_dir / "source_calibrated_meta_lodo.joblib",
        compress=3,
    )

    def apply_meta_to_target(bundle: Dict[str, Any]) -> np.ndarray:
        st = bundle["streams"]
        F = np.column_stack(
            [
                rank_normalize_scores(st["panel_rbd"]),
                rank_normalize_scores(st["panel_nonrbd"]),
                rank_normalize_scores(st["binary_all_dms"]),
                rank_normalize_scores(st["evescape"]),
            ]
        )
        return predict_source_calibrated_meta(meta_model, F)

    p_omi_meta_lodo = apply_meta_to_target(omi_streams_bundle)
    p_post_meta_lodo = apply_meta_to_target(post_streams_bundle)
    preds["omicron__source_calibrated_meta_lodo"] = p_omi_meta_lodo
    preds["post__source_calibrated_meta_lodo"] = p_post_meta_lodo
    lodo_meta_report["omicron_target"] = evaluate_scores(y_omi, p_omi_meta_lodo)
    lodo_meta_report["post_cutoff_target"] = evaluate_scores(y_post, p_post_meta_lodo)

    temporal["omicron_pre_cutoff_holdout"] = {
        "n": int(len(y_omi)),
        "n_pos": int(y_omi.sum()),
        "streams": omi_stream_metrics,
        "epifield_fusion": omi_stream_metrics["epifield_fusion_bin0.5_panel_rbd0.5"],
        "source_calibrated_lodo_meta": lodo_meta_report["omicron_target"],
        "ehef_panel_neural": neural_all_info.get("omicron", {}),
        "ablation_panel_feature_modalities": panel_modality_ab,
        "ablation_panel_functional": panel_functional_ab,
    }
    temporal["post_2021_11_high_freq_holdout"] = {
        "n": int(len(y_post)),
        "n_pos": int(y_post.sum()),
        "streams": post_stream_metrics,
        "epifield_fusion": post_stream_metrics["epifield_fusion_bin0.5_panel_rbd0.5"],
        "source_calibrated_lodo_meta": lodo_meta_report["post_cutoff_target"],
        "ehef_panel_neural": neural_all_info.get("post_cutoff", {}),
    }
    temporal["source_calibrated_lodo_meta"] = lodo_meta_report
    temporal["ehef_panel_all4"] = neural_all_info

    print(
        f"  Omicron EPIFIELD-Fusion={temporal['omicron_pre_cutoff_holdout']['epifield_fusion']} "
        f"LODO-meta={lodo_meta_report['omicron_target']}",
        flush=True,
    )
    print(
        f"  Post-cutoff EPIFIELD-Fusion={temporal['post_2021_11_high_freq_holdout']['epifield_fusion']} "
        f"LODO-meta={lodo_meta_report['post_cutoff_target']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [5] LOVO cross-virus generalization
    # ------------------------------------------------------------------
    print("\n[5/6] LOVO cross-virus generalization ...", flush=True)
    lovo: Dict[str, Any] = {}
    lovo_matched_prior: Dict[str, Any] = {}

    def run_lovo_target(te: str, src: List[str], tag: str) -> Dict[str, Any]:
        t0 = time.time()
        Xte, yte = dms[te]["X"], dms[te]["y"]
        P_src = _mean_rank_streams([panel_models[s].predict(Xte) for s in src])
        Xsrc = np.vstack([dms[s]["X"] for s in src])
        ysrc = np.concatenate([dms[s]["y"] for s in src])
        b_model = BinaryEscapeEnsemble(
            n_estimators=350, seed=args.seed, n_jobs=-1
        ).fit(Xsrc, ysrc)
        B_src = b_model.predict(Xte)
        Q_src = prior_bouquet_score(Xte)
        EVE = Xte[:, idx_eve]
        fusion_main = rank_fuse([(0.2, P_src), (0.2, B_src), (0.6, Q_src)])
        # Additional pre-specified fixed fusion variants for transparency (not tuned per target).
        variants = {
            "panel_only": P_src,
            "binary_only": B_src,
            "prior_bouquet_only": Q_src,
            "evescape_only": EVE,
            "fusion_panel0.2_bin0.2_prior0.6": fusion_main,
            "fusion_equal_thirds": rank_fuse(
                [(1.0 / 3, P_src), (1.0 / 3, B_src), (1.0 / 3, Q_src)]
            ),
            "fusion_panel0.3_bin0.3_prior0.4": rank_fuse(
                [(0.3, P_src), (0.3, B_src), (0.4, Q_src)]
            ),
        }
        if tag == "lovo4":
            b_model.save(models_dir / f"lovo_{te}_binary.joblib")
            preds[f"lovo4__{te}__fusion"] = fusion_main
            preds[f"lovo4__{te}__panel"] = P_src
            preds[f"lovo4__{te}__binary"] = B_src
            preds[f"lovo4__{te}__prior_bouquet"] = Q_src
        elif tag == "lovo3":
            preds[f"lovo3__{te}__fusion"] = fusion_main
        return {
            "target": te,
            "sources": src,
            "n": int(len(yte)),
            "n_pos": int(yte.sum()),
            "streams": {k: evaluate_scores(yte, v) for k, v in variants.items()},
            "epifield_fusion": evaluate_scores(yte, fusion_main),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    for te in names:
        if te in ("bloom", "xie"):
            src = ["flu", "hiv"]
        else:
            src = [s for s in names if s != te]
        lovo[te] = run_lovo_target(te, src, "lovo4")
        print(
            f"  LOVO4 target={te:5s} src={src} "
            f"fusion={lovo[te]['epifield_fusion']} "
            f"EVE={lovo[te]['streams']['evescape_only']}",
            flush=True,
        )

    # Matched leave-one-virus-out protocol mirroring the three prior Aegis LOVO targets
    # (SARS-CoV-2 Bloom RBD, influenza H1, HIV Env) with only one SARS-CoV-2 assay source.
    matched_sources = {
        "bloom": ["flu", "hiv"],
        "flu": ["bloom", "hiv"],
        "hiv": ["bloom", "flu"],
    }
    for te, src in matched_sources.items():
        lovo_matched_prior[te] = run_lovo_target(te, src, "lovo3")
        print(
            f"  LOVO3-matched target={te:5s} src={src} "
            f"fusion={lovo_matched_prior[te]['epifield_fusion']} "
            f"EVE={lovo_matched_prior[te]['streams']['evescape_only']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # [6] Save artifacts / predictions / report
    # ------------------------------------------------------------------
    print("\n[6/6] saving artifacts and benchmark report ...", flush=True)
    np.savez_compressed(out_dir / "epifield_predictions.npz", **preds)
    prior_ref_path = CACHE_DIR / "aegis_thermograph_benchmark.json"
    prior_refs: Dict[str, Any] = {}
    if prior_ref_path.exists():
        try:
            prior = json.loads(prior_ref_path.read_text(encoding="utf-8"))
            prior_refs = {
                "source_file": "platform/cache/aegis_thermograph_benchmark.json",
                "note": (
                    "Prior AegisEscape-ThermoGraph v2 reference numbers. On Omicron/post-cutoff "
                    "the prior model was trained on GISAID pre-cutoff labels and is not directly "
                    "comparable to label-free-from-GISAID EPIFIELD; cited only as context."
                ),
                "temporal_holdout_omicron": prior.get("temporal_holdout_omicron"),
                "temporal_holdout_post_2021_11": prior.get("temporal_holdout_post_2021_11"),
                "lovo_cross_virus_benchmarks": prior.get("lovo_cross_virus_benchmarks"),
                "dms_zeroshot_benchmarks": prior.get("dms_zeroshot_benchmarks"),
            }
        except Exception as exc:  # pragma: no cover
            prior_refs = {"error": str(exc)}

    model_manifest = _artifact_manifest(models_dir)
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t_start, 2),
        "framework": "EPIFIELD: Panel-Meta Supervision + EHEF-Panel + Rank-Calibrated Fusion",
        "config": {
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "n_estimators_panel": int(args.n_estimators),
            "device": str(device),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "protocol": {
            "leakage_contract": (
                "Target-assay panel columns are never used as input or training target for that "
                "assay. Cross-assay models fit only on source assay panels/labels; target labels "
                "are used only by the evaluator. Omicron/post-cutoff models fit only on DMS "
                "panels/labels; GISAID labels are evaluation-only. Feature rank-Gaussian "
                "normalization is unsupervised (feature marginals only)."
            ),
            "temporal_masks": {
                "omicron": (
                    "Rows not in any pre-VOC lineage (B.1.1.7/B.1.351/B.1.617.2/P.1); "
                    "label = any Omicron lineage (BA.1/BA.2/BA.4/BA.2.12.1/BA.2.75)."
                ),
                "post_cutoff": (
                    "Rows with missing first_seen OR first_seen >= 2021-11; positive = known "
                    "first_seen >= 2021-11 AND counts >= 100 (891 positives)."
                ),
                "lovo4": (
                    "Leave-one-virus-out: for held-out SARS-CoV-2 RBD assays (bloom or xie), "
                    "sources are flu+hiv; for held-out flu, sources are bloom+xie+hiv; for "
                    "held-out hiv, sources are bloom+xie+flu."
                ),
                "lovo3_matched_prior": (
                    "Three-virus protocol matching prior Aegis: target bloom <- flu+hiv; "
                    "target flu <- bloom+hiv; target hiv <- bloom+flu."
                ),
            },
            "fusion_rules": {
                "cross_assay_primary": "EPIFIELD-PanelMeta ensemble (logmax tail + logmean breadth); no target labels/panel",
                "temporal_primary": "rank_fuse(0.5 binary_all_DMS + 0.5 panel_rbd_meta_ensemble)",
                "lovo_primary": "rank_fuse(0.2 panel_meta_sources + 0.2 binary_sources + 0.6 prior_bouquet_8)",
                "source_calibrated_meta_ablation": "balanced L2 logistic on LODO source OOF stream ranks (rbd_panel, nonrbd_panel, binary, evescape)",
            },
        },
        "data_manifest": ds["manifest"],
        "baselines": baselines,
        "cross_assay": cross,
        "temporal_holdout": temporal,
        "lovo": {
            "lovo4": lovo,
            "lovo3_matched_prior": lovo_matched_prior,
        },
        "artifacts": {
            "models_dir": str(models_dir),
            "predictions": "epifield_predictions.npz",
            "model_manifest": model_manifest,
            "source_calibrated_meta": "source_calibrated_meta_lodo.joblib",
        },
        "prior_aegis_references": prior_refs,
        "caveats": [
            "ESM2, ProteinMPNN, SolubleMPNN, ThermoMPNN and EVE scores are precomputed foundation-model inputs; EPIFIELD trains panel-meta tree ensembles and EHEF-Panel weights on top of them.",
            "The Bloom and Xie RBD DMS tables share the same 3,819-mutation RBD library; cross-assay evaluation transfers across antibody assays/panels, not across mutation libraries.",
            "Cross-assay neural inference uses label-free rank-Gaussian feature normalization within each dataset; the target labels are never used.",
            "EHEF-Panel standalone neural streams are weaker than panel-meta tree ensembles on the temporal holdout and are not included in the primary temporal fusion; this is reported transparently.",
            "The source-calibrated LODO meta-learner is an ablation and is not the primary fusion: it trails the fixed rank fusion on the Omicron holdout while slightly exceeding it on the post-cutoff holdout, so the pre-specified fixed fusion is kept as primary and both are reported.",
            "LOVO fusion improves over prior Aegis LOVO on several targets but does not beat the zero-shot EVEscape baseline on every virus-target metric; cross-virus transfer remains a limitation.",
            "The Omicron VOC holdout has only 42 positives and the HIV assay has 76 positives; AUPRC and tail differences should be read together with the paired bootstrap intervals reported in docs/reports/06_epifield_paper.md.",
            "Rank-Gaussian feature calibration and rank fusion normalize using only feature/score marginals within a batch (label-free, transductive with respect to the unlabeled score batch).",
        ],
    }
    report_path = out_dir / "epifield_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  saved {report_path}", flush=True)
    print(f"  saved {out_dir / 'epifield_predictions.npz'}", flush=True)
    print(f"  saved {len(model_manifest)} model artifacts in {models_dir}", flush=True)
    print(f"  total elapsed {round(time.time()-t_start,1)}s", flush=True)
    return report


if __name__ == "__main__":
    main()
