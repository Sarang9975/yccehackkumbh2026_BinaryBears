"""AegisEscape-ThermoGraph: Novel Multi-Paradigm Viral Immune Escape Architecture.

Combines TWO unified inference modes:
  Mode A — AegisEscape-ZeroShot (0 target-virus labels):
      Factorized 5-paradigm thermodynamic-structural-evolutionary free-energy field
      combining EVE + ESM2-150M + Multi-Conformation ProteinMPNN + SolubleMPNN
      + ThermoMPNN ddG + 3D 12A Epitope-Patch Gaussian-RBF Field + Glycan/Antigenic Shift.

  Mode B — AegisEscape-ThermoGraph Supervised Meta-Architecture (zero-leakage pre-cutoff / LOVO):
      1. AegisDiscrepancyNet: PyTorch 4-Modality Cross-Modal Attention + Pairwise
         Cross-Paradigm Discrepancy Interaction Block (|t_a - t_b|, t_a * t_b) + Gated Pooling
      2. HistGradientBoostingClassifier (regularized GBDT)
      3. ExtraTreesClassifier (variance-reduced randomized forest)
      4. L2 LogisticRegression (calibrated linear model)
      5. Biophysical Zero-Shot Residual Anchor (prevents overfitting on rare early VOCs)
      6. Mondrian SplitConformalCalibrator (distribution-free finite-sample risk sets)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

from aegis_escape.fusion_net import SplitConformalCalibrator


def _z(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    mu = float(np.nanmean(a)) if np.any(np.isfinite(a)) else 0.0
    sd = float(np.nanstd(a)) if np.any(np.isfinite(a)) else 1.0
    if sd < 1e-8:
        return np.zeros_like(a)
    return np.clip(np.nan_to_num((a - mu) / sd, nan=0.0), -5.0, 5.0)


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return -np.logaddexp(0.0, -x_c)


def compute_zeroshot_thermo_escape(feats: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Mode A: Pure Zero-Shot 5-Paradigm Biophysical Escape Free Energy (ZERO target labels).

    Generalizes EVEscape's 3-factor log-product (fitness, accessibility, dissimilarity) by
    integrating:
      - Multi-scale PLM grammaticality (ESM2-150M)
      - Multi-conformation 3D inverse folding (ProteinMPNN + SolubleMPNN)
      - Transfer-learned folding thermodynamics (ThermoMPNN ddG)
      - 3D 12A Epitope-Patch geometric field (HSE-up, 3D patch ddG tolerance, patch entropy)
      - N-linked glycosylation shielding & biophysical antigenic remodeling
    """
    X_evo = feats["X_evo"]
    X_thm = feats["X_thermo"]
    X_grp = feats["X_graph"]
    X_bio = feats["X_bio"]

    # Named slices matching EVO_COLS, THERMO_COLS, GRAPH_COLS, BIO_COLS
    fitness_eve = X_evo[:, 0]
    evescape_base = X_evo[:, 1]
    esm150_llr = X_evo[:, 4]
    esm150_ent = X_evo[:, 5]

    mpnn_llr = X_thm[:, 0]
    mpnn_ent = X_thm[:, 3]
    sol_llr = X_thm[:, 5]
    sol_ent = X_thm[:, 6]
    sol_van_diff = X_thm[:, 7]
    ddg_mean = X_thm[:, 9]
    ddg_site_tol = X_thm[:, 12]

    acc_wcn = X_grp[:, 0]
    hse_up = X_grp[:, 4]
    bfactor_z = X_grp[:, 10]
    patch_ddg_tol = X_grp[:, 12]
    patch_mpnn_ent = X_grp[:, 13]
    patch_hse_up = X_grp[:, 15]

    dissim = X_bio[:, 0]
    abs_vol = X_bio[:, 2]
    abs_chg = X_bio[:, 4]
    glycan_gain = X_bio[:, 8]

    # 1. Multi-Paradigm Evolutionary + Thermodynamic Fitness Gate
    #    Low ddG (thermodynamically stable) + high EVE + high ESM2-150M + high MPNN/SolMPNN
    fit_composite = (
        0.42 * _z(fitness_eve)
        + 0.18 * _z(esm150_llr)
        + 0.16 * _z(-ddg_mean)
        + 0.14 * _z(mpnn_llr)
        + 0.10 * _z(sol_llr)
    )
    term_fit = _log_sigmoid(fit_composite * 1.15 + 0.5)

    # 2. 3D Multi-Conformation Epitope-Patch Surface Protrusion & Structural Permissiveness
    #    Exposed sidechain (low HSE-up) + high WCN accessibility + thermodynamically tolerant 3D patch
    #    + high inverse-folding entropy + SolubleMPNN surface preference
    acc_composite = (
        0.34 * _z(acc_wcn)
        + 0.20 * _z(-hse_up)
        + 0.14 * _z(-patch_ddg_tol)
        + 0.12 * _z(patch_mpnn_ent)
        + 0.08 * _z(-patch_hse_up)
        + 0.07 * _z(0.5 * _z(sol_ent) + 0.5 * _z(mpnn_ent))
        + 0.05 * _z(bfactor_z)
    )
    term_acc = _log_sigmoid(acc_composite * 1.10 + 0.2)

    # 3. Antigenic Remodeling, Glycan Shielding & Evolutionary Plasticity
    dis_composite = (
        0.55 * _z(dissim)
        + 0.15 * _z(abs_chg)
        + 0.12 * _z(abs_vol)
        + 0.10 * _z(esm150_ent)
        + 0.08 * _z(sol_van_diff)
    )
    term_dis = _log_sigmoid(dis_composite * 1.00) + 0.12 * glycan_gain

    # 4. Thermodynamic Unfolding Penalty (soft gate: ddG > +1.8 kcal/mol sharply penalized)
    unfold_penalty = -0.35 * np.maximum(0.0, ddg_mean - 1.5)

    # Combine Factorized Free Energy with EVEscape baseline log-product anchor
    thermo_free_energy = 1.05 * term_fit + 1.00 * term_acc + 0.65 * term_dis + unfold_penalty
    # Standardized composite Zero-Shot score (completely label-free!)
    zs_score = 0.62 * _z(thermo_free_energy) + 0.38 * _z(evescape_base)

    return {
        "zeroshot_score": zs_score,
        "thermo_free_energy": thermo_free_energy,
        "term_fitness": term_fit,
        "term_accessibility": term_acc,
        "term_antigenic": term_dis,
        "unfold_penalty": unfold_penalty,
    }


class AegisDiscrepancyNet(nn.Module):
    """4-Modality Bidirectional Cross-Modal Discrepancy Attention Network.

    Novel architectural components:
      1. 4 Residual Modality Encoders (Evo-PLM, Multi-Conf Thermo/MPNN, 3D Epitope-Patch Graph, Biophys/Glycan)
      2. Multi-Head Cross-Modal Self-Attention with Pre-LayerNorm Transformer block
      3. Explicit Pairwise Cross-Paradigm Discrepancy Interaction Block:
           computes [|t_a - t_b|, t_a * t_b] across (Evo-Thermo, Thermo-Graph, Graph-Bio)
      4. Sample-Specific Gated Modality Pooling (interpretable per-mutation trust weights)
    """

    def __init__(
        self,
        d_evo: int,
        d_thermo: int,
        d_graph: int,
        d_bio: int,
        d_model: int = 48,
        n_heads: int = 4,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()

        def _enc(d_in: int) -> nn.Module:
            return nn.Sequential(
                nn.Linear(d_in, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )

        self.evo_enc = _enc(d_evo)
        self.thermo_enc = _enc(d_thermo)
        self.graph_enc = _enc(d_graph)
        self.bio_enc = _enc(d_bio)

        # Modality type embeddings (learnable)
        self.mod_embed = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)

        # Bidirectional Cross-Modal Multi-Head Attention
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

        # Explicit Pairwise Cross-Paradigm Discrepancy Interaction Block
        # 3 pairs x 2 ops (|t_a - t_b|, t_a * t_b) = 6 * d_model
        self.discrepancy_proj = nn.Sequential(
            nn.Linear(d_model * 6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Sample-specific uncertainty-gated modality pooling
        self.gate = nn.Linear(d_model, 1)

        # Final fusion head combining gated consensus + cross-paradigm discrepancy + peak contrast
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        x_evo: torch.Tensor,
        x_thm: torch.Tensor,
        x_grp: torch.Tensor,
        x_bio: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t0 = self.evo_enc(x_evo)
        t1 = self.thermo_enc(x_thm)
        t2 = self.graph_enc(x_grp)
        t3 = self.bio_enc(x_bio)

        tokens = torch.stack([t0, t1, t2, t3], dim=1) + self.mod_embed  # (B, 4, D)
        h_n = self.norm1(tokens)
        attn_out, _ = self.cross_attn(h_n, h_n, h_n)
        h = tokens + attn_out
        h = h + self.ffn(self.norm2(h))

        # Sample-specific gated modality pooling
        weights = torch.softmax(self.gate(h).squeeze(-1), dim=-1)  # (B, 4)
        pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)  # (B, D)

        # Explicit Cross-Paradigm Discrepancy Interactions:
        #   (Evo vs Thermo), (Thermo vs 3D-Graph), (3D-Graph vs Biophys)
        h0, h1, h2, h3 = h[:, 0, :], h[:, 1, :], h[:, 2, :], h[:, 3, :]
        disc_raw = torch.cat(
            [
                torch.abs(h0 - h1), h0 * h1,
                torch.abs(h1 - h2), h1 * h2,
                torch.abs(h2 - h3), h2 * h3,
            ],
            dim=-1,
        )
        disc_vec = self.discrepancy_proj(disc_raw)

        # Differential peak signal (max - mean across modalities)
        diff_peak = h.max(dim=1).values - h.mean(dim=1)

        logit = self.head(torch.cat([pooled, disc_vec, diff_peak], dim=-1)).squeeze(-1)
        return logit, weights


def _focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor,
    gamma: float = 1.5,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    focal_factor = (1.0 - pt).clamp(min=1e-4) ** gamma
    return (focal_factor * bce).mean()


def train_discrepancy_net(
    xe_tr: np.ndarray,
    xt_tr: np.ndarray,
    xg_tr: np.ndarray,
    xb_tr: np.ndarray,
    y_tr: np.ndarray,
    xe_te: np.ndarray,
    xt_te: np.ndarray,
    xg_te: np.ndarray,
    xb_te: np.ndarray,
    seed: int = 42,
    epochs: int = 75,
    lr: float = 2.0e-3,
    batch_size: int = 256,
    device_str: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, AegisDiscrepancyNet]:
    """Train AegisDiscrepancyNet strictly on training split; return (probs_te, modality_weights, model)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    te_x = [
        torch.tensor(xe_tr, dtype=torch.float32, device=device),
        torch.tensor(xt_tr, dtype=torch.float32, device=device),
        torch.tensor(xg_tr, dtype=torch.float32, device=device),
        torch.tensor(xb_tr, dtype=torch.float32, device=device),
    ]
    yt = torch.tensor(y_tr, dtype=torch.float32, device=device)

    pos = float(np.sum(y_tr == 1))
    neg = float(np.sum(y_tr == 0))
    pw = torch.tensor([min(30.0, max(1.0, np.sqrt(neg / max(pos, 1.0))))], dtype=torch.float32, device=device)

    model = AegisDiscrepancyNet(
        d_evo=xe_tr.shape[1],
        d_thermo=xt_tr.shape[1],
        d_graph=xg_tr.shape[1],
        d_bio=xb_tr.shape[1],
        d_model=48,
        n_heads=4,
        dropout=0.32,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n = len(y_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            # Mild Gaussian feature noise regularization prevents overfitting on small VOC sets
            lg, _ = model(
                te_x[0][idx] + 0.03 * torch.randn_like(te_x[0][idx]),
                te_x[1][idx] + 0.03 * torch.randn_like(te_x[1][idx]),
                te_x[2][idx] + 0.03 * torch.randn_like(te_x[2][idx]),
                te_x[3][idx] + 0.03 * torch.randn_like(te_x[3][idx]),
            )
            loss = _focal_bce_with_logits(lg, yt[idx], pos_weight=pw, gamma=1.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
        scheduler.step()

    model.eval()
    probs_chunks: List[np.ndarray] = []
    w_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(xe_te), 1024):
            lg, w = model(
                torch.tensor(xe_te[i : i + 1024], dtype=torch.float32, device=device),
                torch.tensor(xt_te[i : i + 1024], dtype=torch.float32, device=device),
                torch.tensor(xg_te[i : i + 1024], dtype=torch.float32, device=device),
                torch.tensor(xb_te[i : i + 1024], dtype=torch.float32, device=device),
            )
            probs_chunks.append(torch.sigmoid(lg).cpu().numpy())
            w_chunks.append(w.cpu().numpy())

    return np.concatenate(probs_chunks), np.vstack(w_chunks).mean(axis=0), model


def fit_predict_thermograph_ensemble(
    feats_tr: Dict[str, np.ndarray],
    y_tr: np.ndarray,
    feats_te: Dict[str, np.ndarray],
    zs_tr: Optional[np.ndarray] = None,
    zs_te: Optional[np.ndarray] = None,
    seeds: Sequence[int] = (42, 77, 123),
    zs_anchor_weight: float = 0.28,
) -> Dict[str, Any]:
    """Fit diverse 4-model AegisEscape-ThermoGraph stack + biophysical Zero-Shot anchor.

    Strictly fits all scalers and models ONLY on training split (zero test leakage).
    """
    sc_e = RobustScaler().fit(feats_tr["X_evo"])
    sc_t = RobustScaler().fit(feats_tr["X_thermo"])
    sc_g = RobustScaler().fit(feats_tr["X_graph"])
    sc_b = RobustScaler().fit(feats_tr["X_bio"])

    xe_tr = np.clip(sc_e.transform(feats_tr["X_evo"]), -6.0, 6.0)
    xt_tr = np.clip(sc_t.transform(feats_tr["X_thermo"]), -6.0, 6.0)
    xg_tr = np.clip(sc_g.transform(feats_tr["X_graph"]), -6.0, 6.0)
    xb_tr = np.clip(sc_b.transform(feats_tr["X_bio"]), -6.0, 6.0)

    xe_te = np.clip(sc_e.transform(feats_te["X_evo"]), -6.0, 6.0)
    xt_te = np.clip(sc_t.transform(feats_te["X_thermo"]), -6.0, 6.0)
    xg_te = np.clip(sc_g.transform(feats_te["X_graph"]), -6.0, 6.0)
    xb_te = np.clip(sc_b.transform(feats_te["X_bio"]), -6.0, 6.0)

    X_tr_all = np.hstack([xe_tr, xt_tr, xg_tr, xb_tr])
    X_te_all = np.hstack([xe_te, xt_te, xg_te, xb_te])

    # 1. Multi-seed PyTorch 4-Modality Cross-Modal Discrepancy Attention Net
    cm_preds: List[np.ndarray] = []
    mod_ws: List[np.ndarray] = []
    for sd in seeds:
        p_cm, mw, _ = train_discrepancy_net(
            xe_tr, xt_tr, xg_tr, xb_tr, y_tr, xe_te, xt_te, xg_te, xb_te, seed=sd
        )
        cm_preds.append(p_cm)
        mod_ws.append(mw)
    p_cm_mean = np.mean(cm_preds, axis=0)
    mean_mod_w = np.mean(mod_ws, axis=0)

    # 2. Regularized HistGradientBoostingClassifier
    hgb = HistGradientBoostingClassifier(
        max_iter=160,
        learning_rate=0.035,
        max_depth=4,
        min_samples_leaf=30,
        l2_regularization=5.0,
        class_weight="balanced",
        random_state=42,
    )
    hgb.fit(X_tr_all, y_tr)
    p_hgb = hgb.predict_proba(X_te_all)[:, 1]

    # 3. Variance-Reduced ExtraTreesClassifier
    et = ExtraTreesClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=12,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    et.fit(X_tr_all, y_tr)
    p_et = et.predict_proba(X_te_all)[:, 1]

    # 4. Calibrated L2 LogisticRegression
    lr = LogisticRegression(C=0.15, class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(X_tr_all, y_tr)
    p_lr = lr.predict_proba(X_te_all)[:, 1]

    def _rz(a: np.ndarray) -> np.ndarray:
        a_c = np.clip(a, 1e-5, 1.0 - 1e-5)
        a_l = np.log(a_c / (1.0 - a_c))
        return (a_l - float(np.mean(a_l))) / (float(np.std(a_l)) + 1e-8)

    sup_logit = (
        0.38 * _rz(p_cm_mean)
        + 0.25 * _rz(p_hgb)
        + 0.20 * _rz(p_et)
        + 0.17 * _rz(p_lr)
    )
    sup_logit = _z(sup_logit)

    if zs_te is not None and zs_anchor_weight > 0.0:
        final_score = (1.0 - zs_anchor_weight) * sup_logit + zs_anchor_weight * _z(zs_te)
    else:
        final_score = sup_logit

    final_prob = 1.0 / (1.0 + np.exp(-np.clip(final_score, -15.0, 15.0)))

    # Mondrian Split Conformal Calibration on training distribution (finite-sample alpha=0.10)
    cal_p_tr = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                0.5 * _rz(hgb.predict_proba(X_tr_all)[:, 1])
                + 0.5 * _rz(lr.predict_proba(X_tr_all)[:, 1]),
                -15.0,
                15.0,
            )
        )
    )
    conformal = SplitConformalCalibrator(alpha=0.10).fit(cal_p_tr, y_tr)
    conf_sets = conformal.predict_sets(final_prob)

    return {
        "discrepancy_net": p_cm_mean,
        "hgbdt": p_hgb,
        "extra_trees": p_et,
        "logistic": p_lr,
        "supervised_score": sup_logit,
        "ensemble_score": final_score,
        "ensemble_prob": final_prob,
        "conformal_tier": conf_sets["tier"],
        "conformal_q_pos": round(conformal.q_pos, 4),
        "conformal_q_neg": round(conformal.q_neg, 4),
        "modality_weights": {
            "evo_plm": round(float(mean_mod_w[0]), 4),
            "thermo_mpnn_mc": round(float(mean_mod_w[1]), 4),
            "epitope_graph_3d": round(float(mean_mod_w[2]), 4),
            "biophys_glycan": round(float(mean_mod_w[3]), 4),
        },
    }
