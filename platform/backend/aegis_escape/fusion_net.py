"""AegisEscape-MCG Fusion Architecture:
  1. AegisCrossModalNet — PyTorch 3-modality Cross-Modal Multi-Head Attention + Gated Fusion Net
  2. SplitConformalCalibrator — Distribution-free finite-sample conformal prediction sets
  3. AegisHybridEnsemble — Diverse multi-model stack (Cross-Modal Net + HGBDT + Logistic Meta)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler


class AegisCrossModalNet(nn.Module):
    """3-Modality Bidirectional Cross-Modal Attention Network (inspired by EvoScape).

    Tokens:
        t0: Evolutionary / Multi-Scale PLM representation (EVE + ESM2-8M + ESM2-150M + Pocket Evo)
        t1: 3D Multi-Conformation Structural representation (ProteinMPNN open/closed/D614G/complex + HSE/WCN/B-factor)
        t2: Biophysical / Glycan / Surface-Chemistry representation (charge/hydro/volume/glycan + dissimilarity)
    """

    def __init__(
        self,
        d_evo: int,
        d_struct: int,
        d_bio: int,
        d_model: int = 48,
        n_heads: int = 4,
        dropout: float = 0.28,
    ) -> None:
        super().__init__()
        self.evo_enc = nn.Sequential(
            nn.Linear(d_evo, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.struct_enc = nn.Sequential(
            nn.Linear(d_struct, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.bio_enc = nn.Sequential(
            nn.Linear(d_bio, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Cross-modal multi-head self-attention across the 3 biological modality tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm_attn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm_ffn = nn.LayerNorm(d_model)

        # Gated modality pooling (learns sample-specific trust in Evo vs 3D-Struct vs Bio)
        self.gate = nn.Sequential(
            nn.Linear(d_model, 1),
        )

        # Top-K differential-inspired residual interaction head
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(
        self, x_evo: torch.Tensor, x_struct: torch.Tensor, x_bio: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_evo = self.evo_enc(x_evo)
        t_str = self.struct_enc(x_struct)
        t_bio = self.bio_enc(x_bio)
        tokens = torch.stack([t_evo, t_str, t_bio], dim=1)  # (B, 3, D)

        attn_out, _ = self.cross_attn(tokens, tokens, tokens)
        h = self.norm_attn(tokens + attn_out)
        h = self.norm_ffn(h + self.ffn(h))

        # Gated soft pooling across modalities
        weights = torch.softmax(self.gate(h).squeeze(-1), dim=-1)  # (B, 3)
        pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)  # (B, D)

        # Differential peak signal: max - mean across modalities (captures strong mismatch signals)
        diff_peak = h.max(dim=1).values - h.mean(dim=1)
        logit = self.head(torch.cat([pooled, diff_peak], dim=-1)).squeeze(-1)
        return logit, weights


def train_cross_modal_net(
    X_evo_tr: np.ndarray,
    X_struct_tr: np.ndarray,
    X_bio_tr: np.ndarray,
    y_tr: np.ndarray,
    X_evo_te: np.ndarray,
    X_struct_te: np.ndarray,
    X_bio_te: np.ndarray,
    seed: int = 42,
    epochs: int = 65,
    lr: float = 2.2e-3,
    batch_size: int = 256,
    device_str: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train AegisCrossModalNet on strictly provided training split; return (probs_te, mean_modality_weights)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    xe_tr = torch.tensor(X_evo_tr, dtype=torch.float32, device=device)
    xs_tr = torch.tensor(X_struct_tr, dtype=torch.float32, device=device)
    xb_tr = torch.tensor(X_bio_tr, dtype=torch.float32, device=device)
    yt_tr = torch.tensor(y_tr, dtype=torch.float32, device=device)

    pos = float(np.sum(y_tr == 1))
    neg = float(np.sum(y_tr == 0))
    # Dampened class weighting prevents extreme overfitting on rare VOC positives
    pos_weight = torch.tensor([min(35.0, max(1.0, np.sqrt(neg / max(pos, 1.0))))], dtype=torch.float32, device=device)

    model = AegisCrossModalNet(
        d_evo=X_evo_tr.shape[1],
        d_struct=X_struct_tr.shape[1],
        d_bio=X_bio_tr.shape[1],
        d_model=48,
        n_heads=4,
        dropout=0.30,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    n = len(y_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            logits, _ = model(xe_tr[idx], xs_tr[idx], xb_tr[idx])
            loss = criterion(logits, yt_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
        scheduler.step()

    model.eval()
    probs_chunks: List[np.ndarray] = []
    w_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X_evo_te), 1024):
            xe = torch.tensor(X_evo_te[i : i + 1024], dtype=torch.float32, device=device)
            xs = torch.tensor(X_struct_te[i : i + 1024], dtype=torch.float32, device=device)
            xb = torch.tensor(X_bio_te[i : i + 1024], dtype=torch.float32, device=device)
            lg, w = model(xe, xs, xb)
            probs_chunks.append(torch.sigmoid(lg).cpu().numpy())
            w_chunks.append(w.cpu().numpy())

    return np.concatenate(probs_chunks), np.vstack(w_chunks).mean(axis=0)


class SplitConformalCalibrator:
    """Distribution-free split conformal prediction wrapper for immune escape risk sets.

    Given calibration probabilities `p_cal` and binary labels `y_cal`, computes the
    finite-sample quantile threshold guaranteeing P(Y in C(X)) >= 1 - alpha on
    exchangeable future observations (class-conditional Mondrian conformal control).
    """

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = float(alpha)
        self.q_pos: float = 0.5
        self.q_neg: float = 0.5

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray) -> "SplitConformalCalibrator":
        p_cal = np.asarray(p_cal, dtype=np.float64)
        y_cal = np.asarray(y_cal, dtype=np.int32)
        pos_scores = 1.0 - p_cal[y_cal == 1]
        neg_scores = p_cal[y_cal == 0]
        if len(pos_scores) > 0:
            lvl_p = min(1.0, np.ceil((len(pos_scores) + 1) * (1.0 - self.alpha)) / len(pos_scores))
            self.q_pos = float(np.quantile(pos_scores, lvl_p))
        if len(neg_scores) > 0:
            lvl_n = min(1.0, np.ceil((len(neg_scores) + 1) * (1.0 - self.alpha)) / len(neg_scores))
            self.q_neg = float(np.quantile(neg_scores, lvl_n))
        return self

    def predict_sets(self, p_test: np.ndarray) -> Dict[str, np.ndarray]:
        p_test = np.asarray(p_test, dtype=np.float64)
        include_pos = (1.0 - p_test) <= self.q_pos
        include_neg = p_test <= self.q_neg
        # Labels: 2=HIGH_CONFIDENCE_ESCAPE ({1}), 1=UNCERTAIN_MONITOR ({0,1}), 0=LOW_RISK ({0})
        tier = np.where(include_pos & ~include_neg, 2, np.where(include_pos & include_neg, 1, 0))
        return {
            "include_pos": include_pos,
            "include_neg": include_neg,
            "tier": tier,
        }


def fit_predict_aegis_ensemble(
    X_evo_tr: np.ndarray,
    X_struct_tr: np.ndarray,
    X_bio_tr: np.ndarray,
    y_tr: np.ndarray,
    X_evo_te: np.ndarray,
    X_struct_te: np.ndarray,
    X_bio_te: np.ndarray,
    seeds: Sequence[int] = (42, 77, 123),
) -> Dict[str, object]:
    """Fit diverse 4-model ensemble:
      1. AegisCrossModalNet (multi-seed PyTorch 3-modality Cross-Modal Attention)
      2. HistGradientBoostingClassifier (non-linear gradient-boosted trees)
      3. ExtraTreesClassifier (randomized forest variance reduction)
      4. L2 LogisticRegression (smooth regularized linear baseline)
    """
    sc_evo = RobustScaler().fit(X_evo_tr)
    sc_str = RobustScaler().fit(X_struct_tr)
    sc_bio = RobustScaler().fit(X_bio_tr)

    xe_tr = np.clip(sc_evo.transform(X_evo_tr), -6.0, 6.0)
    xs_tr = np.clip(sc_str.transform(X_struct_tr), -6.0, 6.0)
    xb_tr = np.clip(sc_bio.transform(X_bio_tr), -6.0, 6.0)

    xe_te = np.clip(sc_evo.transform(X_evo_te), -6.0, 6.0)
    xs_te = np.clip(sc_struct := sc_str.transform(X_struct_te), -6.0, 6.0)
    xb_te = np.clip(sc_bio.transform(X_bio_te), -6.0, 6.0)

    X_tr_all = np.hstack([xe_tr, xs_tr, xb_tr])
    X_te_all = np.hstack([xe_te, xs_te, xb_te])

    # 1. Multi-seed PyTorch Cross-Modal Attention Net
    cm_preds = []
    mod_ws = []
    for sd in seeds:
        p_cm, mw = train_cross_modal_net(
            xe_tr, xs_tr, xb_tr, y_tr, xe_te, xs_te, xb_te, seed=sd
        )
        cm_preds.append(p_cm)
        mod_ws.append(mw)
    p_cm_mean = np.mean(cm_preds, axis=0)
    mean_mod_w = np.mean(mod_ws, axis=0)

    # 2. HistGradientBoostingClassifier (regularized shallow trees)
    hgb = HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.04,
        max_depth=4,
        min_samples_leaf=25,
        l2_regularization=4.0,
        class_weight="balanced",
        random_state=42,
    )
    hgb.fit(X_tr_all, y_tr)
    p_hgb = hgb.predict_proba(X_te_all)[:, 1]

    # 3. ExtraTreesClassifier (balanced smoothed forest)
    et = ExtraTreesClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    et.fit(X_tr_all, y_tr)
    p_et = et.predict_proba(X_te_all)[:, 1]

    # 4. Regularized LogisticRegression
    lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(X_tr_all, y_tr)
    p_lr = lr.predict_proba(X_te_all)[:, 1]

    # Rank-normalized blending keeps calibration smooth across imbalanced biological targets
    def _rz(a: np.ndarray) -> np.ndarray:
        a_l = np.log(np.clip(a, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(a, 1e-5, 1.0 - 1e-5)))
        return (a_l - float(np.mean(a_l))) / (float(np.std(a_l)) + 1e-8)

    ens_logit = 0.35 * _rz(p_cm_mean) + 0.30 * _rz(p_hgb) + 0.20 * _rz(p_et) + 0.15 * _rz(p_lr)
    ens_prob = 1.0 / (1.0 + np.exp(-ens_logit))

    return {
        "cross_modal_net": p_cm_mean,
        "hgbdt": p_hgb,
        "extra_trees": p_et,
        "logistic": p_lr,
        "ensemble_score": ens_logit,
        "ensemble_prob": ens_prob,
        "modality_weights": {
            "evo_plm": round(float(mean_mod_w[0]), 4),
            "struct_3d_mc": round(float(mean_mod_w[1]), 4),
            "biophys_glycan": round(float(mean_mod_w[2]), 4),
        },
    }
