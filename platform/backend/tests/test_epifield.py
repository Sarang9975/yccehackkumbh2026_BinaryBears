"""Focused tests for EPIFIELD supervision, calibration, architecture, and artifacts."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from aegis_escape import epifield  # noqa: E402
from aegis_escape.epifield import (  # noqa: E402
    EHEFPanel,
    FEATURE_NAMES,
    PanelMetaEnsemble,
    evaluate_scores,
    load_ehef_checkpoint,
    modality_ablation_slices,
    panel_functional,
    prior_bouquet_score,
    rank_fuse,
    rank_gaussian,
    rank_normalize_scores,
    save_ehef_checkpoint,
)


def _toy_batch(seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    n_sites, k_tok, d_in = 3, 4, len(FEATURE_NAMES)
    x = torch.randn(n_sites, k_tok, d_in, generator=g)
    tok_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
            [True, True, True, True],
        ]
    )
    mut_idx = torch.randint(0, 20, (n_sites, k_tok), generator=g)
    wt_idx = torch.tensor([0, 4, 9], dtype=torch.long)
    edge_mask = torch.ones(n_sites, n_sites, dtype=torch.bool)
    edge_rbf = torch.rand(n_sites, n_sites, 8, generator=g)
    return {
        "x": x,
        "tok_mask": tok_mask,
        "mut_idx": mut_idx,
        "wt_idx": wt_idx,
        "node_mask": torch.ones(n_sites, dtype=torch.float32),
        "edge_mask": edge_mask,
        "edge_rbf": edge_rbf,
    }


def test_feature_metadata_and_modality_slices():
    assert len(FEATURE_NAMES) == 54
    assert len(set(FEATURE_NAMES)) == 54
    slices = modality_ablation_slices()
    assert [name for name, _ in slices] == [
        "evo_only_10",
        "evo_thermo_25",
        "evo_thermo_graph_41",
        "all_54",
    ]
    assert [len(cols) for _, cols in slices] == [10, 25, 41, 54]
    seen = set()
    for _, cols in slices:
        current = set(int(c) for c in cols)
        assert seen.issubset(current)
        seen = current
    assert np.array_equal(slices[-1][1], np.arange(54))


def test_rank_gaussian_and_rank_fuse_properties():
    X = np.column_stack(
        [
            np.arange(20, dtype=float),
            np.linspace(1.0, 2.0, 20) ** 2,
            np.full(20, 3.14),
        ]
    )
    Z = rank_gaussian(X)
    assert Z.shape == X.shape
    assert np.isfinite(Z).all()
    assert np.allclose(Z[:, 2], 0.0)
    assert np.all(np.diff(Z[:, 0]) > 0)

    scores_a = np.linspace(-3.0, 4.0, 20) ** 3
    scores_b = np.exp(np.linspace(-2.0, 1.0, 20))
    r_a = rank_normalize_scores(scores_a)
    r_b = rank_normalize_scores(scores_b)
    fused = rank_fuse([(0.3, scores_a), (0.7, scores_b)])
    expected = 0.3 * r_a + 0.7 * r_b
    assert np.allclose(fused, expected, atol=1e-12)
    # Positive monotone rescaling of a stream cannot change its rank calibration.
    assert np.allclose(rank_normalize_scores(np.exp(scores_b / 5.0)), r_b, atol=1e-12)


def test_panel_functionals_invariance_and_evaluation():
    rng = np.random.default_rng(0)
    P = rng.uniform(0.0, 5.0, size=(64, 9))
    perm = rng.permutation(9)
    for mode in ("logmax", "logmean", "logq95", "rawmax"):
        base = panel_functional(P, mode)
        assert np.allclose(base, panel_functional(P[:, perm], mode))
    # Breadth functional is invariant when duplicating every antibody column.
    broad = panel_functional(P, "logmean")
    dup = np.hstack([P, P])
    assert np.allclose(broad, panel_functional(dup, "logmean"))

    y = np.array([0, 0, 1, 1])
    good = evaluate_scores(y, np.array([0.1, 0.2, 0.8, 0.9]))
    bad = evaluate_scores(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert good["auroc"] == 1.0 and bad["auroc"] == 0.0
    assert good["n"] == 4 and good["n_pos"] == 2

    X = rng.normal(size=(50, 54)).astype(np.float32)
    bouquet = prior_bouquet_score(X)
    assert bouquet.shape == (50,)
    assert np.isfinite(bouquet).all()


def test_panel_meta_ensemble_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 54)).astype(np.float32)
    P = np.abs(rng.normal(size=(80, 5)))
    model = PanelMetaEnsemble(n_estimators=6, seed=42, n_jobs=1).fit(X, P)
    pred = model.predict(X)
    assert pred.shape == (80,) and np.isfinite(pred).all()
    path = tmp_path / "panel_meta_toy.joblib"
    model.save(path)
    loaded = PanelMetaEnsemble.load(path)
    assert np.allclose(pred, loaded.predict(X), atol=1e-12)


def test_ehef_panel_shapes_masking_permutation_and_checkpoint(tmp_path: Path):
    batch = _toy_batch()
    model = EHEFPanel(
        d_in=len(FEATURE_NAMES),
        profile_dims={"toy": 5},
        d=16,
        heads=2,
        n_set=1,
        n_graph=1,
        dropout=0.0,
    ).eval()
    with torch.no_grad():
        out = model(batch, "toy")
    assert out["profile"].shape == (3, 4, 5)
    assert out["scalar"].shape == (3, 4)
    assert out["logit"].shape == (3, 4)
    # Tokens outside the site hyperedge are zeroed in every head.
    invalid = ~batch["tok_mask"]
    assert torch.all(out["profile"][invalid] == 0)
    assert torch.all(out["scalar"][invalid] == 0)
    assert torch.all(out["logit"][invalid] == 0)
    assert torch.isfinite(out["profile"]).all()

    # Permuting tokens within each site (and token identities/masks consistently)
    # must permute outputs equivariantly because no intra-site position is injected.
    perm = torch.tensor([2, 0, 3, 1])
    batch_p = dict(batch)
    batch_p["x"] = batch["x"][:, perm]
    batch_p["tok_mask"] = batch["tok_mask"][:, perm]
    batch_p["mut_idx"] = batch["mut_idx"][:, perm]
    with torch.no_grad():
        out_p = model(batch_p, "toy")
    assert torch.allclose(out_p["profile"], out["profile"][:, perm], atol=2e-5)
    assert torch.allclose(out_p["scalar"], out["scalar"][:, perm], atol=2e-5)
    assert torch.allclose(out_p["logit"], out["logit"][:, perm], atol=2e-5)

    stats = {
        "epochs": 1,
        "lr": 1e-3,
        "norm": {
            "toy": {
                "mu": np.zeros(5, dtype=np.float32),
                "sd": np.ones(5, dtype=np.float32),
                "max_mu": 0.0,
                "max_sd": 1.0,
                "pos_weight": 1.0,
                "profile_m": 5,
            }
        },
    }
    ckpt = tmp_path / "toy_ehef.pt"
    save_ehef_checkpoint(ckpt, model, stats, extra={"source": "toy"})
    loaded, meta = load_ehef_checkpoint(ckpt, torch.device("cpu"))
    assert meta["config"]["d"] == 16
    assert meta["train_stats"]["epochs"] == 1
    assert meta["extra"]["source"] == "toy"
    with torch.no_grad():
        out_loaded = loaded(batch, "toy")
    assert torch.allclose(out_loaded["profile"], out["profile"], atol=1e-6)


def test_leakage_guard_no_footprint_file_reference():
    for mod in (epifield,):
        source = Path(mod.__file__).read_text(encoding="utf-8")
        assert "antibody_footprints" not in source
    runner = Path(__file__).with_name("..").with_name("aegis_escape").with_name(
        "run_epifield_benchmark.py"
    )
    if runner.exists():
        assert "antibody_footprints" not in runner.read_text(encoding="utf-8")
