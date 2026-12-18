"""AegisEscape-ThermoGraph: Novel 5-Paradigm Multi-Conformation Viral Immune Escape Architecture.

Unifies:
  1. EVE Bayesian MSA VAE (evolutionary fitness)
  2. Multi-Scale ESM-2 PLMs (8M + 150M Transformers + cross-scale discrepancy)
  3. Multi-Conformation 3D Inverse Folding (ProteinMPNN + SolubleMPNN across cryo-EM states)
  4. Transfer-Learned Thermodynamic Folding Stability (ThermoMPNN ddG kcal/mol)
  5. 3D Epitope-Patch Gaussian-RBF Geometric Field + N-Glycan Shielding + 4-Modality
     Cross-Modal Discrepancy Attention Network + Mondrian Split Conformal Prediction.
"""
from aegis_escape.epifield import (
    BinaryEscapeEnsemble,
    EHEFPanel,
    PanelMetaEnsemble,
    evaluate_scores,
    load_ehef_checkpoint,
    load_epifield_datasets,
    panel_functional,
    prior_bouquet_score,
    rank_fuse,
    rank_gaussian,
    save_ehef_checkpoint,
    train_ehef_panel,
)
from aegis_escape.feature_builder import build_multimodal_features
from aegis_escape.thermo_graph_net import (
    AegisDiscrepancyNet,
    compute_zeroshot_thermo_escape,
    fit_predict_thermograph_ensemble,
)

__all__ = [
    "AegisDiscrepancyNet",
    "BinaryEscapeEnsemble",
    "EHEFPanel",
    "PanelMetaEnsemble",
    "build_multimodal_features",
    "compute_zeroshot_thermo_escape",
    "evaluate_scores",
    "fit_predict_thermograph_ensemble",
    "load_ehef_checkpoint",
    "load_epifield_datasets",
    "panel_functional",
    "prior_bouquet_score",
    "rank_fuse",
    "rank_gaussian",
    "save_ehef_checkpoint",
    "train_ehef_panel",
]
