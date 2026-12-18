"""Precompute & cache multi-paradigm foundation model outputs across viruses and conformations.

Models run sequentially on CUDA GPU with explicit VRAM cleanup between stages (4GB-GPU safe):
  1. ProteinMPNN (vanilla v_48_020, Science 2022) — Multi-Conformation 3D inverse folding
  2. SolubleMPNN (soluble v_48_020, Nature 2024) — Surface-solubility inverse folding
  3. ThermoMPNN (thermoMPNN_default, PNAS 2024)  — Light-Attention folding ddG (kcal/mol)
  4. ESM-2 Multi-Scale (8M + 150M FP16, Science 2023) — Dual-scale Transformer PLMs
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import REPO_ROOT
from data_loader import get_wt_sequence
from esm_engine import ESM2Engine
from aegis_escape.mpnn_engine import ProteinMPNNEngine
from aegis_escape.multiscale_plm import MultiScalePLMEngine
from aegis_escape.thermo_engine import ThermoMPNNEngine

STRUCT_DIR = REPO_ROOT / "data" / "structures"

PATHOGEN_CONFORMATIONS: Dict[str, List[Dict[str, Any]]] = {
    "sars2_spike": [
        {"name": "closed_6vxx", "pdb": STRUCT_DIR / "6vxx.pdb", "chains": ["A", "B", "C"], "target": ["A"]},
        {"name": "open_6vyb", "pdb": STRUCT_DIR / "6vyb.pdb", "chains": ["A", "B", "C"], "target": ["B"]},
        {"name": "d614g_7bnn", "pdb": STRUCT_DIR / "7bnn.pdb", "chains": ["A", "B", "C"], "target": ["B"]},
        {"name": "complex_7cab", "pdb": STRUCT_DIR / "7cab.pdb", "chains": ["A", "B", "C"], "target": ["A"]},
    ],
    "flu_h1": [
        {"name": "trimer_1rvx", "pdb": STRUCT_DIR / "1rvx_no_HETATM.pdb", "chains": ["A", "B", "C", "D", "E", "F"], "target": ["A", "B"]},
    ],
    "hiv_env": [
        {"name": "trimer_5fyl", "pdb": STRUCT_DIR / "5FYL_Env_trimer.pdb", "chains": ["A", "B", "C", "X", "Y", "Z"], "target": ["A", "X"]},
        {"name": "trimer_7tfo", "pdb": STRUCT_DIR / "7tfo_env.pdb", "chains": ["A", "B", "C", "X", "Y", "Z"], "target": ["A", "X"]},
    ],
    "lassa_gp": [
        {"name": "trimer_7puy", "pdb": STRUCT_DIR / "7puy_no_hetatm.pdb", "chains": ["A", "B", "C", "a", "b", "c"], "target": ["A", "a"]},
    ],
    "nipah_g": [
        {"name": "head_7tyo", "pdb": STRUCT_DIR / "7tyo_7txz_no_hetatm.pdb", "chains": ["A", "B", "C", "D"], "target": ["A"]},
    ],
}


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def precompute_all(run_plm_150m: bool = True, pathogens: List[str] | None = None) -> None:
    t0 = time.time()
    pids = pathogens or ["sars2_spike", "flu_h1", "hiv_env", "lassa_gp", "nipah_g"]

    print("=== [1/4] Multi-Conformation Vanilla ProteinMPNN (v_48_020) ===", flush=True)
    mpnn_van = ProteinMPNNEngine(variant="vanilla")
    for pid in pids:
        wt = get_wt_sequence(pid)
        for conf in PATHOGEN_CONFORMATIONS[pid]:
            t1 = time.time()
            res = mpnn_van.score_structure(
                conf["pdb"], conf["chains"], conf["target"], num_orders=4, wt_seq=wt
            )
            print(f"  [ProteinMPNN] {pid}/{conf['name']}: {len(res)} sites ({time.time()-t1:.2f}s)", flush=True)
    del mpnn_van
    _free_gpu()

    print("=== [2/4] Multi-Conformation SolubleMPNN (soluble v_48_020) ===", flush=True)
    mpnn_sol = ProteinMPNNEngine(variant="soluble")
    for pid in pids:
        wt = get_wt_sequence(pid)
        for conf in PATHOGEN_CONFORMATIONS[pid]:
            t1 = time.time()
            res = mpnn_sol.score_structure(
                conf["pdb"], conf["chains"], conf["target"], num_orders=4, wt_seq=wt
            )
            print(f"  [SolubleMPNN] {pid}/{conf['name']}: {len(res)} sites ({time.time()-t1:.2f}s)", flush=True)
    del mpnn_sol
    _free_gpu()

    print("=== [3/4] Multi-Conformation ThermoMPNN (ddG kcal/mol) ===", flush=True)
    thermo = ThermoMPNNEngine()
    for pid in pids:
        wt = get_wt_sequence(pid)
        for conf in PATHOGEN_CONFORMATIONS[pid]:
            t1 = time.time()
            res = thermo.score_structure(
                conf["pdb"], conf["chains"], conf["target"], wt_seq=wt
            )
            print(f"  [ThermoMPNN]  {pid}/{conf['name']}: {len(res)} sites ({time.time()-t1:.2f}s)", flush=True)
    del thermo
    _free_gpu()

    print("=== [4/4] Multi-Scale ESM-2 (8M + 150M FP16) ===", flush=True)
    esm8 = ESM2Engine.get_instance()
    for pid in ["sars2_spike", "flu_h1", "hiv_env"]:
        wt = get_wt_sequence(pid)
        positions = list(range(1, len(wt) + 1))
        t1 = time.time()
        res8 = esm8.batch_score_sites(pid, wt, positions, batch_size=12)
        print(f"  [ESM2-8M]     {pid}: {len(res8)} sites ({time.time()-t1:.2f}s)", flush=True)
    if esm8.model is not None:
        esm8.model.to("cpu")
    _free_gpu()

    if run_plm_150m:
        esm150 = MultiScalePLMEngine("esm2_t30_150M_UR50D")
        for pid in ["sars2_spike", "flu_h1", "hiv_env"]:
            wt = get_wt_sequence(pid)
            positions = list(range(1, len(wt) + 1))
            t1 = time.time()
            res150 = esm150.batch_score_sites(pid, wt, positions, batch_size=4, max_window=320)
            print(f"  [ESM2-150M]   {pid}: {len(res150)} sites ({time.time()-t1:.2f}s)", flush=True)
        del esm150
        _free_gpu()

    print(f"ALL PRECOMPUTATION DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    precompute_all(run_plm_150m=True)
