"""Multi-genome, nucleotide translation, fragment alignment, tropism, and MED-02 deliverable tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import PATHOGEN_REGISTRY, SAMPLE_DATA_DIR  # noqa: E402
from data_loader import get_wt_sequence  # noqa: E402
from main import _run_fasta_pipeline, get_benchmarks, get_sample_fasta  # noqa: E402
from ode_simulator import simulate_within_host_ode  # noqa: E402
from tropism_mapper import map_organ_tropism  # noqa: E402

_CODON_MAP = {
    "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT",
    "G": "GGT", "H": "CAT", "I": "ATT", "K": "AAA", "L": "CTT",
    "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA", "R": "CGT",
    "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
}


def _mutate(wt: str, muts: list[tuple[int, str]]) -> str:
    arr = list(wt)
    for p, m in muts:
        arr[p - 1] = m
    return "".join(arr)


@pytest.mark.parametrize(
    "kind,gt_name,expected_pid",
    [
        ("sars2", "blind_test_ground_truth.json", "sars2_spike"),
        ("mtb_amr", "blind_test_mtb_ground_truth.json", "mtb_rpob_amr"),
        ("flu_h1", "blind_test_flu_h1_ground_truth.json", "flu_h1"),
        ("hiv_env", "blind_test_hiv_env_ground_truth.json", "hiv_env"),
    ],
)
def test_blind_fasta_cohorts_separate_threats_from_decoys(
    kind: str, gt_name: str, expected_pid: str
) -> None:
    sample = get_sample_fasta(kind)
    assert sample["pathogen"] == expected_pid
    res = _run_fasta_pipeline(sample["fasta_text"], "auto")
    assert res["detected_pathogen"] == expected_pid

    gt = {
        r["strain_id"]: r["is_threat"]
        for r in json.loads((SAMPLE_DATA_DIR / gt_name).read_text(encoding="utf-8"))
    }
    for strain in res["strains"]:
        assert strain["is_threat"] is gt[strain["strain_id"]], (
            f"Mismatch on {strain['strain_id']}: verdict={strain['strain_verdict']}"
        )


def test_nucleotide_dna_fasta_auto_translates_and_detects_escape() -> None:
    wt = get_wt_sequence("sars2_spike")
    mut_prot = _mutate(wt, [(484, "K"), (501, "Y"), (681, "R")])
    dna_mut = "".join(_CODON_MAP[c] for c in mut_prot) + "TAA"
    dna_wt = "".join(_CODON_MAP[c] for c in wt) + "TAA"
    fasta = f">SPIKE_DNA_MUT\n{dna_mut}\n>SPIKE_DNA_WT\n{dna_wt}\n"

    res = _run_fasta_pipeline(fasta, "auto")
    assert res["detected_pathogen"] == "sars2_spike"
    assert res["threats_flagged"] == 1
    assert res["decoys_filtered"] == 1
    by_id = {s["strain_id"]: s for s in res["strains"]}
    assert set(by_id["SPIKE_DNA_MUT"]["mutation_codes"]) == {"E484K", "N501Y", "P681R"}
    assert by_id["SPIKE_DNA_WT"]["strain_verdict"] == "WILD_TYPE_REFERENCE"


def test_rbd_fragment_fasta_aligns_cleanly() -> None:
    wt = get_wt_sequence("sars2_spike")
    frag = list(wt[318:541])
    frag[484 - 319] = "K"
    frag[501 - 319] = "Y"
    fasta = f">RBD_FRAG\n{''.join(frag)}\n>RBD_WT\n{wt[318:541]}\n"

    res = _run_fasta_pipeline(fasta, "auto")
    assert res["detected_pathogen"] == "sars2_spike"
    by_id = {s["strain_id"]: s for s in res["strains"]}
    assert set(by_id["RBD_FRAG"]["mutation_codes"]) == {"E484K", "N501Y"}
    assert by_id["RBD_FRAG"]["is_threat"] is True
    assert by_id["RBD_WT"]["mutation_codes"] == []


@pytest.mark.parametrize("pid", list(PATHOGEN_REGISTRY.keys()))
def test_wt_tropism_zero_delta_all_pathogens(pid: str) -> None:
    tr = map_organ_tropism(pid, [], viability_factor=1.2)
    assert len(tr["organs"]) == 5
    for org in tr["organs"]:
        assert org["delta_pct"] == 0.0


def test_hiv_v3_switch_elevates_cns_and_ode_monotonic() -> None:
    tr = map_organ_tropism("hiv_env", [("I", 306, "R"), ("G", 322, "R")], viability_factor=0.95)
    cns = next(o for o in tr["organs"] if o["organ"] == "cns")
    assert cns["delta_pct"] > 25.0

    lo = simulate_within_host_ode(receptor_affinity=0.5, antibody_neutralization=0.5, include_msw=False)
    hi = simulate_within_host_ode(receptor_affinity=1.8, antibody_neutralization=0.5, include_msw=False)
    assert hi["mutant_metrics"]["lung"]["peak_log10"] > lo["mutant_metrics"]["lung"]["peak_log10"]
    assert hi["mutant_metrics"]["nasal"]["peak_log10"] > lo["mutant_metrics"]["nasal"]["peak_log10"]


def test_eval_report_and_epifield_benchmarks_present() -> None:
    bm = get_benchmarks()
    omi = bm["temporal_holdout_omicron"]
    assert omi["epifield_panel_meta_fusion"]["auroc"] > 0.80
    assert omi["epifield_panel_meta_fusion"]["recall_at_20pct"] > 0.60
    assert omi["ensemble_pre_cutoff"]["auroc"] > omi["random_baseline"]["auroc"]
    assert len(bm["blind_fasta_benchmarks"]) >= 4
    assert (REPO_ROOT / "EVAL_REPORT.md").exists()
