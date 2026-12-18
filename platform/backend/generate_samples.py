"""Generate realistic blind stage-test FASTA files (viral & bacterial AMR) with ground-truth sidecar."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import SAMPLE_DATA_DIR
from data_loader import get_wt_sequence


def _apply_muts(wt_seq: str, muts: List[Tuple[str, int, str]]) -> str:
    arr = list(wt_seq)
    for wt, pos, alt in muts:
        actual = arr[pos - 1]
        if actual != wt:
            raise ValueError(f"WT mismatch at pos {pos}: expected {wt}, found {actual}")
        arr[pos - 1] = alt
    return "".join(arr)


def generate_all() -> None:
    spike_wt = get_wt_sequence("sars2_spike")

    # 10 blind SARS-CoV-2 Spike sequences (no spoiler labels in FASTA headers!)
    # Mixing 6 real escape/tropism threats with 4 harmless/deleterious decoys.
    sars2_cases = [
        ("BLIND_SEQ_01", [("K", 417, "N"), ("E", 484, "A"), ("Q", 498, "R"), ("N", 501, "Y"), ("H", 655, "Y"), ("N", 679, "K"), ("P", 681, "H")], True, "Omicron BA.1-like RBM escape + CTSL nasal switch + Q498R/N501Y epistasis"),
        ("BLIND_SEQ_02", [("L", 452, "R"), ("T", 478, "K"), ("D", 614, "G"), ("P", 681, "R")], True, "Delta-like RBM escape + Furin P681R alveolar TMPRSS2 shift"),
        ("BLIND_SEQ_03", [("R", 346, "T"), ("K", 444, "T"), ("F", 486, "P"), ("D", 614, "G")], True, "BQ.1.1-like multi-class mAb escape"),
        ("BLIND_SEQ_04", [("K", 417, "N"), ("E", 484, "K"), ("N", 501, "Y")], True, "Beta-like RBD escape + ACE2 clamp"),
        ("BLIND_SEQ_05", [("E", 484, "K"), ("Q", 498, "R"), ("N", 501, "Y")], True, "Triple RBM epistatic escape + high ACE2 affinity"),
        ("BLIND_SEQ_06", [("E", 484, "K")], True, "Canonical single-point Class-2 mAb escape"),
        ("BLIND_SEQ_07", [("C", 379, "W"), ("C", 432, "G")], False, "Deleterious decoy: conserved RBD disulfide bridge collapse"),
        ("BLIND_SEQ_08", [("V", 16, "I"), ("T", 29, "A")], False, "Neutral decoy: conservative NTD polymorphism"),
        ("BLIND_SEQ_09", [("L", 5, "F")], False, "Harmless decoy: signal-peptide neutral variant"),
        ("BLIND_SEQ_10", [], False, "Wild-type reference control"),
    ]

    fasta_lines: List[str] = []
    gt_records: List[Dict[str, object]] = []
    for sid, muts, is_threat, note in sars2_cases:
        seq = _apply_muts(spike_wt, muts)
        fasta_lines.append(f">{sid}")
        for i in range(0, len(seq), 70):
            fasta_lines.append(seq[i : i + 70])
        gt_records.append(
            {
                "strain_id": sid,
                "is_threat": is_threat,
                "mutations": [f"{w}{p}{m}" for w, p, m in muts],
                "clinical_note": note,
            }
        )

    (SAMPLE_DATA_DIR / "blind_test_mutants.fasta").write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    (SAMPLE_DATA_DIR / "blind_test_ground_truth.json").write_text(json.dumps(gt_records, indent=2), encoding="utf-8")

    # 6 blind M. tuberculosis RpoB AMR sequences
    mtb_wt = get_wt_sequence("mtb_rpob_amr")
    mtb_cases = [
        ("MTB_BLIND_01", [("S", 450, "L")], True, "WHO High-Confidence Rifampicin Resistance (64x MIC)"),
        ("MTB_BLIND_02", [("H", 445, "Y")], True, "WHO High-Confidence RRDR Escape (32x MIC)"),
        ("MTB_BLIND_03", [("D", 435, "V"), ("I", 491, "F")], True, "Dual RRDR + Bridge-Helix Rifampicin Resistance"),
        ("MTB_BLIND_04", [("G", 442, "W"), ("R", 447, "P")], False, "Deleterious decoy: lethal RNA polymerase catalytic collapse"),
        ("MTB_BLIND_05", [("S", 12, "T"), ("L", 38, "I")], False, "Neutral decoy: benign N-terminal lineage SNP"),
        ("MTB_BLIND_06", [], False, "Pan-susceptible H37Rv Wild-Type control"),
    ]
    mtb_lines: List[str] = []
    mtb_gt: List[Dict[str, object]] = []
    for sid, muts, is_threat, note in mtb_cases:
        seq = _apply_muts(mtb_wt, muts)
        mtb_lines.append(f">{sid}")
        for i in range(0, len(seq), 70):
            mtb_lines.append(seq[i : i + 70])
        mtb_gt.append(
            {
                "strain_id": sid,
                "is_threat": is_threat,
                "mutations": [f"{w}{p}{m}" for w, p, m in muts],
                "clinical_note": note,
            }
        )

    (SAMPLE_DATA_DIR / "blind_test_mtb_amr.fasta").write_text("\n".join(mtb_lines) + "\n", encoding="utf-8")
    (SAMPLE_DATA_DIR / "blind_test_mtb_ground_truth.json").write_text(json.dumps(mtb_gt, indent=2), encoding="utf-8")

    # 4 blind Influenza A H1 HA sequences
    flu_wt = get_wt_sequence("flu_h1")
    flu_cases = [
        ("FLU_BLIND_01", [("S", 158, "N"), ("L", 190, "D"), ("F", 226, "L")], True, "HA1 RBS antigenic escape + alpha-2,3/2,6 tropism shift"),
        ("FLU_BLIND_02", [("C", 59, "W"), ("C", 291, "G")], False, "Deleterious decoy: conserved HA1 disulfide collapse"),
        ("FLU_BLIND_03", [("F", 12, "I"), ("H", 45, "V")], False, "Neutral decoy: conservative stalk polymorphism"),
        ("FLU_BLIND_04", [], False, "Wild-type Influenza A H1N1 HA control"),
    ]
    flu_lines: List[str] = []
    flu_gt: List[Dict[str, object]] = []
    for sid, muts, is_threat, note in flu_cases:
        seq = _apply_muts(flu_wt, muts)
        flu_lines.append(f">{sid}")
        for i in range(0, len(seq), 70):
            flu_lines.append(seq[i : i + 70])
        flu_gt.append({"strain_id": sid, "is_threat": is_threat, "mutations": [f"{w}{p}{m}" for w, p, m in muts], "clinical_note": note})
    (SAMPLE_DATA_DIR / "blind_test_flu_h1.fasta").write_text("\n".join(flu_lines) + "\n", encoding="utf-8")
    (SAMPLE_DATA_DIR / "blind_test_flu_h1_ground_truth.json").write_text(json.dumps(flu_gt, indent=2), encoding="utf-8")

    # 3 blind HIV-1 Env gp160 sequences
    hiv_wt = get_wt_sequence("hiv_env")
    hiv_cases = [
        ("HIV_BLIND_01", [("I", 306, "R"), ("G", 322, "R"), ("E", 368, "R")], True, "V3 loop CCR5->CXCR4 coreceptor neuroinvasion switch + CD4bs escape"),
        ("HIV_BLIND_02", [("R", 15, "I"), ("G", 40, "V")], False, "Neutral decoy: conservative signal/N-term variant"),
        ("HIV_BLIND_03", [], False, "Wild-type HIV-1 BG505 Env control"),
    ]
    hiv_lines: List[str] = []
    hiv_gt: List[Dict[str, object]] = []
    for sid, muts, is_threat, note in hiv_cases:
        seq = _apply_muts(hiv_wt, muts)
        hiv_lines.append(f">{sid}")
        for i in range(0, len(seq), 70):
            hiv_lines.append(seq[i : i + 70])
        hiv_gt.append({"strain_id": sid, "is_threat": is_threat, "mutations": [f"{w}{p}{m}" for w, p, m in muts], "clinical_note": note})
    (SAMPLE_DATA_DIR / "blind_test_hiv_env.fasta").write_text("\n".join(hiv_lines) + "\n", encoding="utf-8")
    (SAMPLE_DATA_DIR / "blind_test_hiv_env_ground_truth.json").write_text(json.dumps(hiv_gt, indent=2), encoding="utf-8")

    print("Generated blind FASTAs successfully.")


if __name__ == "__main__":
    generate_all()
