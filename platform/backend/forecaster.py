"""Prospective Escape, AMR & Epistatic Synergy Forecaster + Blind Mutant FASTA Analyzer."""
from __future__ import annotations

import io
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from Bio import SeqIO
from Bio.Align import PairwiseAligner
from Bio.Seq import Seq

from config import PATHOGEN_REGISTRY
from data_loader import (
    MTB_AMR_CATALOG,
    compute_ca_distance,
    get_mutation_lookup,
    get_pathogen_score_stats,
    get_wt_sequence,
    load_dissimilarity_metrics,
    load_pathogen_mutations_df,
    load_pdb_ca_coords,
    load_sars2_antibody_footprints,
)
from esm_engine import ESM2Engine

MUT_TOKEN_RE = re.compile(r"\b([ACDEFGHIKLMNPQRSTVWY])(\d{1,4})([ACDEFGHIKLMNPQRSTVWY])\b")

KNOWN_EPISTATIC_PAIRS = {
    frozenset({"Q498R", "N501Y"}): ("Cooperative salt-bridge restoring ACE2 affinity (+3.8x)", 0.24),
    frozenset({"K417N", "N501Y"}): ("RBD immune-escape stabilization compensating K417N fitness cost", 0.19),
    frozenset({"E484K", "N501Y"}): ("Class 1/2 neutralizing antibody escape + ACE2 clamp", 0.18),
    frozenset({"E484A", "Q498R"}): ("Omicron RBM electrostatic remodeling", 0.16),
    frozenset({"L452R", "T478K"}): ("Delta RBM hydrophobic-cationic synergy", 0.15),
    frozenset({"R346T", "K444T"}): ("Class 3 + Class 2 broad monoclonal escape", 0.17),
    frozenset({"H655Y", "P681H"}): ("Endosomal CTSL entry + S1/S2 priming synergy", 0.14),
    frozenset({"N679K", "P681H"}): ("Dual basic S1/S2 loop enrichment", 0.13),
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _is_nan(val: Any) -> bool:
    return val is None or (isinstance(val, float) and math.isnan(val))


def _is_nucleotide_sequence(seq: str) -> bool:
    """Detect DNA/RNA sequences (>=88% A/C/G/T/U/N and length >= 90)."""
    clean = re.sub(r"[^A-Za-z]", "", seq).upper()
    if len(clean) < 90:
        return False
    nuc_count = sum(1 for ch in clean if ch in {"A", "C", "G", "T", "U", "N"})
    return (nuc_count / len(clean)) >= 0.88


def _translate_best_orf(nuc_seq: str) -> Tuple[str, str]:
    """Translate nucleotide DNA/RNA across 6 frames and pick the frame best matching any reference pathogen."""
    dna = re.sub(r"[^ACGTUN]", "N", nuc_seq.upper().replace("U", "T"))
    best_prot = ""
    best_pid = "sars2_spike"
    best_score = -1e9

    seq_obj = Seq(dna)
    candidates: List[str] = []
    for strand_seq in (seq_obj, seq_obj.reverse_complement()):
        for frame in range(3):
            sub = strand_seq[frame:]
            trim = (len(sub) // 3) * 3
            if trim < 60:
                continue
            aa_full = str(sub[:trim].translate(to_stop=False))
            # Consider both full reading frame (stripping terminal *) and longest stop-free ORF
            candidates.append(aa_full.rstrip("*").replace("*", "X"))
            for orf in aa_full.split("*"):
                if len(orf) >= 30:
                    candidates.append(orf)

    for prot in candidates:
        pid, score = _score_protein_against_registry(prot)
        if score > best_score:
            best_score = score
            best_prot = prot
            best_pid = pid

    return best_prot or str(seq_obj[: (len(dna) // 3) * 3].translate()).rstrip("*"), best_pid


def _score_protein_against_registry(seq: str) -> Tuple[str, float]:
    """Return (best_pathogen_id, match_score) supporting both full sequences and short domain fragments."""
    seq = seq.strip().upper()
    if not seq:
        return "sars2_spike", 0.0
    best_id = "sars2_spike"
    best_score = -1e9
    step = 1 if len(seq) < 350 else 3
    kmers_q = {seq[i : i + 6] for i in range(0, max(1, len(seq) - 5), step)}
    for pid in PATHOGEN_REGISTRY:
        wt = get_wt_sequence(pid)
        kmers_w = {wt[i : i + 6] for i in range(0, max(1, len(wt) - 5), 1)}
        inter = len(kmers_q & kmers_w)
        # Containment helps domain fragments (e.g. 223-aa RBD), while full overlap breaks ties on full proteins
        contain = inter / max(len(kmers_q), 1)
        full_cov = inter / max(len(kmers_w), 1)
        len_pen = abs(len(seq) - len(wt)) / max(len(wt), 1)
        if len(seq) < 0.78 * len(wt):
            score = 0.85 * contain + 0.15 * full_cov - 0.08 * len_pen
        else:
            score = 0.5 * contain + 0.5 * full_cov - 0.35 * len_pen
        if score > best_score:
            best_score = score
            best_id = pid
    return best_id, best_score


def detect_best_pathogen(seq: str) -> str:
    """Auto-detect closest reference pathogen WT sequence using length + k-mer identity."""
    pid, _ = _score_protein_against_registry(seq)
    return pid


def extract_mutations_against_wt(seq: str, wt_seq: str) -> List[Tuple[str, int, str]]:
    """Extract (wt_aa, 1-based_pos, mut_aa) substitutions against WT reference."""
    seq = re.sub(r"[^A-Za-z]", "", seq).upper()
    if not seq:
        return []

    if len(seq) == len(wt_seq):
        return [
            (wt_aa, idx + 1, mut_aa)
            for idx, (wt_aa, mut_aa) in enumerate(zip(wt_seq, seq))
            if wt_aa != mut_aa and mut_aa in "ACDEFGHIKLMNPQRSTVWY"
        ]

    # Semi-global alignment for domain fragments (free end gaps on query), global with low end penalty
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -1.0
    if len(seq) < 0.88 * len(wt_seq):
        aligner.open_end_gap_score = 0.0
        aligner.extend_end_gap_score = 0.0
    aln = aligner.align(wt_seq, seq)[0]
    aligned_wt, aligned_q = aln[0], aln[1]
    muts: List[Tuple[str, int, str]] = []
    wt_pos = 0
    for w_ch, q_ch in zip(aligned_wt, aligned_q):
        if w_ch != "-":
            wt_pos += 1
        if w_ch != "-" and q_ch != "-" and w_ch != q_ch and q_ch in "ACDEFGHIKLMNPQRSTVWY":
            muts.append((w_ch, wt_pos, q_ch))
    return muts


def parse_blind_fasta(
    fasta_text: str, pathogen: str = "auto"
) -> List[Dict[str, Any]]:
    """Parse multi-record FASTA text (protein or nucleotide DNA/RNA, or mutation headers) into strain records."""
    text = fasta_text.strip()
    if not text:
        return []
    if not text.startswith(">"):
        # Allow raw single sequence paste or comma-separated mutations
        if MUT_TOKEN_RE.search(text) and len(text) < 250:
            text = f">CUSTOM_INPUT | {text}\n" + get_wt_sequence(
                "sars2_spike" if pathogen == "auto" else pathogen
            )
        else:
            text = f">CUSTOM_SEQUENCE\n{text}"

    records = list(SeqIO.parse(io.StringIO(text), "fasta"))
    parsed: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        raw_seq = str(rec.seq).strip().upper()
        input_alphabet = "protein"
        if _is_nucleotide_sequence(raw_seq):
            seq, auto_pid = _translate_best_orf(raw_seq)
            input_alphabet = "nucleotide_translated"
            pid = auto_pid if pathogen == "auto" else pathogen
        else:
            seq = raw_seq
            pid = detect_best_pathogen(seq) if pathogen == "auto" else pathogen

        wt_seq = get_wt_sequence(pid)
        muts = extract_mutations_against_wt(seq, wt_seq)
        # Also support header-encoded mutations if sequence matched WT verbatim
        if not muts:
            for m in MUT_TOKEN_RE.finditer(rec.description):
                w, p_str, alt = m.groups()
                p = int(p_str)
                if 1 <= p <= len(wt_seq) and wt_seq[p - 1] == w and alt != w:
                    muts.append((w, p, alt))
        parsed.append(
            {
                "strain_id": rec.id or f"SEQ_{idx+1:02d}",
                "description": rec.description,
                "pathogen": pid,
                "input_alphabet": input_alphabet,
                "sequence_length": len(seq),
                "mutations": muts,
            }
        )
    return parsed


def score_strain_mutations(
    pathogen_id: str,
    mutations: List[Tuple[str, int, str]],
) -> Dict[str, Any]:
    """Score a strain's mutations with EVEscape + ESM2 + Structural Contact Epistasis."""
    wt_seq = get_wt_sequence(pathogen_id)
    lookup = get_mutation_lookup(pathogen_id)
    p_stats = get_pathogen_score_stats(pathogen_id)
    dissim = load_dissimilarity_metrics()
    footprints = load_sars2_antibody_footprints() if pathogen_id == "sars2_spike" else {}
    ca_coords = load_pdb_ca_coords(pathogen_id)
    esm_engine = ESM2Engine.get_instance()

    esm_res = esm_engine.score_mutant_embedding_shift(pathogen_id, wt_seq, mutations)
    per_esm = esm_res["per_mutation"]
    epistatic_delta = float(esm_res["epistatic_delta"])

    mut_details: List[Dict[str, Any]] = []
    escape_scores: List[float] = []
    viability_scores: List[float] = []
    fold_mics: List[float] = []
    has_tropism_driver = False

    fit_iqr = max(p_stats["fit_q90"] - p_stats["fit_q10"], 2.0)

    for wt, pos, mut in mutations:
        code = f"{wt}{pos}{mut}"
        rec = lookup.get((pos, mut))
        esm_info = per_esm.get(code, {"grammaticality": -2.0, "semantic_change": 0.4, "entropy": 2.0})
        gram = float(esm_info["grammaticality"])
        sem = float(esm_info["semantic_change"])
        entropy = float(esm_info["entropy"])

        has_eve_fit = rec is not None and not _is_nan(rec.get("fitness_eve"))
        if rec is not None:
            eve_fit = float(rec["fitness_eve"]) if has_eve_fit else gram * 2.2
            wcn_acc = float(rec["accessibility_wcn"]) if not _is_nan(rec.get("accessibility_wcn")) else 0.0
            diss_val = float(rec["dissimilarity_charge_hydro"]) if not _is_nan(rec.get("dissimilarity_charge_hydro")) else 0.0
            evescape_raw = float(rec["evescape"]) if not _is_nan(rec.get("evescape")) else -2.0
            ace2_delta = (
                float(rec["bloom_ace2_binding"])
                if rec.get("bloom_ace2_binding") is not None and not _is_nan(rec.get("bloom_ace2_binding"))
                else None
            )
            fold_mic = float(rec.get("fold_mic", 1.0)) if not _is_nan(rec.get("fold_mic")) else 1.0
        else:
            eve_fit = gram * 2.2
            wcn_acc = 0.0
            d = dissim.get((wt, mut), {"charge_diff": 0.0, "eisenberg_weiss_diff": 0.0})
            diss_val = abs(d["charge_diff"]) * 1.1 + abs(d["eisenberg_weiss_diff"]) * 0.8
            evescape_raw = -2.2 + 0.12 * eve_fit + 0.25 * diss_val
            ace2_delta = None
            fold_mic = 1.0

        fold_mics.append(fold_mic)

        # Normalize EVEscape raw (-4.5 to -0.1) onto [0, 1]
        evescape_norm = _sigmoid((evescape_raw + 1.55) * 1.45)

        # Cross-virus calibrated viability: normalize EVE fitness against each pathogen's own distribution
        if has_eve_fit:
            fit_rel = ((eve_fit - p_stats["fit_q50"]) / fit_iqr) * 3.2 + 0.55
            # Extreme evolutionary floor or conserved disulfide cysteine collapse
            if eve_fit <= p_stats["fit_q05"] or (wt == "C" and (wcn_acc < 0.5 or eve_fit <= p_stats["fit_q50"])):
                fit_rel -= 1.8
        else:
            fit_rel = 0.55 * (gram + 2.2) + 0.65
            if wt == "C" and mut in {"W", "G", "P", "R", "D", "E"}:
                fit_rel -= 2.2

        viability_logit = 0.72 * fit_rel + 0.45 * (gram + 2.0)
        if ace2_delta is not None and ace2_delta < -1.0:
            viability_logit += ace2_delta * 1.35
        viability = round(100.0 * _sigmoid(viability_logit), 1)

        # Escape/AMR risk combines EVEscape, ESM2 semantic shift, antibody footprint & viability gate
        ab_foot = footprints.get(pos, 0.0)
        tropism_site = (
            (pathogen_id == "sars2_spike" and pos in {614, 655, 679, 681})
            or (pathogen_id == "flu_h1" and pos in {158, 190, 222, 225, 226, 228})
            or (pathogen_id == "hiv_env" and 300 <= pos <= 331)
        )
        if tropism_site:
            has_tropism_driver = True

        if pathogen_id == "mtb_rpob_amr" and code in MTB_AMR_CATALOG:
            cat = MTB_AMR_CATALOG[code]
            escape_risk = round(cat["escape"] * 100.0, 1)
            viability = round(cat["viability"] * 100.0, 1)
        else:
            raw_risk = 0.62 * evescape_norm + 0.22 * _sigmoid((sem - 0.55) * 2.2) + 0.16 * min(1.0, ab_foot * 3.0)
            if tropism_site and raw_risk < 0.55:
                raw_risk = max(raw_risk, 0.58)
            # Gate escape by viability so lethal buried mutations cannot be flagged as viable threats
            viability_gate = 0.25 + 0.75 * (viability / 100.0)
            escape_risk = round(min(99.2, max(1.5, raw_risk * viability_gate * 100.0)), 1)

        tags: List[str] = []
        if pathogen_id == "mtb_rpob_amr" and code in MTB_AMR_CATALOG:
            tags.append(f"WHO AMR {MTB_AMR_CATALOG[code]['fold_mic']}x MIC")
        if ab_foot >= 0.08:
            tags.append(f"mAb Footprint ({ab_foot*100:.0f}%)")
        if ace2_delta is not None and ace2_delta > 0.05:
            tags.append(f"ACE2 Affinity +{ace2_delta:.2f}")
        elif ace2_delta is not None and ace2_delta < -1.0:
            tags.append(f"ACE2 Loss {ace2_delta:.2f}")
        if tropism_site:
            tags.append("Host Entry / Protease Switch")
        if wcn_acc >= 0.8:
            tags.append("High Surface Exposure")
        elif wcn_acc <= -0.9:
            tags.append("Buried Core")
        if gram >= -1.2:
            tags.append("ESM2 High Grammaticality")
        elif gram <= -4.5:
            tags.append("ESM2 Deleterious")

        # Classification
        if viability < 38.0:
            classification = "DELETERIOUS_DECOY"
            is_threat = False
        elif pathogen_id == "mtb_rpob_amr" and code in MTB_AMR_CATALOG:
            classification = "CRITICAL_AMR"
            is_threat = True
        elif tropism_site and escape_risk >= 52.0:
            classification = "TROPISM_SHIFT"
            is_threat = True
        elif escape_risk >= 54.0 and viability >= 42.0:
            classification = "CRITICAL_ESCAPE"
            is_threat = True
        elif escape_risk >= 40.0 and viability >= 45.0:
            classification = "ELEVATED_WATCH"
            is_threat = True
        else:
            classification = "NEUTRAL_DECOY"
            is_threat = False

        escape_scores.append(escape_risk)
        viability_scores.append(viability)
        mut_details.append(
            {
                "mutation": code,
                "wt": wt,
                "pos": pos,
                "mut": mut,
                "viability_score": viability,
                "escape_risk": escape_risk,
                "grammaticality": round(gram, 3),
                "semantic_change": round(sem, 3),
                "entropy": round(entropy, 3),
                "evescape_raw": round(evescape_raw, 3),
                "fitness_eve": round(eve_fit, 3),
                "accessibility_wcn": round(wcn_acc, 3),
                "dissimilarity": round(diss_val, 3),
                "ace2_binding_delta": round(ace2_delta, 3) if ace2_delta is not None else None,
                "fold_mic": fold_mic,
                "classification": classification,
                "is_threat": is_threat,
                "evidence_tags": tags,
            }
        )

    # Pairwise 3D Epistatic Contact & Cooperative Coupling Detection
    epistatic_pairs: List[Dict[str, Any]] = []
    synergy_bonus = 0.0
    for i_idx in range(len(mut_details)):
        for j_idx in range(i_idx + 1, len(mut_details)):
            m1 = mut_details[i_idx]
            m2 = mut_details[j_idx]
            pair_set = frozenset({m1["mutation"], m2["mutation"]})
            dist = compute_ca_distance(ca_coords, m1["pos"], m2["pos"])
            if pair_set in KNOWN_EPISTATIC_PAIRS:
                note, bonus = KNOWN_EPISTATIC_PAIRS[pair_set]
                synergy_bonus += bonus
                epistatic_pairs.append(
                    {
                        "pair": f"{m1['mutation']} + {m2['mutation']}",
                        "ca_distance_angstrom": round(dist, 2) if dist is not None else None,
                        "synergy_type": "Cooperative Epistasis",
                        "note": note,
                    }
                )
            elif dist is not None and dist <= 10.0 and (m1["is_threat"] or m2["is_threat"]):
                synergy_bonus += 0.08
                epistatic_pairs.append(
                    {
                        "pair": f"{m1['mutation']} + {m2['mutation']}",
                        "ca_distance_angstrom": round(dist, 2),
                        "synergy_type": "3D Structural Contact (<10Å)",
                        "note": f"Residues separated by {dist:.1f}Å on 3D PDB structure; local conformational coupling likely.",
                    }
                )

    epistatic_synergy_score = round(min(1.0, epistatic_delta * 0.35 + synergy_bonus), 3)

    if not mut_details:
        strain_threat = 0.0
        strain_viability = 100.0
        verdict = "WILD_TYPE_REFERENCE"
        is_strain_threat = False
        escape_fraction = 0.0
        viability_factor = 1.0
        max_fold_mic = 1.0
    else:
        threat_muts = [m for m in mut_details if m["is_threat"]]
        deleterious_muts = [m for m in mut_details if m["classification"] == "DELETERIOUS_DECOY"]
        top_escape = max(escape_scores)
        mean_top3 = float(np.mean(sorted(escape_scores, reverse=True)[:3]))
        min_viab = min(viability_scores)
        mean_viab = float(np.mean(viability_scores))

        # If strain carries a lethal/deleterious mutation without compensatory epistasis, penalize strain viability
        if deleterious_muts and not epistatic_pairs:
            strain_viability = round(min_viab, 1)
            strain_threat = round(min(35.0, mean_top3 * (strain_viability / 100.0)), 1)
        else:
            strain_viability = round(min(99.0, mean_viab + epistatic_synergy_score * 14.0), 1)
            raw_strain_threat = 0.50 * top_escape + 0.35 * mean_top3 + 15.0 * epistatic_synergy_score + (6.0 if has_tropism_driver else 0.0)
            strain_threat = round(min(99.5, raw_strain_threat), 1)

        if len(threat_muts) >= 1 and strain_threat >= 56.0 and strain_viability >= 42.0:
            verdict = "HIGH_THREAT"
            is_strain_threat = True
        elif len(threat_muts) >= 1 and strain_threat >= 42.0 and strain_viability >= 42.0:
            verdict = "MODERATE_WATCH"
            is_strain_threat = True
        elif deleterious_muts:
            verdict = "DELETERIOUS_DECOY"
            is_strain_threat = False
        else:
            verdict = "NEUTRAL_DECOY"
            is_strain_threat = False

        escape_fraction = round(min(0.96, max(0.05, (strain_threat / 100.0) * 0.92)), 3)
        viability_factor = round(max(0.25, min(1.35, (strain_viability / 75.0))), 3)
        max_fold_mic = max(fold_mics)

    return {
        "mutations": mut_details,
        "mutation_count": len(mut_details),
        "threat_mutation_count": sum(1 for m in mut_details if m["is_threat"]),
        "strain_threat_score": strain_threat,
        "strain_viability_score": strain_viability,
        "strain_verdict": verdict,
        "is_threat": is_strain_threat,
        "epistatic_synergy_score": epistatic_synergy_score,
        "epistatic_delta_esm2": round(epistatic_delta, 4),
        "epistatic_pairs": epistatic_pairs,
        "ode_preset": {
            "escape_fraction": escape_fraction,
            "viability_factor": viability_factor,
            "fold_mic": max_fold_mic,
        },
    }


def get_top_mutations(
    pathogen_id: str, limit: int = 120, domain_filter: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Return top ranked mutations from EVEscape datasets for the interactive explorer."""
    df = load_pathogen_mutations_df(pathogen_id).dropna(subset=["evescape"]).copy()
    if domain_filter:
        for dom in PATHOGEN_REGISTRY[pathogen_id].get("domains", []):
            if dom["name"].lower() == domain_filter.lower():
                df = df[(df["i"] >= dom["start"]) & (df["i"] <= dom["end"])]
                break

    df = df.sort_values("evescape", ascending=False).head(limit)
    out: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        fit = float(row["fitness_eve"]) if not _is_nan(row.get("fitness_eve")) else -5.0
        acc = float(row["accessibility_wcn"]) if not _is_nan(row.get("accessibility_wcn")) else 0.0
        ev = float(row["evescape"])
        viab = round(100.0 * _sigmoid(0.35 * (fit + 6.5)), 1)
        esc = round(100.0 * _sigmoid((ev + 1.4) * 1.5), 1)
        out.append(
            {
                "mutation": f"{row['wt']}{int(row['i'])}{row['mut']}",
                "pos": int(row["i"]),
                "wt": str(row["wt"]),
                "mut": str(row["mut"]),
                "evescape": round(ev, 4),
                "fitness_eve": round(fit, 3),
                "accessibility_wcn": round(acc, 3),
                "viability_score": viab,
                "escape_risk": esc,
                "voc_mut": bool(row["voc_mut"]) if "voc_mut" in row and not _is_nan(row["voc_mut"]) else False,
                "dms_escape": bool(row["is_escape_experiment_bloom"])
                if "is_escape_experiment_bloom" in row and not _is_nan(row["is_escape_experiment_bloom"])
                else (
                    bool(row["is_escape_experiment"])
                    if "is_escape_experiment" in row and not _is_nan(row["is_escape_experiment"])
                    else False
                ),
            }
        )
    return out
