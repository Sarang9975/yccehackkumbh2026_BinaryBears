"""Host Entry & 5-Organ Receptor Tropism Mapper (HPA v23 / GTEx v8 baseline reference table)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from data_loader import get_mutation_lookup, get_wt_sequence

ORGAN_LABELS: Dict[str, str] = {
    "nasal": "Upper Airway / Nasopharynx",
    "lung": "Pulmonary / Alveolar Lungs",
    "gut": "GI Tract / Small Intestine",
    "cns": "CNS / Olfactory & Brain",
    "liver": "Hepatic / Liver & Biliary",
}

# Reference baseline human tissue receptor expression (normalized Transcripts Per Million, nTPM)
# Curated from Human Protein Atlas (HPA v23) & GTEx v8 consensus baseline tissue profiles.
# Note: Derived pathogen tropism indices computed below are heuristic computational models
# intended for research exploration and require experimental validation.
HPA_GTEX_RECEPTOR_TABLE: Dict[str, Dict[str, float]] = {
    "nasal": {
        "ACE2": 28.4,
        "TMPRSS2": 52.0,
        "CTSL": 48.5,
        "FURIN": 42.0,
        "NRP1": 31.2,
        "ST6GAL1": 74.0,
        "ST3GAL4": 22.0,
        "CD4": 14.0,
        "CCR5": 18.0,
        "CXCR4": 26.0,
        "DAG1": 34.0,
        "EFNB2": 28.0,
        "TLR2": 24.0,
    },
    "lung": {
        "ACE2": 18.2,
        "TMPRSS2": 64.5,
        "CTSL": 42.1,
        "FURIN": 55.4,
        "NRP1": 49.0,
        "ST6GAL1": 38.0,
        "ST3GAL4": 68.0,
        "CD4": 36.0,
        "CCR5": 42.0,
        "CXCR4": 48.0,
        "DAG1": 44.0,
        "EFNB2": 62.0,
        "TLR2": 82.0,
    },
    "gut": {
        "ACE2": 114.6,
        "TMPRSS2": 71.2,
        "CTSL": 31.8,
        "FURIN": 39.5,
        "NRP1": 24.0,
        "ST6GAL1": 46.0,
        "ST3GAL4": 54.0,
        "CD4": 28.0,
        "CCR5": 35.0,
        "CXCR4": 32.0,
        "DAG1": 52.0,
        "EFNB2": 36.0,
        "TLR2": 31.0,
    },
    "cns": {
        "ACE2": 4.8,
        "TMPRSS2": 3.4,
        "CTSL": 38.0,
        "FURIN": 29.0,
        "NRP1": 58.6,
        "ST6GAL1": 19.0,
        "ST3GAL4": 16.0,
        "CD4": 12.0,
        "CCR5": 22.0,
        "CXCR4": 61.0,
        "DAG1": 64.0,
        "EFNB2": 74.0,
        "TLR2": 18.0,
    },
    "liver": {
        "ACE2": 9.5,
        "TMPRSS2": 18.0,
        "CTSL": 52.4,
        "FURIN": 79.2,
        "NRP1": 26.5,
        "ST6GAL1": 62.0,
        "ST3GAL4": 28.0,
        "CD4": 19.0,
        "CCR5": 24.0,
        "CXCR4": 21.0,
        "DAG1": 48.0,
        "EFNB2": 32.0,
        "TLR2": 46.0,
    },
}


def _compute_furin_charge(seq: str, start_1idx: int, end_1idx: int) -> float:
    """Compute approximate net electrostatic charge at physiological pH over a 1-indexed motif window."""
    sub = seq[max(0, start_1idx - 1) : min(len(seq), end_1idx)].upper()
    charge = 0.0
    for aa in sub:
        if aa in {"R", "K"}:
            charge += 1.0
        elif aa == "H":
            charge += 0.5
        elif aa in {"D", "E"}:
            charge -= 1.0
    return round(charge, 2)


def map_organ_tropism(
    pathogen_id: str,
    mutations: List[Tuple[str, int, str]],
    viability_factor: float = 1.0,
) -> Dict[str, Any]:
    """Map pathogen surface/AMR mutations onto 5-organ HPA/GTEx receptor profiles."""
    wt_seq = get_wt_sequence(pathogen_id)
    lookup = get_mutation_lookup(pathogen_id)
    mut_codes = {f"{wt}{pos}{mut}" for wt, pos, mut in mutations}
    mut_positions = {pos for _, pos, _ in mutations}

    # Apply mutations onto a copy of WT sequence for direct sequence motif scoring (e.g. FCS charge)
    mut_seq_list = list(wt_seq)
    for _, pos, mut in mutations:
        if 1 <= pos <= len(mut_seq_list):
            mut_seq_list[pos - 1] = mut
    mut_seq = "".join(mut_seq_list)

    alerts: List[Dict[str, str]] = []

    # Default pathway telemetry
    tmprss2_share = 0.58
    ctsl_share = 0.42
    furin_charge_wt = 0.0
    furin_charge_mut = 0.0
    ace2_delta = 0.0
    receptor_affinity_mult = 1.0

    wt_organs: Dict[str, float] = {}
    mut_organs: Dict[str, float] = {}
    viab_gate = min(1.0, max(0.25, float(viability_factor)))

    if pathogen_id == "sars2_spike":
        # 1. ACE2 affinity delta from Bloom DMS (or RBD RBM contact heuristic)
        rbd_deltas: List[float] = []
        for wt, pos, mut in mutations:
            rec = lookup.get((pos, mut))
            if rec and rec.get("bloom_ace2_binding") is not None and not _is_nan(rec.get("bloom_ace2_binding")):
                rbd_deltas.append(float(rec["bloom_ace2_binding"]))
            elif 437 <= pos <= 508:
                # Unseen RBM contact residue heuristic
                rbd_deltas.append(0.15 if mut in {"R", "K", "Y", "F", "Q"} else -0.05)

        # Known cooperative epistatic ACE2 boosts (e.g. Q498R + N501Y, N460K, K417N+N501Y compensation)
        if {"Q498R", "N501Y"}.issubset(mut_codes):
            rbd_deltas.append(0.95)
            alerts.append({
                "severity": "critical",
                "organ": "nasal",
                "title": "Epistatic ACE2 Affinity Surge (Q498R+N501Y)",
                "detail": "Cooperative salt-bridge network increases ACE2 binding affinity ~3-5x, compensating for escape fitness costs.",
            })
        elif {"K417N", "N501Y"}.issubset(mut_codes):
            rbd_deltas.append(0.45)

        pos_sum = sum(d for d in rbd_deltas if d > 0)
        neg_sum = sum(d for d in rbd_deltas if d < 0)
        # Epistatic saturation prevents large multi-mutant Omicron/XBB constellations from linearly collapsing ACE2
        if {"Q498R", "N501Y"}.issubset(mut_codes) or len(mutations) >= 8:
            neg_effective = 0.55 * math.tanh(abs(neg_sum) / 2.0) * (-1.0)
        else:
            neg_effective = neg_sum
        ace2_delta = round(float(pos_sum + neg_effective), 3)
        receptor_affinity_mult = float(max(0.35, min(2.6, 1.0 + ace2_delta * 0.45)))
        if "D614G" in mut_codes:
            receptor_affinity_mult = min(2.7, receptor_affinity_mult * 1.25)

        # 2. Furin Cleavage Site (675-688) & TMPRSS2 vs CTSL Protease Entry Switch
        furin_charge_wt = _compute_furin_charge(wt_seq, 675, 688)
        furin_charge_mut = _compute_furin_charge(mut_seq, 675, 688)
        furin_delta = furin_charge_mut - furin_charge_wt

        tmprss2_bias = 1.0
        ctsl_bias = 1.0
        if "P681R" in mut_codes:
            tmprss2_bias += 0.48
            ctsl_bias -= 0.12
            alerts.append({
                "severity": "critical",
                "organ": "lung",
                "title": "TMPRSS2 / Alveolar Syncytia Shift (P681R)",
                "detail": "Arginine insertion at S1/S2 polybasic cleavage motif accelerates TMPRSS2-mediated lower-lung fusion.",
            })
        if "P681H" in mut_codes or "N679K" in mut_codes or "H655Y" in mut_codes:
            ctsl_bias += 0.42
            tmprss2_bias -= 0.24
            alerts.append({
                "severity": "warning",
                "organ": "nasal",
                "title": "Endosomal Cathepsin-L Upper-Airway Switch",
                "detail": "S1/S2 & H655Y mutations shift entry away from alveolar TMPRSS2 toward endosomal CTSL, amplifying nasal replication.",
            })

        if furin_delta > 0 and "P681R" not in mut_codes and not ({"P681H", "N679K"} & mut_codes):
            tmprss2_bias += 0.22 * furin_delta

        # NRP1 / BBB neurotropism enhancement via Furin CendR motif or R346T/NTD remodeling
        nrp1_boost = 1.0 + (0.28 if furin_delta > 0 else 0.0) + (0.18 if "R346T" in mut_codes or "K444T" in mut_codes else 0.0)
        tmprss2_share = round(tmprss2_bias / (tmprss2_bias + ctsl_bias), 3)
        ctsl_share = round(1.0 - tmprss2_share, 3)

        for organ, prof in HPA_GTEX_RECEPTOR_TABLE.items():
            # WT baseline tropism score (0-100)
            ace2_n = prof["ACE2"] / 120.0
            tmprss2_n = prof["TMPRSS2"] / 75.0
            ctsl_n = prof["CTSL"] / 60.0
            furin_n = prof["FURIN"] / 85.0
            nrp1_n = prof["NRP1"] / 65.0

            if organ == "nasal":
                wt_raw = 58.0 * (0.45 * ace2_n + 0.30 * ctsl_n + 0.25 * tmprss2_n) + 42.0
                mut_raw = wt_raw * (0.55 + 0.45 * receptor_affinity_mult) * (0.65 + 0.35 * ctsl_bias) * (0.8 + 0.2 * tmprss2_bias)
            elif organ == "lung":
                wt_raw = 56.0 * (0.30 * ace2_n + 0.50 * tmprss2_n + 0.20 * furin_n) + 34.0
                mut_raw = wt_raw * (0.55 + 0.45 * receptor_affinity_mult) * (0.45 + 0.55 * tmprss2_bias) * (0.85 + 0.15 * ctsl_bias)
            elif organ == "gut":
                wt_raw = 60.0 * (0.55 * ace2_n + 0.35 * tmprss2_n + 0.10 * ctsl_n) + 18.0
                mut_raw = wt_raw * (0.50 + 0.50 * receptor_affinity_mult) * (0.65 + 0.35 * tmprss2_bias)
            elif organ == "cns":
                wt_raw = 30.0 * (0.15 * ace2_n + 0.50 * nrp1_n + 0.35 * ctsl_n) + 10.0
                mut_raw = wt_raw * (0.60 + 0.40 * receptor_affinity_mult) * nrp1_boost * (0.75 + 0.25 * ctsl_bias)
            else:  # liver
                wt_raw = 34.0 * (0.20 * ace2_n + 0.50 * furin_n + 0.30 * ctsl_n) + 12.0
                mut_raw = wt_raw * (0.65 + 0.35 * receptor_affinity_mult) * (1.0 + 0.10 * max(0.0, furin_delta))

            wt_organs[organ] = round(min(98.0, max(5.0, wt_raw)), 1)
            mut_val = wt_organs[organ] if not mutations else mut_raw * (0.35 + 0.65 * viab_gate)
            mut_organs[organ] = round(min(99.0, max(4.0, mut_val)), 1)

    elif pathogen_id == "flu_h1":
        # Alpha-2,6 (ST6GAL1, Nasal) vs Alpha-2,3 (ST3GAL4, Lung/Gut) receptor shift
        st6_mult = 1.0 + (0.35 if any(p in mut_positions for p in {158, 190, 222, 225, 226}) else 0.0)
        st3_mult = 1.0 + (0.45 if any(p in mut_positions for p in {226, 228, 158}) else 0.0)
        receptor_affinity_mult = round(0.5 * (st6_mult + st3_mult), 2)
        if st3_mult > 1.1:
            alerts.append({
                "severity": "critical",
                "organ": "lung",
                "title": "Avian-Like Alpha-2,3 Sialic Acid Shift",
                "detail": "HA RBS mutation increases affinity for deep alveolar ST3GAL4 receptors, elevating viral pneumonia risk.",
            })
        for organ, prof in HPA_GTEX_RECEPTOR_TABLE.items():
            wt_raw = 40.0 + 0.55 * prof["ST6GAL1"] + 0.35 * prof["ST3GAL4"]
            if not mutations:
                mut_raw = wt_raw
            elif organ == "nasal":
                mut_raw = wt_raw * st6_mult
            elif organ in {"lung", "gut"}:
                mut_raw = wt_raw * st3_mult
            else:
                mut_raw = wt_raw * 0.90
            wt_organs[organ] = round(min(95.0, wt_raw), 1)
            mut_val = wt_organs[organ] if not mutations else mut_raw * (0.35 + 0.65 * viab_gate)
            mut_organs[organ] = round(min(98.0, max(4.0, mut_val)), 1)

    elif pathogen_id == "hiv_env":
        # V3 loop CCR5 -> CXCR4 coreceptor tropism switch (CNS & systemic T-cell depletion)
        has_v3_switch = any(300 <= p <= 331 for p in mut_positions)
        x4_shift = 1.45 if has_v3_switch else 0.0
        r5_shift = 0.85 if has_v3_switch else 1.0
        receptor_affinity_mult = round(max(1.45 if has_v3_switch else 1.0, r5_shift), 2)
        if has_v3_switch:
            alerts.append({
                "severity": "critical",
                "organ": "cns",
                "title": "CCR5 → CXCR4 Coreceptor Switch",
                "detail": "V3 loop charge elevation enables CXCR4-mediated neuroinvasion and rapid CD4+ T-cell tropism expansion.",
            })
        for organ, prof in HPA_GTEX_RECEPTOR_TABLE.items():
            wt_raw = 20.0 + 0.6 * prof["CCR5"] + 0.3 * prof["CD4"]
            if has_v3_switch:
                mut_raw = 20.0 + 0.5 * prof["CCR5"] * r5_shift + 0.6 * prof["CXCR4"] * x4_shift
            else:
                mut_raw = wt_raw
            wt_organs[organ] = round(min(95.0, wt_raw), 1)
            mut_val = wt_organs[organ] if not mutations else mut_raw * (0.35 + 0.65 * viab_gate)
            mut_organs[organ] = round(min(98.0, max(4.0, mut_val)), 1)

    elif pathogen_id in {"lassa_gp", "nipah_g"}:
        rec_key = "DAG1" if pathogen_id == "lassa_gp" else "EFNB2"
        boost = 1.0 + 0.14 * min(3, len(mutations))
        receptor_affinity_mult = round(boost, 2)
        for organ, prof in HPA_GTEX_RECEPTOR_TABLE.items():
            wt_raw = 18.0 + 0.95 * prof[rec_key] + 0.18 * prof["CTSL"]
            mut_raw = wt_raw * boost if mutations else wt_raw
            wt_organs[organ] = round(min(95.0, wt_raw), 1)
            mut_val = wt_organs[organ] if not mutations else mut_raw * (0.35 + 0.65 * viab_gate)
            mut_organs[organ] = round(min(98.0, max(4.0, mut_val)), 1)

    else:  # mtb_rpob_amr
        # Mtb primarily colonizes alveolar macrophages (TLR2 high) with systemic dissemination under resistance
        rrdr_hit = any(426 <= p <= 452 for p in mut_positions)
        receptor_affinity_mult = 1.15 if rrdr_hit else 1.0
        tmprss2_share = 0.0
        ctsl_share = 1.0
        if rrdr_hit:
            alerts.append({
                "severity": "critical",
                "organ": "lung",
                "title": "RRDR Rifampicin-Resistance Alveolar Persistence",
                "detail": "RpoB RRDR mutation maintains macrophage TLR2 niche survival under Rifampicin selection pressure.",
            })
        for organ, prof in HPA_GTEX_RECEPTOR_TABLE.items():
            wt_raw = 14.0 + 0.85 * prof["TLR2"]
            mut_raw = wt_raw * (1.22 if rrdr_hit and organ in {"lung", "liver", "cns"} else 1.0)
            wt_organs[organ] = round(min(96.0, wt_raw), 1)
            mut_val = wt_organs[organ] if not mutations else mut_raw * (0.35 + 0.65 * viab_gate)
            mut_organs[organ] = round(min(98.0, max(4.0, mut_val)), 1)

    organs_payload = []
    for organ in ["nasal", "lung", "gut", "cns", "liver"]:
        wt_s = wt_organs[organ]
        mut_s = mut_organs[organ]
        delta_pct = round(((mut_s - wt_s) / max(wt_s, 1e-6)) * 100.0, 1)
        if delta_pct >= 15.0 and organ in {"cns", "lung", "nasal"} and not any(a["organ"] == organ for a in alerts):
            alerts.append({
                "severity": "warning" if delta_pct < 30 else "critical",
                "organ": organ,
                "title": f"{ORGAN_LABELS[organ]} Tropism Expansion (+{delta_pct}%)",
                "detail": f"Receptor co-expression and entry gate shifts elevate predicted {organ.upper()} susceptibility.",
            })
        organs_payload.append(
            {
                "organ": organ,
                "label": ORGAN_LABELS[organ],
                "wt_score": wt_s,
                "mutant_score": mut_s,
                "delta_pct": delta_pct,
                "receptors": HPA_GTEX_RECEPTOR_TABLE[organ],
            }
        )

    return {
        "pathogen": pathogen_id,
        "organs": organs_payload,
        "pathway_profile": {
            "tmprss2_share": tmprss2_share,
            "ctsl_share": ctsl_share,
            "furin_charge_wt": furin_charge_wt,
            "furin_charge_mut": furin_charge_mut,
            "furin_charge_delta": round(furin_charge_mut - furin_charge_wt, 2),
            "ace2_delta_log10_kd": ace2_delta,
            "receptor_affinity_mult": round(receptor_affinity_mult, 3),
        },
        "tropism_alerts": alerts,
    }


def _is_nan(val: Any) -> bool:
    try:
        return val is None or (isinstance(val, float) and val != val)
    except Exception:
        return True
