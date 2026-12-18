"""Exact PDB-chain-to-canonical-WT-sequence alignment utility.

Handles both 1-to-1 numbered PDBs (e.g. SARS-CoV-2 Spike 6VXX/6VYB/7BNN/7CAB)
and offset/insertion-coded viral complexes (e.g. Influenza H1 1RVX HA1/HA2 chains A/B
and HIV-1 BG505 Env 5FYL/7TFO gp120/gp41 chains X/A).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from Bio.Align import PairwiseAligner

AA3_TO_1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def extract_pdb_chain_residues(
    pdb_path: Path, chains: Sequence[str]
) -> Dict[str, List[Tuple[int, str, str]]]:
    """Return ordered list of (resseq, icode, aa1) for CA-bearing residues per chain."""
    chain_set = set(chains)
    seen: Dict[str, Dict[Tuple[int, str], str]] = {ch: {} for ch in chains}
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            if ch not in chain_set:
                continue
            if line[12:16].strip() != "CA":
                continue
            if line[16] not in (" ", "A", "1"):
                continue
            try:
                resseq = int(line[22:26])
                icode = line[26].strip()
                resn = line[17:20].strip().upper()
            except ValueError:
                continue
            key = (resseq, icode)
            if key not in seen[ch]:
                seen[ch][key] = AA3_TO_1.get(resn, "X")

    out: Dict[str, List[Tuple[int, str, str]]] = {}
    for ch in chains:
        keys = sorted(seen[ch].keys(), key=lambda k: (k[0], k[1]))
        out[ch] = [(rs, ic, seen[ch][(rs, ic)]) for rs, ic in keys]
    return out


def align_pdb_chains_to_wt(
    pdb_path: Path,
    target_chains: Sequence[str],
    wt_seq: str,
) -> Dict[Tuple[str, int, str], int]:
    """Map (chain, pdb_resseq, icode) -> 1-based canonical WT sequence position.

    Uses direct resseq mapping if >=85% of CA residues match wt_seq[resseq-1],
    otherwise performs semiglobal pairwise alignment per chain.
    """
    chain_res = extract_pdb_chain_residues(pdb_path, target_chains)
    mapping: Dict[Tuple[str, int, str], int] = {}
    n_wt = len(wt_seq)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 3.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -8.0
    aligner.extend_gap_score = -0.5
    # Free end gaps on the query (PDB chain is a subsequence/domain of full WT)
    aligner.end_gap_score = 0.0

    for ch in target_chains:
        residues = chain_res.get(ch, [])
        if not residues:
            continue

        # Fast check for exact 1-based numbering without insertion codes
        direct_matches = 0
        no_icodes = all(ic == "" for _, ic, _ in residues)
        if no_icodes:
            for rs, _ic, aa in residues:
                if 1 <= rs <= n_wt and wt_seq[rs - 1] == aa:
                    direct_matches += 1
        if no_icodes and direct_matches / max(len(residues), 1) >= 0.85:
            for rs, ic, _aa in residues:
                if 1 <= rs <= n_wt:
                    mapping[(ch, rs, ic)] = rs
            continue

        # Semiglobal alignment of chain sequence onto canonical WT sequence
        pdb_seq = "".join(aa if aa in AA20 else "X" for _, _, aa in residues)
        aln = aligner.align(wt_seq, pdb_seq)[0]
        wt_blocks, pdb_blocks = aln.aligned
        for (ws, we), (ps, pe) in zip(wt_blocks, pdb_blocks):
            length = min(we - ws, pe - ps)
            for k in range(length):
                rs, ic, _aa = residues[ps + k]
                mapping[(ch, rs, ic)] = int(ws + k + 1)

    return mapping
