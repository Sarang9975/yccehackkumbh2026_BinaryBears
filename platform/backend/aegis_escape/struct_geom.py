"""Exact 3D Cryo-EM Structural Geometry, Half-Sphere Exposure, N-Glycosylation & Pocket Graph Features."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aegis_escape.pdb_align import align_pdb_chains_to_wt

# Kyte-Doolittle hydropathy, charge at pH 7.4, residue volume (A^3, Zamyatnin 1972)
AA_VOLUME: Dict[str, float] = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}
AA_CHARGE: Dict[str, float] = {
    "K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0,
}
AA_AROMATIC = set("FWY")
AA_POLAR = set("STNQCY")


def _extract_chain_geometry(
    pdb_path: Path,
    chains: Sequence[str],
    target_chains: Sequence[str],
    wt_seq: Optional[str] = None,
) -> Dict[int, Dict[str, float]]:
    """Compute exact 3D geometric features per canonical residue index on target_chains inside full trimer context."""
    chain_set = set(chains)
    target_set = set(target_chains)
    wt_align = align_pdb_chains_to_wt(pdb_path, target_chains, wt_seq) if wt_seq is not None else None

    # Collect N, CA, C, CB coords and B-factors
    atoms_by_ch_res: Dict[Tuple[str, int, str], Dict[str, object]] = {}
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            if ch not in chain_set:
                continue
            altloc = line[16]
            if altloc not in (" ", "A", "1"):
                continue
            aname = line[12:16].strip()
            if aname not in ("N", "CA", "C", "CB"):
                continue
            try:
                rs = int(line[22:26])
                ic = line[26].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                bf = float(line[60:66]) if len(line) >= 66 else 0.0
            except ValueError:
                continue
            rec = atoms_by_ch_res.setdefault((ch, rs, ic), {"bf": bf})
            if aname not in rec:
                rec[aname] = np.array([x, y, z], dtype=np.float64)
            if aname == "CA":
                rec["bf"] = bf

    # Flatten all CA coords in the full assembly
    all_ch: List[str] = []
    all_rs: List[int] = []
    all_ca: List[np.ndarray] = []
    all_cb: List[np.ndarray] = []
    all_bf: List[float] = []
    for (ch, rs, ic), rec in atoms_by_ch_res.items():
        if "CA" not in rec:
            continue
        cpos = wt_align.get((ch, rs, ic), -1) if (wt_align is not None and ch in target_set) else rs
        ca = rec["CA"]  # type: ignore
        if "CB" in rec:
            cb_vec = rec["CB"] - ca  # type: ignore
        elif "N" in rec and "C" in rec:
            # Virtual CB direction (standard bisector approximation)
            u = rec["N"] - ca  # type: ignore
            v = rec["C"] - ca  # type: ignore
            bis = -(u / (np.linalg.norm(u) + 1e-8) + v / (np.linalg.norm(v) + 1e-8))
            cb_vec = bis
        else:
            cb_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        nrm = float(np.linalg.norm(cb_vec))
        cb_dir = cb_vec / nrm if nrm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        all_ch.append(ch)
        all_rs.append(cpos)
        all_ca.append(ca)
        all_cb.append(cb_dir)
        all_bf.append(float(rec["bf"]))

    if not all_ca:
        return {}

    ca_mat = np.vstack(all_ca)  # (N, 3)
    cb_mat = np.vstack(all_cb)  # (N, 3)
    ch_arr = np.array(all_ch)
    bf_arr = np.array(all_bf, dtype=np.float64)
    bf_mean = float(np.mean(bf_arr))
    bf_std = float(np.std(bf_arr)) + 1e-6
    bf_z = (bf_arr - bf_mean) / bf_std

    # Pairwise squared distances (fast BLAS for N <= ~3500)
    diffs = ca_mat[:, None, :] - ca_mat[None, :, :]  # (N, N, 3)
    d2 = np.sum(diffs * diffs, axis=-1)
    d = np.sqrt(np.maximum(d2, 0.0))

    acc: Dict[int, Dict[str, List[float]]] = {}
    for i in range(len(all_rs)):
        ch_i = ch_arr[i]
        if ch_i not in target_set or all_rs[i] < 1:
            continue
        rs_i = all_rs[i]
        same_ch = (ch_arr == ch_i)
        not_self = np.arange(len(all_rs)) != i
        other_ch = ~same_ch

        di = d[i]
        d2i = d2[i]

        # WCN (inverse squared distance) - full trimer vs intra-chain
        inv_d2 = np.zeros_like(d2i)
        valid = not_self & (d2i > 1e-2)
        inv_d2[valid] = 1.0 / d2i[valid]
        wcn_trimer = float(np.sum(inv_d2))
        wcn_intra = float(np.sum(inv_d2 * same_ch))

        # Half-Sphere Exposure (HSE-up within 13A along CA->CB vector)
        nbr_mask = valid & (di <= 13.0)
        if np.any(nbr_mask):
            # Vector from i to neighbor j = ca[j] - ca[i] = -diffs[i, j]
            vecs = -diffs[i, nbr_mask]
            dots = vecs @ cb_mat[i]
            hse_up = float(np.sum(dots >= 0.0))
            hse_down = float(np.sum(dots < 0.0))
            hse_ratio = hse_up / max(hse_up + hse_down, 1.0)
        else:
            hse_up, hse_down, hse_ratio = 0.0, 0.0, 0.5

        cn_8 = float(np.sum(valid & (di <= 8.0)))
        cn_12 = float(np.sum(valid & (di <= 12.0)))
        inter_min = float(np.min(di[other_ch])) if np.any(other_ch) else 50.0
        inter_cn10 = float(np.sum(other_ch & (di <= 10.0)))

        b = acc.setdefault(rs_i, {})
        for k, v in (
            ("wcn_trimer", wcn_trimer),
            ("wcn_intra", wcn_intra),
            ("hse_up", hse_up),
            ("hse_down", hse_down),
            ("hse_ratio", hse_ratio),
            ("cn_8", cn_8),
            ("cn_12", cn_12),
            ("inter_min_dist", min(inter_min, 50.0)),
            ("inter_cn10", inter_cn10),
            ("bfactor_z", float(bf_z[i])),
        ):
            b.setdefault(k, []).append(v)

    return {
        rs: {k: float(np.mean(vs)) for k, vs in b.items()}
        for rs, b in acc.items()
    }


def extract_ca_coords(
    pdb_path: Path,
    chains: Sequence[str],
    wt_seq: Optional[str] = None,
) -> Dict[int, np.ndarray]:
    if isinstance(chains, str):
        chains = [chains]
    chain_set = set(chains)
    wt_align = align_pdb_chains_to_wt(pdb_path, list(chains), wt_seq) if wt_seq is not None else None
    coords: Dict[int, np.ndarray] = {}
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[21] in chain_set and line[12:16].strip() == "CA":
                if line[16] not in (" ", "A", "1"):
                    continue
                try:
                    ch = line[21]
                    rs = int(line[22:26])
                    ic = line[26].strip()
                    cpos = wt_align.get((ch, rs, ic), -1) if wt_align is not None else rs
                    if cpos >= 1 and cpos not in coords:
                        coords[cpos] = np.array(
                            [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64
                        )
                except ValueError:
                    continue
    return coords


def build_rbf_contact_aggregation(
    positions: Sequence[int],
    node_features: np.ndarray,
    ca_coords: Dict[int, np.ndarray],
    cutoff: float = 12.0,
    sigma: float = 6.0,
) -> np.ndarray:
    """3D Geometric Message-Passing Aggregation (Gaussian RBF-weighted mean over spatial pocket).

    For each residue i with 3D coordinate in ca_coords, computes weighted average of
    neighbor features j != i within `cutoff` Angstroms. Falls back to sequence window
    (|i - j| <= 2) when 3D coords are missing.
    """
    n, d = node_features.shape
    out = np.copy(node_features)
    pos_arr = np.array(positions, dtype=np.int32)
    has_coord = np.array([int(p) in ca_coords for p in pos_arr], dtype=bool)
    coords = np.zeros((n, 3), dtype=np.float64)
    for idx, p in enumerate(pos_arr):
        if has_coord[idx]:
            coords[idx] = ca_coords[int(p)]

    for i in range(n):
        if has_coord[i]:
            dists = np.linalg.norm(coords - coords[i], axis=1)
            mask = has_coord & (dists <= cutoff) & (dists > 1e-3)
            if np.any(mask):
                w = np.exp(-0.5 * (dists[mask] / sigma) ** 2)
                w = w / (np.sum(w) + 1e-12)
                out[i] = w @ node_features[mask]
                continue
        # Sequence-local fallback for disordered loops missing from crystal
        seq_d = np.abs(pos_arr - pos_arr[i])
        smask = (seq_d > 0) & (seq_d <= 3)
        if np.any(smask):
            w = 1.0 / seq_d[smask].astype(np.float64)
            w = w / np.sum(w)
            out[i] = w @ node_features[smask]
    return out


def compute_glycosylation_delta(wt_seq: str, pos_1idx: int, mut_aa: str) -> Tuple[float, float]:
    """Detect gain/loss of N-linked glycosylation sequon (N-X-[S/T], X != P).

    Returns (glycan_gain, glycan_loss) in {0.0, 1.0}.
    """
    n = len(wt_seq)
    if pos_1idx < 1 or pos_1idx > n:
        return 0.0, 0.0

    def _is_sequon(seq: str, start0: int) -> bool:
        if start0 < 0 or start0 + 2 >= len(seq):
            return False
        return seq[start0] == "N" and seq[start0 + 1] != "P" and seq[start0 + 2] in ("S", "T")

    idx0 = pos_1idx - 1
    mut_list = list(wt_seq)
    mut_list[idx0] = mut_aa
    mut_seq = "".join(mut_list)

    gain = 0.0
    loss = 0.0
    for s0 in (idx0 - 2, idx0 - 1, idx0):
        w_sq = _is_sequon(wt_seq, s0)
        m_sq = _is_sequon(mut_seq, s0)
        if not w_sq and m_sq:
            gain = 1.0
        elif w_sq and not m_sq:
            loss = 1.0
    return gain, loss


def compute_biophys_deltas(wt_aa: str, mut_aa: str) -> Dict[str, float]:
    vol_d = AA_VOLUME.get(mut_aa, 130.0) - AA_VOLUME.get(wt_aa, 130.0)
    chg_d = AA_CHARGE.get(mut_aa, 0.0) - AA_CHARGE.get(wt_aa, 0.0)
    pro_gly = 1.0 if ((wt_aa in "PG") != (mut_aa in "PG")) else 0.0
    arom_shift = 1.0 if ((wt_aa in AA_AROMATIC) != (mut_aa in AA_AROMATIC)) else 0.0
    polar_shift = 1.0 if ((wt_aa in AA_POLAR) != (mut_aa in AA_POLAR)) else 0.0
    return {
        "vol_diff": vol_d / 100.0,
        "abs_vol_diff": abs(vol_d) / 100.0,
        "chg_diff": chg_d,
        "abs_chg_diff": abs(chg_d),
        "pro_gly_shift": pro_gly,
        "arom_shift": arom_shift,
        "polar_shift": polar_shift,
    }
