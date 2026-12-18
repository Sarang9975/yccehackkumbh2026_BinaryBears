"""ProteinMPNN Multi-Conformation Inverse-Folding Engine (dauparas/ProteinMPNN, Science 2022).

Computes backbone-conditioned log-likelihood ratios:
    LLR(mut | 3D_trimer) = log P(mut | backbone_conf, other_chains) - log P(wt | backbone_conf, other_chains)
and inverse-folding Shannon entropy across multiple conformational states (e.g. closed 6VXX,
open 6VYB, D614G 7BNN, complex 7CAB for SARS-CoV-2 Spike; dual Env trimers 5FYL/7TFO for HIV).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parent.parent
MPNN_DIR = BACKEND_DIR / "models_ext" / "protein_mpnn"
if str(MPNN_DIR) not in sys.path:
    sys.path.insert(0, str(MPNN_DIR))

from protein_mpnn_utils import ProteinMPNN, tied_featurize  # type: ignore
from aegis_escape.pdb_align import align_pdb_chains_to_wt

MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
DEFAULT_CACHE_PATH = BACKEND_DIR.parent / "cache" / "protein_mpnn_mc_cache.json"


def parse_pdb_for_mpnn(
    pdb_path: Path, chains: Sequence[str]
) -> Tuple[Dict, Dict[str, List[Tuple[int, str]]]]:
    """Parse PDB N, CA, C, O coordinates for ProteinMPNN, tracking exact (resseq, icode).

    Returns:
        (protein_dict, chain_reskeys) where chain_reskeys[ch][idx] is (resseq, icode).
    """
    chain_set = set(chains)
    raw_res: Dict[str, Dict[Tuple[int, str], Dict[str, object]]] = {ch: {} for ch in chains}

    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            if ch not in chain_set:
                continue
            atom_name = line[12:16].strip()
            if atom_name not in ("N", "CA", "C", "O"):
                continue
            altloc = line[16]
            if altloc not in (" ", "A", "1"):
                continue
            try:
                resseq = int(line[22:26])
                icode = line[26].strip()
                resn = line[17:20].strip().upper()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            aa = AA3_TO_1.get(resn, "X")
            key = (resseq, icode)
            entry = raw_res[ch].setdefault(key, {"aa": aa, "atoms": {}})
            atoms: Dict[str, List[float]] = entry["atoms"]  # type: ignore
            if atom_name not in atoms:
                atoms[atom_name] = [x, y, z]

    protein_dict: Dict = {"name": pdb_path.stem}
    chain_reskeys: Dict[str, List[Tuple[int, str]]] = {}
    full_seq_parts: List[str] = []

    for ch in chains:
        ordered_keys = sorted(raw_res[ch].keys(), key=lambda k: (k[0], k[1]))
        # Keep only residues that have at least CA (missing backbone atoms set to NaN for MPNN mask)
        seq_chars: List[str] = []
        n_list, ca_list, c_list, o_list = [], [], [], []
        reskeys: List[Tuple[int, str]] = []
        for (resseq, icode) in ordered_keys:
            entry = raw_res[ch][(resseq, icode)]
            atoms: Dict[str, List[float]] = entry["atoms"]  # type: ignore
            if "CA" not in atoms:
                continue
            aa = str(entry["aa"])
            seq_chars.append(aa if aa in AA20 else "X")
            reskeys.append((resseq, icode))
            n_list.append(atoms.get("N", [np.nan, np.nan, np.nan]))
            ca_list.append(atoms.get("CA", [np.nan, np.nan, np.nan]))
            c_list.append(atoms.get("C", [np.nan, np.nan, np.nan]))
            o_list.append(atoms.get("O", [np.nan, np.nan, np.nan]))

        seq_str = "".join(seq_chars)
        protein_dict[f"seq_chain_{ch}"] = seq_str
        protein_dict[f"coords_chain_{ch}"] = {
            f"N_chain_{ch}": n_list,
            f"CA_chain_{ch}": ca_list,
            f"C_chain_{ch}": c_list,
            f"O_chain_{ch}": o_list,
        }
        chain_reskeys[ch] = reskeys
        full_seq_parts.append(seq_str)

    protein_dict["seq"] = "".join(full_seq_parts)
    return protein_dict, chain_reskeys


class ProteinMPNNEngine:
    """Wrapper around pretrained dauparas/ProteinMPNN (vanilla & SolubleMPNN) for conditional LLR scoring."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        cache_path: Path = DEFAULT_CACHE_PATH,
        variant: str = "vanilla",
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.variant = variant
        if weights_path is not None:
            self.weights_path = weights_path
        elif variant == "soluble":
            self.weights_path = MPNN_DIR / "soluble_v_48_020.pt"
        else:
            self.weights_path = MPNN_DIR / "v_48_020.pt"
        self.cache_path = cache_path
        self.model: Optional[ProteinMPNN] = None
        self._cache: Dict[str, Dict[str, Dict[str, float]]] = {}
        self._cache_dirty = False
        self._load_cache()
        self._init_model()

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def save_cache(self) -> None:
        if not self._cache_dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        self._cache_dirty = False

    def _init_model(self) -> None:
        ckpt = torch.load(str(self.weights_path), map_location=self.device)
        hidden_dim = 128
        num_layers = 3
        model = ProteinMPNN(
            ca_only=False,
            num_letters=21,
            node_features=hidden_dim,
            edge_features=hidden_dim,
            hidden_dim=hidden_dim,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            augment_eps=0.0,
            k_neighbors=int(ckpt.get("num_edges", 48)),
        )
        model.to(self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self.model = model

    def score_structure(
        self,
        pdb_path: Path,
        chains: Sequence[str],
        target_chains: Sequence[str],
        num_orders: int = 4,
        seed_base: int = 42,
        cache_key: Optional[str] = None,
        wt_seq: Optional[str] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Score conditional log P(aa | 3D_trimer) - log P(wt | 3D_trimer) for target_chains.

        If `wt_seq` is provided, aligns PDB chains onto canonical 1-based WT sequence positions.
        Returns dict keyed by str(pos_1idx) -> {"_entropy": float, "A": llr, ..., "Y": llr, "_wt_lp": float}.
        """
        prefix = "" if self.variant == "vanilla" else f"{self.variant}:"
        ckey = cache_key or f"{prefix}{pdb_path.stem}:{'-'.join(chains)}>{'-'.join(target_chains)}:o{num_orders}"
        if ckey in self._cache:
            return self._cache[ckey]

        assert self.model is not None
        protein_dict, chain_reskeys = parse_pdb_for_mpnn(pdb_path, chains)
        wt_map_align = (
            align_pdb_chains_to_wt(pdb_path, target_chains, wt_seq)
            if wt_seq is not None
            else None
        )
        chain_id_dict = {
            protein_dict["name"]: (list(target_chains), [c for c in chains if c not in target_chains])
        }

        # Build global residue index -> (chain, local_idx, canonical_pos, wt_aa)
        pos_meta: List[Tuple[str, int, int, str]] = []
        # tied_featurize orders masked chains first, then visible chains — match its exact order!
        ordered_chains = list(target_chains) + [c for c in chains if c not in target_chains]
        for ch in ordered_chains:
            seq_ch = protein_dict[f"seq_chain_{ch}"]
            rkeys = chain_reskeys[ch]
            for li, ((rs, ic), aa) in enumerate(zip(rkeys, seq_ch)):
                if wt_map_align is not None and ch in target_chains:
                    cpos = wt_map_align.get((ch, rs, ic), -1)
                    wt_canonical = wt_seq[cpos - 1] if (wt_seq and 1 <= cpos <= len(wt_seq)) else aa
                else:
                    cpos = rs
                    wt_canonical = aa
                pos_meta.append((ch, li, cpos, wt_canonical))

        target_set = set(target_chains)
        with torch.no_grad():
            batch_clones = [protein_dict]
            (
                X, S, mask, lengths, chain_M, chain_encoding_all,
                chain_list_list, visible_list_list, masked_list_list,
                masked_chain_length_list_list, chain_M_pos, omit_AA_mask,
                residue_idx, dihedral_mask, tied_pos_list_of_lists_list,
                pssm_coef, pssm_bias, pssm_log_odds_all, bias_by_res_all, tied_beta,
            ) = tied_featurize(
                batch_clones, self.device, chain_id_dict,
                fixed_position_dict=None, omit_AA_dict=None, tied_positions_dict=None,
                pssm_dict=None, bias_by_res_dict=None, ca_only=False,
            )

            L = S.shape[1]
            log_probs_sum = torch.zeros((L, 21), dtype=torch.float32, device=self.device)
            use_mask = (mask[0] > 0.5).cpu().numpy()

            for oi in range(num_orders):
                gen = torch.Generator(device=self.device).manual_seed(seed_base + oi * 101)
                randn = torch.randn(chain_M.shape, generator=gen, device=self.device)
                lp = self.model(
                    X, S, mask, chain_M * chain_M_pos, residue_idx, chain_encoding_all, randn
                )
                log_probs_sum += lp[0].float()

            avg_lp = (log_probs_sum / float(num_orders)).cpu().numpy()  # (L, 21)

        # Aggregate across target_chains (e.g., trimer A/B/C or specific chain B for 6VYB open RBD-up)
        acc: Dict[int, Dict[str, List[float]]] = {}
        wt_map: Dict[int, str] = {}
        for gi, (ch, _li, rs, wt_aa) in enumerate(pos_meta):
            if ch not in target_set or rs < 1 or wt_aa not in AA20 or gi >= L or not use_mask[gi]:
                continue
            lp_vec = avg_lp[gi, :20]
            # Normalize strictly over the 20 canonical AAs
            lse = float(np.logaddexp.reduce(lp_vec))
            lp20 = lp_vec - lse
            p20 = np.exp(lp20)
            ent = float(-np.sum(p20 * np.log2(np.clip(p20, 1e-12, 1.0))))
            wt_idx = MPNN_ALPHABET.index(wt_aa)
            wt_lp = float(lp20[wt_idx])

            bucket = acc.setdefault(rs, {"_entropy": [], "_wt_lp": []})
            bucket["_entropy"].append(ent)
            bucket["_wt_lp"].append(wt_lp)
            wt_map[rs] = wt_aa
            for ai, aa in enumerate(AA20):
                bucket.setdefault(aa, []).append(float(lp20[ai] - wt_lp))

        out: Dict[str, Dict[str, float]] = {}
        for rs, bucket in acc.items():
            rec: Dict[str, float] = {
                "_entropy": round(float(np.mean(bucket["_entropy"])), 5),
                "_wt_lp": round(float(np.mean(bucket["_wt_lp"])), 5),
            }
            for aa in AA20:
                rec[aa] = round(float(np.mean(bucket[aa])), 5)
            out[str(rs)] = rec

        self._cache[ckey] = out
        self._cache_dirty = True
        self.save_cache()
        return out
