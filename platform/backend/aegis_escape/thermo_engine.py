"""ThermoMPNN Multi-Conformation Thermodynamic Stability (ddG) Engine.

Faithful, zero-dependency pure-PyTorch inference wrapper for Kuhlman-Lab/ThermoMPNN
(Dieckhaus et al., PNAS 2024), transfer-learned from ProteinMPNN + Light Attention
on 776,000 Megascale cDNA proteolysis folding stability (ddG) measurements.

Computes exact folding free-energy change ddG (kcal/mol; positive = destabilizing,
negative = stabilizing) for all 20 canonical substitutions at every resolved residue
across multiple 3D cryo-EM conformational states.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

BACKEND_DIR = Path(__file__).resolve().parent.parent
MPNN_DIR = BACKEND_DIR / "models_ext" / "protein_mpnn"
THERMO_DIR = BACKEND_DIR / "models_ext" / "thermompnn"
for _p in (str(MPNN_DIR), str(THERMO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protein_mpnn_utils import (  # type: ignore
    DecLayer,
    EncLayer,
    ProteinFeatures,
    cat_neighbors_nodes,
    gather_nodes,
    tied_featurize,
)
from aegis_escape.mpnn_engine import AA20, MPNN_ALPHABET, parse_pdb_for_mpnn
from aegis_escape.pdb_align import align_pdb_chains_to_wt

DEFAULT_THERMO_CACHE = BACKEND_DIR.parent / "cache" / "thermompnn_mc_cache.json"


class _LightAttention(nn.Module):
    """Exact LightAttention block from Kuhlman-Lab/ThermoMPNN (Stark et al., 2022)."""

    def __init__(self, embeddings_dim: int = 384, kernel_size: int = 9) -> None:
        super().__init__()
        self.feature_convolution = nn.Conv1d(
            embeddings_dim, embeddings_dim, kernel_size, stride=1, padding=kernel_size // 2
        )
        self.attention_convolution = nn.Conv1d(
            embeddings_dim, embeddings_dim, kernel_size, stride=1, padding=kernel_size // 2
        )
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, D, 1) — matches ThermoMPNN single-site evaluation semantics exactly
        o = self.dropout(self.feature_convolution(x))
        attn = self.attention_convolution(x)
        return (o * self.softmax(attn)).squeeze(-1)


class _ThermoBackboneMPNN(nn.Module):
    """ProteinMPNN backbone matching ThermoMPNN's all-visible hidden representation extraction."""

    def __init__(
        self,
        num_letters: int = 21,
        node_features: int = 128,
        edge_features: int = 128,
        hidden_dim: int = 128,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        vocab: int = 21,
        k_neighbors: int = 48,
    ) -> None:
        super().__init__()
        self.features = ProteinFeatures(
            node_features, edge_features, top_k=k_neighbors, augment_eps=0.0
        )
        self.W_e = nn.Linear(edge_features, hidden_dim, bias=True)
        self.W_s = nn.Embedding(vocab, hidden_dim)
        self.encoder_layers = nn.ModuleList(
            [EncLayer(hidden_dim, hidden_dim * 2, dropout=0.1) for _ in range(num_encoder_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [DecLayer(hidden_dim, hidden_dim * 3, dropout=0.1) for _ in range(num_decoder_layers)]
        )
        self.W_out = nn.Linear(hidden_dim, num_letters, bias=True)

    def forward(
        self,
        X: torch.Tensor,
        S: torch.Tensor,
        mask: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        E, E_idx = self.features(X, mask, residue_idx, chain_encoding_all)
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device)
        h_E = self.W_e(E)

        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        for layer in self.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend)

        h_S = self.W_s(S)
        h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)

        # ThermoMPNN sets order_mask_backward = ones_like(...) so all context residues are visible.
        # Computing mask_bw directly avoids an O(L^3) einsum intermediate on 3,000-aa viral trimers.
        mask_1D = mask.view([mask.size(0), mask.size(1), 1, 1])
        all_hidden: List[torch.Tensor] = []
        for layer in self.decoder_layers:
            h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
            h_ESV = mask_1D * h_ESV
            h_V = layer(h_V, h_ESV, mask)
            all_hidden.append(h_V)

        return list(reversed(all_hidden)), h_S


class _ThermoMPNNNet(nn.Module):
    """Pure-PyTorch ThermoMPNN TransferModel (exact state_dict compatibility)."""

    def __init__(self, k_neighbors: int = 48) -> None:
        super().__init__()
        self.prot_mpnn = _ThermoBackboneMPNN(k_neighbors=k_neighbors)
        self.light_attention = _LightAttention(embeddings_dim=384, kernel_size=9)
        self.both_out = nn.Sequential(
            nn.ReLU(),
            nn.Linear(384, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 21),
        )
        self.ddg_out = nn.Linear(1, 1)

    def forward_all_sites(
        self,
        X: torch.Tensor,
        S: torch.Tensor,
        mask: torch.Tensor,
        residue_idx: torch.Tensor,
        chain_encoding_all: torch.Tensor,
    ) -> torch.Tensor:
        """Predict raw 21-AA thermodynamic energy vector for every residue in one pass: (L, 21)."""
        all_hid, h_S = self.prot_mpnn(X, S, mask, residue_idx, chain_encoding_all)
        # num_final_layers = 2 -> concat last 2 decoder hidden layers + seq embedding = 384 dims
        mpnn_hid = torch.cat(all_hid[:2], dim=-1)  # (1, L, 256)
        lin_in = torch.cat([mpnn_hid[0], h_S[0]], dim=-1)  # (L, 384)
        # Apply LightAttention per site with seq_len=1 (matching official ThermoMPNN training)
        la_out = self.light_attention(lin_in.unsqueeze(-1))  # (L, 384)
        both = self.both_out(la_out).unsqueeze(-1)  # (L, 21, 1)
        ddg_raw = self.ddg_out(both).squeeze(-1)  # (L, 21)
        return ddg_raw


class ThermoMPNNEngine:
    """GPU-accelerated ThermoMPNN ddG scorer across multi-conformation 3D PDBs."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        cache_path: Path = DEFAULT_THERMO_CACHE,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.weights_path = weights_path or (THERMO_DIR / "thermoMPNN_default.pt")
        self.cache_path = cache_path
        self.model: Optional[_ThermoMPNNNet] = None
        self._cache: Dict[str, Dict[str, Dict[str, float]]] = {}
        self._dirty = False
        self._load_cache()
        self._init_model()

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def save_cache(self) -> None:
        if not self._dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        self._dirty = False

    def _init_model(self) -> None:
        ckpt = torch.load(str(self.weights_path), map_location="cpu")
        raw_sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        clean_sd = {
            (k[6:] if k.startswith("model.") else k): v for k, v in raw_sd.items()
        }
        model = _ThermoMPNNNet(k_neighbors=48)
        model.load_state_dict(clean_sd, strict=True)
        model.to(self.device)
        model.eval()
        self.model = model

    def score_structure(
        self,
        pdb_path: Path,
        chains: Sequence[str],
        target_chains: Sequence[str],
        cache_key: Optional[str] = None,
        wt_seq: Optional[str] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Compute exact ThermoMPNN ddG (kcal/mol) for all 20 AAs at every target_chain residue.

        Positive ddG = destabilizing (unfolding); negative ddG = stabilizing.
        Returns dict keyed by str(pos_1idx) -> {"_mean_ddg": float, "_std_ddg": float, "A": ddg, ...}.
        """
        ckey = cache_key or f"thermo:{pdb_path.stem}:{'-'.join(chains)}>{'-'.join(target_chains)}"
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

        ordered_chains = list(target_chains) + [c for c in chains if c not in target_chains]
        pos_meta: List[Tuple[str, int, str]] = []
        for ch in ordered_chains:
            seq_ch = protein_dict[f"seq_chain_{ch}"]
            rkeys = chain_reskeys[ch]
            for (rs, ic), aa in zip(rkeys, seq_ch):
                if wt_map_align is not None and ch in target_chains:
                    cpos = wt_map_align.get((ch, rs, ic), -1)
                    wt_c = wt_seq[cpos - 1] if (wt_seq and 1 <= cpos <= len(wt_seq)) else aa
                else:
                    cpos = rs
                    wt_c = aa
                pos_meta.append((ch, cpos, wt_c))

        target_set = set(target_chains)
        with torch.no_grad():
            featurized = tied_featurize(
                [protein_dict], self.device, chain_id_dict,
                fixed_position_dict=None, omit_AA_dict=None, tied_positions_dict=None,
                pssm_dict=None, bias_by_res_dict=None, ca_only=False,
            )
            X, S, mask, chain_encoding_all, residue_idx = (
                featurized[0], featurized[1], featurized[2], featurized[5], featurized[12]
            )
            ddg_raw = self.model.forward_all_sites(
                X, S, mask, residue_idx, chain_encoding_all
            ).cpu().numpy()  # (L, 21)
            use_mask = (mask[0] > 0.5).cpu().numpy()

        L = ddg_raw.shape[0]
        acc: Dict[int, Dict[str, List[float]]] = {}
        for gi, (ch, rs, wt_aa) in enumerate(pos_meta):
            if ch not in target_set or rs < 1 or wt_aa not in AA20 or gi >= L or not use_mask[gi]:
                continue
            wt_idx = MPNN_ALPHABET.index(wt_aa)
            wt_val = float(ddg_raw[gi, wt_idx])
            ddgs = [float(ddg_raw[gi, ai] - wt_val) for ai in range(20)]
            non_wt = [ddgs[ai] for ai in range(20) if ai != wt_idx]
            bucket = acc.setdefault(rs, {"_mean_ddg": [], "_std_ddg": []})
            bucket["_mean_ddg"].append(float(np.mean(non_wt)))
            bucket["_std_ddg"].append(float(np.std(non_wt)))
            for ai, aa in enumerate(AA20):
                bucket.setdefault(aa, []).append(ddgs[ai])

        out: Dict[str, Dict[str, float]] = {}
        for rs, bucket in acc.items():
            rec: Dict[str, float] = {
                "_mean_ddg": round(float(np.mean(bucket["_mean_ddg"])), 4),
                "_std_ddg": round(float(np.mean(bucket["_std_ddg"])), 4),
            }
            for aa in AA20:
                rec[aa] = round(float(np.mean(bucket[aa])), 4)
            out[str(rs)] = rec

        self._cache[ckey] = out
        self._dirty = True
        self.save_cache()
        return out
