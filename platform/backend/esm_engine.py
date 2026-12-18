"""GPU-accelerated ESM2 Protein Language Model engine for grammaticality, semantic change & epistasis.

Uses `esm2_t6_8M_UR50D` on CUDA when available with strict sequence-window slicing (<=512 aa)
to respect the 1024-token context limit and persistent disk caching in `platform/cache/esm2_cache.json`.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from config import AA_ALPHABET, CACHE_DIR, REPO_ROOT

CACHE_FILE = CACHE_DIR / "esm2_cache.json"


class ESM2Engine:
    """Singleton wrapper around fair-esm ESM2-8M with CUDA acceleration and analytical fallback."""

    _instance: Optional["ESM2Engine"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.alphabet = None
        self.batch_converter = None
        self.mask_idx: int = -1
        self.aa_to_idx: Dict[str, int] = {}
        self.backend_mode: str = "uninitialized"
        self.model_name: str = "esm2_t6_8M_UR50D"
        self._cache: Dict[str, Dict[str, float]] = {}
        self._cache_dirty = False
        self._dissim_df: Optional[pd.DataFrame] = None

        self._load_disk_cache()
        self._load_dissim_fallback()
        self._init_esm_model()

    @classmethod
    def get_instance(cls) -> "ESM2Engine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _load_disk_cache(self) -> None:
        if CACHE_FILE.exists():
            try:
                with open(CACHE_FILE, "r", encoding="utf-8") as fh:
                    self._cache = json.load(fh)
            except Exception:
                self._cache = {}

    def save_disk_cache(self) -> None:
        if not self._cache_dirty:
            return
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with open(CACHE_FILE, "w", encoding="utf-8") as fh:
                json.dump(self._cache, fh)
            self._cache_dirty = False
        except Exception:
            pass

    def _load_dissim_fallback(self) -> None:
        path = REPO_ROOT / "data" / "aa_properties" / "dissimilarity_metrics.csv"
        if path.exists():
            self._dissim_df = pd.read_csv(path)

    def _init_esm_model(self) -> None:
        try:
            import esm  # type: ignore

            model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
            model.eval()
            model = model.to(self.device)
            self.model = model
            self.alphabet = alphabet
            self.batch_converter = alphabet.get_batch_converter()
            self.mask_idx = alphabet.mask_idx
            self.aa_to_idx = {aa: alphabet.get_idx(aa) for aa in AA_ALPHABET}
            self.backend_mode = f"esm2_cuda" if self.device.type == "cuda" else "esm2_cpu"
        except Exception as exc:
            self.model = None
            self.backend_mode = f"analytical_fallback ({exc.__class__.__name__})"

    @staticmethod
    def _slice_window(seq: str, pos_1idx: int, max_window: int = 512) -> Tuple[str, int]:
        """Slice a centered window around `pos_1idx` so token length stays well below 1024.

        Returns `(subseq, local_0idx_within_subseq)`.
        """
        n = len(seq)
        pos0 = max(0, min(n - 1, pos_1idx - 1))
        if n <= max_window:
            return seq, pos0
        half = max_window // 2
        start = max(0, pos0 - half)
        end = start + max_window
        if end > n:
            end = n
            start = max(0, end - max_window)
        return seq[start:end], pos0 - start

    def _analytical_site_scores(self, wt_aa: str) -> Dict[str, float]:
        """Deterministic fallback using BLOSUM62 & physicochemical dissimilarity."""
        scores: Dict[str, float] = {"_entropy": 2.1}
        if self._dissim_df is not None:
            sub = self._dissim_df[self._dissim_df["wt"] == wt_aa]
            for _, row in sub.iterrows():
                mut = str(row["mut"])
                blsm = float(row.get("blsm62_diff", -2.0))
                scores[mut] = blsm * 0.65 - abs(float(row.get("charge_diff", 0.0))) * 0.45
        for aa in AA_ALPHABET:
            scores.setdefault(aa, 0.0 if aa == wt_aa else -1.8)
        scores[wt_aa] = 0.0
        return scores

    def score_site_masked_marginal(
        self, pathogen_id: str, wt_seq: str, pos_1idx: int
    ) -> Dict[str, float]:
        """Compute masked-marginal log-likelihood ratios log P(aa) - log P(wt) and Shannon entropy."""
        key = f"{pathogen_id}:{pos_1idx}"
        if key in self._cache:
            return self._cache[key]

        if pos_1idx < 1 or pos_1idx > len(wt_seq):
            return {"_entropy": 2.0}

        wt_aa = wt_seq[pos_1idx - 1]
        if wt_aa not in self.aa_to_idx:
            wt_aa = "A"

        if self.model is None or self.batch_converter is None:
            res = self._analytical_site_scores(wt_aa)
            self._cache[key] = res
            self._cache_dirty = True
            return res

        subseq, local_idx = self._slice_window(wt_seq, pos_1idx, max_window=512)
        _, _, tokens = self.batch_converter([(key, subseq)])
        tokens = tokens.to(self.device)
        # token 0 is <cls>, so residue local_idx is at local_idx + 1
        tok_pos = local_idx + 1
        tokens[0, tok_pos] = self.mask_idx

        with torch.no_grad():
            out = self.model(tokens, repr_layers=[], return_contacts=False)
            logits = out["logits"][0, tok_pos]
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)

        wt_lp = float(log_probs[self.aa_to_idx[wt_aa]].item())
        aa_probs = np.array([float(probs[self.aa_to_idx[aa]].item()) for aa in AA_ALPHABET])
        aa_probs = aa_probs / max(aa_probs.sum(), 1e-12)
        entropy = float(-np.sum(aa_probs * np.log2(np.clip(aa_probs, 1e-12, 1.0))))

        res: Dict[str, float] = {"_entropy": round(entropy, 5)}
        for aa in AA_ALPHABET:
            lp = float(log_probs[self.aa_to_idx[aa]].item())
            res[aa] = round(lp - wt_lp, 5)

        self._cache[key] = res
        self._cache_dirty = True
        return res

    def batch_score_sites(
        self, pathogen_id: str, wt_seq: str, positions: List[int], batch_size: int = 16
    ) -> Dict[int, Dict[str, float]]:
        """GPU-batched masked-marginal scoring for many unique sites."""
        results: Dict[int, Dict[str, float]] = {}
        missing: List[int] = []
        for pos in sorted(set(positions)):
            key = f"{pathogen_id}:{pos}"
            if key in self._cache:
                results[pos] = self._cache[key]
            elif 1 <= pos <= len(wt_seq):
                missing.append(pos)

        if not missing:
            return results

        if self.model is None or self.batch_converter is None:
            for pos in missing:
                res = self._analytical_site_scores(wt_seq[pos - 1])
                self._cache[f"{pathogen_id}:{pos}"] = res
                results[pos] = res
            self._cache_dirty = True
            self.save_disk_cache()
            return results

        # Group into batches of same-length windows for fast GPU forward passes
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            batch_items = []
            local_indices = []
            for pos in chunk:
                subseq, local_idx = self._slice_window(wt_seq, pos, max_window=512)
                batch_items.append((f"{pathogen_id}:{pos}", subseq))
                local_indices.append(local_idx)

            _, _, tokens = self.batch_converter(batch_items)
            tokens = tokens.to(self.device)
            for b_idx, local_idx in enumerate(local_indices):
                tokens[b_idx, local_idx + 1] = self.mask_idx

            with torch.no_grad():
                out = self.model(tokens, repr_layers=[], return_contacts=False)
                logits_batch = out["logits"]

            for b_idx, (pos, local_idx) in enumerate(zip(chunk, local_indices)):
                wt_aa = wt_seq[pos - 1]
                if wt_aa not in self.aa_to_idx:
                    wt_aa = "A"
                logits = logits_batch[b_idx, local_idx + 1]
                log_probs = torch.log_softmax(logits, dim=-1)
                probs = torch.softmax(logits, dim=-1)
                wt_lp = float(log_probs[self.aa_to_idx[wt_aa]].item())
                aa_probs = np.array([float(probs[self.aa_to_idx[aa]].item()) for aa in AA_ALPHABET])
                aa_probs = aa_probs / max(aa_probs.sum(), 1e-12)
                entropy = float(-np.sum(aa_probs * np.log2(np.clip(aa_probs, 1e-12, 1.0))))
                res = {"_entropy": round(entropy, 5)}
                for aa in AA_ALPHABET:
                    res[aa] = round(float(log_probs[self.aa_to_idx[aa]].item()) - wt_lp, 5)
                self._cache[f"{pathogen_id}:{pos}"] = res
                results[pos] = res

            self._cache_dirty = True

        self.save_disk_cache()
        return results

    def score_mutant_embedding_shift(
        self,
        pathogen_id: str,
        wt_seq: str,
        mutations: List[Tuple[str, int, str]],
    ) -> Dict[str, object]:
        """Compute per-mutation grammaticality, latent ESM2 semantic shift, and multi-mutant epistasis.

        Returns:
            per_mutation: dict keyed by "WTposMUT" -> {"grammaticality": float, "semantic_change": float, "entropy": float}
            joint_semantic_change: float
            epistatic_delta: float (non-additive latent shift: ||e_joint - e_wt|| - sum ||e_k - e_wt|| or pseudo-LL epistasis)
        """
        if not mutations:
            return {
                "per_mutation": {},
                "joint_semantic_change": 0.0,
                "epistatic_delta": 0.0,
            }

        positions = [pos for _, pos, _ in mutations]
        site_scores = self.batch_score_sites(pathogen_id, wt_seq, positions)

        per_mut: Dict[str, Dict[str, float]] = {}
        for wt, pos, mut in mutations:
            code = f"{wt}{pos}{mut}"
            sc = site_scores.get(pos, {"_entropy": 2.0})
            gram = float(sc.get(mut, -2.5))
            ent = float(sc.get("_entropy", 2.0))
            per_mut[code] = {
                "grammaticality": round(gram, 4),
                "semantic_change": 0.0,
                "entropy": round(ent, 4),
            }

        if self.model is None or self.batch_converter is None:
            # Analytical fallback semantic change from BLOSUM/dissimilarity magnitude
            total_sem = 0.0
            for wt, pos, mut in mutations:
                code = f"{wt}{pos}{mut}"
                g = per_mut[code]["grammaticality"]
                sem = round(min(2.5, abs(g) * 0.25 + 0.35), 4)
                per_mut[code]["semantic_change"] = sem
                total_sem += sem
            epistasis = round(0.18 * (len(mutations) - 1), 4) if len(mutations) >= 2 else 0.0
            return {
                "per_mutation": per_mut,
                "joint_semantic_change": round(total_sem, 4),
                "epistatic_delta": epistasis,
            }

        # Compute latent embedding semantic shift (Hie et al., Science 2021) on centered window(s)
        # Group around median position so most co-occurring domain mutations share a 512-aa window
        median_pos = int(np.median(positions))
        sub_wt, _ = self._slice_window(wt_seq, median_pos, max_window=512)
        n = len(wt_seq)
        half = 256
        win_start = 0 if n <= 512 else max(0, min(n - 512, median_pos - 1 - half))
        win_end = win_start + len(sub_wt)

        def _embed(seq_str: str) -> torch.Tensor:
            _, _, toks = self.batch_converter([("seq", seq_str)])
            toks = toks.to(self.device)
            with torch.no_grad():
                out = self.model(toks, repr_layers=[6], return_contacts=False)
                rep = out["representations"][6][0, 1 : len(seq_str) + 1, :]
                return rep.mean(dim=0)

        emb_wt = _embed(sub_wt)
        single_shifts: List[float] = []

        # Batch single-mutant embeddings inside the window (and local windows for outside mutations)
        for wt, pos, mut in mutations:
            code = f"{wt}{pos}{mut}"
            if win_start < pos <= win_end:
                seq_list = list(sub_wt)
                seq_list[pos - 1 - win_start] = mut
                emb_m = _embed("".join(seq_list))
                l1_shift = float(torch.norm(emb_m - emb_wt, p=1).item()) / max(len(emb_wt), 1)
                cos_dist = float(
                    1.0 - torch.nn.functional.cosine_similarity(emb_m.unsqueeze(0), emb_wt.unsqueeze(0)).item()
                )
                sem = round(l1_shift * 2.5 + cos_dist * 40.0, 4)
            else:
                local_wt, local_idx = self._slice_window(wt_seq, pos, max_window=512)
                ewt_loc = _embed(local_wt)
                seq_list = list(local_wt)
                seq_list[local_idx] = mut
                em_loc = _embed("".join(seq_list))
                l1_shift = float(torch.norm(em_loc - ewt_loc, p=1).item()) / max(len(ewt_loc), 1)
                cos_dist = float(
                    1.0 - torch.nn.functional.cosine_similarity(em_loc.unsqueeze(0), ewt_loc.unsqueeze(0)).item()
                )
                sem = round(l1_shift * 2.5 + cos_dist * 40.0, 4)

            per_mut[code]["semantic_change"] = sem
            single_shifts.append(sem)

        # Joint multi-mutant embedding for non-additive epistasis
        if len(mutations) >= 2:
            joint_list = list(sub_wt)
            in_win_count = 0
            for wt, pos, mut in mutations:
                if win_start < pos <= win_end:
                    joint_list[pos - 1 - win_start] = mut
                    in_win_count += 1
            if in_win_count >= 2:
                emb_joint = _embed("".join(joint_list))
                l1_j = float(torch.norm(emb_joint - emb_wt, p=1).item()) / max(len(emb_wt), 1)
                cos_j = float(
                    1.0 - torch.nn.functional.cosine_similarity(emb_joint.unsqueeze(0), emb_wt.unsqueeze(0)).item()
                )
                joint_sem = round(l1_j * 2.5 + cos_j * 40.0, 4)
                additive_sum = sum(single_shifts)
                # Epistatic coupling: non-additive departure in semantic space
                epistatic_delta = round(abs(joint_sem - additive_sum), 4)
            else:
                joint_sem = round(sum(single_shifts), 4)
                epistatic_delta = 0.0
        else:
            joint_sem = single_shifts[0]
            epistatic_delta = 0.0

        self.save_disk_cache()
        return {
            "per_mutation": per_mut,
            "joint_semantic_change": joint_sem,
            "epistatic_delta": epistatic_delta,
        }
