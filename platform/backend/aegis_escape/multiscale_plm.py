"""Multi-Scale ESM-2 Protein Language Model Engine (FP16 CUDA accelerated).

Upgrades from the tiny 8M model (`esm2_t6_8M_UR50D`) to `esm2_t30_150M_UR50D` (30 Transformer layers)
or `esm2_t12_35M_UR50D` with persistent JSON caching and FP16 mixed precision for 4GB GPUs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

AA20 = "ACDEFGHIKLMNPQRSTVWY"
BACKEND_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BACKEND_DIR.parent / "cache"


class MultiScalePLMEngine:
    """FP16 GPU-accelerated ESM-2 masked-marginal scorer for arbitrary pretrained size."""

    def __init__(self, model_name: str = "esm2_t30_150M_UR50D") -> None:
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_file = CACHE_DIR / f"{model_name}_cache.json"
        self.model = None
        self.alphabet = None
        self.batch_converter = None
        self.mask_idx = -1
        self.aa_to_idx: Dict[str, int] = {}
        self._cache: Dict[str, Dict[str, float]] = {}
        self._dirty = False
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_file.exists():
            try:
                self._cache = json.loads(self.cache_file.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def save_cache(self) -> None:
        if not self._dirty:
            return
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(json.dumps(self._cache), encoding="utf-8")
        self._dirty = False

    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        import esm  # type: ignore

        loader = getattr(esm.pretrained, self.model_name)
        model, alphabet = loader()
        model.eval()
        if self.device.type == "cuda":
            model = model.half()
        model = model.to(self.device)
        self.model = model
        self.alphabet = alphabet
        self.batch_converter = alphabet.get_batch_converter()
        self.mask_idx = alphabet.mask_idx
        self.aa_to_idx = {aa: alphabet.get_idx(aa) for aa in AA20}

    @staticmethod
    def _slice_window(seq: str, pos_1idx: int, max_window: int = 512) -> Tuple[str, int]:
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

    def batch_score_sites(
        self,
        pathogen_id: str,
        wt_seq: str,
        positions: Sequence[int],
        batch_size: int = 8,
        max_window: int = 400,
    ) -> Dict[int, Dict[str, float]]:
        """Compute masked-marginal LLR + entropy for each unique 1-based position."""
        results: Dict[int, Dict[str, float]] = {}
        missing: List[int] = []
        for pos in sorted({int(p) for p in positions}):
            key = f"{pathogen_id}:{pos}"
            if key in self._cache:
                results[pos] = self._cache[key]
            elif 1 <= pos <= len(wt_seq):
                missing.append(pos)

        if not missing:
            return results

        self._ensure_loaded()
        assert self.model is not None and self.batch_converter is not None

        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            items = []
            local_idxs = []
            for pos in chunk:
                sub, li = self._slice_window(wt_seq, pos, max_window=max_window)
                items.append((f"{pathogen_id}:{pos}", sub))
                local_idxs.append(li)

            _, _, tokens = self.batch_converter(items)
            tokens = tokens.to(self.device)
            for bi, li in enumerate(local_idxs):
                tokens[bi, li + 1] = self.mask_idx

            with torch.no_grad():
                if self.device.type == "cuda":
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        out = self.model(tokens, repr_layers=[], return_contacts=False)
                else:
                    out = self.model(tokens, repr_layers=[], return_contacts=False)
                logits_batch = out["logits"].float()

            for bi, (pos, li) in enumerate(zip(chunk, local_idxs)):
                wt_aa = wt_seq[pos - 1]
                if wt_aa not in self.aa_to_idx:
                    wt_aa = "A"
                logits = logits_batch[bi, li + 1]
                lp = torch.log_softmax(logits, dim=-1)
                pr = torch.softmax(logits, dim=-1)
                wt_lp = float(lp[self.aa_to_idx[wt_aa]].item())
                aa_pr = np.array([float(pr[self.aa_to_idx[aa]].item()) for aa in AA20], dtype=np.float64)
                aa_pr = aa_pr / max(float(aa_pr.sum()), 1e-12)
                ent = float(-np.sum(aa_pr * np.log2(np.clip(aa_pr, 1e-12, 1.0))))
                rec: Dict[str, float] = {"_entropy": round(ent, 5), "_wt_lp": round(wt_lp, 5)}
                for aa in AA20:
                    rec[aa] = round(float(lp[self.aa_to_idx[aa]].item()) - wt_lp, 5)
                self._cache[f"{pathogen_id}:{pos}"] = rec
                results[pos] = rec

            self._dirty = True
            if (i // batch_size) % 20 == 0:
                self.save_cache()

        self.save_cache()
        return results
