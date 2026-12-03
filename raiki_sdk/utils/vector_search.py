"""Vectorized cosine-similarity search over a P00 embeddings DB (REVUE_AI-670).

The P00 recognizers used to compare the query with every stored vector in a
Python loop, calling `.item()` once per vector. With ~25k vectors that is ~25k
GPU syncs per request and dominated /classify latency. `VectorIndex` stacks
the DB once and scores a query with a single matmul and a single device->host
copy, while keeping the same scoring rules (cosine similarity, mean of the
N closest vectors per name, DB key order for ties).
"""

from typing import Callable, Dict, List, Optional

import numpy as np
import torch

_EPS = 1e-12  # same epsilon as torch.nn.functional.normalize


class VectorIndex:
    def __init__(self, embeddings_db: Dict[str, List[torch.Tensor]]):
        self.names = [name for name, embs in embeddings_db.items() if len(embs) > 0]
        counts = [len(embeddings_db[name]) for name in self.names]
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

        flat = [emb.reshape(-1) for name in self.names for emb in embeddings_db[name]]
        matrix = torch.stack(flat)
        # Re-point the DB entries to rows of the stacked matrix so the vectors are
        # stored once (no extra GPU memory); values and keys are unchanged.
        rows = list(matrix.unbind(0))
        for i, name in enumerate(self.names):
            embeddings_db[name] = rows[self.offsets[i]:self.offsets[i + 1]]

        self.matrix = matrix
        self.inv_norm = 1.0 / matrix.norm(p=2, dim=1).clamp_min(_EPS)

    def similarities(self, *queries: torch.Tensor) -> np.ndarray:
        """Cosine similarity of every stored vector with each query: shape (N, len(queries))."""
        q = torch.stack([x.reshape(-1).to(self.matrix) for x in queries], dim=1)
        q = q / q.norm(p=2, dim=0, keepdim=True).clamp_min(_EPS)
        sims = (self.matrix @ q) * self.inv_norm.unsqueeze(1)
        return sims.cpu().numpy()  # the only GPU sync

    def name_scores(
        self,
        sims: np.ndarray,
        n_closest: int,
        name_filter: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, float]:
        """Mean of the `n_closest` best similarities per name, in DB order."""
        scores = {}
        for i, name in enumerate(self.names):
            if name_filter is not None and not name_filter(name):
                continue
            top = np.sort(sims[self.offsets[i]:self.offsets[i + 1]])[::-1][:n_closest]
            scores[name] = float(np.sum(top.astype(np.float64)) / len(top))
        return scores

    def search(self, query: torch.Tensor, n_closest: int = 3) -> List[tuple]:
        """All names sorted by score (same output as the former per-vector loop)."""
        scores = self.name_scores(self.similarities(query)[:, 0], n_closest)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def search_double(self, q_color: torch.Tensor, q_gray: torch.Tensor, n_closest: int = 3) -> List[tuple]:
        """Color query vs non-gray names, gray query vs `_gray` names, merged by base name."""
        sims = self.similarities(q_color, q_gray)
        color_scores = self.name_scores(sims[:, 0], n_closest, lambda n: "_gray" not in n)
        gray_scores = self.name_scores(sims[:, 1], n_closest, lambda n: "_gray" in n)

        merged = {}
        for name, score in color_scores.items():
            merged.setdefault(name.replace("_gray", ""), []).append(score)
        for name, score in gray_scores.items():
            merged.setdefault(name.replace("_gray", ""), []).append(score)

        final_results = [(base, sum(values) / len(values)) for base, values in merged.items()]
        return sorted(final_results, key=lambda x: x[1], reverse=True)
