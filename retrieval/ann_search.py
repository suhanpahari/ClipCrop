"""
ANN search: wraps FAISSIndex + MetadataStore to return enriched candidate dicts.
"""

from __future__ import annotations
import numpy as np

from indexing.faiss_index import FAISSIndex
from indexing.metadata_store import MetadataStore


class ANNSearch:
    def __init__(self, faiss_idx: FAISSIndex, meta_store: MetadataStore):
        self.faiss_idx = faiss_idx
        self.meta_store = meta_store

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 50,
    ) -> list[dict]:
        """
        Search for top-k semantically similar clips.

        Returns a list of candidate dicts (metadata + scores), sorted by
        descending cosine similarity.
        """
        scores, indices = self.faiss_idx.search(query_embedding, k=k)
        scores = scores[0]    # [k]
        indices = indices[0]  # [k]

        # Filter out invalid FAISS indices (-1 means fewer than k results exist)
        # Cast to Python int: numpy.int64 silently breaks SQLite parameter binding
        valid = [(float(s), int(i)) for s, i in zip(scores, indices) if int(i) >= 0]

        faiss_ids = [i for _, i in valid]
        metas = self.meta_store.get_many(faiss_ids)

        candidates = []
        for (score, fid), meta in zip(valid, metas):
            if meta is None:
                continue
            candidates.append({
                **meta,
                "semantic_score": float(score),
            })

        return candidates
