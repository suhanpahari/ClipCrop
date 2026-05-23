"""
FAISS index wrapper for clip embedding retrieval.

Supports:
  - IndexFlatIP (exact, cosine similarity after L2-norm)
  - IndexHNSWFlat (approximate, fast for large clip counts)

All embeddings are expected to be L2-normalized before being added.
Inner product on normalized vectors = cosine similarity.
"""

from __future__ import annotations
import numpy as np
import faiss
from pathlib import Path


class FAISSIndex:
    def __init__(
        self,
        dim: int,
        index_type: str = "hnsw",
        hnsw_m: int = 32,
        hnsw_ef_construction: int = 200,
        hnsw_ef_search: int = 64,
        use_gpu: bool = True,
    ):
        self.dim = dim
        self.index_type = index_type
        self.use_gpu = use_gpu and faiss.get_num_gpus() > 0

        if index_type == "flat":
            self.index = faiss.IndexFlatIP(dim)
        elif index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = hnsw_ef_construction
            self.index.hnsw.efSearch = hnsw_ef_search
        else:
            raise ValueError(f"Unknown index_type: {index_type}. Use 'flat' or 'hnsw'.")

        # HNSW doesn't support GPU in faiss, only Flat does
        if self.use_gpu and index_type == "flat":
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)

        self._n_added = 0

    def add(self, embeddings: np.ndarray):
        """
        Add L2-normalized embeddings to the index.
        Args:
            embeddings: [N, D] float32, already L2-normalized.
        """
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(emb)
        self._n_added += len(emb)

    def search(self, query: np.ndarray, k: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """
        Search for k nearest neighbors.
        Args:
            query: [D] or [Q, D] float32 L2-normalized query embedding(s).
        Returns:
            (scores, indices) each [Q, k].
        """
        if query.ndim == 1:
            query = query[np.newaxis, :]
        query = np.ascontiguousarray(query, dtype=np.float32)
        scores, indices = self.index.search(query, k)
        return scores, indices

    def save(self, path: str):
        """Save index to disk. GPU index is moved to CPU first."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        idx = self.index
        if self.use_gpu and self.index_type == "flat":
            idx = faiss.index_gpu_to_cpu(idx)
        faiss.write_index(idx, str(p))

    @classmethod
    def load(
        cls,
        path: str,
        use_gpu: bool = True,
        hnsw_ef_search: int = 64,
    ) -> "FAISSIndex":
        """Load a saved index from disk."""
        cpu_index = faiss.read_index(str(path))
        dim = cpu_index.d

        obj = cls.__new__(cls)
        obj.dim = dim
        obj.use_gpu = use_gpu and faiss.get_num_gpus() > 0
        obj._n_added = cpu_index.ntotal

        # Detect index type
        if isinstance(cpu_index, faiss.IndexHNSWFlat):
            obj.index_type = "hnsw"
            cpu_index.hnsw.efSearch = hnsw_ef_search
            obj.index = cpu_index
        else:
            obj.index_type = "flat"
            if obj.use_gpu:
                res = faiss.StandardGpuResources()
                obj.index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
            else:
                obj.index = cpu_index

        return obj

    def __len__(self) -> int:
        return self._n_added
