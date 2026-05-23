"""
Multi-encoder feature fusion.

Concatenates available encoder outputs (V-JEPA, CLIP, DINOv2) and
L2-normalizes the result.  Handles missing (None) encoders gracefully.
"""

from __future__ import annotations
import numpy as np


def fuse_embeddings(
    vjepa_emb: np.ndarray | None,
    clip_emb: np.ndarray | None,
    dino_emb: np.ndarray | None,
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """
    Fuse available modality embeddings into a single vector.

    Strategy: weighted concatenation → L2-normalize.
    Skips any embedding that is None.

    Args:
        vjepa_emb: [D_jepa] or None
        clip_emb:  [D_clip] or None
        dino_emb:  [D_dino] or None
        weights:   Per-modality scale before concat. Default: all 1.0.

    Returns:
        [D_fused] float32 L2-normalized embedding.
    """
    if weights is None:
        weights = {"vjepa": 1.0, "clip": 1.0, "dino": 1.0}

    parts = []
    if vjepa_emb is not None:
        parts.append(vjepa_emb * weights.get("vjepa", 1.0))
    if clip_emb is not None:
        parts.append(clip_emb * weights.get("clip", 1.0))
    if dino_emb is not None:
        parts.append(dino_emb * weights.get("dino", 1.0))

    if not parts:
        raise ValueError("All embeddings are None — at least one encoder must produce output.")

    fused = np.concatenate(parts, axis=0).astype(np.float32)
    norm = np.linalg.norm(fused) + 1e-8
    return fused / norm


def fused_dim(
    vjepa_dim: int | None,
    clip_dim: int | None,
    dino_dim: int | None,
) -> int:
    """Compute the concatenated dimension given active encoders."""
    return sum(d for d in [vjepa_dim, clip_dim, dino_dim] if d is not None)
