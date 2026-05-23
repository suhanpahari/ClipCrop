"""
Kernel Temporal Segmentation (KTS).

Unsupervised change-point detection on video feature trajectories.
Builds a kernel matrix over frame-level features, then finds the
segmentation that maximizes within-segment feature coherence.

Reference: Potapov et al. "Video summarization with long short-term memory" (ECCV 2014)
           Afham et al. "Revisiting KTS as an Adaptive Tokenizer" (2023)
"""

import numpy as np
from scipy.signal import argrelmax


def _kernel_matrix(features: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """RBF kernel matrix over L2-normalized frame features."""
    # features: [T, D]
    norms = np.sum(features ** 2, axis=1, keepdims=True)
    gram = features @ features.T
    sq_dists = norms + norms.T - 2 * gram
    sq_dists = np.maximum(sq_dists, 0.0)
    return np.exp(-sq_dists / (2 * sigma ** 2))


def _kts_dp(K: np.ndarray, n_segs: int) -> np.ndarray:
    """
    Dynamic programming to find the optimal n_segs-partition of [0, T).
    Returns change-point indices (exclusive end of each segment).
    """
    T = K.shape[0]
    # Zero out diagonal so singleton segments score 0 instead of 1.0.
    # K[i,i]=1 always (self-similarity), which would otherwise make the DP
    # trivially prefer single-frame segments over coherent multi-frame ones.
    K_off = K.copy()
    np.fill_diagonal(K_off, 0.0)

    # 2D prefix sum: cumK2[t, s] = sum_{a=0}^{t} sum_{b=0}^{s} K_off[a,b]
    cumK2 = np.cumsum(np.cumsum(K_off, axis=0), axis=1)

    def seg_score(i: int, j: int) -> float:
        """Mean off-diagonal kernel value within segment [i, j)."""
        n = j - i
        if n <= 1:
            return 0.0  # singleton: no off-diagonal pairs
        # sum K_off[a,b] for a,b in [i, j)
        total = cumK2[j-1, j-1]
        if i > 0:
            total -= cumK2[i-1, j-1] + cumK2[j-1, i-1] - cumK2[i-1, i-1]
        return total / (n * n)

    # DP table: dp[k][t] = best score using k segments up to frame t
    INF = float('-inf')
    dp = np.full((n_segs + 1, T + 1), INF)
    split = np.zeros((n_segs + 1, T + 1), dtype=int)
    dp[0][0] = 0.0

    for k in range(1, n_segs + 1):
        for t in range(k, T + 1):
            best_score = INF
            best_s = k - 1
            for s in range(k - 1, t):
                score = dp[k-1][s] + seg_score(s, t)
                if score > best_score:
                    best_score = score
                    best_s = s
            dp[k][t] = best_score
            split[k][t] = best_s

    # Backtrack
    cps = []
    t = T
    for k in range(n_segs, 0, -1):
        s = split[k][t]
        if s > 0:
            cps.append(s)
        t = s
    cps.reverse()
    return np.array(cps, dtype=int)


def _auto_n_segs(K: np.ndarray, max_segs: int = 30) -> int:
    """Pick n_segs via elbow on the within-segment coherence curve."""
    T = K.shape[0]
    max_segs = min(max_segs, T // 2, 30)
    if max_segs < 2:
        return 1

    # Pre-build 2D prefix sum once (diagonal zeroed, same as _kts_dp)
    K_off = K.copy(); np.fill_diagonal(K_off, 0.0)
    cumK2 = np.cumsum(np.cumsum(K_off, axis=0), axis=1)

    def block_sum(i, j):
        s = cumK2[j-1, j-1]
        if i > 0:
            s -= cumK2[i-1, j-1] + cumK2[j-1, i-1] - cumK2[i-1, i-1]
        return s

    scores = []
    for n in range(1, max_segs + 1):
        cps = _kts_dp(K, n)
        boundaries = [0] + list(int(c) for c in cps) + [T]
        total = sum(
            block_sum(boundaries[i], boundaries[i+1])
            / ((boundaries[i+1] - boundaries[i]) ** 2 + 1e-8)
            for i in range(len(boundaries) - 1)
        )
        scores.append(total)

    scores = np.array(scores)
    # Elbow: point of maximum curvature (largest negative second derivative)
    if len(scores) < 3:
        return len(scores)
    d2 = np.diff(np.diff(scores))
    elbow = int(np.argmin(d2)) + 2  # +2 for two diffs
    return max(1, min(elbow, max_segs))


def kernel_temporal_segmentation(
    features: np.ndarray,
    n_segments: int | None = None,
    sigma: float = 1.0,
    max_segments: int = 30,
) -> list[int]:
    """
    Segment a sequence of frame features into n_segments coherent clips.

    Args:
        features: [T, D] array of frame-level embeddings (will be L2-normalized internally).
        n_segments: Number of segments. None → auto via elbow heuristic.
        sigma: RBF kernel bandwidth.
        max_segments: Upper bound when n_segments is None.

    Returns:
        List of change-point frame indices (exclusive end of each segment except the last).
        E.g. [0, 45, 92, 140] means segments [0,45), [45,92), [92,140), [140,T).
    """
    T = features.shape[0]
    if T < 2:
        return []

    # L2-normalize
    norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-8
    feats = features / norms

    K = _kernel_matrix(feats, sigma=sigma)

    if n_segments is None:
        n_segments = _auto_n_segs(K, max_segs=max_segments)

    if n_segments <= 1:
        return []

    cps = _kts_dp(K, n_segments)
    return list(cps)
