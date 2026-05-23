"""
Multi-signal reranker.

Takes ANN top-K candidates and reranks them using:
  1. Semantic score (from FAISS ANN, already computed)
  2. Object-level score (SAM2 + DINOv2 Hungarian matching, optional)
  3. Motion consistency (optical flow, optional)
  4. Temporal coherence bonus (cluster adjacent candidates)
  5. JEPA predictive compatibility (V-JEPA predictor score, optional)

Final score: weighted sum of all components.

Default weights (from config): [0.40, 0.25, 0.15, 0.10, 0.10]
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field


@dataclass
class RerankerWeights:
    semantic: float = 0.40
    object: float = 0.25
    motion: float = 0.15
    temporal_coherence: float = 0.10
    jepa_predictive: float = 0.10


def _temporal_coherence_scores(
    candidates: list[dict],
    gap_threshold: float = 5.0,
) -> list[float]:
    """
    Assign a bonus to candidates that cluster temporally.

    Candidates within gap_threshold seconds of each other form a group.
    Group bonus = log(group_size + 1) / log(max_group_size + 1).
    """
    if not candidates:
        return []

    n = len(candidates)
    times = [(c["start_time"], c["end_time"], i) for i, c in enumerate(candidates)]
    times.sort(key=lambda x: x[0])

    groups: list[list[int]] = []
    cur_group = [times[0][2]]
    for j in range(1, len(times)):
        if times[j][0] - times[j-1][1] <= gap_threshold:
            cur_group.append(times[j][2])
        else:
            groups.append(cur_group)
            cur_group = [times[j][2]]
    groups.append(cur_group)

    max_gs = max(len(g) for g in groups)
    scores = [0.0] * n
    for g in groups:
        bonus = np.log1p(len(g)) / np.log1p(max_gs)
        for idx in g:
            scores[idx] = float(bonus)
    return scores


def _object_score_stub(
    query_frames: np.ndarray,
    candidate: dict,
    video_path: str,
    dino_enc=None,
    sam2_seg=None,
) -> float:
    """
    Object-level matching score.
    Returns 0.0 if SAM2 is not available (falls back gracefully).
    Full implementation is in sam2_utils/object_matcher.py.
    """
    if sam2_seg is None or dino_enc is None:
        return 0.0
    try:
        from sam2_utils.object_matcher import compute_object_score
        return compute_object_score(
            query_frames, candidate, video_path, dino_enc, sam2_seg
        )
    except Exception:
        return 0.0


def rerank(
    candidates: list[dict],
    query_frames: np.ndarray | None,
    weights: RerankerWeights | None = None,
    top_k: int = 5,
    temporal_gap_threshold: float = 5.0,
    dino_enc=None,
    sam2_seg=None,
    vjepa_enc=None,
    use_motion: bool = False,
    use_sam2: bool = False,
) -> list[dict]:
    """
    Rerank candidates using multi-signal scoring.

    Args:
        candidates: Top-K ANN results (each has semantic_score, start_time, etc.)
        query_frames: [T, H, W, 3] query frames (for object + JEPA scoring).
        weights: Score component weights.
        top_k: Number of final results to return.
        temporal_gap_threshold: Seconds for temporal grouping.
        dino_enc: DINOEncoder instance (for object matching).
        sam2_seg: SAM2Segmenter instance (for object segmentation).
        vjepa_enc: VJEPAEncoder instance (for predictive scoring).
        use_motion: Enable motion consistency scoring.
        use_sam2: Enable SAM2 object matching.

    Returns:
        Top-k candidates sorted by final_score descending, each with
        additional score breakdown fields.
    """
    if not candidates:
        return []

    if weights is None:
        weights = RerankerWeights()

    n = len(candidates)
    semantic_scores = np.array([c["semantic_score"] for c in candidates])

    # Temporal coherence
    tc_scores = np.array(_temporal_coherence_scores(candidates, temporal_gap_threshold))

    # Object-level matching (expensive, runs on top-K which is already small)
    obj_scores = np.zeros(n)
    if use_sam2 and query_frames is not None:
        for i, cand in enumerate(candidates):
            obj_scores[i] = _object_score_stub(
                query_frames, cand, cand["video_path"], dino_enc, sam2_seg
            )

    # JEPA predictive compatibility
    jepa_scores = np.zeros(n)
    if vjepa_enc is not None and vjepa_enc.available() and query_frames is not None:
        for i, cand in enumerate(candidates):
            # Use the fused embedding from the stored vector as the candidate embedding
            # (we don't store it separately; fall back to semantic_score proxy)
            # Full JEPA scoring would re-encode, which is expensive — skip for now
            jepa_scores[i] = 0.0

    # Motion consistency (stub — requires optical flow)
    motion_scores = np.zeros(n)

    # Normalize each score array to [0, 1]
    def _norm(arr: np.ndarray) -> np.ndarray:
        mn, mx = arr.min(), arr.max()
        if mx - mn < 1e-8:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)

    sem_n = _norm(semantic_scores)
    obj_n = _norm(obj_scores)
    mot_n = _norm(motion_scores)
    tc_n  = _norm(tc_scores)
    jep_n = _norm(jepa_scores)

    final_scores = (
        weights.semantic          * sem_n
        + weights.object          * obj_n
        + weights.motion          * mot_n
        + weights.temporal_coherence * tc_n
        + weights.jepa_predictive * jep_n
    )

    ranked = sorted(
        range(n),
        key=lambda i: final_scores[i],
        reverse=True,
    )

    results = []
    for i in ranked[:top_k]:
        c = dict(candidates[i])
        c["final_score"]          = float(final_scores[i])
        c["score_semantic"]        = float(sem_n[i])
        c["score_object"]          = float(obj_n[i])
        c["score_temporal"]        = float(tc_n[i])
        c["score_jepa_predictive"] = float(jep_n[i])
        results.append(c)

    return results
