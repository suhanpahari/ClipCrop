"""
Object-level matching between query and candidate clip using SAM2 + DINOv2.

Algorithm:
  1. SAM2 → object masks for query keyframe and candidate keyframe.
  2. DINOv2 patch features within each mask → per-object feature vectors.
  3. Hungarian matching between query objects and candidate objects.
  4. Return normalized match score in [0, 1].

Reference: CLAUDE.md §5.1
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment


def _object_features(
    image: np.ndarray,
    masks: list[np.ndarray],
    dino_enc,
) -> list[np.ndarray]:
    """Extract DINOv2 masked features for each mask. Returns list of [D] vectors."""
    feats = []
    for mask in masks:
        feat = dino_enc.extract_masked_features(image, mask)
        feats.append(feat)
    return feats


def _hungarian_similarity(
    query_feats: list[np.ndarray],
    cand_feats: list[np.ndarray],
) -> float:
    """
    Optimal assignment similarity between two sets of object embeddings.

    Builds a cosine similarity cost matrix and solves the linear assignment
    problem.  Returns the mean similarity of matched pairs, normalized to [0,1].
    """
    if not query_feats or not cand_feats:
        return 0.0

    Q = np.stack(query_feats, axis=0)  # [Nq, D]
    C = np.stack(cand_feats, axis=0)   # [Nc, D]

    # Cosine similarity matrix [Nq, Nc]
    sim_matrix = Q @ C.T  # both L2-normalized from DINOv2

    # Hungarian matching minimizes cost → negate similarity
    cost = -sim_matrix
    row_idx, col_idx = linear_sum_assignment(cost)

    matched_sims = sim_matrix[row_idx, col_idx]
    # Normalize: divide by number of query objects so more objects don't inflate score
    score = float(matched_sims.mean())
    return max(0.0, score)  # cosine sim in [-1, 1] → clip to [0, 1] range


def compute_object_score(
    query_frames: np.ndarray,
    candidate: dict,
    video_path: str,
    dino_enc,
    sam2_seg,
) -> float:
    """
    Compute object-level matching score between query and a candidate clip.

    Args:
        query_frames: [T, H, W, 3] query frames (use middle frame as keyframe).
        candidate: Candidate metadata dict.
        video_path: Source video path.
        dino_enc: DINOEncoder instance.
        sam2_seg: SAM2Segmenter instance.

    Returns:
        Object match score in [0, 1]. Returns 0 if SAM2 unavailable.
    """
    if not sam2_seg.available:
        return 0.0

    from segmentation.video_utils import extract_single_frame

    # Query keyframe: middle frame
    q_frame = query_frames[len(query_frames) // 2]

    # Candidate keyframe
    keyframes = candidate.get("keyframes", [])
    kf_idx = keyframes[0] if keyframes else (candidate["start_frame"] + candidate["end_frame"]) // 2
    c_frame = extract_single_frame(video_path, kf_idx, size=(q_frame.shape[1], q_frame.shape[0]))

    # Generate masks
    q_masks = sam2_seg.generate_masks(q_frame)
    c_masks = sam2_seg.generate_masks(c_frame)

    if not q_masks or not c_masks:
        return 0.0

    # Extract features per mask
    q_feats = _object_features(q_frame, q_masks, dino_enc)
    c_feats = _object_features(c_frame, c_masks, dino_enc)

    return _hungarian_similarity(q_feats, c_feats)
