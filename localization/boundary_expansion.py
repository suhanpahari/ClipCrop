"""
Coarse → fine temporal boundary localization via bidirectional expansion.

Given a winning candidate clip (start_t, end_t), this module refines the
exact boundaries by:
  1. Starting from the candidate's center keyframe (pivot).
  2. Expanding left and right frame-by-frame while the per-frame semantic
     similarity to the query embedding stays above `similarity_threshold`.
  3. Hard-stopping at shot boundaries (supplied from scene detection) so
     expansion never crosses a hard cut.

This implements the GRAB-style adaptive bidirectional search described in
CLAUDE.md §6.
"""

from __future__ import annotations
import numpy as np
from pathlib import Path

from segmentation.video_utils import extract_single_frame, get_video_info


def refine_boundaries(
    video_path: str,
    candidate: dict,
    query_embedding: np.ndarray,
    clip_enc,
    shot_boundaries: list[float] | None = None,
    similarity_threshold: float = 0.60,
    step_size_sec: float = 0.5,
    max_expansion_sec: float = 30.0,
    frame_size: tuple[int, int] = (224, 224),
) -> tuple[float, float]:
    """
    Refine the (start_time, end_time) of a retrieved candidate.

    Args:
        video_path: Source video.
        candidate: Metadata dict with start_time, end_time, keyframes.
        query_embedding: [D] L2-normalized fused query embedding.
        clip_enc: CLIPEncoder instance used for per-frame similarity.
        shot_boundaries: List of hard-cut timestamps (seconds). Expansion
            will not cross these boundaries.
        similarity_threshold: Stop expanding when frame sim drops below this.
        step_size_sec: Expansion step in seconds.
        max_expansion_sec: Maximum expansion in each direction.
        frame_size: Frame resize for encoding.

    Returns:
        (refined_start_sec, refined_end_sec)
    """
    info = get_video_info(video_path)
    fps = info["fps"]
    total_frames = info["total_frames"]
    total_duration = info["duration"]

    step_frames = max(1, int(step_size_sec * fps))
    max_expand_frames = int(max_expansion_sec * fps)

    # Pivot: center of the candidate
    keyframes = candidate.get("keyframes", [])
    if keyframes:
        pivot_frame = int(keyframes[len(keyframes) // 2])
    else:
        pivot_frame = (candidate["start_frame"] + candidate["end_frame"]) // 2

    # Convert shot boundary times to frame indices for fast lookup
    shot_frames: set[int] = set()
    if shot_boundaries:
        for bt in shot_boundaries:
            shot_frames.add(int(bt * fps))

    def frame_sim(frame_idx: int) -> float:
        """Cosine similarity between a frame embedding and the query."""
        frame = extract_single_frame(video_path, frame_idx, size=frame_size)
        if clip_enc is not None:
            emb = clip_enc.encode_image(frame)
            # query_embedding may be fused (larger dim); match the CLIP portion
            # For simplicity, use the full query cosine similarity if dims match,
            # otherwise use the leading D_clip dimensions.
            d = len(emb)
            q = query_embedding[:d]
            qn = q / (np.linalg.norm(q) + 1e-8)
            return float(np.dot(emb, qn))
        return 0.0

    def hits_boundary(frame_idx: int) -> bool:
        """Check if this frame is at or beyond a hard shot cut."""
        for sf in shot_frames:
            if abs(frame_idx - sf) <= step_frames:
                return True
        return False

    # ── Expand left ─────────────────────────────────────────────────────────
    start_frame = candidate["start_frame"]
    expanded_left = 0
    probe = pivot_frame - step_frames
    while probe >= 0 and expanded_left < max_expand_frames:
        if hits_boundary(probe):
            break
        sim = frame_sim(probe)
        if sim < similarity_threshold:
            break
        start_frame = probe
        probe -= step_frames
        expanded_left += step_frames

    # ── Expand right ─────────────────────────────────────────────────────────
    end_frame = candidate["end_frame"]
    expanded_right = 0
    probe = pivot_frame + step_frames
    while probe < total_frames and expanded_right < max_expand_frames:
        if hits_boundary(probe):
            break
        sim = frame_sim(probe)
        if sim < similarity_threshold:
            break
        end_frame = probe
        probe += step_frames
        expanded_right += step_frames

    refined_start = max(0.0, start_frame / fps)
    refined_end   = min(total_duration, end_frame / fps)

    return refined_start, refined_end


def localize_candidates(
    video_path: str,
    candidates: list[dict],
    query_embedding: np.ndarray,
    clip_enc,
    shot_boundaries: list[float] | None = None,
    similarity_threshold: float = 0.60,
    step_size_sec: float = 0.5,
    max_expansion_sec: float = 30.0,
) -> list[dict]:
    """
    Apply boundary refinement to all retrieved candidates.

    Adds/updates `start_time` and `end_time` fields in place.
    Returns the updated candidate list.
    """
    refined = []
    for cand in candidates:
        try:
            rs, re = refine_boundaries(
                video_path=video_path,
                candidate=cand,
                query_embedding=query_embedding,
                clip_enc=clip_enc,
                shot_boundaries=shot_boundaries,
                similarity_threshold=similarity_threshold,
                step_size_sec=step_size_sec,
                max_expansion_sec=max_expansion_sec,
            )
        except Exception as e:
            # Keep original boundaries on failure
            rs, re = cand["start_time"], cand["end_time"]

        c = dict(cand)
        c["start_time"] = rs
        c["end_time"] = re
        c["duration"] = re - rs
        refined.append(c)
    return refined
