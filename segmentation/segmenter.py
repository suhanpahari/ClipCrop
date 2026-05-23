"""
Main segmentation pipeline: scene detection → KTS refinement → clip list.

Flow:
  1. Fast shot-boundary detection (HSV histogram diff)
  2. Extract DINOv2 features at 1 FPS for KTS within each shot or globally
  3. KTS to find semantic change points within shots
  4. Merge/split to enforce min/max clip duration
"""

from __future__ import annotations
import numpy as np
from pathlib import Path

from .scene_detector import detect_shot_boundaries, boundaries_to_segments
from .kts import kernel_temporal_segmentation
from .video_utils import get_video_info, extract_frames_at_fps


def segment_video(
    video_path: str,
    dino_encoder=None,
    method: str = "kts+scene",
    scene_threshold: float = 27.0,
    kts_n_segments: int | None = None,
    min_clip_duration: float = 2.0,
    max_clip_duration: float = 60.0,
    fps_for_features: float = 1.0,
    device: str = "cuda",
) -> list[dict]:
    """
    Segment a video into semantically coherent clips.

    Args:
        video_path: Path to video file.
        dino_encoder: DINOEncoder instance (required for KTS methods).
        method: One of "fixed", "scene", "kts", "kts+scene".
        scene_threshold: Threshold for shot-boundary detector.
        kts_n_segments: Override for KTS segment count (None = auto).
        min_clip_duration: Minimum clip duration in seconds.
        max_clip_duration: Maximum clip duration in seconds.
        fps_for_features: FPS at which to extract features for KTS.
        device: CUDA device string.

    Returns:
        List of clip dicts with keys:
            clip_id, start_frame, end_frame, start_time, end_time, duration, keyframes
    """
    info = get_video_info(video_path)
    fps = info["fps"]
    total_frames = info["total_frames"]

    # ── Fixed windowing baseline ────────────────────────────────────────────
    if method == "fixed":
        return _fixed_segments(total_frames, fps, min_clip_duration, max_clip_duration)

    # ── Scene detection (shot cuts only) ────────────────────────────────────
    if method == "scene":
        boundaries = detect_shot_boundaries(video_path, threshold=scene_threshold)
        return boundaries_to_segments(boundaries, total_frames, fps, min_clip_duration, max_clip_duration)

    # ── KTS only (global) ───────────────────────────────────────────────────
    if method == "kts":
        if dino_encoder is None:
            raise ValueError("dino_encoder required for KTS method")
        return _kts_global(
            video_path, dino_encoder, total_frames, fps,
            kts_n_segments, fps_for_features, min_clip_duration, max_clip_duration,
        )

    # ── KTS + scene (recommended) ───────────────────────────────────────────
    if method == "kts+scene":
        if dino_encoder is None:
            # Fall back to scene-only
            boundaries = detect_shot_boundaries(video_path, threshold=scene_threshold)
            return boundaries_to_segments(boundaries, total_frames, fps, min_clip_duration, max_clip_duration)
        return _kts_plus_scene(
            video_path, dino_encoder, total_frames, fps,
            scene_threshold, kts_n_segments, fps_for_features,
            min_clip_duration, max_clip_duration,
        )

    raise ValueError(f"Unknown segmentation method: {method}")


def _fixed_segments(
    total_frames: int, fps: float, min_dur: float, max_dur: float
) -> list[dict]:
    chunk_frames = int(max_dur * fps)
    segments = []
    i = 0
    clip_id = 0
    while i < total_frames:
        e = min(i + chunk_frames, total_frames)
        if (e - i) / fps >= min_dur or not segments:
            segments.append({
                "clip_id": clip_id,
                "start_frame": i,
                "end_frame": e,
                "start_time": i / fps,
                "end_time": e / fps,
                "duration": (e - i) / fps,
                "keyframes": [i + (e - i) // 2],
            })
            clip_id += 1
        i = e
    return segments


def _kts_global(
    video_path, dino_encoder, total_frames, fps,
    n_segments, fps_for_features, min_dur, max_dur,
) -> list[dict]:
    frames, frame_indices = extract_frames_at_fps(
        video_path, target_fps=fps_for_features, size=(224, 224)
    )
    features = dino_encoder.encode_frames_batch(frames)  # [T, D]
    cps = kernel_temporal_segmentation(features, n_segments=n_segments)

    # Map feature-space change points back to frame indices
    frame_cps = [frame_indices[cp] for cp in cps if cp < len(frame_indices)]

    from .scene_detector import boundaries_to_segments, ShotBoundary
    pseudo_boundaries = [ShotBoundary(f, f / fps, 1.0) for f in frame_cps]
    return _add_keyframes(
        boundaries_to_segments(pseudo_boundaries, total_frames, fps, min_dur, max_dur)
    )


def _kts_plus_scene(
    video_path, dino_encoder, total_frames, fps,
    scene_threshold, n_segments, fps_for_features, min_dur, max_dur,
) -> list[dict]:
    # 1. Hard cuts
    shot_boundaries = detect_shot_boundaries(video_path, threshold=scene_threshold)
    shot_segs = boundaries_to_segments(shot_boundaries, total_frames, fps, 1.0, max_dur)

    # 2. KTS inside each shot that's long enough
    final_segs = []
    clip_id = 0
    for shot in shot_segs:
        dur = shot["duration"]
        sf, ef = shot["start_frame"], shot["end_frame"]

        if dur < min_dur * 2 or dino_encoder is None:
            shot["clip_id"] = clip_id
            shot["keyframes"] = [sf + (ef - sf) // 2]
            final_segs.append(shot)
            clip_id += 1
            continue

        frames, fidxs = extract_frames_at_fps(
            video_path, target_fps=fps_for_features,
            start_frame=sf, end_frame=ef, size=(224, 224)
        )
        if len(frames) < 2:
            shot["clip_id"] = clip_id
            shot["keyframes"] = [sf + (ef - sf) // 2]
            final_segs.append(shot)
            clip_id += 1
            continue

        feats = dino_encoder.encode_frames_batch(frames)
        max_segs = max(1, int(dur / min_dur))
        cps = kernel_temporal_segmentation(feats, n_segments=n_segments, max_segments=max_segs)
        frame_cps = [fidxs[cp] for cp in cps if cp < len(fidxs)]

        all_cuts = sorted({sf} | set(frame_cps) | {ef})
        for i in range(len(all_cuts) - 1):
            s, e = all_cuts[i], all_cuts[i + 1]
            seg_dur = (e - s) / fps
            if seg_dur >= min_dur:
                final_segs.append({
                    "clip_id": clip_id,
                    "start_frame": s,
                    "end_frame": e,
                    "start_time": s / fps,
                    "end_time": e / fps,
                    "duration": seg_dur,
                    "keyframes": [s + (e - s) // 2],
                })
                clip_id += 1

    return final_segs


def _add_keyframes(segments: list[dict]) -> list[dict]:
    for seg in segments:
        if "keyframes" not in seg:
            s, e = seg["start_frame"], seg["end_frame"]
            seg["keyframes"] = [s + (e - s) // 2]
    return segments


# Re-export for convenience
from .scene_detector import boundaries_to_segments
