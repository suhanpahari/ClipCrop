"""
Scene / shot boundary detector using OpenCV histogram differences.

Acts as a fast first-pass before KTS. Detects hard cuts based on
frame-to-frame HSV histogram distance — same signal as PySceneDetect
content-detector, but without the extra dependency.
"""

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class ShotBoundary:
    frame_idx: int
    time_sec: float
    score: float


def detect_shot_boundaries(
    video_path: str,
    threshold: float = 27.0,
    min_gap_frames: int = 10,
    subsample: int = 1,
) -> list[ShotBoundary]:
    """
    Detect hard-cut shot boundaries using HSV histogram difference.

    Args:
        video_path: Path to video file.
        threshold: Content-change score threshold (27 matches PySceneDetect default).
        min_gap_frames: Minimum frames between consecutive boundaries.
        subsample: Process every nth frame (1 = every frame).

    Returns:
        Sorted list of ShotBoundary objects.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    boundaries: list[ShotBoundary] = []
    prev_hist = None
    frame_idx = 0
    last_boundary = -min_gap_frames

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % subsample == 0:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist(
                [hsv], [0, 1], None, [50, 60], [0, 180, 0, 256]
            )
            cv2.normalize(hist, hist)
            hist = hist.flatten()

            if prev_hist is not None:
                score = float(cv2.compareHist(
                    prev_hist.reshape(50, 60),
                    hist.reshape(50, 60),
                    cv2.HISTCMP_CHISQR_ALT,
                ))
                if score > threshold and (frame_idx - last_boundary) >= min_gap_frames:
                    boundaries.append(ShotBoundary(
                        frame_idx=frame_idx,
                        time_sec=frame_idx / fps,
                        score=score,
                    ))
                    last_boundary = frame_idx

            prev_hist = hist

        frame_idx += 1

    cap.release()
    return boundaries


def boundaries_to_segments(
    boundaries: list[ShotBoundary],
    total_frames: int,
    fps: float,
    min_duration: float = 2.0,
    max_duration: float = 60.0,
) -> list[dict]:
    """
    Convert boundary list to clip segments with merged short shots.

    Returns list of dicts: {clip_id, start_frame, end_frame, start_time, end_time}.
    """
    boundary_frames = sorted({b.frame_idx for b in boundaries})
    all_cuts = [0] + boundary_frames + [total_frames]

    # Merge segments shorter than min_duration
    merged = []
    acc_start = 0
    for i in range(len(all_cuts) - 1):
        s, e = all_cuts[i], all_cuts[i + 1]
        dur = (e - s) / fps
        if dur < min_duration and merged:
            # extend last merged segment
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Split segments longer than max_duration evenly
    final = []
    for s, e in merged:
        dur = (e - s) / fps
        if dur > max_duration:
            n = int(np.ceil(dur / max_duration))
            chunk = (e - s) // n
            for k in range(n):
                cs = s + k * chunk
                ce = s + (k + 1) * chunk if k < n - 1 else e
                final.append((cs, ce))
        else:
            final.append((s, e))

    segments = []
    for i, (s, e) in enumerate(final):
        segments.append({
            "clip_id": i,
            "start_frame": s,
            "end_frame": e,
            "start_time": s / fps,
            "end_time": e / fps,
            "duration": (e - s) / fps,
        })
    return segments
