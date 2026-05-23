"""Shared video frame extraction utilities."""

import cv2
import numpy as np


def get_video_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "duration": cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0),
    }
    cap.release()
    return info


def extract_frames_uniform(
    video_path: str,
    n_frames: int,
    start_frame: int = 0,
    end_frame: int | None = None,
    size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """
    Extract n_frames uniformly from [start_frame, end_frame).
    Returns: [n_frames, H, W, 3] uint8 RGB array.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if end_frame is None:
        end_frame = total

    indices = np.linspace(start_frame, end_frame - 1, n_frames, dtype=int)
    frames = []
    prev_idx = -1
    for idx in indices:
        if idx != prev_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            frames.append(np.zeros((*size, 3), dtype=np.uint8))
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
        prev_idx = idx

    cap.release()
    return np.stack(frames, axis=0)


def extract_frames_at_fps(
    video_path: str,
    target_fps: float = 1.0,
    start_frame: int = 0,
    end_frame: int | None = None,
    size: tuple[int, int] = (224, 224),
) -> tuple[np.ndarray, list[int]]:
    """
    Extract frames at target_fps. Returns (frames array, frame_indices).
    """
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if end_frame is None:
        end_frame = total

    step = max(1, int(video_fps / target_fps))
    indices = list(range(start_frame, end_frame, step))

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            frames.append(np.zeros((*size, 3), dtype=np.uint8))
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
            frames.append(frame)

    cap.release()
    if not frames:
        return np.zeros((1, *size, 3), dtype=np.uint8), [start_frame]
    return np.stack(frames, axis=0), indices


def extract_single_frame(
    video_path: str,
    frame_idx: int,
    size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Extract a single frame as [H, W, 3] uint8 RGB."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return np.zeros((*size, 3), dtype=np.uint8)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
