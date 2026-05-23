"""
Query encoding: maps image or short video queries into the same fused embedding space
used during indexing.
"""

from __future__ import annotations
import numpy as np
from pathlib import Path
from PIL import Image

from encoders.clip_encoder import CLIPEncoder
from encoders.dino_encoder import DINOEncoder
from encoders.vjepa_encoder import VJEPAEncoder
from encoders.fusion import fuse_embeddings
from segmentation.video_utils import extract_frames_uniform, get_video_info


class QueryEncoder:
    def __init__(
        self,
        clip_enc: CLIPEncoder | None,
        dino_enc: DINOEncoder | None,
        vjepa_enc: VJEPAEncoder | None,
        num_frames: int = 8,
        batch_size: int = 8,
    ):
        self.clip_enc = clip_enc
        self.dino_enc = dino_enc
        self.vjepa_enc = vjepa_enc
        self.num_frames = num_frames
        self.batch_size = batch_size

    def encode_image_path(self, image_path: str) -> np.ndarray:
        """Encode a query image from disk."""
        img = np.array(Image.open(image_path).convert("RGB"))
        return self.encode_image(img)

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        """
        Encode a single query image.
        Replicates the image to num_frames for V-JEPA temporal encoding.
        """
        clip_emb  = self.clip_enc.encode_image(image) if self.clip_enc else None
        dino_emb  = self.dino_enc.encode_image(image) if self.dino_enc else None
        vjepa_emb = self.vjepa_enc.encode_image(image) if (
            self.vjepa_enc and self.vjepa_enc.available()
        ) else None
        return fuse_embeddings(vjepa_emb, clip_emb, dino_emb)

    def encode_video_path(self, video_path: str) -> np.ndarray:
        """Encode a short query video clip from disk."""
        info = get_video_info(video_path)
        frames = extract_frames_uniform(
            video_path,
            n_frames=self.num_frames,
            size=(224, 224),
        )
        return self.encode_frames(frames)

    def encode_frames(self, frames: np.ndarray) -> np.ndarray:
        """
        Encode an array of video frames [T, H, W, 3] into a fused query embedding.
        """
        clip_emb  = self.clip_enc.encode_clip(frames, batch_size=self.batch_size) if self.clip_enc else None
        dino_emb  = self.dino_enc.encode_clip(frames, batch_size=self.batch_size) if self.dino_enc else None
        vjepa_emb = self.vjepa_enc.encode_clip(frames) if (
            self.vjepa_enc and self.vjepa_enc.available()
        ) else None
        return fuse_embeddings(vjepa_emb, clip_emb, dino_emb)
