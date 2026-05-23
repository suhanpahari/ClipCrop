"""
CLIP encoder for image and video clip embedding.

Uses openai/clip-vit-large-patch14 via HuggingFace transformers.
For video clips, encodes each frame independently then mean-pools.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


class CLIPEncoder:
    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.embed_dim = self.model.config.projection_dim  # 768 for ViT-L/14

    @torch.inference_mode()
    def encode_image(self, image: np.ndarray | Image.Image) -> np.ndarray:
        """
        Encode a single image.
        Args:
            image: HWC uint8 RGB numpy array or PIL Image.
        Returns:
            [D] float32 L2-normalized embedding.
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**inputs)
        feats = F.normalize(feats, dim=-1)
        return feats[0].cpu().float().numpy()

    @torch.inference_mode()
    def encode_frames_batch(
        self,
        frames: np.ndarray,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Encode a batch of frames independently.
        Args:
            frames: [T, H, W, 3] uint8 RGB.
        Returns:
            [T, D] float32 L2-normalized per-frame embeddings.
        """
        all_feats = []
        for i in range(0, len(frames), batch_size):
            batch = [Image.fromarray(f) for f in frames[i:i+batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            feats = self.model.get_image_features(**inputs)
            feats = F.normalize(feats, dim=-1)
            all_feats.append(feats.cpu().float().numpy())
        return np.concatenate(all_feats, axis=0)

    @torch.inference_mode()
    def encode_clip(
        self,
        frames: np.ndarray,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Encode a video clip as a single embedding (mean-pooled over frames).
        Args:
            frames: [T, H, W, 3] uint8 RGB.
        Returns:
            [D] float32 L2-normalized clip embedding.
        """
        frame_embs = self.encode_frames_batch(frames, batch_size=batch_size)
        clip_emb = frame_embs.mean(axis=0)
        norm = np.linalg.norm(clip_emb) + 1e-8
        return clip_emb / norm

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        """Encode a text string. Returns [D] float32 L2-normalized embedding."""
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        feats = self.model.get_text_features(**inputs)
        feats = F.normalize(feats, dim=-1)
        return feats[0].cpu().float().numpy()
