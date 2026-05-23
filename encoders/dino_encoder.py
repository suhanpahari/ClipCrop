"""
DINOv2 encoder for dense patch features and CLS token embeddings.

DINOv2 is augmentation-invariant (viewpoint, illumination, scale) and
produces semantically rich patch tokens useful for:
  - KTS segmentation features (CLS or patch mean)
  - Object-level feature extraction (patch features per mask region)
  - Coarse visual similarity
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class DINOEncoder:
    def __init__(
        self,
        model_name: str = "facebook/dinov2-large",
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        # DINOv2-large: embed_dim=1024, patch_size=14
        self.embed_dim = self.model.config.hidden_size
        self.patch_size = self.model.config.patch_size

    @torch.inference_mode()
    def encode_image_full(
        self, image: np.ndarray | Image.Image
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Encode a single image, returning both CLS token and patch tokens.

        Returns:
            cls_token: [D] float32 L2-normalized global embedding.
            patch_tokens: [N_patches, D] float32 patch-level features.
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        last_hidden = outputs.last_hidden_state  # [1, 1+N_patches, D]
        cls = last_hidden[0, 0]
        patches = last_hidden[0, 1:]
        cls = F.normalize(cls, dim=-1)
        return cls.cpu().float().numpy(), patches.cpu().float().numpy()

    @torch.inference_mode()
    def encode_image(self, image: np.ndarray | Image.Image) -> np.ndarray:
        """CLS-only embedding. Returns [D] float32 L2-normalized."""
        cls, _ = self.encode_image_full(image)
        return cls

    @torch.inference_mode()
    def encode_frames_batch(
        self,
        frames: np.ndarray,
        batch_size: int = 16,
        return_patches: bool = False,
    ) -> np.ndarray:
        """
        Encode a batch of frames using CLS tokens (or mean patches).

        Args:
            frames: [T, H, W, 3] uint8 RGB.
            batch_size: GPU batch size.
            return_patches: If True, returns [T, N_patches, D]; else [T, D].

        Returns:
            [T, D] CLS embeddings (L2-normalized) or [T, N_patches, D] patches.
        """
        all_out = []
        for i in range(0, len(frames), batch_size):
            batch_imgs = [Image.fromarray(f) for f in frames[i:i+batch_size]]
            inputs = self.processor(images=batch_imgs, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            last_hidden = outputs.last_hidden_state  # [B, 1+N, D]
            if return_patches:
                patches = last_hidden[:, 1:, :]  # [B, N, D]
                all_out.append(patches.cpu().float().numpy())
            else:
                cls = last_hidden[:, 0, :]  # [B, D]
                cls = F.normalize(cls, dim=-1)
                all_out.append(cls.cpu().float().numpy())
        return np.concatenate(all_out, axis=0)

    @torch.inference_mode()
    def encode_clip(self, frames: np.ndarray, batch_size: int = 16) -> np.ndarray:
        """
        Mean-pool CLS tokens across frames to get a clip-level embedding.
        Returns [D] float32 L2-normalized.
        """
        frame_embs = self.encode_frames_batch(frames, batch_size=batch_size)
        clip_emb = frame_embs.mean(axis=0)
        norm = np.linalg.norm(clip_emb) + 1e-8
        return clip_emb / norm

    @torch.inference_mode()
    def extract_masked_features(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Extract mean DINOv2 patch features within a binary mask region.

        Args:
            image: [H, W, 3] uint8 RGB.
            mask: [H, W] binary mask (bool or uint8), same spatial size as image.

        Returns:
            [D] float32 mean feature vector for the masked region.
        """
        if isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image)
        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        patches = outputs.last_hidden_state[0, 1:]  # [N, D]

        # Map mask to patch grid
        H = pil_img.height
        W = pil_img.width
        ph = H // self.patch_size
        pw = W // self.patch_size
        n_patches = ph * pw

        if len(patches) != n_patches:
            # Truncate to min
            n_patches = min(len(patches), n_patches)
            patches = patches[:n_patches]

        # Downsample mask to patch grid
        mask_small = np.array(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (pw, ph), Image.NEAREST
            )
        ) > 127
        patch_mask = mask_small.flatten()[:n_patches]

        if patch_mask.sum() == 0:
            # Fall back to global mean
            mean_feat = patches.mean(dim=0)
        else:
            selected = patches[torch.from_numpy(patch_mask).to(self.device)]
            mean_feat = selected.mean(dim=0)

        mean_feat = F.normalize(mean_feat, dim=-1)
        return mean_feat.cpu().float().numpy()
