"""
V-JEPA 2 / V-JEPA 2.1 encoder wrapper.

Loads from HuggingFace (facebook/vjepa2-vitl-fpc64-256 or similar).
Falls back to gracefully returning None embeddings if the model is not
available, so the rest of the pipeline can run CLIP+DINO only.

V-JEPA 2.1 key properties (arxiv 2603.14482):
  - Dense Predictive Loss over both visible and masked tokens
  - Deep Self-Supervision across intermediate layers
  - Spatially and temporally consistent latent space
  - Robust to lighting, scale, viewpoint — ideal for semantic retrieval

Input: sequence of video frames as a [T, C, H, W] tensor (normalized).
Output: patch-mean or CLS-pooled latent embedding [D].
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# Known V-JEPA 2 model IDs on HuggingFace (in preference order)
_VJEPA2_MODEL_IDS = [
    "facebook/vjepa2-vitl-fpc64-256",
    "facebook/vjepa2-vitb-fpc16-224",
    "facebook/vjepa2-vith-fpc64-256",
]


class VJEPAEncoder:
    """
    Wraps the V-JEPA 2 context encoder for clip-level embedding.

    The context encoder processes the visible (unmasked) tokens and produces
    spatially and temporally grounded latent representations.  We mean-pool
    all output tokens to produce a single clip embedding.
    """

    def __init__(
        self,
        model_name: str = "facebook/vjepa2-vitl-fpc64-256",
        device: str = "cuda",
        num_frames: int = 8,
        img_size: int = 256,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_frames = num_frames
        self.img_size = img_size
        self.embed_dim: int | None = None
        self.model = None
        self._load(model_name)

    def _load(self, model_name: str):
        candidates = [model_name] + [m for m in _VJEPA2_MODEL_IDS if m != model_name]
        for mid in candidates:
            try:
                self.model, self.embed_dim = self._try_load(mid)
                print(f"[VJEPAEncoder] Loaded {mid} (dim={self.embed_dim})")
                self._model_name = mid
                return
            except Exception as e:
                print(f"[VJEPAEncoder] Could not load {mid}: {e}")
        print("[VJEPAEncoder] WARNING: No V-JEPA model available. Embeddings will be None.")

    def _try_load(self, model_name: str):
        """Try loading via transformers AutoModel (works if HF has the model)."""
        from transformers import AutoModel, AutoProcessor
        try:
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            ).to(self.device).eval()
            # Probe embedding dimension from config
            dim = getattr(model.config, "hidden_size", None) or getattr(model.config, "embed_dim", 1024)
            return model, dim
        except Exception:
            # Try without trust_remote_code
            model = AutoModel.from_pretrained(model_name).to(self.device).eval()
            dim = getattr(model.config, "hidden_size", 1024)
            return model, dim

    def available(self) -> bool:
        return self.model is not None

    @torch.inference_mode()
    def _preprocess_frames(self, frames: np.ndarray) -> torch.Tensor:
        """
        Convert [T, H, W, 3] uint8 RGB to [1, T, C, H, W] tensor.
        transformers VJEPA2 expects (batch, num_frames, channels, height, width).
        """
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)
        std  = torch.tensor([0.229, 0.224, 0.225], device=self.device)

        imgs = []
        dtype = next(self.model.parameters()).dtype
        for frame in frames:
            pil = Image.fromarray(frame).resize((self.img_size, self.img_size), Image.BILINEAR)
            arr = torch.from_numpy(np.array(pil, dtype=np.float32) / 255.0)  # [H, W, C]
            arr = arr.permute(2, 0, 1).to(self.device)   # [C, H, W] on device
            arr = (arr - mean[:, None, None]) / std[:, None, None]
            imgs.append(arr.to(dtype))

        # Stack to [T, C, H, W], add batch → [1, T, C, H, W]
        return torch.stack(imgs, dim=0).unsqueeze(0)

    @torch.inference_mode()
    def _forward(self, video_tensor: torch.Tensor) -> np.ndarray:
        """Run context encoder and mean-pool all output tokens.
        video_tensor: [1, T, C, H, W] as expected by VJEPA2Model.
        """
        out = self.model(pixel_values_videos=video_tensor)
        if hasattr(out, "last_hidden_state"):
            tokens = out.last_hidden_state  # [1, N_tokens, D]
        elif hasattr(out, "pooler_output") and out.pooler_output is not None:
            emb = F.normalize(out.pooler_output[0].float(), dim=-1)
            return emb.cpu().numpy()
        else:
            tokens = out[0]

        # Mean-pool all spatiotemporal patch tokens
        emb = tokens[0].mean(dim=0).float()   # [D]
        emb = F.normalize(emb, dim=-1)
        return emb.cpu().numpy()

    def encode_clip(self, frames: np.ndarray) -> np.ndarray | None:
        """
        Encode a video clip.

        Args:
            frames: [T, H, W, 3] uint8 RGB.  Will be resampled to self.num_frames.

        Returns:
            [D] float32 L2-normalized embedding, or None if model unavailable.
        """
        if self.model is None:
            return None

        # Uniformly subsample to num_frames
        T = len(frames)
        if T != self.num_frames:
            indices = np.linspace(0, T - 1, self.num_frames, dtype=int)
            frames = frames[indices]

        video_tensor = self._preprocess_frames(frames)
        return self._forward(video_tensor)

    def encode_image(self, image: np.ndarray) -> np.ndarray | None:
        """Treat a single image as a 1-frame video, replicated to num_frames."""
        if self.model is None:
            return None
        frames = np.stack([image] * self.num_frames, axis=0)
        return self.encode_clip(frames)

    @torch.inference_mode()
    def predictive_score(
        self,
        query_frames: np.ndarray,
        candidate_embedding: np.ndarray,
    ) -> float:
        """
        JEPA predictive compatibility score (Section 5.4 of CLAUDE.md).

        Uses the context encoder output as a "predicted continuation" and
        scores how well the candidate embedding aligns with it.

        Returns cosine similarity in [-1, 1].
        """
        query_emb = self.encode_clip(query_frames)
        if query_emb is None:
            return 0.0
        return float(np.dot(query_emb, candidate_embedding))
