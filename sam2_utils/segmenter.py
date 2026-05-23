"""
SAM 2 segmenter wrapper.

Provides automatic mask generation for images and keyframes.
Falls back gracefully when the sam2 package is not installed.

Install with:
    pip install git+https://github.com/facebookresearch/segment-anything-2.git
"""

from __future__ import annotations
import numpy as np


class SAM2Segmenter:
    """
    Wraps SAM 2 automatic mask generation for use in the reranker.

    Attributes:
        available: True if SAM 2 was successfully loaded.
    """

    def __init__(
        self,
        model_cfg: str = "sam2_hiera_l.yaml",
        checkpoint: str = "checkpoints/sam2_hiera_large.pt",
        device: str = "cuda",
        points_per_side: int = 32,
        pred_iou_thresh: float = 0.86,
        stability_score_thresh: float = 0.92,
        box_nms_thresh: float = 0.7,
        min_mask_area: int = 200,
        max_masks_per_frame: int = 8,
    ):
        self.available = False
        self.min_area = min_mask_area
        self.max_masks = max_masks_per_frame
        self._generator = None

        try:
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

            sam2 = build_sam2(model_cfg, checkpoint, device=device)
            self._generator = SAM2AutomaticMaskGenerator(
                model=sam2,
                points_per_side=points_per_side,
                pred_iou_thresh=pred_iou_thresh,
                stability_score_thresh=stability_score_thresh,
                box_nms_thresh=box_nms_thresh,
            )
            self.available = True
            print(f"[SAM2Segmenter] Loaded {checkpoint}")
        except ImportError:
            print("[SAM2Segmenter] sam2 package not installed — object matching disabled.")
        except FileNotFoundError:
            print(f"[SAM2Segmenter] Checkpoint not found: {checkpoint} — object matching disabled.")
        except Exception as e:
            print(f"[SAM2Segmenter] Failed to load SAM2: {e} — object matching disabled.")

    def generate_masks(self, image: np.ndarray) -> list[np.ndarray]:
        """
        Generate object masks for an image.

        Args:
            image: [H, W, 3] uint8 RGB.

        Returns:
            List of binary masks [H, W] bool, sorted by area descending,
            filtered by min_area and capped at max_masks.
            Empty list if SAM2 is not available.
        """
        if not self.available or self._generator is None:
            return []

        masks_data = self._generator.generate(image)

        # Filter small / huge masks, keep top-N by predicted IoU
        masks_data = [
            m for m in masks_data
            if m["area"] >= self.min_area and m["area"] < 0.9 * image.shape[0] * image.shape[1]
        ]
        masks_data.sort(key=lambda m: m["predicted_iou"], reverse=True)
        masks_data = masks_data[:self.max_masks]

        return [m["segmentation"].astype(bool) for m in masks_data]
