"""SAM-based image segmentation module."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from config import SegmentationConfig

MaskStrategy = Literal["largest", "union"]


class SamSegmenter:
    """
    Segment Anything (SAM) wrapper.

    Input:  RGB uint8 numpy array (H, W, 3)
    Output: binary bool mask (H, W)
    """

    def __init__(self, config: SegmentationConfig, device: str = "cpu"):
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        import torch

        sam = sam_model_registry[config.model_type](checkpoint=config.checkpoint)
        sam.to(device=device)
        sam.eval()

        self._torch = torch
        self._device = device
        self._strategy: MaskStrategy = config.strategy  # type: ignore[assignment]
        self._person_prior_weight = float(np.clip(config.person_prior_weight, 0.0, 1.0))
        self._generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=config.points_per_side,
            pred_iou_thresh=config.pred_iou_thresh,
            stability_score_thresh=config.stability_score_thresh,
        )

    def segment(self, image: np.ndarray) -> np.ndarray:
        img = _prepare_image(image)
        h, w = img.shape[:2]

        with self._torch.inference_mode():
            if self._device.startswith("cuda"):
                with self._torch.autocast(device_type="cuda", dtype=self._torch.float16):
                    masks = self._generator.generate(img)
            else:
                masks = self._generator.generate(img)

        return _select_mask(masks, h, w, self._strategy, self._person_prior_weight)


def _prepare_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim != 3:
        raise ValueError("image must be a 3D numpy array (H, W, C)")
    img = image[:, :, :3] if image.shape[2] == 4 else image
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            img = np.clip(img, 0.0, 1.0)
            img = (img * 255.0).round().astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def _select_mask(
    masks: list[dict],
    h: int,
    w: int,
    strategy: MaskStrategy,
    person_prior_weight: float,
) -> np.ndarray:
    if not masks:
        return np.zeros((h, w), dtype=bool)

    if strategy == "union":
        out = np.zeros((h, w), dtype=bool)
        for m in masks:
            seg = m.get("segmentation")
            if seg is not None:
                out |= seg.astype(bool)
        return out

    # Production default: score masks by area + centered human-like shape prior.
    best, best_score = None, -1.0
    cx, cy = w / 2.0, h / 2.0
    for m in masks:
        seg = m.get("segmentation")
        if seg is None:
            continue
        area = float(m.get("area", int(np.count_nonzero(seg))))
        ys, xs = np.where(seg)
        if ys.size == 0:
            continue
        sx0, sx1 = float(xs.min()), float(xs.max())
        sy0, sy1 = float(ys.min()), float(ys.max())
        bw = max(1.0, sx1 - sx0 + 1.0)
        bh = max(1.0, sy1 - sy0 + 1.0)
        aspect = bw / bh
        center_dist = np.sqrt(((xs.mean() - cx) / max(w, 1.0)) ** 2 + ((ys.mean() - cy) / max(h, 1.0)) ** 2)
        # Human prior: centered + taller-than-wide tends to represent person in portrait/lifestyle images.
        shape_score = (1.0 - min(center_dist, 1.0)) + (1.0 if 0.25 <= aspect <= 0.95 else 0.0)
        score = (1.0 - person_prior_weight) * area + person_prior_weight * (shape_score * area * 0.15)
        if score > best_score:
            best_score = score
            best = seg

    if best is None:
        return np.zeros((h, w), dtype=bool)
    return best.astype(bool)
