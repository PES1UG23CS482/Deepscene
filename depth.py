"""Monocular depth estimation module (Depth Anything / MiDaS)."""

from __future__ import annotations

import numpy as np

from config import DepthConfig


_MODEL_IDS = {
    # Depth Anything V1 (legacy; still valid for reproducibility)
    "depth_anything": {
        "small": "LiheYoung/depth-anything-small-hf",
        "base": "LiheYoung/depth-anything-base-hf",
        "large": "LiheYoung/depth-anything-large-hf",
    },
    # Depth Anything V2 — stronger monocular depth (recommended default)
    "depth_anything_v2": {
        "small": "depth-anything/Depth-Anything-V2-Small-hf",
        "base": "depth-anything/Depth-Anything-V2-Base-hf",
        "large": "depth-anything/Depth-Anything-V2-Large-hf",
    },
    "midas": {
        "dpt_hybrid": "Intel/dpt-hybrid-midas",
        "dpt_large": "Intel/dpt-large",
    },
}


class DepthEstimator:
    """
    Input:  RGB numpy array (H, W, 3)
    Output: float32 depth map (H, W) normalized to [0, 1]
    """

    def __init__(self, config: DepthConfig, device: str = "cpu"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        model_id = config.model_id or _MODEL_IDS[config.backend][config.model_size]
        self._processor = AutoImageProcessor.from_pretrained(model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(model_id)
        self._model.to(device).eval()
        self._torch = torch
        self._device = device

    def estimate(self, image: np.ndarray) -> np.ndarray:
        torch = self._torch
        img = _to_float_rgb(image)
        h, w = img.shape[:2]

        inputs = self._processor(images=img, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            if self._device.startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    pred = self._model(**inputs).predicted_depth
            else:
                pred = self._model(**inputs).predicted_depth

            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False,
            ).squeeze(1)
            depth = pred[0].float().cpu().numpy()

        d_min, d_max = float(depth.min()), float(depth.max())
        if d_max - d_min < 1e-8:
            return np.zeros((h, w), dtype=np.float32)
        return ((depth - d_min) / (d_max - d_min)).astype(np.float32)


def _to_float_rgb(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim != 3:
        raise ValueError("image must be 3D numpy array")
    img = image[:, :, :3] if image.shape[2] == 4 else image
    if np.issubdtype(img.dtype, np.floating):
        return np.clip(img, 0.0, 1.0).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.float32) / 255.0
