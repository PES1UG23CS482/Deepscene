"""Semantic scene understanding for ADE20K-style placement and lighting.

Uses a SegFormer model fine-tuned on ADE20K to segment floor, wall, table, sky,
and derives placement masks + luminance-based lighting weights for sampling.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from config import PlacementConfig

logger = logging.getLogger(__name__)


class PlacementSurface(Enum):
    """Where an object category may legally sit."""
    FLOOR_ONLY = "floor_only"
    FLOOR_OR_TABLE = "floor_or_table"
    FLOOR_OR_CORNER = "floor_or_corner"


# Keyword → surface rule (first match wins)
_OBJECT_RULES: list[tuple[list[str], PlacementSurface]] = [
    (["chair", "stool", "sofa", "couch", "bench", "ottoman"], PlacementSurface.FLOOR_ONLY),
    (["lamp", "light", "lantern", "chandelier", "sconce"], PlacementSurface.FLOOR_OR_TABLE),
    (["plant", "potted", "flower", "vase", "tree", "fern", "succulent"], PlacementSurface.FLOOR_OR_CORNER),
]

# ADE20K label substrings → category mask name (matched case-insensitively on model id2label)
_LABEL_FLOOR = ("floor", "rug", "carpet", "ground", "earth", "field", "path", "runway", "sand")
_LABEL_WALL = ("wall", "partition")
_LABEL_TABLE = ("table", "desk", "counter", "countertop", "island", "nightstand", "shelf")
_LABEL_SKY = ("sky", "cloud")


def classify_object_surface(prompt_fragment: str) -> PlacementSurface:
    """Map a short object description to a placement surface rule."""
    low = prompt_fragment.lower()
    for keywords, surface in _OBJECT_RULES:
        for kw in keywords:
            if kw in low:
                return surface
    return PlacementSurface.FLOOR_ONLY


@dataclass
class SemanticSceneMaps:
    """Binary maps (H, W) uint8 0/1 aligned with input image."""
    floor: np.ndarray
    wall: np.ndarray
    table: np.ndarray
    sky: np.ndarray
    # Union of surfaces where rigid objects may sit
    support_floor: np.ndarray
    support_table: np.ndarray
    # Regions to never place synthetic objects (semantic impossibility)
    forbidden: np.ndarray
    # Soft weights for placement sampling (bright = higher)
    lighting_weight: np.ndarray
    # Optional raw class ids for debugging
    label_map: Optional[np.ndarray] = None


class SemanticSceneAnalyzer:
    """ADE20K semantic segmentation + luminance-based lighting zones."""

    def __init__(self, pc: PlacementConfig, device: str = "cpu"):
        self._pc = pc
        self._device = device
        self._processor = None
        self._model = None
        self._id2label: dict[int, str] = {}
        self._semantic_disabled = False

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        if not self._pc.semantic_placement_enabled:
            return False
        try:
            import torch
            from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

            mid = self._pc.segformer_model_id
            logger.info("Loading semantic segmentation: %s", mid)
            self._processor = AutoImageProcessor.from_pretrained(mid)
            self._model = SegformerForSemanticSegmentation.from_pretrained(mid)
            self._model.to(self._device).eval()
            self._id2label = dict(self._model.config.id2label)
            return True
        except Exception as e:
            logger.warning("Semantic segmentation unavailable (%s) — falling back to geometry only", e)
            self._semantic_disabled = True
            return False

    def analyze(self, image_rgb: np.ndarray) -> SemanticSceneMaps:
        """Run SegFormer + lighting map. Always returns valid arrays (fallback if model missing)."""
        h, w = image_rgb.shape[:2]
        lighting_weight = _compute_lighting_weights(image_rgb, self._pc)

        if not self._pc.semantic_placement_enabled or self._semantic_disabled:
            return _fallback_maps(h, w, lighting_weight)
        if not self._ensure_model():
            return _fallback_maps(h, w, lighting_weight)

        import torch

        inputs = self._processor(images=image_rgb, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self._model(**inputs)
            logits = out.logits
            logits = torch.nn.functional.interpolate(
                logits,
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.int32)

        floor = np.zeros((h, w), dtype=np.uint8)
        wall = np.zeros((h, w), dtype=np.uint8)
        table = np.zeros((h, w), dtype=np.uint8)
        sky = np.zeros((h, w), dtype=np.uint8)

        for cid, name in self._id2label.items():
            cid_int = int(cid) if not isinstance(cid, int) else cid
            nl = str(name).lower()
            if any(s in nl for s in _LABEL_FLOOR):
                floor[pred == cid_int] = 1
            if any(s in nl for s in _LABEL_WALL):
                wall[pred == cid_int] = 1
            if any(s in nl for s in _LABEL_TABLE):
                table[pred == cid_int] = 1
            if any(s in nl for s in _LABEL_SKY):
                sky[pred == cid_int] = 1

        # Morphological cleanup
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for m in (floor, wall, table, sky):
            m[:] = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

        support_floor = floor.copy()
        support_table = table.copy()
        forbidden = np.clip(wall.astype(np.int32) + sky.astype(np.int32), 0, 1).astype(np.uint8)

        logger.info(
            "Semantic: floor=%.1f%% wall=%.1f%% table=%.1f%% sky=%.1f%% forbidden=%.1f%%",
            100 * np.mean(floor),
            100 * np.mean(wall),
            100 * np.mean(table),
            100 * np.mean(sky),
            100 * np.mean(forbidden),
        )

        return SemanticSceneMaps(
            floor=floor,
            wall=wall,
            table=table,
            sky=sky,
            support_floor=support_floor,
            support_table=support_table,
            forbidden=forbidden,
            lighting_weight=lighting_weight,
            label_map=pred,
        )


def _fallback_maps(h: int, w: int, lighting_weight: np.ndarray) -> SemanticSceneMaps:
    """No segmentation: treat lower band as floor proxy, no walls/sky."""
    floor = np.zeros((h, w), dtype=np.uint8)
    floor[int(h * 0.55) :, :] = 1
    z = np.zeros((h, w), dtype=np.uint8)
    return SemanticSceneMaps(
        floor=floor,
        wall=z.copy(),
        table=z.copy(),
        sky=z.copy(),
        support_floor=floor,
        support_table=z.copy(),
        forbidden=z.copy(),
        lighting_weight=lighting_weight,
        label_map=None,
    )


def _compute_lighting_weights(image_rgb: np.ndarray, pc: PlacementConfig) -> np.ndarray:
    """Bright regions → higher weight (plausible illumination for new objects)."""
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(3.0, min(h, w) * 0.02))
    g_min, g_max = float(gray.min()), float(gray.max())
    if g_max - g_min < 1e-6:
        return np.ones((h, w), dtype=np.float32)

    lum = (gray - g_min) / (g_max - g_min)
    gamma = max(0.5, pc.lighting_gamma)
    bright_bias = np.power(lum, 1.0 / gamma)
    lo = float(pc.lighting_weight_floor)
    wmap = lo + (1.0 - lo) * bright_bias
    return wmap.astype(np.float32)


def corner_mask(h: int, w: int, *, y_start_ratio: float = 0.5, edge_ratio: float = 0.14) -> np.ndarray:
    """Floor-adjacent left/right strips (typical room corners)."""
    m = np.zeros((h, w), dtype=np.uint8)
    y0 = int(h * y_start_ratio)
    m[y0:, : int(w * edge_ratio)] = 1
    m[y0:, int(w * (1.0 - edge_ratio)) :] = 1
    return m


def build_semantic_placement_mask(
    base_ground: np.ndarray,
    person_mask: np.ndarray,
    semantic: SemanticSceneMaps,
    surface: PlacementSurface,
) -> np.ndarray:
    """Intersect geometric ground with semantic rules + forbidden regions."""
    h, w = base_ground.shape
    floor_s = semantic.support_floor.astype(np.uint8)
    table_s = semantic.support_table.astype(np.uint8)
    forbid = semantic.forbidden.astype(np.uint8)

    # If segmentation found almost no floor, fall back to geometric ground for floor-like rules
    if np.mean(floor_s) < 0.02:
        floor_s = (base_ground > 0).astype(np.uint8)

    if surface == PlacementSurface.FLOOR_ONLY:
        valid = floor_s
    elif surface == PlacementSurface.FLOOR_OR_TABLE:
        valid = np.clip(floor_s.astype(np.int32) + table_s.astype(np.int32), 0, 1).astype(np.uint8)
    else:  # FLOOR_OR_CORNER — full floor plus geometric corners (plants)
        corners = corner_mask(h, w)
        corner_on_ground = (corners > 0) & (base_ground > 0)
        valid = np.clip(
            floor_s.astype(np.int32) + corner_on_ground.astype(np.int32),
            0,
            1,
        ).astype(np.uint8)

    out = (base_ground > 0) & (person_mask == 0) & (valid > 0) & (forbid == 0)
    # Table-only patch for lamps: allow table surface even if not in ground band
    if surface == PlacementSurface.FLOOR_OR_TABLE and np.mean(table_s) > 0.01:
        table_places = (table_s > 0) & (person_mask == 0) & (forbid == 0)
        out = out | table_places

    return out.astype(np.uint8)


def augment_prompt_for_lighting(obj_prompt: str, region_mask: np.ndarray, image_rgb: np.ndarray) -> str:
    """Append a short lighting hint when the chosen region is in a dark zone."""
    m = region_mask > 0
    if np.count_nonzero(m) < 8:
        return obj_prompt
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local = float(np.mean(gray[m]))
    global_mean = float(np.mean(gray))
    if local < global_mean * 0.72:
        return f"{obj_prompt}, in a dimly lit area, subtle shading"
    if local > global_mean * 1.18:
        return f"{obj_prompt}, in a well-lit area, natural highlights"
    return obj_prompt
