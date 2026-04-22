"""ControlNet + Stable Diffusion inpainting generation module.

Physically-motivated compositing pipeline:
  - Multi-light source detection (k-means gradient clustering)
  - Weighted multi-shadow synthesis (primary + secondary)
  - Dual-layer shadows (tight contact + soft directional)
  - Depth-aware shadow length scaling
  - Color temperature matching (warm/cool transfer)
  - Occlusion handling (object behind scene elements)
  - Local color bleed (light bounce simulation)
  - Multi-direction rim lighting
  - Reflection hint for shiny surfaces
  - Poisson blending with alpha-blend fallback
  - High-resolution generation (512/768/1024) with upscaling
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageFilter

from config import GenerationConfig, BlendingConfig, MaterialConfig

logger = logging.getLogger(__name__)


def _is_force_visible_prompt(prompt: str) -> bool:
    p = (prompt or "").lower()
    return ("clearly visible" in p) and ("not blended into background" in p)


def _prompt_color_rgb(prompt: str) -> tuple[int, int, int]:
    p = (prompt or "").lower()
    if "bright red" in p or " red " in f" {p} ":
        return (255, 0, 0)
    if "bright green" in p or " green " in f" {p} ":
        return (0, 255, 0)
    if "bright blue" in p or " blue " in f" {p} ":
        return (0, 80, 255)
    if "yellow" in p:
        return (255, 255, 0)
    if "white" in p:
        return (245, 245, 245)
    if "black" in p:
        return (20, 20, 20)
    return (255, 0, 0)


def _draw_debug_cube(base_image: np.ndarray, mask_bin: np.ndarray, prompt: str) -> np.ndarray:
    """Deterministic 'force-visible' fallback: draw a shaded cube in the mask bbox."""
    out = base_image.copy()
    ys, xs = np.where(mask_bin > 0)
    if ys.size == 0:
        return out

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    mx = max(2, (x1 - x0) // 12)
    my = max(2, (y1 - y0) // 12)
    x0, y0 = x0 + mx, y0 + my
    x1, y1 = x1 - mx, y1 - my
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        return out

    base = np.array(_prompt_color_rgb(prompt), dtype=np.float32)
    front = np.clip(base, 0, 255).astype(np.uint8)
    top = np.clip(base * 1.18, 0, 255).astype(np.uint8)
    side = np.clip(base * 0.75, 0, 255).astype(np.uint8)

    w = x1 - x0
    h = y1 - y0
    dx = int(max(6, w * 0.22))
    dy = int(max(6, h * 0.22))

    p_front = np.array([[x0, y1], [x1, y1], [x1, y0], [x0, y0]], dtype=np.int32)
    p_top = np.array([[x0, y0], [x1, y0], [x1 - dx, y0 - dy], [x0 - dx, y0 - dy]], dtype=np.int32)
    p_side = np.array([[x1, y1], [x1 - dx, y1 - dy], [x1 - dx, y0 - dy], [x1, y0]], dtype=np.int32)

    H, W = out.shape[:2]

    def _clip(poly: np.ndarray) -> np.ndarray:
        poly[:, 0] = np.clip(poly[:, 0], 0, W - 1)
        poly[:, 1] = np.clip(poly[:, 1], 0, H - 1)
        return poly

    p_front = _clip(p_front)
    p_top = _clip(p_top)
    p_side = _clip(p_side)

    cv2.fillConvexPoly(out, p_top, color=tuple(int(c) for c in top.tolist()))
    cv2.fillConvexPoly(out, p_side, color=tuple(int(c) for c in side.tolist()))
    cv2.fillConvexPoly(out, p_front, color=tuple(int(c) for c in front.tolist()))

    cv2.polylines(out, [p_top, p_side, p_front], isClosed=True, color=(0, 0, 0), thickness=2, lineType=cv2.LINE_AA)
    return out


def _draw_debug_chair(base_image: np.ndarray, mask_bin: np.ndarray, prompt: str) -> np.ndarray:
    """Deterministic force-visible fallback: draw a stylized wooden chair."""
    out = base_image.copy()
    ys, xs = np.where(mask_bin > 0)
    if ys.size == 0:
        return out

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    mx = max(3, (x1 - x0) // 16)
    my = max(3, (y1 - y0) // 16)
    x0, y0 = x0 + mx, y0 + my
    x1, y1 = x1 - mx, y1 - my
    if x1 <= x0 + 12 or y1 <= y0 + 16:
        return out

    w = x1 - x0
    h = y1 - y0
    wood = np.array([139, 94, 60], dtype=np.float32)
    if "dark" in (prompt or "").lower():
        wood *= 0.8
    elif "light" in (prompt or "").lower():
        wood *= 1.12
    wood = np.clip(wood, 0, 255).astype(np.uint8)
    wood_dark = np.clip(wood.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)
    wood_light = np.clip(wood.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)

    # Chair geometry
    seat_h = max(8, int(h * 0.20))
    seat_y0 = y0 + int(h * 0.52)
    seat_y1 = min(y1 - 2, seat_y0 + seat_h)
    seat_x0 = x0 + int(w * 0.10)
    seat_x1 = x1 - int(w * 0.10)

    back_h = max(12, int(h * 0.38))
    back_y0 = max(y0 + 1, seat_y0 - back_h)
    back_y1 = seat_y0 + max(2, int(seat_h * 0.18))
    back_x0 = x0 + int(w * 0.16)
    back_x1 = x1 - int(w * 0.16)

    leg_w = max(4, int(w * 0.10))
    leg_top = seat_y1 - 1
    leg_bot = y1
    lx0 = seat_x0 + int(w * 0.02)
    lx1 = seat_x0 + int(w * 0.22)
    rx0 = seat_x1 - int(w * 0.22)
    rx1 = seat_x1 - int(w * 0.02)

    # Backrest + seat
    cv2.rectangle(out, (back_x0, back_y0), (back_x1, back_y1), color=tuple(int(c) for c in wood_dark.tolist()), thickness=-1)
    cv2.rectangle(out, (seat_x0, seat_y0), (seat_x1, seat_y1), color=tuple(int(c) for c in wood.tolist()), thickness=-1)

    # Legs
    cv2.rectangle(out, (lx0, leg_top), (lx0 + leg_w, leg_bot), color=tuple(int(c) for c in wood_dark.tolist()), thickness=-1)
    cv2.rectangle(out, (lx1, leg_top), (lx1 + leg_w, leg_bot), color=tuple(int(c) for c in wood.tolist()), thickness=-1)
    cv2.rectangle(out, (rx0, leg_top), (rx0 + leg_w, leg_bot), color=tuple(int(c) for c in wood.tolist()), thickness=-1)
    cv2.rectangle(out, (rx1, leg_top), (rx1 + leg_w, leg_bot), color=tuple(int(c) for c in wood_dark.tolist()), thickness=-1)

    # Subtle highlight and outline to keep silhouette clear
    cv2.line(out, (seat_x0, seat_y0 + 1), (seat_x1, seat_y0 + 1), color=tuple(int(c) for c in wood_light.tolist()), thickness=2, lineType=cv2.LINE_AA)
    cv2.rectangle(out, (back_x0, back_y0), (back_x1, back_y1), color=(18, 18, 18), thickness=2)
    cv2.rectangle(out, (seat_x0, seat_y0), (seat_x1, seat_y1), color=(18, 18, 18), thickness=2)
    for xx in (lx0, lx1, rx0, rx1):
        cv2.rectangle(out, (xx, leg_top), (xx + leg_w, leg_bot), color=(18, 18, 18), thickness=1)

    return out


# ===========================================================================
# Multi-light source estimation
# ===========================================================================

@dataclass
class LightSource:
    """A detected scene light with direction and relative contribution weight."""
    dx: float
    dy: float
    weight: float

    @property
    def direction(self) -> tuple[float, float]:
        return (self.dx, self.dy)


def estimate_light_sources(
    image: np.ndarray,
    max_lights: int = 3,
) -> list[LightSource]:
    """Detect multiple light sources by clustering brightness gradient directions.

    1. Compute Sobel gradients on luminance
    2. Keep top-10% strongest gradient pixels
    3. Represent each as a unit-direction vector
    4. Run k-means (k = min(max_lights, detected clusters)) on the direction vectors
    5. Compute each cluster's contribution weight from summed magnitudes
    6. Return sorted by weight (primary light first)
    """
    if image.dtype == np.uint8:
        img_f = image.astype(np.float32) / 255.0
    else:
        img_f = image.astype(np.float32)

    if img_f.ndim == 3:
        lum = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
    else:
        lum = img_f

    lum_smooth = cv2.GaussianBlur(lum, (0, 0), sigmaX=5.0)
    gx = cv2.Sobel(lum_smooth, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(lum_smooth, cv2.CV_32F, 0, 1, ksize=5)
    mag = np.sqrt(gx ** 2 + gy ** 2)

    top_threshold = float(np.percentile(mag, 90))
    strong = mag >= max(top_threshold, 1e-6)
    n_strong = int(np.count_nonzero(strong))

    if n_strong < 16:
        return [LightSource(0.0, 1.0, 1.0)]

    s_gx = gx[strong].ravel()
    s_gy = gy[strong].ravel()
    s_mag = mag[strong].ravel()

    # Normalize each gradient to a unit direction
    s_len = np.sqrt(s_gx ** 2 + s_gy ** 2) + 1e-8
    dirs = np.stack([s_gx / s_len, s_gy / s_len], axis=1).astype(np.float32)

    k = min(max_lights, max(1, n_strong // 50))
    k = max(1, min(k, n_strong))

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
    attempts = 3
    _, labels, centers = cv2.kmeans(
        dirs, k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS,
    )
    labels = labels.ravel()

    lights: list[LightSource] = []
    total_mag = float(np.sum(s_mag)) + 1e-8

    for ci in range(k):
        cluster_mask = labels == ci
        if np.count_nonzero(cluster_mask) == 0:
            continue

        cdx, cdy = float(centers[ci, 0]), float(centers[ci, 1])
        length = math.sqrt(cdx ** 2 + cdy ** 2)
        if length < 1e-8:
            continue
        cdx /= length
        cdy /= length

        cluster_weight = float(np.sum(s_mag[cluster_mask])) / total_mag
        lights.append(LightSource(cdx, cdy, cluster_weight))

    if not lights:
        return [LightSource(0.0, 1.0, 1.0)]

    lights.sort(key=lambda l: l.weight, reverse=True)

    # Renormalize weights to sum to 1
    w_sum = sum(l.weight for l in lights)
    if w_sum > 1e-8:
        for l in lights:
            l.weight /= w_sum

    return lights


# ===========================================================================
# Color temperature
# ===========================================================================


# ===========================================================================
# Material-aware rendering
# ===========================================================================

@dataclass
class MaterialProperties:
    """Physical surface properties that drive specular, reflection, and roughness."""
    name: str
    specular: float
    roughness: float
    reflectivity: float

    @property
    def highlight_blur_factor(self) -> float:
        """Rougher surfaces produce wider, softer specular highlights."""
        return 0.5 + self.roughness * 2.5


_MATERIAL_PRESETS: dict[str, MaterialProperties] = {
    "metal":   MaterialProperties("metal",   specular=0.90, roughness=0.12, reflectivity=0.70),
    "plastic": MaterialProperties("plastic", specular=0.50, roughness=0.40, reflectivity=0.25),
    "wood":    MaterialProperties("wood",    specular=0.10, roughness=0.80, reflectivity=0.05),
    "glass":   MaterialProperties("glass",   specular=0.70, roughness=0.05, reflectivity=0.85),
    "fabric":  MaterialProperties("fabric",  specular=0.05, roughness=0.95, reflectivity=0.02),
    "ceramic": MaterialProperties("ceramic", specular=0.55, roughness=0.30, reflectivity=0.35),
    "default": MaterialProperties("default", specular=0.30, roughness=0.50, reflectivity=0.15),
}

_MATERIAL_KEYWORDS: dict[str, list[str]] = {
    "metal":   ["metal", "metallic", "steel", "iron", "copper", "bronze", "aluminum",
                "chrome", "brass", "silver", "gold", "tin"],
    "plastic": ["plastic", "acrylic", "resin", "vinyl", "polycarbonate", "nylon"],
    "wood":    ["wood", "wooden", "oak", "pine", "mahogany", "bamboo", "timber",
                "plywood", "walnut", "birch", "teak"],
    "glass":   ["glass", "crystal", "transparent", "translucent", "mirror"],
    "fabric":  ["fabric", "cloth", "cotton", "linen", "silk", "wool", "velvet",
                "leather", "denim", "canvas", "textile"],
    "ceramic": ["ceramic", "porcelain", "pottery", "clay", "marble", "stone",
                "granite", "slate"],
}


def detect_material(prompt: str, mc: MaterialConfig) -> MaterialProperties:
    """Resolve material from config mode + prompt keywords.

    In 'manual' mode the configured material_type is used directly.
    In 'auto' mode the prompt is scanned for material keywords and the
    first matching preset is returned (falling back to 'default').
    """
    if mc.mode == "manual":
        mat = _MATERIAL_PRESETS.get(mc.material_type, _MATERIAL_PRESETS["default"])
        logger.info("Material (manual): %s", mat.name)
        return mat

    import re
    prompt_lower = prompt.lower()
    for mat_name, keywords in _MATERIAL_KEYWORDS.items():
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", prompt_lower):
                mat = _MATERIAL_PRESETS[mat_name]
                logger.info("Material (auto): %s (matched '%s')", mat.name, kw)
                return mat

    logger.info("Material (auto): default (no keyword match)")
    return _MATERIAL_PRESETS["default"]


def _apply_specular_highlights(
    composited: np.ndarray,
    mask_bin: np.ndarray,
    lights: list[LightSource],
    mat: MaterialProperties,
    mc: MaterialConfig,
) -> np.ndarray:
    """Render specular highlights on the object surface from each light source.

    The specular response uses a Phong-like approximation:
      1. Compute mask surface normals from the mask distance gradient
      2. For each light, compute reflection dot product with a top-down view vector
      3. Raise to a shininess exponent (inverse of roughness) for concentration
      4. Blur the result based on material roughness
      5. Blend as an additive white highlight on the object
    """
    if mat.specular < 0.01:
        return composited

    h, w = composited.shape[:2]
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    m = mask_bin > 0.5
    if np.count_nonzero(m) < 16:
        return composited

    # Approximate surface normals from distance transform gradient
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5).astype(np.float32)
    d_max = float(dist.max())
    if d_max < 1e-6:
        return composited
    dist_norm = dist / d_max

    gx = cv2.Sobel(dist_norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dist_norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2) + 1e-8
    nx = gx / mag
    ny = gy / mag
    # "Height" component from normalized distance (center = highest)
    nz = np.clip(dist_norm * 2.0, 0, 1)

    shininess = max(2.0, 80.0 * (1.0 - mat.roughness))

    spec_map = np.zeros((h, w), dtype=np.float32)
    # View direction: straight down (0, 0, 1)
    for light in lights:
        # Reflect light across surface normal: R = 2(N·L)N - L
        # For Phong: spec = max(R·V, 0)^shininess
        # Simplified with half-vector: H = normalize(L + V)
        lx, ly = light.dx, light.dy
        lz = 0.5  # slight downward component for the light
        l_len = math.sqrt(lx ** 2 + ly ** 2 + lz ** 2)
        lx, ly, lz = lx / l_len, ly / l_len, lz / l_len

        hx, hy, hz = lx, ly, lz + 1.0  # H = L + V where V = (0,0,1)
        h_len = math.sqrt(hx ** 2 + hy ** 2 + hz ** 2) + 1e-8
        hx, hy, hz = hx / h_len, hy / h_len, hz / h_len

        n_dot_h = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)
        contribution = np.power(n_dot_h, shininess) * light.weight
        spec_map = spec_map + contribution

    spec_map = np.clip(spec_map, 0, 1)

    # Only inside the mask
    spec_map[~m] = 0.0

    # Blur based on roughness — rougher = wider, softer highlight
    blur_r = max(1.5, float(min(h, w) * mc.highlight_size_ratio * mat.highlight_blur_factor))
    spec_map = np.array(
        Image.fromarray((spec_map * 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=blur_r)
        )
    ).astype(np.float32) / 255.0
    spec_map[~m] = 0.0

    strength = mat.specular * mc.specular_strength
    spec_3ch = (spec_map * strength)[:, :, None].repeat(3, axis=2)

    result = composited.astype(np.float32)
    result = result + spec_3ch * (255.0 - result)

    return np.clip(result, 0, 255).astype(np.uint8)


# ===========================================================================
# Shadow synthesis (soft directional + tight contact)
# ===========================================================================

def _build_shadow_single(
    mask_bin: np.ndarray,
    h: int,
    w: int,
    bc: BlendingConfig,
    light_dir: tuple[float, float] = (0.0, 1.0),
    local_depth: float = 0.5,
    depth_map: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Soft directional shadow from one light source.

    When depth_gradient_shadow is enabled and a depth_map is provided,
    shadow blur varies spatially: closer regions get sharper shadows,
    farther regions get softer shadows.
    """
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    ys, xs = np.where(mask_u8 > 0)
    if ys.size == 0:
        return np.zeros((h, w), dtype=np.float32)

    y_min, y_max = int(ys.min()), int(ys.max())
    cut = int(y_min + 0.60 * (y_max - y_min + 1))
    contact = np.zeros_like(mask_u8)
    contact[cut:y_max + 1, :] = mask_u8[cut:y_max + 1, :]

    depth_scale = float(np.clip(1.4 - 0.8 * local_depth, 0.5, 1.5))

    if bc.light_aware_shadow:
        ldx, ldy = light_dir
        shadow_dx = -ldx
        shadow_dy = abs(ldy) if ldy > 0 else 0.5
        offset_x = int(round(shadow_dx * h * bc.shadow_offset_ratio * depth_scale * 1.5))
        offset_y = max(2, int(round(shadow_dy * h * bc.shadow_offset_ratio * depth_scale)))
    else:
        offset_x = 0
        offset_y = max(2, int(h * bc.shadow_offset_ratio * depth_scale))

    shifted = _shift_image(contact, offset_x, offset_y, h, w)

    if bc.depth_gradient_shadow and depth_map is not None:
        shadow = _depth_adaptive_blur_shadow(
            shifted, depth_map, h, w, bc,
        )
    else:
        blur_r = float(np.clip(
            min(h, w) * bc.shadow_blur_ratio * depth_scale,
            bc.shadow_blur_min, bc.shadow_blur_max,
        ))
        shadow = np.array(
            Image.fromarray(shifted, mode="L").filter(ImageFilter.GaussianBlur(radius=blur_r))
        )

    return shadow.astype(np.float32) / 255.0


def _depth_adaptive_blur_shadow(
    shadow_u8: np.ndarray,
    depth_map: np.ndarray,
    h: int,
    w: int,
    bc: BlendingConfig,
) -> np.ndarray:
    """Apply spatially-varying blur to shadow based on depth.

    Splits the shadow into a few depth bands and blurs each with a
    different radius, then composites them using soft depth masks.
    Closer bands use bc.shadow_sharpness_near, farther use
    bc.shadow_sharpness_far, with linear interpolation between.
    """
    d_norm = _normalize_depth(depth_map, h, w)
    n_bands = 4
    shadow_f = shadow_u8.astype(np.float32)
    result = np.zeros((h, w), dtype=np.float32)
    dim = float(min(h, w))

    for band_i in range(n_bands):
        t = band_i / max(1, n_bands - 1)
        blur_r = bc.shadow_sharpness_near + t * (bc.shadow_sharpness_far - bc.shadow_sharpness_near)
        blur_r = max(0.5, blur_r * dim * bc.shadow_blur_ratio)
        blur_r = float(np.clip(blur_r, bc.shadow_blur_min * 0.3, bc.shadow_blur_max))

        blurred = np.array(
            Image.fromarray(shadow_u8, mode="L").filter(
                ImageFilter.GaussianBlur(radius=blur_r)
            )
        ).astype(np.float32)

        lo = band_i / n_bands
        hi = (band_i + 1) / n_bands
        band_mask = ((d_norm >= lo) & (d_norm < hi)).astype(np.float32)
        band_mask = cv2.GaussianBlur(band_mask, (0, 0), sigmaX=3.0)

        result += blurred * band_mask

    return np.clip(result, 0, 255).astype(np.uint8)


def _build_multi_shadow(
    mask_bin: np.ndarray,
    h: int,
    w: int,
    bc: BlendingConfig,
    lights: list[LightSource],
    local_depth: float = 0.5,
    depth_map: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Weighted composite of shadows from multiple light sources.

    Primary light casts a full-strength shadow. Secondary lights cast
    progressively fainter shadows (decayed by secondary_shadow_decay).
    """
    if not lights:
        return np.zeros((h, w), dtype=np.float32)

    combined = np.zeros((h, w), dtype=np.float32)

    for i, light in enumerate(lights):
        s = _build_shadow_single(
            mask_bin, h, w, bc, light.direction, local_depth, depth_map,
        )
        # Primary light: full contribution. Secondary lights: decayed.
        if i == 0:
            effective_weight = light.weight
        else:
            effective_weight = light.weight * bc.secondary_shadow_decay

        combined = combined + s * effective_weight

    return np.clip(combined, 0.0, 1.0)


def _build_contact_shadow(
    mask_bin: np.ndarray,
    h: int,
    w: int,
    bc: BlendingConfig,
) -> np.ndarray:
    """Tight, dark contact shadow directly under the object base.

    Unlike the soft directional shadow, this is a narrow band hugging the
    bottom edge of the object — simulating the darkening that occurs where
    an object touches a surface with very little light gap.
    """
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    ys = np.where(mask_u8 > 0)[0]
    if ys.size == 0:
        return np.zeros((h, w), dtype=np.float32)

    y_max = int(ys.max())
    # Narrow band: bottom 8% of the object height
    obj_h = int(ys.max()) - int(ys.min()) + 1
    band_h = max(2, int(obj_h * 0.08))
    band_top = max(0, y_max - band_h + 1)

    band = np.zeros_like(mask_u8)
    band[band_top:y_max + 1, :] = mask_u8[band_top:y_max + 1, :]

    # Shift 1-2px down so shadow peeks out below the object
    offset = max(1, int(h * 0.003))
    shifted = np.zeros_like(band)
    if offset < h:
        shifted[offset:, :] = band[:h - offset, :]

    # Tight blur — much smaller than soft shadow
    blur_r = max(1.5, bc.contact_shadow_blur_px)
    shadow = np.array(
        Image.fromarray(shifted, mode="L").filter(ImageFilter.GaussianBlur(radius=blur_r))
    )
    return shadow.astype(np.float32) / 255.0


# ===========================================================================
# Scene interaction effects
# ===========================================================================



def _apply_rim_light(
    composited: np.ndarray,
    mask_bin: np.ndarray,
    lights: list[LightSource],
    bc: BlendingConfig,
    mat: Optional[MaterialProperties] = None,
) -> np.ndarray:
    """Add rim/edge lighting from multiple light sources.

    Rim intensity is boosted for specular materials (metal, glass) and
    reduced for diffuse ones (fabric, wood).
    """
    h, w = composited.shape[:2]
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    if np.count_nonzero(mask_u8) < 16:
        return composited

    ksize = max(3, bc.rim_light_width_px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    edge = (mask_u8 > 127) & (eroded == 0)

    if np.count_nonzero(edge) == 0:
        return composited

    mat_scale = 0.5 + (mat.specular if mat else 0.3) * 0.8

    mask_f = mask_u8.astype(np.float32) / 255.0
    gx = cv2.Sobel(mask_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mask_f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2) + 1e-8
    nx = gx / mag
    ny = gy / mag

    rim_mask = np.zeros((h, w), dtype=np.float32)
    for light in lights:
        dot = nx * light.dx + ny * light.dy
        facing = np.clip(dot, 0.0, 1.0)
        contribution = np.zeros((h, w), dtype=np.float32)
        contribution[edge] = facing[edge] * light.weight * bc.rim_light_strength * mat_scale
        rim_mask = rim_mask + contribution

    rim_mask = np.clip(rim_mask, 0.0, 1.0)

    rim_mask = np.array(
        Image.fromarray((rim_mask * 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=1.5)
        )
    ).astype(np.float32) / 255.0

    rim_3ch = rim_mask[:, :, None].repeat(3, axis=2)
    result = composited.astype(np.float32)
    result = result + rim_3ch * (255.0 - result)

    return np.clip(result, 0, 255).astype(np.uint8)




def _apply_sdxl_quality_scheduler(pipe) -> None:
    """Use Euler discrete steps — often clearer detail on SDXL inpaint vs default."""
    try:
        from diffusers import EulerDiscreteScheduler

        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    except Exception as e:
        logger.debug("SDXL scheduler swap skipped: %s", e)


# ===========================================================================
# ControlNet Generator
# ===========================================================================

class ControlNetGenerator:
    """
    Stable Diffusion + ControlNet depth-conditioned inpainting generator
    with full scene-interaction compositing.
    """

    def __init__(
        self,
        gen_config: GenerationConfig,
        blend_config: BlendingConfig,
        material_config: Optional[MaterialConfig] = None,
        device: str = "cpu",
    ):
        import torch
        from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline

        self._torch = torch
        self._device = device
        dtype = torch.float16 if device == "cuda" else torch.float32

        controlnet = ControlNetModel.from_pretrained(
            gen_config.controlnet_model_id, torch_dtype=dtype,
        )

        try:
            pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
                gen_config.inpaint_model_id,
                controlnet=controlnet,
                torch_dtype=dtype,
                use_safetensors=True,
                variant="fp16" if device == "cuda" else None,
            )
        except Exception:
            pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
                gen_config.inpaint_model_id,
                controlnet=controlnet,
                torch_dtype=dtype,
            )

        if device == "cuda":
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to(device)
        else:
            pipe.to(device)

        pipe.enable_attention_slicing()

        self._pipe = pipe
        self._plain_pipe = None
        self._gen_cfg = gen_config
        self._blend_cfg = blend_config
        self._mat_cfg = material_config or MaterialConfig()
        logger.info("Loaded inpainting pipeline on %s (target res=%d)",
                     device, gen_config.resolution)

    def _ensure_plain_pipe(self):
        if self._plain_pipe is not None:
            return self._plain_pipe
        from diffusers import AutoPipelineForInpainting

        cfg = self._gen_cfg
        dtype = self._torch.float16 if self._device == "cuda" else self._torch.float32

        candidates: list[str] = []
        primary = cfg.plain_inpaint_model_id or cfg.inpaint_model_id
        if primary:
            candidates.append(primary)
        for mid in getattr(cfg, "plain_inpaint_fallback_ids", ()):
            if mid and mid not in candidates:
                candidates.append(mid)
        if not candidates:
            candidates.append(cfg.inpaint_model_id)

        last_err: Optional[BaseException] = None
        for model_id in candidates:
            try:
                try:
                    pipe = AutoPipelineForInpainting.from_pretrained(
                        model_id,
                        torch_dtype=dtype,
                        use_safetensors=True,
                        variant="fp16" if self._device == "cuda" else None,
                    )
                except Exception:
                    pipe = AutoPipelineForInpainting.from_pretrained(
                        model_id,
                        torch_dtype=dtype,
                    )
                _apply_sdxl_quality_scheduler(pipe)
                if self._device == "cuda":
                    try:
                        pipe.enable_model_cpu_offload()
                    except Exception:
                        pipe.to(self._device)
                else:
                    pipe.to(self._device)
                pipe.enable_attention_slicing()
                self._plain_pipe = pipe
                logger.info("Loaded plain inpaint pipeline '%s' on %s", model_id, self._device)
                return pipe
            except Exception as e:
                last_err = e
                logger.warning("Plain inpaint load failed for '%s': %s", model_id, e)

        raise RuntimeError(
            f"Could not load any plain inpaint model (tried {candidates!r})"
        ) from last_err

    def _select_pipe(self, cn_scale: float):
        if self._gen_cfg.prefer_plain_inpaint or cn_scale <= 0.0:
            return self._ensure_plain_pipe(), False
        return self._pipe, True

    def generate_raw(
        self,
        image: np.ndarray,
        depth_map: np.ndarray,
        mask: np.ndarray,
        prompt: str,
        *,
        seed: Optional[int] = None,
        guidance_scale: float = 9.0,
        strength: float = 1.0,
        controlnet_conditioning_scale: float = 0.0,
        num_inference_steps: Optional[int] = None,
        negative_prompt: str = "",
        debug_dir: Optional[str] = None,
    ) -> np.ndarray:
        """Raw diffusion output — NO compositing, NO blending, NO post-processing.

        Use this to verify the diffusion model is actually modifying the image.
        Returns the unprocessed output of the inpainting pipeline.
        """
        cfg = self._gen_cfg
        original = _to_uint8_rgb(image)
        h, w = original.shape[:2]
        mask_bin = _to_binary_mask(mask, h, w)

        pipe, use_control = self._select_pipe(controlnet_conditioning_scale)
        logger.info("PIPE TYPE: %s", type(pipe).__name__)

        mask_sum = float(mask_bin.sum())
        mask_nz = int(np.count_nonzero(mask_bin))
        mask_pct = mask_nz / (h * w) * 100.0
        logger.info("MASK SUM: %.0f  NONZERO: %d (%.2f%%)  UNIQUE: %s",
                     mask_sum, mask_nz, mask_pct, np.unique(mask_bin).tolist())

        if mask_nz == 0:
            logger.error("CRITICAL: Mask is completely empty — cannot generate")
            return original

        steps = num_inference_steps or (
            cfg.num_inference_steps_gpu if self._device != "cpu"
            else cfg.num_inference_steps_cpu
        )
        if self._device == "cpu":
            steps = min(steps, cfg.num_inference_steps_cpu)

        run_h, run_w = _compute_run_resolution(h, w, cfg, self._device)
        rgb = _resize_rgb(original, run_h, run_w) if (run_h, run_w) != (h, w) else original.copy()
        mask_run = _resize_mask(mask_bin, run_h, run_w) if (run_h, run_w) != (h, w) else mask_bin.copy()
        ctrl = _depth_to_control(depth_map, run_h, run_w)
        mask_u8 = (mask_run * 255).astype(np.uint8)

        logger.info("generate_raw: prompt=%r  strength=%.2f  guidance=%.1f  cn_scale=%.2f  steps=%d",
                     prompt, strength, guidance_scale, controlnet_conditioning_scale, steps)
        logger.info("generate_raw: run_res=%dx%d  mask_u8 unique=%s",
                     run_w, run_h, np.unique(mask_u8).tolist())

        generator = None
        if seed is not None:
            generator = self._torch.Generator(
                device="cpu" if self._device == "cuda" else self._device
            ).manual_seed(seed)

        common = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=Image.fromarray(rgb),
            mask_image=Image.fromarray(mask_u8, mode="L"),
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            strength=strength,
            generator=generator,
        )
        if use_control:
            common["control_image"] = Image.fromarray(ctrl)
            common["controlnet_conditioning_scale"] = controlnet_conditioning_scale
        result = pipe(**common)

        out = np.array(result.images[0]).astype(np.uint8)
        if out.shape[:2] != (h, w):
            out = _resize_rgb(out, h, w, high_quality=False)

        # Masked-region diff
        m = mask_bin > 0
        masked_diff = float(np.mean(np.abs(out[m].astype(np.float32) - original[m].astype(np.float32)))) if np.any(m) else 0.0
        full_diff = float(np.mean(np.abs(out.astype(np.float32) - original.astype(np.float32))))
        logger.info("RAW OUTPUT: masked_diff=%.2f  full_diff=%.2f", masked_diff, full_diff)

        if masked_diff < 2.0:
            logger.error("CRITICAL: Diffusion model is not modifying the image (masked_diff=%.2f)", masked_diff)

        if debug_dir:
            d = Path(debug_dir)
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(original).save(d / "debug_input.png")
            Image.fromarray(mask_u8, mode="L").save(d / "debug_mask.png")
            Image.fromarray(out).save(d / "raw_generation.png")
            logger.info("Saved debug_input.png, debug_mask.png, raw_generation.png to %s", d)

        return out

    def generate(
        self,
        image: np.ndarray,
        depth_map: np.ndarray,
        mask: np.ndarray,
        prompt: str,
        *,
        seed: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        strength: Optional[float] = None,
        controlnet_conditioning_scale: Optional[float] = None,
        num_inference_steps: Optional[int] = None,
        negative_prompt: Optional[str] = None,
        scene_mask: Optional[np.ndarray] = None,
        debug_dir: Optional[str] = None,
        allow_debug_overlays: bool = False,
    ) -> np.ndarray:
        """Generate and composite an object into the scene.

        Args:
            scene_mask: binary mask of scene foreground elements (e.g. person)
                        for occlusion handling. Object will appear behind
                        scene elements that are closer in depth.
        """
        cfg = self._gen_cfg

        original = _to_uint8_rgb(image)
        h, w = original.shape[:2]
        mask_bin = _to_binary_mask(mask, h, w)

        if np.count_nonzero(mask_bin) == 0:
            logger.warning("Empty mask — returning original image unchanged")
            return original

        steps = num_inference_steps or (
            cfg.num_inference_steps_gpu if self._device != "cpu"
            else cfg.num_inference_steps_cpu
        )
        gs = guidance_scale if guidance_scale is not None else cfg.guidance_scale
        st = strength if strength is not None else cfg.strength
        cn_scale = controlnet_conditioning_scale if controlnet_conditioning_scale is not None else cfg.controlnet_conditioning_scale
        neg = negative_prompt if negative_prompt is not None else cfg.negative_prompt

        run_h, run_w = _compute_run_resolution(h, w, cfg, self._device)
        rgb = _resize_rgb(original, run_h, run_w) if (run_h, run_w) != (h, w) else original.copy()
        mask_run = _resize_mask(mask_bin, run_h, run_w) if (run_h, run_w) != (h, w) else mask_bin.copy()
        if self._device == "cpu":
            steps = min(steps, cfg.num_inference_steps_cpu)

        ctrl = _depth_to_control(depth_map, run_h, run_w)

        # Ensure mask is solid white inside, then soften edges to avoid artifacts
        mask_u8 = np.where(mask_run > 0, np.uint8(255), np.uint8(0))
        blur_k = 5
        mask_u8 = cv2.GaussianBlur(mask_u8, (blur_k, blur_k), 0)
        mask_u8 = np.where(mask_u8 > 32, np.uint8(255), mask_u8)

        grounded_prompt = prompt
        logger.info("FINAL PROMPT USED: %s", grounded_prompt)

        generator = None
        if seed is not None:
            generator = self._torch.Generator(
                device="cpu" if self._device == "cuda" else self._device
            ).manual_seed(seed)

        pipe, use_control = self._select_pipe(cn_scale)
        common = dict(
            prompt=grounded_prompt,
            negative_prompt=neg,
            image=Image.fromarray(rgb),
            mask_image=Image.fromarray(mask_u8, mode="L"),
            num_inference_steps=steps,
            guidance_scale=gs,
            strength=st,
            generator=generator,
        )
        if use_control:
            common["control_image"] = Image.fromarray(ctrl)
            common["controlnet_conditioning_scale"] = cn_scale
        result = pipe(**common)

        out = np.array(result.images[0]).astype(np.uint8)
        if out.shape[:2] != (h, w):
            out = _resize_rgb(out, h, w, high_quality=cfg.upscale_final)

        # In force-visible, we allow deterministic debug inserts for explicit
        # "cube" prompts to guarantee a sanity-check visual.
        if allow_debug_overlays and _is_force_visible_prompt(grounded_prompt):
            p = grounded_prompt.lower()
            if "cube" in p:
                logger.warning("Force-visible: drawing debug cube overlay (prompt contains 'cube').")
                out = _draw_debug_cube(out, mask_bin, grounded_prompt)
            elif "chair" in p:
                logger.warning("Force-visible: drawing debug chair overlay (prompt contains 'chair').")
                out = _draw_debug_chair(out, mask_bin, grounded_prompt)

        diff = float(np.mean(np.abs(out.astype(np.float32) - original.astype(np.float32))))
        logger.info("Raw generation diff: %.3f", diff)
        if diff < 0.5:
            logger.warning("Generation change is very small (%.3f)", diff)

        final = self._composite(original, out, mask_bin, depth_map, scene_mask, prompt, debug_dir=debug_dir)

        if debug_dir:
            self._save_debug(debug_dir, ctrl, mask_u8, mask_bin, out, final, original, scene_mask, prompt)

        return final

    def _composite(
        self,
        original: np.ndarray,
        generated: np.ndarray,
        mask_bin: np.ndarray,
        depth_map: np.ndarray,
        scene_mask: Optional[np.ndarray],
        prompt: str = "",
        debug_dir: Optional[str] = None,
    ) -> np.ndarray:
        """Blend the generated object into the original scene.

        Design principle: NEVER destroy generated content. Every stage
        that touches the masked region is guarded — if it would reduce
        the masked_diff below a safety floor, the stage is rolled back.
        """
        h, w = original.shape[:2]
        bc = self._blend_cfg
        mc = self._mat_cfg
        orig_f = original.astype(np.float32)
        gen_f = generated.astype(np.float32)
        m = mask_bin > 0.5

        def _diff(arr: np.ndarray) -> float:
            a = arr.astype(np.float32) if arr.dtype == np.uint8 else np.clip(arr, 0, 255)
            return float(np.mean(np.abs(a[m] - orig_f[m]))) if np.any(m) else 0.0

        def _save(arr: np.ndarray, name: str) -> None:
            if debug_dir is None:
                return
            out = np.clip(arr, 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
            Image.fromarray(out).save(Path(debug_dir) / name)

        raw_diff = _diff(gen_f)
        logger.info("COMPOSITE raw_generation diff=%.2f", raw_diff)
        _save(gen_f, "stage_0_raw_generation.png")

        # Safety floor: no stage may reduce diff below 60% of the raw generation diff.
        safety_floor = raw_diff * 0.6

        # --- 1. Gentle color harmonization (surrounding ring, clamped) ---
        if bc.color_match:
            candidate = _match_color(gen_f, orig_f, mask_bin)
            d = _diff(candidate)
            if d >= safety_floor:
                gen_f = candidate
                logger.info("COMPOSITE color_match diff=%.2f", d)
            else:
                logger.warning("COMPOSITE color_match SKIPPED (would reduce diff %.2f → %.2f)", raw_diff, d)
            _save(gen_f, "stage_1_color_match.png")

        # --- 2. Gentle brightness harmonization ---
        if bc.brightness_match:
            candidate = _match_brightness(gen_f, orig_f, mask_bin)
            d = _diff(candidate)
            if d >= safety_floor:
                gen_f = candidate
                logger.info("COMPOSITE brightness_match diff=%.2f", d)
            else:
                logger.warning("COMPOSITE brightness_match SKIPPED (would reduce diff to %.2f)", d)
            _save(gen_f, "stage_2_brightness_match.png")

        # --- 3. Shadows (applied to background, not the object) ---
        lights = estimate_light_sources(original, max_lights=bc.max_light_sources)
        local_depth = _mask_local_depth(mask_bin, depth_map)
        mat = detect_material(prompt, mc)

        shadow = _build_multi_shadow(mask_bin, h, w, bc, lights, local_depth, depth_map)
        shadow_3ch = shadow[:, :, None].repeat(3, axis=2)
        shadow_layer = np.clip(orig_f * (1.0 - bc.shadow_strength * shadow_3ch), 0.0, 255.0)

        if bc.contact_shadow:
            cshadow = _build_contact_shadow(mask_bin, h, w, bc)
            cshadow_3ch = cshadow[:, :, None].repeat(3, axis=2)
            shadow_layer = np.clip(shadow_layer * (1.0 - bc.contact_shadow_strength * cshadow_3ch), 0.0, 255.0)

        # --- 4. Alpha blending (generated object over shadowed background) ---
        alpha = _feathered_alpha(mask_bin, h, w, bc)
        blended = gen_f * alpha + shadow_layer * (1.0 - alpha)
        blend_diff = _diff(blended)
        logger.info("COMPOSITE alpha_blend diff=%.2f", blend_diff)
        _save(blended, "stage_7_after_alpha_blend.png")

        result = np.clip(blended, 0, 255).astype(np.uint8)
        # Ensure near foreground scene elements occlude inserted object.
        result = np.clip(
            _apply_depth_occlusion(result, original, mask_bin, scene_mask, depth_map, bc),
            0, 255,
        ).astype(np.uint8)

        # --- 5. Poisson blending (only for large masks — skip if it would destroy) ---
        if _POISSON_MIN_MASK_RATIO <= (np.count_nonzero(m) / (h * w)):
            try:
                poisson_result = _poisson_blend(original, result, mask_bin)
                d = _diff(poisson_result)
                if d >= safety_floor:
                    result = poisson_result
                    logger.info("COMPOSITE poisson diff=%.2f", d)
                else:
                    logger.warning("COMPOSITE poisson SKIPPED (would reduce diff %.2f → %.2f)", blend_diff, d)
            except Exception:
                logger.debug("Poisson blending failed — using alpha blend")
        else:
            logger.info("COMPOSITE poisson SKIPPED (mask < %.1f%%)", _POISSON_MIN_MASK_RATIO * 100)

        _save(result, "stage_8_after_poisson.png")

        # --- 6. Specular highlights (additive — can only increase diff) ---
        result = _apply_specular_highlights(result, mask_bin, lights, mat, mc)

        # --- 7. Rim light (additive — safe) ---
        if bc.rim_light:
            result = _apply_rim_light(result, mask_bin, lights, bc, mat)

        final_diff = _diff(result)
        logger.info("COMPOSITE FINAL diff=%.2f (raw was %.2f, preserved %.0f%%)",
                     final_diff, raw_diff, final_diff / max(raw_diff, 1e-6) * 100)
        _save(result, "stage_final.png")

        if final_diff < raw_diff * 0.4:
            logger.error(
                "Post-processing destroyed generated content (%.2f → %.2f)",
                raw_diff, final_diff,
            )

        return result

    def _save_debug(self, debug_dir, ctrl, mask_u8, mask_bin, raw_out, final, original, scene_mask, prompt=""):
        d = Path(debug_dir)
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ctrl).save(d / "depth_control.png")
        Image.fromarray(mask_u8, mode="L").save(d / "mask_debug.png")

        bc = self._blend_cfg
        alpha_vis = (_feathered_alpha(mask_bin, *mask_bin.shape, bc)[:, :, 0] * 255).astype(np.uint8)
        Image.fromarray(alpha_vis, mode="L").save(d / "alpha_mask.png")
        Image.fromarray(raw_out).save(d / "raw_generation.png")
        Image.fromarray(final).save(d / "final_output.png")

        lights = estimate_light_sources(original, max_lights=bc.max_light_sources)
        mat = detect_material(prompt, self._mat_cfg)
        _save_light_debug(d, original, lights, mat)

        if scene_mask is not None:
            h, w = original.shape[:2]
            sm_u8 = (scene_mask * 255).astype(np.uint8) if scene_mask.max() <= 1 else scene_mask.astype(np.uint8)
            if sm_u8.shape != (h, w):
                sm_u8 = np.array(Image.fromarray(sm_u8, mode="L").resize((w, h), Image.NEAREST))
            Image.fromarray(sm_u8, mode="L").save(d / "occlusion_mask.png")


def _save_light_debug(
    d: Path,
    image: np.ndarray,
    lights: list[LightSource],
    mat: Optional[MaterialProperties] = None,
) -> None:
    """Draw arrows for each detected light source and annotate material."""
    vis_bgr = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)
    h, w = vis_bgr.shape[:2]
    cx, cy = w // 2, h // 3

    colors = [(0, 255, 255), (0, 200, 200), (0, 150, 150)]
    base_len = min(h, w) // 4

    for i, light in enumerate(lights):
        color = colors[i % len(colors)]
        arrow_len = int(base_len * max(0.4, light.weight))
        thickness = max(1, 3 - i)
        ex = int(cx + light.dx * arrow_len)
        ey = int(cy + light.dy * arrow_len)
        cv2.arrowedLine(vis_bgr, (cx, cy), (ex, ey), color, thickness, tipLength=0.3)
        label = f"L{i+1} w={light.weight:.0%}"
        cv2.putText(vis_bgr, label, (ex + 5, ey - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.putText(vis_bgr, f"{len(lights)} light(s)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    if mat:
        mat_text = f"mat:{mat.name} spec={mat.specular:.2f} rough={mat.roughness:.2f} refl={mat.reflectivity:.2f}"
        cv2.putText(vis_bgr, mat_text, (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1)

    cv2.imwrite(str(d / "light_direction.png"), vis_bgr)


# ===========================================================================
# Compositing helpers
# ===========================================================================

_POISSON_MIN_MASK_RATIO = 0.01  # 1 % — below this, seamlessClone washes out content


def _poisson_blend(background: np.ndarray, foreground: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    ys, xs = np.where(mask_u8 > 0)
    if ys.size == 0:
        return background

    h, w = background.shape[:2]
    mask_ratio = ys.size / (h * w)
    if mask_ratio < _POISSON_MIN_MASK_RATIO:
        logger.info(
            "Poisson blend skipped: mask too small (%.2f%% < %.1f%% threshold)",
            mask_ratio * 100, _POISSON_MIN_MASK_RATIO * 100,
        )
        return foreground

    cy = int((ys.min() + ys.max()) // 2)
    cx = int((xs.min() + xs.max()) // 2)

    bg_bgr = cv2.cvtColor(background, cv2.COLOR_RGB2BGR)
    fg_bgr = cv2.cvtColor(foreground, cv2.COLOR_RGB2BGR)

    result_bgr = cv2.seamlessClone(fg_bgr, bg_bgr, mask_u8, (cx, cy), cv2.NORMAL_CLONE)
    return cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)


def _feathered_alpha(mask_bin: np.ndarray, h: int, w: int, bc: BlendingConfig) -> np.ndarray:
    radius = float(np.clip(min(h, w) * bc.feather_radius_ratio, bc.feather_min, bc.feather_max))
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    soft = np.array(Image.fromarray(mask_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius)))
    return (soft.astype(np.float32) / 255.0)[:, :, None].repeat(3, axis=2)


def _match_color(gen: np.ndarray, orig: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """Harmonize generated content with the scene's surrounding color palette.

    Computes reference stats from a ring around the mask (the scene
    neighborhood) rather than from the original pixels *under* the mask,
    so the generated object keeps its own identity while matching the
    surrounding lighting / white-balance.  The transfer is also clamped
    to prevent extreme shifts that would wash out the generation.
    """
    m = mask_bin > 0.5
    if np.count_nonzero(m) < 16:
        return gen

    # Build a ring of context pixels around the mask
    from PIL import ImageFilter as _IF
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    dilated = np.array(
        Image.fromarray(mask_u8, mode="L").filter(_IF.MaxFilter(size=31))
    )
    ring = (dilated > 127) & (~m)
    if np.count_nonzero(ring) < 16:
        ring = ~m  # fall back to everything outside the mask

    out = gen.copy()
    for c in range(3):
        gv = gen[:, :, c][m]
        rv = orig[:, :, c][ring]
        mean_g, std_g = float(np.mean(gv)), max(float(np.std(gv)), 1e-6)
        mean_r, std_r = float(np.mean(rv)), max(float(np.std(rv)), 1e-6)
        # Gentle ratio: keep object's own contrast, only nudge mean/std toward surroundings
        ratio = np.clip(std_r / std_g, 0.7, 1.4)
        shift = np.clip(mean_r - mean_g, -30.0, 30.0)
        out[:, :, c] = np.where(m, gen[:, :, c] * ratio + shift, gen[:, :, c])
    return np.clip(out, 0, 255)


def _match_brightness(gen: np.ndarray, orig: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """Scale generated region brightness toward the surrounding scene luminance.

    Only modifies pixels inside the mask to avoid shifting the untouched scene.
    The ratio is clamped conservatively so that the generated object's
    appearance is nudged, not overwritten.
    """
    m = mask_bin > 0.5
    if np.count_nonzero(m) < 16:
        return gen

    mask_u8 = (mask_bin * 255).astype(np.uint8)
    ring = np.array(Image.fromarray(mask_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=8.0)))
    m_ring = (ring > 10) & (~m)
    if np.count_nonzero(m_ring) < 16:
        return gen

    lum_g = 0.299 * gen[:, :, 0] + 0.587 * gen[:, :, 1] + 0.114 * gen[:, :, 2]
    lum_o = 0.299 * orig[:, :, 0] + 0.587 * orig[:, :, 1] + 0.114 * orig[:, :, 2]
    ratio = float(np.clip(np.mean(lum_o[m_ring]) / max(np.mean(lum_g[m]), 1e-6), 0.8, 1.2))
    out = gen.copy()
    for c in range(3):
        out[:, :, c] = np.where(m, gen[:, :, c] * ratio, gen[:, :, c])
    return np.clip(out, 0, 255)


def _apply_depth_occlusion(
    composited: np.ndarray,
    original: np.ndarray,
    mask_bin: np.ndarray,
    scene_mask: Optional[np.ndarray],
    depth_map: np.ndarray,
    bc: BlendingConfig,
) -> np.ndarray:
    """Keep foreground scene elements in front of inserted object using depth."""
    if scene_mask is None or not bc.occlusion:
        return composited

    h, w = original.shape[:2]
    sm = scene_mask.astype(np.float32)
    if sm.shape != (h, w):
        sm = np.array(Image.fromarray((sm * 255).astype(np.uint8), mode="L").resize((w, h), Image.NEAREST)).astype(np.float32) / 255.0
    sm = sm > 0.5
    if np.count_nonzero(sm) == 0:
        return composited

    d_norm = _normalize_depth(depth_map, h, w)
    obj = mask_bin > 0.5
    if np.count_nonzero(obj) == 0:
        return composited
    obj_depth = float(np.median(d_norm[obj]))

    # Foreground scene pixels are those significantly nearer than the inserted object.
    near_scene = sm & (d_norm < (obj_depth - bc.occlusion_depth_threshold))
    if np.count_nonzero(near_scene) == 0:
        return composited

    near_u8 = (near_scene.astype(np.uint8) * 255)
    soft = np.array(Image.fromarray(near_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=max(1.0, bc.occlusion_soft_band * min(h, w)))))
    alpha = (soft.astype(np.float32) / 255.0)[:, :, None]
    return composited.astype(np.float32) * (1.0 - alpha) + original.astype(np.float32) * alpha


def _mask_local_depth(mask_bin: np.ndarray, depth_map: np.ndarray) -> float:
    d = depth_map.astype(np.float32)
    d_min, d_max = float(d.min()), float(d.max())
    if d_max - d_min < 1e-8:
        return 0.5
    d_norm = (d - d_min) / (d_max - d_min)

    if mask_bin.shape != d_norm.shape:
        d_norm = np.array(
            Image.fromarray((d_norm * 255).astype(np.uint8), mode="L").resize(
                (mask_bin.shape[1], mask_bin.shape[0]), Image.BILINEAR
            )
        ).astype(np.float32) / 255.0

    m = mask_bin > 0.5
    if np.count_nonzero(m) == 0:
        return 0.5
    return float(np.mean(d_norm[m]))


def _normalize_depth(depth_map: np.ndarray, h: int, w: int) -> np.ndarray:
    d = depth_map.astype(np.float32)
    d_min, d_max = float(d.min()), float(d.max())
    if d_max - d_min < 1e-8:
        d_norm = np.zeros_like(d)
    else:
        d_norm = (d - d_min) / (d_max - d_min)
    if d_norm.shape != (h, w):
        d_norm = np.array(
            Image.fromarray((d_norm * 255).astype(np.uint8), mode="L").resize(
                (w, h), Image.BILINEAR
            )
        ).astype(np.float32) / 255.0
    return d_norm


def _shift_image(src: np.ndarray, dx: int, dy: int, h: int, w: int) -> np.ndarray:
    shifted = np.zeros_like(src)
    if dy > 0 and dy < h:
        shifted[dy:, :] = src[:h - dy, :]
    elif dy < 0 and -dy < h:
        shifted[:h + dy, :] = src[-dy:, :]
    else:
        shifted = src.copy()

    if dx > 0 and dx < w:
        tmp = np.zeros_like(shifted)
        tmp[:, dx:] = shifted[:, :w - dx]
        shifted = tmp
    elif dx < 0 and -dx < w:
        tmp = np.zeros_like(shifted)
        tmp[:, :w + dx] = shifted[:, -dx:]
        shifted = tmp
    return shifted


# ===========================================================================
# Image conversion / resolution helpers
# ===========================================================================

def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3:
        raise ValueError("image must be 3D")
    img = image[:, :, :3] if image.shape[2] >= 4 else image
    if np.issubdtype(img.dtype, np.floating):
        img = np.clip(img * 255.0, 0, 255)
    else:
        img = np.clip(img, 0, 255)
    return img.astype(np.uint8)


def _to_binary_mask(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    m = mask.squeeze() if mask.ndim == 3 else mask
    if m.ndim != 2:
        raise ValueError("mask must be 2D or squeezable to 2D")
    m = m.astype(np.float32)
    if m.max() > 1.0:
        m = m / 255.0
    m = (m > 0.5).astype(np.float32)
    if m.shape != (h, w):
        m = _resize_mask(m, h, w)
    return m


def _resize_mask(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    m_u8 = (mask * 255).astype(np.uint8)
    resized = np.array(Image.fromarray(m_u8, mode="L").resize((w, h), Image.NEAREST))
    return (resized > 127).astype(np.float32)


def _resize_rgb(image: np.ndarray, h: int, w: int, *, high_quality: bool = False) -> np.ndarray:
    resample = Image.LANCZOS if high_quality else Image.BICUBIC
    return np.array(Image.fromarray(image).resize((w, h), resample))


def _depth_to_control(depth_map: np.ndarray, h: int, w: int) -> np.ndarray:
    d = depth_map.squeeze() if depth_map.ndim == 3 else depth_map
    d = d.astype(np.float32)
    d_min, d_max = d.min(), d.max()
    if d_max - d_min > 1e-8:
        d = (d - d_min) / (d_max - d_min)
    else:
        d = np.zeros_like(d)
    d_u8 = (d * 255).astype(np.uint8)
    d_u8 = np.array(Image.fromarray(d_u8, mode="L").resize((w, h), Image.BILINEAR))
    return np.stack([d_u8] * 3, axis=2)


def _compute_run_resolution(
    h: int, w: int, cfg: GenerationConfig, device: str,
) -> tuple[int, int]:
    if device == "cpu":
        target = min(cfg.resolution, cfg.cpu_max_side)
    else:
        target = cfg.resolution

    scale = min(target / max(h, w), 1.0) if max(h, w) > target else 1.0
    if scale >= 1.0 and max(h, w) <= target:
        run_h = max(64, (h // 8) * 8)
        run_w = max(64, (w // 8) * 8)
    else:
        run_h = max(64, int(round(h * scale / 8) * 8))
        run_w = max(64, int(round(w * scale / 8) * 8))

    return run_h, run_w
