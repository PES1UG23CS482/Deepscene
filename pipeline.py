"""
DeepScene Pipeline — end-to-end multi-object scene insertion.

Stages:
  1. Segmentation (person exclusion)
  2. Depth estimation
  3. Scene analysis (geometry, ADE20K semantics, lighting zones, horizon)
  4. Object generation loop (semantic placement -> ControlNet inpainting -> composite)
  5. Final output

Usage:
    from pipeline import ScenePipeline
    pipe = ScenePipeline()
    result = pipe.run(image, "a red chair, a potted plant")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from config import PipelineConfig, PlacementConfig
from segmentation import SamSegmenter
from depth import DepthEstimator
from generation import ControlNetGenerator, estimate_light_sources, LightSource
from semantic_scene import (
    SemanticSceneAnalyzer,
    augment_prompt_for_lighting,
    build_semantic_placement_mask,
    classify_object_surface,
)

logger = logging.getLogger(__name__)

# Minimum placement region dimension (pixels).  Anything smaller is expanded.
_MIN_REGION_PX = 20
# Minimum mask coverage for the diffusion model to produce a recognisable object.
_MIN_MASK_RATIO = 0.03  # 3 %
_MAX_MASK_RATIO = 0.08  # 8 % (cap for auto-expansion)
# Pixel-diff threshold: below this the object is treated as NOT inserted.
_GENERATION_DIFF_THRESHOLD = 12.0
# Below this but above _GENERATION_DIFF_THRESHOLD we warn but still accept.
_GENERATION_WEAK_THRESHOLD = 20.0


class _SemanticScorer:
    """Lazy CLIP scorer for text-image semantic consistency."""

    def __init__(self) -> None:
        self._ready = False
        self._model = None
        self._proc = None
        self._torch = None

    def _ensure(self) -> bool:
        if self._ready:
            return True
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            self._torch = torch
            # ViT-L/14: stronger text–image agreement than base-patch32 for gating
            self._proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
            self._model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
            self._model.eval()
            self._ready = True
            return True
        except Exception as e:
            logger.warning("Semantic scorer unavailable: %s", e)
            return False

    def score(self, image_rgb: np.ndarray, text: str, box: tuple[int, int, int, int]) -> float:
        if not self._ensure():
            return 0.0
        x0, y0, x1, y1 = box
        h, w = image_rgb.shape[:2]
        x0 = max(0, min(w - 1, x0))
        y0 = max(0, min(h - 1, y0))
        x1 = max(x0 + 1, min(w, x1))
        y1 = max(y0 + 1, min(h, y1))
        crop = image_rgb[y0:y1, x0:x1]
        if crop.size == 0:
            return 0.0
        pil = Image.fromarray(crop)
        with self._torch.inference_mode():
            inputs = self._proc(text=[text], images=[pil], return_tensors="pt", padding=True)
            out = self._model(**inputs)
            img_f = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
            txt_f = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
            return float((img_f * txt_f).sum(dim=-1).item())


_SEMANTIC_SCORER = _SemanticScorer()


# ---------------------------------------------------------------------------
# Per-object diagnostics returned alongside the composite image
# ---------------------------------------------------------------------------

@dataclass
class ObjectPlacementInfo:
    """Diagnostics for one placed object — consumed by run_experiment / debug."""
    object_name: str = ""
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    bbox_w: int = 0
    bbox_h: int = 0
    depth_at_placement: float = 0.0
    scale_factor: float = 0.0
    mask_pixels: int = 0
    mask_pct: float = 0.0
    used_fallback_mask: bool = False
    generation_diff: float = 0.0
    generation_ok: bool = False
    suspicious_placement: bool = False
    warning: str = ""


@dataclass
class PipelineResult:
    """Full result of ScenePipeline.run()."""
    image: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 3), dtype=np.uint8))
    objects: list[ObjectPlacementInfo] = field(default_factory=list)
    any_object_inserted: bool = False


# ===========================================================================
# Perspective / horizon estimation
# ===========================================================================

def estimate_horizon_line(depth_map: np.ndarray) -> int:
    """Estimate the horizon line (y-coordinate) from the depth map.

    Strategy: the horizon separates "far" (sky/background) from "near" (ground).
    We look for the row where depth transitions most sharply from far to near
    by scanning vertical gradients of the row-mean depth profile.

    Returns:
        y-coordinate of the estimated horizon line.
    """
    h, w = depth_map.shape[:2]
    d = depth_map.astype(np.float32)
    d_min, d_max = float(d.min()), float(d.max())
    if d_max - d_min < 1e-8:
        return h // 2

    d_norm = (d - d_min) / (d_max - d_min)
    row_means = np.mean(d_norm, axis=1)

    row_smooth = np.convolve(row_means, np.ones(max(3, h // 40)) / max(3, h // 40), mode="same")

    gradient = np.gradient(row_smooth)

    search_top = int(h * 0.2)
    search_bot = int(h * 0.8)
    if search_bot <= search_top:
        return h // 2

    search_region = gradient[search_top:search_bot]
    horizon_y = search_top + int(np.argmax(np.abs(search_region)))

    return int(np.clip(horizon_y, int(h * 0.15), int(h * 0.85)))


def validate_perspective(
    mask: np.ndarray,
    horizon_y: int,
    depth_map: np.ndarray,
) -> bool:
    """Check that the object's base sits below the horizon (on the ground plane).

    Returns True if placement is physically consistent.
    """
    ys = np.where(mask > 0)[0]
    if ys.size == 0:
        return False

    base_y = int(ys.max())
    top_y = int(ys.min())

    if top_y < horizon_y * 0.8:
        logger.warning(
            "Object top (y=%d) is above horizon (y=%d) — may appear floating",
            top_y, horizon_y,
        )
        return False

    if base_y < horizon_y:
        logger.warning(
            "Object base (y=%d) is above horizon (y=%d) — not on ground plane",
            base_y, horizon_y,
        )
        return False

    return True


def snap_mask_to_ground(
    mask: np.ndarray,
    horizon_y: int,
    depth_map: np.ndarray,
) -> np.ndarray:
    """Shift mask downward so its base sits just below the horizon line.

    Only shifts if the mask is entirely above the horizon.
    """
    h, w = mask.shape
    ys = np.where(mask > 0)[0]
    if ys.size == 0:
        return mask

    base_y = int(ys.max())
    if base_y >= horizon_y:
        return mask

    shift = horizon_y - base_y + max(2, int(h * 0.01))
    if shift <= 0 or shift >= h:
        return mask

    shifted = np.zeros_like(mask)
    shifted[shift:, :] = mask[:h - shift, :]
    return shifted


# ===========================================================================
# Main Pipeline
# ===========================================================================

class ScenePipeline:
    """
    Orchestrates: segmentation -> depth -> scene analysis -> generation -> composite.
    Models are loaded once at init and reused across calls.
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self._cfg = config or PipelineConfig()
        device = self._cfg.device.resolve()
        logger.info("Initializing pipeline on %s", device)

        self._segmenter = SamSegmenter(self._cfg.segmentation, device=device)
        self._depth_est = DepthEstimator(self._cfg.depth, device=device)
        self._generator = ControlNetGenerator(
            self._cfg.generation, self._cfg.blending,
            material_config=self._cfg.material, device=device,
        )
        self._semantic = SemanticSceneAnalyzer(self._cfg.placement, device=device)
        self._device = device

    def run(
        self,
        image: np.ndarray,
        prompt: str,
        *,
        seed: Optional[int] = None,
    ) -> PipelineResult:
        """
        Full pipeline with physical consistency checks.

        Args:
            image:  RGB uint8 (H, W, 3)
            prompt: object description(s), comma-separated for multi-object
            seed:   random seed for reproducibility

        Returns:
            PipelineResult with composite image and per-object diagnostics.
        """
        _validate_image(image)
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be non-empty")

        seed = seed if seed is not None else self._cfg.seed
        rng = np.random.default_rng(seed)
        try:
            import torch
            torch.manual_seed(seed)
        except Exception:
            pass

        prompts = _parse_prompts(prompt)
        logger.info("Objects to place: %d — %s", len(prompts), prompts)

        debug_dir = self._cfg.debug_dir if self._cfg.debug else None
        h, w = image.shape[:2]
        result = PipelineResult()

        # 1. Segmentation
        logger.info("Stage 1/6: Segmentation")
        person_mask = self._segmenter.segment(image).astype(np.uint8)

        # 2. Depth estimation
        logger.info("Stage 2/6: Depth estimation")
        depth_map = self._depth_est.estimate(image)
        if depth_map.shape != (h, w):
            depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)

        # 3. Scene analysis (geometry + ADE20K semantics + lighting zones)
        logger.info("Stage 3/6: Scene analysis")
        ground = _build_ground_band(person_mask, depth_map, self._cfg.placement)
        semantic_maps = self._semantic.analyze(image)
        horizon_y = estimate_horizon_line(depth_map)
        lights = estimate_light_sources(
            image, max_lights=self._cfg.blending.max_light_sources,
        )
        for i, lt in enumerate(lights):
            logger.info("Light %d: dir=(%.2f, %.2f) weight=%.0f%%",
                        i + 1, lt.dx, lt.dy, lt.weight * 100)
        logger.info("Horizon at y=%d (%.1f%%)", horizon_y, horizon_y / h * 100)

        if debug_dir:
            _save_debug_maps(
                debug_dir, person_mask, depth_map, ground, image, horizon_y, lights,
                semantic_maps,
            )

        # 4. Object generation loop
        logger.info("Stage 4/6: Object generation")
        used = np.zeros((h, w), dtype=np.uint8)
        current = image.copy()

        for i, obj_name in enumerate(prompts):
            info = ObjectPlacementInfo(object_name=obj_name)
            d_norm = _normalize(depth_map)

            # Debug-only manual override for placement bbox (first object only).
            if self._cfg.debug_manual_bbox is not None and i == 0:
                x0, y0, x1, y1 = self._cfg.debug_manual_bbox
                x0 = int(np.clip(x0, 0, w - 1))
                y0 = int(np.clip(y0, 0, h - 1))
                x1 = int(np.clip(x1, x0 + 1, w))
                y1 = int(np.clip(y1, y0 + 1, h))
                box = (x0, y0, x1, y1)
                region = np.zeros((h, w), dtype=np.uint8)
                region[y0:y1, x0:x1] = 1
                info.used_fallback_mask = True
                logger.info("DEBUG manual bbox override: bbox=%s", box)
            else:
                surface = classify_object_surface(obj_name)
                logger.info("Object '%s' → semantic surface rule: %s", obj_name, surface.value)
                semantic_avail = build_semantic_placement_mask(
                    ground, person_mask, semantic_maps, surface,
                )
                available = (semantic_avail > 0) & (used == 0)
                if np.count_nonzero(available) == 0:
                    logger.warning(
                        "No pixels for semantic rule %s — falling back to geometric ground",
                        surface.value,
                    )
                    available = (ground > 0) & (used == 0) & (person_mask == 0)
                region, box = _sample_placement(
                    available.astype(np.uint8),
                    depth_map,
                    self._cfg.placement,
                    rng,
                    lighting_weight=semantic_maps.lighting_weight,
                )

            if region is None or box is None:
                logger.warning("No valid region for object %d: %s", i + 1, obj_name)
                info.warning = "no_valid_region"
                result.objects.append(info)
                continue

            info.bbox = box

            # --- Perspective validation + correction ---
            if self._cfg.placement.perspective_validation:
                if not validate_perspective(region, horizon_y, depth_map):
                    logger.info("Adjusting placement for perspective consistency")
                    region = snap_mask_to_ground(region, horizon_y, depth_map)
                    if not validate_perspective(region, horizon_y, depth_map):
                        logger.warning("Object %d: could not fix perspective — placing anyway", i + 1)

            region = _clean_mask(region, self._cfg.placement)

            # ============================================================
            # STEP 1: Mask validation — NEVER pass empty mask to generator
            # ============================================================
            mask_px = int(np.count_nonzero(region))
            mask_pct = mask_px / (h * w) * 100.0
            logger.info(
                "Object %d mask stats: sum=%d  nonzero=%.2f%%",
                i + 1, mask_px, mask_pct,
            )

            if mask_px == 0:
                x0, y0, x1, y1 = box
                logger.warning(
                    "EMPTY MASK DETECTED — bbox=(%d,%d,%d,%d). Building fallback.",
                    x0, y0, x1, y1,
                )
                region, box = _build_fallback_mask(box, h, w)
                mask_px = int(np.count_nonzero(region))
                mask_pct = mask_px / (h * w) * 100.0
                info.used_fallback_mask = True
                logger.info("Using fallback rectangular mask (%d px, %.2f%%)", mask_px, mask_pct)

            # Expand mask if coverage is below the minimum required for
            # the diffusion model to produce a recognisable object.
            region, box = _expand_mask_to_min_ratio(
                region, box, h, w,
                force_double=self._cfg.force_visible,
            )
            mask_px = int(np.count_nonzero(region))
            mask_pct = mask_px / (h * w) * 100.0

            # Enforce dtype/values
            region = np.where(region > 0, np.uint8(1), np.uint8(0))

            info.mask_pixels = mask_px
            info.mask_pct = mask_pct
            info.bbox = box
            info.bbox_w = box[2] - box[0]
            info.bbox_h = box[3] - box[1]

            cy_r = (box[1] + box[3]) // 2
            cx_r = (box[0] + box[2]) // 2
            info.depth_at_placement = float(d_norm[min(cy_r, h - 1), min(cx_r, w - 1)])
            pc = self._cfg.placement
            if pc.perspective_scale_enabled:
                s = pc.perspective_scale_near + info.depth_at_placement * (
                    pc.perspective_scale_far - pc.perspective_scale_near
                )
                info.scale_factor = float(np.clip(s, pc.perspective_scale_far, pc.perspective_scale_near))
            else:
                info.scale_factor = float(np.clip(1.15 - 0.5 * info.depth_at_placement, 0.75, 1.15))

            # STEP 4: Placement validity warnings
            suspicious = False
            if info.bbox_w < _MIN_REGION_PX or info.bbox_h < _MIN_REGION_PX:
                logger.warning("Suspicious placement region: too small (%dx%d)", info.bbox_w, info.bbox_h)
                suspicious = True
            edge_margin = 5
            if box[0] < edge_margin or box[1] < edge_margin or box[2] > w - edge_margin or box[3] > h - edge_margin:
                logger.warning("Suspicious placement region: near image edge bbox=(%d,%d,%d,%d)", *box)
                suspicious = True
            info.suspicious_placement = suspicious

            logger.info(
                "Object %d (%s) placement: bbox=(%d,%d,%d,%d) %dx%d  depth=%.3f  scale=%.2f%s",
                i + 1, obj_name, *box, info.bbox_w, info.bbox_h,
                info.depth_at_placement, info.scale_factor,
                "  [SUSPICIOUS]" if suspicious else "",
            )

            # STEP 2: Prompt logging
            if self._cfg.force_visible:
                bare_name = obj_name.strip()
                for prefix in ("a realistic ", "a large ", "a ", "an ", "the "):
                    if bare_name.lower().startswith(prefix):
                        bare_name = bare_name[len(prefix):]
                        break
                obj_prompt = (
                    f"a large, clearly visible {bare_name}, full object, "
                    "four legs, backrest, distinct silhouette, "
                    "dominant in the scene, sharp edges, high contrast, photorealistic, 4k, "
                    "not blended into background"
                )
            else:
                obj_prompt = augment_prompt_for_lighting(_format_prompt(obj_name), region, image)
            logger.info("GENERATION PROMPT: %s", obj_prompt)
            obj_seed = seed + i

            candidate_params: list[dict] = []
            profile = self._cfg.runtime_profile
            if self._cfg.force_visible:
                candidate_params.extend([
                    dict(guidance_scale=18.0, strength=1.0, controlnet_conditioning_scale=0.0, num_inference_steps=55),
                    dict(guidance_scale=20.0, strength=1.0, controlnet_conditioning_scale=0.0, num_inference_steps=65),
                    dict(guidance_scale=16.0, strength=0.95, controlnet_conditioning_scale=0.0, num_inference_steps=45),
                ])
            else:
                if profile == "fast":
                    candidate_params.extend([
                        dict(guidance_scale=9.5, strength=0.9, controlnet_conditioning_scale=0.0, num_inference_steps=22),
                        dict(guidance_scale=10.5, strength=0.95, controlnet_conditioning_scale=0.0, num_inference_steps=26),
                    ])
                elif profile == "max_quality":
                    candidate_params.extend([
                        dict(guidance_scale=11.0, strength=0.95, controlnet_conditioning_scale=0.0, num_inference_steps=50),
                        dict(guidance_scale=12.5, strength=1.0, controlnet_conditioning_scale=0.05, num_inference_steps=58),
                        dict(guidance_scale=13.5, strength=1.0, controlnet_conditioning_scale=0.0, num_inference_steps=65),
                        dict(guidance_scale=12.0, strength=0.98, controlnet_conditioning_scale=0.0, num_inference_steps=60),
                    ])
                else:
                    candidate_params.extend([
                        dict(guidance_scale=11.0, strength=0.95, controlnet_conditioning_scale=0.0, num_inference_steps=35),
                        dict(guidance_scale=12.5, strength=1.0, controlnet_conditioning_scale=0.05, num_inference_steps=40),
                        dict(guidance_scale=10.0, strength=0.9, controlnet_conditioning_scale=0.0, num_inference_steps=30),
                    ])

            best_out = None
            best_quality = -1e9
            best_diff = 0.0
            retry = 0
            for ci, params in enumerate(candidate_params):
                cand_prompt = obj_prompt
                out_c = self._generator.generate(
                    current, depth_map, region, cand_prompt,
                    seed=obj_seed + ci * 101,
                    scene_mask=person_mask.astype(np.float32),
                    debug_dir=debug_dir,
                    allow_debug_overlays=self._cfg.debug and self._cfg.debug_force_visible_overlays,
                    **params,
                )
                masked_diff = _masked_pixel_diff(current, out_c, region)
                clip_score = _SEMANTIC_SCORER.score(out_c, obj_name, box)
                # Weighted semantic quality: object relevance + visible change.
                quality_score = masked_diff + 57.0 * max(0.0, clip_score)
                logger.info(
                    "Candidate %d/%d: diff=%.2f clip=%.3f quality=%.2f params=%s",
                    ci + 1, len(candidate_params), masked_diff, clip_score, quality_score, params,
                )
                if quality_score > best_quality:
                    best_quality = quality_score
                    best_out = out_c
                    best_diff = masked_diff
                retry = ci + 1

            out = best_out if best_out is not None else current.copy()
            gen_diff = best_diff
            info.generation_diff = gen_diff
            # Primary quality gate combines diff and semantic score.
            semantic = _SEMANTIC_SCORER.score(out, obj_name, box)
            quality = (gen_diff >= _GENERATION_DIFF_THRESHOLD) and (semantic >= 0.18 or gen_diff >= _GENERATION_WEAK_THRESHOLD)

            # Recovery pass: stronger plain inpaint if candidates look weak (reduces spurious failures).
            if not quality and best_out is not None:
                steps_rec = max(40, int(self._cfg.generation.num_inference_steps_gpu))
                logger.warning(
                    "Quality gate not met (diff=%.2f sem=%.3f) — recovery inpaint",
                    gen_diff, semantic,
                )
                out_rec = self._generator.generate(
                    current, depth_map, region, obj_prompt,
                    seed=obj_seed + 10007,
                    scene_mask=person_mask.astype(np.float32),
                    debug_dir=debug_dir,
                    allow_debug_overlays=self._cfg.debug and self._cfg.debug_force_visible_overlays,
                    guidance_scale=13.5,
                    strength=0.99,
                    controlnet_conditioning_scale=0.0,
                    num_inference_steps=steps_rec,
                )
                rec_diff = _masked_pixel_diff(current, out_rec, region)
                rec_sem = _SEMANTIC_SCORER.score(out_rec, obj_name, box)
                if rec_diff > gen_diff or (
                    rec_diff >= _GENERATION_DIFF_THRESHOLD * 0.85 and rec_sem > semantic
                ):
                    out = out_rec
                    gen_diff = rec_diff
                    semantic = rec_sem
                    info.generation_diff = gen_diff
                quality = (gen_diff >= _GENERATION_DIFF_THRESHOLD) and (
                    semantic >= 0.18 or gen_diff >= _GENERATION_WEAK_THRESHOLD
                )

            if not quality and gen_diff >= 9.5 and semantic >= 0.14:
                logger.warning(
                    "Borderline acceptance (diff=%.2f sem=%.3f) — treating as visible insertion",
                    gen_diff, semantic,
                )
                quality = True

            info.generation_ok = quality

            if not quality:
                logger.error(
                    "FAIL: Object '%s' not production-visible (diff=%.2f sem=%.3f after %d tries). "
                    "Object is NOT instantly recognizable.",
                    obj_name, gen_diff, semantic, retry,
                )
                info.warning = "object_not_inserted"
            elif gen_diff < _GENERATION_WEAK_THRESHOLD:
                logger.warning(
                    "WEAK: '%s' inserted but marginal (diff=%.2f sem=%.3f)",
                    obj_name, gen_diff, semantic,
                )
                result.any_object_inserted = True
            else:
                logger.info("Object %d result: quality=good (diff=%.2f sem=%.3f)", i + 1, gen_diff, semantic)
                result.any_object_inserted = True

            current = out
            used = np.where(region > 0, 1, used).astype(np.uint8)

            if debug_dir:
                _save_object_debug(debug_dir, i, region, current, image, box)

            result.objects.append(info)

        # 5. Final output
        logger.info("Stage 5/6: Upscale check")
        if self._cfg.generation.upscale_final and (current.shape[:2] != image.shape[:2]):
            current = np.array(
                Image.fromarray(current).resize(
                    (image.shape[1], image.shape[0]), Image.LANCZOS
                )
            )

        logger.info("Stage 6/6: Complete")
        if debug_dir:
            Image.fromarray(current).save(Path(debug_dir) / "final_output.png")

        # Visibility guarantee: if nothing was visibly inserted, raise.
        result.image = current
        if not result.any_object_inserted:
            warnings = [o.warning for o in result.objects if o.warning]
            raise RuntimeError(
                f"Generation failed: no visible object inserted for prompt '{prompt}'. "
                f"Diagnostics: {warnings}"
            )

        return result


# ===========================================================================
# Placement logic
# ===========================================================================

def _build_ground_band(
    person_mask: np.ndarray,
    depth_map: np.ndarray,
    pc: PlacementConfig,
) -> np.ndarray:
    h, w = person_mask.shape
    ys = np.where(person_mask > 0)[0]
    lowest = int(ys.max()) if ys.size > 0 else int(h * 0.65)
    band_start = max(int(h * pc.ground_band_ratio), lowest + 2)
    band_start = min(max(0, band_start), h - 1)

    band = np.zeros((h, w), dtype=np.uint8)
    band[band_start:, :] = 1

    d_norm = _normalize(depth_map)
    band_vals = d_norm[band_start:, :].ravel()
    ref = float(np.median(band_vals)) if band_vals.size else float(np.median(d_norm))
    similar = np.abs(d_norm - ref) <= pc.depth_similarity_threshold

    # Reject steep depth transitions (edges of furniture, walls, etc.)
    gx = cv2.Sobel(d_norm, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(d_norm, cv2.CV_32F, 0, 1, ksize=5)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    smooth_surface = grad_mag < pc.depth_gradient_reject

    # Reject high local depth variance (uneven surfaces)
    variance_map = _local_depth_variance(d_norm, window=15)
    low_var = variance_map < pc.max_depth_variance

    result = ((band > 0) & (person_mask == 0) & similar & smooth_surface & low_var)
    return result.astype(np.uint8)


def _local_depth_variance(d_norm: np.ndarray, window: int = 15) -> np.ndarray:
    """Compute local variance of depth in a sliding window."""
    k = max(3, window) | 1
    mean = cv2.blur(d_norm, (k, k))
    sqr_mean = cv2.blur(d_norm ** 2, (k, k))
    variance = np.clip(sqr_mean - mean ** 2, 0.0, None)
    return variance


def _sample_placement(
    available: np.ndarray,
    depth_map: np.ndarray,
    pc: PlacementConfig,
    rng: np.random.Generator,
    lighting_weight: Optional[np.ndarray] = None,
) -> tuple[Optional[np.ndarray], Optional[tuple[int, int, int, int]]]:
    h, w = available.shape
    ys, xs = np.where(available > 0)
    if ys.size == 0:
        return None, None

    if (
        lighting_weight is not None
        and lighting_weight.shape == (h, w)
        and pc.lighting_placement_strength > 1e-6
    ):
        s = float(np.clip(pc.lighting_placement_strength, 0.0, 1.0))
        lw = lighting_weight[ys, xs].astype(np.float64)
        uni = np.ones_like(lw)
        probs = (1.0 - s) * uni + s * lw
        probs = np.maximum(probs, 1e-10)
        probs /= probs.sum()
    else:
        probs = np.ones(ys.size, dtype=np.float64)
        probs /= probs.sum()

    d_norm = _normalize(depth_map)
    n_try = max(1, int(pc.placement_candidates))
    best_region = None
    best_box = None
    best_score = -1e9
    best_depth = 0.0
    best_scale = 1.0
    for _ in range(n_try):
        pick = int(rng.choice(ys.size, p=probs))
        cy, cx = int(ys[pick]), int(xs[pick])
        local_depth = float(d_norm[cy, cx])

        if pc.perspective_scale_enabled:
            scale = pc.perspective_scale_near + local_depth * (
                pc.perspective_scale_far - pc.perspective_scale_near
            )
            scale = float(np.clip(scale, pc.perspective_scale_far, pc.perspective_scale_near))
        else:
            scale = float(np.clip(1.15 - 0.5 * local_depth, 0.75, 1.15))

        bw = max(16, int(w * pc.region_width_ratio * scale))
        bh = max(16, int(h * pc.region_height_ratio * scale))
        x0 = max(0, cx - bw // 2)
        y1 = min(h, cy + 1)
        y0 = max(0, y1 - bh)
        x1 = min(w, x0 + bw)

        region = np.zeros((h, w), dtype=np.uint8)
        region[y0:y1, x0:x1] = 1
        region = (region & (available > 0)).astype(np.uint8)
        cov = int(np.count_nonzero(region))
        if cov == 0:
            continue
        # Prefer larger valid support with some depth smoothness around candidate.
        yy0, yy1 = max(0, y0 - 3), min(h, y1 + 3)
        xx0, xx1 = max(0, x0 - 3), min(w, x1 + 3)
        depth_var = float(np.var(d_norm[yy0:yy1, xx0:xx1]))
        score = cov - 1800.0 * depth_var
        if score > best_score:
            best_score = score
            best_region = region
            best_box = (x0, y0, x1, y1)
            best_depth = local_depth
            best_scale = scale

    if best_region is None or best_box is None:
        return None, None
    logger.info("Perspective scale: depth=%.3f -> scale=%.2f, best_score=%.1f",
                best_depth, best_scale, best_score)
    return best_region, best_box


def _build_fallback_mask(
    box: tuple[int, int, int, int],
    h: int,
    w: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Create a solid rectangular mask from a bbox, enforcing min size and bounds."""
    x0, y0, x1, y1 = box
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w, x1)
    y1 = min(h, y1)
    bw = x1 - x0
    bh = y1 - y0
    if bw < _MIN_REGION_PX:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - _MIN_REGION_PX // 2)
        x1 = min(w, x0 + _MIN_REGION_PX)
    if bh < _MIN_REGION_PX:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - _MIN_REGION_PX // 2)
        y1 = min(h, y0 + _MIN_REGION_PX)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 1
    return mask, (x0, y0, x1, y1)


def _expand_mask_to_min_ratio(
    region: np.ndarray,
    box: tuple[int, int, int, int],
    h: int,
    w: int,
    *,
    force_double: bool = False,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Expand the placement bbox so the mask covers at least *_MIN_MASK_RATIO* of the image.

    The expansion is capped so the mask never exceeds *_MAX_MASK_RATIO*. If the
    original mask is extremely small, we rebuild a rectangle of target size
    centred on the bbox instead of scaling the bbox dimensions (which would
    overshoot for near-zero starting sizes).

    Args:
        force_double:  When True (--force-visible), double the mask area unconditionally.
    """
    total_px = h * w
    current_ratio = np.count_nonzero(region) / total_px

    if force_double:
        # In force-visible mode we still want a sufficiently large mask to
        # prevent the inpainting model from simply reconstructing background.
        target_ratio = min(max(current_ratio * 2.0, _MIN_MASK_RATIO + 0.01), _MAX_MASK_RATIO)
    elif current_ratio >= _MIN_MASK_RATIO:
        return region, box
    else:
        target_ratio = min(_MIN_MASK_RATIO + 0.01, _MAX_MASK_RATIO)

    target_px = int(target_ratio * total_px)

    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    bw = max(x1 - x0, _MIN_REGION_PX)
    bh = max(y1 - y0, _MIN_REGION_PX)

    aspect = bw / max(bh, 1)
    new_bh = int(np.sqrt(target_px / max(aspect, 0.1)))
    new_bw = int(new_bh * aspect)
    new_bw = max(new_bw, _MIN_REGION_PX)
    new_bh = max(new_bh, _MIN_REGION_PX)

    nx0 = max(0, int(cx - new_bw / 2))
    ny0 = max(0, int(cy - new_bh / 2))
    nx1 = min(w, nx0 + new_bw)
    ny1 = min(h, ny0 + new_bh)

    new_region = np.zeros((h, w), dtype=np.uint8)
    new_region[ny0:ny1, nx0:nx1] = 1
    new_box = (nx0, ny0, nx1, ny1)

    new_ratio = np.count_nonzero(new_region) / total_px
    logger.info(
        "Mask expanded: %.2f%% → %.2f%%  bbox (%d,%d,%d,%d) → (%d,%d,%d,%d)%s",
        current_ratio * 100, new_ratio * 100,
        x0, y0, x1, y1, nx0, ny0, nx1, ny1,
        "  [FORCE-VISIBLE]" if force_double else "",
    )
    return new_region, new_box


def _masked_pixel_diff(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute per-channel pixel difference inside the mask."""
    m = mask > 0
    if np.count_nonzero(m) == 0:
        return 0.0
    return float(np.mean(np.abs(after[m].astype(np.float32) - before[m].astype(np.float32))))


def _clean_mask(mask: np.ndarray, pc: PlacementConfig) -> np.ndarray:
    m = (mask * 255).astype(np.uint8)
    h, w = m.shape
    before_px = int(np.count_nonzero(m))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_area = max(64, int(pc.mask_min_area_ratio * h * w))
    filtered = np.zeros_like(m)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            filtered[labels == lbl] = 255

    # If filtering removed everything but original mask was non-trivial, keep original
    if np.count_nonzero(filtered) == 0 and before_px > 0:
        logger.warning(
            "_clean_mask: CC filter removed entire mask (%d px, min_area=%d). Restoring.",
            before_px, min_area,
        )
        filtered = m

    k = max(3, pc.mask_dilate_px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(filtered, kernel, iterations=1)
    blurred = cv2.GaussianBlur(dilated, (0, 0), sigmaX=2.0)
    out = (blurred > 127).astype(np.uint8)

    after_px = int(np.count_nonzero(out))
    if before_px > 0 and after_px == 0:
        logger.warning(
            "_clean_mask: blur/threshold killed mask (%d→0). Falling back to dilated.",
            before_px,
        )
        out = (dilated > 0).astype(np.uint8)

    return out


# ===========================================================================
# Prompt engineering
# ===========================================================================

def _parse_prompts(raw: str) -> list[str]:
    """Split a prompt into separate objects.

    Only comma-separated parts that begin with an article ('a', 'an', 'the')
    or a digit are treated as distinct objects.  Parts without a leading
    article are folded back into the previous object as descriptors.

    Examples:
        "a wooden chair, a potted plant"  → ["a wooden chair", "a potted plant"]
        "a wooden chair, clearly visible" → ["a wooden chair, clearly visible"]
    """
    import re
    _ARTICLE_RE = re.compile(r"^(?:a|an|the|\d)\b", re.IGNORECASE)

    segments = [s.strip() for s in raw.split(",") if s.strip()]
    if not segments:
        return ["object"]

    objects: list[str] = [segments[0]]
    for seg in segments[1:]:
        if _ARTICLE_RE.match(seg):
            objects.append(seg)
        else:
            objects[-1] += ", " + seg

    return objects


def _format_prompt(obj_name: str) -> str:
    name = obj_name.strip()
    low = name.lower()

    if not low.startswith(("a ", "an ", "the ")):
        name = f"a {name}"

    extras: list[str] = []
    if "visible" not in low:
        extras.append("clearly visible")
    if "ground" not in low and "floor" not in low:
        extras.append("standing on the ground")
    if "realistic" not in low and "photorealistic" not in low:
        extras.append("photorealistic")
    extras.extend(["sharp details", "correct scale", "high quality photo"])

    return name + ", " + ", ".join(extras)


# ===========================================================================
# Debug outputs
# ===========================================================================

def _save_debug_maps(
    debug_dir: str,
    person_mask: np.ndarray,
    depth_map: np.ndarray,
    ground: np.ndarray,
    image: np.ndarray,
    horizon_y: int,
    lights: list[LightSource],
    semantic_maps: Optional[object] = None,
) -> None:
    d = Path(debug_dir)
    d.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]

    Image.fromarray((person_mask * 255).astype(np.uint8), mode="L").save(d / "person_mask.png")

    depth_u8 = (np.clip(depth_map, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(depth_u8, mode="L").save(d / "depth_debug.png")

    depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
    img_bgr = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(img_bgr, 0.6, depth_color, 0.4, 0.0)
    cv2.imwrite(str(d / "depth_overlay.png"), overlay)

    Image.fromarray((ground * 255).astype(np.uint8), mode="L").save(d / "placement_debug.png")

    # Horizon + multi-light visualization
    scene_vis = img_bgr.copy()
    cv2.line(scene_vis, (0, horizon_y), (w - 1, horizon_y), (0, 0, 255), 2)
    cv2.putText(scene_vis, f"horizon y={horizon_y}", (10, horizon_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cx, cy = w // 2, h // 4
    base_len = min(h, w) // 5
    colors = [(0, 255, 255), (0, 200, 200), (0, 150, 150)]
    for i, lt in enumerate(lights):
        color = colors[i % len(colors)]
        arrow_len = int(base_len * max(0.4, lt.weight))
        thickness = max(1, 3 - i)
        ex = int(cx + lt.dx * arrow_len)
        ey = int(cy + lt.dy * arrow_len)
        cv2.arrowedLine(scene_vis, (cx, cy), (ex, ey), color, thickness, tipLength=0.25)
        label = f"L{i+1} {lt.weight:.0%}"
        cv2.putText(scene_vis, label, (ex + 5, ey - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    cv2.putText(scene_vis, f"{len(lights)} light(s)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imwrite(str(d / "scene_analysis.png"), scene_vis)

    if semantic_maps is not None:
        sm = semantic_maps
        vis = np.zeros((h, w, 3), dtype=np.uint8)
        vis[:, :, 0] = sm.forbidden * 255
        vis[:, :, 1] = sm.support_floor * 200
        vis[:, :, 2] = sm.support_table * 200
        vis = cv2.addWeighted(image[:, :, ::-1], 0.55, vis, 0.45, 0.0)
        cv2.imwrite(str(d / "semantic_overlay.png"), vis)
        lw_u8 = (np.clip(sm.lighting_weight, 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(str(d / "lighting_weights.png"), lw_u8)


# ===========================================================================
# Per-object debug output (STEP 6)
# ===========================================================================

def _save_object_debug(
    debug_dir: str,
    obj_idx: int,
    region: np.ndarray,
    generated: np.ndarray,
    original: np.ndarray,
    box: tuple[int, int, int, int],
) -> None:
    d = Path(debug_dir)
    d.mkdir(parents=True, exist_ok=True)
    tag = f"obj{obj_idx:02d}"

    # mask_debug — white where mask is active
    mask_vis = (region * 255).astype(np.uint8)
    Image.fromarray(mask_vis, mode="L").save(d / f"{tag}_mask_debug.png")

    # placement_overlay — bbox drawn on generated output so object + box are visible
    x0, y0, x1, y1 = box
    overlay_gen = cv2.cvtColor(generated.copy(), cv2.COLOR_RGB2BGR)
    cv2.rectangle(overlay_gen, (x0, y0), (x1, y1), (0, 255, 0), 2)
    label = f"{x1 - x0}x{y1 - y0}"
    cv2.putText(overlay_gen, label, (x0, max(y0 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(d / f"{tag}_placement_overlay.png"), overlay_gen)

    # placement_overlay_original — bbox drawn on original for comparison
    overlay_orig = cv2.cvtColor(original.copy(), cv2.COLOR_RGB2BGR)
    cv2.rectangle(overlay_orig, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.imwrite(str(d / f"{tag}_placement_overlay_original.png"), overlay_orig)

    # diff_map — per-pixel absolute difference heatmap
    diff = np.mean(np.abs(generated.astype(np.float32) - original.astype(np.float32)), axis=2)
    diff_u8 = np.clip(diff * 4, 0, 255).astype(np.uint8)
    diff_color = cv2.applyColorMap(diff_u8, cv2.COLORMAP_JET)
    cv2.imwrite(str(d / f"{tag}_diff_map.png"), diff_color)


# ===========================================================================
# Utilities
# ===========================================================================

def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be numpy array")
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("image must be (H, W, 3) or (H, W, 4)")


def _normalize(arr: np.ndarray) -> np.ndarray:
    a_min, a_max = float(arr.min()), float(arr.max())
    if a_max - a_min < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - a_min) / (a_max - a_min)).astype(np.float32)
