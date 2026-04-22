"""Centralized configuration for the DeepScene pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


def _auto_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


@dataclass
class DeviceConfig:
    device: Optional[str] = None

    def resolve(self) -> str:
        return self.device or _auto_device()


@dataclass
class SegmentationConfig:
    model_type: str = "vit_h"
    checkpoint: str = "sam_vit_h_4b8939.pth"
    strategy: str = "largest"
    points_per_side: int = 32
    pred_iou_thresh: float = 0.88
    stability_score_thresh: float = 0.95
    person_prior_weight: float = 0.55


@dataclass
class DepthConfig:
    # depth_anything_v2: best free monocular stack in Transformers vs legacy V1
    backend: str = "depth_anything_v2"
    model_size: str = "small"
    model_id: Optional[str] = None


@dataclass
class GenerationConfig:
    base_model_id: str = "runwayml/stable-diffusion-v1-5"
    controlnet_model_id: str = "lllyasviel/sd-controlnet-depth"
    inpaint_model_id: str = "runwayml/stable-diffusion-inpainting"
    # Primary: RealVisXL SDXL inpaint (OpenRAIL++). Fallback: official SDXL inpaint.
    plain_inpaint_model_id: Optional[str] = "OzzyGT/RealVisXL_V4.0_inpainting"
    plain_inpaint_fallback_ids: tuple[str, ...] = (
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    )
    prefer_plain_inpaint: bool = True
    guidance_scale: float = 11.0
    strength: float = 1.0
    controlnet_conditioning_scale: float = 0.0
    num_inference_steps_gpu: int = 35
    num_inference_steps_cpu: int = 10
    cpu_max_side: int = 512
    negative_prompt: str = (
        "blurry, distorted, incomplete, cut off, faint, "
        "floating, levitating, broken geometry, "
        "unrealistic placement, bad perspective, oversized, tiny object, "
        "text, letters, words, typography, logo, watermark, label, signage, "
        "signature, stamp, QR code, barcode, "
        "cartoon, anime, illustration, cgi, 3d render, plastic toy, oversaturated"
    )
    resolution: Literal[512, 768, 1024] = 512
    upscale_final: bool = False


@dataclass
class BlendingConfig:
    feather_radius_ratio: float = 0.024
    feather_min: float = 9.0
    feather_max: float = 28.0
    shadow_strength: float = 0.38
    shadow_blur_ratio: float = 0.025
    shadow_blur_min: float = 12.0
    shadow_blur_max: float = 35.0
    shadow_offset_ratio: float = 0.02
    color_match: bool = True
    brightness_match: bool = True
    color_temperature_match: bool = True
    light_aware_shadow: bool = True
    depth_aware_shadow: bool = True
    max_light_sources: int = 3
    secondary_shadow_decay: float = 0.5
    # --- Scene interaction ---
    occlusion: bool = True
    contact_shadow: bool = True
    contact_shadow_strength: float = 0.58
    contact_shadow_blur_px: float = 3.5
    reflection_hint: bool = False
    reflection_opacity: float = 0.12
    reflection_blur_ratio: float = 0.01
    color_bleed: bool = True
    color_bleed_radius_ratio: float = 0.03
    color_bleed_strength: float = 0.08
    rim_light: bool = True
    rim_light_strength: float = 0.25
    rim_light_width_px: int = 3
    # --- Depth-aware shadow ---
    depth_gradient_shadow: bool = True
    shadow_sharpness_near: float = 0.4
    shadow_sharpness_far: float = 2.5
    # --- Depth-aware occlusion ---
    occlusion_depth_threshold: float = 0.05
    occlusion_soft_band: float = 0.03
    # --- Depth-aware edge refinement ---
    depth_edge_refinement: bool = True
    depth_edge_gradient_weight: float = 0.6


@dataclass
class MaterialConfig:
    mode: Literal["auto", "manual"] = "auto"
    material_type: Literal["default", "metal", "plastic", "wood", "glass", "fabric", "ceramic"] = "default"
    specular_strength: float = 1.0
    highlight_size_ratio: float = 0.06


@dataclass
class DatasetConfig:
    root_dir: str = "datasets"
    processed_dir: str = "datasets/processed"
    target_resolution: Literal[512, 768, 1024] = 512
    coco_annotation_file: str = "datasets/coco/annotations/instances_val2017.json"
    coco_image_dir: str = "datasets/coco/val2017"
    ade20k_image_dir: str = "datasets/ade20k/images"
    ade20k_annotation_dir: str = "datasets/ade20k/annotations"
    ade20k_scene_index: str = "datasets/ade20k/sceneCategories.txt"
    depth_image_dir: str = "datasets/depth/rgb"
    depth_map_dir: str = "datasets/depth/depth"
    max_samples_per_dataset: Optional[int] = None


@dataclass
class PlacementConfig:
    ground_band_ratio: float = 0.78
    region_width_ratio: float = 0.18
    region_height_ratio: float = 0.16
    depth_similarity_threshold: float = 0.08
    mask_dilate_px: int = 12
    mask_min_area_ratio: float = 0.0008
    perspective_validation: bool = True
    # --- Depth-aware placement ---
    max_depth_variance: float = 0.04
    depth_gradient_reject: float = 0.15
    # --- Perspective scaling ---
    perspective_scale_enabled: bool = True
    perspective_scale_near: float = 1.2
    perspective_scale_far: float = 0.6
    # --- Semantic placement (ADE20K SegFormer) ---
    semantic_placement_enabled: bool = True
    segformer_model_id: str = "nvidia/segformer-b2-finetuned-ade-512-512"
    # Luminance-based placement bias (0 = ignore lighting, 1 = strong bright bias)
    lighting_placement_strength: float = 0.75
    lighting_gamma: float = 1.15
    lighting_weight_floor: float = 0.22
    placement_candidates: int = 8


@dataclass
class PipelineConfig:
    device: DeviceConfig = field(default_factory=DeviceConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    blending: BlendingConfig = field(default_factory=BlendingConfig)
    material: MaterialConfig = field(default_factory=MaterialConfig)
    placement: PlacementConfig = field(default_factory=PlacementConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    debug: bool = False
    debug_dir: str = "."
    seed: int = 42
    force_visible: bool = False
    debug_force_visible_overlays: bool = False
    runtime_profile: Literal["fast", "balanced", "max_quality"] = "balanced"
    # Debug-only override: manually specify placement bbox for first object.
    debug_manual_bbox: Optional[tuple[int, int, int, int]] = None


def apply_runtime_profile(cfg: PipelineConfig) -> None:
    """Apply consistent generation settings for fast/balanced/max_quality."""
    p = cfg.runtime_profile
    g = cfg.generation
    d = cfg.depth
    if p == "fast":
        g.num_inference_steps_gpu = 22
        g.guidance_scale = 9.5
        g.resolution = 512
        d.model_size = "small"
    elif p == "max_quality":
        g.num_inference_steps_gpu = 60
        g.guidance_scale = 12.0
        if g.resolution < 768:
            g.resolution = 768  # type: ignore[assignment]
        d.model_size = "base"
    else:  # balanced
        g.num_inference_steps_gpu = 35
        g.guidance_scale = 11.0
        d.model_size = "small"
