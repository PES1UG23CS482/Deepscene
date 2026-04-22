"""Minimal diagnostic: prove the diffusion model actually modifies images.

Bypasses the full pipeline. Loads ONE processed image, builds a large mask,
calls generate_raw() with extreme parameters, and saves raw output.

Usage:
    python test_generation_raw.py
    python test_generation_raw.py --source coco --idx 100 --device cuda
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from config import PipelineConfig, GenerationConfig, BlendingConfig
from dataset_loader import DatasetLoader
from generation import ControlNetGenerator
from depth import DepthEstimator

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("viz_output/raw_gen_test")

FORCE_PROMPT = "a giant bright red cube covering the entire scene"


def run_test(
    processed_dir: str = "datasets/processed",
    source: str = "ade20k",
    idx: int = 0,
    size: int = 512,
    seed: int = 42,
    device: str | None = None,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load one image ---
    loader = DatasetLoader(processed_dir=processed_dir, sources=[source])
    if len(loader) == 0:
        logger.error("No %s samples in %s", source, processed_dir)
        return
    idx = min(idx, len(loader) - 1)
    sample = loader.load_sample(idx)
    img = sample.image
    if img.shape[:2] != (size, size):
        img = np.array(Image.fromarray(img).resize((size, size), Image.BICUBIC), dtype=np.uint8)
    h, w = img.shape[:2]
    logger.info("Loaded %s #%d  shape=%s", source, idx, img.shape)
    Image.fromarray(img).save(OUTPUT_DIR / "debug_input.png")

    # --- Build a large centered mask (25% of image) ---
    mask = np.zeros((h, w), dtype=np.uint8)
    y0, y1 = h // 4, 3 * h // 4
    x0, x1 = w // 4, 3 * w // 4
    mask[y0:y1, x0:x1] = 1
    mask_px = int(mask.sum())
    logger.info("Mask: %dx%d rect  %d px  %.1f%% of image", x1 - x0, y1 - y0, mask_px, mask_px / (h * w) * 100)
    Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(OUTPUT_DIR / "debug_mask.png")

    # --- Depth estimation (needed by ControlNet, but we set cn_scale=0) ---
    pcfg = PipelineConfig()
    if device:
        pcfg.device.device = device
    dev = pcfg.device.resolve()
    logger.info("Estimating depth on %s", dev)
    depth_est = DepthEstimator(pcfg.depth, device=dev)
    depth_map = depth_est.estimate(img)
    if depth_map.shape != (h, w):
        depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)

    # --- Init generator ---
    logger.info("Loading generator on %s", dev)
    gen = ControlNetGenerator(pcfg.generation, pcfg.blending, material_config=pcfg.material, device=dev)

    # --- Call generate_raw with extreme params ---
    logger.info("=" * 60)
    logger.info("CALLING generate_raw")
    logger.info("  prompt   = %r", FORCE_PROMPT)
    logger.info("  strength = 1.0")
    logger.info("  guidance = 9.0")
    logger.info("  cn_scale = 0.0")
    logger.info("  neg      = ''")
    logger.info("=" * 60)

    t0 = time.perf_counter()
    raw_out = gen.generate_raw(
        img,
        depth_map,
        mask,
        FORCE_PROMPT,
        seed=seed,
        guidance_scale=9.0,
        strength=1.0,
        controlnet_conditioning_scale=0.0,
        negative_prompt="",
        debug_dir=str(OUTPUT_DIR),
    )
    elapsed = time.perf_counter() - t0
    logger.info("generate_raw completed in %.1fs", elapsed)

    # --- Save raw output (no blending, no compositing) ---
    Image.fromarray(raw_out).save(OUTPUT_DIR / "raw_generation.png")

    # --- Compute diffs ---
    m = mask > 0
    masked_diff = float(np.mean(np.abs(raw_out[m].astype(np.float32) - img[m].astype(np.float32))))
    full_diff = float(np.mean(np.abs(raw_out.astype(np.float32) - img.astype(np.float32))))
    outside_diff = 0.0
    if np.any(~m):
        outside_diff = float(np.mean(np.abs(raw_out[~m].astype(np.float32) - img[~m].astype(np.float32))))

    # --- Side-by-side ---
    side = np.zeros((h, w * 2, 3), dtype=np.uint8)
    side[:, :w] = img
    side[:, w:] = raw_out
    bgr = cv2.cvtColor(side, cv2.COLOR_RGB2BGR)
    cv2.putText(bgr, "INPUT", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(bgr, "RAW OUTPUT", (w + 8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(str(OUTPUT_DIR / "side_by_side.png"), bgr)

    # --- Diff heatmap ---
    diff_map = np.mean(np.abs(raw_out.astype(np.float32) - img.astype(np.float32)), axis=2)
    diff_u8 = np.clip(diff_map * 2, 0, 255).astype(np.uint8)
    diff_color = cv2.applyColorMap(diff_u8, cv2.COLORMAP_JET)
    cv2.imwrite(str(OUTPUT_DIR / "diff_heatmap.png"), diff_color)

    # --- Report ---
    print("\n" + "=" * 60)
    print("RAW GENERATION TEST RESULT")
    print("=" * 60)
    print(f"  Source:       {source} #{idx}")
    print(f"  Prompt:       {FORCE_PROMPT!r}")
    print(f"  Mask:         {x1 - x0}x{y1 - y0}  ({mask_px / (h * w) * 100:.0f}% of image)")
    print(f"  Runtime:      {elapsed:.1f}s")
    print(f"  Masked diff:  {masked_diff:.2f}")
    print(f"  Full diff:    {full_diff:.2f}")
    print(f"  Outside diff: {outside_diff:.2f}")
    print(f"  Output dir:   {OUTPUT_DIR.resolve()}")

    if masked_diff >= 20.0:
        print("\n  RESULT: PASS — diffusion model IS modifying the image")
    elif masked_diff >= 5.0:
        print("\n  RESULT: WEAK PASS — some modification detected, but less than expected")
    else:
        print("\n  RESULT: FAIL — diffusion model is NOT modifying the image")
        print("  CRITICAL: Diffusion model is not modifying the image")

    print("=" * 60 + "\n")
    print(f"Files saved:")
    for f in sorted(OUTPUT_DIR.glob("*")):
        print(f"  {f.name}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Raw generation test")
    parser.add_argument("--processed-dir", default="datasets/processed")
    parser.add_argument("--source", default="ade20k", choices=["coco", "ade20k"])
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    run_test(
        processed_dir=args.processed_dir,
        source=args.source,
        idx=args.idx,
        size=args.size,
        seed=args.seed,
        device=args.device,
    )
