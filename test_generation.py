"""DeepScene integration test.

Usage:
    python test_generation.py                                          # interactive
    python test_generation.py --prompt "a chair"                       # single object
    python test_generation.py --prompt "a chair, a lamp" --res 768     # multi + hi-res
    python test_generation.py --image scene.png --prompt "a table" --debug
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from config import PipelineConfig, GenerationConfig, apply_runtime_profile
from pipeline import ScenePipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepScene test harness")
    parser.add_argument("--image", default="test.png", help="Input image path (fallback: audit_test_scene.png)")
    parser.add_argument("--prompt", default=None, help="Object prompt (comma-separated)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true", help="Save debug images")
    parser.add_argument("--output", default="generated.png", help="Output path")
    parser.add_argument("--res", type=int, default=512, choices=[512, 768, 1024],
                        help="Generation resolution")
    parser.add_argument("--profile", default="balanced", choices=["fast", "balanced", "max_quality"])
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    img_path = args.image
    if cv2.imread(img_path) is None and Path("audit_test_scene.png").exists():
        img_path = "audit_test_scene.png"
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"Error: cannot load image at '{args.image}' (and no audit_test_scene.png fallback)")
        sys.exit(1)
    if img_path != args.image:
        print(f"Using fallback image: {img_path}")
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    print(f"Loaded image: {img_path} ({img.shape[1]}x{img.shape[0]})")

    prompt = args.prompt
    if prompt is None:
        prompt = input("Enter object(s) to insert (comma-separated): ").strip()
    if not prompt:
        prompt = "a wooden chair"

    gen_cfg = GenerationConfig(resolution=args.res)
    cfg = PipelineConfig(debug=args.debug, generation=gen_cfg, runtime_profile=args.profile)
    apply_runtime_profile(cfg)
    pipe = ScenePipeline(cfg)

    t0 = time.perf_counter()
    result = pipe.run(img, prompt, seed=args.seed)
    elapsed = time.perf_counter() - t0

    print(f"Pipeline completed in {elapsed:.1f}s")
    print(f"Objects inserted: {result.any_object_inserted}")
    for obj in result.objects:
        print(f"  {obj.object_name}: diff={obj.generation_diff:.1f} ok={obj.generation_ok}")

    cv2.imwrite(args.output, cv2.cvtColor(result.image, cv2.COLOR_RGB2BGR))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
