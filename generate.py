#!/usr/bin/env python3
"""DeepScene — insert objects into scenes.

Usage:
    python generate.py --image photo.png --prompt "a wooden chair"
    python generate.py --image photo.png --prompt "a wooden chair" --output result.png
    python generate.py --image photo.png --prompt "a lamp, a potted plant" --debug
    python generate.py --image photo.png --prompt "a chair" --seed 123 --device cuda
    python generate.py --image photo.png --prompt "a chair" --eval eval.json
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from config import PipelineConfig, apply_runtime_profile
from evaluation import evaluate_single, _infer_object_mask
from pipeline import ScenePipeline, PipelineResult

logger = logging.getLogger("deepscene")


def generate(
    image_path: str,
    prompt: str,
    *,
    output_path: str = "output.png",
    seed: int = 42,
    device: str | None = None,
    debug: bool = False,
    debug_dir: str = "debug_output",
    profile: str = "balanced",
    eval_json: str | None = None,
) -> PipelineResult:
    """Run the full DeepScene pipeline on one image.

    Returns PipelineResult with the composite image and per-object diagnostics.
    Raises RuntimeError if no object was visibly inserted.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    cfg = PipelineConfig()
    if device:
        cfg.device.device = device
    cfg.seed = seed
    cfg.debug = debug
    cfg.runtime_profile = profile  # type: ignore[assignment]
    apply_runtime_profile(cfg)
    if debug:
        cfg.debug_dir = debug_dir

    pipe = ScenePipeline(cfg)

    t0 = time.perf_counter()
    result = pipe.run(img, prompt, seed=seed)
    elapsed = time.perf_counter() - t0

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result.image).save(str(out_path))

    logger.info("Done in %.1fs → %s", elapsed, out_path)
    for obj in result.objects:
        status = "OK" if obj.generation_ok else "WEAK"
        logger.info("  %s: diff=%.1f %s", obj.object_name, obj.generation_diff, status)

    if eval_json:
        obj_mask = _infer_object_mask(img, result.image)
        ev = evaluate_single(
            img, result.image, obj_mask,
            filename=str(image_path),
            prompt=prompt,
            include_lpips=True,
        )
        ev.save_json(eval_json)
        ev.print()

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Insert objects into a scene image",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  python generate.py --image room.png --prompt "a wooden chair"\n'
            '  python generate.py --image garden.png --prompt "a potted plant" --seed 7\n'
            '  python generate.py --image room.png --prompt "a chair, a lamp" --debug\n'
        ),
    )
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--prompt", required=True, help="Object(s) to insert (comma-separated)")
    parser.add_argument("--output", default="output.png", help="Output image path (default: output.png)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", default=None, help="Force device (cpu/cuda/mps)")
    parser.add_argument("--debug", action="store_true", help="Save intermediate debug images")
    parser.add_argument("--debug-dir", default="debug_output", help="Directory for debug images")
    parser.add_argument("--profile", default="balanced", choices=["fast", "balanced", "max_quality"])
    parser.add_argument(
        "--eval",
        dest="eval_json",
        default=None,
        metavar="PATH",
        help="Save evaluation metrics JSON (SSIM, mask diff, optional LPIPS, …)",
    )
    args = parser.parse_args()

    level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        result = generate(
            args.image,
            args.prompt,
            output_path=args.output,
            seed=args.seed,
            device=args.device,
            debug=args.debug,
            debug_dir=args.debug_dir,
            profile=args.profile,
            eval_json=args.eval_json,
        )
        print(f"\nSaved: {args.output}")
        for obj in result.objects:
            tag = "PASS" if obj.generation_ok else "FAIL"
            print(f"  [{tag}] {obj.object_name} (diff={obj.generation_diff:.1f})")
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"Generation failed: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
