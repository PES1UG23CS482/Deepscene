#!/usr/bin/env python3
"""Regression benchmark runner for DeepScene quality profiles.

Runs a small set of prompts against one image and writes CSV metrics
for quick before/after comparisons.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image

from config import PipelineConfig, apply_runtime_profile
from evaluation import compute_lpips
from pipeline import ScenePipeline


def run_case(pipe: ScenePipeline, image: np.ndarray, prompt: str, seed: int) -> dict:
    t0 = time.perf_counter()
    pr = pipe.run(image, prompt, seed=seed)
    dt = time.perf_counter() - t0
    diffs = [o.generation_diff for o in pr.objects] or [0.0]
    row: dict = {
        "prompt": prompt,
        "runtime_s": round(dt, 2),
        "inserted": int(pr.any_object_inserted),
        "mean_generation_diff": round(float(np.mean(diffs)), 3),
        "max_generation_diff": round(float(np.max(diffs)), 3),
    }
    lp = compute_lpips(image, pr.image)
    row["lpips"] = round(float(lp), 4) if lp is not None else ""
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepScene quality benchmark")
    parser.add_argument("--image", default="test.png")
    parser.add_argument("--profile", default="balanced", choices=["fast", "balanced", "max_quality"])
    parser.add_argument("--output-csv", default="benchmark_results.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--prompts",
        nargs="*",
        default=[
            "a wooden chair",
            "a small wooden table",
            "a floor lamp",
            "a potted plant",
        ],
    )
    args = parser.parse_args()

    img = np.array(Image.open(args.image).convert("RGB"), dtype=np.uint8)
    cfg = PipelineConfig(runtime_profile=args.profile)
    if args.device:
        cfg.device.device = args.device
    apply_runtime_profile(cfg)
    pipe = ScenePipeline(cfg)

    rows = []
    for i, p in enumerate(args.prompts):
        rows.append(run_case(pipe, img, p, args.seed + i))

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote benchmark: {out}")


if __name__ == "__main__":
    main()

