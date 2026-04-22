"""Run a pipeline evaluation experiment on processed DeepScene datasets.

Randomly samples images from COCO and ADE20K processed subsets,
runs the full ScenePipeline on each, and saves annotated outputs
with placement diagnostics.

Usage:
    python run_experiment.py
    python run_experiment.py --n-coco 10 --n-ade20k 10 --prompt "a potted plant"
    python run_experiment.py --seed 123 --size 512
    python run_experiment.py --debug-one
    python run_experiment.py --debug-one --eval viz_output/debug_one/eval.json
    python run_experiment.py --debug-one --force-visible   # sanity: max visibility
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from config import PipelineConfig, apply_runtime_profile
from dataset_loader import DatasetLoader
from dataset_preprocess import DeepSceneSample
from evaluation import evaluate_single, _infer_object_mask
from pipeline import (
    ScenePipeline,
    PipelineResult,
    ObjectPlacementInfo,
)

logger = logging.getLogger(__name__)


def _collect_samples(
    loader: DatasetLoader,
    source: str,
    n: int,
    rng: np.random.Generator,
) -> list[tuple[int, DeepSceneSample]]:
    """Randomly sample *n* items from *source*, returning (global_idx, sample) pairs."""
    indices = [
        i for i, p in enumerate(loader._paths)
        if p.parent.name == source
    ]
    if not indices:
        logger.warning("No %s samples found in loader", source)
        return []

    n = min(n, len(indices))
    chosen = rng.choice(indices, size=n, replace=False)
    chosen.sort()

    samples: list[tuple[int, DeepSceneSample]] = []
    for idx in chosen:
        try:
            s = loader.load_sample(int(idx))
            samples.append((int(idx), s))
        except Exception as e:
            logger.warning("Failed to load %s idx %d: %s", source, idx, e)
    return samples



def _annotate_output(
    result: np.ndarray,
    source: str,
    idx: int,
    pr: PipelineResult,
    runtime_s: float,
) -> np.ndarray:
    """Render diagnostic text in a padded strip (avoid covering content)."""
    out = result.copy()
    h, w = out.shape[:2]
    lines: list[str] = [f"{source} #{idx}", f"runtime={runtime_s:.1f}s"]
    for obj in pr.objects:
        lines.append(
            f"{obj.object_name}: depth={obj.depth_at_placement:.3f} "
            f"scale={obj.scale_factor:.2f} diff={obj.generation_diff:.1f} "
            f"{'OK' if obj.generation_ok else 'FAIL'}"
            f"{'  [FALLBACK]' if obj.used_fallback_mask else ''}"
        )

    # Draw into a dedicated padding strip so we never cover the inserted object.
    line_h = 20
    pad_h = max(40, 12 + line_h * len(lines))

    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR) if out.shape[2] == 3 else out
    canvas = np.zeros((h + pad_h, w, 3), dtype=np.uint8)
    canvas[:h, :, :] = bgr
    canvas[h:, :, :] = (18, 18, 18)

    y0 = h + 24
    for i, txt in enumerate(lines):
        y = y0 + i * line_h
        cv2.putText(canvas, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3)
        cv2.putText(canvas, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def run_experiment(
    *,
    processed_dir: str = "datasets/processed",
    output_dir: str = "viz_output",
    n_coco: int = 20,
    n_ade20k: int = 20,
    prompt: str = "a wooden chair",
    size: int = 512,
    seed: int = 42,
    device: Optional[str] = None,
    force_visible: bool = False,
    profile: str = "balanced",
) -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    logger.info("Loading processed datasets from %s", processed_dir)
    loader = DatasetLoader(processed_dir=processed_dir, sources=["coco", "ade20k"])
    summary = loader.summary()
    logger.info("Available: %s", summary)

    coco_samples = _collect_samples(loader, "coco", n_coco, rng)
    ade20k_samples = _collect_samples(loader, "ade20k", n_ade20k, rng)
    logger.info("Sampled %d COCO + %d ADE20K images", len(coco_samples), len(ade20k_samples))

    pcfg = PipelineConfig()
    if device:
        pcfg.device.device = device
    pcfg.runtime_profile = profile  # type: ignore[assignment]
    apply_runtime_profile(pcfg)
    pcfg.generation.resolution = size  # type: ignore[assignment]
    pcfg.seed = seed
    pcfg.force_visible = force_visible
    if force_visible:
        logger.info("FORCE-VISIBLE mode enabled for experiment run")

    logger.info("Initializing pipeline (device=%s)...", pcfg.device.resolve())
    pipe = ScenePipeline(pcfg)

    all_tasks: list[tuple[str, int, DeepSceneSample]] = []
    for idx, s in coco_samples:
        all_tasks.append(("coco", idx, s))
    for idx, s in ade20k_samples:
        all_tasks.append(("ade20k", idx, s))

    total = len(all_tasks)
    results_log: list[dict] = []

    for seq, (source, loader_idx, sample) in enumerate(all_tasks):
        tag = f"[{seq + 1}/{total}] {source} #{loader_idx}"
        logger.info("%s — running pipeline with prompt: '%s'", tag, prompt)

        img = sample.image
        if img.shape[:2] != (size, size):
            img = np.array(
                Image.fromarray(img).resize((size, size), Image.BICUBIC),
                dtype=np.uint8,
            )

        t0 = time.perf_counter()
        try:
            pr = pipe.run(img, prompt, seed=seed + seq)
        except Exception as e:
            logger.error("%s — pipeline failed: %s", tag, e)
            results_log.append({
                "seq": seq, "source": source, "loader_idx": loader_idx,
                "error": str(e),
            })
            continue
        elapsed = time.perf_counter() - t0

        annotated = _annotate_output(pr.image, source, loader_idx, pr, elapsed)

        fname = out_path / f"exp_{seq:05d}.png"
        Image.fromarray(annotated).save(str(fname))

        obj0 = pr.objects[0] if pr.objects else ObjectPlacementInfo()
        entry = {
            "seq": seq,
            "source": source,
            "loader_idx": loader_idx,
            "depth_at_placement": obj0.depth_at_placement,
            "scale_factor": obj0.scale_factor,
            "generation_diff": obj0.generation_diff,
            "generation_ok": obj0.generation_ok,
            "used_fallback": obj0.used_fallback_mask,
            "any_inserted": pr.any_object_inserted,
            "runtime_s": round(elapsed, 2),
            "output": str(fname),
        }
        results_log.append(entry)

        status = "OK" if pr.any_object_inserted else "SILENT_FAIL"
        logger.info(
            "%s — %s in %.1fs | depth=%.3f scale=%.2f diff=%.1f → %s",
            tag, status, elapsed,
            obj0.depth_at_placement, obj0.scale_factor,
            obj0.generation_diff, fname.name,
        )

    # ---- summary ----
    ran = [r for r in results_log if "error" not in r]
    crashed = [r for r in results_log if "error" in r]
    inserted = [r for r in ran if r.get("any_inserted")]
    silent_fails = [r for r in ran if not r.get("any_inserted")]
    fallbacks = [r for r in ran if r.get("used_fallback")]
    runtimes = [r["runtime_s"] for r in ran]

    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"  Prompt:            {prompt!r}")
    print(f"  Total tasks:       {total}")
    print(f"  Objects inserted:  {len(inserted)}")
    print(f"  Silent failures:   {len(silent_fails)}")
    print(f"  Crashed:           {len(crashed)}")
    print(f"  Fallback masks:    {len(fallbacks)}")
    if runtimes:
        print(f"  Runtime:           mean={np.mean(runtimes):.1f}s  "
              f"min={min(runtimes):.1f}s  max={max(runtimes):.1f}s")
    print(f"  Outputs:           {out_path.resolve()}")

    depths = [r["depth_at_placement"] for r in ran]
    diffs = [r["generation_diff"] for r in ran]
    if depths:
        print(f"  Depth range:       [{min(depths):.3f}, {max(depths):.3f}]  mean={np.mean(depths):.3f}")
    if diffs:
        print(f"  Gen diff range:    [{min(diffs):.1f}, {max(diffs):.1f}]  mean={np.mean(diffs):.1f}")

    if silent_fails:
        print("\n  SILENT FAILURES (no visible object):")
        for r in silent_fails:
            print(f"    {r['source']} #{r['loader_idx']}: diff={r['generation_diff']:.1f}")
    if crashed:
        print("\n  CRASHES:")
        for r in crashed:
            print(f"    {r['source']} #{r['loader_idx']}: {r['error']}")
    print("=" * 60 + "\n")

    csv_path = out_path / "experiment_log.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        if ran:
            cols = list(ran[0].keys())
            f.write(",".join(cols) + "\n")
            for row in ran:
                f.write(",".join(str(row.get(c, "")) for c in cols) + "\n")
    logger.info("CSV log written to %s", csv_path)


def debug_one(
    *,
    processed_dir: str = "datasets/processed",
    output_dir: str = "viz_output/debug_one",
    prompt: str = "a wooden chair",
    size: int = 512,
    seed: int = 42,
    device: Optional[str] = None,
    sample_idx: int = 0,
    source: str = "ade20k",
    force_visible: bool = False,
    input_image: Optional[str] = None,
    manual_bbox: Optional[tuple[int, int, int, int]] = None,
    profile: str = "balanced",
    debug_overlays: bool = False,
    eval_json: Optional[str] = None,
) -> None:
    """STEP 5 — Single-image validation with full debug artifacts."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if input_image:
        src_label = f"file:{Path(input_image).name}"
        img = np.array(Image.open(input_image).convert("RGB"), dtype=np.uint8)
    else:
        loader = DatasetLoader(processed_dir=processed_dir, sources=[source])
        if len(loader) == 0:
            logger.error("No %s samples in %s", source, processed_dir)
            return
        sample_idx = min(sample_idx, len(loader) - 1)
        sample = loader.load_sample(sample_idx)
        img = sample.image
        src_label = f"{source} #{sample_idx}"
    if img.shape[:2] != (size, size):
        img = np.array(
            Image.fromarray(img).resize((size, size), Image.BICUBIC),
            dtype=np.uint8,
        )

    pcfg = PipelineConfig()
    if device:
        pcfg.device.device = device
    pcfg.runtime_profile = profile  # type: ignore[assignment]
    apply_runtime_profile(pcfg)
    pcfg.generation.resolution = size  # type: ignore[assignment]
    pcfg.seed = seed
    pcfg.debug = True
    pcfg.debug_dir = str(out_path.resolve())
    pcfg.force_visible = force_visible
    pcfg.debug_manual_bbox = manual_bbox
    pcfg.debug_force_visible_overlays = debug_overlays
    if force_visible:
        logger.info("FORCE-VISIBLE mode: doubled mask, ControlNet disabled, extreme prompt")
        # Use stronger plain inpainting backend for force-visible sanity checks.
        if not pcfg.generation.plain_inpaint_model_id:
            pcfg.generation.plain_inpaint_model_id = "OzzyGT/RealVisXL_V4.0_inpainting"

    logger.info("=== DEBUG ONE: %s  prompt=%r ===", src_label, prompt)
    pipe = ScenePipeline(pcfg)

    t0 = time.perf_counter()
    try:
        pr = pipe.run(img, prompt, seed=seed)
    except RuntimeError as e:
        elapsed = time.perf_counter() - t0
        Image.fromarray(img).save(str(out_path / "original.png"))
        print("\n" + "=" * 60)
        print("DEBUG ONE RESULT — GENERATION FAILED")
        print("=" * 60)
        print(f"  Source:        {src_label}")
        print(f"  Prompt:        {prompt!r}")
        print(f"  Runtime:       {elapsed:.1f}s")
        print(f"  Error:         {e}")
        print(f"  Debug dir:     {out_path.resolve()}")
        print("=" * 60 + "\n")
        logger.error("FAIL: %s", e)
        return
    elapsed = time.perf_counter() - t0

    # Save original
    Image.fromarray(img).save(str(out_path / "original.png"))

    # Save final
    Image.fromarray(pr.image).save(str(out_path / "final_output.png"))

    # Side-by-side comparison
    h, w = img.shape[:2]
    side = np.zeros((h, w * 2, 3), dtype=np.uint8)
    side[:, :w] = img
    side[:, w:] = pr.image
    bgr = cv2.cvtColor(side, cv2.COLOR_RGB2BGR)
    cv2.putText(bgr, "ORIGINAL", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(bgr, "GENERATED", (w + 8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(str(out_path / "side_by_side.png"), bgr)

    # Full-image diff
    diff = np.mean(np.abs(pr.image.astype(np.float32) - img.astype(np.float32)), axis=2)
    full_diff = float(diff.mean())

    print("\n" + "=" * 60)
    print("DEBUG ONE RESULT")
    print("=" * 60)
    print(f"  Source:        {src_label}")
    print(f"  Prompt:        {prompt!r}")
    print(f"  Runtime:       {elapsed:.1f}s")
    print(f"  Full diff:     {full_diff:.2f}")
    print(f"  Inserted:      {pr.any_object_inserted}")
    for obj in pr.objects:
        print(f"  Object '{obj.object_name}':")
        print(f"    bbox:      {obj.bbox}  ({obj.bbox_w}x{obj.bbox_h})")
        print(f"    depth:     {obj.depth_at_placement:.3f}")
        print(f"    scale:     {obj.scale_factor:.2f}")
        print(f"    mask_px:   {obj.mask_pixels}  ({obj.mask_pct:.2f}%)")
        print(f"    gen_diff:  {obj.generation_diff:.2f}")
        print(f"    gen_ok:    {obj.generation_ok}")
        print(f"    fallback:  {obj.used_fallback_mask}")
        if obj.warning:
            print(f"    WARNING:   {obj.warning}")
    print(f"  Force-visible: {force_visible}")
    print(f"  Debug dir:     {out_path.resolve()}")
    print("=" * 60 + "\n")

    if eval_json:
        obj_mask = _infer_object_mask(img, pr.image)
        ev = evaluate_single(
            img, pr.image, obj_mask,
            filename=src_label,
            prompt=prompt,
            include_lpips=True,
        )
        ev.save_json(eval_json)
        ev.print()
        logger.info("Evaluation JSON: %s", Path(eval_json).resolve())

    # Hard visibility assertion: if the object is not instantly recognizable, it's a failure.
    if not pr.any_object_inserted:
        logger.error("FAIL: No object visually dominant in output!")
    for obj in pr.objects:
        if obj.generation_ok and obj.generation_diff >= 12.0:
            logger.info(
                "PASS: '%s' clearly visible (masked diff=%.1f, mask=%.1f%% of image)",
                obj.object_name, obj.generation_diff, obj.mask_pct,
            )
        elif obj.warning == "no_valid_region":
            logger.error("FAIL: No valid placement region for '%s'", obj.object_name)
        else:
            logger.error(
                "FAIL: '%s' not visually dominant (masked diff=%.1f < 12.0). "
                "Object is NOT instantly recognizable.",
                obj.object_name, obj.generation_diff,
            )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="DeepScene pipeline experiment")
    parser.add_argument("--processed-dir", default="datasets/processed")
    parser.add_argument("--output-dir", default="viz_output")
    parser.add_argument("--n-coco", type=int, default=20)
    parser.add_argument("--n-ade20k", type=int, default=20)
    parser.add_argument("--prompt", default="a wooden chair")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Force device (cpu/cuda/mps)")
    parser.add_argument("--profile", default="balanced", choices=["fast", "balanced", "max_quality"])
    parser.add_argument(
        "--debug-one", action="store_true",
        help="Run pipeline on a single image with full debug output",
    )
    parser.add_argument("--debug-source", default="ade20k", choices=["coco", "ade20k"])
    parser.add_argument("--debug-idx", type=int, default=0)
    parser.add_argument(
        "--input-image",
        default=None,
        help="Path to an input image file to use with --debug-one instead of a dataset sample",
    )
    parser.add_argument(
        "--manual-bbox",
        default=None,
        help="Debug-only bbox override for first object: 'x0,y0,x1,y1' (pixels, in resized image coords)",
    )
    parser.add_argument(
        "--force-visible", action="store_true",
        help="Sanity mode: doubles mask, disables ControlNet, uses extreme prompt "
             "to confirm object insertion capability",
    )
    parser.add_argument("--debug-overlays", action="store_true", help="Enable deterministic debug overlays in force-visible mode")
    parser.add_argument(
        "--eval",
        dest="eval_json",
        default=None,
        metavar="PATH",
        help="With --debug-one: save evaluation metrics JSON next to debug outputs",
    )
    args = parser.parse_args()

    if args.debug_one:
        manual_bbox = None
        if args.manual_bbox:
            try:
                parts = [int(p.strip()) for p in str(args.manual_bbox).split(",")]
                if len(parts) != 4:
                    raise ValueError("expected 4 comma-separated ints")
                manual_bbox = (parts[0], parts[1], parts[2], parts[3])
            except Exception as e:
                raise SystemExit(f"Invalid --manual-bbox {args.manual_bbox!r}: {e}")
        debug_one(
            processed_dir=args.processed_dir,
            output_dir=str(Path(args.output_dir) / "debug_one"),
            prompt=args.prompt,
            size=args.size,
            seed=args.seed,
            device=args.device,
            sample_idx=args.debug_idx,
            source=args.debug_source,
            force_visible=args.force_visible,
            input_image=args.input_image,
            manual_bbox=manual_bbox,
            profile=args.profile,
            debug_overlays=args.debug_overlays,
            eval_json=args.eval_json,
        )
    else:
        run_experiment(
            processed_dir=args.processed_dir,
            output_dir=args.output_dir,
            n_coco=args.n_coco,
            n_ade20k=args.n_ade20k,
            prompt=args.prompt,
            size=args.size,
            seed=args.seed,
            device=args.device,
            force_visible=args.force_visible,
            profile=args.profile,
        )
