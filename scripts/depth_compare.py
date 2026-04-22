#!/usr/bin/env python3
"""Compare predicted depth (Depth Anything) vs NYU Depth V2 ground truth.

For each sample:
  1. Load RGB from datasets/depth/rgb
  2. Load ground-truth depth from datasets/depth/depth
  3. Run the project's DepthEstimator
  4. Compute MSE, MAE, and correlation between predicted and GT
  5. Save side-by-side visualization + difference map

Usage:
    python depth_compare.py
    python depth_compare.py --indices 0 10 50 99 200
    python depth_compare.py --count 10 --start 20 --save-dir depth_eval
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import matplotlib.pyplot as plt
import numpy as np

from config import DepthConfig


def _load_rgb(rgb_dir: str, idx: int) -> np.ndarray | None:
    path = os.path.join(rgb_dir, f"image_{idx:05d}.png")
    if not os.path.exists(path):
        return None
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_gt_depth(depth_dir: str, idx: int) -> np.ndarray | None:
    path = os.path.join(depth_dir, f"depth_{idx:05d}.png")
    if not os.path.exists(path):
        return None
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    d_min, d_max = raw.min(), raw.max()
    if d_max - d_min > 1e-6:
        return (raw - d_min) / (d_max - d_min)
    return np.zeros_like(raw)


def _metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    mse = float(np.mean((pred - gt) ** 2))
    mae = float(np.mean(np.abs(pred - gt)))

    p_flat, g_flat = pred.ravel(), gt.ravel()
    if p_flat.std() > 1e-8 and g_flat.std() > 1e-8:
        corr = float(np.corrcoef(p_flat, g_flat)[0, 1])
    else:
        corr = 0.0

    # Threshold accuracy: % of pixels where max(pred/gt, gt/pred) < threshold
    eps = 1e-6
    ratio = np.maximum(pred / (gt + eps), gt / (pred + eps))
    delta1 = float(np.mean(ratio < 1.25))
    delta2 = float(np.mean(ratio < 1.25 ** 2))

    return {
        "mse": mse,
        "mae": mae,
        "correlation": corr,
        "delta_1.25": delta1,
        "delta_1.25^2": delta2,
    }


def _save_comparison(
    rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    metrics: dict[str, float],
    idx: int,
    save_dir: str,
):
    diff = np.abs(pred - gt)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("RGB Input", fontsize=12)
    axes[0, 0].axis("off")

    im_gt = axes[0, 1].imshow(gt, cmap="plasma", vmin=0, vmax=1)
    axes[0, 1].set_title("Ground Truth Depth", fontsize=12)
    axes[0, 1].axis("off")
    fig.colorbar(im_gt, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im_pred = axes[1, 0].imshow(pred, cmap="plasma", vmin=0, vmax=1)
    axes[1, 0].set_title("Predicted Depth (Depth Anything)", fontsize=12)
    axes[1, 0].axis("off")
    fig.colorbar(im_pred, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im_diff = axes[1, 1].imshow(diff, cmap="hot", vmin=0, vmax=0.5)
    axes[1, 1].set_title("Absolute Difference", fontsize=12)
    axes[1, 1].axis("off")
    fig.colorbar(im_diff, ax=axes[1, 1], fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Sample {idx:05d}  |  "
        f"MSE={metrics['mse']:.4f}  MAE={metrics['mae']:.4f}  "
        f"Corr={metrics['correlation']:.3f}  "
        f"d<1.25={metrics['delta_1.25']:.1%}",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(save_dir, f"compare_{idx:05d}.png"),
        dpi=120, bbox_inches="tight",
    )
    plt.close(fig)

    # Save individual images
    plt.imsave(os.path.join(save_dir, f"gt_{idx:05d}.png"), gt, cmap="plasma", vmin=0, vmax=1)
    plt.imsave(os.path.join(save_dir, f"pred_{idx:05d}.png"), pred, cmap="plasma", vmin=0, vmax=1)
    plt.imsave(os.path.join(save_dir, f"diff_{idx:05d}.png"), diff, cmap="hot", vmin=0, vmax=0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare predicted depth vs NYU GT")
    parser.add_argument("--rgb-dir", default="datasets/depth/rgb")
    parser.add_argument("--depth-dir", default="datasets/depth/depth")
    parser.add_argument("--save-dir", default="depth_eval")
    parser.add_argument("--indices", type=int, nargs="+", default=None,
                        help="Specific sample indices to evaluate")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--model-size", default="small",
                        choices=["small", "base", "large"])
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    indices = args.indices if args.indices else list(range(args.start, args.start + args.count))

    print(f"Loading Depth Anything ({args.model_size})...")
    cfg = DepthConfig(model_size=args.model_size)

    from config import _auto_device
    device = _auto_device()
    print(f"Device: {device}")

    from depth import DepthEstimator
    estimator = DepthEstimator(cfg, device=device)
    print("Model loaded.\n")

    all_metrics: list[dict[str, float]] = []

    for i, idx in enumerate(indices):
        rgb = _load_rgb(args.rgb_dir, idx)
        gt = _load_gt_depth(args.depth_dir, idx)
        if rgb is None or gt is None:
            print(f"[{idx:05d}] missing files -- skipped")
            continue

        t0 = time.time()
        pred = estimator.estimate(rgb)
        elapsed = time.time() - t0

        # Both are [0,1] but may have inverted polarity.
        # Depth Anything outputs disparity (close=high), NYU has depth (far=high).
        # Pick whichever orientation gives higher correlation.
        corr_normal = float(np.corrcoef(pred.ravel(), gt.ravel())[0, 1])
        corr_flipped = float(np.corrcoef((1.0 - pred).ravel(), gt.ravel())[0, 1])
        if corr_flipped > corr_normal:
            pred = 1.0 - pred
            flipped = True
        else:
            flipped = False

        m = _metrics(pred, gt)
        all_metrics.append(m)

        _save_comparison(rgb, gt, pred, m, idx, args.save_dir)

        flip_tag = " [flipped]" if flipped else ""
        print(
            f"[{idx:05d}]  MSE={m['mse']:.4f}  MAE={m['mae']:.4f}  "
            f"Corr={m['correlation']:.3f}  d<1.25={m['delta_1.25']:.1%}  "
            f"({elapsed:.2f}s){flip_tag}"
        )

    if all_metrics:
        print(f"\n{'=' * 60}")
        print(f"Summary over {len(all_metrics)} samples:")
        for key in all_metrics[0]:
            vals = [m[key] for m in all_metrics]
            print(f"  {key:>14s}:  mean={np.mean(vals):.4f}  std={np.std(vals):.4f}")
        print(f"{'=' * 60}")
        print(f"Results saved to: {args.save_dir}/")


if __name__ == "__main__":
    main()
