#!/usr/bin/env python3
"""Visualize RGB + depth pairs side-by-side to verify alignment.

Usage:
    python depth_visualizer.py
    python depth_visualizer.py --start 10 --count 8
    python depth_visualizer.py --save-dir viz_output
"""

from __future__ import annotations

import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_pair(rgb_dir: str, depth_dir: str, idx: int):
    rgb_path = os.path.join(rgb_dir, f"image_{idx:05d}.png")
    depth_path = os.path.join(depth_dir, f"depth_{idx:05d}.png")

    if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
        return None, None

    bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    depth = depth_raw.astype(np.float32)
    d_min, d_max = depth.min(), depth.max()
    if d_max - d_min > 1e-6:
        depth = (depth - d_min) / (d_max - d_min)
    else:
        depth = np.zeros_like(depth)

    return rgb, depth


def visualize(
    rgb_dir: str,
    depth_dir: str,
    start: int,
    count: int,
    save_dir: str | None,
):
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for i in range(start, start + count):
        rgb, depth = load_pair(rgb_dir, depth_dir, i)
        if rgb is None:
            print(f"[{i:05d}] missing — skipped")
            continue

        fig, (ax_rgb, ax_depth) = plt.subplots(1, 2, figsize=(12, 5))

        ax_rgb.imshow(rgb)
        ax_rgb.set_title(f"RGB  (image_{i:05d})")
        ax_rgb.axis("off")

        im = ax_depth.imshow(depth, cmap="plasma", vmin=0, vmax=1)
        ax_depth.set_title(f"Depth  (depth_{i:05d})")
        ax_depth.axis("off")
        fig.colorbar(im, ax=ax_depth, fraction=0.046, pad=0.04)

        fig.suptitle(
            f"Sample {i:05d}  |  shape {rgb.shape[:2]}  |  "
            f"depth range [{depth.min():.2f}, {depth.max():.2f}]",
            fontsize=11,
        )
        fig.tight_layout()

        if save_dir:
            out_path = os.path.join(save_dir, f"pair_{i:05d}.png")
            fig.savefig(out_path, dpi=120, bbox_inches="tight")
            print(f"[{i:05d}] saved -> {out_path}")
            plt.close(fig)
        else:
            plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize NYU Depth V2 pairs")
    parser.add_argument("--rgb-dir", default="datasets/depth/rgb")
    parser.add_argument("--depth-dir", default="datasets/depth/depth")
    parser.add_argument("--start", type=int, default=0,
                        help="First sample index")
    parser.add_argument("--count", type=int, default=5,
                        help="Number of samples to show")
    parser.add_argument("--save-dir", default=None,
                        help="Save figures to this directory instead of showing")
    args = parser.parse_args()

    visualize(args.rgb_dir, args.depth_dir, args.start, args.count, args.save_dir)


if __name__ == "__main__":
    main()
