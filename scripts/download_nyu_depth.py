#!/usr/bin/env python3
"""Download NYU Depth V2 from HuggingFace and save as local image pairs.

The HuggingFace repo (sayakpaul/nyu_depth_v2) stores data as WebDataset
.tar shards containing HDF5 (.h5) files, each with:
    rgb   – uint8  (3, 480, 640)  CHW
    depth – float32 (480, 640)

This script downloads each shard, extracts h5 files, and saves:
    datasets/depth/rgb/image_00000.png
    datasets/depth/depth/depth_00000.png   (uint16, 0-65535 normalized)

Usage:
    python download_nyu_depth.py
    python download_nyu_depth.py --max-samples 500
    python download_nyu_depth.py --split val
"""

from __future__ import annotations

import argparse
import io
import os
import tarfile
import time

import cv2
import h5py
import numpy as np


def _get_shard_urls(repo_id: str, split: str) -> list[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    all_files = api.list_repo_files(repo_id, repo_type="dataset")
    shards = sorted(
        f for f in all_files
        if f.endswith(".tar") and f"/{split}-" in f"/{f}"
    )
    if not shards:
        raise RuntimeError(
            f"No shards for split '{split}' in {repo_id}. "
            f"Available: {[f for f in all_files if f.endswith('.tar')]}"
        )
    return [
        f"https://huggingface.co/datasets/{repo_id}/resolve/main/{f}"
        for f in shards
    ]


def _download_shard(url: str) -> bytes:
    import requests
    from tqdm import tqdm

    resp = requests.get(url, stream=True, timeout=300)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    chunks: list[bytes] = []

    bar = tqdm(
        total=total or None, unit="B", unit_scale=True,
        desc=f"  {url.rsplit('/', 1)[-1]}", leave=False,
    )
    for chunk in resp.iter_content(chunk_size=1 << 20):
        chunks.append(chunk)
        bar.update(len(chunk))
    bar.close()

    return b"".join(chunks)


def _process_shard(
    tar_bytes: bytes,
    rgb_dir: str,
    depth_dir: str,
    start_idx: int,
    max_samples: int | None,
) -> int:
    """Extract h5 pairs from a tar shard and save as PNGs. Returns count saved."""
    from tqdm import tqdm

    buf = io.BytesIO(tar_bytes)
    saved = 0

    with tarfile.open(fileobj=buf, mode="r|") as tf:
        members = (m for m in tf if m.isfile() and m.name.endswith(".h5"))
        for member in tqdm(members, desc="  Extracting", leave=False):
            if max_samples is not None and (start_idx + saved) >= max_samples:
                break

            idx = start_idx + saved
            rgb_path = os.path.join(rgb_dir, f"image_{idx:05d}.png")
            depth_path = os.path.join(depth_dir, f"depth_{idx:05d}.png")

            if os.path.exists(rgb_path) and os.path.exists(depth_path):
                saved += 1
                continue

            f = tf.extractfile(member)
            if f is None:
                continue

            try:
                h5buf = io.BytesIO(f.read())
                with h5py.File(h5buf, "r") as h5f:
                    rgb_chw = h5f["rgb"][:]        # (3, H, W) uint8
                    depth_hw = h5f["depth"][:]      # (H, W) float32

                rgb_hwc = np.transpose(rgb_chw, (1, 2, 0))  # (H, W, 3)
                bgr = cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2BGR)
                cv2.imwrite(rgb_path, bgr)

                d_min, d_max = float(depth_hw.min()), float(depth_hw.max())
                if d_max - d_min > 1e-6:
                    depth_u16 = ((depth_hw - d_min) / (d_max - d_min) * 65535).astype(np.uint16)
                else:
                    depth_u16 = np.zeros_like(depth_hw, dtype=np.uint16)
                cv2.imwrite(depth_path, depth_u16)

                saved += 1
            except Exception as e:
                print(f"  WARNING: skipping {member.name}: {e}")

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NYU Depth V2 from HuggingFace")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit number of samples (default: all)")
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "val"],
                        help="Dataset split (default: train)")
    parser.add_argument("--base-dir", type=str, default="datasets/depth",
                        help="Output base directory")
    parser.add_argument("--repo", type=str, default="sayakpaul/nyu_depth_v2",
                        help="HuggingFace dataset repo ID")
    args = parser.parse_args()

    rgb_dir = os.path.join(args.base_dir, "rgb")
    depth_dir = os.path.join(args.base_dir, "depth")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    existing = len([f for f in os.listdir(rgb_dir) if f.endswith(".png")])
    if existing > 0 and args.max_samples and existing >= args.max_samples:
        print(f"Already have {existing} images in {rgb_dir} — skipping")
        return

    print(f"Discovering shards for split='{args.split}' in {args.repo}...")
    urls = _get_shard_urls(args.repo, args.split)
    print(f"Found {len(urls)} shard(s)\n")

    t0 = time.time()
    total_saved = existing

    for shard_idx, url in enumerate(urls):
        if args.max_samples is not None and total_saved >= args.max_samples:
            break

        shard_name = url.rsplit("/", 1)[-1]
        print(f"Shard {shard_idx + 1}/{len(urls)}: {shard_name}")

        try:
            tar_bytes = _download_shard(url)
        except Exception as e:
            print(f"  ERROR downloading: {e}")
            continue

        n = _process_shard(tar_bytes, rgb_dir, depth_dir, total_saved, args.max_samples)
        total_saved += n
        print(f"  Saved {n} from this shard ({total_saved} total)\n")
        del tar_bytes

    elapsed = time.time() - t0
    print(f"{'=' * 50}")
    print(f"Download and conversion complete")
    print(f"  Total:  {total_saved} pairs")
    print(f"  RGB:    {rgb_dir}")
    print(f"  Depth:  {depth_dir}")
    print(f"  Time:   {elapsed:.1f}s")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
