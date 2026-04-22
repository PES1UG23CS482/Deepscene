#!/usr/bin/env python3
"""Download and set up datasets for the DeepScene pipeline.

Creates the folder structure expected by DatasetConfig, downloads COCO
val2017, ADE20K, and (optionally) a depth dataset, extracts everything,
and cleans up zip files.

Usage:
    python download_datasets.py                     # download all
    python download_datasets.py --datasets coco     # COCO only
    python download_datasets.py --keep-zips         # don't delete zips
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── URLs ──────────────────────────────────────────────────────────────────

COCO_URLS = {
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}

ADE20K_URL = "http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"

# ── Paths (match DatasetConfig defaults) ──────────────────────────────────

BASE_DIR = Path("datasets")

DIRS = {
    "coco_images": BASE_DIR / "coco" / "val2017",
    "coco_annotations": BASE_DIR / "coco" / "annotations",
    "ade20k_images": BASE_DIR / "ade20k" / "images",
    "ade20k_annotations": BASE_DIR / "ade20k" / "annotations",
    "depth_rgb": BASE_DIR / "depth" / "rgb",
    "depth_depth": BASE_DIR / "depth" / "depth",
    "processed": BASE_DIR / "processed",
}

MAX_RETRIES = 3
CHUNK_SIZE = 1 << 20  # 1 MiB


# ── Download helper ───────────────────────────────────────────────────────

def _download(url: str, dest: Path, retries: int = MAX_RETRIES) -> Path:
    """Stream-download a file with tqdm progress and retry on failure."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        logger.info("  Already exists: %s — skipping download", dest.name)
        return dest

    for attempt in range(1, retries + 1):
        try:
            logger.info("  Downloading %s (attempt %d/%d)", dest.name, attempt, retries)
            resp = requests.get(url, stream=True, timeout=60)
            resp.raise_for_status()

            total = int(resp.headers.get("content-length", 0))

            try:
                from tqdm import tqdm
                bar = tqdm(
                    total=total or None,
                    unit="B",
                    unit_scale=True,
                    desc=f"  {dest.name}",
                    leave=True,
                )
            except ImportError:
                bar = None

            tmp = dest.with_suffix(dest.suffix + ".part")
            written = 0
            with open(str(tmp), "wb") as f:
                for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                    f.write(chunk)
                    written += len(chunk)
                    if bar:
                        bar.update(len(chunk))

            if bar:
                bar.close()

            tmp.rename(dest)
            logger.info("  Saved: %s (%.1f MB)", dest.name, written / 1e6)
            return dest

        except Exception as e:
            logger.warning("  Download failed: %s", e)
            # Clean up partial file
            for p in [dest, dest.with_suffix(dest.suffix + ".part")]:
                if p.exists():
                    p.unlink()
            if attempt < retries:
                wait = 2 ** attempt
                logger.info("  Retrying in %ds...", wait)
                time.sleep(wait)
            else:
                logger.error("  Failed after %d attempts: %s", retries, url)
                raise


# ── Extraction helper ─────────────────────────────────────────────────────

def _extract_zip(zip_path: Path, dest_dir: Path, *, delete: bool = True) -> None:
    """Extract a zip file, then optionally delete the archive."""
    logger.info("  Extracting %s → %s", zip_path.name, dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(str(zip_path), "r") as zf:
        total = len(zf.namelist())
        try:
            from tqdm import tqdm
            members = tqdm(zf.namelist(), desc=f"  {zip_path.name}", unit="file")
        except ImportError:
            members = zf.namelist()

        for member in members:
            zf.extract(member, str(dest_dir))

    logger.info("  Extracted %d files", total)

    if delete:
        zip_path.unlink()
        logger.info("  Deleted %s to save space", zip_path.name)


# ── COCO ──────────────────────────────────────────────────────────────────

def download_coco(keep_zips: bool = False) -> None:
    """Download COCO val2017 images and annotations."""
    coco_dir = BASE_DIR / "coco"

    # -- Images --
    if DIRS["coco_images"].exists() and any(DIRS["coco_images"].iterdir()):
        logger.info("COCO val2017 images already present — skipping")
    else:
        logger.info("Downloading COCO val2017 images...")
        zip_path = coco_dir / "val2017.zip"
        _download(COCO_URLS["val2017"], zip_path)
        _extract_zip(zip_path, coco_dir, delete=not keep_zips)

    # -- Annotations --
    expected_json = DIRS["coco_annotations"] / "instances_val2017.json"
    if expected_json.exists():
        logger.info("COCO annotations already present — skipping")
    else:
        logger.info("Downloading COCO annotations...")
        zip_path = coco_dir / "annotations_trainval2017.zip"
        _download(COCO_URLS["annotations"], zip_path)
        _extract_zip(zip_path, coco_dir, delete=not keep_zips)

    _verify_dir(DIRS["coco_images"], "COCO images")
    _verify_dir(DIRS["coco_annotations"], "COCO annotations")


# ── ADE20K ────────────────────────────────────────────────────────────────

def download_ade20k(keep_zips: bool = False) -> None:
    """Download ADE20K challenge data and reorganize for DatasetConfig paths."""
    ade_dir = BASE_DIR / "ade20k"

    images_ok = DIRS["ade20k_images"].exists() and any(DIRS["ade20k_images"].iterdir())
    anns_ok = DIRS["ade20k_annotations"].exists() and any(DIRS["ade20k_annotations"].iterdir())

    if images_ok and anns_ok:
        logger.info("ADE20K already present — skipping")
        return

    logger.info("Downloading ADE20K...")
    zip_path = ade_dir / "ADEChallengeData2016.zip"
    _download(ADE20K_URL, zip_path)

    # Extract to a temp location, then reorganize
    staging = ade_dir / "_staging"
    _extract_zip(zip_path, staging, delete=not keep_zips)

    # The zip contains ADEChallengeData2016/{images,annotations}/...
    challenge_root = staging / "ADEChallengeData2016"
    if not challenge_root.exists():
        # Some mirrors nest differently — find it
        candidates = list(staging.rglob("ADEChallengeData2016"))
        challenge_root = candidates[0] if candidates else staging

    _move_contents(challenge_root / "images" / "validation", DIRS["ade20k_images"])
    _move_contents(challenge_root / "annotations" / "validation", DIRS["ade20k_annotations"])

    # Scene categories file
    scene_src = challenge_root / "sceneCategories.txt"
    scene_dst = ade_dir / "sceneCategories.txt"
    if scene_src.exists() and not scene_dst.exists():
        shutil.copy2(str(scene_src), str(scene_dst))
        logger.info("  Copied sceneCategories.txt")

    # Clean up staging
    if staging.exists():
        shutil.rmtree(str(staging), ignore_errors=True)

    _verify_dir(DIRS["ade20k_images"], "ADE20K images")
    _verify_dir(DIRS["ade20k_annotations"], "ADE20K annotations")


# ── Depth (placeholder structure) ─────────────────────────────────────────

def setup_depth() -> None:
    """Create the depth dataset directory structure.

    Depth datasets vary widely (NYU Depth V2, DIODE, etc.) so we just
    create the expected folder layout and print instructions.
    """
    DIRS["depth_rgb"].mkdir(parents=True, exist_ok=True)
    DIRS["depth_depth"].mkdir(parents=True, exist_ok=True)

    readme = BASE_DIR / "depth" / "README.txt"
    if not readme.exists():
        readme.write_text(
            "DeepScene Depth Dataset\n"
            "=======================\n\n"
            "Place aligned RGB + depth pairs here:\n\n"
            "  rgb/     — RGB images (.jpg or .png)\n"
            "  depth/   — Depth maps (.png, .tiff, .npy, or .pfm)\n\n"
            "Filenames must match between directories, e.g.:\n"
            "  rgb/scene_001.jpg  <-->  depth/scene_001.png\n\n"
            "Recommended sources:\n"
            "  - NYU Depth V2  (indoor scenes)\n"
            "  - DIODE         (indoor + outdoor)\n"
            "  - KITTI Depth   (outdoor / driving)\n"
        )

    logger.info("Depth directory structure ready at %s", BASE_DIR / "depth")
    logger.info("  Place aligned RGB + depth pairs in rgb/ and depth/")


# ── Helpers ───────────────────────────────────────────────────────────────

def _move_contents(src: Path, dst: Path) -> None:
    """Move all files from src into dst, creating dst if needed."""
    dst.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        logger.warning("  Source %s does not exist — skipping move", src)
        return

    count = 0
    for item in src.iterdir():
        target = dst / item.name
        if not target.exists():
            shutil.move(str(item), str(target))
            count += 1
    logger.info("  Moved %d items from %s → %s", count, src.name, dst)


def _verify_dir(path: Path, label: str) -> None:
    """Check that a directory exists and is non-empty."""
    if not path.exists():
        logger.warning("  ✗ %s: directory missing (%s)", label, path)
    elif not any(path.iterdir()):
        logger.warning("  ✗ %s: directory empty (%s)", label, path)
    else:
        n = sum(1 for _ in path.iterdir())
        logger.info("  ✓ %s: %d items in %s", label, n, path)


def _create_all_dirs() -> None:
    """Ensure every expected directory exists."""
    for name, path in DIRS.items():
        path.mkdir(parents=True, exist_ok=True)


# ── Main ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and set up datasets for DeepScene",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python download_datasets.py                     # download everything\n"
            "  python download_datasets.py --datasets coco     # COCO only\n"
            "  python download_datasets.py --keep-zips         # keep archives\n"
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["coco", "ade20k", "depth"],
        choices=["coco", "ade20k", "depth"],
        help="Which datasets to download (default: all)",
    )
    parser.add_argument(
        "--keep-zips",
        action="store_true",
        help="Keep zip files after extraction",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Override base directory (default: datasets/)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.base_dir:
        global BASE_DIR, DIRS
        BASE_DIR = Path(args.base_dir)
        DIRS = {
            "coco_images": BASE_DIR / "coco" / "val2017",
            "coco_annotations": BASE_DIR / "coco" / "annotations",
            "ade20k_images": BASE_DIR / "ade20k" / "images",
            "ade20k_annotations": BASE_DIR / "ade20k" / "annotations",
            "depth_rgb": BASE_DIR / "depth" / "rgb",
            "depth_depth": BASE_DIR / "depth" / "depth",
            "processed": BASE_DIR / "processed",
        }

    logger.info("Setting up DeepScene datasets in %s", BASE_DIR.resolve())
    _create_all_dirs()

    t0 = time.time()

    dispatch = {
        "coco": lambda: download_coco(keep_zips=args.keep_zips),
        "ade20k": lambda: download_ade20k(keep_zips=args.keep_zips),
        "depth": setup_depth,
    }

    for ds in args.datasets:
        logger.info("─" * 50)
        logger.info("Dataset: %s", ds.upper())
        logger.info("─" * 50)
        try:
            dispatch[ds]()
        except Exception as e:
            logger.error("Failed to set up %s: %s", ds, e)

    elapsed = time.time() - t0
    logger.info("═" * 50)
    logger.info("Setup complete in %.1fs", elapsed)
    logger.info("Final directory structure:")
    for name, path in DIRS.items():
        exists = path.exists()
        n = sum(1 for _ in path.iterdir()) if exists else 0
        status = f"{n} items" if exists else "MISSING"
        logger.info("  %s → %s (%s)", name, path, status)
    logger.info("═" * 50)


if __name__ == "__main__":
    main()
