"""Unified DeepScene dataset preprocessing (COCO, ADE20K, NYU-style depth).

Writes a flat PNG layout under datasets/processed/{coco,ade20k,depth}/:
  image_XXXXX.png   — RGB uint8, fixed size (default 512×512)
  mask_XXXXX.png    — optional (COCO person / ADE20K semantic labels)
  depth_XXXXX.png   — depth as uint16 PNG (float32 [0,1] × 65535) for depth subset

Interpolation:
  RGB images     → bicubic (PIL LANCZOS / bicubic)
  Label masks    → nearest neighbor only
  Depth maps     → bilinear (linear) before per-image min–max normalization

Usage:
    python dataset_preprocess.py --dataset coco ade20k depth --size 512
    python dataset_preprocess.py --dataset depth --size 512 --max-samples 1000
    python dataset_preprocess.py --dataset coco --size 512 --no-resume   # full reprocess, no checkpoint
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from config import DatasetConfig

logger = logging.getLogger(__name__)

# Log every N items (plus final summary per dataset)
LOG_EVERY_N = 100

# tqdm: show n/total, elapsed, ETA, rate
_TQDM_KW: dict[str, Any] = {
    "mininterval": 0.5,
    "bar_format": "{desc}: {n_fmt}/{total_fmt} |{bar}| [{elapsed}<{remaining}, {rate_fmt}]",
}


def _format_bytes(num: int) -> str:
    n = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(n)} B"
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{num} B"


def _dir_size_bytes(root: Path) -> int:
    total = 0
    if not root.is_dir():
        return 0
    try:
        for p in root.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _log_dataset_progress(
    dataset_label: str,
    current_1based: int,
    total: int,
    written: int,
    skipped_resume: int,
    errors: int,
) -> None:
    if current_1based % LOG_EVERY_N != 0 and current_1based != total:
        return
    msg = (
        f"{dataset_label}: {current_1based}/{total} processed | "
        f"written={written} skipped={skipped_resume} errors={errors}"
    )
    tqdm.write(msg)


def _safe_process_one(
    fn: Callable[[], None],
    *,
    path_hint: str,
    on_error: Callable[[Exception], None],
) -> bool:
    try:
        fn()
        return True
    except Exception as e:
        on_error(e)
        logger.warning("Skipped (corrupt or unreadable): %s — %s", path_hint, e)
        return False


# ---------------------------------------------------------------------------
# Legacy unified sample (.npz / .pkl) — kept for DatasetLoader compatibility
# ---------------------------------------------------------------------------


class DeepSceneSample:
    """Legacy container for .npz / .pkl samples (optional use)."""

    __slots__ = ("image", "person_mask", "scene_mask", "depth", "metadata")

    def __init__(
        self,
        image: np.ndarray,
        person_mask: Optional[np.ndarray] = None,
        scene_mask: Optional[np.ndarray] = None,
        depth: Optional[np.ndarray] = None,
        metadata: Optional[dict[str, Any]] = None,
    ):
        self.image = image
        h, w = image.shape[:2]
        self.person_mask = person_mask if person_mask is not None else np.zeros((h, w), dtype=np.uint8)
        self.scene_mask = scene_mask if scene_mask is not None else np.zeros((h, w), dtype=np.uint8)
        self.depth = depth if depth is not None else np.zeros((h, w), dtype=np.float32)
        self.metadata = metadata or {}

    def save(self, path: Path, fmt: str = "npz") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "npz":
            np.savez_compressed(
                str(path),
                image=self.image,
                person_mask=self.person_mask,
                scene_mask=self.scene_mask,
                depth=self.depth,
                metadata=np.array(json.dumps(self.metadata)),
            )
        elif fmt == "pkl":
            with open(str(path), "wb") as f:
                pickle.dump({
                    "image": self.image,
                    "person_mask": self.person_mask,
                    "scene_mask": self.scene_mask,
                    "depth": self.depth,
                    "metadata": self.metadata,
                }, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "DeepSceneSample":
        suffix = path.suffix.lower()
        if suffix == ".npz":
            data = np.load(str(path), allow_pickle=True)
            meta_raw = data["metadata"]
            meta = json.loads(str(meta_raw)) if meta_raw.ndim == 0 else {}
            return cls(
                image=data["image"],
                person_mask=data["person_mask"],
                scene_mask=data["scene_mask"],
                depth=data["depth"],
                metadata=meta,
            )
        if suffix == ".pkl":
            with open(str(path), "rb") as f:
                data = pickle.load(f)
            return cls(**data)
        raise ValueError(f"Unsupported format: {suffix}")


# ---------------------------------------------------------------------------
# Resize & I/O helpers
# ---------------------------------------------------------------------------

def _size_tuple(size: int) -> tuple[int, int]:
    return (size, size)


def resize_rgb_bicubic(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """RGB uint8 (H,W,3) → fixed (height, width), bicubic."""
    pil = Image.fromarray(img, mode="RGB")
    pil = pil.resize((width, height), Image.Resampling.BICUBIC)
    return np.asarray(pil, dtype=np.uint8)


def resize_mask_nearest(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Integer labels — nearest neighbor only."""
    if mask.ndim != 2:
        mask = mask.squeeze()
    dt = mask.dtype
    out = cv2.resize(
        mask.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    return np.round(out).astype(dt)


def resize_depth_linear(depth: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scalar depth — bilinear."""
    d = depth.astype(np.float32)
    if d.ndim == 3:
        d = d.squeeze()
    return cv2.resize(d, (width, height), interpolation=cv2.INTER_LINEAR)


def normalize_depth_to_01(depth: np.ndarray) -> np.ndarray:
    d = depth.astype(np.float32)
    d_min, d_max = float(d.min()), float(d.max())
    if d_max - d_min < 1e-8:
        return np.zeros_like(d, dtype=np.float32)
    return (d - d_min) / (d_max - d_min)


def depth_float_to_png_u16(depth_01: np.ndarray) -> np.ndarray:
    """Store [0,1] float depth as uint16 PNG-friendly array."""
    return np.clip(np.round(depth_01 * 65535.0), 0, 65535).astype(np.uint16)


def depth_png_u16_to_float(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.float32) / 65535.0).clip(0.0, 1.0)


def load_deep_scene_from_png(image_path: Path) -> DeepSceneSample:
    """Build a DeepSceneSample from processed/image_XXXXX.png layout."""
    image_path = Path(image_path)
    sub = image_path.parent.name
    m = re.match(r"image_(\d+)$", image_path.stem)
    if not m:
        raise ValueError(f"Expected image_NNNNN.png, got {image_path.name}")
    ix = m.group(1)
    rgb = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    z2 = np.zeros((h, w), dtype=np.uint8)
    zd = np.zeros((h, w), dtype=np.float32)
    meta: dict[str, Any] = {"layout": "png", "subdir": sub, "index": ix}

    if sub == "coco":
        mp = image_path.parent / f"mask_{ix}.png"
        pm = z2.copy()
        if mp.exists():
            pm = np.array(Image.open(mp))
            if pm.ndim == 3:
                pm = pm[:, :, 0]
        return DeepSceneSample(
            image=rgb,
            person_mask=pm.astype(np.uint8),
            scene_mask=z2,
            depth=zd,
            metadata={**meta, "source": "coco"},
        )
    if sub == "ade20k":
        mp = image_path.parent / f"mask_{ix}.png"
        sm = z2.copy()
        if mp.exists():
            sm = np.array(Image.open(mp))
            if sm.ndim == 3:
                sm = sm[:, :, 0]
            sm = sm.astype(np.uint8)
        return DeepSceneSample(
            image=rgb,
            person_mask=z2,
            scene_mask=sm,
            depth=zd,
            metadata={**meta, "source": "ade20k"},
        )
    if sub == "depth":
        dp = image_path.parent / f"depth_{ix}.png"
        depth = zd.copy()
        if dp.exists():
            du = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
            if du is not None:
                if du.ndim == 3:
                    du = du[:, :, 0]
                depth = depth_png_u16_to_float(du.astype(np.uint16))
        return DeepSceneSample(
            image=rgb,
            person_mask=z2,
            scene_mask=z2,
            depth=depth.astype(np.float32),
            metadata={**meta, "source": "depth"},
        )

    raise ValueError(f"Unknown processed subdir: {sub}")


def save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(str(path))


def save_mask_png(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mask.dtype == np.bool_:
        m = (mask.astype(np.uint8)) * 255
    else:
        m = np.clip(mask, 0, None)
    if float(m.max()) > 255.0:
        cv2.imwrite(str(path), m.astype(np.uint16))
    else:
        Image.fromarray(np.clip(m, 0, 255).astype(np.uint8), mode="L").save(str(path))


def save_depth_png_u16(path: Path, depth_01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u16 = depth_float_to_png_u16(depth_01)
    cv2.imwrite(str(path), u16)


# ---------------------------------------------------------------------------
# COCO
# ---------------------------------------------------------------------------

COCO_PERSON_CATEGORY_ID = 1


def _coco_poly_to_mask(segmentation: list, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if isinstance(segmentation, dict):
        return mask
    for poly in segmentation:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


def preprocess_coco(
    cfg: DatasetConfig,
    size: int,
    max_samples: Optional[int],
    skip_existing: bool,
) -> dict[str, int]:
    logger.info("Processing COCO...")
    img_dir = Path(cfg.coco_image_dir)
    ann_path = Path(cfg.coco_annotation_file)
    out_dir = Path(cfg.processed_dir) / "coco"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.is_dir():
        logger.warning("COCO image dir missing: %s — skipped", img_dir)
        return {"written": 0, "skipped_resume": 0, "errors": 0}

    use_ann = ann_path.is_file()
    id_to_file: dict[int, str] = {}
    id_to_size: dict[int, tuple[int, int]] = {}
    img_anns: dict[int, list[dict]] = {}
    image_ids: list[int]

    if use_ann:
        with open(ann_path, "r", encoding="utf-8") as f:
            coco = json.load(f)
        id_to_file = {im["id"]: im["file_name"] for im in coco["images"]}
        id_to_size = {im["id"]: (im["height"], im["width"]) for im in coco["images"]}
        for ann in coco["annotations"]:
            img_anns.setdefault(ann["image_id"], []).append(ann)
        image_ids = sorted(img_anns.keys())
    else:
        files = sorted(
            list(img_dir.glob("*.jpg"))
            + list(img_dir.glob("*.jpeg"))
            + list(img_dir.glob("*.png")),
        )
        image_ids = list(range(len(files)))
        id_to_file = {i: f.name for i, f in enumerate(files)}

    if max_samples is not None:
        image_ids = image_ids[: max_samples]

    total = len(image_ids)
    logger.info("COCO: %d images to process (checkpoint skip=%s)", total, skip_existing)

    w_out, h_out = size, size
    written = 0
    skipped_resume = 0
    errors = 0

    for i, img_id in enumerate(
        tqdm(image_ids, desc="COCO", total=total, unit="img", **_TQDM_KW),
    ):
        if use_ann:
            fname = id_to_file.get(img_id)
            if fname is None:
                continue
            img_path = img_dir / fname
            if not img_path.exists():
                continue
        else:
            img_path = img_dir / id_to_file[img_id]

        out_img = out_dir / f"image_{i:05d}.png"
        out_msk = out_dir / f"mask_{i:05d}.png"
        if skip_existing and out_img.exists():
            if not use_ann or out_msk.exists():
                skipped_resume += 1
                _log_dataset_progress(
                    "COCO", i + 1, total, written, skipped_resume, errors
                )
                continue

        def _do_one() -> None:
            nonlocal written
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                pil = Image.open(img_path).convert("RGB")
                rgb = np.array(pil, dtype=np.uint8)
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            rgb_r = resize_rgb_bicubic(rgb, w_out, h_out)
            save_rgb_png(out_img, rgb_r)

            if use_ann:
                orig_h, orig_w = id_to_size[img_id]
                person = np.zeros((orig_h, orig_w), dtype=np.uint8)
                for ann in img_anns.get(img_id, []):
                    if ann.get("category_id") != COCO_PERSON_CATEGORY_ID:
                        continue
                    seg = ann.get("segmentation")
                    if not seg or isinstance(seg, dict):
                        continue
                    person = np.maximum(person, _coco_poly_to_mask(seg, orig_h, orig_w))
                person_r = resize_mask_nearest(person, w_out, h_out)
                save_mask_png(out_msk, person_r)
            written += 1

        ok = _safe_process_one(
            _do_one,
            path_hint=str(img_path),
            on_error=lambda e: None,
        )
        if not ok:
            errors += 1
        _log_dataset_progress("COCO", i + 1, total, written, skipped_resume, errors)

    logger.info(
        "COCO done: %s | written=%d skipped=%d errors=%d",
        out_dir,
        written,
        skipped_resume,
        errors,
    )
    return {"written": written, "skipped_resume": skipped_resume, "errors": errors}


# ---------------------------------------------------------------------------
# ADE20K
# ---------------------------------------------------------------------------


def preprocess_ade20k(
    cfg: DatasetConfig,
    size: int,
    max_samples: Optional[int],
    skip_existing: bool,
) -> dict[str, int]:
    logger.info("Processing ADE20K...")
    img_dir = Path(cfg.ade20k_image_dir)
    ann_dir = Path(cfg.ade20k_annotation_dir)
    out_dir = Path(cfg.processed_dir) / "ade20k"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.is_dir() or not ann_dir.is_dir():
        logger.warning("ADE20K dirs missing — skipped")
        return {"written": 0, "skipped_resume": 0, "errors": 0}

    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if max_samples is not None:
        img_paths = img_paths[: max_samples]

    total = len(img_paths)
    logger.info("ADE20K: %d image files (checkpoint skip=%s)", total, skip_existing)

    w_out, h_out = size, size
    written = 0
    skipped_resume = 0
    errors = 0
    idx = 0

    for j, img_path in enumerate(
        tqdm(img_paths, desc="ADE20K", total=total, unit="img", **_TQDM_KW),
    ):
        stem = img_path.stem
        ann_path = ann_dir / f"{stem}.png"
        if not ann_path.exists():
            _log_dataset_progress("ADE20K", j + 1, total, written, skipped_resume, errors)
            continue

        out_img = out_dir / f"image_{idx:05d}.png"
        out_msk = out_dir / f"mask_{idx:05d}.png"
        if skip_existing and out_img.exists() and out_msk.exists():
            skipped_resume += 1
            idx += 1
            _log_dataset_progress("ADE20K", j + 1, total, written, skipped_resume, errors)
            continue

        def _do_one() -> None:
            nonlocal written, idx
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            ann = np.array(Image.open(str(ann_path)))
            if ann.ndim == 3:
                ann = ann[:, :, 0]

            rgb_r = resize_rgb_bicubic(rgb, w_out, h_out)
            ann_r = resize_mask_nearest(
                ann.astype(np.uint16 if ann.max() > 255 else np.uint8), w_out, h_out
            )

            save_rgb_png(out_img, rgb_r)
            save_mask_png(out_msk, ann_r)
            written += 1
            idx += 1

        ok = _safe_process_one(
            _do_one,
            path_hint=str(img_path),
            on_error=lambda e: None,
        )
        if not ok:
            errors += 1
            idx += 1
        _log_dataset_progress("ADE20K", j + 1, total, written, skipped_resume, errors)

    logger.info(
        "ADE20K done: %s | written=%d skipped=%d errors=%d",
        out_dir,
        written,
        skipped_resume,
        errors,
    )
    return {"written": written, "skipped_resume": skipped_resume, "errors": errors}


# ---------------------------------------------------------------------------
# Depth (NYU-style pairs)
# ---------------------------------------------------------------------------

DEPTH_EXTENSIONS = (".png", ".tiff", ".tif", ".exr", ".npy", ".pfm")


def _find_depth_file(depth_dir: Path, stem: str) -> Optional[Path]:
    """Resolve depth path for an RGB stem: exact name, or image_* → depth_* (same index)."""
    for ext in DEPTH_EXTENSIONS:
        p = depth_dir / f"{stem}{ext}"
        if p.exists():
            return p
    if stem.startswith("image_"):
        alt = "depth_" + stem[len("image_") :]
        for ext in DEPTH_EXTENSIONS:
            p = depth_dir / f"{alt}{ext}"
            if p.exists():
                return p
    return None


def _load_depth_any(path: Path) -> Optional[np.ndarray]:
    suf = path.suffix.lower()
    try:
        if suf == ".npy":
            return np.load(str(path)).astype(np.float32)
        if suf == ".pfm":
            return _read_pfm(path)
        if suf in (".tiff", ".tif", ".exr"):
            d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
            if d is None:
                return None
            if d.ndim == 3:
                d = d[:, :, 0]
            return d.astype(np.float32)
        d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if d is None:
            return None
        if d.ndim == 3:
            d = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
        return d.astype(np.float32)
    except Exception as e:
        logger.warning("Depth load failed %s: %s", path, e)
    return None


def _read_pfm(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        header = f.readline().rstrip()
        if header not in (b"PF", b"Pf"):
            raise ValueError("not PFM")
        w, h = map(int, f.readline().strip().split())
        scale = float(f.readline().strip())
        endian = "<" if scale < 0 else ">"
        raw = np.frombuffer(f.read(), endian + "f")
    arr = raw.reshape((h, w)) if header == b"Pf" else raw.reshape((h, w, 3))[:, :, 0]
    return np.flipud(arr).astype(np.float32)


_RE_INDEX = re.compile(r"(\d+)")


def _extract_sort_key(name: str) -> tuple:
    m = _RE_INDEX.findall(name)
    return tuple(int(x) for x in m) if m else (name,)


def preprocess_depth_pairs(
    cfg: DatasetConfig,
    size: int,
    max_samples: Optional[int],
    skip_existing: bool,
) -> dict[str, int]:
    logger.info("Processing Depth...")
    rgb_dir = Path(cfg.depth_image_dir)
    depth_dir = Path(cfg.depth_map_dir)
    out_dir = Path(cfg.processed_dir) / "depth"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not rgb_dir.is_dir() or not depth_dir.is_dir():
        logger.warning("Depth dirs missing — skipped")
        return {"written": 0, "skipped_resume": 0, "errors": 0}

    rgb_paths = sorted(
        [p for p in rgb_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")],
        key=lambda p: _extract_sort_key(p.stem),
    )
    depth_paths_all = sorted(
        [p for p in depth_dir.iterdir() if p.suffix.lower() in DEPTH_EXTENSIONS],
        key=lambda p: _extract_sort_key(p.stem),
    )

    n_pairs = min(len(rgb_paths), len(depth_paths_all))
    if max_samples is not None:
        n_pairs = min(n_pairs, max_samples)
    pairs: list[tuple[Path, Path]] = []
    for i in range(n_pairs):
        rp, dp = rgb_paths[i], depth_paths_all[i]
        resolved = _find_depth_file(depth_dir, rp.stem)
        if resolved is not None:
            pairs.append((rp, resolved))
        else:
            pairs.append((rp, dp))

    total = len(pairs)
    logger.info("Depth: %d pairs to process (checkpoint skip=%s)", total, skip_existing)

    w_out, h_out = size, size
    written = 0
    skipped_resume = 0
    errors = 0
    idx = 0

    for j, (rgb_path, dpath) in enumerate(
        tqdm(pairs, desc="Depth", total=total, unit="pair", **_TQDM_KW),
    ):
        out_img = out_dir / f"image_{idx:05d}.png"
        out_dep = out_dir / f"depth_{idx:05d}.png"
        if skip_existing and out_img.exists() and out_dep.exists():
            skipped_resume += 1
            idx += 1
            _log_dataset_progress("Depth", j + 1, total, written, skipped_resume, errors)
            continue

        raw_d = _load_depth_any(dpath)
        if raw_d is None:
            errors += 1
            logger.warning("Depth load failed, skipping pair: %s + %s", rgb_path, dpath)
            idx += 1
            _log_dataset_progress("Depth", j + 1, total, written, skipped_resume, errors)
            continue

        def _do_one() -> None:
            nonlocal written, idx
            bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if bgr is None:
                rgb = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            rgb_r = resize_rgb_bicubic(rgb, w_out, h_out)
            d_lin = resize_depth_linear(raw_d, w_out, h_out)
            d_01 = normalize_depth_to_01(d_lin)

            save_rgb_png(out_img, rgb_r)
            save_depth_png_u16(out_dep, d_01)
            written += 1
            idx += 1

        ok = _safe_process_one(
            _do_one,
            path_hint=f"{rgb_path} | {dpath}",
            on_error=lambda e: None,
        )
        if not ok:
            errors += 1
            idx += 1
        _log_dataset_progress("Depth", j + 1, total, written, skipped_resume, errors)

    logger.info(
        "Depth done: %s | written=%d skipped=%d errors=%d",
        out_dir,
        written,
        skipped_resume,
        errors,
    )
    return {"written": written, "skipped_resume": skipped_resume, "errors": errors}


# ---------------------------------------------------------------------------
# Orchestration & validation
# ---------------------------------------------------------------------------


def _count_outputs(processed_dir: Path) -> dict[str, Any]:
    root = Path(processed_dir)
    stats: dict[str, Any] = {}
    for name in ("coco", "ade20k", "depth"):
        d = root / name
        if not d.is_dir():
            stats[name] = {"images": 0, "masks": 0, "depths": 0}
            continue
        imgs = list(d.glob("image_*.png"))
        masks = list(d.glob("mask_*.png"))
        depths = list(d.glob("depth_*.png"))
        stats[name] = {
            "images": len(imgs),
            "masks": len(masks),
            "depths": len(depths),
        }
    return stats


def preprocess_all(
    cfg: Optional[DatasetConfig] = None,
    *,
    datasets: Optional[list[str]] = None,
    size: Optional[int] = None,
    max_samples: Optional[int] = None,
    skip_existing: bool = True,
) -> dict[str, dict[str, int]]:
    """Run selected preprocessors; returns per-dataset run stats (written, skipped_resume, errors)."""
    cfg = cfg or DatasetConfig()
    sz = size if size is not None else int(cfg.target_resolution)
    ds_list = datasets or ["coco", "ade20k", "depth"]

    counts: dict[str, dict[str, int]] = {}
    dispatch = {
        "coco": lambda: preprocess_coco(cfg, sz, max_samples, skip_existing),
        "ade20k": lambda: preprocess_ade20k(cfg, sz, max_samples, skip_existing),
        "depth": lambda: preprocess_depth_pairs(cfg, sz, max_samples, skip_existing),
    }

    for name in ds_list:
        if name in dispatch:
            counts[name] = dispatch[name]()
        else:
            logger.warning("Unknown dataset: %s", name)

    processed_root = Path(cfg.processed_dir)
    stats = _count_outputs(processed_root)
    print("\n--- Output validation ---")
    print(f"  coco:    {stats['coco']['images']} images, {stats['coco']['masks']} masks")
    print(
        f"  ade20k:  {stats['ade20k']['images']} images, {stats['ade20k']['masks']} masks",
    )
    print(
        f"  depth:   {stats['depth']['images']} RGB + {stats['depth']['depths']} depth pairs",
    )
    print("---------------------------")

    total_bytes = _dir_size_bytes(processed_root)
    print(f"\nProcessed root size ({processed_root}): {_format_bytes(total_bytes)}")
    for sub in ("coco", "ade20k", "depth"):
        p = processed_root / sub
        if p.is_dir():
            b = _dir_size_bytes(p)
            print(f"  {sub}/: {_format_bytes(b)}")
    print()

    return counts


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )

    parser = argparse.ArgumentParser(description="DeepScene unified dataset preprocessing")
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["coco", "ade20k", "depth"],
        choices=["coco", "ade20k", "depth"],
        help="Which datasets to process",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        metavar="N",
        help="Optional max samples per dataset (default: process entire dataset)",
    )
    parser.add_argument("--size", type=int, default=512, help="Square output side (default 512)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip outputs that already exist (checkpoint / resume). This is the default behavior.",
    )
    parser.add_argument(
        "--no-resume",
        "--no-skip",
        action="store_true",
        help="Reprocess all samples; do not skip existing outputs (disables checkpointing)",
    )
    parser.add_argument("--processed-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = DatasetConfig()
    if args.processed_dir:
        cfg.processed_dir = args.processed_dir

    if args.resume and args.no_resume:
        parser.error("--resume and --no-resume are mutually exclusive")
    # Default: checkpoint on (skip existing). --no-resume forces full reprocess.
    skip_existing = not args.no_resume

    preprocess_all(
        cfg,
        datasets=args.dataset,
        size=args.size,
        max_samples=args.max_samples,
        skip_existing=skip_existing,
    )
