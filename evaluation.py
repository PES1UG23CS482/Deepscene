"""DeepScene evaluation system.

Quantifies realism and consistency of generated scene insertions with
metric categories:

  1. **Structural preservation** — SSIM of background (outside object mask)
  2. **Generation strength** — mean pixel delta inside the object mask
  3. **Edge consistency** — gradient alignment at the object boundary
  4. **Placement quality** — ground region containment + person non-overlap
  5. **Lighting consistency** — brightness agreement between object and surroundings
  6. **Perceptual distance (optional)** — LPIPS between full-frame original and output
     (requires `pip install lpips`; lower is more similar)

**FID** compares distributions of many images; it is **not defined** for a single pair.
Use :func:`compute_fid_folders` on directories of real vs. generated images (optional
dependency: ``torch-fidelity``).

Usage (single image):
    from evaluation import evaluate_single
    result = evaluate_single(original, generated, object_mask,
                             person_mask=person_mask, ground_mask=ground_mask)
    result.print()
    result.save_json("eval.json")

Usage (batch):
    from evaluation import BatchEvaluator
    evaluator = BatchEvaluator(pipeline)
    report = evaluator.run(images, prompts)
    report.print_summary()
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ===========================================================================
# Result container
# ===========================================================================

@dataclass
class EvaluationResult:
    """Scores from a single image evaluation."""

    # Structural / background preservation
    ssim: float = 0.0

    # Generation effect inside the mask
    mask_diff: float = 0.0

    # Gradient coherence at object boundary
    edge_consistency: float = 0.0

    # Placement validity
    placement_valid: bool = False
    ground_coverage: float = 0.0
    person_overlap: float = 0.0

    # Lighting match
    lighting_score: float = 0.0

    # Full-frame perceptual distance (optional; None if lpips not installed / skipped)
    lpips: Optional[float] = None

    # Metadata
    filename: str = ""
    prompt: str = ""
    elapsed_s: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("Evaluation saved to %s", path)

    def print(self) -> None:
        lines = [
            "-" * 50,
            f"  Evaluation: {self.filename or '(unnamed)'}",
            "-" * 50,
            f"  SSIM (background)     : {self.ssim:.4f}",
            f"  Mask diff (object)    : {self.mask_diff:.2f}",
            f"  Edge consistency      : {self.edge_consistency:.4f}",
            f"  Placement valid       : {self.placement_valid}",
            f"    ground coverage     : {self.ground_coverage:.1%}",
            f"    person overlap      : {self.person_overlap:.1%}",
            f"  Lighting score        : {self.lighting_score:.4f}",
        ]
        if self.lpips is not None:
            lines.append(f"  LPIPS (full frame)    : {self.lpips:.4f}")
        if self.elapsed_s > 0:
            lines.append(f"  Elapsed               : {self.elapsed_s:.2f}s")
        if self.notes:
            lines.append(f"  Notes                 : {'; '.join(self.notes)}")
        lines.append("-" * 50)
        print("\n".join(lines))


# ===========================================================================
# 1. SSIM — structural similarity of background
# ===========================================================================

def compute_ssim(
    original: np.ndarray,
    generated: np.ndarray,
    mask_bin: np.ndarray,
) -> float:
    """SSIM over background pixels (outside the object mask).

    Implements the simplified SSIM formula on luminance using a sliding
    Gaussian window, then averages only over background pixels.
    Constants follow Wang et al. 2004 (C1, C2 for 8-bit range).
    """
    h, w = original.shape[:2]
    bg = mask_bin < 0.5

    if np.count_nonzero(bg) < 64:
        return 1.0

    orig_g = _to_gray_f32(original)
    gen_g = _to_gray_f32(generated)

    k = 11
    sigma = 1.5
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    mu_x = cv2.GaussianBlur(orig_g, (k, k), sigma)
    mu_y = cv2.GaussianBlur(gen_g, (k, k), sigma)
    mu_x2 = mu_x ** 2
    mu_y2 = mu_y ** 2
    mu_xy = mu_x * mu_y

    sigma_x2 = cv2.GaussianBlur(orig_g ** 2, (k, k), sigma) - mu_x2
    sigma_y2 = cv2.GaussianBlur(gen_g ** 2, (k, k), sigma) - mu_y2
    sigma_xy = cv2.GaussianBlur(orig_g * gen_g, (k, k), sigma) - mu_xy

    num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)

    ssim_map = num / (den + 1e-12)

    return float(np.mean(ssim_map[bg]))


# ===========================================================================
# 2. Masked difference — generation strength
# ===========================================================================

def compute_mask_diff(
    original: np.ndarray,
    generated: np.ndarray,
    mask_bin: np.ndarray,
) -> float:
    """Mean absolute pixel difference inside the object mask.

    Higher = the generator produced more visible change (desirable).
    Values typically range 5–80 for good generations.
    """
    m = mask_bin > 0.5
    if np.count_nonzero(m) == 0:
        return 0.0

    diff = np.abs(generated.astype(np.float32) - original.astype(np.float32))
    return float(np.mean(diff[np.broadcast_to(m[:, :, None], diff.shape)]))


# ===========================================================================
# 3. Edge consistency — gradient coherence at boundary
# ===========================================================================

def compute_edge_consistency(
    generated: np.ndarray,
    original: np.ndarray,
    mask_bin: np.ndarray,
) -> float:
    """Gradient alignment at the object boundary.

    Computes Sobel gradients of both images, extracts a narrow band around
    the mask edge, and measures cosine similarity of gradient directions.
    Score ∈ [0, 1]; higher = more seamless transition.
    """
    h, w = generated.shape[:2]
    gen_g = _to_gray_f32(generated)
    orig_g = _to_gray_f32(original)

    # Gradient of generated image
    gx_gen = cv2.Sobel(gen_g, cv2.CV_32F, 1, 0, ksize=3)
    gy_gen = cv2.Sobel(gen_g, cv2.CV_32F, 0, 1, ksize=3)

    # Gradient of original image
    gx_orig = cv2.Sobel(orig_g, cv2.CV_32F, 1, 0, ksize=3)
    gy_orig = cv2.Sobel(orig_g, cv2.CV_32F, 0, 1, ksize=3)

    # Extract boundary band (dilated mask XOR eroded mask)
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    ksize = max(3, min(h, w) // 80)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate(mask_u8, kernel, iterations=1)
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    boundary = ((dilated > 127) & (eroded == 0))

    n_boundary = int(np.count_nonzero(boundary))
    if n_boundary < 16:
        return 1.0

    # Cosine similarity of gradient vectors at each boundary pixel
    dot = gx_gen[boundary] * gx_orig[boundary] + gy_gen[boundary] * gy_orig[boundary]
    mag_gen = np.sqrt(gx_gen[boundary] ** 2 + gy_gen[boundary] ** 2) + 1e-8
    mag_orig = np.sqrt(gx_orig[boundary] ** 2 + gy_orig[boundary] ** 2) + 1e-8
    cosine = dot / (mag_gen * mag_orig)

    return float(np.clip(np.mean(cosine), 0.0, 1.0))


# ===========================================================================
# 4. Placement quality
# ===========================================================================

def check_placement(
    mask_bin: np.ndarray,
    person_mask: Optional[np.ndarray],
    ground_mask: Optional[np.ndarray],
) -> tuple[bool, float, float]:
    """Verify object placement is physically plausible.

    Returns:
        (placement_valid, ground_coverage_ratio, person_overlap_ratio)
    """
    m = mask_bin > 0.5
    n_obj = int(np.count_nonzero(m))
    if n_obj == 0:
        return False, 0.0, 0.0

    # Ground coverage: what fraction of the object sits in the ground region
    if ground_mask is not None:
        g = ground_mask > 0
        in_ground = int(np.count_nonzero(m & g))
        ground_cov = in_ground / n_obj
    else:
        ground_cov = 1.0

    # Person overlap: what fraction of the object overlaps the person
    if person_mask is not None:
        p = person_mask > 0
        overlap = int(np.count_nonzero(m & p))
        person_ovl = overlap / n_obj
    else:
        person_ovl = 0.0

    valid = ground_cov >= 0.5 and person_ovl <= 0.05

    return valid, ground_cov, person_ovl


# ===========================================================================
# 5. Lighting consistency
# ===========================================================================

def compute_lighting_score(
    generated: np.ndarray,
    mask_bin: np.ndarray,
) -> float:
    """Compare brightness of the generated object vs its immediate surroundings.

    Score ∈ [0, 1]; 1.0 = perfect brightness match, 0.0 = extreme mismatch.
    A well-composited object should have similar luminance statistics to the
    ring of pixels just outside the mask.
    """
    h, w = generated.shape[:2]
    m = mask_bin > 0.5
    n_obj = int(np.count_nonzero(m))
    if n_obj < 16:
        return 1.0

    lum = _to_gray_f32(generated)

    # Build a narrow ring around the mask
    mask_u8 = (mask_bin * 255).astype(np.uint8)
    ring_width = max(5, min(h, w) // 30)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (ring_width, ring_width),
    )
    dilated = cv2.dilate(mask_u8, kernel, iterations=1) > 127
    ring = dilated & (~m)

    n_ring = int(np.count_nonzero(ring))
    if n_ring < 16:
        return 1.0

    obj_mean = float(np.mean(lum[m]))
    obj_std = float(np.std(lum[m]))
    ring_mean = float(np.mean(lum[ring]))
    ring_std = float(np.std(lum[ring]))

    # Brightness ratio score: penalize large mean brightness difference
    mean_diff = abs(obj_mean - ring_mean) / max(ring_mean, 1.0)
    mean_score = max(0.0, 1.0 - mean_diff * 2.0)

    # Contrast coherence: penalize wildly different contrast
    std_ratio = min(obj_std, ring_std) / max(obj_std, ring_std, 1e-6)
    contrast_score = float(np.clip(std_ratio, 0.0, 1.0))

    return 0.65 * mean_score + 0.35 * contrast_score


# ===========================================================================
# 6. LPIPS — full-frame perceptual distance (optional)
# ===========================================================================

_LPIPS_MODEL = None
_LPIPS_DEVICE: Optional[str] = None


def _lpips_device_str() -> str:
    """Prefer CUDA for LPIPS; avoid MPS (many ops still unsupported for this path)."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def _numpy_to_lpips_tensor(arr: np.ndarray, device: str):
    import torch

    t = torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1) / 255.0
    t = t * 2.0 - 1.0
    return t.unsqueeze(0).to(device)


def compute_lpips(
    original: np.ndarray,
    generated: np.ndarray,
    *,
    device: Optional[str] = None,
) -> Optional[float]:
    """AlexNet LPIPS between two RGB images (same H×W). Lower = more perceptually similar.

    Returns None if ``lpips`` is not installed or on failure.
    """
    try:
        import torch
        import lpips as lpips_mod
    except ImportError:
        return None

    try:
        dev = device or _lpips_device_str()
        global _LPIPS_MODEL, _LPIPS_DEVICE
        if _LPIPS_MODEL is None or _LPIPS_DEVICE != dev:
            _LPIPS_MODEL = lpips_mod.LPIPS(net="alex").to(dev)
            _LPIPS_MODEL.eval()
            _LPIPS_DEVICE = dev

        h, w = original.shape[:2]
        if generated.shape[:2] != (h, w):
            generated = np.array(
                Image.fromarray(generated).resize((w, h), Image.LANCZOS),
            )

        with torch.inference_mode():
            a = _numpy_to_lpips_tensor(original, dev)
            b = _numpy_to_lpips_tensor(generated, dev)
            d = _LPIPS_MODEL(a, b)
        return float(d.item())
    except Exception as e:
        logger.debug("LPIPS failed: %s", e)
        return None


# ===========================================================================
# FID — distribution metric (batch / folders only)
# ===========================================================================

def compute_fid_folders(
    real_dir: str | Path,
    gen_dir: str | Path,
    *,
    device: Optional[str] = None,
) -> Optional[float]:
    """Fréchet Inception Distance between two image directories.

    Not applicable to a single image pair. Requires ``torch-fidelity``:
    ``pip install torch-fidelity``.

    Returns None if the library is missing or computation fails.
    """
    try:
        from torch_fidelity import calculate_metrics
    except ImportError:
        logger.warning("torch-fidelity not installed; FID unavailable")
        return None

    use_cuda = (device or _lpips_device_str()) == "cuda"
    try:
        metrics = calculate_metrics(
            input1=str(Path(real_dir).resolve()),
            input2=str(Path(gen_dir).resolve()),
            cuda=use_cuda,
            fid=True,
            verbose=False,
        )
    except Exception as e:
        logger.warning("FID computation failed: %s", e)
        return None

    fid = metrics.get("frechet_inception_distance")
    if fid is None:
        return None
    return float(fid)


# ===========================================================================
# Single-image evaluator
# ===========================================================================

def evaluate_single(
    original: np.ndarray,
    generated: np.ndarray,
    object_mask: np.ndarray,
    *,
    person_mask: Optional[np.ndarray] = None,
    ground_mask: Optional[np.ndarray] = None,
    filename: str = "",
    prompt: str = "",
    include_lpips: bool = True,
) -> EvaluationResult:
    """Run all metrics on one original/generated pair.

    Args:
        original:     RGB uint8 (H, W, 3)
        generated:    RGB uint8 (H, W, 3) — pipeline output
        object_mask:  Binary float/uint8 (H, W) — where object was placed
        person_mask:  Binary (H, W) — person segmentation (optional)
        ground_mask:  Binary (H, W) — valid ground region (optional)
    """
    t0 = time.time()

    mask_bin = _ensure_binary_float(object_mask)
    h, w = original.shape[:2]

    if generated.shape[:2] != (h, w):
        generated = np.array(
            Image.fromarray(generated).resize((w, h), Image.LANCZOS),
        )
    if mask_bin.shape != (h, w):
        mask_bin = _resize_binary(mask_bin, h, w)

    ssim = compute_ssim(original, generated, mask_bin)
    mask_diff = compute_mask_diff(original, generated, mask_bin)
    edge = compute_edge_consistency(generated, original, mask_bin)

    valid, ground_cov, person_ovl = check_placement(
        mask_bin, person_mask, ground_mask,
    )

    lighting = compute_lighting_score(generated, mask_bin)

    lpips_v: Optional[float] = None
    if include_lpips:
        lpips_v = compute_lpips(original, generated)

    notes: list[str] = []
    if lpips_v is None and include_lpips:
        notes.append("LPIPS skipped (install lpips package)")
    if mask_diff < 5.0:
        notes.append("very weak generation")
    if ssim < 0.80:
        notes.append("significant background distortion")
    if person_ovl > 0.10:
        notes.append("high person overlap")
    if edge < 0.3:
        notes.append("harsh boundary edges")
    if lighting < 0.5:
        notes.append("lighting mismatch")

    return EvaluationResult(
        ssim=ssim,
        mask_diff=mask_diff,
        edge_consistency=edge,
        placement_valid=valid,
        ground_coverage=ground_cov,
        person_overlap=person_ovl,
        lighting_score=lighting,
        lpips=lpips_v,
        filename=filename,
        prompt=prompt,
        elapsed_s=time.time() - t0,
        notes=notes,
    )


# ===========================================================================
# Batch evaluator
# ===========================================================================

@dataclass
class BatchReport:
    """Aggregated metrics from evaluating multiple images."""
    results: list[EvaluationResult] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.results)

    def mean(self, key: str) -> float:
        vals = []
        for r in self.results:
            v = getattr(r, key)
            if v is None:
                continue
            if isinstance(v, (int, float)):
                vals.append(float(v))
        return float(np.mean(vals)) if vals else 0.0

    def std(self, key: str) -> float:
        vals = []
        for r in self.results:
            v = getattr(r, key)
            if v is None:
                continue
            if isinstance(v, (int, float)):
                vals.append(float(v))
        return float(np.std(vals)) if vals else 0.0

    def placement_pass_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.placement_valid) / len(self.results)

    def to_dict(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {
            "ssim": {"mean": self.mean("ssim"), "std": self.std("ssim")},
            "mask_diff": {"mean": self.mean("mask_diff"), "std": self.std("mask_diff")},
            "edge_consistency": {"mean": self.mean("edge_consistency"), "std": self.std("edge_consistency")},
            "lighting_score": {"mean": self.mean("lighting_score"), "std": self.std("lighting_score")},
            "placement_pass_rate": self.placement_pass_rate(),
            "ground_coverage": {"mean": self.mean("ground_coverage"), "std": self.std("ground_coverage")},
            "person_overlap": {"mean": self.mean("person_overlap"), "std": self.std("person_overlap")},
        }
        lp_vals = [r.lpips for r in self.results if r.lpips is not None]
        if lp_vals:
            metrics["lpips"] = {
                "mean": float(np.mean(lp_vals)),
                "std": float(np.std(lp_vals)),
                "n": len(lp_vals),
            }
        return {
            "count": self.count,
            "metrics": metrics,
            "per_image": [r.to_dict() for r in self.results],
        }

    def save_json(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("Batch report saved to %s", path)

    def print_summary(self) -> None:
        print(f"\n{'=' * 55}")
        print(f"  DeepScene Evaluation Report - {self.count} images")
        print("=" * 55)
        print(f"  SSIM (background)     : {self.mean('ssim'):.4f}  ± {self.std('ssim'):.4f}")
        print(f"  Mask diff (object)    : {self.mean('mask_diff'):.2f}  ± {self.std('mask_diff'):.2f}")
        print(f"  Edge consistency      : {self.mean('edge_consistency'):.4f}  ± {self.std('edge_consistency'):.4f}")
        print(f"  Lighting score        : {self.mean('lighting_score'):.4f}  ± {self.std('lighting_score'):.4f}")
        lp_vals = [r.lpips for r in self.results if r.lpips is not None]
        if lp_vals:
            print(f"  LPIPS (full frame)    : {float(np.mean(lp_vals)):.4f}  ± {float(np.std(lp_vals)):.4f}  (n={len(lp_vals)})")
        print(f"  Placement pass rate   : {self.placement_pass_rate():.1%}")
        print(f"    ground coverage     : {self.mean('ground_coverage'):.1%}")
        print(f"    person overlap      : {self.mean('person_overlap'):.1%}")

        # Flag problematic images
        flagged = [r for r in self.results if r.notes]
        if flagged:
            print(f"\n  [!] {len(flagged)} image(s) flagged:")
            for r in flagged[:10]:
                print(f"    {r.filename or '?'}: {'; '.join(r.notes)}")
            if len(flagged) > 10:
                print(f"    ... and {len(flagged) - 10} more")

        print(f"{'=' * 55}\n")


class BatchEvaluator:
    """Run the full pipeline + evaluation on a batch of images.

    Accepts either raw image arrays or a DatasetLoader.
    """

    def __init__(self, pipeline=None):
        """
        Args:
            pipeline: ScenePipeline instance. If None, evaluation runs on
                      pre-generated image pairs (no pipeline execution).
        """
        self._pipeline = pipeline

    def run(
        self,
        images: list[np.ndarray],
        prompts: list[str],
        *,
        seed: int = 42,
        person_masks: Optional[list[np.ndarray]] = None,
        ground_masks: Optional[list[np.ndarray]] = None,
        filenames: Optional[list[str]] = None,
    ) -> BatchReport:
        """Execute pipeline + evaluate for each image.

        If no pipeline is set, images are treated as (original, generated) pairs
        and prompts as object masks — use `evaluate_pairs` instead.
        """
        if self._pipeline is None:
            raise RuntimeError("No pipeline set — use evaluate_pairs() for pre-generated images")

        report = BatchReport()

        for i, (img, prompt) in enumerate(zip(images, prompts)):
            fname = filenames[i] if filenames else f"image_{i:04d}"
            logger.info("Evaluating %d/%d: %s", i + 1, len(images), fname)

            try:
                generated = self._pipeline.run(img, prompt, seed=seed + i)

                # Re-derive masks from pipeline internals for evaluation
                p_mask = person_masks[i] if person_masks else None
                g_mask = ground_masks[i] if ground_masks else None

                obj_mask = _infer_object_mask(img, generated)

                result = evaluate_single(
                    img, generated, obj_mask,
                    person_mask=p_mask,
                    ground_mask=g_mask,
                    filename=fname,
                    prompt=prompt,
                )
                report.results.append(result)

            except Exception as e:
                logger.error("Failed on %s: %s", fname, e)
                failed = EvaluationResult(filename=fname, prompt=prompt, notes=[f"error: {e}"])
                report.results.append(failed)

        return report

    def evaluate_pairs(
        self,
        originals: list[np.ndarray],
        generateds: list[np.ndarray],
        object_masks: list[np.ndarray],
        *,
        person_masks: Optional[list[np.ndarray]] = None,
        ground_masks: Optional[list[np.ndarray]] = None,
        filenames: Optional[list[str]] = None,
        prompts: Optional[list[str]] = None,
    ) -> BatchReport:
        """Evaluate pre-generated image pairs (no pipeline execution)."""
        report = BatchReport()

        for i in range(len(originals)):
            fname = filenames[i] if filenames else f"pair_{i:04d}"
            prompt = prompts[i] if prompts else ""
            p_mask = person_masks[i] if person_masks else None
            g_mask = ground_masks[i] if ground_masks else None

            result = evaluate_single(
                originals[i], generateds[i], object_masks[i],
                person_mask=p_mask,
                ground_mask=g_mask,
                filename=fname,
                prompt=prompt,
            )
            report.results.append(result)

        return report


# ===========================================================================
# Helpers
# ===========================================================================

def _to_gray_f32(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return (
            0.299 * image[:, :, 0].astype(np.float32)
            + 0.587 * image[:, :, 1].astype(np.float32)
            + 0.114 * image[:, :, 2].astype(np.float32)
        )
    return image.astype(np.float32)


def _ensure_binary_float(mask: np.ndarray) -> np.ndarray:
    m = mask.squeeze() if mask.ndim == 3 else mask
    m = m.astype(np.float32)
    if m.max() > 1.0:
        m = m / 255.0
    return (m > 0.5).astype(np.float32)


def _resize_binary(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    m_u8 = (mask * 255).astype(np.uint8)
    resized = cv2.resize(m_u8, (w, h), interpolation=cv2.INTER_NEAREST)
    return (resized > 127).astype(np.float32)


def _infer_object_mask(
    original: np.ndarray,
    generated: np.ndarray,
    threshold: float = 15.0,
) -> np.ndarray:
    """Approximate the object mask by thresholding the pixel difference.

    Used when the exact object mask isn't available — e.g. when evaluating
    pipeline output without access to the internal placement mask.
    """
    diff = np.mean(
        np.abs(generated.astype(np.float32) - original.astype(np.float32)),
        axis=2,
    )
    mask = (diff > threshold).astype(np.uint8) * 255

    # Clean up noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return (mask > 127).astype(np.float32)


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="DeepScene evaluation")
    sub = parser.add_subparsers(dest="command")

    # --- single ---
    sp = sub.add_parser("single", help="Evaluate a single original/generated pair")
    sp.add_argument("--original", required=True, help="Path to original image")
    sp.add_argument("--generated", required=True, help="Path to generated image")
    sp.add_argument("--mask", default=None, help="Path to object mask (auto-inferred if absent)")
    sp.add_argument("--person-mask", default=None, help="Path to person mask")
    sp.add_argument("--ground-mask", default=None, help="Path to ground mask")
    sp.add_argument("--save", default=None, help="Save result JSON to path")

    # --- batch ---
    bp = sub.add_parser("batch", help="Evaluate batch from a directory of pairs")
    bp.add_argument("--dir", required=True, help="Directory with original_*.png / generated_*.png pairs")
    bp.add_argument("--save", default="eval_report.json", help="Save batch report JSON")

    args = parser.parse_args()

    if args.command == "single":
        orig = np.array(Image.open(args.original).convert("RGB"))
        gen = np.array(Image.open(args.generated).convert("RGB"))

        if args.mask:
            obj_mask = np.array(Image.open(args.mask).convert("L")).astype(np.float32) / 255.0
        else:
            obj_mask = _infer_object_mask(orig, gen)

        p_mask = None
        if args.person_mask:
            p_mask = np.array(Image.open(args.person_mask).convert("L"))

        g_mask = None
        if args.ground_mask:
            g_mask = np.array(Image.open(args.ground_mask).convert("L"))

        result = evaluate_single(
            orig, gen, obj_mask,
            person_mask=p_mask,
            ground_mask=g_mask,
            filename=args.original,
        )
        result.print()
        if args.save:
            result.save_json(args.save)

    elif args.command == "batch":
        pair_dir = Path(args.dir)
        orig_files = sorted(pair_dir.glob("original_*"))
        if not orig_files:
            orig_files = sorted(pair_dir.glob("orig_*"))

        evaluator = BatchEvaluator()
        originals, generateds, masks = [], [], []
        fnames = []

        for orig_path in orig_files:
            stem = orig_path.stem.replace("original_", "").replace("orig_", "")
            gen_candidates = [
                pair_dir / f"generated_{stem}{orig_path.suffix}",
                pair_dir / f"gen_{stem}{orig_path.suffix}",
                pair_dir / f"output_{stem}{orig_path.suffix}",
            ]
            gen_path = next((p for p in gen_candidates if p.exists()), None)
            if gen_path is None:
                continue

            orig = np.array(Image.open(str(orig_path)).convert("RGB"))
            gen = np.array(Image.open(str(gen_path)).convert("RGB"))

            mask_path = pair_dir / f"mask_{stem}.png"
            if mask_path.exists():
                obj_mask = np.array(Image.open(str(mask_path)).convert("L")).astype(np.float32) / 255.0
            else:
                obj_mask = _infer_object_mask(orig, gen)

            originals.append(orig)
            generateds.append(gen)
            masks.append(obj_mask)
            fnames.append(orig_path.name)

        if not originals:
            print(f"No image pairs found in {pair_dir}")
        else:
            report = evaluator.evaluate_pairs(
                originals, generateds, masks, filenames=fnames,
            )
            report.print_summary()
            report.save_json(args.save)

    else:
        parser.print_help()
