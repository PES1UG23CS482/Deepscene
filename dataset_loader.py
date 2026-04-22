"""Unified dataset loader for preprocessed DeepScene samples.

Provides random access, iteration, filtering, and visualization over
.npz / .pkl samples produced by dataset_preprocess.py.

Usage:
    from dataset_loader import DatasetLoader

    loader = DatasetLoader("datasets/processed")
    sample = loader.load_sample(0)
    loader.visualize_sample(sample, save_path="vis.png")

    for sample in loader.iterate(shuffle=True):
        ...
"""

from __future__ import annotations

import logging
import random
import re
from pathlib import Path
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

from config import DatasetConfig
from dataset_preprocess import DeepSceneSample, load_deep_scene_from_png

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Load and iterate over preprocessed DeepScene samples.

    Discovers all .npz / .pkl files under processed_dir (recursively),
    builds an index at init time, and provides random-access + streaming.
    """

    def __init__(
        self,
        processed_dir: Optional[str] = None,
        config: Optional[DatasetConfig] = None,
        sources: Optional[list[str]] = None,
    ):
        """
        Args:
            processed_dir: Root of processed samples. Overrides config if given.
            config:        DatasetConfig to read processed_dir from.
            sources:       Filter to specific datasets, e.g. ["coco", "depth"].
                           None = load all.
        """
        cfg = config or DatasetConfig()
        root = Path(processed_dir or cfg.processed_dir)

        if not root.exists():
            logger.warning("Processed dir %s does not exist — loader is empty", root)
            self._paths: list[Path] = []
        else:
            self._paths = self._discover(root, sources)

        self._paths.sort()
        logger.info("DatasetLoader: %d samples indexed from %s", len(self._paths), root)

    @staticmethod
    def _discover(root: Path, sources: Optional[list[str]]) -> list[Path]:
        legacy_ext = {".npz", ".pkl"}
        if sources:
            dirs = [root / s for s in sources if (root / s).is_dir()]
        else:
            dirs = [d for d in root.iterdir() if d.is_dir()]
            if not dirs:
                dirs = [root]

        paths: list[Path] = []
        for d in dirs:
            pngs = sorted(
                d.glob("image_*.png"),
                key=DatasetLoader._png_sort_key,
            )
            if pngs:
                paths.extend(pngs)
                continue
            for p in d.rglob("*"):
                if p.suffix.lower() in legacy_ext:
                    paths.append(p)
        paths.sort(key=DatasetLoader._path_sort_key)
        return paths

    @staticmethod
    def _png_sort_key(p: Path) -> tuple[int, int]:
        m = re.search(r"image_(\d+)", p.name)
        return (0, int(m.group(1))) if m else (1, 0)

    @staticmethod
    def _path_sort_key(p: Path) -> tuple:
        if p.suffix.lower() == ".png" and p.name.startswith("image_"):
            m = re.search(r"image_(\d+)", p.name)
            return (p.parent.name, int(m.group(1)) if m else 0)
        return (p.parent.name, p.name)

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, idx: int) -> DeepSceneSample:
        return self.load_sample(idx)

    def load_sample(self, idx: int) -> DeepSceneSample:
        """Load a single sample by index."""
        if idx < 0 or idx >= len(self._paths):
            raise IndexError(f"Index {idx} out of range (0..{len(self._paths) - 1})")
        path = self._paths[idx]
        if path.suffix.lower() == ".png":
            return load_deep_scene_from_png(path)
        return DeepSceneSample.load(path)

    def load_by_name(self, name: str) -> Optional[DeepSceneSample]:
        """Load a sample whose filename contains the given substring."""
        for p in self._paths:
            if name in p.stem:
                if p.suffix.lower() == ".png":
                    return load_deep_scene_from_png(p)
                return DeepSceneSample.load(p)
        return None

    def iterate(
        self,
        shuffle: bool = False,
        limit: Optional[int] = None,
        filter_fn: Optional[Callable[[DeepSceneSample], bool]] = None,
    ) -> Iterator[DeepSceneSample]:
        """Yield samples, optionally shuffled / limited / filtered.

        Args:
            shuffle:   Randomize iteration order.
            limit:     Stop after yielding this many samples.
            filter_fn: Predicate — only yield samples where filter_fn(sample) is True.
        """
        indices = list(range(len(self._paths)))
        if shuffle:
            random.shuffle(indices)

        yielded = 0
        for idx in indices:
            if limit is not None and yielded >= limit:
                return
            try:
                sample = self.load_sample(idx)
            except Exception as e:
                logger.warning("Skipping corrupt sample %s: %s", self._paths[idx], e)
                continue

            if filter_fn and not filter_fn(sample):
                continue

            yield sample
            yielded += 1

    def iterate_source(self, source: str, **kwargs) -> Iterator[DeepSceneSample]:
        """Iterate only samples from a specific source dataset."""
        def _filter(s: DeepSceneSample) -> bool:
            return s.metadata.get("source") == source
        return self.iterate(filter_fn=_filter, **kwargs)

    def summary(self) -> dict[str, int]:
        """Count samples per source subdirectory."""
        counts: dict[str, int] = {}
        for p in self._paths:
            source = p.parent.name
            counts[source] = counts.get(source, 0) + 1
        return counts

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def visualize_sample(
        self,
        sample: DeepSceneSample,
        *,
        save_path: Optional[str] = None,
        show: bool = False,
    ) -> np.ndarray:
        """Render a 2x2 grid: image | person_mask | scene_mask | depth.

        Returns the visualization as a BGR uint8 array.
        """
        h, w = sample.image.shape[:2]
        cell_h, cell_w = h, w

        vis = np.zeros((cell_h * 2, cell_w * 2, 3), dtype=np.uint8)

        # Top-left: RGB image
        img_bgr = cv2.cvtColor(sample.image, cv2.COLOR_RGB2BGR)
        vis[0:cell_h, 0:cell_w] = img_bgr

        # Top-right: person mask (green overlay)
        pm_vis = img_bgr.copy()
        pm = sample.person_mask > 127
        if np.any(pm):
            overlay = pm_vis.copy()
            overlay[pm] = (0, 255, 0)
            pm_vis = cv2.addWeighted(pm_vis, 0.6, overlay, 0.4, 0)
        cv2.putText(pm_vis, "person_mask", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        vis[0:cell_h, cell_w:cell_w * 2] = pm_vis

        # Bottom-left: scene mask (colorized)
        sm = sample.scene_mask
        if sm.max() > 0:
            sm_color = cv2.applyColorMap(
                (sm.astype(np.float32) / max(1, float(sm.max())) * 255).astype(np.uint8),
                cv2.COLORMAP_TAB20,
            )
        else:
            sm_color = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        cv2.putText(sm_color, "scene_mask", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        vis[cell_h:cell_h * 2, 0:cell_w] = sm_color

        # Bottom-right: depth (turbo colormap)
        depth_u8 = (np.clip(sample.depth, 0, 1) * 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
        cv2.putText(depth_color, "depth", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        vis[cell_h:cell_h * 2, cell_w:cell_w * 2] = depth_color

        # Metadata annotation
        meta = sample.metadata
        source = meta.get("source", "?")
        fname = meta.get("filename", meta.get("rgb_file", ""))
        label = f"{source}: {fname}"
        cv2.putText(vis, label, (8, cell_h * 2 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if save_path:
            cv2.imwrite(str(save_path), vis)
            logger.info("Visualization saved to %s", save_path)

        if show:
            try:
                cv2.imshow("DeepScene Sample", vis)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            except Exception:
                logger.warning("cv2.imshow not available in this environment")

        return vis

    def visualize_batch(
        self,
        indices: list[int],
        *,
        save_path: Optional[str] = None,
        cols: int = 3,
    ) -> np.ndarray:
        """Render multiple samples as a tiled grid of individual visualizations."""
        panels: list[np.ndarray] = []
        for idx in indices:
            sample = self.load_sample(idx)
            panel = self.visualize_sample(sample)
            panels.append(panel)

        if not panels:
            return np.zeros((64, 64, 3), dtype=np.uint8)

        ph, pw = panels[0].shape[:2]

        # Pad to fill the last row
        rows_needed = (len(panels) + cols - 1) // cols
        while len(panels) < rows_needed * cols:
            panels.append(np.zeros((ph, pw, 3), dtype=np.uint8))

        rows = []
        for r in range(rows_needed):
            row = np.hstack(panels[r * cols:(r + 1) * cols])
            rows.append(row)
        grid = np.vstack(rows)

        if save_path:
            cv2.imwrite(str(save_path), grid)
            logger.info("Batch visualization (%d samples) saved to %s", len(indices), save_path)

        return grid


# ===========================================================================
# Convenience filters
# ===========================================================================

def has_person(sample: DeepSceneSample) -> bool:
    """Filter: sample contains a person mask with meaningful area."""
    return int(np.count_nonzero(sample.person_mask > 127)) > 100


def has_floor(sample: DeepSceneSample) -> bool:
    """Filter: sample has floor segmentation (scene_mask == 1)."""
    return bool(np.any(sample.scene_mask == 1))


def has_depth(sample: DeepSceneSample) -> bool:
    """Filter: sample has a non-trivial depth map."""
    return float(sample.depth.max() - sample.depth.min()) > 0.05


def has_all_modalities(sample: DeepSceneSample) -> bool:
    """Filter: sample has all three — person mask, scene mask, and depth."""
    return has_person(sample) and has_floor(sample) and has_depth(sample)


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="DeepScene dataset loader")
    parser.add_argument("--dir", type=str, default="datasets/processed",
                        help="Processed dataset directory")
    parser.add_argument("--source", type=str, default=None,
                        choices=["coco", "ade20k", "depth"],
                        help="Filter to a single source")
    parser.add_argument("--visualize", type=int, nargs="*", default=None,
                        help="Visualize sample indices (e.g. --visualize 0 1 2)")
    parser.add_argument("--save", type=str, default=None,
                        help="Save visualization to path")
    parser.add_argument("--summary", action="store_true",
                        help="Print dataset summary")
    args = parser.parse_args()

    sources = [args.source] if args.source else None
    loader = DatasetLoader(processed_dir=args.dir, sources=sources)

    if args.summary:
        counts = loader.summary()
        print(f"\nDatasetLoader: {len(loader)} total samples")
        for k, v in sorted(counts.items()):
            print(f"  {k}: {v}")

    if args.visualize is not None:
        indices = args.visualize if args.visualize else [0]
        if len(indices) == 1:
            sample = loader.load_sample(indices[0])
            loader.visualize_sample(sample, save_path=args.save, show=not args.save)
        else:
            loader.visualize_batch(indices, save_path=args.save or "batch_vis.png")
