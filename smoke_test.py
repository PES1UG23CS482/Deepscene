#!/usr/bin/env python3
"""Fast import / sanity check for CI or after edits.

Does not load SAM or diffusion weights.

Usage:
    python smoke_test.py
"""

from __future__ import annotations


def main() -> None:
    import config  # noqa: F401
    import depth  # noqa: F401
    import evaluation  # noqa: F401
    import generation  # noqa: F401
    import pipeline  # noqa: F401
    import segmentation  # noqa: F401
    import semantic_scene  # noqa: F401

    c = config.PipelineConfig()
    config.apply_runtime_profile(c)
    assert c.runtime_profile in ("fast", "balanced", "max_quality")
    print("smoke_test: OK")


if __name__ == "__main__":
    main()
