# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Regenerate optional before/after images for preprocessor docs pages.

Runs selected samples with elevated show_image_level and copies debug frames
into docs/assets/preprocessors/. Pages link these when present; CI does not
require the images (coverage tests only check sample paths and page presence).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "preprocessors"

# sample relative path → processor name used in the filename
SAMPLES: list[tuple[str, str]] = [
    ("samples/1-mobile-camera", "CropOnMarkers"),
    ("samples/community/UPSC-mock", "CropPage"),
    ("samples/3-answer-key/bonus-marking", "GaussianBlur"),
    ("samples/2-omr-marker", "AutoRotate"),
    ("samples/community/JoyChopra1298", "Contrast"),
    ("samples/experimental/3-feature-based-alignment", "FeatureBasedAlignment"),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for sample, processor in SAMPLES:
        dest_dir = ROOT / "outputs" / "docs-preprocessors" / Path(sample).name
        cmd = [
            "uv",
            "run",
            "main.py",
            "-i",
            sample,
            "-o",
            str(dest_dir),
        ]
        print("Running", " ".join(cmd))
        subprocess.run(cmd, cwd=ROOT, check=False)
        # Best-effort: copy any CheckedOMRs preview if present
        checked = list(dest_dir.rglob("*.jpg")) + list(dest_dir.rglob("*.png"))
        if not checked:
            print(f"  no images for {processor}")
            continue
        target = OUT / f"{processor}-after.jpg"
        shutil.copy2(checked[0], target)
        print(f"  wrote {target.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
