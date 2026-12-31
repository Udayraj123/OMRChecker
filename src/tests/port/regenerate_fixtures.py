# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Regenerates every generated TS fixture from Python (the oracle).

Run with `uv run python -m src.tests.port.regenerate_fixtures`, or let `npm test` do it when a
generated file is missing (ts/scripts/ensure_fixtures.mjs). The list of generated files is
ts/fixtures/generated.json; the run fails if one of them is still missing afterwards.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TS_ROOT = REPO_ROOT / "ts"
FIXTURES = TS_ROOT / "fixtures"
SAMPLES = REPO_ROOT / "samples" / "3-answer-key"
EXPLANATIONS = FIXTURES / "oracle" / "explanations"
MANIFEST = FIXTURES / "generated.json"
FINGERPRINT = FIXTURES / ".source_fingerprint"

# The committed threshold recording must stay small; it was 38 MB before image-valued calls were dropped.
RECORDING_BUDGET_BYTES = 6_000_000

# (sample folder, name of the explanation file in the TS tests). The Python run writes
# Evaluations/<sheet stem>.csv, which is copied as <sample folder>-<stem>.csv.
EXPLANATION_SAMPLES = [
    "bonus-marking",
    "using-image-grouping",
    "weighted-answers",
    "using-csv",
]

# Fixtures that tests write only when OMR_REGEN_PORT_FIXTURES=1 is set.
PYTEST_REGEN_FILES = [
    "src/tests/port/test_contrast_stretch_fixture.py",
    "src/tests/port/test_crop_page_options_fixture.py",
    "src/tests/port/test_custom_markers_fixture.py",
    "src/tests/port/test_statistics_pstdev_fixture.py",
]


def _compress_fixture(path: Path) -> None:
    """Stores a large recording as a deterministic .gz (mtime fixed) and removes the plain file."""
    with (
        path.open("rb") as source,
        path.with_name(path.name + ".gz").open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as target,
    ):
        shutil.copyfileobj(source, target)
    path.unlink()


def _write_python_fixtures() -> None:
    from src.tests.port.bgr_colour_fixture import (  # noqa: PLC0415
        write_fixture as write_bgr_colour_fixture,
    )
    from src.tests.port.contour_arc_fixture import (  # noqa: PLC0415
        write_fixture as write_contour_arc_fixture,
    )
    from src.tests.port.corner_geometry_fixture import (  # noqa: PLC0415
        write_fixture as write_corner_fixture,
    )
    from src.tests.port.crop_page_error_fixture import (  # noqa: PLC0415
        write_fixture as write_crop_error_fixture,
    )
    from src.tests.port.field_op_projections_fixture import (  # noqa: PLC0415
        write_fixture as write_field_op_projections_fixture,
    )
    from src.tests.port.field_string_fixture import (  # noqa: PLC0415
        write_fixture as write_field_string_fixture,
    )
    from src.tests.port.image_ops_fixture import (  # noqa: PLC0415
        write_fixture as write_image_ops_fixture,
    )
    from src.tests.port.output_columns_fixture import (  # noqa: PLC0415
        write_fixture as write_output_columns_fixture,
    )
    from src.tests.port.pandas_csv_fixture import (  # noqa: PLC0415
        write_fixture as write_pandas_csv_fixture,
    )
    from src.tests.port.question_scoring_fixture import (  # noqa: PLC0415
        write_fixture as write_question_scoring_fixture,
    )
    from src.tests.port.sample1_chain_fixture import (  # noqa: PLC0415
        write_fixture as write_chain_fixture,
    )
    from src.tests.port.sheet_scoring_fixture import (  # noqa: PLC0415
        write_fixture as write_sheet_scoring_fixture,
    )
    from src.tests.port.template_schema_fixture import (  # noqa: PLC0415
        write_fixture as write_schema_fixture,
    )
    from src.tests.port.test_field_dispatch import (  # noqa: PLC0415
        write_fixture as write_dispatch_fixture,
    )
    from src.tests.port.test_layout_geometry import (  # noqa: PLC0415
        write_fixture as write_geometry_fixture,
    )
    from src.tests.port.test_runtime_cases import (  # noqa: PLC0415
        write_fixture as write_runtime_fixture,
    )
    from src.tests.port.test_threshold_synthetic import (  # noqa: PLC0415
        write_fixture as write_synthetic_fixture,
    )
    from src.tests.port.threshold_plot_fixture import (  # noqa: PLC0415
        write_fixture as write_threshold_plot_fixture,
    )
    from src.tests.port.two_lines_fixture import (  # noqa: PLC0415
        write_fixture as write_two_lines_fixture,
    )

    write_chain_fixture()
    write_two_lines_fixture()
    write_corner_fixture()
    write_contour_arc_fixture()
    write_image_ops_fixture()
    write_field_string_fixture()
    write_output_columns_fixture()
    write_question_scoring_fixture()
    write_sheet_scoring_fixture()
    write_crop_error_fixture()
    write_schema_fixture()
    write_dispatch_fixture()
    write_geometry_fixture()
    write_runtime_fixture()
    write_synthetic_fixture()
    write_pandas_csv_fixture()
    write_bgr_colour_fixture()
    write_threshold_plot_fixture()
    write_field_op_projections_fixture()


def _write_pytest_fixtures() -> None:
    environment = {**os.environ, "OMR_REGEN_PORT_FIXTURES": "1"}
    completed = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "pytest",
            *PYTEST_REGEN_FILES,
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _write_threshold_recording() -> None:
    recording = FIXTURES / "threshold_calls.jsonl"
    recording.unlink(missing_ok=True)
    environment = {
        **os.environ,
        "OMR_TS_RECORD": str(recording),
        "OMR_CHECKER_CONTAINER": "true",
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "src/tests/test_all_samples.py",
            "-q",
            "-p",
            "src.tests.port.threshold_recorder",
            "-p",
            "no:cacheprovider",
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    for name in ("threshold_calls.jsonl", "threshold_synthetic.jsonl"):
        _compress_fixture(FIXTURES / name)
    compressed = FIXTURES / "threshold_calls.jsonl.gz"
    assert compressed.stat().st_size < RECORDING_BUDGET_BYTES, (
        f"threshold recording is {compressed.stat().st_size} bytes; "
        "check for newly recorded image-valued functions"
    )


def _run_sample_with_explanations(sample: str, scratch: Path) -> Path:
    """Runs main.py on a copy of one sample with should_export_explanation_csv on; returns the output folder."""
    copy = scratch / sample
    shutil.copytree(SAMPLES / sample, copy)
    evaluation_path = copy / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    evaluation["outputs_configuration"] = {"should_export_explanation_csv": True}
    evaluation_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    output = scratch / f"{sample}-out"
    environment = {**os.environ, "OMR_CHECKER_CONTAINER": "true"}
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "main.py", "-i", str(copy), "-o", str(output)],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return output


def _write_explanation_oracles() -> None:
    EXPLANATIONS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch_name:
        scratch = Path(scratch_name)
        for sample in EXPLANATION_SAMPLES:
            output = _run_sample_with_explanations(sample, scratch)
            for evaluation_csv in sorted(output.rglob("Evaluations/*.csv")):
                target = EXPLANATIONS / f"{sample}-{evaluation_csv.stem}.csv"
                shutil.copyfile(evaluation_csv, target)


def generated_paths() -> list[Path]:
    """Every file this module produces, from the manifest the TS side also reads."""
    names = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [TS_ROOT / name for name in names]


def source_fingerprint(root: Path = REPO_ROOT) -> str:
    """Digest of every input the fixtures are built from: Python sources, manifests, sample inputs."""
    inputs = [
        *sorted((root / "src").rglob("*.py")),
        root / "ts" / "port_modules.json",
        root / "ts" / "fixtures" / "generated.json",
        *sorted(
            p for p in (root / "samples" / "3-answer-key").rglob("*") if p.is_file()
        ),
    ]
    digest = hashlib.sha256()
    for path in inputs:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def fixtures_are_fresh() -> bool:
    """True when every generated file exists and was built from the current inputs."""
    if not FINGERPRINT.exists():
        return False
    if FINGERPRINT.read_text(encoding="utf-8") != source_fingerprint():
        return False
    return all(path.exists() for path in generated_paths())


def regenerate_all() -> None:
    fingerprint = source_fingerprint()
    _write_python_fixtures()
    _write_pytest_fixtures()
    _write_threshold_recording()
    _write_explanation_oracles()
    missing = [str(path) for path in generated_paths() if not path.exists()]
    assert not missing, f"generated fixtures still missing: {missing}"
    FINGERPRINT.write_text(fingerprint, encoding="utf-8")


def ensure_fixtures() -> bool:
    """Regenerates only when the fixtures are stale; returns True when it regenerated."""
    if fixtures_are_fresh():
        return False
    regenerate_all()
    return True


if __name__ == "__main__":
    if "--if-stale" in sys.argv:
        ensure_fixtures()
    else:
        regenerate_all()
