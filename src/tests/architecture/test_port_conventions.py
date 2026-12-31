# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from src.tests.architecture.port_conventions import (
    PORT_SCOPE_MODULES,
    PORT_SCOPE_RATCHET,
    RULE_BARE_CONTAINER,
    RULE_BARE_TRUTHINESS,
    RULE_BRANCH_SCOPE,
    RULE_DISABLED_CALL,
    RULE_DISTINCT_UNPACK,
    RULE_IN_OPERATOR,
    RULE_KEYWORD_ARGUMENT,
    RULE_LOGGING,
    RULE_OPENCV_SURFACE,
    RULE_PORT_CLASS,
    RULE_PURE_DRAWING,
    RULE_SORTED_KEY,
    RULE_SUBSCRIPT,
    RULE_TUPLE_LITERAL,
    RULE_TUPLE_RETURN,
    RULE_TYPE_ALIAS,
    RULE_TYPE_CHECKING_BLOCK,
    RULE_UNREGISTERED_CALL,
    collect_port_scope_violations,
    find_port_violations,
)

REPO_ROOT = Path()


def test_port_scope_modules_follow_conventions() -> None:
    report = collect_port_scope_violations(REPO_ROOT)
    lines = [
        f"{path}: {violation}"
        for path, violations in report.items()
        for violation in violations
    ]
    assert not lines, "port-scope convention violations:\n" + "\n".join(lines)


@pytest.mark.parametrize(
    ("snippet", "rule", "reason_fragment"),
    [
        (
            "import numpy as np\n\ndef f(xs):\n    return np.std(xs)\n",
            RULE_DISABLED_CALL,
            "use statistics.pstdev",
        ),
        (
            "import numpy as np\n\ndef f(xs):\n    return np.mean(xs)\n",
            RULE_DISABLED_CALL,
            "use statistics.fmean",
        ),
        (
            "import numpy as np\n\ndef f():\n    return np.ones((5, 5))\n",
            RULE_OPENCV_SURFACE,
            "outside the shim surface",
        ),
        (
            "import cv2\n\ndef f(path):\n    return cv2.imread(path)\n",
            RULE_OPENCV_SURFACE,
            "cv2.imread",
        ),
        (
            "import cv2\n\ndef f(img):\n    return cv2.typing.MatLike\n",
            RULE_OPENCV_SURFACE,
            "cv2.typing",
        ),
        (
            "import cv2\n\ndef f(img):\n    return cv2.resize(img, (5, 5))\n",
            RULE_TUPLE_LITERAL,
            "use a list",
        ),
        (
            "def f(xs):\n    first, _, _ = xs\n    return first\n",
            RULE_DISTINCT_UNPACK,
            "repeated name",
        ),
        (
            "import shapely\n\ndef f(xs):\n    return shapely.buffer(xs)\n",
            RULE_UNREGISTERED_CALL,
            "not registered",
        ),
        (
            "def f(xs):\n    return sorted(xs)\n",
            RULE_SORTED_KEY,
            "key=",
        ),
        (
            "def f(a):\n    return a, a + 1\n",
            RULE_TUPLE_RETURN,
            "dataclass",
        ),
        (
            "def f(c):\n    if c:\n        r = 1\n    else:\n        r = 2\n    return r\n",
            RULE_BRANCH_SCOPE,
            "'r'",
        ),
        (
            "def f(xs):\n    for x in xs:\n        last = x\n    return last\n",
            RULE_BRANCH_SCOPE,
            "'last'",
        ),
        (
            "def f(x, xs):\n    return x in xs\n",
            RULE_IN_OPERATOR,
            "swaps its arguments",
        ),
        (
            "def f(xs):\n    if xs:\n        return 1\n    return 0\n",
            RULE_BARE_TRUTHINESS,
            "compare explicitly",
        ),
        (
            "def f(a):\n    return g(a, min_jump=1)\n",
            RULE_KEYWORD_ARGUMENT,
            "pass positionally",
        ),
        (
            "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    import os\n",
            RULE_TYPE_CHECKING_BLOCK,
            "module level",
        ),
        (
            "def f(xs):\n    return xs[0]\n",
            RULE_SUBSCRIPT,
            "slice or iterate",
        ),
        (
            "import cv2\n\ndef f(xs):\n    return cv2.countNonZero(xs)\n",
            RULE_PURE_DRAWING,
            "no OpenCV",
        ),
        (
            "from src.algorithm.template.layout.drawing_helpers import f\n",
            RULE_PURE_DRAWING,
            "no OpenCV",
        ),
        (
            "class Holder:\n    def __init__(self):\n        self.drawing = None\n",
            RULE_PURE_DRAWING,
            "wrap the object",
        ),
        (
            "Point = tuple[float, float]\n\ndef f(p: Point):\n    return p\n",
            RULE_TYPE_ALIAS,
            "inline",
        ),
        (
            "def f(xs: list) -> list:\n    return xs\n",
            RULE_BARE_CONTAINER,
            "element type",
        ),
        (
            "import logging\n\ndef f(x):\n    logging.info(x)\n    return x\n",
            RULE_LOGGING,
            "diagnostics",
        ),
        (
            "from src.utils.logger import logger\n\ndef f(x):\n    logger.warning(x)\n    return x\n",
            RULE_LOGGING,
            "diagnostics",
        ),
    ],
)
def test_bad_snippet_is_reported(snippet: str, rule: str, reason_fragment: str) -> None:
    violations = find_port_violations(
        textwrap.dedent(snippet), pure=rule == RULE_PURE_DRAWING
    )
    matches = [v for v in violations if v.rule == rule]
    assert matches, f"expected a {rule} violation for: {snippet!r}"
    assert any(reason_fragment in v.message for v in matches)
    # Every message names a concrete fix, so a developer can act without reading the rule source.
    assert all("Fix:" in v.message for v in matches), [v.message for v in matches]


def test_shim_surface_calls_pass_and_numpy_array_needs_positional_dtype() -> None:
    snippet = textwrap.dedent(
        """
        import cv2
        import numpy as np


        def f(points):
            array = np.array(points, np.float32)
            return cv2.getPerspectiveTransform(array, array)
        """
    )
    assert find_port_violations(snippet) == []


def test_pure_class_without_drawing_passes() -> None:
    snippet = "class Holder:\n    def __init__(self):\n        self.value = 1\n"
    drawing = [
        v
        for v in find_port_violations(snippet, pure=True)
        if v.rule == RULE_PURE_DRAWING
    ]
    assert drawing == []


def test_conforming_pure_snippet_passes() -> None:
    snippet = textwrap.dedent(
        """
        import statistics
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Result:
            threshold: float
            max_jump: float

        def summarize(values, no_outliers: bool):
            ordered = sorted(values, key=lambda value: value)
            if no_outliers:
                return Result(0.0, 0.0)
            threshold = statistics.fmean(ordered)
            max_jump = max(ordered) - min(ordered)
            return Result(threshold, max_jump)
        """
    )
    assert find_port_violations(snippet, pure=True) == []


def test_every_generated_module_is_convention_checked() -> None:
    manifest = json.loads((REPO_ROOT / "ts" / "port_modules.json").read_text("utf-8"))
    checked = {*PORT_SCOPE_MODULES, *PORT_SCOPE_RATCHET}
    unchecked = [
        entry["python"]
        for entry in manifest["modules"]
        if entry["python"] not in checked
    ]
    assert not unchecked, (
        f"generated modules missing from PORT_SCOPE_MODULES: {unchecked}"
    )


@pytest.mark.parametrize(
    ("snippet", "reason_fragment"),
    [
        (
            "class Holder:\n    def __init__(self, v):\n        self.v = v\n",
            "frozen dataclass",
        ),
        (
            """
            from dataclasses import dataclass

            @dataclass(frozen=True)
            class Box:
                v: int

                def double(self):
                    return self.v * 2
            """,
            "no methods",
        ),
        (
            """
            from dataclasses import dataclass

            class Base:
                v: int = 0

            @dataclass(frozen=True)
            class Child(Base):
                w: int = 0
            """,
            "no base classes",
        ),
    ],
)
def test_port_class_must_be_a_frozen_fields_only_dataclass(
    snippet: str, reason_fragment: str
) -> None:
    violations = find_port_violations(textwrap.dedent(snippet))
    matches = [v for v in violations if v.rule == RULE_PORT_CLASS]
    assert matches, f"expected a port-class violation for: {snippet!r}"
    assert any(reason_fragment in v.message for v in matches)


def test_frozen_fields_only_dataclass_passes() -> None:
    snippet = textwrap.dedent(
        """
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Options:
            low: int
            high: int = 115
        """
    )
    assert not [v for v in find_port_violations(snippet) if v.rule == RULE_PORT_CLASS]


def test_ratchet_modules_do_not_add_violations() -> None:
    grown = []
    for relative, allowed in PORT_SCOPE_RATCHET.items():
        found = find_port_violations(
            (REPO_ROOT / relative).read_text(encoding="utf-8"), pure=True
        )
        if len(found) > allowed:
            grown.append(f"{relative}: {len(found)} > {allowed}")
    assert not grown, "port-rule violations grew (fix them, do not add): " + "; ".join(
        grown
    )


def test_class_base_subscript_is_a_type_expression_not_index_access():
    snippet = "class Child(Base[int]):\n    pass\n"
    assert not [v for v in find_port_violations(snippet) if v.rule == RULE_SUBSCRIPT]


def test_flatten_target_is_exempt_from_port_class_rule():
    snippet = "class Probe:\n    def run(self, v: int) -> None:\n        self.v = v\n"
    assert [v for v in find_port_violations(snippet) if v.rule == RULE_PORT_CLASS]
    assert not [
        v
        for v in find_port_violations(snippet, flatten_targets=frozenset({"Probe"}))
        if v.rule == RULE_PORT_CLASS
    ]
