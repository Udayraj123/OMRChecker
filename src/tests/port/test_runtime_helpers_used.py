# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The runtime and the registry must agree in both directions.

Forward: test_registered_calls.py (every registered counterpart exists). This module checks
the reverse: what generated code imports is registered or a named Python builtin, every
registered helper is used, and every runtime export has a consumer outside the tests.
"""

from __future__ import annotations

import re
from pathlib import Path

from src.tests.architecture.port_conventions import REGISTERED_CALLS

TS_SRC = Path(__file__).resolve().parents[3] / "ts" / "src"
RUNTIME_FILE = TS_SRC / "runtime" / "py_runtime.ts"

# Names python2ts emits for Python builtins and operators, with no registry entry of their own.
# Their semantics live in py_runtime.ts; the forward test and the replay fixtures cover them.
BUILTIN_HELPERS = frozenset(
    {
        "Sequence",
        "abs",
        "dict",
        "enumerate",
        "floorDiv",
        "iter",
        "len",
        "max",
        "min",
        "ord",
        "pow",
        "range",
        "repr",
        "slice",
        "sorted",
        "str",
        "zip",
    }
)
RUNTIME_IMPORT = re.compile(r'import (?:type )?\{([^}]*)\} from "[^"]*py_runtime\.js"')
RUNTIME_REFERENCE = re.compile(r"^py_runtime\.(\w+)")


def _generated_files() -> list[Path]:
    return sorted(TS_SRC.rglob("*.gen.ts"))


def _runtime_exports() -> set[str]:
    source = RUNTIME_FILE.read_text(encoding="utf-8")
    return set(
        re.findall(r"^export (?:function|class|type|const) (\w+)", source, re.MULTILINE)
    )


def _generated_runtime_imports() -> set[str]:
    names: set[str] = set()
    for path in _generated_files():
        for match in RUNTIME_IMPORT.finditer(path.read_text(encoding="utf-8")):
            names.update(
                name.strip() for name in match.group(1).split(",") if name.strip()
            )
    return names


def _registered_heads() -> set[str]:
    heads: set[str] = set()
    for counterpart in REGISTERED_CALLS.values():
        reference = RUNTIME_REFERENCE.match(counterpart)
        if reference is not None:
            heads.add(reference.group(1))
    return heads


def test_generated_runtime_imports_are_registered_or_builtin() -> None:
    allowed = _registered_heads() | BUILTIN_HELPERS
    unregistered = sorted(_generated_runtime_imports() - allowed)
    assert unregistered == [], (
        "generated code imports runtime helpers with no registry entry or builtin "
        f"allowance: {unregistered}"
    )


def test_every_registered_helper_is_used_by_generated_code() -> None:
    imported = _generated_runtime_imports()
    unused = sorted((_registered_heads() & _runtime_exports()) - imported)
    assert unused == [], f"registered helpers no generated module uses: {unused}"


def test_every_runtime_export_has_a_consumer_outside_the_tests() -> None:
    consumers = [
        path
        for path in TS_SRC.rglob("*.ts")
        if path != RUNTIME_FILE and not path.name.endswith(".test.ts")
    ]
    text_by_path = {path: path.read_text(encoding="utf-8") for path in consumers}
    runtime_text = RUNTIME_FILE.read_text(encoding="utf-8")
    unused: list[str] = []
    for name in sorted(_runtime_exports()):
        # A real use is a call or an import from the runtime, not a word in a comment.
        call = re.compile(rf"(?<![\w.]){name}\(")
        imported = re.compile(
            rf"import\s*(?:type\s*)?\{{[^}}]*\b{name}\b[^}}]*\}}\s*from", re.DOTALL
        )
        used_elsewhere = any(
            call.search(text) or imported.search(text) for text in text_by_path.values()
        )
        # Used by another export of the runtime (a call, not its own definition).
        used_inside = len(call.findall(runtime_text)) > 0
        if not used_elsewhere and not used_inside:
            unused.append(name)
    assert unused == [], (
        f"runtime exports with no consumer (remove or use them): {unused}"
    )
