# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path
from typing import TYPE_CHECKING

from src.algorithm.template.detection.base.detection import FieldDetection
from src.algorithm.template.detection.base.detection_pass import FieldTypeDetectionPass
from src.algorithm.template.detection.base.estimate import FieldTypeRunEstimate
from src.algorithm.template.detection.base.file_runner import FieldTypeFileLevelRunner
from src.algorithm.template.detection.base.interpretation import FieldInterpretation
from src.algorithm.template.detection.base.interpretation_drawing import (
    FieldInterpretationDrawing,
)
from src.algorithm.template.detection.base.interpretation_pass import (
    FieldTypeInterpretationPass,
)
from src.algorithm.template.detection.base.metrics import FieldTypeMetrics
from src.algorithm.template.detection.template_file_runner import TemplateFileRunner
from src.algorithm.template.layout.field.base import Field
from src.algorithm.template.layout.field_block.base import FieldBlock
from src.processors.constants import FIELD_DETECTION_TYPES_IN_ORDER, FieldDetectionType
from src.schemas.template_schema import _common_field_block_properties

if TYPE_CHECKING:
    from collections.abc import Iterable
    from types import ModuleType

DETECTION_PACKAGE_ROOT = Path("src/algorithm/template/detection")

FIELD_DETECTION_TYPE_TO_PACKAGE: dict[str, str] = {
    FieldDetectionType.BUBBLES_THRESHOLD: "bubbles_threshold",
    FieldDetectionType.OCR: "ocr",
    FieldDetectionType.BARCODE_QR: "barcode",
}

REQUIRED_PLUGIN_MODULES: tuple[str, ...] = (
    "file_runner",
    "detection_pass",
    "detection",
    "interpretation_pass",
    "interpretation",
    "interpretation_drawing",
    "estimate",
    "metrics",
)

CONTRACT_MODULE_TO_BASE: dict[str, type] = {
    "estimate": FieldTypeRunEstimate,
    "metrics": FieldTypeMetrics,
    "file_runner": FieldTypeFileLevelRunner,
    "detection_pass": FieldTypeDetectionPass,
    "interpretation_pass": FieldTypeInterpretationPass,
    "detection": FieldDetection,
    "interpretation": FieldInterpretation,
    "interpretation_drawing": FieldInterpretationDrawing,
}

ALLOWLISTED_METHOD_VERBS: frozenset[str] = frozenset(
    {
        "initialize",
        "get",
        "run",
        "update",
        "insert",
        "read",
        "compute",
        "calculate",
        "build",
        "create",
        "process",
        "apply",
        "validate",
        "export",
        "estimate",
        "parse",
        "load",
        "save",
        "write",
        "draw",
        "show",
        "close",
        "setup",
        "generate",
        "collect",
        "merge",
        "reset",
        "clear",
        "append",
        "set",
        "has",
        "is",
        "render",
        "match",
        "score",
        "resolve",
        "finalize",
        "prepare",
        "normalize",
        "transform",
        "warp",
        "crop",
        "resize",
        "convert",
        "extract",
        "check",
        "ensure",
        "open",
        "find",
        "sort",
        "format",
        "join",
        "split",
        "copy",
        "move",
        "delete",
        "register",
        "lookup",
        "bind",
        "start",
        "stop",
        "wait",
        "handle",
        "dump",
        "encode",
        "decode",
        "visit",
        "accept",
        "populate",
        "attach",
        "detach",
        "configure",
        "select",
        "filter",
        "map",
        "reduce",
        "aggregate",
        "summarize",
        "plot",
        "paint",
        "mark",
        "scan",
        "detect",
        "interpret",
        "align",
        "evaluate",
        "grade",
        "finish",
        "add",
        "exclude",
        "remove",
        "fill",
        "clean",
        "pad",
        "clip",
        "overlay",
        "adjust",
        "shift",
        "subtract",
        "order",
        "remap",
        # Event callbacks, e.g. on_mouse
        "on",
    }
)

ALLOWLISTED_SERIALIZER_NAMES: frozenset[str] = frozenset(
    {"to_json", "to_dict", "to_csv_str"}
)

SOURCE_TREE_ROOT = Path("src")
SOURCE_TREE_EXCLUDED_PARTS: frozenset[str] = frozenset({"tests", "node_modules"})
NAMING_BASELINE_PATH = Path(__file__).with_name("naming_baseline.txt")

_CAMEL_SPLIT = re.compile(
    r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+",
)


def plugin_package_path(package_name: str, root: Path = DETECTION_PACKAGE_ROOT) -> Path:
    return root / package_name


def collect_plugin_layout_violations(
    package_name: str,
    *,
    root: Path = DETECTION_PACKAGE_ROOT,
    required_modules: Iterable[str] = REQUIRED_PLUGIN_MODULES,
) -> list[str]:
    package_dir = plugin_package_path(package_name, root)
    violations: list[str] = []
    if not package_dir.is_dir():
        return [f"missing plugin package directory: {package_dir}"]
    for module_name in required_modules:
        module_path = package_dir / f"{module_name}.py"
        if not module_path.is_file():
            violations.append(
                f"{package_name}: missing required module file {module_path.name}"
            )
    return violations


def _public_classes_in_module(module: ModuleType) -> list[type]:
    classes: list[type] = []
    for _name, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ != module.__name__:
            continue
        if _name.startswith("_"):
            continue
        classes.append(obj)
    return classes


def collect_contract_violations(
    package_name: str,
    *,
    import_prefix: str = "src.algorithm.template.detection",
) -> list[str]:
    violations: list[str] = []
    for module_stem, required_base in CONTRACT_MODULE_TO_BASE.items():
        module_path = f"{import_prefix}.{package_name}.{module_stem}"
        try:
            module = importlib.import_module(module_path)
        except (ImportError, ModuleNotFoundError, AttributeError) as exc:
            violations.append(f"{package_name}.{module_stem}: import failed: {exc}")
            continue
        matching = [
            cls
            for cls in _public_classes_in_module(module)
            if issubclass(cls, required_base) and cls is not required_base
        ]
        if not matching:
            violations.append(
                f"{package_name}.{module_stem}: no public subclass of "
                f"{required_base.__name__}"
            )
    return violations


def camel_case_word_count(name: str) -> int:
    return len(_CAMEL_SPLIT.findall(name))


def snake_case_word_count(name: str) -> int:
    return len([part for part in name.split("_") if part])


def method_starts_with_allowlisted_verb(method_name: str) -> bool:
    if method_name in ALLOWLISTED_SERIALIZER_NAMES:
        return True
    head = method_name.split("_", maxsplit=1)[0]
    return head in ALLOWLISTED_METHOD_VERBS


def is_property_method(function_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        isinstance(decorator, ast.Name) and decorator.id == "property"
        for decorator in function_node.decorator_list
    )


def collect_class_naming_violations(
    class_node: ast.ClassDef, source_label: str
) -> list[str]:
    violations: list[str] = []
    if camel_case_word_count(class_node.name) < 2:
        violations.append(
            f"{source_label}: class {class_node.name!r} must be ≥2 CamelCase words"
        )
    for item in class_node.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if item.name.startswith("_") or is_property_method(item):
            continue
        qualified_name = f"{class_node.name}.{item.name}"
        if snake_case_word_count(item.name) < 2:
            violations.append(
                f"{source_label}: method {qualified_name} must be ≥2 words"
            )
        elif not method_starts_with_allowlisted_verb(item.name):
            violations.append(
                f"{source_label}: method {qualified_name} "
                f"must start with an allowlisted verb"
            )
    return violations


def collect_naming_violations_from_source(
    source: str,
    *,
    source_label: str,
) -> list[str]:
    """AST-scan public classes/methods/constants for naming conventions."""
    tree = ast.parse(source)
    violations: list[str] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            violations.extend(collect_class_naming_violations(node, source_label))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    continue
                name = target.id
                if name.startswith("_") or not name.isupper():
                    continue
                if snake_case_word_count(name) < 2 and len(name) <= 1:
                    violations.append(
                        f"{source_label}: constant {name!r} must not be single-letter"
                    )
                elif snake_case_word_count(name) < 2:
                    violations.append(
                        f"{source_label}: constant {name!r} must be ≥2 UPPER_SNAKE words"
                    )
    return violations


def collect_plugin_naming_violations(
    package_name: str,
    *,
    root: Path = DETECTION_PACKAGE_ROOT,
) -> list[str]:
    package_dir = plugin_package_path(package_name, root)
    violations: list[str] = []
    if not package_dir.is_dir():
        return [f"missing plugin package directory: {package_dir}"]
    for module_stem in REQUIRED_PLUGIN_MODULES:
        module_path = package_dir / f"{module_stem}.py"
        if not module_path.is_file():
            continue
        source = module_path.read_text(encoding="utf-8")
        violations.extend(
            collect_naming_violations_from_source(
                source, source_label=f"{package_name}/{module_stem}.py"
            )
        )
    return violations


def collect_source_tree_naming_violations(
    root: Path = SOURCE_TREE_ROOT,
) -> list[str]:
    violations: list[str] = []
    for module_path in sorted(root.rglob("*.py")):
        relative_parts = module_path.relative_to(root).parts
        if SOURCE_TREE_EXCLUDED_PARTS.intersection(relative_parts):
            continue
        violations.extend(
            collect_naming_violations_from_source(
                module_path.read_text(encoding="utf-8"),
                source_label=module_path.as_posix(),
            )
        )
    return violations


def read_naming_baseline(path: Path = NAMING_BASELINE_PATH) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line for line in lines if line and not line.startswith("#")}


FIELD_TYPE_PROVIDER_REGISTRIES: dict[str, type] = {
    "field_detection_type_to_run_estimate": FieldTypeRunEstimate,
    "field_detection_type_to_metrics": FieldTypeMetrics,
}


def collect_provider_registry_violations(ordered: list[str]) -> list[str]:
    violations: list[str] = []
    for registry_name, provider_base in FIELD_TYPE_PROVIDER_REGISTRIES.items():
        registry = getattr(TemplateFileRunner, registry_name)
        if sorted(registry.keys()) != sorted(ordered):
            violations.append(
                f"TemplateFileRunner.{registry_name} keys != FIELD_DETECTION_TYPES_IN_ORDER"
            )
        violations.extend(
            f"{registry_name}[{field_detection_type}] must subclass "
            f"{provider_base.__name__}"
            for field_detection_type, provider_cls in registry.items()
            if not issubclass(provider_cls, provider_base)
        )
    return violations


def collect_registry_parity_violations() -> list[str]:
    violations: list[str] = []
    ordered = list(FIELD_DETECTION_TYPES_IN_ORDER)
    mapped = list(FIELD_DETECTION_TYPE_TO_PACKAGE.keys())

    if ordered != mapped:
        missing_map = sorted(set(ordered) - set(mapped))
        extra_map = sorted(set(mapped) - set(ordered))
        if missing_map:
            violations.append(f"package map missing types: {missing_map}")
        if extra_map:
            violations.append(f"package map has unknown types: {extra_map}")

    schema_enum = _common_field_block_properties["fieldDetectionType"]["enum"]
    if list(schema_enum) != ordered:
        violations.append(
            "template schema fieldDetectionType enum != FIELD_DETECTION_TYPES_IN_ORDER"
        )

    runner_keys = list(TemplateFileRunner.field_detection_type_to_runner.keys())
    if sorted(runner_keys) != sorted(ordered):
        violations.append(
            "TemplateFileRunner.field_detection_type_to_runner keys != "
            "FIELD_DETECTION_TYPES_IN_ORDER"
        )

    violations.extend(collect_provider_registry_violations(ordered))

    layout_keys = list(FieldBlock.field_detection_type_to_field_class.keys())
    if sorted(layout_keys) != sorted(ordered):
        violations.append(
            "FieldBlock.field_detection_type_to_field_class keys != "
            "FIELD_DETECTION_TYPES_IN_ORDER"
        )

    for field_detection_type in ordered:
        field_cls = FieldBlock.field_detection_type_to_field_class[field_detection_type]
        if not issubclass(field_cls, Field):
            violations.append(
                f"layout field class for {field_detection_type} must subclass Field"
            )
        runner_cls = TemplateFileRunner.field_detection_type_to_runner[
            field_detection_type
        ]
        if not issubclass(runner_cls, FieldTypeFileLevelRunner):
            violations.append(
                f"runner for {field_detection_type} must subclass FieldTypeFileLevelRunner"
            )
        package_name = FIELD_DETECTION_TYPE_TO_PACKAGE[field_detection_type]
        violations.extend(collect_plugin_layout_violations(package_name))

    return violations
