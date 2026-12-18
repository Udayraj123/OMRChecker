# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Flatten a class and its base chain into one class, for the TypeScript generator.

The generator (ts/scripts/generate.mjs) feeds python2ts one module per port target. python2ts
cannot emit inheritance, drops method annotations and cannot type instance fields, so this pass
runs first on a copy of the source: it merges base members, inlines `super().__init__(...)`,
substitutes generic type arguments and writes a JSON sidecar with the signatures and field types.
The Python source is never changed.

Conventions enforced here (refusals name the rule):
- a base must be in the same set of sources (outside the port scope is refused);
- dunder methods other than `__init__` must be excluded explicitly (builtins call them, TypeScript
  does not);
- every instance field must be assigned in the flattened `__init__`;
- `*args`/`**kwargs` forwarding through `super().__init__` is refused.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, override

if TYPE_CHECKING:
    from collections.abc import Iterable

OVERRIDE_DECORATORS = {"override"}
OUTPUT_ONLY_DECORATORS = {"abstractmethod"}


class FlattenError(Exception):
    """A convention or shape the flattener does not accept."""


def refuse(message: str) -> NoReturn:
    raise FlattenError(message)


@dataclass
class FlatClass:
    """The merged members of one class, before annotations are stripped."""

    name: str
    methods: dict[str, ast.FunctionDef] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    fields: dict[str, str] = field(default_factory=dict)


def load_classes(paths: Iterable[str | Path]) -> dict[str, ast.ClassDef]:
    classes: dict[str, ast.ClassDef] = {}
    for path in paths:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                if node.name in classes:
                    refuse(f"class {node.name} is defined twice")
                classes[node.name] = node
    return classes


def base_info(cls: ast.ClassDef) -> tuple[str | None, list[ast.expr]]:
    """The single base's name and type arguments, or (None, []) when there is no base."""
    bases = [b for b in cls.bases if not _is_object_or_generic(b)]
    if not bases:
        return None, []
    if len(bases) > 1:
        refuse(f"{cls.name}: multiple inheritance is not flattened")
    base = bases[0]
    if isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name):
        return base.value.id, _subscript_elements(base)
    if isinstance(base, ast.Name):
        return base.id, []
    refuse(f"{cls.name}: unsupported base {ast.unparse(base)}")


def _is_object_or_generic(base: ast.expr) -> bool:
    if isinstance(base, ast.Name) and base.id == "object":
        return True
    return (
        isinstance(base, ast.Subscript)
        and isinstance(base.value, ast.Name)
        and base.value.id == "Generic"
    )


def _subscript_elements(node: ast.Subscript) -> list[ast.expr]:
    return list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]


def type_params(cls: ast.ClassDef) -> list[str]:
    """Names of the type variables a class declares through `Generic[...]`."""
    for base in cls.bases:
        if (
            isinstance(base, ast.Subscript)
            and isinstance(base.value, ast.Name)
            and base.value.id == "Generic"
        ):
            names = []
            for element in _subscript_elements(base):
                if not isinstance(element, ast.Name):
                    refuse(f"{cls.name}: type parameters must be plain names")
                names.append(element.id)
            return names
    return []


class Substitute(ast.NodeTransformer):
    """Replace names: type variables in annotations, and parameters in inlined constructor bodies."""

    def __init__(self, mapping: dict[str, ast.expr]) -> None:
        self.mapping = mapping

    @override
    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id in self.mapping:
            return copy.deepcopy(self.mapping[node.id])
        return node


class RewriteSuper(ast.NodeTransformer):
    """`super().name(...)` becomes `self.Parent__name(...)` for a method the child overrode."""

    def __init__(self, renamed: dict[str, str]) -> None:
        self.renamed = renamed

    @override
    def visit_Call(self, node: ast.Call) -> ast.Call:
        self.generic_visit(node)
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and _is_super_call(func.value)
            and func.attr in self.renamed
        ):
            node.func = ast.Attribute(
                value=ast.Name("self", ast.Load()),
                attr=self.renamed[func.attr],
                ctx=ast.Load(),
            )
        return node


class StaticViaClass(ast.NodeTransformer):
    """`self.static(...)` becomes `Class.static(...)`: python2ts emits `this.x`, which is undefined for statics."""

    def __init__(self, class_name: str, static_names: set[str]) -> None:
        self.class_name = class_name
        self.static_names = static_names

    @override
    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        self.generic_visit(node)
        if _is_self(node.value) and node.attr in self.static_names:
            node.value = ast.Name(self.class_name, ast.Load())
        return node


def _is_super_call(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "super"
    )


def _is_self(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and node.id == "self"


def _is_self_attr(node: ast.expr) -> bool:
    return isinstance(node, ast.Attribute) and _is_self(node.value)


def _has_decorator(fn: ast.FunctionDef, name: str) -> bool:
    return any(isinstance(d, ast.Name) and d.id == name for d in fn.decorator_list)


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _own_methods(cls: ast.ClassDef, exclude: set[str]) -> dict[str, ast.FunctionDef]:
    methods: dict[str, ast.FunctionDef] = {}
    for item in cls.body:
        if isinstance(item, ast.FunctionDef) and item.name not in exclude:
            fn = copy.deepcopy(item)
            fn.decorator_list = [
                d
                for d in fn.decorator_list
                if not _has_decorator_node(d, OVERRIDE_DECORATORS)
            ]
            methods[item.name] = fn
    return methods


def _has_decorator_node(node: ast.expr, names: set[str]) -> bool:
    return isinstance(node, ast.Name) and node.id in names


def inline_parent_init(
    child_init: ast.FunctionDef, parent_init: ast.FunctionDef
) -> ast.FunctionDef:
    """Replace the child's `super().__init__(args)` with the parent's body, parameters bound to args."""
    if parent_init.args.vararg or parent_init.args.kwarg or parent_init.args.kwonlyargs:
        refuse("parent __init__ with *args/**kwargs is not flattened yet")
    parent_params = [a.arg for a in parent_init.args.args[1:]]
    positions = [i for i, stmt in enumerate(child_init.body) if _is_super_init(stmt)]
    if len(positions) != 1:
        refuse(
            f"{child_init.name}: expected one super().__init__ call, found {len(positions)}"
        )
    call = _super_init_call(child_init.body[positions[0]])
    if call is None:
        refuse("internal: expected a super().__init__ call")
    if any(isinstance(a, ast.Starred) for a in call.args) or any(
        k.arg is None for k in call.keywords
    ):
        refuse("super().__init__ with *args or **kwargs is not flattened yet")
    if len(call.args) > len(parent_params):
        refuse(
            f"super().__init__ passes {len(call.args)} positional arguments, parent takes {len(parent_params)}"
        )
    mapping: dict[str, ast.expr] = dict(zip(parent_params, call.args, strict=False))
    mapping.update({k.arg: k.value for k in call.keywords if k.arg is not None})
    missing = [p for p in parent_params if p not in mapping]
    if missing:
        refuse(f"super().__init__ does not pass {missing}")
    for stmt in parent_init.body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Store)
                and node.id in mapping
            ):
                refuse(f"parent __init__ reassigns parameter {node.id}")
    inlined = [
        Substitute(mapping).visit(copy.deepcopy(stmt)) for stmt in parent_init.body
    ]
    position = positions[0]
    child_init.body = (
        child_init.body[:position] + inlined + child_init.body[position + 1 :]
    )
    return child_init


def _is_super_init(stmt: ast.stmt) -> bool:
    call = _super_init_call(stmt, required=False)
    return call is not None


def _super_init_call(stmt: ast.stmt, *, required: bool = True) -> ast.Call | None:
    value = stmt.value if isinstance(stmt, ast.Expr) else None
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "__init__"
        and _is_super_call(value.func.value)
    ):
        return value
    if required:
        refuse("internal: statement is not a super().__init__ call")
    return None


def _merge_parent_methods(
    own: dict[str, ast.FunctionDef],
    parent_methods: dict[str, ast.FunctionDef],
    parent_name: str,
) -> tuple[dict[str, ast.FunctionDef], dict[str, str]]:
    """Parent methods the child keeps, with overridden ones renamed Parent__name (and the rename map)."""
    renamed: dict[str, str] = {}
    methods: dict[str, ast.FunctionDef] = {}
    for mname, fn in parent_methods.items():
        if mname == "__init__":
            continue
        if mname in own:
            if _has_decorator(fn, "abstractmethod"):
                # The child overrides the abstract method, so the abstract body is never reached.
                continue
            renamed[mname] = f"{parent_name}__{mname}"
            renamed_copy = copy.deepcopy(fn)
            renamed_copy.name = renamed[mname]
            methods[renamed[mname]] = renamed_copy
        else:
            methods[mname] = fn
    return methods, renamed


def flatten(
    name: str, classes: dict[str, ast.ClassDef], exclude: set[str]
) -> FlatClass:
    cls = classes[name]
    parent_name, parent_args = base_info(cls)
    own = _own_methods(cls, exclude)
    if parent_name is None:
        flat = FlatClass(name=name, methods=own, order=list(own), fields={})
        flat.fields = collect_fields(name, flat.methods)
        return flat

    if parent_name not in classes:
        refuse(f"{name}: base {parent_name} is outside the flattened sources")
    parent = flatten(parent_name, classes, exclude)
    mapping = _generic_mapping(classes[parent_name], parent_args, name, parent_name)

    parent_methods = {
        mname: Substitute(mapping).visit(copy.deepcopy(fn))
        for mname, fn in parent.methods.items()
    }
    methods, renamed = _merge_parent_methods(own, parent_methods, parent_name)
    for mname, fn in own.items():
        if mname != "__init__":
            methods[mname] = RewriteSuper(renamed).visit(fn)

    if "__init__" in own:
        if "__init__" not in parent_methods:
            refuse(f"{name}: parent {parent_name} has no __init__ to inline")
        init = inline_parent_init(own["__init__"], parent_methods["__init__"])
        methods["__init__"] = RewriteSuper(renamed).visit(init)
    elif "__init__" in parent_methods:
        methods["__init__"] = parent_methods["__init__"]

    flat = FlatClass(name=name, methods=methods, order=list(methods), fields={})
    flat.fields = {
        **parent.fields,
        **collect_fields(name, own_and_inlined(own, methods)),
    }
    return flat


def own_and_inlined(
    own: dict[str, ast.FunctionDef], methods: dict[str, ast.FunctionDef]
) -> dict[str, ast.FunctionDef]:
    """Methods whose bodies this class defines: its own, plus an inlined `__init__`."""
    collected = dict(own)
    if "__init__" in methods:
        collected["__init__"] = methods["__init__"]
    return collected


def _generic_mapping(
    parent_cls: ast.ClassDef, parent_args: list[ast.expr], child: str, parent: str
) -> dict[str, ast.expr]:
    params = type_params(parent_cls)
    if not params:
        return {}
    if len(params) != len(parent_args):
        refuse(f"{child}: generic arguments do not match {parent}")
    return dict(zip(params, parent_args, strict=True))


def collect_fields(name: str, methods: dict[str, ast.FunctionDef]) -> dict[str, str]:
    """Annotation text for each instance field assigned in these methods."""
    fields: dict[str, str] = {}
    for mname, fn in methods.items():
        param_types = {
            a.arg: a.annotation for a in fn.args.args if a.annotation is not None
        }
        for node in ast.walk(fn):
            target, annotation = _field_assignment(node, param_types)
            if target is None:
                continue
            if annotation is None:
                refuse(
                    f"{name}.{mname}: self.{target} needs an annotation (or a typed parameter)"
                )
            fields.setdefault(target, ast.unparse(annotation))
    return fields


def _field_assignment(
    node: ast.AST, param_types: dict[str, ast.expr]
) -> tuple[str | None, ast.expr | None]:
    if isinstance(node, ast.AnnAssign) and _is_self_attr(node.target):
        return _attr_name(node.target), node.annotation
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and _is_self_attr(node.targets[0])
    ):
        annotation = None
        if isinstance(node.value, ast.Name):
            annotation = param_types.get(node.value.id)
        return _attr_name(node.targets[0]), annotation
    return None, None


def _attr_name(node: ast.expr) -> str:
    if not isinstance(node, ast.Attribute):
        refuse("internal: expected an attribute node")
    return node.attr


def check_fields_set_in_init(name: str, flat: FlatClass) -> None:
    """Every field must be assigned in `__init__`, so the TypeScript class declares it definitely."""
    if not flat.fields:
        return
    init = flat.methods.get("__init__")
    if init is None:
        refuse(f"{name}: no __init__; fields need one")
    assigned = {
        _attr_name(node.targets[0] if isinstance(node, ast.Assign) else node.target)
        for node in ast.walk(init)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and _is_self_attr(
            node.targets[0] if isinstance(node, ast.Assign) else node.target
        )
    }
    unset = sorted(set(flat.fields) - assigned)
    if unset:
        refuse(f"{name}: fields {unset} are not set in __init__ (assign them there)")


def check_dunders(name: str, flat: FlatClass) -> None:
    """Dunder methods are refused unless excluded: builtins call them and TypeScript does not."""
    dunders = sorted(m for m in flat.methods if _is_dunder(m) and m != "__init__")
    if dunders:
        refuse(
            f"{name}: dunder methods {dunders} need an explicit exclude (builtins call them; TypeScript does not)"
        )


def strip_annotations(fn: ast.FunctionDef) -> None:
    """Annotated assignments become plain assignments: python2ts mis-emits them, and the types live in the sidecar."""
    for node in ast.walk(fn):
        if isinstance(node, ast.AnnAssign):
            value = node.value if node.value is not None else ast.Constant(None)
            replacement = ast.Assign(
                targets=[node.target],
                value=value,
                lineno=node.lineno,
                col_offset=node.col_offset,
            )
            _replace_node(fn, node, replacement)


def _replace_node(root: ast.AST, old: ast.AST, new: ast.AST) -> None:
    for parent in ast.walk(root):
        for key, value in ast.iter_fields(parent):
            if value is old:
                setattr(parent, key, new)
                return
            if isinstance(value, list):
                for index, item in enumerate(value):
                    if item is old:
                        value[index] = new
                        return


def _static_names(flat: FlatClass) -> set[str]:
    return {m for m, fn in flat.methods.items() if _has_decorator(fn, "staticmethod")}


def sidecar_for(flat: FlatClass) -> dict[str, Any]:
    """Signatures (as Python text) and field annotations, for the TypeScript splice."""
    methods: dict[str, dict[str, Any]] = {}
    for mname, fn in flat.methods.items():
        methods[mname] = {
            "static": _has_decorator(fn, "staticmethod"),
            "args": ast.unparse(fn.args),
            "returns": ast.unparse(fn.returns) if fn.returns else "None",
        }
    return {"name": flat.name, "methods": methods, "fields": flat.fields}


def _used_imports(paths: Iterable[str | Path], body: list[ast.stmt]) -> list[ast.stmt]:
    """Top-level source imports whose names the flattened body uses (each import once)."""
    used = {
        node.id
        for stmt in body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    imports: list[ast.stmt] = []
    seen: set[str] = set()
    for path in paths:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            bound = [alias.asname or alias.name.split(".")[0] for alias in node.names]
            text = ast.unparse(node)
            if any(name in used for name in bound) and text not in seen:
                seen.add(text)
                imports.append(node)
    return imports


def build(
    paths: Iterable[str | Path], targets: list[str], exclude: set[str]
) -> tuple[str, dict[str, Any]]:
    """Flattened Python source for the targets, and the sidecar keyed by target name."""
    classes = load_classes(paths)
    nodes: list[ast.stmt] = []

    sidecar: dict[str, Any] = {}
    for target in targets:
        if target not in classes:
            refuse(f"{target} is not defined in the sources")
        flat = flatten(target, classes, exclude)
        check_dunders(target, flat)
        check_fields_set_in_init(target, flat)
        statics = _static_names(flat)
        for fn in flat.methods.values():
            StaticViaClass(target, statics).visit(fn)
            fn.decorator_list = [
                d
                for d in fn.decorator_list
                if not _has_decorator_node(d, OUTPUT_ONLY_DECORATORS)
            ]
            strip_annotations(fn)
        nodes.append(
            ast.ClassDef(
                name=target,
                bases=[],
                keywords=[],
                body=[flat.methods[m] for m in flat.order],
                decorator_list=[],
            )
        )
        sidecar[target] = sidecar_for(flat)
    module = ast.Module(body=_used_imports(paths, nodes) + nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    return ast.unparse(module) + "\n", sidecar


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--targets", required=True, help="comma-separated class names to flatten"
    )
    parser.add_argument(
        "--exclude", default="", help="comma-separated method names to drop"
    )
    parser.add_argument("--out-py", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args(argv)
    targets = [t for t in args.targets.split(",") if t]
    exclude = {m for m in args.exclude.split(",") if m}
    text, sidecar = build(args.sources, targets, exclude)
    args.out_py.write_text(text, encoding="utf-8")
    args.out_json.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
