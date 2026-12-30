# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Tests for the class flattener that feeds the TypeScript generator (ts/scripts/generate.mjs)."""

import pytest

from scripts import flatten_classes as pipeline


def build_from(tmp_path, source, targets, exclude=""):
    path = tmp_path / "mod.py"
    path.write_text(source)
    text, side = pipeline.build(
        [str(path)], targets, set(exclude.split(",")) if exclude else set()
    )
    return text, side


def test_super_init_positional_is_inlined(tmp_path):
    text, side = build_from(
        tmp_path,
        "class Base:\n"
        "    def __init__(self, a: int, b: str) -> None:\n"
        "        self.a: int = a\n"
        "        self.b: str = b\n"
        "class Child(Base):\n"
        "    def __init__(self, x: int, y: str) -> None:\n"
        "        super().__init__(x, y)\n",
        ["Child"],
    )
    assert "super()" not in text
    assert "self.a = x" in text
    assert "self.b = y" in text
    assert side["Child"]["fields"] == {"a": "int", "b": "str"}


def test_super_init_keyword_arguments_are_bound(tmp_path):
    text, _ = build_from(
        tmp_path,
        "class Base:\n"
        "    def __init__(self, a: int, b: str) -> None:\n"
        "        self.a: int = a\n"
        "        self.b: str = b\n"
        "class Child(Base):\n"
        "    def __init__(self, x: int, y: str) -> None:\n"
        "        super().__init__(b=y, a=x)\n",
        ["Child"],
    )
    assert "self.a = x" in text
    assert "self.b = y" in text


def test_child_without_init_inherits_parent_init(tmp_path):
    text, side = build_from(
        tmp_path,
        "class Base:\n"
        "    def __init__(self, a: int) -> None:\n"
        "        self.a: int = a\n"
        "class Child(Base):\n"
        "    pass\n",
        ["Child"],
    )
    assert "def __init__(self, a: int)" in text
    assert side["Child"]["fields"] == {"a": "int"}


def test_star_args_super_init_is_refused(tmp_path):
    with pytest.raises(pipeline.FlattenError, match="not flattened yet"):
        build_from(
            tmp_path,
            "class Base:\n"
            "    def __init__(self, a: int) -> None:\n"
            "        self.a: int = a\n"
            "class Child(Base):\n"
            "    def __init__(self, *args, **kwargs) -> None:\n"
            "        super().__init__(*args, **kwargs)\n",
            ["Child"],
        )


def test_super_init_missing_parameter_is_refused(tmp_path):
    with pytest.raises(pipeline.FlattenError, match="does not pass"):
        build_from(
            tmp_path,
            "class Base:\n"
            "    def __init__(self, a: int, b: int) -> None:\n"
            "        self.a: int = a\n"
            "        self.b: int = b\n"
            "class Child(Base):\n"
            "    def __init__(self, x: int) -> None:\n"
            "        super().__init__(x)\n",
            ["Child"],
        )


def test_generic_base_argument_is_substituted(tmp_path):
    _text, side = build_from(
        tmp_path,
        "from typing import Generic, TypeVar\n"
        "T = TypeVar('T')\n"
        "class Base(Generic[T]):\n"
        "    def get(self) -> T:\n"
        "        return None\n"
        "class Child(Base[int]):\n"
        "    pass\n",
        ["Child"],
    )
    assert side["Child"]["methods"]["get"]["returns"] == "int"


def test_overridden_abstract_base_method_is_not_copied(tmp_path):
    text, _side = build_from(
        tmp_path,
        "from abc import abstractmethod\n"
        "class Base:\n"
        "    @abstractmethod\n"
        "    def run(self, v: int) -> None:\n"
        "        raise NotImplementedError\n"
        "class Child(Base):\n"
        "    def run(self, v: int) -> None:\n"
        "        return None\n",
        ["Child"],
    )
    assert "Base__run" not in text
    assert text.count("def run(") == 1


def test_overridden_concrete_method_keeps_super_under_mangled_name(tmp_path):
    text, _ = build_from(
        tmp_path,
        "class Base:\n"
        "    def step(self, v: int) -> int:\n"
        "        return v * 2\n"
        "class Child(Base):\n"
        "    def step(self, v: int) -> int:\n"
        "        return super().step(v) + 1\n",
        ["Child"],
    )
    assert "def Base__step(" in text
    assert "self.Base__step(v)" in text


def test_static_method_called_through_self_uses_class_name(tmp_path):
    text, _ = build_from(
        tmp_path,
        "class Probe:\n"
        "    @staticmethod\n"
        "    def helper(v: int) -> int:\n"
        "        return v\n"
        "    def run(self, v: int) -> int:\n"
        "        return self.helper(v)\n",
        ["Probe"],
    )
    assert "Probe.helper(v)" in text
    assert "self.helper" not in text


def test_unannotated_instance_field_is_refused(tmp_path):
    with pytest.raises(pipeline.FlattenError, match="needs an annotation"):
        build_from(
            tmp_path,
            "class Probe:\n    def run(self, v) -> None:\n        self.v = v\n",
            ["Probe"],
        )


def test_excluded_method_is_dropped(tmp_path):
    text, _side = build_from(
        tmp_path,
        "class Probe:\n"
        "    def keep(self) -> int:\n"
        "        return 1\n"
        "    def to_json(self) -> dict:\n"
        "        return {}\n",
        ["Probe"],
        exclude="to_json",
    )
    assert "to_json" not in text
    assert "keep" in text


def test_parent_annotated_attribute_keeps_its_type(tmp_path):
    # Red before the fix: the parent's flatten stripped the annotation before the child read it.
    _, side = build_from(
        tmp_path,
        "class Base:\n"
        "    def __init__(self) -> None:\n"
        "        self.count: int = 0\n"
        "class Child(Base):\n"
        "    def run(self) -> None:\n"
        "        return None\n",
        ["Child"],
    )
    assert side["Child"]["fields"] == {"count": "int"}


def test_local_annotated_assignment_does_not_crash(tmp_path):
    text, _ = build_from(
        tmp_path,
        "class Probe:\n"
        "    def __init__(self) -> None:\n"
        "        self.v: int = 1\n"
        "    def run(self) -> int:\n"
        "        local: int = self.v\n"
        "        return local\n",
        ["Probe"],
    )
    assert "local = self.v" in text


def test_dunder_method_is_refused_unless_excluded(tmp_path):
    with pytest.raises(pipeline.FlattenError, match="dunder"):
        build_from(
            tmp_path,
            "class Probe:\n"
            "    def __init__(self) -> None:\n"
            "        self.v: int = 1\n"
            "    def __str__(self) -> str:\n"
            "        return 'p'\n",
            ["Probe"],
        )
    text, _ = build_from(
        tmp_path,
        "class Probe:\n"
        "    def __init__(self) -> None:\n"
        "        self.v: int = 1\n"
        "    def __str__(self) -> str:\n"
        "        return 'p'\n",
        ["Probe"],
        exclude="__str__",
    )
    assert "__str__" not in text


def test_field_not_set_in_init_is_refused(tmp_path):
    with pytest.raises(pipeline.FlattenError, match="not set in __init__"):
        build_from(
            tmp_path,
            "class Probe:\n"
            "    def __init__(self) -> None:\n"
            "        self.a: int = 1\n"
            "    def run(self) -> None:\n"
            "        self.b: int = 2\n",
            ["Probe"],
        )


def test_module_imports_are_carried_into_the_output(tmp_path):
    text, _ = build_from(
        tmp_path,
        "import cv2\n"
        "from src.utils.parsing import default_dump\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from src.algorithm.layout import Field\n"
        "class Base:\n"
        "    def __init__(self, a: int) -> None:\n"
        "        self.a: int = a\n"
        "class Child(Base):\n"
        "    def read(self) -> int:\n"
        "        return cv2.mean(default_dump(self.a), None)[0]\n",
        ["Child"],
    )
    assert "import cv2" in text
    assert "from src.utils.parsing import default_dump" in text
    assert "TYPE_CHECKING" not in text


def test_super_init_with_extra_positional_is_refused(tmp_path):
    with pytest.raises(pipeline.FlattenError, match="positional arguments"):
        build_from(
            tmp_path,
            "class Base:\n"
            "    def __init__(self, a: int) -> None:\n"
            "        self.a: int = a\n"
            "class Child(Base):\n"
            "    def __init__(self, x: int, y: int) -> None:\n"
            "        super().__init__(x, y)\n",
            ["Child"],
        )
