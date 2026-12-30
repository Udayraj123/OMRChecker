# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

from src.tests.architecture.new_symbols import (
    SourceChange,
    extract_symbols,
    find_new_symbols,
    is_judged_path,
)

pytestmark = pytest.mark.skipif(
    not Path("ts/node_modules/typescript").is_dir(),
    reason="run `npm ci` in ts/ to parse TypeScript",
)

SAMPLE_ZONE_MODULE = """\
import { imported_name } from "./other.gen.js";
export const MAX_ZONE_COUNT = 4;
const localSetting = 1;
export type ZonePoint = [number, number];
export interface MarkerZone {
  zoneOrigin: ZonePoint;
  describeZone(labelPrefix: string): string;
}
export class ZoneReader extends Base {
  private cachedZones: MarkerZone[] = [];
  constructor(readonly sheetWidth: number) {
    super();
  }
  override toString(): string {
    return "";
  }
  readZones({ left, top }: Margins, zoneCount = 2): void {
    const localTotal = [1].map((inner) => inner);
  }
}
export const cropZones = (pageImage: Mat): Mat => pageImage;
export function orderPoints(rawPoints: ZonePoint[], _: number): void {}
"""


def _kinds_and_names(
    source: str, path: str = "ts/src/zones.ts"
) -> set[tuple[str, str]]:
    return {(s.kind, s.qualified_name) for s in extract_symbols(source, path)}


def test_lists_declared_names_and_leaves_locals_out() -> None:
    assert _kinds_and_names(SAMPLE_ZONE_MODULE) == {
        ("constant", "MAX_ZONE_COUNT"),
        ("class", "ZonePoint"),
        ("class", "MarkerZone"),
        ("attribute", "MarkerZone.zoneOrigin"),
        ("function", "MarkerZone.describeZone"),
        ("parameter", "MarkerZone.describeZone.labelPrefix"),
        ("class", "ZoneReader"),
        ("attribute", "ZoneReader.cachedZones"),
        ("attribute", "ZoneReader.sheetWidth"),
        ("function", "ZoneReader.readZones"),
        ("parameter", "ZoneReader.readZones.zoneCount"),
        ("function", "cropZones"),
        ("parameter", "cropZones.pageImage"),
        ("function", "orderPoints"),
        ("parameter", "orderPoints.rawPoints"),
    }


def test_lists_accessors_enum_members_and_unnamed_function_parameters() -> None:
    source = """\
export class Sheet {
  get pageWidth() { return 1; }
  set pageWidth(nextWidth: number) {}
}
export enum SheetKind { Scanned, Photo = 2 }
export default function (rawPage: Mat) {}
"""
    assert _kinds_and_names(source) == {
        ("class", "Sheet"),
        ("attribute", "Sheet.pageWidth"),
        ("parameter", "Sheet.pageWidth.nextWidth"),
        ("class", "SheetKind"),
        ("attribute", "SheetKind.Scanned"),
        ("attribute", "SheetKind.Photo"),
        ("parameter", "default.rawPage"),
    }


def test_only_names_missing_from_the_base_are_new() -> None:
    change = SourceChange(
        "ts/src/zones.ts",
        "export function readZones(page: Mat): void {}\n",
        "export function readZones(page: Mat, zoneCount: number): void {}\n",
    )
    assert [s.name for s in find_new_symbols([change])] == ["zoneCount"]


def test_broken_typescript_is_reported() -> None:
    with pytest.raises(SyntaxError, match=r"zones\.ts"):
        extract_symbols("export function (", "ts/src/zones.ts")


@pytest.mark.parametrize(
    ("path", "is_judged"),
    [
        ("src/core/entry.py", True),
        ("ts/src/app/run.ts", True),
        ("ts/scripts/generate.mjs", True),
        ("ts/src/app/run.gen.ts", False),
        ("ts/src/app/shim.d.ts", False),
        ("ts/wasm/jpeg_gray/jpeg_gray.mjs", False),
        ("docs/other.ts", False),
    ],
)
def test_judged_paths(path: str, *, is_judged: bool) -> None:
    assert is_judged_path(path) is is_judged
