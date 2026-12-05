// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import namedColours from "../schemas/generated/matplotlib_named_colors.json" with { type: "json" };

// Single-letter colours (b, g, r, w) are RGB floats in matplotlib; the others are hex strings.
type ColourValue = string | number[];
const table: Readonly<Record<string, ColourValue>> = namedColours;
const HEX_FORM = /^#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/;

// Python: MathUtils.convert_to_bgr (matplotlib to_rgb, then int(x * 255) per channel, reversed to BGR).
// Hand-written until math.py is generated; the oracle is fixtures/bgr_colour_cases.json.
export function bgrOfColour(colour: string): [number, number, number] {
  const value = colour.startsWith("#") ? colour : namedValue(colour);
  if (typeof value !== "string") {
    return bgrOfFloats(value);
  }
  if (!HEX_FORM.test(value)) {
    throw new Error(`invalid colour '${colour}'`);
  }
  const digits = value.slice(1);
  // matplotlib doubles each digit of the short forms (#rgb and #rgba); the input is ASCII here.
  const full = digits.length <= 4 ? Array.from(digits, (c) => c + c).join("") : digits;
  const channel = (start: number): number =>
    Math.trunc((parseInt(full.slice(start, start + 2), 16) / 255) * 255);
  return [channel(4), channel(2), channel(0)];
}

function bgrOfFloats(rgb: number[]): [number, number, number] {
  if (rgb.length !== 3) {
    throw new Error("a colour tuple needs three channels");
  }
  const [red = 0, green = 0, blue = 0] = rgb.map((x) => Math.trunc(x * 255));
  return [blue, green, red];
}

function namedValue(name: string): ColourValue {
  const value: ColourValue | undefined = table[name];
  if (value === undefined) {
    throw new Error(`unknown colour '${name}'`);
  }
  return value;
}
