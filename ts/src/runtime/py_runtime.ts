// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Python builtins and statistics needed by the generated port, with CPython semantics.
// Hand-written and gated by the replay test (ts/src/replay.test.ts).

import { range as pyRange, slice as pySlice, zip as pyZip } from "pythonlib";

export type Sequence<T> = readonly T[];

// Indexing a checked position; an out-of-range index is a bug, so it throws instead of returning undefined.
function itemAt<T>(items: readonly T[], index: number): T {
  const item = items[index];
  if (item === undefined) {
    throw new RangeError(`index ${index} out of range for ${items.length} items`);
  }
  return item;
}

export function len<T>(items: Sequence<T> | string): number {
  return items.length;
}

// Python sum() of floats (CPython 3.12+): Neumaier compensated addition, final compensation added last.
// Production marks are always floats (parse_float_or_fraction), so int-after-float steps do not arise.
export function sum(items: Sequence<number>): number {
  let total = 0;
  let compensation = 0;
  for (const item of items) {
    const next = total + item;
    if (Math.abs(total) >= Math.abs(item)) {
      compensation += total - next + item;
    } else {
      compensation += item - next + total;
    }
    total = next;
  }
  return compensation !== 0 && Number.isFinite(compensation)
    ? total + compensation
    : total;
}

// Python's iter() of a list is the list itself; for-loops over sequences need no cursor.
export function iter<T>(items: Sequence<T>): Sequence<T> {
  return items;
}

// Python float(): numbers pass through; integers are already exact in a JS double.
// Python float(str): surrounding whitespace is allowed; decimal literals only (Number would also
// take 0x10 and Infinity). Anything else raises ValueError.
const DECIMAL_CHARS = "0123456789+-.eE";

export function float(value: number | string): number {
  if (typeof value === "number") {
    return value;
  }
  const text = value.trim();
  const onlyDecimalChars = Array.from(text).every((char) =>
    DECIMAL_CHARS.includes(char),
  );
  const parsed = text !== "" && onlyDecimalChars ? Number(text) : Number.NaN;
  if (Number.isNaN(parsed)) {
    throw new Error(`ValueError: could not convert string to float: '${value}'`);
  }
  return parsed;
}

// Python repr(float): "4.0" for whole numbers, shortest round-trip digits otherwise, and an
// exponent with a sign and at least two digits outside 1e-4 <= |x| < 1e16.
export function float_repr(value: number): string {
  if (value === 0) {
    return Object.is(value, -0) ? "-0.0" : "0.0";
  }
  const magnitude = Math.abs(value);
  if (magnitude < 1e-4 || magnitude >= 1e16) {
    const [mantissa = "", exponent = ""] = value.toExponential().split("e");
    const sign = exponent.startsWith("-") ? "-" : "+";
    const unsigned =
      exponent.startsWith("-") || exponent.startsWith("+")
        ? exponent.slice(1)
        : exponent;
    const digits = unsigned;
    return `${mantissa}e${sign}${digits.padStart(2, "0")}`;
  }
  if (Number.isInteger(value)) {
    return `${value}.0`;
  }
  return String(value);
}

// CPython raises ValueError for negative input; Math.sqrt would return NaN instead.
export function sqrt(value: number): number {
  if (value < 0) {
    throw new RangeError("math domain error");
  }
  return Math.sqrt(value);
}

// Python float ** float (the port's base is never negative here, so no complex result is needed).
export function pow(base: number, exponent: number): number {
  return Math.pow(base, exponent);
}

// Python int() truncates toward zero, as Math.trunc does; a string is read as decimal digits.
export function int(value: number | string): number {
  if (typeof value === "string") {
    return Number.parseInt(value, 10);
  }
  return Math.trunc(value);
}

export function abs(value: number): number {
  return Math.abs(value);
}

// CPython round(x) for a float: ties go to the even integer, and -0 becomes 0 like an int.
// With digits (round(x, n), n >= 1) the exact binary value is rounded; an exact tie goes to the
// even last digit. toFixed rounds the exact value correctly except at those ties.
export function round(value: number, digits?: number): number {
  if (digits === undefined || digits === 0) {
    const floor = Math.floor(value);
    const fraction = value - floor;
    let result = floor;
    if (fraction > 0.5 || (fraction === 0.5 && floor % 2 !== 0)) {
      result = floor + 1;
    }
    return result + 0;
  }
  if (!Number.isFinite(value) || Math.abs(value) >= 1e21) {
    return value;
  }
  const exact = value.toFixed(100);
  const dot = exact.indexOf(".");
  const tail = exact.slice(dot + 1 + digits);
  const isTie =
    tail.startsWith("5") && Array.from(tail.slice(1)).every((char) => char === "0");
  if (!isTie) {
    return Number(value.toFixed(digits));
  }
  const kept = exact.slice(0, dot + 1 + digits);
  const lastDigit = Number(kept.slice(-1));
  if (lastDigit % 2 === 0) {
    return Number(kept);
  }
  const step = 10 ** -digits;
  const away = value < 0 ? Number(kept) - step : Number(kept) + step;
  return Number(away.toFixed(digits));
}

// Python str() of a float (the port passes floats only; ints would print as "2.0").
export function str(value: number | string): string {
  return typeof value === "string" ? value : float_repr(value);
}

// Python repr(): a str in single quotes (double when it holds ' and no "), with escapes; a float as float_repr.
export function repr(value: number | string): string {
  return typeof value === "string" ? str_repr(value) : float_repr(value);
}

const NON_PRINTABLE = /[\p{Cc}\p{Cf}\p{Cs}\p{Co}\p{Cn}\p{Zl}\p{Zp}\p{Zs}]/u;

function str_repr(text: string): string {
  const quote = text.includes("'") && !text.includes('"') ? '"' : "'";
  let body = "";
  for (const character of text) {
    const code = character.codePointAt(0) ?? 0;
    if (character === "\\" || character === quote) {
      body += "\\" + character;
    } else if (character === "\t") {
      body += "\\t";
    } else if (character === "\n") {
      body += "\\n";
    } else if (character === "\r") {
      body += "\\r";
    } else if (character !== " " && NON_PRINTABLE.test(character)) {
      if (code < 0x100) {
        body += "\\x" + code.toString(16).padStart(2, "0");
      } else if (code < 0x10000) {
        body += "\\u" + code.toString(16).padStart(4, "0");
      } else {
        body += "\\U" + code.toString(16).padStart(8, "0");
      }
    } else {
      body += character;
    }
  }
  return quote + body + quote;
}

// range, slice and zip delegate to pythonlib; the runtime differential replays them (see py_runtime.test.ts).
export function range(first: number, second?: number): number[] {
  return second === undefined ? [...pyRange(first)] : [...pyRange(first, second)];
}

type Key<T> = (item: T) => number;
interface KeyOption<T> {
  key?: Key<T>;
}

function pickExtreme(
  values: readonly number[],
  keep: (candidate: number, best: number) => boolean,
): number {
  let best = itemAt(values, 0);
  for (const value of values.slice(1)) {
    // Strict comparison keeps the first extreme element, as CPython does.
    if (keep(value, best)) {
      best = value;
    }
  }
  return best;
}

function extremeItem<T>(
  items: Sequence<T>,
  options: KeyOption<T>,
  keep: (candidate: number, best: number) => boolean,
  name: string,
): T {
  if (items.length === 0) {
    throw new Error(`${name}() arg is an empty sequence`);
  }
  const key = options.key ?? ((item: T) => item as unknown as number);
  let best = items[0] as T;
  let bestKey = key(best);
  for (const item of items.slice(1)) {
    const itemKey = key(item);
    if (keep(itemKey, bestKey)) {
      best = item;
      bestKey = itemKey;
    }
  }
  return best;
}

export function max<T>(items: Sequence<T>, options?: KeyOption<T>): T;
export function max(...values: number[]): number;
export function max<T>(...args: unknown[]): unknown {
  const first = args[0];
  if (typeof first === "number") {
    return pickExtreme(args as number[], (candidate, best) => candidate > best);
  }
  return extremeItem(
    first as Sequence<T>,
    (args[1] ?? {}) as KeyOption<T>,
    (candidate, best) => candidate > best,
    "max",
  );
}

export function min<T>(items: Sequence<T>, options?: KeyOption<T>): T;
export function min(...values: number[]): number;
export function min<T>(...args: unknown[]): unknown {
  const first = args[0];
  if (typeof first === "number") {
    return pickExtreme(args as number[], (candidate, best) => candidate < best);
  }
  return extremeItem(
    first as Sequence<T>,
    (args[1] ?? {}) as KeyOption<T>,
    (candidate, best) => candidate < best,
    "min",
  );
}

export function slice(items: string, start?: number, stop?: number): string;
export function slice<T>(items: Sequence<T>, start?: number, stop?: number): T[];
export function slice<T>(
  items: Sequence<T> | string,
  start?: number,
  stop?: number,
): T[] | string {
  // A string slice stays a string; spreading it would return an array of characters.
  if (typeof items === "string") {
    return items.slice(start, stop);
  }
  return [...(pySlice(items as T[], start, stop) as T[])];
}

export function zip<A, B>(first: Sequence<A>, second: Sequence<B>): [A, B][] {
  const zipUntyped = pyZip as unknown as (
    ...iterables: unknown[]
  ) => Iterable<unknown[]>;
  return [...zipUntyped(first, second)] as [A, B][];
}

// Python `item in items`, emitted as contains(item, items): element equality for sequences,
// substring for strings.
export function contains<T>(item: T, items: Sequence<T> | string): boolean {
  if (typeof items === "string") {
    return items.includes(String(item));
  }
  return items.includes(item);
}

export function enumerate<T>(items: Sequence<T>): [number, T][] {
  return items.map((item, index): [number, T] => [index, item]);
}

// Stable, like CPython's sort. Keys must be numbers; NaN ordering is not CPython-exact.
// Keys may be strings (Python compares them by code point; JS compares UTF-16 units, equal for ASCII).
// reverse flips each comparison, so equal keys keep their input order, as CPython's reverse=True does.
export function sorted<T>(
  items: Sequence<T>,
  options: { key?: (item: T) => number | string; reverse?: boolean } = {},
): T[] {
  const key = options.key ?? ((item: T) => item as unknown as number);
  const direction = options.reverse === true ? -1 : 1;
  return items
    .map((item) => ({ item, key: key(item) }))
    .sort((a, b) => direction * (a.key < b.key ? -1 : a.key > b.key ? 1 : 0))
    .map((entry) => entry.item);
}

// CPython float floor division (Objects/floatobject.c float_floor_div).
export function floorDiv(dividend: number, divisor: number): number {
  let mod = dividend % divisor;
  let div = (dividend - mod) / divisor;
  if (mod !== 0) {
    if (divisor < 0 !== mod < 0) {
      mod += divisor;
      div -= 1.0;
    }
  } else {
    mod = Math.sign(divisor) * 0;
  }
  if (div !== 0) {
    let floordiv = Math.floor(div);
    if (div - floordiv > 0.5) {
      floordiv += 1.0;
    }
    return floordiv;
  }
  return Math.sign(dividend / divisor) * 0;
}

// Exact sum, rounded once: a port of CPython's math.fsum (Modules/mathmodule.c).
export function fsum(values: Sequence<number>): number {
  const partials: number[] = [];
  for (const value of values) {
    let x = value;
    let i = 0;
    for (const existing of partials) {
      let y = existing;
      if (Math.abs(x) < Math.abs(y)) {
        [x, y] = [y, x];
      }
      const hi = x + y;
      const lo = y - (hi - x);
      if (lo !== 0) {
        partials[i] = lo;
        i += 1;
      }
      x = hi;
    }
    partials.length = i;
    if (x !== 0) {
      partials.push(x);
    }
  }

  let hi = 0.0;
  let lo = 0.0;
  let n = partials.length;
  if (n > 0) {
    n -= 1;
    hi = itemAt(partials, n);
    while (n > 0) {
      const x = hi;
      n -= 1;
      const y = itemAt(partials, n);
      hi = x + y;
      const yr = hi - x;
      lo = y - yr;
      if (lo !== 0) {
        break;
      }
    }
    // Round-half-to-even correction, as in CPython.
    if (
      n > 0 &&
      ((lo < 0 && itemAt(partials, n - 1) < 0) ||
        (lo > 0 && itemAt(partials, n - 1) > 0))
    ) {
      const y = lo * 2.0;
      const x = hi + y;
      const yr = x - hi;
      if (y === yr) {
        hi = x;
      }
    }
  }
  return hi;
}

// Python dict[key]: KeyError when the key is missing; a plain JS read would give undefined.
export function require_key<V>(mapping: Record<string, V>, key: string): V {
  if (!Object.hasOwn(mapping, key)) {
    throw new Error(`KeyError: ${key}`);
  }
  return mapping[key] as V;
}

// Python dict[key] = value: writes into the mapping in place.
export function set_key<V>(mapping: Record<string, V>, key: string, value: V): void {
  mapping[key] = value;
}

// Python list[index] and str[index]: IndexError when out of range; a negative index counts from the end.
export function require_index(items: string, index: number): string;
export function require_index<T>(items: Sequence<T>, index: number): T;
export function require_index<T>(
  items: Sequence<T> | string,
  index: number,
): T | string {
  const position = index < 0 ? items.length + index : index;
  if (position < 0 || position >= items.length) {
    throw new Error("IndexError: list index out of range");
  }
  return items[position] as T | string;
}

// Python dict.get(mapping, key, default). The value is read from JSON-shaped options, so its
// type is the caller's expected type; the runtime does not check it.
export const dict = {
  get<V>(mapping: Record<string, unknown>, key: string, fallback: V): V {
    return Object.hasOwn(mapping, key) ? (mapping[key] as V) : fallback;
  },
};

// Exact integer helpers for statistics.pstdev (CPython 3.14 Lib/statistics.py).
function bitLength(value: bigint): number {
  return value === 0n ? 0 : value.toString(2).length;
}

function gcd(left: bigint, right: bigint): bigint {
  let a = left < 0n ? -left : left;
  let b = right < 0n ? -right : right;
  while (b !== 0n) {
    [a, b] = [b, a % b];
  }
  return a;
}

// math.isqrt: floor square root by Newton's method from an upper bound.
function isqrt(value: bigint): bigint {
  if (value < 2n) {
    return value;
  }
  let guess = 1n << BigInt(((bitLength(value) + 1) >> 1) + 1);
  for (;;) {
    const next = (guess + value / guess) >> 1n;
    if (next >= guess) {
      return guess;
    }
    guess = next;
  }
}

// CPython _integer_sqrt_of_frac_rto: floor(sqrt(n/m)) with the round-to-odd bit set when inexact.
function integerSqrtOfFracRto(numerator: bigint, denominator: bigint): bigint {
  const root = isqrt(numerator / denominator);
  return root * root * denominator !== numerator ? root | 1n : root;
}

// CPython _float_sqrt_of_frac: correctly rounded sqrt of n/m (n, m > 0).
function floatSqrtOfFrac(numerator: bigint, denominator: bigint): number {
  const exponentHalf = bitLength(numerator) - bitLength(denominator) - 109;
  // Python // is floor division; the shift below is only valid for floor(exponentHalf / 2).
  const shift = exponentHalf >= 0 ? exponentHalf >> 1 : -((-exponentHalf + 1) >> 1);
  if (shift >= 0) {
    const scaled = integerSqrtOfFracRto(numerator, denominator << BigInt(2 * shift));
    return Number(scaled << BigInt(shift));
  }
  const scaled = integerSqrtOfFracRto(numerator << BigInt(-2 * shift), denominator);
  // 2 ** -shift overflows for shift < -1023; scaling in exact power-of-two steps does not.
  let result = Number(scaled);
  for (let remaining = -shift; remaining > 0; remaining -= 1000) {
    result *= 2 ** -Math.min(remaining, 1000);
  }
  return result;
}

// Exact value of a finite double as (signed mantissa, binary exponent): value = m * 2**e.
function exactParts(value: number): [bigint, number] {
  if (!Number.isFinite(value)) {
    throw new Error("statistics.pstdev: non-finite input is not ported");
  }
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  const bits = view.getBigUint64(0);
  const sign = bits >> 63n ? -1n : 1n;
  const biasedExponent = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & ((1n << 52n) - 1n);
  if (biasedExponent === 0) {
    return [sign * fraction, -1074];
  }
  return [sign * (fraction | (1n << 52n)), biasedExponent - 1075];
}

export const statistics = {
  fmean(values: Sequence<number>): number {
    if (values.length === 0) {
      throw new Error("fmean requires at least one data point");
    }
    return fsum(values) / values.length;
  },
  // Exact rational variance, then one correctly rounded square root, as CPython does.
  pstdev(values: Sequence<number>): number {
    if (values.length === 0) {
      throw new Error("pstdev requires at least one data point");
    }
    const parts = values.map(exactParts);
    const scale = Math.max(0, ...parts.map(([, exponent]) => -exponent));
    const scaled = parts.map(
      ([mantissa, exponent]) => mantissa << BigInt(exponent + scale),
    );
    const count = BigInt(values.length);
    const sum = scaled.reduce((total, item) => total + item, 0n);
    const sumOfSquares = scaled.reduce((total, item) => total + item * item, 0n);
    // Variance = (count*sum_sq - sum**2) / (count**2 * 2**(2*scale)).
    let numerator = count * sumOfSquares - sum * sum;
    let denominator = (count * count) << BigInt(2 * scale);
    if (numerator === 0n) {
      return 0;
    }
    const divisor = gcd(numerator, denominator);
    numerator /= divisor;
    denominator /= divisor;
    return floatSqrtOfFrac(numerator, denominator);
  },
};

// Python `ord(char)`: the code point of a one-character string.
export function ord(char: string): number {
  const code = char.codePointAt(0);
  if (code === undefined || char.length === 0) {
    throw new TypeError("ord() expected a character");
  }
  return code;
}
