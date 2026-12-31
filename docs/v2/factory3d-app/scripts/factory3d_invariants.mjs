// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * Structural checks for the factory3d front end:
 *
 * - painter-clock: wall painters do not read the clock or hardcode animation
 *   durations; animation timing is armed in one place.
 * - single-stream-key: the flight key is defined once, and the boot, plant and
 *   scene modules keep no per-panel animation birth timestamps.
 * - plant-boundaries (type-only imports excepted): a module under plant/ imports only its own folder
 *   and plant/state; other collaborators are injected by the boot. Only scene/
 *   works with three.js: plant/ imports its types at most.
 *   The R3F scene/ imports nothing from plant/: they meet in the scene registry.
 * - typescript-only: no JavaScript modules under src/.
 * - react-owns-dom: plant/, scene/ and ui/ never write HTML, look up elements
 *   or create elements other than canvases.
 *
 * Default mode reports violations and exits 0; --strict exits 1 on any.
 */
import { readdirSync, readFileSync } from "node:fs";
import { basename, dirname, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const APP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const SRC_DIR = resolve(APP_ROOT, "src");
const PLANT_DIR = resolve(SRC_DIR, "plant");
const BOOT_PATH = resolve(PLANT_DIR, "boot.ts");
const SCENE_DIR = resolve(SRC_DIR, "scene");
const SHARED_PLANT_FOLDERS = ["state"];

const REPO_ROOT = resolve(APP_ROOT, "../../..");
const PAINTERS = ["bayPanelPaint.ts", "detectBayPaint.ts", "fieldFlipbook.ts"].map(
  (name) => `paint/${name}`,
);

function grepLines(path, pattern) {
  return readFileSync(path, "utf8")
    .split("\n")
    .flatMap((text, i) =>
      pattern.test(text) ? [`${relative(REPO_ROOT, path)}:${i + 1}`] : [],
    );
}

function modulesUnder(dir) {
  return readdirSync(dir, { recursive: true })
    .filter((name) => /\.tsx?$/.test(name))
    .map((name) => resolve(dir, name));
}

export function checkPainterClock() {
  const violations = PAINTERS.flatMap((file) =>
    grepLines(resolve(SRC_DIR, file), /performance\.now\(\)|\bswordMs\b/),
  );
  return {
    id: "painter-clock",
    rule: "wall painters do not read the clock or hardcode animation timing",
    violations,
  };
}

export function checkSingleStreamKey() {
  const runtime = [...modulesUnder(PLANT_DIR), ...modulesUnder(SCENE_DIR)];
  const definitions = runtime.flatMap((path) =>
    grepLines(path, /function streamKey\b/),
  );
  const births = runtime.flatMap((path) =>
    grepLines(path, /\b(?:thrSwipeBirth|thr2SwipeBirth|comboBirth)\b|\bpanel\.birth\b/),
  );
  const birthMaps = [...runtime, ...PAINTERS.map((f) => resolve(SRC_DIR, f))].flatMap(
    (path) => grepLines(path, /\w*Birth\w*\s*=\s*new Map\b/),
  );
  return {
    id: "single-stream-key",
    rule: "one streamKey definition; no birth timestamps or birth Maps outside the clock",
    violations: [
      ...(definitions.length > 1 ? definitions : []),
      ...births,
      ...birthMaps,
    ],
  };
}

export function checkPlantBoundaries() {
  const fromScene = modulesUnder(SCENE_DIR).flatMap((path) =>
    grepLines(path, /from "(\.\.\/)+plant\//).map((hit) => `${hit} imports plant/`),
  );
  const fromPlant = modulesUnder(PLANT_DIR).flatMap((path) => {
    if (path === BOOT_PATH) return [];
    const folder = basename(dirname(path));
    const allowed = [folder, ...SHARED_PLANT_FOLDERS];
    // `../x/` from a module at the plant root leaves plant/, which is fine.
    // `import type` is erased at build time, so it couples nothing.
    const runtimeImports =
      /^(?:im|ex)port (?!type )[^;]*?from "(\.\.\/(\w+)\/[^"]+)"/gm;
    return [...readFileSync(path, "utf8").matchAll(runtimeImports)]
      .filter(([, spec]) => resolve(dirname(path), spec).startsWith(`${PLANT_DIR}/`))
      .filter(([, , target]) => !allowed.includes(target))
      .map(([, , target]) => `${relative(REPO_ROOT, path)} imports plant/${target}`);
  });
  const threeInPlant = modulesUnder(PLANT_DIR).flatMap((path) =>
    grepLines(path, /^import (?!type ).*from "three/).map(
      (hit) => `${hit} imports three.js`,
    ),
  );
  return {
    id: "plant-boundaries",
    rule: "plant modules import only their own folder and state/, never three.js; scene/ never imports plant/",
    violations: [...fromPlant, ...fromScene, ...threeInPlant],
  };
}

export function checkTypescriptOnly() {
  const violations = readdirSync(SRC_DIR, { recursive: true })
    .filter((name) => /\.(js|jsx)$/.test(name))
    .map((name) => `src/${name} is not TypeScript`);
  return {
    id: "typescript-only",
    rule: "every module under src/ is TypeScript",
    violations,
  };
}

const DIRECT_DOM =
  /innerhtml|getElementById|querySelector|document\.createElement(?!\("canvas"\))/i;

export function checkReactOwnsDom() {
  const violations = ["plant", "scene", "ui"].flatMap((folder) =>
    readdirSync(resolve(SRC_DIR, folder), { recursive: true })
      .filter((name) => /\.tsx?$/.test(name))
      .flatMap((name) => grepLines(resolve(SRC_DIR, folder, name), DIRECT_DOM)),
  );
  return {
    id: "react-owns-dom",
    rule: "only React renders page elements; elsewhere only canvases are created",
    violations,
  };
}

export function runInvariants() {
  return [
    checkPainterClock(),
    checkSingleStreamKey(),
    checkTypescriptOnly(),
    checkPlantBoundaries(),
    checkReactOwnsDom(),
  ];
}

function main() {
  const strict = process.argv.includes("--strict");
  let total = 0;
  for (const result of runInvariants()) {
    console.log(
      `${result.violations.length ? "VIOLATIONS" : "ok"} ${result.id} - ${result.rule}`,
    );
    for (const hit of result.violations) console.log(`    ${hit}`);
    total += result.violations.length;
  }
  console.log(
    `${total} violation(s)${strict ? "" : " (report only; use --strict to fail)"}`,
  );
  if (strict && total) process.exit(1);
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) main();
