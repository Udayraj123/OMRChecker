// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Builds the browser demo: copies sample 1 and the samples listed in fixtures/sample_cases.json
// (template, reference images, sheet and Python CSV row), then bundles demo/main.ts.

import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { parse } from "csv-parse/sync";
import deepmerge from "deepmerge";
import * as esbuild from "esbuild";

const tsRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = resolve(tsRoot, "..");
const assets = join(tsRoot, "demo", "assets");
const fixtures = join(tsRoot, "fixtures");

const chainPath = join(fixtures, "sample1_chain.json");
const typesPath = join(
  tsRoot,
  "src",
  "schemas",
  "generated",
  "bubble_field_types.json",
);
const thresholdingPath = join(
  tsRoot,
  "src",
  "schemas",
  "generated",
  "config_thresholding.json",
);
if (!existsSync(chainPath)) {
  throw new Error("ts/fixtures is missing: regenerate with the Python fixture writers");
}

mkdirSync(assets, { recursive: true });
// Built-in field types are shared; each sample's template is fetched and validated in the browser.
copyFileSync(typesPath, join(assets, "bubble_field_types.json"));
const chain = JSON.parse(readFileSync(chainPath, "utf8"));

const METADATA_COLUMNS = new Set(["file_id", "input_path", "output_path", "score"]);

function readOracleRows(path) {
  return parse(readFileSync(path, "utf8"), { columns: true, skip_empty_lines: true });
}

// Python: config.json thresholding overrides merge over the defaults (src/schemas/defaults).
function thresholdingForSample(sampleDir, defaults) {
  const configPath = join(sampleDir, "config.json");
  if (!existsSync(configPath)) {
    return defaults;
  }
  const config = JSON.parse(readFileSync(configPath, "utf8"));
  return deepmerge(defaults, config.thresholding ?? {});
}

const defaultThresholding = JSON.parse(readFileSync(thresholdingPath, "utf8"));
const sampleCases = JSON.parse(
  readFileSync(join(fixtures, "sample_cases.json"), "utf8"),
);

// Copies each CropOnMarkers reference image next to the sample and returns name -> asset URL.
function copyReferences(template, sampleDir, entryDir, slug) {
  const references = {};
  for (const processor of template.preProcessors ?? []) {
    const reference = processor.options?.referenceImage;
    if (processor.name !== "CropOnMarkers" || typeof reference !== "string") {
      continue;
    }
    const target = join(entryDir, basename(reference));
    copyFileSync(join(sampleDir, reference), target);
    references[reference] = `assets/samples/${slug}/${basename(reference)}`;
  }
  return references;
}

// Python: outputs.colored_outputs_enabled picks IMREAD_COLOR then BGR2GRAY (read_image_util).
function coloredForSample(sampleDir) {
  const configPath = join(sampleDir, "config.json");
  if (!existsSync(configPath)) {
    return false;
  }
  return (
    JSON.parse(readFileSync(configPath, "utf8")).outputs?.colored_outputs_enabled ===
    true
  );
}
const sampleEntries = [];
function addEntry(sampleDir, slug, images, oracleFor, todoFor) {
  const entryDir = join(assets, "samples", slug);
  mkdirSync(entryDir, { recursive: true });
  const template = JSON.parse(readFileSync(join(sampleDir, "template.json"), "utf8"));
  copyFileSync(join(sampleDir, "template.json"), join(entryDir, "template.json"));
  const references = copyReferences(template, sampleDir, entryDir, slug);
  const thresholding = thresholdingForSample(sampleDir, defaultThresholding);
  const coloredOutputsEnabled = coloredForSample(sampleDir);
  for (const image of images) {
    const fileId = basename(image);
    copyFileSync(join(sampleDir, image), join(entryDir, fileId));
    const expected = oracleFor(fileId);
    sampleEntries.push({
      id: `${slug.replaceAll("__", "/")}/${fileId}`,
      sheet: `assets/samples/${slug}/${fileId}`,
      template: `assets/samples/${slug}/template.json`,
      references,
      thresholding,
      coloredOutputsEnabled,
      expected,
      todo: todoFor(fileId),
    });
  }
}

// Sample 1 is not in sample_cases.json; its expected row is the recorded Python chain output.
addEntry(
  join(repoRoot, "samples", "1-mobile-camera"),
  "1-mobile-camera",
  ["MobileCamera/sheet1.jpg"],
  () => chain.csv_row,
  () => null,
);

for (const sample of sampleCases) {
  const sampleDir = join(repoRoot, "samples", sample.sampleDir);
  const slug = sample.name.replaceAll("/", "__");
  const oracle = readOracleRows(join(fixtures, "oracle", `${sample.oracle}.csv`));
  addEntry(
    sampleDir,
    slug,
    sample.images,
    (fileId) => {
      const row = oracle.find((entry) => entry.file_id === fileId);
      if (row === undefined) {
        throw new Error(`no oracle row for ${sample.name}/${fileId}`);
      }
      return Object.fromEntries(
        Object.entries(row).filter(([column]) => !METADATA_COLUMNS.has(column)),
      );
    },
    (fileId) => sample.todo?.[fileId] ?? null,
  );
}
writeFileSync(join(assets, "samples.json"), JSON.stringify(sampleEntries));

// pythonlib (the runtime behind py_runtime.ts) imports Node built-ins for code paths the browser
// never reaches; empty stubs keep the bundle loadable. The tests still run the real library.
const NODE_BUILTINS =
  /^(node:)?(child_process|crypto|fs|path|os|url|module|worker_threads)$/;
const nodeBuiltinStub = {
  name: "node-builtin-stub",
  setup(build) {
    build.onResolve({ filter: NODE_BUILTINS }, (args) => ({
      path: args.path,
      namespace: "node-builtin-stub",
    }));
    build.onLoad({ filter: /.*/, namespace: "node-builtin-stub" }, () => ({
      contents: "export default {};",
      loader: "js",
    }));
  },
};

await esbuild.build({
  entryPoints: [join(tsRoot, "demo", "main.ts")],
  bundle: true,
  format: "esm",
  platform: "browser",
  target: "es2022",
  outfile: join(tsRoot, "demo", "dist", "main.js"),
  logLevel: "warning",
  loader: { ".wasm": "binary" },
  plugins: [nodeBuiltinStub],
});
// browser_image.ts imports the wasm as bytes via esbuild's binary loader; that path is
// bundled, so no separate copy is needed.
console.log(
  "demo built: ts/demo/index.html (serve ts/demo, e.g. python3 -m http.server)",
);
