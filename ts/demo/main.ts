// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Demo page: runs the sample chains in the browser and compares the answers with Python's CSV.

import type { Mat } from "../src/runtime/cv2_shim.js";
import type { Thresholding } from "../src/algorithm/template/detection/bubbles_threshold/bubble_stage.js";
import {
  answersFromTemplateSheet,
  sheetSpecFrom,
  type SheetTemplate,
} from "../src/algorithm/template/template_sheet.js";
import {
  type BubbleFieldType,
  loadValidatedLayout,
  type TemplateJson,
} from "../src/algorithm/template/layout/template_loader.js";
import { grayMatFromBlob, grayMatFromUrl } from "./browser_image.js";
import { meanPlotConfig } from "../src/app/threshold_chart.js";
import { greyPngWarning } from "../src/runtime/grey_read_warning.js";
import { drawThresholdChart } from "./threshold_panel.js";
import { loadOpenCvBrowser } from "./opencv_browser.js";

// One sample image run through the template-driven chain.
interface SampleEntry {
  id: string;
  sheet: string;
  template: string;
  // Template reference name (as written in CropOnMarkers) -> asset URL.
  references: Record<string, string>;
  thresholding: Thresholding;
  // Python: outputs.colored_outputs_enabled; the sheet and its references are read in this mode.
  coloredOutputsEnabled: boolean;
  expected: Record<string, string>;
  todo: string | null;
}

type OpenCv = Awaited<ReturnType<typeof loadOpenCvBrowser>>;

const METADATA_COLUMNS = new Set(["file_id", "input_path", "output_path", "score"]);

const statusLine = document.getElementById("status") as HTMLParagraphElement;
const resultBox = document.getElementById("result") as HTMLDivElement;
const thresholdCanvas = document.getElementById("threshold-chart") as HTMLCanvasElement;
const sampleSelect = document.getElementById("sample") as HTMLSelectElement;
const runSample = document.getElementById("run-sample") as HTMLButtonElement;
const fileInput = document.getElementById("file") as HTMLInputElement;

function setStatus(text: string): void {
  statusLine.textContent = text;
}

// Columns are the union of the browser answers and the Python CSV answers (metadata dropped).
function renderComparison(
  columns: Map<string, string>,
  csvRow: Record<string, string> | null,
  elapsedMs: number,
  note: string,
): void {
  const expected =
    csvRow === null
      ? null
      : Object.fromEntries(
          Object.entries(csvRow).filter(([column]) => !METADATA_COLUMNS.has(column)),
        );
  const names = [...new Set([...columns.keys(), ...Object.keys(expected ?? {})])];
  const rows = names.map((column) => {
    const got = columns.get(column) ?? "";
    if (expected === null) {
      return `<tr><td>${column}</td><td>${got}</td><td>-</td><td></td></tr>`;
    }
    const want = expected[column] ?? "";
    const cls = got === want ? "ok" : "bad";
    const verdict = got === want ? "ok" : "differs";
    return `<tr><td>${column}</td><td>${got}</td><td>${want}</td><td class="${cls}">${verdict}</td></tr>`;
  });
  const matching =
    expected === null
      ? 0
      : names.filter(
          (column) => (columns.get(column) ?? "") === (expected[column] ?? ""),
        ).length;
  const summary =
    expected === null
      ? `${names.length} answer columns read from the uploaded sheet (no Python CSV to compare).`
      : `${matching} of ${names.length} answer columns match the Python CSV.`;
  resultBox.innerHTML = `
    <p>${summary} Chain time in this browser: ${elapsedMs.toFixed(0)} ms. ${note}</p>
    <table>
      <tr><th>column</th><th>browser</th><th>Python CSV</th><th></th></tr>
      ${rows.join("")}
    </table>`;
}

// Python: CropOnMarkers reads its referenceImage from the sample folder; the demo loads the same file.
async function loadReferences(
  cv: OpenCv,
  urls: Record<string, string>,
  coloredOutputs: boolean,
): Promise<Map<string, Mat>> {
  const references = new Map<string, Mat>();
  for (const [name, url] of Object.entries(urls)) {
    references.set(name, await grayMatFromUrl(cv, url, coloredOutputs));
  }
  return references;
}

async function runTemplateSheet(
  cv: OpenCv,
  builtinTypes: Record<string, BubbleFieldType>,
  entry: SampleEntry,
  sheet: Blob,
  fromUpload: boolean,
): Promise<void> {
  const warning = greyPngWarning(
    new Uint8Array(await sheet.arrayBuffer()),
    entry.coloredOutputsEnabled,
  );
  setStatus("Decoding the sheet in the browser...");
  const template = (await (await fetch(entry.template)).json()) as TemplateJson &
    SheetTemplate;
  const layout = loadValidatedLayout(template, builtinTypes);
  const spec = sheetSpecFrom(template, entry.thresholding);
  const raw = await grayMatFromBlob(cv, sheet, entry.coloredOutputsEnabled);
  const references = await loadReferences(
    cv,
    entry.references,
    entry.coloredOutputsEnabled,
  );
  try {
    const started = performance.now();
    const { columns, fieldMeans } = answersFromTemplateSheet(
      cv,
      raw,
      layout,
      spec,
      references,
    );
    drawThresholdChart(thresholdCanvas, meanPlotConfig(fieldMeans, entry.thresholding));
    const note =
      entry.todo === null || fromUpload ? "" : `Known deviation: ${entry.todo}.`;
    renderComparison(
      columns,
      fromUpload ? null : entry.expected,
      performance.now() - started,
      note,
    );
    setStatus(
      `Done. Nothing was uploaded: every step ran in this page.${warning === null ? "" : ` Warning: ${warning}.`}`,
    );
  } finally {
    raw.delete();
    for (const reference of references.values()) {
      reference.delete();
    }
  }
}

function showFailure(error: unknown): void {
  const message = error instanceof Error ? error.message : String(error);
  setStatus(`Failed: ${message}`);
}

async function main(): Promise<void> {
  setStatus("Loading OpenCV.js (about 10 MB, once)...");
  const cv = await loadOpenCvBrowser();
  const builtinTypes = (await (
    await fetch("assets/bubble_field_types.json")
  ).json()) as Record<string, BubbleFieldType>;

  const entries = (await (await fetch("assets/samples.json")).json()) as SampleEntry[];
  sampleSelect.innerHTML = entries
    .map((entry, index) => `<option value="${index}">${entry.id}</option>`)
    .join("");

  setStatus(
    "Ready. Pick a sample, then run it, or upload a sheet for the selected template.",
  );
  sampleSelect.disabled = false;
  runSample.disabled = false;
  fileInput.disabled = false;

  const selectedEntry = (): SampleEntry | null =>
    entries[Number(sampleSelect.value)] ?? null;

  runSample.addEventListener("click", () => {
    void (async () => {
      const entry = selectedEntry();
      if (entry === null) {
        throw new Error("No sample selected");
      }
      const response = await fetch(entry.sheet);
      await runTemplateSheet(cv, builtinTypes, entry, await response.blob(), false);
    })().catch(showFailure);
  });
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    const entry = selectedEntry();
    if (file !== undefined && entry !== null) {
      runTemplateSheet(cv, builtinTypes, entry, file, true).catch(showFailure);
    }
  });
}

main().catch(showFailure);
