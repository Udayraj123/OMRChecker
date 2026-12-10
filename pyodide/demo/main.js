import { CHECKED_PNG_MAX_DEFAULT } from "../runtime_config.mjs";
import { folderSinkFromHandle, folderSourceFromHandle } from "../folder_io.mjs";
import { formatTimingLines } from "./timing.mjs";

const statusEl = document.getElementById("status");
const capsEl = document.getElementById("caps");
const sampleEl = document.getElementById("sample");
const sampleMetaEl = document.getElementById("sample-meta");
const csvEl = document.getElementById("csv");
const previewEl = document.getElementById("preview");
const runBtn = document.getElementById("run");
const pickFolderBtn = document.getElementById("pick-folder");
const downloadCsvBtn = document.getElementById("download-csv");
const reloadSourcesBtn = document.getElementById("reload-sources");
const copyTimingBtn = document.getElementById("copy-timing");
const checkedEl = document.getElementById("checked");
const useEntryEl = document.getElementById("use-entry");
const timingBodyEl = document.getElementById("timing-body");
const timingTotalEl = document.getElementById("timing-total");

const baseUrl = new URL("../../", import.meta.url).href.replace(/\/$/, "");
const pageParams = new URLSearchParams(window.location.search);

/** @type {FileSystemDirectoryHandle | null} */
let outputHandle = null;
/** @type {string} */
let latestCsv = "";
/** @type {object | null} */
let latestTiming = null;
let runtimeReady = false;

function setStatus(message, tone = "info") {
  statusEl.textContent = message;
  statusEl.dataset.tone = tone;
}

function setBusy(busy) {
  runBtn.disabled = busy || !runtimeReady || sampleEl.options.length === 0;
  pickFolderBtn.disabled = busy || !runtimeReady;
  reloadSourcesBtn.disabled = busy || !runtimeReady;
  downloadCsvBtn.disabled = busy || !latestCsv;
  copyTimingBtn.disabled = busy || !latestTiming;
}

function viewport() {
  return { width: window.innerWidth, height: window.innerHeight };
}

function selectedSample() {
  if (!sampleEl.value) return null;
  return JSON.parse(sampleEl.value);
}

function updateSampleMeta() {
  const selected = selectedSample();
  if (!selected) {
    sampleMetaEl.textContent = "";
    return;
  }
  const count = selected.files?.length ?? 0;
  sampleMetaEl.textContent = count === 1 ? "1 image" : `${count} images`;
}

function querySampleKey() {
  return (pageParams.get("sample") || "").trim();
}

function shouldAutorun() {
  const value = (pageParams.get("run") || "").trim().toLowerCase();
  return value === "1" || value === "true" || value === "yes";
}

function queryFlag(name, fallback) {
  if (!pageParams.has(name)) return fallback;
  const value = (pageParams.get(name) || "").trim().toLowerCase();
  if (value === "1" || value === "true" || value === "yes") return true;
  if (value === "0" || value === "false" || value === "no") return false;
  return fallback;
}

function applyQueryOptions() {
  useEntryEl.checked = queryFlag("entry", useEntryEl.checked);
  checkedEl.checked = queryFlag("checked", checkedEl.checked);
}

function renderTiming(timing) {
  latestTiming = timing || null;
  copyTimingBtn.disabled = !latestTiming;
  timingBodyEl.replaceChildren();
  if (!timing?.steps?.length) {
    timingTotalEl.textContent = "";
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 2;
    cell.className = "empty";
    cell.textContent = "Timings appear after each action.";
    row.append(cell);
    timingBodyEl.append(row);
    return;
  }
  for (const step of timing.steps) {
    const row = document.createElement("tr");
    const name = document.createElement("td");
    const seconds = document.createElement("td");
    name.textContent = step.name;
    seconds.textContent = (step.ms / 1000).toFixed(2);
    row.append(name, seconds);
    timingBodyEl.append(row);
  }
  const totalRow = document.createElement("tr");
  totalRow.className = "is-total";
  const totalName = document.createElement("td");
  const totalSeconds = document.createElement("td");
  totalName.textContent = `total (${timing.label})`;
  totalSeconds.textContent = (timing.total_ms / 1000).toFixed(2);
  totalRow.append(totalName, totalSeconds);
  timingBodyEl.append(totalRow);
  timingTotalEl.textContent = `${(timing.total_ms / 1000).toFixed(2)}s`;
}

async function loadSampleOptions() {
  const [cases, catalog] = await Promise.all([
    fetch(`${baseUrl}/ts/fixtures/sample_cases.json`).then((r) => r.json()),
    fetch(`${baseUrl}/pyodide/cases.json`).then((r) => r.json()),
  ]);
  const excluded = new Set(
    (catalog.excluded || []).map((entry) => entry.sampleDir),
  );
  const available = cases.filter((sample) => !excluded.has(sample.sampleDir));
  sampleEl.replaceChildren();
  for (const sample of available) {
    const opt = document.createElement("option");
    opt.value = JSON.stringify({
      sampleDir: sample.sampleDir,
      files: sample.images,
      name: sample.name,
    });
    opt.textContent = sample.name;
    sampleEl.append(opt);
  }

  const wanted = querySampleKey();
  if (wanted) {
    for (const option of sampleEl.options) {
      const value = JSON.parse(option.value);
      if (value.sampleDir === wanted || value.name === wanted) {
        sampleEl.value = option.value;
        break;
      }
    }
  }
  if (!sampleEl.value && sampleEl.options.length > 0) {
    sampleEl.selectedIndex = 0;
  }
  updateSampleMeta();
}

async function readDirectoryRecursive(handle, prefix = "") {
  /** @type {{ relativePath: string, base64: string }[]} */
  const files = [];
  for await (const entry of handle.values()) {
    const relativePath = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.kind === "file") {
      const file = await entry.getFile();
      const buffer = new Uint8Array(await file.arrayBuffer());
      let binary = "";
      const chunk = 0x8000;
      for (let i = 0; i < buffer.length; i += chunk) {
        binary += String.fromCharCode(...buffer.subarray(i, i + chunk));
      }
      files.push({ relativePath, base64: btoa(binary) });
    } else if (entry.kind === "directory") {
      files.push(...(await readDirectoryRecursive(entry, relativePath)));
    }
  }
  return files;
}

function downloadCsv() {
  if (!latestCsv) return;
  const selected = selectedSample();
  const stem = selected?.sampleDir?.split("/").join("-") || "omr-results";
  const blob = new Blob([latestCsv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${stem}.csv`;
  anchor.click();
  URL.revokeObjectURL(url);
}

async function copyTiming() {
  if (!latestTiming) return;
  const payload = JSON.stringify(latestTiming, null, 2);
  await navigator.clipboard.writeText(payload);
  setStatus("Copied timing JSON to clipboard.");
}

const worker = new Worker(new URL("./worker.js", import.meta.url), {
  type: "module",
});

worker.onmessage = async (event) => {
  const msg = event.data;
  if (msg.type === "status") {
    if (msg.timing) renderTiming(msg.timing);
    const suffix = msg.timing
      ? ` · ${(msg.timing.total_ms / 1000).toFixed(1)}s elapsed`
      : "";
    setStatus(`${msg.message}${suffix}`);
    return;
  }
  if (msg.type === "ready") {
    runtimeReady = true;
    if (msg.timing) renderTiming(msg.timing);
    const profile = msg.capabilities.profile?.kind || "pyodide";
    const probe = msg.capabilities.live_source_probe;
    setStatus(
      `Ready · Python ${msg.capabilities.python} · OpenCV ${msg.capabilities.opencv}` +
        (msg.timing ? ` · init ${(msg.timing.total_ms / 1000).toFixed(1)}s` : "") +
        (probe ? ` · probe ${probe}` : ""),
    );
    capsEl.hidden = false;
    capsEl.textContent =
      `Runtime profile: ${profile}. ` +
      (msg.reloaded
        ? "Python sources reloaded from the host tree."
        : "Pick a sample or open a local folder.");
    setBusy(false);
    if (!msg.reloaded && shouldAutorun()) {
      runSelectedSample();
    }
    return;
  }
  if (msg.type === "result") {
    if (msg.timing || msg.result?.timing) {
      renderTiming(msg.timing || msg.result.timing);
    }
    latestCsv = msg.result.results_csv || "";
    if (!latestCsv && msg.result.output_files?.length) {
      const csvFile = msg.result.output_files.find((file) =>
        file.path.toLowerCase().endsWith(".csv"),
      );
      if (csvFile) {
        latestCsv = new TextDecoder().decode(
          Uint8Array.from(atob(csvFile.base64), (c) => c.charCodeAt(0)),
        );
      }
    }
    csvEl.textContent = latestCsv || "(empty)";
    const previewFile = msg.result.output_files?.find((file) =>
      /\.(png|jpe?g)$/i.test(file.path),
    );
    const previewBase64 =
      msg.result.first_checked_png_base64 || previewFile?.base64;
    if (previewBase64) {
      const previewPath =
        msg.result.first_checked_image_path || previewFile?.path || "";
      const mime = /\.jpe?g$/i.test(previewPath) ? "image/jpeg" : "image/png";
      previewEl.src = `data:${mime};base64,${previewBase64}`;
      previewEl.alt = "Checked sheet preview";
    } else {
      previewEl.removeAttribute("src");
      previewEl.alt = "No checked image for this run.";
    }
    if (outputHandle && msg.result.output_files?.length) {
      const sink = folderSinkFromHandle(outputHandle);
      for (const file of msg.result.output_files) {
        const bytes = Uint8Array.from(atob(file.base64), (c) => c.charCodeAt(0));
        if (
          file.path.endsWith(".csv") ||
          file.path.endsWith(".json") ||
          file.path.endsWith(".txt")
        ) {
          await sink.replaceText(file.path, new TextDecoder().decode(bytes));
        } else {
          await sink.writeBytes(file.path, bytes);
        }
      }
      setStatus(
        `Done · wrote ${msg.result.output_files.length} file(s)` +
          (msg.timing
            ? ` · ${(msg.timing.total_ms / 1000).toFixed(2)}s`
            : ""),
      );
    } else {
      const errored = (msg.result.sheets || []).filter((sheet) => sheet.error)
        .length;
      const lines = formatTimingLines(msg.timing || msg.result.timing);
      const slowest = lines.at(-1);
      setStatus(
        `Done` +
          (msg.result.sheet_count != null
            ? ` · ${msg.result.sheet_count} item(s)`
            : "") +
          (errored ? ` · ${errored} error(s)` : "") +
          (msg.timing
            ? ` · ${(msg.timing.total_ms / 1000).toFixed(2)}s total`
            : "") +
          (slowest ? ` · last ${slowest}` : ""),
      );
    }
    setBusy(false);
    return;
  }
  if (msg.type === "error") {
    setStatus(`Error: ${msg.message}`, "error");
    setBusy(false);
  }
};

worker.onerror = (event) => {
  setStatus(`Worker error: ${event.message || "failed to start"}`, "error");
  setBusy(false);
};

function runSelectedSample() {
  const selected = selectedSample();
  if (!selected) {
    setStatus("No sample available to run.", "error");
    return;
  }
  setBusy(true);
  setStatus(`Running ${selected.name}…`);
  csvEl.textContent = "";
  latestCsv = "";
  previewEl.removeAttribute("src");
  const useEntry = useEntryEl.checked;
  worker.postMessage({
    type: useEntry ? "run_entry" : "run_directory",
    baseUrl,
    sampleDir: selected.sampleDir,
    files: selected.files,
    includeCheckedPng: checkedEl.checked,
    checkedPngMax: CHECKED_PNG_MAX_DEFAULT,
    // Sample runs stay CSV-first; skip base64 of every artifact tree.
    collectOutputFiles: false,
    maxSheets: null,
    viewport: viewport(),
  });
}

sampleEl.addEventListener("change", updateSampleMeta);
runBtn.addEventListener("click", () => runSelectedSample());
downloadCsvBtn.addEventListener("click", downloadCsv);
copyTimingBtn.addEventListener("click", () => {
  copyTiming().catch((error) => {
    setStatus(`Copy failed: ${error}`, "error");
  });
});
reloadSourcesBtn.addEventListener("click", () => {
  setBusy(true);
  setStatus("Reloading Python sources…");
  worker.postMessage({ type: "reload_sources", baseUrl, viewport: viewport() });
});

pickFolderBtn.addEventListener("click", async () => {
  if (!window.showDirectoryPicker) {
    setStatus("File System Access API is not available in this browser.", "error");
    return;
  }
  try {
    const inputHandle = await window.showDirectoryPicker({ mode: "read" });
    try {
      outputHandle = await window.showDirectoryPicker({ mode: "readwrite" });
    } catch {
      outputHandle = null;
      setStatus("No output folder selected — CSV will show in the page only.");
    }
    const uploadedFiles = await readDirectoryRecursive(inputHandle);
    await folderSourceFromHandle(inputHandle).fileNames();
    setBusy(true);
    setStatus(`Running entry on ${uploadedFiles.length} local file(s)…`);
    csvEl.textContent = "";
    latestCsv = "";
    previewEl.removeAttribute("src");
    worker.postMessage({
      type: "run_entry",
      baseUrl,
      uploadedFiles,
      includeCheckedPng: checkedEl.checked,
      // Only pay for a full MEMFS→JS artifact walk when an output folder was picked.
      collectOutputFiles: Boolean(outputHandle),
      viewport: viewport(),
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      setStatus("Folder picker cancelled.");
      return;
    }
    setStatus(`Folder error: ${error}`, "error");
  }
});

await loadSampleOptions();
applyQueryOptions();
setBusy(true);
setStatus("Loading Pyodide runtime…");
renderTiming(null);
worker.postMessage({ type: "init", baseUrl, viewport: viewport() });
