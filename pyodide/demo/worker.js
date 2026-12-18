/**
 * Browser worker: load Pyodide (same-origin), unpack src_bundle.zip into MEMFS.
 */
import { loadPyodide } from "../runtime/pyodide.mjs";
import {
  CHECKED_PNG_MAX_DEFAULT,
  MEMFS_BROWSER_OUT,
  MEMFS_INPUT_ROOT,
  MEMFS_OUTPUT_ROOT,
  MEMFS_REPO_ROOT,
  MICROPIP_PACKAGES,
  PACKAGES,
  PYODIDE_VERSION,
  SAMPLE_SIDE_FILES,
  pyodideCdnBase,
} from "../runtime_config.mjs";
import { createTimingSession } from "./timing.mjs";

let pyodideReady = null;
/** @type {string | null} */
let loadedFingerprint = null;

function runtimeIndexUrl() {
  return new URL("../runtime/", import.meta.url).href;
}

function wheelsIndexUrl() {
  return new URL("../wheels/", import.meta.url).href;
}

function bust(url) {
  return `${url}${url.includes("?") ? "&" : "?"}t=${Date.now()}`;
}

async function fetchBytes(url) {
  const response = await fetch(bust(url), { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Fetch failed (${response.status}): ${url}`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

async function fetchText(url) {
  const response = await fetch(bust(url), { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Fetch failed (${response.status}): ${url}`);
  }
  return response.text();
}

async function fetchJson(url) {
  return JSON.parse(await fetchText(url));
}

async function resolvePyodideVersion() {
  try {
    const versionUrl = new URL("../runtime/VERSION.json", import.meta.url);
    const payload = await fetchJson(versionUrl.href);
    if (payload?.version) return String(payload.version);
  } catch {
    /* prepared runtime may be missing */
  }
  return PYODIDE_VERSION;
}

async function resolvePackageBaseUrl(version) {
  try {
    const mirror = await fetchJson(new URL("../wheels/MIRROR.json", import.meta.url).href);
    if (mirror?.version === version) {
      return wheelsIndexUrl();
    }
  } catch {
    /* optional offline mirror */
  }
  return pyodideCdnBase(version);
}

function postStatus(message, timing, detail) {
  postMessage({
    type: "status",
    message,
    detail,
    timing: timing ? timing.snapshot() : undefined,
  });
}

/** Bridge so Python ``run_directory`` can push per-sheet progress to the UI. */
function registerProgressBridge(pyodide, timing) {
  pyodide.registerJsModule("omr_bridge", {
    progress(message) {
      postStatus(String(message), timing);
    },
  });
}

async function requirePreparedArtifacts(baseUrl) {
  const versionUrl = new URL("../runtime/VERSION.json", import.meta.url).href;
  try {
    await fetchJson(versionUrl);
  } catch {
    throw new Error(
      "Pyodide runtime missing. Run: cd pyodide && npm run demo:prepare",
    );
  }
  try {
    await fetchJson(`${baseUrl}/pyodide/src_manifest.json`);
  } catch {
    throw new Error(
      "src_manifest.json missing. Run: cd pyodide && npm run demo:prepare",
    );
  }
}

async function loadManifest(baseUrl) {
  return fetchJson(`${baseUrl}/pyodide/src_manifest.json`);
}

async function writeBundleSources(pyodide, baseUrl, timing) {
  const manifest = await timing.step("fetch_manifest", () => loadManifest(baseUrl));
  if (!manifest.fingerprint || !manifest.bundle) {
    throw new Error(
      "src_manifest.json is stale (missing fingerprint/bundle). Re-run demo:prepare.",
    );
  }
  const bundleUrl = `${baseUrl}/pyodide/${manifest.bundle}`;
  const zipBytes = await timing.step(
    `fetch_src_bundle (${manifest.files?.length ?? "?"} files)`,
    () => fetchBytes(bundleUrl),
  );
  pyodide.FS.mkdirTree(MEMFS_REPO_ROOT);
  pyodide.FS.writeFile("/tmp/src_bundle.zip", zipBytes);
  await timing.step("extract_src_bundle", () =>
    pyodide.runPythonAsync(`
import zipfile
from pathlib import Path
root = Path(${JSON.stringify(MEMFS_REPO_ROOT)})
root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/tmp/src_bundle.zip") as archive:
    archive.extractall(root)
`),
  );
  loadedFingerprint = String(manifest.fingerprint);
  return manifest;
}

async function importBootstrap(pyodide, timing) {
  await timing.step("import_bootstrap", () =>
    pyodide.runPythonAsync(`
import importlib
import sys
sys.path[:0] = [${JSON.stringify(`${MEMFS_REPO_ROOT}/pyodide`)}, ${JSON.stringify(MEMFS_REPO_ROOT)}]
import bootstrap
importlib.reload(bootstrap)
from bootstrap import (
    activate_pyodide_runtime,
    capabilities,
    run_directory,
    run_entry,
    run_sheet,
)
activate_pyodide_runtime()
globals()["activate_pyodide_runtime"] = activate_pyodide_runtime
globals()["capabilities"] = capabilities
globals()["run_directory"] = run_directory
globals()["run_entry"] = run_entry
globals()["run_sheet"] = run_sheet
`),
  );
}

async function ensureSourcesFresh(pyodide, baseUrl, timing) {
  const manifest = await timing.step("check_src_fingerprint", () =>
    loadManifest(baseUrl),
  );
  if (String(manifest.fingerprint) === String(loadedFingerprint)) {
    return false;
  }
  postStatus("Python sources changed — reloading bundle…", timing);
  await writeBundleSources(pyodide, baseUrl, timing);
  await importBootstrap(pyodide, timing);
  return true;
}

async function ensurePyodide(baseUrl, { forceReloadSources = false } = {}) {
  if (pyodideReady && !forceReloadSources) {
    return pyodideReady;
  }
  if (pyodideReady && forceReloadSources) {
    const pyodide = await pyodideReady;
    const timing = createTimingSession("reload_sources");
    postStatus("Reloading Python sources…", timing);
    await writeBundleSources(pyodide, baseUrl, timing);
    await importBootstrap(pyodide, timing);
    const capsJson = pyodide.runPython(
      "import json; json.dumps(capabilities())",
    );
    postMessage({
      type: "ready",
      capabilities: JSON.parse(capsJson),
      timing: timing.snapshot(),
      reloaded: true,
      fingerprint: loadedFingerprint,
    });
    return pyodide;
  }

  const timing = createTimingSession("init");
  pyodideReady = (async () => {
    await timing.step("check_prepared_artifacts", () =>
      requirePreparedArtifacts(baseUrl),
    );
    const indexURL = runtimeIndexUrl();
    const version = await resolvePyodideVersion();
    const packageBaseUrl = await resolvePackageBaseUrl(version);
    postStatus(
      packageBaseUrl.startsWith("http") && packageBaseUrl.includes("jsdelivr")
        ? "Loading Pyodide runtime (wheels from CDN)…"
        : "Loading Pyodide runtime (local wheels)…",
      timing,
    );
    const pyodide = await timing.step("load_pyodide_core", () =>
      loadPyodide({
        indexURL,
        packageBaseUrl,
      }),
    );
    postStatus("Loading scientific packages…", timing);
    await timing.step("load_packages", () => pyodide.loadPackage(PACKAGES));
    await timing.step("micropip_install", async () => {
      const micropip = pyodide.pyimport("micropip");
      await micropip.install(MICROPIP_PACKAGES);
    });

    postStatus("Fetching Python source bundle…", timing);
    await writeBundleSources(pyodide, baseUrl, timing);
    await importBootstrap(pyodide, timing);
    const capsJson = await timing.step("capabilities", () =>
      Promise.resolve(
        pyodide.runPython("import json; json.dumps(capabilities())"),
      ),
    );
    postMessage({
      type: "ready",
      capabilities: JSON.parse(capsJson),
      timing: timing.snapshot(),
      fingerprint: loadedFingerprint,
      packageBaseUrl,
    });
    return pyodide;
  })();
  return pyodideReady;
}

function memfsWrite(pyodide, relPosix, bytes) {
  const parts = relPosix.split("/");
  if (parts.length > 1) {
    pyodide.FS.mkdirTree(`${MEMFS_REPO_ROOT}/${parts.slice(0, -1).join("/")}`);
  }
  pyodide.FS.writeFile(`${MEMFS_REPO_ROOT}/${relPosix}`, bytes);
}

async function mirrorSampleTree(pyodide, baseUrl, sampleDir, timing) {
  const root = `samples/${sampleDir}`;
  await timing.step("mirror_sample_config", async () => {
    for (const name of SAMPLE_SIDE_FILES) {
      const rel = `${root}/${name}`;
      try {
        memfsWrite(pyodide, rel, await fetchBytes(`${baseUrl}/${rel}`));
      } catch {
        /* optional side file */
      }
    }
  });
}

async function mirrorSampleImages(pyodide, baseUrl, sampleDir, files, timing) {
  await timing.step(`mirror_sample_images (${(files || []).length})`, async () => {
    for (const rel of files || []) {
      const path = `samples/${sampleDir}/${rel}`;
      try {
        memfsWrite(pyodide, path, await fetchBytes(`${baseUrl}/${path}`));
      } catch {
        /* optional images */
      }
    }
  });
}

function applyViewport(pyodide, viewport) {
  if (!viewport) return;
  const width = Number(viewport.width) || 1000;
  const height = Number(viewport.height) || 1000;
  pyodide.runPython(
    `from src.utils.display_host import set_browser_viewport\n` +
      `set_browser_viewport(${width}, ${height})`,
  );
}

function bytesToBase64(bytes) {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function collectOutputTree(pyodide, root) {
  const files = [];
  const walk = (dirPath, relPrefix) => {
    let entries;
    try {
      entries = pyodide.FS.readdir(dirPath).filter(
        (name) => name !== "." && name !== "..",
      );
    } catch {
      return;
    }
    for (const name of entries) {
      const full = `${dirPath}/${name}`;
      const rel = relPrefix ? `${relPrefix}/${name}` : name;
      const stat = pyodide.FS.stat(full);
      if (pyodide.FS.isDir(stat.mode)) {
        walk(full, rel);
      } else {
        const data = pyodide.FS.readFile(full);
        files.push({
          path: rel,
          base64: bytesToBase64(data),
        });
      }
    }
  };
  walk(root, "");
  return files;
}

function mergePythonTiming(result, timing) {
  const snapshot = timing.snapshot();
  if (result?.timing_ms) {
    snapshot.steps.push({
      name: "python_timing_ms",
      ms: Number(result.timing_ms.total ?? result.timing_ms.directory_total ?? 0),
      detail: result.timing_ms,
    });
  }
  if (Array.isArray(result?.timing_ms?.sheets)) {
    for (const sheet of result.timing_ms.sheets) {
      const total = sheet?.timing_ms?.total;
      if (total == null) continue;
      snapshot.steps.push({
        name: `sheet:${sheet.file_id || "unknown"}`,
        ms: Number(total),
      });
    }
  }
  snapshot.total_ms = Number(
    snapshot.steps.reduce((sum, step) => sum + step.ms, 0).toFixed(1),
  );
  return snapshot;
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "init") {
      await ensurePyodide(msg.baseUrl);
      return;
    }
    if (msg.type === "reload_sources") {
      await ensurePyodide(msg.baseUrl, { forceReloadSources: true });
      return;
    }

    const timing = createTimingSession(msg.type);
    const pyodide = await timing.step("ensure_runtime", () =>
      ensurePyodide(msg.baseUrl),
    );
    applyViewport(pyodide, msg.viewport);
    await ensureSourcesFresh(pyodide, msg.baseUrl, timing);
    registerProgressBridge(pyodide, timing);

    if (msg.type === "run_directory") {
      postStatus(`Loading sample ${msg.sampleDir}…`, timing);
      await mirrorSampleTree(pyodide, msg.baseUrl, msg.sampleDir, timing);
      await mirrorSampleImages(
        pyodide,
        msg.baseUrl,
        msg.sampleDir,
        msg.files,
        timing,
      );
      const imageCount = (msg.files || []).length;
      postStatus(
        imageCount
          ? `Processing ${imageCount} sheet(s) in ${msg.sampleDir}…`
          : `Processing ${msg.sampleDir}…`,
        timing,
      );
      const checkedPngMax = Number.isFinite(Number(msg.checkedPngMax))
        ? Math.max(0, Number(msg.checkedPngMax))
        : CHECKED_PNG_MAX_DEFAULT;
      const sampleMemfs = `${MEMFS_REPO_ROOT}/samples/${msg.sampleDir}`;
      const out = await timing.step("python_run_directory", () =>
        pyodide.runPythonAsync(`
import json
result = run_directory(
    repo_root=${JSON.stringify(MEMFS_REPO_ROOT)},
    sample_dir=${JSON.stringify(sampleMemfs)},
    output_dir=${JSON.stringify(MEMFS_BROWSER_OUT)},
    include_checked_png=${msg.includeCheckedPng ? "True" : "False"},
    checked_png_max=${checkedPngMax},
    max_sheets=${msg.maxSheets == null ? "None" : String(msg.maxSheets)},
)
sheets_out = []
first_png = None
for sheet in result["sheets"]:
    row = {k: v for k, v in sheet.items() if k != "checked_png_base64"}
    png = sheet.get("checked_png_base64")
    row["has_checked_png"] = bool(png)
    if png and first_png is None:
        first_png = png
    sheets_out.append(row)
summary = {
    "sample_dir": result["sample_dir"],
    "sheet_count": result["sheet_count"],
    "results_csv": result["results_csv"],
    "sheets": sheets_out,
    "timing_ms": result.get("timing_ms"),
}
if first_png:
    summary["first_checked_png_base64"] = first_png
json.dumps(summary)
`),
      );
      const result = JSON.parse(out);
      const merged = mergePythonTiming(result, timing);
      result.timing = merged;
      postMessage({ type: "result", result, timing: merged });
      return;
    }

    if (msg.type === "run_entry") {
      const collectOutputs = Boolean(msg.collectOutputFiles);
      postStatus(
        `Running entry on ${msg.sampleDir || "uploaded folder"}` +
          (collectOutputs ? " (writing artifacts)…" : " (CSV-first)…"),
        timing,
      );
      let inputDir;
      if (msg.sampleDir) {
        await mirrorSampleTree(pyodide, msg.baseUrl, msg.sampleDir, timing);
        await mirrorSampleImages(
          pyodide,
          msg.baseUrl,
          msg.sampleDir,
          msg.files,
          timing,
        );
        inputDir = `${MEMFS_REPO_ROOT}/samples/${msg.sampleDir}`;
      } else if (msg.uploadedFiles) {
        await timing.step(
          `mount_uploaded_files (${msg.uploadedFiles.length})`,
          async () => {
            pyodide.FS.mkdirTree(MEMFS_INPUT_ROOT);
            for (const file of msg.uploadedFiles) {
              const parts = file.relativePath.split("/");
              if (parts.length > 1) {
                pyodide.FS.mkdirTree(
                  `${MEMFS_INPUT_ROOT}/${parts.slice(0, -1).join("/")}`,
                );
              }
              const binary = Uint8Array.from(atob(file.base64), (c) =>
                c.charCodeAt(0),
              );
              pyodide.FS.writeFile(
                `${MEMFS_INPUT_ROOT}/${file.relativePath}`,
                binary,
              );
            }
          },
        );
        inputDir = MEMFS_INPUT_ROOT;
      } else {
        throw new Error("run_entry requires sampleDir or uploadedFiles");
      }

      const outputDir = MEMFS_OUTPUT_ROOT;
      try {
        pyodide.FS.unmount(outputDir);
      } catch {
        /* not mounted */
      }
      pyodide.FS.mkdirTree(outputDir);

      const out = await timing.step("python_run_entry", () =>
        pyodide.runPythonAsync(`
import json
result = run_entry(
    repo_root=${JSON.stringify(MEMFS_REPO_ROOT)},
    input_dir=${JSON.stringify(inputDir)},
    output_dir=${JSON.stringify(outputDir)},
    include_checked_png=${msg.includeCheckedPng ? "True" : "False"},
)
json.dumps(result)
`),
      );
      const result = JSON.parse(out);
      if (collectOutputs) {
        result.output_files = await timing.step("collect_output_tree", () =>
          Promise.resolve(collectOutputTree(pyodide, outputDir)),
        );
      } else {
        result.output_files = [];
      }
      result.sheet_count = result.csv_paths ? result.csv_paths.length : 0;
      const merged = mergePythonTiming(result, timing);
      result.timing = merged;
      postMessage({ type: "result", result, timing: merged });
      return;
    }

    postMessage({ type: "error", message: `Unknown message type: ${msg.type}` });
  } catch (err) {
    postMessage({
      type: "error",
      message: String(err && err.message ? err.message : err),
    });
  }
};
