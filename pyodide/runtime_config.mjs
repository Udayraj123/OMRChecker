/** Shared Pyodide package list, paths, and CDN helpers (browser + Node). */

export const PYODIDE_VERSION = "314.0.8";

export const PACKAGES = [
  "numpy",
  "opencv-python",
  "pandas",
  "matplotlib",
  "scipy",
  "shapely",
  "rich",
  "pygments",
  "jsonschema",
  "pillow",
  "typing-extensions",
  "micropip",
];

export const MICROPIP_PACKAGES = ["deepmerge==4.0.1", "dotmap==1.3.30"];

/** MEMFS layout used by the browser worker and Node runners. */
export const MEMFS_REPO_ROOT = "/repo";
export const MEMFS_INPUT_ROOT = "/input";
export const MEMFS_OUTPUT_ROOT = "/output";
export const MEMFS_BROWSER_OUT = "/tmp/omr_browser_out";
export const MEMFS_SMOKE_OUT = "/tmp/omr_out";
export const MEMFS_BATCH_OUT = "/tmp/omr_batch";

/** Demo / smoke defaults (override with env in scripts). */
export const DEMO_PORT = 4173;
export const DEMO_SMOKE_PORT = 4174;
/** Encode at most this many checked previews in a directory batch. */
export const CHECKED_PNG_MAX_DEFAULT = 1;

/** Optional sample-tree files mirrored before sheets (missing is ok). */
export const SAMPLE_SIDE_FILES = [
  "template.json",
  "config.json",
  "evaluation.json",
  "omr_marker.jpg",
  "reference.jpg",
  "reference.png",
];

/** Official Pyodide wheel CDN for a given version (trailing slash). */
export function pyodideCdnBase(version = PYODIDE_VERSION) {
  return `https://cdn.jsdelivr.net/pyodide/v${version}/full/`;
}
