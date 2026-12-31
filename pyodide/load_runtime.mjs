/** Shared Pyodide loader for Node batch runners. */
import { loadPyodide } from "pyodide";
import {
  MICROPIP_PACKAGES,
  PACKAGES,
  PYODIDE_VERSION,
  pyodideCdnBase,
} from "./runtime_config.mjs";

export {
  MICROPIP_PACKAGES,
  PACKAGES,
  PYODIDE_VERSION,
  pyodideCdnBase,
};

export async function createOmrPyodide(options = {}) {
  const pyodide = await loadPyodide(options);
  await pyodide.loadPackage(PACKAGES, {
    messageCallback: options.messageCallback,
  });
  const micropip = pyodide.pyimport("micropip");
  await micropip.install(MICROPIP_PACKAGES);
  return pyodide;
}
