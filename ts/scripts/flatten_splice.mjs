// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Puts types back onto flattened classes. python2ts drops method parameter and return types, and
// cannot declare instance fields, so the Python signatures from scripts/flatten_classes.py (the
// sidecar) are transpiled as top-level functions, which python2ts does type, and their typed
// headers are copied onto the class members. No type table is kept by hand.

import { transpile } from "python2ts";

// python2ts names Python dunders and constructors differently from the sidecar.
const PY_NAME_FOR_TS = { constructor: "__init__", toString: "__str__" };

function syntheticModule(sidecar) {
  const defs = [];
  for (const [cls, info] of Object.entries(sidecar)) {
    for (const [method, sig] of Object.entries(info.methods)) {
      defs.push(
        `def __sig__${cls}__${method}(${sig.args}) -> ${sig.returns}:\n    return None\n`,
      );
    }
    for (const [attr, annotation] of Object.entries(info.fields)) {
      defs.push(`def __ann__${cls}__${attr}() -> ${annotation}:\n    return None\n`);
    }
  }
  return defs.join("\n");
}

// Typed headers from python2ts's own output for the synthetic functions, keyed by synthetic name.
function typedHeaders(sidecar, pythonPath, options) {
  const typed = transpile(syntheticModule(sidecar), {
    ...options,
    filename: pythonPath,
  });
  const headers = new Map();
  for (const m of typed.matchAll(
    /^function (__(?:sig|ann)__\w+?)\((.*)\)(?:: (.+?))? \{$/gm,
  )) {
    headers.set(m[1], { params: m[2], ret: m[3] ?? "void" });
  }
  return headers;
}

// Splices typed headers into python2ts output for the flattened module. Fails loudly on any member
// it cannot match, so a sidecar and a flattened module that drift apart cannot pass silently.
export function spliceFlattened(flatPython, sidecar, pythonPath, options) {
  const headers = typedHeaders(sidecar, pythonPath, options);
  const base = transpile(flatPython, { ...options, filename: pythonPath });
  const out = [];
  let cls = null;
  for (const line of base.split("\n")) {
    const classMatch = line.match(/^class (\w+)/);
    if (classMatch) {
      cls = classMatch[1];
      const info = sidecar[cls];
      if (!info) {
        throw new Error(`${pythonPath}: no sidecar for class ${cls}`);
      }
      out.push(line);
      for (const [attr, annotation] of Object.entries(info.fields)) {
        const header = headers.get(`__ann__${cls}__${attr}`);
        if (!header) {
          throw new Error(
            `${pythonPath}: no field type for ${cls}.${attr} (${annotation})`,
          );
        }
        out.push(`  ${attr}: ${header.ret};`);
      }
      continue;
    }
    const member = line.match(/^  (static )?(\w+)\((.*)\) \{$/);
    if (member && cls) {
      const pyName = PY_NAME_FOR_TS[member[2]] ?? member[2];
      const sig = sidecar[cls].methods[pyName];
      if (!sig) {
        throw new Error(`${pythonPath}: no signature for ${cls}.${pyName}`);
      }
      const header = headers.get(`__sig__${cls}__${pyName}`);
      if (!header) {
        throw new Error(`${pythonPath}: no typed header for ${cls}.${pyName}`);
      }
      let params = header.params;
      if (!sig.static) {
        // Python's `self` is the first parameter; the TypeScript method receives it as `this`.
        params = params.replace(/^self(?::\s*[^,]+)?(?:,\s*)?/, "");
      }
      const prefix = member[1] ?? "";
      // A TypeScript constructor cannot carry a return type.
      const ret = pyName === "__init__" ? "" : `: ${header.ret}`;
      out.push(`  ${prefix}${member[2]}(${params})${ret} {`);
      continue;
    }
    out.push(line);
  }
  return out.join("\n");
}
