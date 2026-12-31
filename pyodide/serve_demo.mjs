#!/usr/bin/env node
/**
 * Static file server for the Pyodide demo with basic hardening:
 * - serves the monorepo root (so /src, /samples, /pyodide resolve)
 * - blocks /pyodide/node_modules
 * - CSP allowing same-origin + jsDelivr wheel CDN (or same-origin wheels/)
 */
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { DEMO_PORT } from "./runtime_config.mjs";

const __dirname = fileURLToPath(new URL(".", import.meta.url));
const ROOT = resolve(__dirname, "..");
const PORT = Number(process.env.OMR_PYODIDE_PORT || DEMO_PORT);
const HOST = process.env.OMR_PYODIDE_HOST || "0.0.0.0";

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".zip": "application/zip",
  ".whl": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".txt": "text/plain; charset=utf-8",
  ".py": "text/plain; charset=utf-8",
  ".map": "application/json; charset=utf-8",
};

function blocked(relPosix) {
  return (
    relPosix === "pyodide/node_modules" ||
    relPosix.startsWith("pyodide/node_modules/") ||
    relPosix.includes("/.") ||
    relPosix.startsWith(".")
  );
}

function send(res, status, body, headers = {}) {
  res.writeHead(status, headers);
  res.end(body);
}

const server = createServer((req, res) => {
  const url = new URL(req.url || "/", `http://${req.headers.host || "localhost"}`);
  let pathname = decodeURIComponent(url.pathname);
  if (pathname.endsWith("/")) pathname += "index.html";
  if (pathname === "/index.html") pathname = "/pyodide/demo/index.html";

  const abs = normalize(join(ROOT, pathname));
  const rel = relative(ROOT, abs);
  const relPosix = rel.split(sep).join("/");
  if (rel.startsWith("..") || blocked(relPosix)) {
    send(res, 403, "Forbidden");
    return;
  }
  if (!existsSync(abs) || !statSync(abs).isFile()) {
    send(res, 404, "Not found");
    return;
  }

  const type = TYPES[extname(abs).toLowerCase()] || "application/octet-stream";
  // jsDelivr: Pyodide package CDN. PyPI hosts: micropip installs (deepmerge/dotmap).
  const csp = [
    "default-src 'self'",
    "script-src 'self' 'wasm-unsafe-eval'",
    "worker-src 'self' blob:",
    [
      "connect-src 'self'",
      "https://cdn.jsdelivr.net",
      "https://pypi.org",
      "https://files.pythonhosted.org",
    ].join(" "),
    "img-src 'self' data: blob:",
    "style-src 'self' 'unsafe-inline'",
    "font-src 'self' data:",
  ].join("; ");

  res.writeHead(200, {
    "Content-Type": type,
    "Cache-Control": "no-store",
    "Content-Security-Policy": csp,
    "X-Content-Type-Options": "nosniff",
  });
  createReadStream(abs).pipe(res);
});

server.on("error", (error) => {
  if (error && error.code === "EADDRINUSE") {
    console.error(
      `Port ${PORT} is already in use. Set OMR_PYODIDE_PORT or stop the other server.`,
    );
  } else {
    console.error(error);
  }
  process.exit(1);
});

server.listen(PORT, HOST, () => {
  console.log(`Pyodide demo http://${HOST}:${PORT}/pyodide/demo/`);
});
