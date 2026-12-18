import path from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const rootDir = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  // Root on :8765 (replaces python http.server; SSH already forwards 8765).
  base: "/",
  plugins: [react()],
  resolve: {
    // Sibling factory3d/*.js imports "three"; pin to this app's node_modules
    // so Rollup resolves deps outside the Vite root.
    alias: {
      "@factory3d": path.resolve(rootDir, "../factory3d"),
      three: path.resolve(rootDir, "node_modules/three"),
    },
  },
  server: {
    host: "0.0.0.0",
    port: 5173,
    // Corp DNS Host header (Vite DNS-rebinding guard); keep Simple Browser on 127.0.0.1.
    allowedHosts: [".corp.cohesity.com", "localhost"],
    fs: { allow: [path.resolve(rootDir, "..")] },
  },
  preview: {
    host: "0.0.0.0",
    port: 4173,
    allowedHosts: [".corp.cohesity.com", "localhost"],
  },
  build: {
    // Keep relative asset paths workable when opened under docs/v2 hosting.
    assetsDir: "assets",
  },
});
