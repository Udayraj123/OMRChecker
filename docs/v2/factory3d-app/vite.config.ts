import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  // Root on :8765 (replaces python http.server; SSH already forwards 8765).
  base: "/",
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    // Corp DNS Host header (Vite DNS-rebinding guard); keep Simple Browser on 127.0.0.1.
    allowedHosts: [".corp.cohesity.com", "localhost"],
    // public/samples links outside the app root.
    fs: { allow: [".."] },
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
