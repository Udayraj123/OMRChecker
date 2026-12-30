import { useEffect, useState } from "react";
import { PlaygroundShell } from "./playground/PlaygroundShell.tsx";
import type { FactoryCatalog } from "./types/index.ts";

const CATALOG_URLS = [
  "/samples/factory/catalog.json",
  "../samples/factory/catalog.json",
] as const;

/**
 * Viewport-centered catalog loader, then the Three playground host.
 */
export function App() {
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function loadCatalog() {
      let lastError: unknown = null;
      for (const url of CATALOG_URLS) {
        try {
          const response = await fetch(url, { cache: "no-store" });
          if (!response.ok) {
            throw new Error(`catalog HTTP ${response.status} at ${url}`);
          }
          const catalog = (await response.json()) as FactoryCatalog;
          if (!Array.isArray(catalog.samples) || catalog.samples.length === 0) {
            throw new Error("catalog has no samples");
          }
          // Boot reloads catalog via its own fetch; this gate only proves the
          // public/samples symlink and JSON shape before mounting Three.
          if (!cancelled) {
            setReady(true);
            setError(null);
          }
          return;
        } catch (err) {
          lastError = err;
        }
      }
      if (!cancelled) {
        setError(lastError instanceof Error ? lastError.message : String(lastError));
      }
    }

    void loadCatalog();
    return () => {
      cancelled = true;
    };
  }, []);

  if (error) {
    return (
      <div className="center-stage">
        <p className="muted">Catalog failed: {error}</p>
        <p className="muted">
          Ensure <code>public/samples</code> links to <code>docs/v2/samples</code>.
        </p>
      </div>
    );
  }

  if (!ready) {
    return (
      <div className="center-stage" role="status" aria-busy="true">
        <div className="spinner" />
        <p>Loading factory catalog…</p>
      </div>
    );
  }

  return <PlaygroundShell />;
}
