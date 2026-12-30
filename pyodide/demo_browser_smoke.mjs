#!/usr/bin/env node
/**
 * Headless browser smoke for the Pyodide demo.
 * Starts serve_demo.mjs, loads the UI, waits for Ready, autoruns one sample,
 * asserts non-empty CSV + timing rows.
 *
 * Usage:
 *   npm run demo:prepare && npm run demo:smoke
 *   OMR_DEMO_SMOKE_SAMPLE=community/DomBrzezinski OMR_DEMO_SMOKE_ENTRY=0 npm run demo:smoke
 */
import { spawn } from "node:child_process";
import { createConnection } from "node:net";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { DEMO_SMOKE_PORT } from "./runtime_config.mjs";
import { resolveGateSample } from "./sample_resolve.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.OMR_PYODIDE_PORT || DEMO_SMOKE_PORT);
const HOST = "127.0.0.1";
const sample = resolveGateSample(process.env.OMR_DEMO_SMOKE_SAMPLE || "");
const SAMPLE = sample.sampleDir;
const USE_ENTRY = !["0", "false", "no"].includes(
  String(process.env.OMR_DEMO_SMOKE_ENTRY ?? "1")
    .trim()
    .toLowerCase(),
);
const MIN_CSV_LINES = Number(
  process.env.OMR_DEMO_SMOKE_MIN_CSV_LINES ||
    Math.max(2, 1 + (sample.images?.length || 1)),
);
const READY_MS = Number(process.env.OMR_DEMO_SMOKE_READY_MS || 180_000);
const RUN_MS = Number(process.env.OMR_DEMO_SMOKE_RUN_MS || 300_000);

function waitForPort(port, host, timeoutMs) {
  const started = Date.now();
  return new Promise((resolveWait, reject) => {
    const attempt = () => {
      const socket = createConnection({ port, host }, () => {
        socket.end();
        resolveWait();
      });
      socket.on("error", () => {
        socket.destroy();
        if (Date.now() - started > timeoutMs) {
          reject(new Error(`Timed out waiting for ${host}:${port}`));
          return;
        }
        setTimeout(attempt, 200);
      });
    };
    attempt();
  });
}

async function main() {
  const server = spawn(process.execPath, ["serve_demo.mjs"], {
    cwd: __dirname,
    env: {
      ...process.env,
      OMR_PYODIDE_PORT: String(PORT),
      OMR_PYODIDE_HOST: HOST,
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
  let serverLog = "";
  server.stdout.on("data", (chunk) => {
    serverLog += chunk.toString();
  });
  server.stderr.on("data", (chunk) => {
    serverLog += chunk.toString();
  });

  const shutdown = async () => {
    if (!server.killed) {
      server.kill("SIGTERM");
    }
  };

  try {
    await waitForPort(PORT, HOST, 15_000);
    const browser = await chromium.launch({ headless: true });
    const page = await browser.newPage();
    const pageErrors = [];
    page.on("pageerror", (error) => {
      pageErrors.push(String(error));
    });

    const params = new URLSearchParams({
      sample: SAMPLE,
      run: "1",
      entry: USE_ENTRY ? "1" : "0",
      checked: "1",
    });
    const url = `http://${HOST}:${PORT}/pyodide/demo/?${params.toString()}`;
    console.log(`Opening ${url}`);
    await page.goto(url, { waitUntil: "domcontentloaded", timeout: 60_000 });

    await page.waitForFunction(
      () => {
        const status = document.getElementById("status")?.textContent || "";
        return (
          status.startsWith("Ready") ||
          status.startsWith("Running") ||
          status.startsWith("Sheet ") ||
          status.startsWith("Processing")
        );
      },
      null,
      { timeout: READY_MS },
    );
    console.log("Runtime ready (or already running).");

    await page.waitForFunction(
      () => {
        const status = document.getElementById("status")?.textContent || "";
        const csv = document.getElementById("csv")?.textContent || "";
        if (status.startsWith("Error:")) {
          throw new Error(status);
        }
        return status.startsWith("Done") && csv.trim().length > 0;
      },
      null,
      { timeout: RUN_MS },
    );

    const { status, csv, timingRows, previewSrc, useEntryChecked } =
      await page.evaluate(() => {
        const rows = [
          ...document.querySelectorAll("#timing-body tr"),
        ].map((row) => row.textContent?.trim() || "");
        return {
          status: document.getElementById("status")?.textContent || "",
          csv: document.getElementById("csv")?.textContent || "",
          timingRows: rows,
          previewSrc:
            document.getElementById("preview")?.getAttribute("src") || "",
          useEntryChecked: Boolean(
            document.getElementById("use-entry")?.checked,
          ),
        };
      });

    await browser.close();

    if (!status.startsWith("Done")) {
      throw new Error(`Expected Done status, got: ${status}`);
    }
    if (useEntryChecked !== USE_ENTRY) {
      throw new Error(
        `Expected entry checkbox=${USE_ENTRY}, got ${useEntryChecked}`,
      );
    }
    const csvLines = csv
      .trim()
      .split(/\r?\n/)
      .filter((line) => line.length > 0);
    if (!csv.includes(",") || csvLines.length < MIN_CSV_LINES) {
      throw new Error(
        `CSV looks incomplete (need >= ${MIN_CSV_LINES} lines):\n${csv.slice(0, 200)}`,
      );
    }
    const meaningfulTimings = timingRows.filter(
      (row) => row && !row.includes("Timings appear"),
    );
    if (meaningfulTimings.length < 2) {
      throw new Error(`Expected timing rows, got: ${JSON.stringify(timingRows)}`);
    }
    if (pageErrors.length) {
      throw new Error(`Page errors:\n${pageErrors.join("\n")}`);
    }

    console.log(`OK: ${SAMPLE} (entry=${USE_ENTRY})`);
    console.log(`  status: ${status}`);
    console.log(`  csv lines: ${csvLines.length} (min ${MIN_CSV_LINES})`);
    console.log(`  timing rows: ${meaningfulTimings.length}`);
    console.log(`  preview: ${previewSrc ? "yes" : "no"}`);
  } catch (error) {
    console.error(error);
    if (serverLog.trim()) {
      console.error("--- serve_demo log ---");
      console.error(serverLog.trim().slice(-4000));
    }
    process.exitCode = 1;
  } finally {
    await shutdown();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
