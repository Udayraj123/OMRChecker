// Regenerates the Python-produced TS fixtures when they are stale: a file is missing or the Python
// inputs changed since the last run (src/tests/port/regenerate_fixtures.py, --if-stale).
// `npm test` runs this first (pretest); `npm run fixtures` (or --force) regenerates them all.
import { spawnSync } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const tsRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = resolve(tsRoot, "..");
const force = process.argv.includes("--force");

const command = ["-m", "src.tests.port.regenerate_fixtures"];
if (!force) {
  command.push("--if-stale");
}
const viaUv = spawnSync("uv", ["--version"], { stdio: "ignore" });
const run =
  viaUv.status === 0
    ? spawnSync("uv", ["run", "python", ...command], {
        cwd: repoRoot,
        stdio: "inherit",
      })
    : spawnSync("python3", command, { cwd: repoRoot, stdio: "inherit" });
if (run.status !== 0) {
  console.error("fixture generation failed");
  process.exit(run.status ?? 1);
}
