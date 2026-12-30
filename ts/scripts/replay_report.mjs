// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays every recorded Python call and writes a JSON report for scripts/plot_ts_replay.py.
// Usage (from ts/, after npm run build via npm test): node scripts/replay_report.mjs [out.json]

import { mkdirSync, writeFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  describeMismatch,
  fixturePaths,
  loadCalls,
  replayCall,
} from "../dist/testing/replay_core.js";

const here = dirname(fileURLToPath(import.meta.url));
const outPath = resolve(
  process.argv[2] ?? resolve(here, "../../outputs/ts-replay/replay_report.json"),
);

const outcomes = [];
for (const path of fixturePaths) {
  for (const call of loadCalls([path])) {
    const outcome = replayCall(call);
    outcomes.push({
      fixture: basename(path),
      function: outcome.function,
      ok: outcome.ok,
      microseconds: outcome.microseconds,
      mismatch: outcome.ok ? null : describeMismatch(outcome),
    });
  }
}

const passed = outcomes.filter((outcome) => outcome.ok).length;
const report = {
  generatedAt: new Date().toISOString(),
  total: outcomes.length,
  passed,
  failed: outcomes.length - passed,
  outcomes,
};
mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, JSON.stringify(report));
console.log(
  `replayed ${report.total} calls: ${passed} exact, ${report.failed} mismatched -> ${outPath}`,
);
