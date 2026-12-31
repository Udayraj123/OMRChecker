/**
 * Browser smoke test for a built plant: loads a sample, steps playback through
 * several bays and fails on any uncaught exception or console error.
 *
 * Usage: node scripts/plant_smoke.mjs [url] [sampleId]
 *   url       defaults to http://127.0.0.1:8765/ (serve with `npm run preview`)
 *   sampleId  defaults to community/DomBrzezinski
 * Set CHROME_BIN to a headless Chrome or Chromium binary; otherwise the newest
 * Playwright headless shell under ~/.cache/ms-playwright is used.
 */
import { openHeadlessPage, sleep } from "./headless_page.mjs";

const BAYS = ["track.bubbles_interpret", "collector", "evaluate"];
const STEPS_PER_BAY = 70;

async function main() {
  const url = process.argv[2] ?? "http://127.0.0.1:8765/";
  const sampleId = process.argv[3] ?? "community/DomBrzezinski";
  const { send, run, problems, close } = await openHeadlessPage();
  await send("Page.navigate", { url });
  await sleep(4000);
  if ((await run("typeof window.__factory3dDemo")) !== "object") {
    problems.push("window.__factory3dDemo is missing: the plant did not mount");
  } else {
    await run(`window.__factory3dDemo.loadSample(${JSON.stringify(sampleId)})`);
    await sleep(1500);
    for (const bay of BAYS) {
      await run(`window.__factory3dDemo.selectBay(${JSON.stringify(bay)})`);
      for (let step = 0; step < STEPS_PER_BAY; step += 1) {
        await run(
          'window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight" }))',
        );
        await sleep(25);
      }
      await sleep(900);
      if (bay === "track.bubbles_interpret") {
        const hint = await run(
          'document.getElementById("face-hint")?.textContent ?? ""',
        );
        if (!/pace (think|quick|normal)/.test(String(hint))) {
          problems.push(`bubbles room hint reports no pace: "${hint}"`);
        }
      }
    }
  }
  await close();
  console.log(`plant smoke: ${problems.length} problem(s)`);
  for (const problem of problems.slice(0, 8))
    console.log(` - ${String(problem).slice(0, 300)}`);
  process.exit(problems.length ? 1 : 0);
}

await main();
