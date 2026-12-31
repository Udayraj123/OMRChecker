// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * Drive one headless Chrome page over the DevTools protocol, without Playwright.
 * Each launch gets its own profile and debug port and is killed on close().
 */
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";

export const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

function findChrome() {
  if (process.env.CHROME_BIN) return process.env.CHROME_BIN;
  const cache = join(homedir(), ".cache", "ms-playwright");
  const shells = existsSync(cache)
    ? readdirSync(cache).filter((name) => name.startsWith("chromium_headless_shell"))
    : [];
  const newest = shells.sort().at(-1);
  if (!newest) throw new Error("Set CHROME_BIN: no Playwright headless shell found");
  return join(cache, newest, "chrome-headless-shell-linux64", "chrome-headless-shell");
}

async function pageSocket(profileDir) {
  const portFile = join(profileDir, "DevToolsActivePort");
  for (let attempt = 0; attempt < 80; attempt += 1) {
    try {
      const port = readFileSync(portFile, "utf8").split("\n")[0];
      const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
      const page = targets.find((target) => target.type === "page");
      if (page) return new WebSocket(page.webSocketDebuggerUrl);
    } catch {
      // the browser is still starting
    }
    await sleep(250);
  }
  throw new Error("Chrome DevTools endpoint did not come up");
}

export async function openHeadlessPage({ width = 1400, height = 900 } = {}) {
  const profileDir = mkdtempSync(join(tmpdir(), "plant-chrome-"));
  const browser = spawn(
    findChrome(),
    [
      "--no-sandbox",
      "--use-gl=angle",
      "--use-angle=swiftshader",
      "--enable-unsafe-swiftshader",
      "--remote-debugging-port=0",
      `--user-data-dir=${profileDir}`,
      `--window-size=${width},${height}`,
      "about:blank",
    ],
    { stdio: "ignore", detached: true },
  );
  // The browser leads its own process group, so it outlives us unless killed here.
  const killBrowser = () => {
    try {
      process.kill(-browser.pid, "SIGKILL");
    } catch {
      // already gone
    }
  };
  const onSignal = () => process.exit(1);
  process.once("exit", killBrowser);
  process.once("SIGINT", onSignal);
  process.once("SIGTERM", onSignal);
  const socket = await pageSocket(profileDir);
  await new Promise((done) => {
    socket.onopen = done;
  });
  const problems = [];
  const waiting = new Map();
  let nextId = 0;
  socket.onmessage = (message) => {
    const data = JSON.parse(message.data);
    if (data.id && waiting.has(data.id)) {
      waiting.get(data.id)(data.result ?? data.error);
      waiting.delete(data.id);
    }
    if (data.method === "Runtime.exceptionThrown") {
      const details = data.params.exceptionDetails;
      problems.push(details.exception?.description ?? details.text);
    }
    if (data.method === "Runtime.consoleAPICalled" && data.params.type === "error") {
      const text = data.params.args.map((arg) => arg.value ?? arg.description);
      problems.push(`console.error: ${text.join(" ")}`);
    }
  };
  const send = (method, params = {}) =>
    new Promise((done) => {
      nextId += 1;
      waiting.set(nextId, done);
      socket.send(JSON.stringify({ id: nextId, method, params }));
    });
  const run = async (expression) => {
    const reply = await send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (reply.exceptionDetails) {
      const details = reply.exceptionDetails;
      problems.push(details.exception?.description ?? details.text);
    }
    return reply.result?.value;
  };
  const close = async () => {
    socket.close();
    const exited = new Promise((done) => browser.once("exit", done));
    killBrowser();
    await exited;
    process.off("exit", killBrowser);
    process.off("SIGINT", onSignal);
    process.off("SIGTERM", onSignal);
    rmSync(profileDir, { recursive: true, force: true, maxRetries: 5 });
  };
  await send("Runtime.enable");
  await send("Page.enable");
  return { send, run, problems, close };
}
