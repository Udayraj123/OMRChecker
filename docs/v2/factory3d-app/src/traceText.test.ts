import { gzipSync } from "node:zlib";

import { describe, expect, test } from "vitest";

import { decodeTraceText } from "./domain/traceText.ts";

const lines = '{"kind":"a","field_id":"α"}\n'.repeat(3);

describe("decodeTraceText", () => {
  test("unzips a gzipped trace", async () => {
    const bytes = new Uint8Array(gzipSync(lines));
    expect(await decodeTraceText(bytes.buffer)).toBe(lines);
  });

  test("reads a plain trace, which is also what a server that unzips sends", async () => {
    const bytes = new TextEncoder().encode(lines);
    expect(await decodeTraceText(bytes.buffer)).toBe(lines);
  });
});
