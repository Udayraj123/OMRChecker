// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { PlaygroundShell } from "./playground/PlaygroundShell.tsx";
import { BaySheets, SpanList } from "./ui/faceplate/SheetButtons.tsx";
import { PassWave } from "./ui/faceplate/Readouts.tsx";
import { HelpOverlay } from "./ui/HelpOverlay.tsx";
import { CrumbTrail } from "./ui/hud/Crumbs.tsx";

const ignore = () => undefined;

describe("page components", () => {
  it("renders the ids the plant scripts rely on", () => {
    const html = renderToStaticMarkup(<PlaygroundShell />);
    for (const id of ["viewport", "sample", "seek", "faceplate", "children"]) {
      expect(html).toContain(`id="${id}"`);
    }
    expect(html).toContain('<div id="crumbs"><span>run</span></div>');
    expect(html).toContain('<span id="clock">seq 0 / 0</span>');
  });

  it("lists the sheets at a bay as buttons", () => {
    const html = renderToStaticMarkup(
      <BaySheets bay={{ label: "split", sheetIds: ["a.jpg"] }} onPick={ignore} />,
    );
    expect(html).toContain('<button type="button" data-sheet="a.jpg">a.jpg</button>');
    expect(html).toContain("· 1 sheet(s) here");
  });

  it("escapes span text and shows the note", () => {
    const html = renderToStaticMarkup(
      <SpanList
        spans={[{ spanId: "s", hasKids: true, kind: "<b>", meta: "finished" }]}
        note="Showing 1 of 2 spans."
        onPick={ignore}
      />,
    );
    expect(html).toContain('class="has-kids" data-span="s"');
    expect(html).toContain("&lt;b&gt;");
    expect(html).toContain("Showing 1 of 2 spans.");
  });

  it("says when there are no pass waves", () => {
    const html = renderToStaticMarkup(
      <PassWave wave={{ rows: [], reduceFinished: false }} />,
    );
    expect(html).toContain("pass waves · no field ops yet");
  });

  it("leaves the last crumb unclickable", () => {
    const html = renderToStaticMarkup(
      <CrumbTrail
        crumbs={[
          { id: null, label: "run", kind: "run" },
          { id: "s", label: "file", kind: "omr.file" },
        ]}
        onPick={ignore}
      />,
    );
    expect(html).toBe(
      '<button type="button" data-depth="0">run</button><span> / </span><span>file</span>',
    );
  });

  it("lists the camera controls and things to try in help", () => {
    const html = renderToStaticMarkup(<HelpOverlay />);
    expect(html).toContain("Right-drag or Shift-drag");
    expect(html).toContain("Space/E up");
    expect(html).toContain("Things to try");
  });
});
