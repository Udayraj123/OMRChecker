// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Target behaviour for the browser folder run: the Python flow in src/entry.py, reached through
// the File System Access API. Open todos fail with a todo marker until their adapter exists.
import assert from "node:assert/strict";
import { test } from "node:test";

import { sheet_destination, subfolder_names } from "../utils/folder_plan.gen.js";
import { runFolderSheets, type SheetOutcome } from "./folder_run.js";
import {
  appendSheetRow,
  type FolderSink,
  type FolderSource,
  planSheetFiles,
} from "./folder_source.js";

function memorySource(names: string[]): FolderSource {
  return {
    fileNames: () => Promise.resolve(names),
    readFile: () => Promise.resolve(new Uint8Array(0)),
  };
}

void test("collects OMR images in sorted order with case-insensitive extensions", async () => {
  const plan = await planSheetFiles(
    memorySource(["b.JPG", "a.png", "notes.txt", "C.jpeg", "d.pdf"]),
  );

  assert.deepEqual(plan.sheets, ["C.jpeg", "a.png", "b.JPG"]);
  assert.deepEqual(plan.skippedPdfs, ["d.pdf"]);
});

void test("routes each sheet to Errors, MultiMarked or Results like record_sheet_row", () => {
  const cases: [boolean, boolean, boolean, boolean, string][] = [
    [true, false, false, false, "Errors"],
    [true, true, true, true, "Errors"],
    [false, true, false, false, "MultiMarked"],
    [false, false, true, true, "MultiMarked"],
    [false, false, true, false, "Results"],
    [false, false, false, true, "Results"],
    [false, false, false, false, "Results"],
  ];
  for (const [noMarker, identifier, multi, filterOut, expected] of cases) {
    assert.equal(sheet_destination(noMarker, identifier, multi, filterOut), expected);
  }
});

function memorySink(initial: Record<string, string> = {}): FolderSink & {
  files: Map<string, string>;
} {
  const files = new Map(Object.entries(initial));
  return {
    files,
    exists: (name) => Promise.resolve(files.has(name)),
    appendText: (name, text) => {
      files.set(name, (files.get(name) ?? "") + text);
      return Promise.resolve();
    },
    replaceText: (path, text) => {
      files.set(path, text);
      return Promise.resolve();
    },
  };
}

const RESPONSE_COLUMNS = ["q1", "q2"];

void test("appends one CSV row per sheet in the Python column order", async () => {
  const sink = memorySink();
  await appendSheetRow(sink, "a.png", [
    "a.png",
    "/in/a.png",
    "/out/a.png",
    "3.5",
    "A",
    "B",
  ]);
  await appendSheetRow(sink, "a.png", ['b "x"', "p,q", "/out/b.png", "NA", ""]);

  assert.equal(
    sink.files.get("a.png"),
    '"a.png","/in/a.png","/out/a.png","3.5","A","B"\n' +
      '"b ""x""","p,q","/out/b.png","NA",""\n',
  );
});

const fallbackOutcome: SheetOutcome = {
  noMarker: false,
  identifierMultiMarked: false,
  multiMarked: false,
  score: "0",
  response: ["", ""],
  explanationRows: null,
};

void test("writes headers once, routes sheets, and processes them in sorted order", async () => {
  const outcomes: Record<string, SheetOutcome> = {
    "1.png": {
      noMarker: false,
      identifierMultiMarked: false,
      multiMarked: false,
      score: "9",
      response: ["A", "B"],
      explanationRows: null,
    },
    "2.png": {
      noMarker: true,
      identifierMultiMarked: false,
      multiMarked: false,
      score: "",
      response: [],
      explanationRows: null,
    },
    "3.png": {
      noMarker: false,
      identifierMultiMarked: false,
      multiMarked: true,
      score: "",
      response: ["C", ""],
      explanationRows: null,
    },
    "4.png": {
      noMarker: false,
      identifierMultiMarked: false,
      multiMarked: false,
      score: "7",
      response: ["D", "D"],
      explanationRows: null,
    },
  };
  const sink = memorySink();
  const report = await runFolderSheets(
    memorySource(["4.png", "2.png", "3.png", "1.png", "5.PDF"]),
    sink,
    {
      responseColumns: RESPONSE_COLUMNS,
      hourLabel: "09AM",
      filterOutMultiMarked: true,
    },
    (fileName) => Promise.resolve(outcomes[fileName] ?? fallbackOutcome),
  );

  const header = '"file_id","input_path","output_path","score","q1","q2"\n';
  assert.equal(report.sheets, 4);
  assert.deepEqual(report.skippedPdfs, ["5.PDF"]);
  assert.equal(
    sink.files.get("Results_09AM.csv"),
    header +
      '"1.png","1.png","1.png","9","A","B"\n' +
      '"4.png","4.png","4.png","7","D","D"\n',
  );
  assert.equal(
    sink.files.get("MultiMarkedFiles.csv"),
    header + '"3.png","3.png","3.png","NA","C",""\n',
  );
  assert.equal(
    sink.files.get("ErrorFiles.csv"),
    header + '"2.png","2.png","2.png","NA","",""\n',
  );
});

void test("does not repeat headers in files that already exist", async () => {
  const sink = memorySink({
    "ErrorFiles.csv": "existing\n",
    "MultiMarkedFiles.csv": "m\n",
    "Results_09AM.csv": "r\n",
  });
  await runFolderSheets(
    memorySource([]),
    sink,
    {
      responseColumns: RESPONSE_COLUMNS,
      hourLabel: "09AM",
      filterOutMultiMarked: false,
    },
    () => Promise.reject(new Error("unused")),
  );

  assert.equal(sink.files.get("ErrorFiles.csv"), "existing\n");
  assert.equal(sink.files.get("MultiMarkedFiles.csv"), "m\n");
  assert.equal(sink.files.get("Results_09AM.csv"), "r\n");
});

void test("sub-folders are visited in sorted order", () => {
  assert.deepEqual(subfolder_names(["zeta", "Alpha", "beta"]), [
    "Alpha",
    "beta",
    "zeta",
  ]);
});
