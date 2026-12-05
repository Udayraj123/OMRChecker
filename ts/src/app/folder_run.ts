// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Hand-written orchestration of src/entry.py process_directory_files for one folder: it reads
// sheets, writes the three CSV headers once, and appends each row to its file in input order.
// Routing, names, headers and row text are generated in folder_plan.gen.ts.
import {
  csv_row_line,
  explanation_file_name,
  manual_file_name,
  results_file_name,
  sheet_destination,
  sheet_header,
  sheet_row,
} from "../utils/folder_plan.gen.js";
import { planSheetFiles, type FolderSink, type FolderSource } from "./folder_source.js";
import type { SheetFieldMeans } from "../algorithm/template/template_sheet.js";

export interface SheetOutcome {
  noMarker: boolean;
  identifierMultiMarked: boolean;
  multiMarked: boolean;
  score: string;
  response: string[];
  // Explanation table (header first) when should_export_explanation_csv is on; null otherwise.
  explanationRows: string[][] | null;
  // Per-field bubble means of the sheet, for the threshold debug view; absent for a sheet without a marker.
  fieldMeans?: SheetFieldMeans[];
}

export interface FolderRunOptions {
  responseColumns: string[];
  hourLabel: string;
  filterOutMultiMarked: boolean;
}

export interface FolderRunReport {
  sheets: number;
  skippedPdfs: string[];
}

// Python: TemplateDirectoryHandler output files, created with a header row when missing.
function outputFileFor(sheet: string, hourLabel: string): string {
  return sheet === "Results" ? results_file_name(hourLabel) : manual_file_name(sheet);
}

async function writeMissingHeaders(
  sink: FolderSink,
  options: FolderRunOptions,
): Promise<void> {
  const header = csv_row_line(sheet_header(options.responseColumns));
  for (const sheet of ["Results", "MultiMarked", "Errors"]) {
    const name = outputFileFor(sheet, options.hourLabel);
    if (!(await sink.exists(name))) {
      await sink.appendText(name, header);
    }
  }
}

export async function runFolderSheets(
  source: FolderSource,
  sink: FolderSink,
  options: FolderRunOptions,
  processSheet: (fileName: string, bytes: Uint8Array) => Promise<SheetOutcome>,
): Promise<FolderRunReport> {
  const plan = await planSheetFiles(source);
  await writeMissingHeaders(sink, options);
  for (const fileName of plan.sheets) {
    const outcome = await processSheet(fileName, await source.readFile(fileName));
    const destination = sheet_destination(
      outcome.noMarker,
      outcome.identifierMultiMarked,
      outcome.multiMarked,
      options.filterOutMultiMarked,
    );
    const isError = destination === "Errors";
    const row = sheet_row(
      fileName,
      fileName,
      fileName,
      isError || destination === "MultiMarked" ? "NA" : outcome.score,
      isError ? options.responseColumns.map(() => "") : outcome.response,
    );
    await sink.appendText(
      outputFileFor(destination, options.hourLabel),
      csv_row_line(row),
    );
    if (outcome.explanationRows !== null && !isError) {
      const lines = outcome.explanationRows.map((cells) => csv_row_line(cells));
      await sink.replaceText(explanation_file_name(fileName), lines.join(""));
    }
  }
  return { sheets: plan.sheets.length, skippedPdfs: plan.skippedPdfs };
}
