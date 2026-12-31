// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Folder access for the browser run of src/entry.py. The rules (which names are sheets, their
// order) are generated in folder_plan.gen.ts; this module only lists names and reads bytes.
import { csv_row_line, is_pdf_name, omr_file_names } from "../utils/folder_plan.gen.js";

export interface FolderSource {
  fileNames(): Promise<string[]>;
  readFile(name: string): Promise<Uint8Array>;
}

export interface SheetPlan {
  sheets: string[];
  skippedPdfs: string[];
}

// PDFs are skipped in the browser (pdf_input = skip); the planner reports them for a visible warning.
export async function planSheetFiles(source: FolderSource): Promise<SheetPlan> {
  const names = await source.fileNames();
  return {
    sheets: omr_file_names(names, false),
    skippedPdfs: names.filter((name) => is_pdf_name(name)).sort(),
  };
}

// File System Access adapter: reads a directory the user picked with showDirectoryPicker.
export function folderSourceFromHandle(
  handle: FileSystemDirectoryHandle,
): FolderSource {
  return {
    async fileNames(): Promise<string[]> {
      const names: string[] = [];
      for await (const entry of handle.values()) {
        if (entry.kind === "file") {
          names.push(entry.name);
        }
      }
      return names;
    },
    async readFile(name: string): Promise<Uint8Array> {
      const fileHandle = await handle.getFileHandle(name);
      const file = await fileHandle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    },
  };
}

// Output sink: appends text to a named file in the output folder (Python: append_sheet_row).
export interface FolderSink {
  exists(name: string): Promise<boolean>;
  appendText(name: string, text: string): Promise<void>;
  // Writes a whole file, creating sub-folders such as "Evaluations/" when missing (Python: to_csv).
  replaceText(path: string, text: string): Promise<void>;
}

// One CSV row per sheet, with every field quoted like pandas QUOTE_NONNUMERIC.
export async function appendSheetRow(
  sink: FolderSink,
  fileName: string,
  values: string[],
): Promise<void> {
  await sink.appendText(fileName, csv_row_line(values));
}

// File System Access adapter: appends to a file in the picked folder, creating it if needed.
export function folderSinkFromHandle(handle: FileSystemDirectoryHandle): FolderSink {
  return {
    async exists(name: string): Promise<boolean> {
      try {
        await handle.getFileHandle(name);
        return true;
      } catch (error) {
        if (error instanceof DOMException && error.name === "NotFoundError") {
          return false;
        }
        throw error;
      }
    },
    async appendText(name: string, text: string): Promise<void> {
      const fileHandle = await handle.getFileHandle(name, { create: true });
      const file = await fileHandle.getFile();
      const writable = await fileHandle.createWritable({ keepExistingData: true });
      await writable.seek(file.size);
      await writable.write(text);
      await writable.close();
    },
    async replaceText(path: string, text: string): Promise<void> {
      const parts = path.split("/");
      const fileName = parts.pop() ?? "";
      let directory = handle;
      for (const part of parts) {
        directory = await directory.getDirectoryHandle(part, { create: true });
      }
      const fileHandle = await directory.getFileHandle(fileName, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(text);
      await writable.close();
    },
  };
}
