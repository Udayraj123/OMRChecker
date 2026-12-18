// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Walks a folder tree the way src/entry.py process_directory_wise does: each folder uses the
// nearest template.json and config.json above it, and sub-folders are visited after the folder.
// The per-folder decisions come from folder_plan.gen.ts; this file only lists the tree.
import {
  folder_action,
  folder_is_empty,
  subfolder_names,
  template_inherited,
} from "../utils/folder_plan.gen.js";
import { planSheetFiles, type FolderSource } from "./folder_source.js";

export interface FolderTree {
  readonly name: string;
  readonly path: string;
  readonly source: FolderSource;
  children(): Promise<FolderTree[]>;
}

export interface FolderPlanEntry {
  path: string;
  action: string;
  sheets: string[];
  empty: boolean;
  templateOwner: string | null;
  configOwner: string | null;
}

async function visit(
  folder: FolderTree,
  inheritedTemplate: string | null,
  inheritedConfig: string | null,
  entries: FolderPlanEntry[],
): Promise<void> {
  const names = await folder.source.fileNames();
  const hasOwnTemplate = names.includes("template.json");
  const hasOwnConfig = names.includes("config.json");
  const { sheets } = await planSheetFiles(folder.source);
  const children = await folder.children();
  const templateOwner = hasOwnTemplate ? folder.path : inheritedTemplate;
  const configOwner = hasOwnConfig ? folder.path : inheritedConfig;
  entries.push({
    path: folder.path,
    action: folder_action(
      sheets.length > 0,
      template_inherited(hasOwnTemplate, inheritedTemplate !== null),
    ),
    sheets,
    empty: folder_is_empty(sheets.length > 0, children.length > 0),
    templateOwner,
    configOwner,
  });
  const sortedNames = subfolder_names(children.map((child) => child.name));
  for (const childName of sortedNames) {
    const child = children.find((candidate) => candidate.name === childName);
    if (child !== undefined) {
      await visit(child, templateOwner, configOwner, entries);
    }
  }
}

// Plan only: the caller decides what to do with each entry (Python raises for "no_template").
export async function planFolderTree(root: FolderTree): Promise<FolderPlanEntry[]> {
  const entries: FolderPlanEntry[] = [];
  await visit(root, null, null, entries);
  return entries;
}

// File System Access adapter: a directory handle as a FolderTree, children read on demand.
export function folderTreeFromHandle(
  handle: FileSystemDirectoryHandle,
  path: string,
): FolderTree {
  return {
    name: handle.name,
    path,
    source: {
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
        const file = await (await handle.getFileHandle(name)).getFile();
        return new Uint8Array(await file.arrayBuffer());
      },
    },
    async children(): Promise<FolderTree[]> {
      const result: FolderTree[] = [];
      for await (const entry of handle.values()) {
        if (entry.kind === "directory") {
          result.push(folderTreeFromHandle(entry, `${path}/${entry.name}`));
        }
      }
      return result;
    },
  };
}
