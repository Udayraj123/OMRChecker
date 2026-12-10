// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  folder_action,
  folder_is_empty,
  template_inherited,
} from "../utils/folder_plan.gen.js";
import { type FolderTree, planFolderTree } from "./folder_tree.js";

interface Spec {
  files?: string[];
  children?: Record<string, Spec>;
}

function tree(name: string, path: string, spec: Spec): FolderTree {
  return {
    name,
    path,
    source: {
      fileNames: () => Promise.resolve(spec.files ?? []),
      readFile: () => Promise.resolve(new Uint8Array(0)),
    },
    children: () =>
      Promise.resolve(
        Object.entries(spec.children ?? {}).map(([childName, childSpec]) =>
          tree(childName, `${path}/${childName}`, childSpec),
        ),
      ),
  };
}

void test("each folder inherits the nearest template and sub-folders follow in sorted order", async () => {
  const root = tree("root", "root", {
    files: ["a.png", "template.json", "config.json"],
    children: {
      nested: {
        files: ["c.png"],
        children: { deep: { files: ["d.png", "template.json"] } },
      },
      child: { files: ["b.jpg"] },
      empty: {},
    },
  });

  const plan = await planFolderTree(root);

  assert.deepEqual(
    plan.map((entry) => [
      entry.path,
      entry.action,
      entry.templateOwner,
      entry.configOwner,
    ]),
    [
      ["root", "process", "root", "root"],
      ["root/child", "process", "root", "root"],
      ["root/empty", "none", "root", "root"],
      ["root/nested", "process", "root", "root"],
      ["root/nested/deep", "process", "root/nested/deep", "root"],
    ],
  );
  assert.equal(plan.find((entry) => entry.path === "root/empty")?.empty, true);
  assert.equal(plan.find((entry) => entry.path === "root/child")?.empty, false);
});

void test("sheets without any template above them are planned as no_template", async () => {
  const root = tree("root", "root", {
    children: { only: { files: ["x.png"] } },
  });

  const plan = await planFolderTree(root);

  assert.deepEqual(
    plan.map((entry) => [entry.path, entry.action]),
    [
      ["root", "none"],
      ["root/only", "no_template"],
    ],
  );
});

void test("the folder rules match their truth tables", () => {
  assert.equal(folder_is_empty(false, false), true);
  assert.equal(folder_is_empty(false, true), false);
  assert.equal(folder_is_empty(true, false), false);
  assert.equal(folder_action(true, true), "process");
  assert.equal(folder_action(true, false), "no_template");
  assert.equal(folder_action(false, true), "none");
  assert.equal(template_inherited(false, true), true);
  assert.equal(template_inherited(false, false), false);
});
