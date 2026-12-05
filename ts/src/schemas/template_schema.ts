// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Validates template.json like production open_template_with_defaults: defaults are merged
// first, then the merged document is checked against the exported template schema
// (Draft 2020-12). Parity with Python is gated by template_schema.test.ts.

import { Ajv2020, type ErrorObject } from "ajv/dist/2020.js";
import deepmerge from "deepmerge";

import templateDefaults from "./generated/template_defaults.json" with { type: "json" };
import templateSchema from "./generated/template_schema.json" with { type: "json" };

export interface TemplateIssue {
  path: string;
  message: string;
}

export class TemplateValidationError extends Error {
  readonly issues: TemplateIssue[];

  constructor(issues: TemplateIssue[]) {
    const summary = issues.map((issue) => `${issue.path}: ${issue.message}`).join("; ");
    super(`Invalid template.json: ${summary}`);
    this.name = "TemplateValidationError";
    this.issues = [...issues];
  }
}

const validateMerged = new Ajv2020({ allErrors: true }).compile(templateSchema);

// Mirrors Python OVERRIDE_MERGER: dicts merge key by key; lists and scalars are replaced.
export function mergeOverDefaults(defaults: unknown, user: unknown): unknown {
  const replaceArrays = (_target: unknown[], source: unknown[]): unknown[] => source;
  return deepmerge(defaults as object, user as object, { arrayMerge: replaceArrays });
}

function describePath(error: ErrorObject): string {
  return error.instancePath === "" ? "/" : error.instancePath;
}

export function mergeTemplateDefaults(userTemplate: unknown): unknown {
  return mergeOverDefaults(templateDefaults, userTemplate);
}

export function findTemplateIssues(userTemplate: unknown): TemplateIssue[] {
  const merged = mergeTemplateDefaults(userTemplate);
  if (validateMerged(merged)) {
    return [];
  }
  return (validateMerged.errors ?? []).map((error) => ({
    path: describePath(error),
    message: error.message ?? "is invalid",
  }));
}

// Returns the defaults-merged template; throws when production would reject it.
export function openTemplateWithDefaults(userTemplate: unknown): unknown {
  const issues = findTemplateIssues(userTemplate);
  if (issues.length > 0) {
    throw new TemplateValidationError(issues);
  }
  return mergeTemplateDefaults(userTemplate);
}
