// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Mirrors src/processors/exceptions.py SheetDetectionError: same fields, same codes (requirement R10).

export interface SheetDetectionOptions {
  stage: string;
  code: string;
  suggestedActions?: string[];
  details?: Record<string, string>;
}

export class SheetDetectionError extends Error {
  readonly stage: string;
  readonly code: string;
  readonly suggestedActions: string[];
  readonly details: Record<string, string>;

  constructor(message: string, options: SheetDetectionOptions) {
    super(message);
    this.name = "SheetDetectionError";
    this.stage = options.stage;
    this.code = options.code;
    this.suggestedActions = [...(options.suggestedActions ?? [])];
    this.details = { ...(options.details ?? {}) };
  }
}
