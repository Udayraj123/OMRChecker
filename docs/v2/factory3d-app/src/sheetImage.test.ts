import { describe, expect, test } from "vitest";

import { sheetImagePath } from "./paint/preprocessorPreview.ts";
import type { FactoryEvent } from "./types/index.ts";

const finished = (seq: number, kind: string, sheet: string, attrs: object) =>
  ({ seq, kind, sheet_id: sheet, status: "finished", attrs }) as FactoryEvent;

const cropped = finished(1, "omr.file.preprocessor.crop_page", "a", {
  preview_pre: "a/pre.jpg",
  preview_post: "a/post.jpg",
});

describe("sheetImagePath", () => {
  test("uses the sheet image of a template without preprocessors", () => {
    const events = [
      finished(1, "omr.file.preprocessing", "a", { preview_sheet: "a/sheet.jpg" }),
      finished(2, "omr.file.preprocessing", "b", { preview_sheet: "b/sheet.jpg" }),
    ];
    expect(sheetImagePath(events, "a")).toBe("a/sheet.jpg");
  });

  test("prefers the sheet image over preprocessor previews", () => {
    const events = [
      cropped,
      finished(2, "omr.file.preprocessing", "a", { preview_sheet: "a/sheet.jpg" }),
    ];
    expect(sheetImagePath(events, "a")).toBe("a/sheet.jpg");
  });

  test("falls back to the last preprocessor preview for older traces", () => {
    expect(sheetImagePath([cropped], "a")).toBe("a/post.jpg");
    expect(sheetImagePath([cropped], "b")).toBeNull();
  });
});
