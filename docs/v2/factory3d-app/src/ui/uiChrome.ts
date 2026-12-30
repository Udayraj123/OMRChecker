/**
 * Faceplate layout clamps + plant keyboard action map (pure).
 * Components own the listeners; the plant owns play/seek side effects.
 */

export function keyboardTargetIsEditable(target: EventTarget | null) {
  if (!target || !(target instanceof Element)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  return "isContentEditable" in target && Boolean(target.isContentEditable);
}

export function clampFaceplateWidthPx(px: number, innerWidth = window.innerWidth) {
  return Math.max(260, Math.min(Math.floor(innerWidth * 0.78), Math.round(px)));
}

export function clampEventLogHeightPx(px: number, innerHeight = window.innerHeight) {
  return Math.max(80, Math.min(Math.floor(innerHeight * 0.7), Math.round(px)));
}

/** CSS `right` for crumbs/metrics sitting beside the faceplate. */
export function faceplateBesideRightCss(widthPx: number, gapRem = 1.1) {
  return `calc(${widthPx}px + ${gapRem}rem)`;
}

export type PlantKeyAction =
  | "toggleHelp"
  | "closeHelp"
  | "toggleFly"
  | "togglePlay"
  | "stepForward"
  | "stepBackward"
  | "evalScrollDown"
  | "evalScrollUp"
  | "evalFocusPrev"
  | "evalFocusNext"
  | "goUp"
  | "goHome"
  | "goEnd"
  | "speedUp"
  | "speedDown"
  | "escapeUp";

/** Map a keydown to a plant action id (or null). */
export function resolvePlantKeyAction(
  key: string,
  {
    helpOpen = false,
    evaluateSelected = false,
  }: { helpOpen?: boolean; evaluateSelected?: boolean } = {},
): PlantKeyAction | null {
  if (key === "?" || key === "F1") return "toggleHelp";
  if (helpOpen) {
    if (key === "Escape") return "closeHelp";
    return null;
  }
  if (key === "f" || key === "F") return "toggleFly";
  if (key === " " || key === "k" || key === "K") return "togglePlay";
  if (key === "ArrowRight" || key === "l" || key === "." || key === ">") {
    return "stepForward";
  }
  if (key === "ArrowLeft" || key === "," || key === "<") return "stepBackward";
  if (key === "ArrowDown") {
    return evaluateSelected ? "evalScrollDown" : null;
  }
  if (key === "ArrowUp") {
    return evaluateSelected ? "evalScrollUp" : "goUp";
  }
  if (key === "[" || key === "PageUp") {
    return evaluateSelected ? "evalFocusPrev" : null;
  }
  if (key === "]" || key === "PageDown") {
    return evaluateSelected ? "evalFocusNext" : null;
  }
  if (key === "Backspace") return "goUp";
  if (key === "Home") return "goHome";
  if (key === "End") return "goEnd";
  if (key === "+" || key === "=") return "speedUp";
  if (key === "-" || key === "_") return "speedDown";
  if (key === "Escape") return "escapeUp";
  return null;
}
