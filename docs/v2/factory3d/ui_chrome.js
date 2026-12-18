/**
 * Faceplate layout clamps + plant keyboard action map (pure).
 * Boot owns DOM listeners and play/seek side effects.
 */

export function keyboardTargetIsEditable(target) {
  if (!target || !(target instanceof Element)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  return Boolean(target.isContentEditable);
}

export function clampFaceplateWidthPx(px, innerWidth = window.innerWidth) {
  return Math.max(260, Math.min(Math.floor(innerWidth * 0.78), Math.round(px)));
}

export function clampEventLogHeightPx(px, innerHeight = window.innerHeight) {
  return Math.max(80, Math.min(Math.floor(innerHeight * 0.7), Math.round(px)));
}

/** CSS `right` for crumbs/metrics sitting beside the faceplate. */
export function faceplateBesideRightCss(widthPx, gapRem = 1.1) {
  return `calc(${widthPx}px + ${gapRem}rem)`;
}

/**
 * Map a keydown to a plant action id (or null).
 * @returns {string | null}
 */
export function resolvePlantKeyAction(
  key,
  { helpOpen = false, evaluateSelected = false } = {},
) {
  if (key === "?" || key === "F1") return "toggleHelp";
  if (helpOpen) {
    if (key === "Escape") return "closeHelp";
    return null;
  }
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
