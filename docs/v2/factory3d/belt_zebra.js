/**
 * Conveyor zebra stripes — shared rebuild + tick so every mark wraps on the
 * live deck span (hardcoded -10.2…11.2 left only one stripe looking alive).
 */

/**
 * @param {object} opts
 * @param {number} opts.xMin
 * @param {number} opts.xMax
 * @param {number} [opts.deckPad]
 * @param {number} [opts.markStep]
 * @returns {{ xMin: number, xMax: number, span: number, markXs: number[] }}
 */
export function beltZebraLayout({
  xMin,
  xMax,
  deckPad = 2.2,
  markStep = 0.78,
}) {
  const lo = xMin - deckPad;
  const hi = xMax + deckPad;
  const span = Math.max(hi - lo, markStep);
  const markXs = [];
  for (let x = lo; x <= hi + 1e-6; x += markStep) {
    markXs.push(x);
  }
  return { xMin: lo, xMax: hi, span, markXs };
}

/**
 * Advance every zebra mark and wrap modulo the deck span so spacing holds.
 * @param {Array<{ position: { x: number } }>} marks
 * @param {{ xMin: number, xMax: number, span?: number } | null | undefined} deckBounds
 * @param {number} dt
 * @param {number} rate world-units per second
 */
export function tickBeltZebra(marks, deckBounds, dt, rate) {
  if (!marks || !marks.length || !(dt > 0) || !(rate >= 0)) return;
  const lo =
    deckBounds && Number.isFinite(deckBounds.xMin) ? deckBounds.xMin : null;
  const hi =
    deckBounds && Number.isFinite(deckBounds.xMax) ? deckBounds.xMax : null;
  if (lo == null || hi == null || hi <= lo) return;
  const span =
    deckBounds.span && deckBounds.span > 0 ? deckBounds.span : hi - lo;
  const dx = dt * rate;
  for (const mark of marks) {
    let x = mark.position.x + dx;
    // Keep every stripe on the deck; modulo preserves inter-mark spacing.
    if (x > hi) {
      x = lo + ((x - lo) % span);
    } else if (x < lo) {
      x = hi - ((hi - x) % span);
    }
    mark.position.x = x;
  }
}
