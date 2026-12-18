/**
 * Belt / packet timing from event durations (presentation only).
 */

export function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function smoothstep(edge0, edge1, x) {
  if (edge1 <= edge0) return x < edge0 ? 0 : 1;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function durationToIntensity(
  durationS,
  minS = 1e-5,
  maxS = 0.25,
  gamma = 0.55,
) {
  if (!(durationS > 0) || maxS <= minS) return 0;
  const unit =
    (Math.log(Math.max(durationS, minS)) - Math.log(minS)) /
    (Math.log(maxS) - Math.log(minS));
  return Math.pow(smoothstep(0, 1, unit), gamma);
}

export function beltSpeedScale(durationS) {
  const intensity = durationToIntensity(durationS);
  return 1 + (1 - intensity) * 1.8;
}

export function dwellFromDuration(durationS) {
  const intensity = durationToIntensity(durationS);
  return 0.05 + intensity * 1.15;
}
