/**
 * L0 plant projection from recorded events (sheet locations, bay load, timing).
 * Mirrors the Python L2 recorder view used by the scrub plant.
 */

import {
  beltSpeedScale,
  durationToIntensity,
  dwellFromDuration,
} from "./plant_timing.js";
import { normalizeCollectorBay, normalizeFieldsBay } from "./plant_bays.js";
import { trackOccupancy } from "./kind_tracks.js";

/**
 * @param {object[]} events
 * @param {number} cursorSeq
 * @param {object} deps
 * @param {(event: object) => string | null} deps.locatedBay
 * @param {(kind: string) => string | null} deps.bayForKind
 * @param {string[]} [deps.activeKindTracks]
 */
export function projectL0(events, cursorSeq, deps) {
  const locatedBay = deps.locatedBay;
  const bayForKind = deps.bayForKind;
  const activeKindTracks = deps.activeKindTracks || [];
  const locations = {};
  let planned = 0;
  let maxParallelWorkers = 1;
  let sheetWorkers = 1;
  let maxParallelFields = 1;
  let rendezvousAtDetect = false;
  const processed = { Results: 0, MultiMarked: 0, Errors: 0 };
  let inFlight = 0;
  const fieldCounts = { detect: 0, interpret: 0, produce: 0, reduce: 0 };
  const recentDurations = [];
  const sheetDurations = [];
  const phaseDurations = {
    detect: [],
    interpret: [],
    produce: [],
    reduce: [],
  };
  let evaluateFinished = 0;
  let lastRouted = null;
  const routedMeta = {};
  // Sheets with explicit located/routed bays ignore kind-prefix fallbacks.
  const explicitSheets = new Set();
  for (const event of events || []) {
    if ((event.seq || 0) > cursorSeq) break;
    const kind = event.kind || "";
    const sheetId = event.sheet_id || "";
    if (kind === "omr.directory.process" && event.status === "started") {
      planned = event.sheets_planned || 0;
      maxParallelWorkers = Number(event.max_parallel_workers || 1);
      sheetWorkers = Number(event.sheet_workers || maxParallelWorkers || 1);
      maxParallelFields = Number(event.max_parallel_fields || 1);
      rendezvousAtDetect = Boolean(event.rendezvous_at_detect);
    } else if (kind === "omr.file.process" && event.status === "started") {
      inFlight += 1;
      if (sheetId) locations[sheetId] = "ingress";
    } else if (kind === "omr.file.process" && event.status === "finished") {
      inFlight = Math.max(inFlight - 1, 0);
      if (typeof event.duration_s === "number") {
        recentDurations.push(event.duration_s);
        sheetDurations.push(event.duration_s);
      }
    } else if (
      event.status === "finished" &&
      (kind.startsWith("omr.file.evaluation") ||
        kind.startsWith("omr.file.output_generation"))
    ) {
      evaluateFinished += 1;
      if (typeof event.duration_s === "number")
        recentDurations.push(event.duration_s);
    } else if (kind === "omr.file.process.located") {
      const bay = locatedBay(event);
      if (bay && sheetId) {
        locations[sheetId] = normalizeFieldsBay(bay);
        explicitSheets.add(sheetId);
      }
    } else if (kind === "omr.file.process.routed") {
      const destination =
        event.destination ||
        (event.attrs && event.attrs.destination) ||
        "Results";
      if (sheetId) {
        locations[sheetId] = destination;
        explicitSheets.add(sheetId);
      }
      if (processed[destination] !== undefined) processed[destination] += 1;
      lastRouted = { destination, seq: event.seq || 0, sheetId };
      const path =
        event.output_path || (event.attrs && event.attrs.output_path) || null;
      if (sheetId) {
        const ra = event.attrs || {};
        routedMeta[sheetId] = {
          destination,
          output_path: path,
          route_reason: ra.route_reason || null,
          diagnosis_code: ra.diagnosis_code || null,
          diagnosis_stage: ra.diagnosis_stage || null,
          diagnosis_message: ra.diagnosis_message || null,
          is_multi_marked: ra.is_multi_marked ?? null,
          is_identifier_multi_marked: ra.is_identifier_multi_marked ?? null,
          multi_marked_field_ids: Array.isArray(ra.multi_marked_field_ids)
            ? ra.multi_marked_field_ids
            : null,
          error_code: ra.error_code ?? null,
        };
      }
    } else {
      const bay = bayForKind(kind);
      if (bay && sheetId && !explicitSheets.has(sheetId)) {
        locations[sheetId] = normalizeFieldsBay(bay);
      }
      const phase = event.attrs && event.attrs.phase;
      if (
        phase &&
        fieldCounts[phase] !== undefined &&
        event.status === "finished"
      ) {
        fieldCounts[phase] += 1;
      }
      if (typeof event.duration_s === "number" && event.status === "finished") {
        recentDurations.push(event.duration_s);
        if (phase && phaseDurations[phase]) {
          phaseDurations[phase].push(event.duration_s);
        }
      }
    }
  }
  const sample = recentDurations.slice(-12);
  const avgDuration = sample.length
    ? sample.reduce((a, b) => a + b, 0) / sample.length
    : 0;
  return {
    planned,
    maxParallelWorkers,
    sheetWorkers,
    maxParallelFields,
    rendezvousAtDetect,
    processed,
    inFlight,
    locations,
    fieldCounts,
    avgDuration,
    beltScale: beltSpeedScale(avgDuration),
    dwellS: dwellFromDuration(avgDuration),
    intensity: durationToIntensity(avgDuration),
    lastRouted,
    routedMeta,
    sheetDurations,
    phaseDurations,
    bayLoad: {
      detect: fieldCounts.detect,
      collector:
        fieldCounts.interpret + fieldCounts.produce + fieldCounts.reduce,
      fields: fieldCounts.interpret + fieldCounts.produce + fieldCounts.reduce,
      answers: fieldCounts.interpret + fieldCounts.produce + fieldCounts.reduce,
      interpret:
        fieldCounts.interpret + fieldCounts.produce + fieldCounts.reduce,
      evaluate: evaluateFinished,
    },
    occupancy: (() => {
      const counts = {};
      for (const nodeId of Object.values(locations)) {
        const key = normalizeCollectorBay(nodeId) || nodeId;
        counts[key] = (counts[key] || 0) + 1;
      }
      const trackCounts = trackOccupancy(
        (events || []).filter((event) => (event.seq || 0) <= cursorSeq),
      );
      for (const [trackId, count] of Object.entries(trackCounts)) {
        if (activeKindTracks.includes(trackId) && count > 0) {
          counts[trackId] = (counts[trackId] || 0) + count;
        }
      }
      return counts;
    })(),
  };
}
