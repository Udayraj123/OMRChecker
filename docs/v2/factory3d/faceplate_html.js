/**
 * Faceplate HTML fragments — pure string builders for renderFaceplate.
 */
import { shortStationLabel } from "./plant_meshes.js";
import { formatStepMs, formatWallClock, shortKind } from "./event_log_dom.js";
import { routeBadgeClass } from "./route_encoding.js";
import {
  countVerdicts,
  renderEvaluateSheetTableHtml,
} from "./evaluate_scoreboard.js";
import { renderPassWaveGanttHtml } from "./pass_wave_gantt.js";

export function faceplateHintText({ selectedBayId, atRoot }) {
  if (selectedBayId && atRoot) {
    return `Inside ${shortStationLabel(selectedBayId)}. Open a sheet below, or Up to leave the room.`;
  }
  return atRoot
    ? "L0 plant. Double-click a sheet or bay to enter its room."
    : "L1 (and nested) spans at this parent. Click a row or a 3D block with children.";
}

export function faceplatePlantStatsHtml({
  state,
  wallAtCursor,
  step,
  plantIncludesEvaluate,
  activeKindTracks,
  shortLabel = shortStationLabel,
}) {
  const bits = [
    `<div class="stat">dwell ${state.dwellS.toFixed(2)}s · belt ×${state.beltScale.toFixed(2)}` +
      ` · wall <strong title="${wallAtCursor || "no event.ts"}">${formatWallClock(wallAtCursor)}</strong>` +
      ` · step <strong title="Finished span duration_s (perf_counter)">${formatStepMs(step)}</strong>` +
      (step
        ? ` <span class="meta">${step.kind}${step.fieldId ? `/${step.fieldId}` : ""}</span>`
        : "") +
      `</div>`,
    `<div class="stat">workers sheet ${state.sheetWorkers || 1}` +
      ` (config ${state.maxParallelWorkers || 1})` +
      ` · field ${state.maxParallelFields || 1}` +
      `${state.rendezvousAtDetect ? " · detect rendezvous" : ""}` +
      ` · in flight ${state.inFlight}/${state.planned || "—"}</div>`,
    `<div class="stat">bay load detect ${state.bayLoad.detect} · collector ${state.bayLoad.collector ?? state.bayLoad.fields ?? state.bayLoad.interpret}` +
      (plantIncludesEvaluate ? ` · evaluate ${state.bayLoad.evaluate}` : "") +
      (activeKindTracks.length
        ? ` · tracks ${activeKindTracks.map((id) => id.replace(/^track\./, "")).join("/")}`
        : "") +
      `</div>`,
    `<div class="stat">block occupancy ${
      Object.entries(state.occupancy || {})
        .filter(([, count]) => count > 0)
        .map(([id, count]) => `${shortLabel(id)}:${count}`)
        .join(" · ") || "—"
    }</div>`,
  ];
  return bits;
}

export function faceplateEvalTabsHtml(boards, evalFocusSheetId) {
  if (boards.length <= 1) return "";
  return (
    `<div class="hint">eval sheets — click to focus; ↑↓ scroll table; Backspace leaves</div>` +
    `<div class="eval-sheet-tabs">` +
    boards
      .map((row) => {
        const active = row.sheetId === evalFocusSheetId ? " active" : "";
        const label = row.sheetId || "sheet";
        return (
          `<button type="button" class="eval-sheet-tab${active}" data-eval-sheet="${label}">` +
          `${label}<span class="meta"> · ${row.rows.length}q</span></button>`
        );
      })
      .join("") +
    `</div>`
  );
}

export function faceplateEvalScoreHtml({
  evalHud,
  board,
  panels,
  includeTable = true,
}) {
  const verdictCounts =
    board.verdictCounts && typeof board.verdictCounts === "object"
      ? board.verdictCounts
      : countVerdicts(board.rows);
  const correctN = Number(verdictCounts.correct || 0);
  const incorrectN = Number(verdictCounts.incorrect || 0);
  const unmarkedN = Number(verdictCounts.unmarked || 0);
  const last = board.rows.length ? board.rows[board.rows.length - 1] : null;
  /** @type {string[]} */
  const bits = [
    `<div class="stat" style="font-size:1.05rem;line-height:1.45">` +
      `score <strong style="font-size:1.35rem">${evalHud.score == null ? "—" : evalHud.score}</strong>` +
      ` · correct <strong style="font-size:1.35rem">${correctN}</strong>` +
      ` · incorrect <strong style="font-size:1.35rem">${incorrectN}</strong>` +
      ` · unmarked <strong style="font-size:1.35rem">${unmarkedN}</strong>` +
      ` · panels <strong>${panels.boards.length}/${panels.maxWorkers}</strong>` +
      ` · rows <strong>${board.rows.length}</strong>` +
      ` · explanation <strong>${evalHud.explanation || "—"}</strong>` +
      ` · sheet conf <strong>${evalHud.confidence == null ? "—" : Number(evalHud.confidence).toFixed(2)}</strong>` +
      `</div>`,
  ];
  if (last) {
    bits.push(
      `<div class="stat">last Δ <strong>${last.delta >= 0 ? "+" : ""}${last.delta}</strong>` +
        ` · ${last.question} · ${last.verdict}` +
        ` · sheet ${board.sheetId || "—"}` +
        (board.finished && board.sectionScores
          ? ` · sections ${board.sectionScores.length}`
          : "") +
        `</div>`,
    );
  }
  if (includeTable) bits.push(renderEvaluateSheetTableHtml(board));
  return bits;
}

export function faceplateBaySheetsHtml(selectedBayId, sheetIds) {
  /** @type {string[]} */
  const bits = [
    `<div class="stat">selected bay <strong>${shortStationLabel(selectedBayId)}</strong>` +
      ` · ${sheetIds.length} sheet(s) here</div>`,
  ];
  if (sheetIds.length) {
    bits.push(
      `<div class="hint">sheets at bay — click to open</div>` +
        sheetIds
          .map(
            (sheetId) =>
              `<button type="button" data-sheet="${sheetId}">${sheetId}</button>`,
          )
          .join(""),
    );
  }
  return bits;
}

export function faceplatePassWaveHtml(waveBoard) {
  return renderPassWaveGanttHtml(waveBoard);
}

export function faceplateRouteMetaHtml(meta) {
  /** @type {string[]} */
  const bits = [
    `<div class="stat">destination ${meta.destination}` +
      (meta.route_reason
        ? ` · <span class="route-badge ${routeBadgeClass(meta)}">${meta.route_reason}</span>`
        : "") +
      (meta.diagnosis_code ? ` · ${meta.diagnosis_code}` : "") +
      (meta.output_path ? ` → ${meta.output_path}` : "") +
      `</div>`,
  ];
  if (meta.diagnosis_message) {
    bits.push(`<div class="hint">${meta.diagnosis_message}</div>`);
  }
  if (
    Array.isArray(meta.multi_marked_field_ids) &&
    meta.multi_marked_field_ids.length
  ) {
    bits.push(
      `<div class="stat">multi-marked fields: ` +
        `<code>${meta.multi_marked_field_ids.slice(0, 12).join(", ")}</code>` +
        (meta.multi_marked_field_ids.length > 12
          ? ` (+${meta.multi_marked_field_ids.length - 12})`
          : "") +
        `</div>`,
    );
  }
  return bits;
}

export function faceplateConfidenceHtml(confSummary) {
  if (!confSummary.fieldCount && confSummary.sheetConfidence == null) {
    return "";
  }
  const parts = [];
  if (confSummary.meanField != null) {
    parts.push(
      `μ_field ${confSummary.meanField.toFixed(2)} (n=${confSummary.fieldCount})`,
    );
  }
  if (confSummary.sheetConfidence != null) {
    parts.push(`sheet ${confSummary.sheetConfidence.toFixed(2)}`);
  }
  if (confSummary.lowBelow != null) {
    parts.push(`low&lt;${confSummary.lowBelow}`);
  }
  return `<div class="stat">confidence ${parts.join(" · ")}</div>`;
}

export function faceplatePointsHtml(points) {
  if (!points.length) return "";
  return (
    `<div class="points"><div class="hint">signal centre · live points</div>` +
    points
      .map((row) => {
        const display =
          typeof row.value === "number"
            ? Math.abs(row.value) >= 10
              ? row.value.toFixed(1)
              : row.value.toFixed(3)
            : String(row.value);
        return (
          `<div class="row"><span class="code">${row.code}</span>` +
          `<span>${display}</span><span class="unit">${row.unit}</span></div>`
        );
      })
      .join("") +
    `</div>`
  );
}

export function faceplateSlowFieldsHtml(slow) {
  if (!slow.length) return "";
  return (
    `<div class="hint">top slow fields</div>` +
    slow
      .map(
        (row) =>
          `<div class="stat">${row.fieldId} · ${row.duration_s.toFixed(4)}s · ${row.kind}</div>`,
      )
      .join("")
  );
}

export function faceplateSpanButtonHtml(node) {
  const kids = (node.child_ids || []).length;
  const cls = kids ? "has-kids" : "";
  const dur =
    node.duration_s == null ? "" : ` · ${Number(node.duration_s).toFixed(4)}s`;
  const field = node.field_id ? ` · ${node.field_id}` : "";
  const sheet = node.sheet_id ? ` · ${node.sheet_id}` : "";
  const phase = node.attrs && node.attrs.phase ? ` · ${node.attrs.phase}` : "";
  const value =
    node.attrs && node.attrs.value != null ? ` · =${node.attrs.value}` : "";
  const means =
    node.attrs && node.attrs.mean_avg != null
      ? ` · μ ${node.attrs.mean_avg}`
      : "";
  const conf =
    node.attrs && node.attrs.confidence != null
      ? ` · c ${Number(node.attrs.confidence).toFixed(2)}`
      : "";
  const marker =
    node.attrs && node.attrs.markers_ok != null
      ? node.attrs.markers_ok
        ? " · markers ok"
        : " · markers fail"
      : node.attrs && node.attrs.crop_ok != null
        ? node.attrs.crop_ok
          ? " · crop ok"
          : " · crop skip"
        : "";
  return `<button type="button" class="${cls}" data-span="${node.span_id}">
        <div class="kind">${shortKind(node.kind)}</div>
        <div class="meta">${node.status}${dur}${sheet}${field}${phase}${value}${means}${conf}${marker}${kids ? ` · ${kids} children` : ""}</div>
      </button>`;
}

export function faceplateSpanListHtml(nodes, cursorSeq) {
  const shown = nodes.length > 60 ? nodes.slice(0, 60) : nodes;
  let html =
    shown.map((node) => faceplateSpanButtonHtml(node)).join("") ||
    `<div class="hint">No child spans up to seq ${cursorSeq}.</div>`;
  if (nodes.length > shown.length) {
    html += `<div class="hint">Showing ${shown.length} of ${nodes.length} spans.</div>`;
  }
  return html;
}
