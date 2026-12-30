/** The status strip under the plant and the low-confidence alarm banner. */
import { sheetConfidenceSummary } from "../../paint/detectBayPaint.ts";
import { formatStepMs, formatWallClock, maxWallTs } from "../../ui/eventLogModel.ts";
import { alarmText, playStateText, workersText } from "../../ui/hud/statusModel.ts";
import { publish } from "../../store/plantStore.ts";
import { stepDuration } from "./traceStats.ts";
import type { FactoryEvent, ProjectedL0State } from "../../types/index.ts";
import type { Session } from "../state/session.ts";

function lowConfidenceSheets(
  eventsUpTo: readonly FactoryEvent[],
  lowConfidenceBelow: () => number,
) {
  const lowSheets: string[] = [];
  const sheets = new Set(
    eventsUpTo
      .map((event) => event.sheet_id)
      .filter((sheetId): sheetId is string => Boolean(sheetId)),
  );
  for (const sheetId of sheets) {
    const summary = sheetConfidenceSummary(eventsUpTo, sheetId);
    const floor = summary.lowBelow ?? lowConfidenceBelow();
    if (summary.sheetConfidence != null && summary.sheetConfidence < floor) {
      lowSheets.push(`${sheetId} (${summary.sheetConfidence.toFixed(2)})`);
    }
  }
  return lowSheets;
}

export function updatePlantStatus(
  state: ProjectedL0State,
  eventsUpTo: readonly FactoryEvent[],
  {
    session,
    focusSpanId,
    lowConfidenceBelow,
  }: {
    session: Session;
    focusSpanId: string | null;
    lowConfidenceBelow: () => number;
  },
) {
  const { cursor, playing } = session;
  const finished = Object.values(state.processed || {}).reduce(
    (sum, n) => sum + Number(n || 0),
    0,
  );
  const wallIso = maxWallTs(eventsUpTo);
  const mode = playing ? "realtime" : "scrub";
  const step = stepDuration(eventsUpTo, focusSpanId);
  publish({
    status: {
      run: String(finished || 0),
      workers: workersText(state),
      clock: formatWallClock(wallIso),
      clockTitle: wallIso
        ? `max(ts) at cursor · ${wallIso} · ${mode}`
        : `No event.ts yet (re-export ndjson) · ${mode}`,
      speed: `${session.speed}×`,
      state: playStateText(session),
      cycle:
        finished > 0 && cursor > 0
          ? `${(cursor / finished).toFixed(1)} seq/sheet`
          : "—",
      latch: session.feLatchMode,
      stepMs: formatStepMs(step),
      stepTitle: step
        ? `${step.kind}${step.fieldId ? ` · ${step.fieldId}` : ""} · seq ${step.seq} · duration_s from perf_counter`
        : "No finished span with duration_s at this cursor",
    },
    alarmText: alarmText(lowConfidenceSheets(eventsUpTo, lowConfidenceBelow)),
  });
}
