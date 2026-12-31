import { useMemo } from "react";
import { wallTimeAt, wallTimeline } from "../domain/wallTimeline.ts";
import { usePlantState } from "../store/plantStore.ts";
import { usePlantActions } from "./actionsContext.ts";

const MIN_DOT_PX = 4;
const MAX_DOT_PX = 13;

const formatMs = (ms: number) => (ms < 1000 ? `${ms} ms` : `${ms / 1000} s`);

/** Real run time: where events cluster, how far the cursor is, click to jump. */
export function WallTimeline() {
  const events = usePlantState((state) => state.events);
  const cursor = usePlantState((state) => state.cursor);
  const actions = usePlantActions();
  const timeline = useMemo(() => wallTimeline(events), [events]);
  if (!timeline) return null;
  const { totalMs, slotMs, dots } = timeline;
  const reachedMs = wallTimeAt(events, cursor);
  const percent = (ms: number) => `${totalMs ? (100 * ms) / totalMs : 0}%`;
  const busiest = Math.max(...dots.map((dot) => dot.count));
  return (
    <div id="wall-timeline">
      <span>Wall clock</span>
      <div className="wall-track">
        <div className="wall-reached" style={{ width: percent(reachedMs) }} />
        {dots.map((dot) => {
          const size =
            MIN_DOT_PX + (MAX_DOT_PX - MIN_DOT_PX) * Math.sqrt(dot.count / busiest);
          return (
            <button
              key={dot.startMs}
              type="button"
              className={dot.startMs <= reachedMs ? "reached" : undefined}
              style={{ left: percent(dot.startMs), width: size, height: size }}
              title={`+${formatMs(dot.startMs)} · ${dot.count} event(s)`}
              aria-label={`Jump to +${formatMs(dot.startMs)}`}
              onClick={() => actions?.seek(dot.lastSeq)}
            />
          );
        })}
      </div>
      <span className="wall-readout">
        {`${formatMs(reachedMs)} / ${formatMs(totalMs)} · 1 dot = ${formatMs(slotMs)}`}
      </span>
    </div>
  );
}
