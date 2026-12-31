import { useLayoutEffect, type RefObject } from "react";
import { publish, usePlantState } from "../../store/plantStore.ts";
import { usePlantActions } from "../actionsContext.ts";
import { ResizeHandle } from "../ResizeHandle.tsx";
import { clampEventLogHeightPx } from "../uiChrome.ts";
import { EventLogRows } from "./EventLogRows.tsx";

const DEFAULT_HEIGHT_PX = 184;

function FollowToggle() {
  const follow = usePlantState((state) => state.followLatest);
  const actions = usePlantActions();
  return (
    <label className="follow-latest">
      <input
        id="follow-latest"
        type="checkbox"
        checked={follow}
        onChange={(event) => actions?.setFollowLatest(event.currentTarget.checked)}
      />
      follow
    </label>
  );
}

interface DragHooks {
  onActive: (active: boolean) => void;
  onEnd: () => void;
}

/** The handle sits above the log; dragging down grows it. */
function HeightHandle({
  logRef,
  ...drag
}: DragHooks & { logRef: RefObject<HTMLDivElement | null> }) {
  return (
    <ResizeHandle
      {...drag}
      id="event-log-resize"
      axis="y"
      title="Drag to resize event log height"
      startDrag={(down) => {
        const startHeight = logRef.current?.clientHeight ?? DEFAULT_HEIGHT_PX;
        return (point) => {
          publish({
            eventLogHeightPx: clampEventLogHeightPx(
              startHeight + (point.clientY - down.clientY),
              window.innerHeight,
            ),
          });
        };
      }}
    />
  );
}

function useEventLog(logRef: RefObject<HTMLDivElement | null>) {
  const model = usePlantState((state) => state.eventLog);
  useLayoutEffect(() => {
    const log = logRef.current;
    if (log && model?.pinBottom) log.scrollTop = log.scrollHeight;
  }, [model, logRef]);
  return model;
}

export function EventLogPanel({
  logRef,
  ...drag
}: DragHooks & { logRef: RefObject<HTMLDivElement | null> }) {
  const model = useEventLog(logRef);
  const actions = usePlantActions();
  return (
    <div id="event-log-panel">
      <div className="event-log-head">
        <span className="hist-title">event log</span>
        <FollowToggle />
      </div>
      <div id="event-log-meta" className="meta">
        {model?.meta}
      </div>
      <HeightHandle {...drag} logRef={logRef} />
      <div id="event-log" ref={logRef}>
        {model && (
          <EventLogRows model={model} onPick={(seq) => actions?.scrubTo(seq)} />
        )}
      </div>
    </div>
  );
}
