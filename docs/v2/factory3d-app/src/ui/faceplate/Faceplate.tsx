import {
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type RefObject,
} from "react";
import {
  publish,
  shownHint,
  shownTitle,
  usePlantState,
} from "../../store/plantStore.ts";
import { usePlantActions } from "../actionsContext.ts";
import { EventLogPanel } from "../eventLog/EventLogPanel.tsx";
import { ResizeHandle } from "../ResizeHandle.tsx";
import { clampFaceplateWidthPx } from "../uiChrome.ts";
import { FaceplateBody } from "./FaceplateBody.tsx";

const FACEPLATE_EDGE_GAP_PX = 10;

function FaceHint() {
  const hint = usePlantState(shownHint);
  return (
    <p className="hint" id="face-hint">
      {hint ?? (
        <>
          Double-click a sheet packet to open it. Chute packets show{" "}
          <code>route_reason</code> / diagnosis on the faceplate.
        </>
      )}
    </p>
  );
}

function FaceTitle() {
  return <h2 id="face-title">{usePlantState(shownTitle)}</h2>;
}

function Children() {
  const body = usePlantState((state) => state.faceBody);
  const reset = usePlantState((state) => state.evalScrollReset);
  const tableScroll = useRef(0);
  const actions = usePlantActions();
  useLayoutEffect(() => {
    tableScroll.current = 0;
  }, [reset]);
  return (
    <div id="children">
      {body && (
        <FaceplateBody
          body={body}
          tableScroll={tableScroll}
          onSheet={(sheetId) => actions?.openSheet(sheetId)}
          onEvalSheet={(sheetId) => actions?.focusEvalSheet(sheetId)}
          onSpan={(spanId) => actions?.drillIntoSpan(spanId)}
        />
      )}
    </div>
  );
}

function useFaceplateStyle() {
  const width = usePlantState((state) => state.faceplateWidthPx);
  const logHeight = usePlantState((state) => state.eventLogHeightPx);
  return {
    ...(width != null && { "--faceplate-width": `${width}px` }),
    ...(logHeight != null && { "--event-log-height": `${logHeight}px` }),
  } as CSSProperties;
}

export function Faceplate({
  eventLogRef,
}: {
  eventLogRef: RefObject<HTMLDivElement | null>;
}) {
  const room = usePlantState((state) => state.roomView);
  const [resizing, setResizing] = useState(false);
  const actions = usePlantActions();
  const className = [room && "room", resizing && "resizing"].filter(Boolean).join(" ");
  const drag = {
    onActive: setResizing,
    onEnd: () => actions?.syncEventLog(),
  };
  return (
    <aside
      id="faceplate"
      className={className || undefined}
      style={useFaceplateStyle()}
    >
      <ResizeHandle
        {...drag}
        id="faceplate-resize"
        axis="x"
        title="Drag to resize faceplate width"
        startDrag={() => (point) => {
          const { innerWidth } = window;
          publish({
            faceplateWidthPx: clampFaceplateWidthPx(
              innerWidth - point.clientX - FACEPLATE_EDGE_GAP_PX,
              innerWidth,
            ),
          });
        }}
      />
      <FaceTitle />
      <FaceHint />
      <Children />
      <EventLogPanel {...drag} logRef={eventLogRef} />
    </aside>
  );
}
