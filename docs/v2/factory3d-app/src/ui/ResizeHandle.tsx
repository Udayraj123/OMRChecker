import { useRef, type PointerEvent } from "react";
import { createDragSession, type DragMove, type DragPoint } from "./dragSession.ts";

interface ResizeHandleProps {
  id: string;
  axis: "x" | "y";
  title: string;
  startDrag: (downPoint: DragPoint) => DragMove;
  onActive: (active: boolean) => void;
  onEnd: () => void;
}

export function ResizeHandle(props: ResizeHandleProps) {
  const session = useRef<ReturnType<typeof createDragSession> | null>(null);

  function start(event: PointerEvent<HTMLDivElement>) {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    session.current = createDragSession(props);
    session.current.down(event);
  }

  function finish(event: PointerEvent<HTMLDivElement>) {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    session.current?.up();
    session.current = null;
  }

  return (
    <div
      id={props.id}
      className={`resize-handle resize-handle-${props.axis}`}
      title={props.title}
      role="separator"
      aria-orientation={props.axis === "x" ? "vertical" : "horizontal"}
      onPointerDown={start}
      onPointerMove={(event) => session.current?.move(event)}
      onPointerUp={finish}
      onPointerCancel={finish}
    />
  );
}
