/** One pointer drag on a resize handle, independent of the DOM and React. */

export interface DragPoint {
  clientX: number;
  clientY: number;
}

export type DragMove = (point: DragPoint) => void;

/** `startDrag(downPoint)` returns the handler for that drag's moves. */
export function createDragSession({
  startDrag,
  onActive,
  onEnd,
}: {
  startDrag: (downPoint: DragPoint) => DragMove;
  onActive: (active: boolean) => void;
  onEnd: () => void;
}) {
  let onMove: DragMove | null = null;
  return {
    down(point: DragPoint) {
      onActive(true);
      onMove = startDrag(point);
    },
    move(point: DragPoint) {
      onMove?.(point);
    },
    up() {
      if (!onMove) return;
      onMove = null;
      onActive(false);
      onEnd();
    },
  };
}
