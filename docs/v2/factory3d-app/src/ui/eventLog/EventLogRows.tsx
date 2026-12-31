import { usePlantState } from "../../store/plantStore.ts";
import {
  eventLogRowClassName,
  type EventLogModel,
  type EventLogRow,
} from "../eventLogModel.ts";

function Row({ row, onPick }: { row: EventLogRow; onPick: (seq: number) => void }) {
  // Only the current row follows the animation chip.
  const idle = usePlantState((state) => row.current && state.currentRowIdle);
  return (
    <div
      // Full kind string so long leaves stay readable when the faceplate is widened.
      className={eventLogRowClassName(row.current, idle)}
      title={row.title}
      onClick={() => {
        if (row.seq != null) onPick(row.seq);
      }}
    >
      <span className="seq">{row.seqText}</span>
      <span className="status">{row.status}</span>
      <span className="kind">{row.kind}</span>
      <span className="sheet">{row.sheet}</span>
      <span className="anim-dot" title={row.dotTitle} />
    </div>
  );
}

export function EventLogRows({
  model,
  onPick,
}: {
  model: EventLogModel;
  onPick: (seq: number) => void;
}) {
  return (
    <>
      <div style={{ height: `${model.padTop}px` }} />
      {model.rows.map((row) => (
        <Row key={row.key} row={row} onPick={onPick} />
      ))}
      <div style={{ height: `${model.padBottom}px` }} />
    </>
  );
}
