import { useLayoutEffect, useRef, type RefObject } from "react";
import type { EvaluateSheetTable } from "../../paint/evaluateScoreboard.ts";
import { usePlantState } from "../../store/plantStore.ts";

const ROW_HEIGHT_PX = 22;

/** `memory` keeps the scroll position while the table is off screen. */
function useTableScroll(memory: RefObject<number>) {
  const wrap = useRef<HTMLDivElement>(null);
  const request = usePlantState((state) => state.evalScroll);
  const handled = useRef(request?.id);

  useLayoutEffect(() => {
    if (wrap.current) wrap.current.scrollTop = memory.current;
  }, [memory]);

  useLayoutEffect(() => {
    if (!wrap.current || !request || request.id === handled.current) return;
    handled.current = request.id;
    const top = wrap.current.scrollTop + request.rows * ROW_HEIGHT_PX;
    wrap.current.scrollTop = Math.max(0, top);
    memory.current = wrap.current.scrollTop;
  }, [request, memory]);

  return wrap;
}

export function EvalTable({
  table,
  memory,
}: {
  table: EvaluateSheetTable;
  memory: RefObject<number>;
}) {
  const wrap = useTableScroll(memory);
  return (
    <>
      {table.sections != null && <div className="stat">{table.sections}</div>}
      <div className="hint">{table.caption}</div>
      <div
        ref={wrap}
        className="eval-table-wrap"
        tabIndex={0}
        role="region"
        aria-label="Evaluate sheet rows"
        onScroll={(event) => {
          memory.current = event.currentTarget.scrollTop;
        }}
      >
        <table className="eval-table">
          <thead>
            <tr>
              <th align="left">Q</th>
              <th align="left">mk</th>
              <th align="left">ans</th>
              <th align="left" className="verdict-col">
                verdict
              </th>
              <th align="left">Δ</th>
              <th align="left">score</th>
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row) => (
              <tr key={row.key}>
                <td>{row.question}</td>
                <td>{row.marked}</td>
                <td>{row.answer}</td>
                <td className="verdict-col" style={{ color: row.color }}>
                  {row.verdict}
                </td>
                <td>{row.delta}</td>
                <td>{row.score}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
