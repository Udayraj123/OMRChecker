import type { RefObject } from "react";
import { EvalTable } from "./EvalTable.tsx";
import type { EvaluateModel } from "./evaluateModel.ts";

const BIG = { fontSize: "1.35rem" };

function EvalTabs({
  tabs,
  onPick,
}: {
  tabs: NonNullable<EvaluateModel["tabs"]>;
  onPick: (sheetId: string) => void;
}) {
  return (
    <>
      <div className="hint">
        eval sheets — click to focus; ↑↓ scroll table; Backspace leaves
      </div>
      <div className="eval-sheet-tabs">
        {tabs.map((tab) => (
          <button
            key={tab.sheetId}
            type="button"
            className={`eval-sheet-tab${tab.active ? " active" : ""}`}
            data-eval-sheet={tab.sheetId}
            onClick={(event) => {
              event.currentTarget.blur();
              onPick(tab.sheetId);
            }}
          >
            {tab.sheetId}
            <span className="meta">{` · ${tab.rowCount}q`}</span>
          </button>
        ))}
      </div>
    </>
  );
}

function ScoreLine({ score }: { score: EvaluateModel["score"] }) {
  return (
    <div className="stat" style={{ fontSize: "1.05rem", lineHeight: 1.45 }}>
      {"score "}
      <strong style={BIG}>{score.score}</strong>
      {" · correct "}
      <strong style={BIG}>{score.correct}</strong>
      {" · incorrect "}
      <strong style={BIG}>{score.incorrect}</strong>
      {" · unmarked "}
      <strong style={BIG}>{score.unmarked}</strong>
      {" · panels "}
      <strong>{score.panels}</strong>
      {" · rows "}
      <strong>{score.rows}</strong>
      {" · explanation "}
      <strong>{score.explanation}</strong>
      {" · sheet conf "}
      <strong>{score.confidence}</strong>
    </div>
  );
}

export function EvaluatePanel({
  model,
  tableScroll,
  onPickSheet,
}: {
  model: EvaluateModel;
  tableScroll: RefObject<number>;
  onPickSheet: (sheetId: string) => void;
}) {
  return (
    <>
      {model.tabs && <EvalTabs tabs={model.tabs} onPick={onPickSheet} />}
      <ScoreLine score={model.score} />
      {model.last && (
        <div className="stat">
          {"last Δ "}
          <strong>{model.last.delta}</strong>
          {model.last.rest}
        </div>
      )}
      {model.table ? (
        <EvalTable table={model.table} memory={tableScroll} />
      ) : (
        <div className="hint">evaluate table — waiting for question_scored…</div>
      )}
    </>
  );
}
