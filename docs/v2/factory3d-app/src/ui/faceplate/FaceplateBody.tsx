import type { RefObject } from "react";
import { EvaluatePanel } from "./EvaluatePanel.tsx";
import type { FaceplateBodyModel } from "./faceplateModel.ts";
import { PlantStats } from "./PlantStats.tsx";
import { PassWave, RouteMeta, SignalPoints, Timings } from "./Readouts.tsx";
import { BaySheets, SpanList } from "./SheetButtons.tsx";

export interface FaceplatePicks {
  onSheet: (sheetId: string) => void;
  onEvalSheet: (sheetId: string) => void;
  onSpan: (spanId: string) => void;
}

export function FaceplateBody({
  body,
  tableScroll,
  onSheet,
  onEvalSheet,
  onSpan,
}: FaceplatePicks & {
  body: FaceplateBodyModel;
  tableScroll: RefObject<number>;
}) {
  return (
    <>
      <PlantStats stats={body.stats} />
      {body.evaluate && (
        <EvaluatePanel
          model={body.evaluate}
          tableScroll={tableScroll}
          onPickSheet={onEvalSheet}
        />
      )}
      {body.baySheets && <BaySheets bay={body.baySheets} onPick={onSheet} />}
      {body.passWave && <PassWave wave={body.passWave} />}
      {body.route && <RouteMeta route={body.route} />}
      {body.confidence != null && <div className="stat">{body.confidence}</div>}
      <SignalPoints points={body.points} />
      <Timings histogram={body.histogram} slow={body.slow} />
      <SpanList spans={body.spans} note={body.spanNote} onPick={onSpan} />
    </>
  );
}
