/** Read-only faceplate blocks: pass waves, routing, signals and timings. */
import { SparkBars, SparkLabels } from "../hud/Spark.tsx";
import type { FaceplateBodyModel, RouteModel } from "./faceplateModel.ts";

export function PassWave({
  wave,
}: {
  wave: NonNullable<FaceplateBodyModel["passWave"]>;
}) {
  if (!wave.rows.length) {
    return (
      <div className="hist">
        <div className="hist-title">pass waves · no field ops yet</div>
      </div>
    );
  }
  const reduceNote = wave.reduceFinished ? " · reduce barrier crossed" : "";
  return (
    <div className="hist pass-wave-gantt">
      <div className="hist-title">{`pass waves · PassPlan${reduceNote}`}</div>
      <div className="pass-wave-rows">
        {wave.rows.map((row) => (
          <div key={row.key} className="pass-wave-row" title={row.title}>
            <span className="pass-wave-label">{row.label}</span>
            <span
              className="pass-wave-bar"
              style={{ width: `${row.widthPct}%`, background: row.color }}
            />
            <span className="pass-wave-dur">{row.durationText}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function RouteMeta({ route }: { route: RouteModel }) {
  return (
    <>
      <div className="stat">
        {route.destination}
        {route.reason && (
          <>
            {" · "}
            <span className={`route-badge ${route.reason.badge}`}>
              {route.reason.text}
            </span>
          </>
        )}
        {route.tail}
      </div>
      {route.diagnosisMessage && <div className="hint">{route.diagnosisMessage}</div>}
      {route.multiMarked && (
        <div className="stat">
          {"multi-marked fields: "}
          <code>{route.multiMarked.ids}</code>
          {route.multiMarked.more}
        </div>
      )}
    </>
  );
}

export function SignalPoints({ points }: { points: FaceplateBodyModel["points"] }) {
  if (!points.length) return null;
  return (
    <div className="points">
      <div className="hint">signal centre · live points</div>
      {points.map((row) => (
        <div key={row.code} className="row">
          <span className="code">{row.code}</span>
          <span>{row.value}</span>
          <span className="unit">{row.unit}</span>
        </div>
      ))}
    </div>
  );
}

export function Timings({
  histogram,
  slow,
}: Pick<FaceplateBodyModel, "histogram" | "slow">) {
  return (
    <>
      <div className="hist">
        <div className="hist-title">{histogram.title}</div>
        <div className="spark">
          <SparkBars spark={histogram.spark} />
        </div>
        <div className="spark-labels">
          <SparkLabels spark={histogram.spark} />
        </div>
      </div>
      {slow.length > 0 && <div className="hint">top slow fields</div>}
      {slow.map((row, index) => (
        <div key={index} className="stat">
          {row}
        </div>
      ))}
    </>
  );
}
