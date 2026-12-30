import { usePlantState } from "../../store/plantStore.ts";
import { SparkBars, SparkLabels } from "./Spark.tsx";
import { useBesideFaceplate } from "./useBesideFaceplate.ts";

export function HudMetrics() {
  const spark = usePlantState((state) => state.sheetSpark);
  return (
    <div id="hud-metrics" style={useBesideFaceplate()}>
      <div className="panel" id="hud-sheet-hist">
        <div className="hist-title">sheet duration · omr_sheet_duration_seconds</div>
        <div className="spark" id="hud-sheet-spark">
          <SparkBars spark={spark} />
        </div>
        <div className="spark-labels" id="hud-sheet-labels">
          <SparkLabels spark={spark} />
        </div>
      </div>
    </div>
  );
}
