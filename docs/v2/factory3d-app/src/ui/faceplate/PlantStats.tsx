import type { PlantStatsModel } from "./plantStats.ts";

export function PlantStats({ stats }: { stats: PlantStatsModel }) {
  return (
    <>
      <div className="stat">
        {stats.dwell}
        <strong title={stats.wallTitle}>{stats.wall}</strong>
        {" · step "}
        <strong title="Finished span duration_s (perf_counter)">{stats.step}</strong>
        {stats.stepNote != null && (
          <>
            {" "}
            <span className="meta">{stats.stepNote}</span>
          </>
        )}
      </div>
      <div className="stat">{stats.workers}</div>
      <div className="stat">{stats.bayLoad}</div>
      <div className="stat">{stats.occupancy}</div>
    </>
  );
}
