/** The faceplate's clickable lists: sheets at a bay and child spans. */
import type { FaceplateBodyModel } from "./faceplateModel.ts";

export function BaySheets({
  bay,
  onPick,
}: {
  bay: NonNullable<FaceplateBodyModel["baySheets"]>;
  onPick: (sheetId: string) => void;
}) {
  return (
    <>
      <div className="stat">
        {"selected bay "}
        <strong>{bay.label}</strong>
        {` · ${bay.sheetIds.length} sheet(s) here`}
      </div>
      {bay.sheetIds.length > 0 && (
        <div className="hint">sheets at bay — click to open</div>
      )}
      {bay.sheetIds.map((sheetId) => (
        <button
          key={sheetId}
          type="button"
          data-sheet={sheetId}
          onClick={(event) => {
            event.currentTarget.blur();
            onPick(sheetId);
          }}
        >
          {sheetId}
        </button>
      ))}
    </>
  );
}

export function SpanList({
  spans,
  note,
  onPick,
}: {
  spans: FaceplateBodyModel["spans"];
  note: string | null;
  onPick: (spanId: string) => void;
}) {
  return (
    <>
      {spans.map((span) => (
        <button
          key={span.spanId}
          type="button"
          className={span.hasKids ? "has-kids" : ""}
          data-span={span.spanId}
          onClick={(event) => {
            event.currentTarget.blur();
            onPick(span.spanId);
          }}
        >
          <div className="kind">{span.kind}</div>
          <div className="meta">{span.meta}</div>
        </button>
      ))}
      {note != null && <div className="hint">{note}</div>}
    </>
  );
}
