/** Bring the scene and the page up to date with the session and location. */
import { frameModel, placeSheets, repaintKind } from "../../domain/frameModel.ts";
import { focusParent } from "../../domain/location.ts";
import type { IngressScanner } from "../../scene/ingressScanner.ts";
import type { Pool } from "../../scene/pool.ts";
import type { LocationReader } from "../state/location.ts";
import type { Session } from "../state/session.ts";
import type { Flipbook } from "../rooms/flipbook.ts";
import type { TraceQueries } from "../trace/queries.ts";

export function createPresenter({
  session,
  location,
  queries,
  ingress,
  flipbook,
  pools,
}: {
  session: Pick<Session, "events" | "cursor" | "playing" | "feLatchMode">;
  location: LocationReader;
  queries: Pick<TraceQueries, "projectL0" | "buildIndex">;
  ingress: Pick<IngressScanner, "hold">;
  flipbook: Pick<Flipbook, "book">;
  /** Applied in order: later entries may read what earlier ones placed. */
  pools: readonly Pool[];
}) {
  const inputs = () => ({
    events: session.events,
    cursor: session.cursor,
    playing: session.playing,
    latchMode: session.feLatchMode,
    location: location.get(),
    page: flipbook.book?.index,
  });
  let shown: ReturnType<typeof inputs> | null = null;

  function apply({ light, force }: { light: boolean; force: boolean }) {
    const { events, cursor, playing, latchMode } = inputs();
    const where = location.get();
    const model = frameModel({ events, cursor, latchMode }, queries.projectL0);
    const { children, bySpan } = queries.buildIndex(cursor);
    const nodes = (children.get(focusParent(where)) || [])
      .map((id) => bySpan.get(id))
      .filter((node) => node !== undefined);
    // Ingress scan: one beam sweep before the sheet may leave ingress visually.
    const locations = ingress.hold(model.locations, session);
    const view = {
      events,
      shownEvents: model.shownEvents,
      cursor,
      playing,
      latchMode,
      location: where,
      nodes,
      locations,
      ...placeSheets(model, locations),
      roomBook: flipbook.book,
      light,
      force,
    };
    for (const pool of pools) pool.apply(view);
  }

  return {
    /** After any action; with nothing changed it repaints fully. */
    present() {
      if (!session.events.length) return;
      const next = inputs();
      const kind = repaintKind(shown, next);
      shown = next;
      apply(kind);
    },
    /** A wall-clock effect moved on while the inputs stayed put. */
    reapply() {
      if (session.events.length) apply({ light: true, force: false });
    },
    release() {
      for (const pool of pools) pool.release?.();
    },
    clear() {
      for (const pool of pools) pool.clear?.();
    },
  };
}

export type Presenter = ReturnType<typeof createPresenter>;
