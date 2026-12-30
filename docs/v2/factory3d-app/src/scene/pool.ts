/** What the plant hands the scene on each repaint, and what a pool offers back. */
import type { FieldStepPlan } from "../domain/interpretChoreography.ts";
import type { FieldGeometry } from "../domain/roomLayout.ts";
import type { LatchMode, SheetPlacement } from "../domain/feLatch.ts";
import type { Location } from "../domain/location.ts";
import type { FieldFlipbook } from "../paint/fieldFlipbook.ts";
import type {
  FactoryEvent,
  ProjectedL0State,
  ProjectedLocations,
  SpanNode,
} from "../types/index.ts";

/** The flipbook with the room's per-field choreography attached. */
export type RoomBook = FieldFlipbook & {
  plans: FieldStepPlan[];
  geometries: (FieldGeometry | null)[];
};

export interface FrameView {
  events: readonly FactoryEvent[];
  shownEvents: FactoryEvent[];
  cursor: number;
  playing: boolean;
  latchMode: LatchMode;
  location: Location;
  /** Child spans of the drilled span. */
  nodes: readonly SpanNode[];
  /** Where sheets are presented, after the latch and the ingress hold. */
  locations: ProjectedLocations;
  placements: readonly SheetPlacement[];
  viewState: ProjectedL0State;
  roomBook: RoomBook | null;
  /** A play tick: skip panels that did not change. */
  light: boolean;
  /** Repaint wall plots now instead of debouncing. */
  force: boolean;
}

export interface Pool {
  apply(view: FrameView): void;
  /** Drop memory a seek can do without. */
  release?(): void;
  /** Forget everything painted for the previous trace. */
  clear?(): void;
}
