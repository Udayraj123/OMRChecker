/** The bubbles room's field flipbook: the one step authority inside that room. */
import {
  fieldPageMs,
  nextStepIndex,
  planAt,
  planFieldSteps,
} from "../../domain/interpretChoreography.ts";
import { inBubblesRoom } from "../../domain/location.ts";
import { fieldGeometries, parseSheetFrame } from "../../domain/roomLayout.ts";
import {
  buildFieldFlipbook,
  flipbookHintText,
  flipbookJumpSeq,
  flipbookOnGlobalPage,
  flipbookPageCount,
} from "../../paint/fieldFlipbook.ts";
import type { RoomBook } from "../../scene/pool.ts";
import { roomPage } from "../state/roomPage.ts";
import type { LocationReader } from "../state/location.ts";
import type { Session } from "../state/session.ts";

export function createFlipbook({
  session,
  location,
  lowConfidenceBelow,
}: {
  session: Pick<Session, "events" | "cursor" | "maxSeq">;
  location: LocationReader;
  lowConfidenceBelow: () => number;
}) {
  // The page lives in the store; the pages themselves are derived from events.
  let pages: Omit<RoomBook, "index"> | null = null;
  const current = (): RoomBook | null => pages && { ...pages, index: roomPage.get() };

  /** True while the bubbles room shows a field flipbook with pages. */
  const isOpen = () => Boolean(inBubblesRoom(location.get()) && pages?.entries.length);
  const currentPlan = () => (pages ? planAt(pages.plans, roomPage.get()) : null);
  const pageCount = () => flipbookPageCount(current());

  /** Read the fields up to the cursor; stepping pages does not rebuild. */
  function rebuild() {
    const built = buildFieldFlipbook(session.events, session.cursor);
    pages =
      built &&
      Object.assign(built, {
        plans: planFieldSteps(built.entries, lowConfidenceBelow()),
        geometries: fieldGeometries(
          built.entries,
          parseSheetFrame(built.sheetDimensions),
        ),
      });
    roomPage.set(built?.index ?? 0);
  }

  /** Show a page and move the cursor to where that field was read. */
  function apply(index: number) {
    if (!pages?.entries.length) return;
    const count = pageCount();
    const page = ((index % count) + count) % count;
    roomPage.set(page);
    const last = pages.entries[pages.entries.length - 1]!;
    const seq =
      page >= pages.entries.length
        ? (pages.globalSeq ?? flipbookJumpSeq(last))
        : flipbookJumpSeq(pages.entries[page]!);
    session.cursor = Math.min(session.maxSeq, seq);
  }

  return {
    get book() {
      return current();
    },
    isOpen,
    rebuild,
    close() {
      pages = null;
      roomPage.set(0);
    },
    apply,
    /** Returns false when there is no further page in that direction. */
    advance(delta: number) {
      if (!pages?.entries.length) return false;
      const next = nextStepIndex(roomPage.get(), pageCount(), delta);
      if (next == null) return false;
      apply(next);
      return true;
    },
    pageCount,
    onGlobalPage: () => flipbookOnGlobalPage(current()),
    pageMs: (speed: number) => fieldPageMs(pages?.plans ?? [], roomPage.get(), speed),
    hintText() {
      const hint = flipbookHintText(current());
      const plan = currentPlan();
      return plan && hint ? `${hint} · pace ${plan.pace}` : hint;
    },
  };
}

export type Flipbook = ReturnType<typeof createFlipbook>;
