/** The virtualised event list; a row click scrubs to that event. */
import { eventLogModel } from "../../ui/eventLogModel.ts";
import { publish } from "../../store/plantStore.ts";
import type { FactoryEvent } from "../../types/index.ts";
import type { Session } from "../state/session.ts";

export function createEventLog({
  session,
  viewHeight,
  isBusy,
  seek,
}: {
  session: Pick<Session, "cursor" | "playing" | "followLatestLog">;
  /** Height of the list as the page lays it out. */
  viewHeight: () => number;
  isBusy: () => boolean;
  seek: (seq: number) => void;
}) {
  return {
    scrubTo(seq: number) {
      // Unfollow first, so the seek publishes a log that keeps the row in view.
      session.followLatestLog = false;
      seek(seq);
    },
    sync(eventsUpTo: readonly FactoryEvent[]) {
      const { cursor, playing, followLatestLog } = session;
      const animIdle = !playing && !isBusy();
      publish({
        currentRowIdle: animIdle,
        eventLog: eventLogModel(eventsUpTo, {
          cursorSeq: cursor,
          followLatest: followLatestLog,
          playing,
          viewH: viewHeight() || 220,
          animIdle,
        }),
      });
    },
  };
}

export type EventLog = ReturnType<typeof createEventLog>;
