/** The idle/busy chip, mirrored onto the current event-log row. */
import { animIdleLabel } from "../../domain/playbackSeek.ts";
import { publish } from "../../store/plantStore.ts";

export function createAnimIndicator() {
  return {
    update({ playing, busy }: { playing: boolean; busy: boolean }) {
      const label = animIdleLabel(playing, busy);
      publish({ animLabel: label, currentRowIdle: label === "idle" });
    },
  };
}

export type AnimIndicator = ReturnType<typeof createAnimIndicator>;
