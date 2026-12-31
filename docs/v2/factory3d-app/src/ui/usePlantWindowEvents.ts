/** Window-level input: keyboard shortcuts. */
import { useEffect } from "react";
import type { PlantActions } from "../plant/actions.ts";
import { keyboardTargetIsEditable } from "./uiChrome.ts";

export function usePlantWindowEvents(actions: PlantActions | null) {
  useEffect(() => {
    if (!actions) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (keyboardTargetIsEditable(event.target)) return;
      if (actions.handleKey(event.key)) event.preventDefault();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [actions]);
}
