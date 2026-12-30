import type { ReactNode } from "react";
import { usePlantState } from "../store/plantStore.ts";

/** The plant canvas and the HUD over it. */
export function Viewport({ children }: { children: ReactNode }) {
  const hover = usePlantState((state) => state.hoverClickable);
  const flying = usePlantState((state) => state.freeFly);
  const className = [hover && "hover-clickable", flying && "free-fly"]
    .filter(Boolean)
    .join(" ");
  return (
    <div id="viewport" className={className || undefined}>
      {children}
    </div>
  );
}
