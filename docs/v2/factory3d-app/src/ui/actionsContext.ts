/** The plant actions, null until the plant has mounted. */
import { createContext, useContext } from "react";
import type { PlantActions } from "../plant/actions.ts";

export const PlantActionsContext = createContext<PlantActions | null>(null);

export function usePlantActions() {
  return useContext(PlantActionsContext);
}
