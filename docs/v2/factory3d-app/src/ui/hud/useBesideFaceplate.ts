/** Keeps HUD boxes clear of a resized faceplate. */
import { usePlantState } from "../../store/plantStore.ts";
import { faceplateBesideRightCss } from "../uiChrome.ts";

export function useBesideFaceplate() {
  const width = usePlantState((state) => state.faceplateWidthPx);
  return width == null ? undefined : { right: faceplateBesideRightCss(width) };
}
