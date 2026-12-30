/** The sheet the evaluate room's table is focused on. */
import { plantStore, publish } from "../../store/plantStore.ts";

export const evalFocus = {
  get: () => plantStore.getState().evalFocusSheetId,
  set: (evalFocusSheetId: string | null) => {
    publish({ evalFocusSheetId });
  },
};
