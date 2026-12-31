/** Open state of the keyboard help overlay. */
import { plantStore, publish } from "../../store/plantStore.ts";

export const plantHelp = {
  isOpen: () => plantStore.getState().helpOpen,
  toggle: () => {
    publish({ helpOpen: !plantStore.getState().helpOpen });
  },
  close: () => {
    publish({ helpOpen: false });
  },
};
