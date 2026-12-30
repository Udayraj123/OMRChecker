import { useRef, useState } from "react";
import type { PlantActions } from "../plant/actions.ts";
import { PlantActionsContext } from "../ui/actionsContext.ts";
import { Faceplate } from "../ui/faceplate/Faceplate.tsx";
import { Footer } from "../ui/Footer.tsx";
import { Header } from "../ui/Header.tsx";
import { HelpOverlay } from "../ui/HelpOverlay.tsx";
import { AlarmBanner } from "../ui/hud/AlarmBanner.tsx";
import { Crumbs } from "../ui/hud/Crumbs.tsx";
import { HudMetrics } from "../ui/hud/HudMetrics.tsx";
import { PlantStatus } from "../ui/hud/PlantStatus.tsx";
import { usePlantWindowEvents } from "../ui/usePlantWindowEvents.ts";
import { Viewport } from "../ui/Viewport.tsx";
import { PlantCanvas } from "./PlantCanvas.tsx";

export function PlaygroundShell() {
  const eventLogRef = useRef<HTMLDivElement>(null);
  const [actions, setActions] = useState<PlantActions | null>(null);
  usePlantWindowEvents(actions);

  return (
    <PlantActionsContext.Provider value={actions}>
      <div className="playground-root">
        <Header />
        <HelpOverlay />
        <Viewport>
          <PlantCanvas eventLogRef={eventLogRef} onActions={setActions} />
          <HudMetrics />
          <Crumbs />
          <AlarmBanner />
          <PlantStatus />
          <Faceplate eventLogRef={eventLogRef} />
        </Viewport>
        <Footer />
      </div>
    </PlantActionsContext.Provider>
  );
}
