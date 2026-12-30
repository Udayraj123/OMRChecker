import { useStore } from "zustand";
import { AreaPads } from "./AreaPads.tsx";
import { BeltDeck } from "./BeltDeck.tsx";
import { CameraRig } from "./CameraRig.tsx";
import { FrameLayer } from "./FrameLayer.tsx";
import { CanvasPanel } from "./primitives/CanvasPanel.tsx";
import { Box } from "./primitives/Box.tsx";
import { Routes } from "./Routes.tsx";
import type { PanelMesh, PanelSpec, SceneRegistry } from "./sceneRegistry.ts";
import { Stations } from "./Stations.tsx";
import { useFrameStep } from "./useFrameStep.ts";

const SKY = 0xc9cbcb;

/** Background, fog, lights and ground. */
function StageSet() {
  return (
    <>
      <color attach="background" args={[SKY]} />
      <fog attach="fog" args={[SKY, 20, 48]} />
      <ambientLight args={[0xffffff, 0.72]} />
      <directionalLight args={[0xffffff, 0.9]} position={[-5, 12, 7]} />
      <Box size={[28, 0.08, 12]} color={0xb6b8b8} position={[0, -0.04, 0]} />
    </>
  );
}

/** Stations, belt and pads; all remounted for each new plant. */
function Plant({ registry }: { registry: SceneRegistry }) {
  const topology = useStore(registry.content, (content) => content.topology);
  if (!topology) return null;
  return (
    <group key={topology.generation}>
      <Stations stations={topology.stations} registry={registry} />
      <Routes segments={topology.edges} opacity={0.55} />
      <BeltDeck deck={topology.deck} registry={registry} />
      <Routes segments={topology.diverts} />
      <Box
        size={[topology.hub.w, topology.hub.h, topology.hub.d]}
        color={topology.hub.color}
        position={[topology.hub.x, topology.hub.y, topology.hub.z]}
      />
      <AreaPads pads={topology.pads} hits={registry.areaHits} />
    </group>
  );
}

function Panels({
  registry,
  kind,
}: {
  registry: SceneRegistry;
  kind: "walls" | "previews";
}) {
  const specs: readonly PanelSpec[] = useStore(
    registry.content,
    (content) => content[kind],
  );
  const meshes: Map<string, PanelMesh> = registry[kind];
  return specs.map((spec) => (
    <CanvasPanel key={spec.bayId} spec={spec} meshes={meshes} />
  ));
}

export function PlantScene({ registry }: { registry: SceneRegistry }) {
  useFrameStep(registry, "overlays");
  useFrameStep(registry, "hover");
  useFrameStep(registry, "indicator");
  return (
    <>
      <StageSet />
      {/* Drilled span blocks and field rain. */}
      <FrameLayer
        registry={registry}
        layer="innerLayer"
        step="packets"
        visible={false}
      />
      <Plant registry={registry} />
      <Panels registry={registry} kind="walls" />
      <Panels registry={registry} kind="previews" />
      <FrameLayer registry={registry} layer="flightLayer" step="flights" />
      <FrameLayer registry={registry} layer="roomLayer" step="room" />
      <CameraRig registry={registry} />
    </>
  );
}
