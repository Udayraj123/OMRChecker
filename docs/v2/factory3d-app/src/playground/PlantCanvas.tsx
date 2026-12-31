import { Canvas, useThree } from "@react-three/fiber";
import { useEffect, useState, type RefObject } from "react";
import type { PlantActions } from "../plant/actions.ts";
import { mountFactoryPlayground } from "../plant/boot.ts";
import { createOverviewCamera } from "../scene/overview.ts";
import { PlantScene } from "../scene/PlantScene.tsx";
import { createSceneRegistry, type SceneRegistry } from "../scene/sceneRegistry.ts";

interface PlantRuntimeProps {
  eventLogRef: RefObject<HTMLDivElement | null>;
  onActions: (actions: PlantActions) => void;
}

/** Mounts the plant once the scene's components have mounted. */
function PlantRuntime({
  registry,
  eventLogRef,
  onActions,
  onDisposed,
}: PlantRuntimeProps & { registry: SceneRegistry; onDisposed: () => void }) {
  const get = useThree((state) => state.get);

  useEffect(() => {
    let cancelled = false;
    let unmount: (() => void) | null = null;
    // Outside React's commit, so the plant can commit scene changes synchronously.
    queueMicrotask(() => {
      if (cancelled) return;
      try {
        const plant = mountFactoryPlayground({
          registry,
          scene: get().scene,
          eventLogHeight: () => eventLogRef.current?.clientHeight ?? 0,
          onDisposed,
        });
        unmount = plant.unmount;
        onActions(plant.actions);
        plant.demo.loadCatalog().catch((err: unknown) => {
          console.error(err);
        });
      } catch (err) {
        console.error(err);
      }
    });
    return () => {
      cancelled = true;
      unmount?.();
    };
  }, [get, registry, eventLogRef, onActions, onDisposed]);

  return null;
}

/** The R3F host: it owns the renderer, the canvas size and the frame loop. */
export function PlantCanvas(props: PlantRuntimeProps) {
  const [camera] = useState(createOverviewCamera);
  const [registry] = useState(createSceneRegistry);
  const [mounted, setMounted] = useState(true);
  const [onDisposed] = useState(() => () => {
    setMounted(false);
  });
  if (!mounted) return null;
  return (
    <Canvas
      flat
      camera={camera}
      // The device's ratio, capped at 2.
      dpr={[0, 2]}
      gl={{ antialias: true, alpha: false, powerPreference: "default" }}
      // Integer layout size, as `clientWidth` reports it.
      resize={{ offsetSize: true, scroll: false, debounce: 0 }}
      // Unpositioned, so the HUD siblings stay above the canvas.
      style={{ position: "static" }}
    >
      <PlantScene registry={registry} />
      <PlantRuntime {...props} registry={registry} onDisposed={onDisposed} />
    </Canvas>
  );
}
