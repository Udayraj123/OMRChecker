/** Canvas-textured planes by bay id, listed in the scene on first use. */
import type { PanelMesh, PanelSpec, SceneRegistry } from "./sceneRegistry.ts";

export function createCanvasPanelSet<S extends Pick<PanelSpec, "texture">>(
  registry: Pick<SceneRegistry, "content" | "commit" | "walls" | "previews">,
  kind: "walls" | "previews",
  create: (bayId: string) => S,
  planeSpec: (bayId: string) => Omit<PanelSpec, "bayId" | "texture">,
) {
  const panels = new Map<string, S & { mesh: PanelMesh }>();

  function ensure(bayId: string) {
    const known = panels.get(bayId);
    if (known) return known;
    const state = create(bayId);
    registry.commit({
      [kind]: [
        ...registry.content.getState()[kind],
        { bayId, texture: state.texture, ...planeSpec(bayId) },
      ],
    });
    const panel = Object.assign(state, { mesh: registry[kind].get(bayId)! });
    panels.set(bayId, panel);
    return panel;
  }

  return { panels, ensure };
}
