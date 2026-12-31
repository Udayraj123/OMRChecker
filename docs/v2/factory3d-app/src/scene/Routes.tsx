import { Box } from "./primitives/Box.tsx";
import type { SegmentSpec } from "./topology.ts";

/** Belt branches: the edges through the kind bays, or the divert chutes. */
export function Routes({
  segments,
  opacity,
}: {
  segments: readonly SegmentSpec[];
  opacity?: number;
}) {
  return segments.map(({ size, color, position, quaternion }, index) => (
    <Box
      key={index}
      size={size}
      color={color}
      position={position}
      quaternion={quaternion}
      {...(opacity !== undefined && { opacity })}
    />
  ));
}
