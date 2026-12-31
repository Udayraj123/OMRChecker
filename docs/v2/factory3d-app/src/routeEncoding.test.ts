import { describe, expect, it } from "vitest";
import {
  packetColorForRoute,
  PACKET_COLORS,
  routeBadgeClass,
} from "./domain/routeEncoding.ts";

describe("routeBadgeClass", () => {
  it("maps ok / multi-mark / errors from route_reason and destination", () => {
    expect(routeBadgeClass({ route_reason: "ok", destination: "Results" })).toBe("ok");
    expect(
      routeBadgeClass({
        route_reason: "multi_marked",
        destination: "MultiMarked",
      }),
    ).toBe("mm");
    expect(
      routeBadgeClass({
        route_reason: "identifier_multi_marked",
        destination: "MultiMarked",
      }),
    ).toBe("mm");
    expect(routeBadgeClass({ destination: "MultiMarked" })).toBe("mm");
    expect(routeBadgeClass({ destination: "Results" })).toBe("ok");
    expect(routeBadgeClass({ route_reason: "error", destination: "Errors" })).toBe(
      "err",
    );
  });
});

describe("packetColorForRoute", () => {
  it("tints packets by sink and route_reason", () => {
    expect(packetColorForRoute({ route_reason: "ok" }, "Results")).toBe(
      PACKET_COLORS.results,
    );
    expect(packetColorForRoute(null, "Results")).toBe(PACKET_COLORS.results);
    expect(packetColorForRoute(null, "MultiMarked")).toBe(PACKET_COLORS.multiMarked);
    expect(packetColorForRoute({ destination: "Errors" }, "collector")).toBe(
      PACKET_COLORS.errors,
    );
    expect(packetColorForRoute(null, "split")).toBe(PACKET_COLORS.inFlight);
  });
});
