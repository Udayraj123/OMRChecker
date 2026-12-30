import { describe, expect, it } from "vitest";
import { ANIMATION_SPECS, createAnimLedger } from "./domain/animClock.ts";

function fakeClock(start = 1000) {
  let current = start;
  return {
    read: () => current,
    advance: (ms: number) => {
      current += ms;
    },
  };
}

describe("createAnimLedger progress", () => {
  it("arms on first read, runs 0..1 and stays finished", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read);
    expect(ledger.progress("globalThreshold", "k1")).toBe(0);
    clock.advance(ANIMATION_SPECS.globalThreshold.durationMs / 2);
    expect(ledger.progress("globalThreshold", "k1")).toBeCloseTo(0.5);
    clock.advance(ANIMATION_SPECS.globalThreshold.durationMs);
    expect(ledger.progress("globalThreshold", "k1")).toBe(1);
  });

  it("does not re-arm on repeated reads of the same key", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read);
    ledger.progress("detectLocalThreshold", "a");
    clock.advance(100);
    const first = ledger.progress("detectLocalThreshold", "a");
    clock.advance(0);
    expect(ledger.progress("detectLocalThreshold", "a")).toBe(first);
  });

  it("arms a new key independently of an older one", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read);
    ledger.progress("globalThreshold", "old");
    clock.advance(ANIMATION_SPECS.globalThreshold.durationMs);
    expect(ledger.progress("globalThreshold", "old")).toBe(1);
    expect(ledger.progress("globalThreshold", "new")).toBe(0);
  });

  it("reports a negative value while the delayed second sword waits", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read);
    expect(ledger.progress("secondThreshold", "k")).toBeLessThan(0);
    clock.advance(ANIMATION_SPECS.secondThreshold.delayMs);
    expect(ledger.progress("secondThreshold", "k")).toBe(0);
  });

  it("keeps kinds with the same key separate", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read);
    ledger.progress("globalThreshold", "k");
    clock.advance(200);
    expect(ledger.progress("detectSplitMean", "k")).toBe(0);
  });
});

describe("createAnimLedger isAnimating", () => {
  it("is false when nothing was armed", () => {
    expect(createAnimLedger(fakeClock().read).isAnimating()).toBe(false);
  });

  it("stays true until the latest end, including the second sword delay", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read);
    ledger.progress("globalThreshold", "k");
    ledger.progress("secondThreshold", "k");
    const { durationMs, delayMs } = ANIMATION_SPECS.secondThreshold;
    clock.advance(ANIMATION_SPECS.globalThreshold.durationMs + 1);
    expect(ledger.isAnimating()).toBe(true);
    clock.advance(delayMs + durationMs);
    expect(ledger.isAnimating()).toBe(false);
  });
});

describe("createAnimLedger housekeeping", () => {
  it("clear forgets every birth", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read);
    ledger.progress("globalThreshold", "k");
    clock.advance(1000);
    ledger.clear();
    expect(ledger.isAnimating()).toBe(false);
    expect(ledger.progress("globalThreshold", "k")).toBe(0);
  });

  it("evicts the oldest births beyond the cap", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read, 3);
    for (const key of ["a", "b", "c", "d"]) ledger.progress("detectSplitMean", key);
    clock.advance(1000);
    expect(ledger.progress("detectSplitMean", "d")).toBe(1);
    expect(ledger.progress("detectSplitMean", "a")).toBe(0);
  });

  it("exposes birth time and now from the same clock", () => {
    const clock = fakeClock(5000);
    const ledger = createAnimLedger(clock.read);
    expect(ledger.birthOf("evaluateCombo", "7")).toBe(5000);
    clock.advance(40);
    expect(ledger.birthOf("evaluateCombo", "7")).toBe(5000);
    expect(ledger.now()).toBe(5040);
  });
});

describe("preview intro", () => {
  it("keeps the panel busy for the intro window, then lets it go idle", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read);
    ledger.birthOf("previewIntro", "sheet|3|0");
    clock.advance(1319);
    expect(ledger.isAnimating()).toBe(true);
    clock.advance(2);
    expect(ledger.isAnimating()).toBe(false);
  });

  it("restarts the intro when the latched preview changes", () => {
    const clock = fakeClock();
    const ledger = createAnimLedger(clock.read);
    ledger.birthOf("previewIntro", "empty");
    clock.advance(2000);
    ledger.birthOf("previewIntro", "sheet|3|0");
    expect(ledger.isAnimating()).toBe(true);
  });
});

describe("ANIMATION_SPECS", () => {
  it("gives every animation a positive duration", () => {
    for (const spec of Object.values(ANIMATION_SPECS)) {
      expect(spec.durationMs).toBeGreaterThan(0);
      expect(spec.delayMs).toBeGreaterThanOrEqual(0);
    }
  });
});
