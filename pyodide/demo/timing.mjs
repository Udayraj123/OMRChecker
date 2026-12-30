/** Lightweight step timer for the Pyodide worker and UI. */

export function createTimingSession(label) {
  const startedAt = performance.now();
  /** @type {{ name: string, ms: number }[]} */
  const steps = [];
  let mark = startedAt;

  return {
    label,
    async step(name, work) {
      const begin = performance.now();
      try {
        return await work();
      } finally {
        const ms = performance.now() - begin;
        steps.push({ name, ms: Number(ms.toFixed(1)) });
        mark = performance.now();
      }
    },
    note(name, ms = performance.now() - mark) {
      steps.push({ name, ms: Number(ms.toFixed(1)) });
      mark = performance.now();
    },
    snapshot() {
      const totalMs = Number((performance.now() - startedAt).toFixed(1));
      return {
        label,
        total_ms: totalMs,
        steps: steps.map((step) => ({ ...step })),
      };
    },
  };
}

export function formatTimingLines(timing) {
  if (!timing?.steps?.length) return [];
  return timing.steps.map(
    (step) => `${step.name}: ${(step.ms / 1000).toFixed(2)}s`,
  );
}
