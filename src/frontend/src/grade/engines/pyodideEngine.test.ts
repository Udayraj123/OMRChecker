import { afterEach, describe, expect, it, vi } from 'vitest';
import { createPyodideEngine } from './pyodideEngine';

type Handler = (event: MessageEvent) => void;

class FakeWorker {
  static last: FakeWorker | null = null;
  listeners = new Map<string, Set<Handler>>();

  constructor(public url: string | URL) {
    FakeWorker.last = this;
  }

  addEventListener(type: string, handler: Handler): void {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type)!.add(handler);
  }

  removeEventListener(type: string, handler: Handler): void {
    this.listeners.get(type)?.delete(handler);
  }

  postMessage(data: unknown): void {
    const msg = data as { type?: string };
    queueMicrotask(() => {
      if (msg.type === 'init') {
        this.emit({
          type: 'ready',
          capabilities: { python: '3.14', opencv: '4.11' },
          timing: { label: 'init', total_ms: 1, steps: [] },
        });
        return;
      }
      if (msg.type === 'run_entry' || msg.type === 'run_directory') {
        this.emit({
          type: 'result',
          result: {
            results_csv: 'file_id,score\nsheet1.jpg,0\n',
            sheet_count: 1,
            sheets: [{ file_id: 'sheet1.jpg', score: 0 }],
            first_checked_png_base64: 'aaaa',
            first_checked_image_path: 'CheckedOMRs/sheet1.png',
          },
          timing: { label: 'run', total_ms: 2, steps: [] },
        });
      }
    });
  }

  terminate(): void {
    this.listeners.clear();
  }

  emit(data: unknown): void {
    for (const handler of this.listeners.get('message') ?? []) {
      handler({ data } as MessageEvent);
    }
  }
}

describe('createPyodideEngine', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    FakeWorker.last = null;
  });

  it('prepares the worker then runs a bundled sample', async () => {
    vi.stubGlobal('Worker', FakeWorker as unknown as typeof Worker);
    vi.stubGlobal('window', {
      location: { origin: 'http://localhost:5174' },
      innerWidth: 800,
      innerHeight: 600,
    });

    const engine = createPyodideEngine();
    await engine.prepare();
    expect(FakeWorker.last?.url.toString()).toContain(
      '/pyodide/demo/worker.js',
    );

    const result = await engine.run({
      sample: {
        name: 'demo',
        sampleDir: '1-mobile-camera',
        images: ['MobileCamera/sheet1.jpg'],
      },
      includeCheckedPreview: true,
    });

    expect(result.engine).toBe('pyodide');
    expect(result.csv).toContain('sheet1.jpg');
    expect(result.sheetCount).toBe(1);
    expect(result.previewDataUrl).toMatch(/^data:image\/png;base64,/);
    engine.dispose?.();
  });

  it('rejects overlapping runs', async () => {
    vi.stubGlobal('Worker', FakeWorker as unknown as typeof Worker);
    vi.stubGlobal('window', {
      location: { origin: 'http://localhost:5174' },
      innerWidth: 800,
      innerHeight: 600,
    });

    const engine = createPyodideEngine();
    const job = {
      sample: {
        name: 'demo',
        sampleDir: '1-mobile-camera',
        images: ['MobileCamera/sheet1.jpg'],
      },
    };
    const first = engine.run(job);
    await expect(engine.run(job)).rejects.toThrow(/already running/i);
    await first;
    engine.dispose?.();
  });
});
