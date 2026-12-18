import type {
  GradeEngine,
  GradeProgress,
  GradeResult,
  GradeUploadedFile,
  TimingSnapshot,
} from '../types';
import { assertSafeRelativePath, decodeBase64ToText } from '../util';

type WorkerInbound =
  | { type: 'status'; message: string; timing?: TimingSnapshot }
  | {
      type: 'ready';
      capabilities?: { python?: string; opencv?: string };
      timing?: TimingSnapshot;
    }
  | { type: 'result'; result: Record<string, unknown>; timing?: TimingSnapshot }
  | { type: 'error'; message: string };

function repoBaseUrl(): string {
  return window.location.origin.replace(/\/$/, '');
}

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error ?? new Error('read failed'));
    reader.onload = () => {
      const dataUrl = String(reader.result ?? '');
      const comma = dataUrl.indexOf(',');
      resolve(comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl);
    };
    reader.readAsDataURL(file);
  });
}

async function encodeUploads(
  uploaded: GradeUploadedFile[],
): Promise<{ relativePath: string; base64: string }[]> {
  const encoded: { relativePath: string; base64: string }[] = [];
  for (const entry of uploaded) {
    assertSafeRelativePath(entry.relativePath, 'upload path');
    if (entry.base64) {
      encoded.push({
        relativePath: entry.relativePath,
        base64: entry.base64,
      });
      continue;
    }
    if (!entry.file) continue;
    encoded.push({
      relativePath: entry.relativePath,
      base64: await fileToBase64(entry.file),
    });
  }
  if (encoded.length === 0) {
    throw new Error('No readable files in the uploaded folder.');
  }
  return encoded;
}

function previewFromResult(result: Record<string, unknown>): string | null {
  const b64 = result.first_checked_png_base64;
  if (typeof b64 === 'string' && b64.length > 0) {
    const path =
      typeof result.first_checked_image_path === 'string'
        ? result.first_checked_image_path
        : '';
    const mime = /\.jpe?g$/i.test(path) ? 'image/jpeg' : 'image/png';
    return `data:${mime};base64,${b64}`;
  }
  return null;
}

function sheetsFromResult(result: Record<string, unknown>) {
  const sheetsRaw = Array.isArray(result.sheets) ? result.sheets : [];
  return sheetsRaw.map((sheet) => {
    const row = sheet as Record<string, unknown>;
    return {
      file_id: String(row.file_id ?? 'unknown'),
      error: typeof row.error === 'string' ? row.error : undefined,
      score:
        typeof row.score === 'number' || row.score === null
          ? (row.score as number | null)
          : undefined,
    };
  });
}

function csvFromResult(result: Record<string, unknown>): string {
  if (typeof result.results_csv === 'string') return result.results_csv;
  if (!Array.isArray(result.output_files)) return '';
  const csvFile = (
    result.output_files as { path: string; base64: string }[]
  ).find((file) => file.path.toLowerCase().endsWith('.csv'));
  if (!csvFile) return '';
  return decodeBase64ToText(csvFile.base64);
}

export function createPyodideEngine(): GradeEngine {
  let worker: Worker | null = null;
  let ready = false;
  let preparePromise: Promise<void> | null = null;
  let runPromise: Promise<GradeResult> | null = null;
  /** Bumped on dispose so in-flight prepare/run cannot mark a dead worker ready. */
  let generation = 0;

  const ensureWorker = () => {
    if (worker) return worker;
    worker = new Worker(`${repoBaseUrl()}/pyodide/demo/worker.js`, {
      type: 'module',
    });
    return worker;
  };

  const resetWorker = () => {
    worker?.terminate();
    worker = null;
    ready = false;
    preparePromise = null;
  };

  const waitForMessage = (
    expectedGeneration: number,
    filter: (msg: WorkerInbound) => boolean,
    onProgress?: (progress: GradeProgress) => void,
  ): Promise<WorkerInbound> =>
    new Promise((resolve, reject) => {
      const current = ensureWorker();
      const onMessage = (event: MessageEvent<WorkerInbound>) => {
        if (expectedGeneration !== generation) {
          cleanup();
          reject(new Error('Pyodide engine was disposed'));
          return;
        }
        const msg = event.data;
        if (msg.type === 'status') {
          onProgress?.({ message: msg.message, timing: msg.timing });
          return;
        }
        if (msg.type === 'error') {
          cleanup();
          reject(new Error(msg.message));
          return;
        }
        if (filter(msg)) {
          cleanup();
          resolve(msg);
        }
      };
      const onError = (event: ErrorEvent) => {
        cleanup();
        reject(new Error(event.message || 'Pyodide worker failed'));
      };
      const cleanup = () => {
        current.removeEventListener('message', onMessage);
        current.removeEventListener('error', onError);
      };
      current.addEventListener('message', onMessage);
      current.addEventListener('error', onError);
    });

  const engine: GradeEngine = {
    id: 'pyodide',
    label: 'Pyodide (in-browser Python)',
    describe: () =>
      'Runs real Python OMRChecker in a worker. Requires `cd pyodide && npm run demo:prepare`.',
    async prepare(onProgress) {
      if (ready) {
        onProgress?.({ message: 'Pyodide already ready.' });
        return;
      }
      if (!preparePromise) {
        const expectedGeneration = generation;
        preparePromise = (async () => {
          const current = ensureWorker();
          onProgress?.({ message: 'Loading Pyodide runtime…' });
          const readyWait = waitForMessage(
            expectedGeneration,
            (msg) => msg.type === 'ready',
            onProgress,
          );
          current.postMessage({
            type: 'init',
            baseUrl: repoBaseUrl(),
            viewport: {
              width: window.innerWidth,
              height: window.innerHeight,
            },
          });
          const msg = await readyWait;
          if (expectedGeneration !== generation) {
            throw new Error('Pyodide engine was disposed');
          }
          if (msg.type !== 'ready') {
            throw new Error('Pyodide worker did not become ready');
          }
          ready = true;
          const python = msg.capabilities?.python ?? '?';
          const opencv = msg.capabilities?.opencv ?? '?';
          onProgress?.({
            message: `Pyodide ready · Python ${python} · OpenCV ${opencv}`,
            timing: msg.timing,
          });
        })().catch((error) => {
          if (expectedGeneration === generation) {
            resetWorker();
          }
          throw error;
        });
      }
      await preparePromise;
    },
    async run(job, onProgress) {
      if (runPromise) {
        throw new Error('Pyodide engine is already running a job.');
      }
      runPromise = (async () => {
        await engine.prepare(onProgress);
        const expectedGeneration = generation;
        const current = ensureWorker();
        const useEntry = job.useEntry !== false;
        const viewport = {
          width: window.innerWidth,
          height: window.innerHeight,
        };

        const resultWait = waitForMessage(
          expectedGeneration,
          (msg) => msg.type === 'result',
          onProgress,
        );

        if (job.sample) {
          assertSafeRelativePath(job.sample.sampleDir, 'sampleDir');
          for (const rel of job.sample.images) {
            assertSafeRelativePath(rel, 'sample image');
          }
          current.postMessage({
            type: useEntry ? 'run_entry' : 'run_directory',
            baseUrl: repoBaseUrl(),
            sampleDir: job.sample.sampleDir,
            files: job.sample.images,
            includeCheckedPng: Boolean(job.includeCheckedPreview),
            collectOutputFiles: false,
            viewport,
          });
        } else if (job.uploadedFiles?.length) {
          current.postMessage({
            type: 'run_entry',
            baseUrl: repoBaseUrl(),
            uploadedFiles: await encodeUploads(job.uploadedFiles),
            includeCheckedPng: Boolean(job.includeCheckedPreview),
            collectOutputFiles: false,
            viewport,
          });
        } else {
          throw new Error(
            'Pyodide engine needs a bundled sample or uploaded folder files.',
          );
        }

        const msg = await resultWait;
        if (expectedGeneration !== generation) {
          throw new Error('Pyodide engine was disposed');
        }
        if (msg.type !== 'result') {
          throw new Error('Unexpected worker response');
        }
        const result = msg.result;
        const sheets = sheetsFromResult(result);
        return {
          engine: 'pyodide',
          csv: csvFromResult(result),
          sheetCount:
            typeof result.sheet_count === 'number'
              ? result.sheet_count
              : sheets.length,
          sheets,
          previewDataUrl: previewFromResult(result),
          timing: msg.timing,
          raw: result,
        } satisfies GradeResult;
      })();

      try {
        return await runPromise;
      } finally {
        runPromise = null;
      }
    },
    dispose() {
      generation += 1;
      runPromise = null;
      resetWorker();
    },
  };
  return engine;
}
