import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createApiEngine } from './engines/apiEngine';
import { createPyodideEngine } from './engines/pyodideEngine';
import { loadGradeSamples } from './sampleCatalog';
import type {
  GradeEngine,
  GradeEngineId,
  GradeProgress,
  GradeResult,
  GradeSampleRef,
  TimingSnapshot,
} from './types';
import { errorMessage } from './util';
import './GradeView.css';

function revokeBlobUrl(url: string | null | undefined): void {
  if (url?.startsWith('blob:')) URL.revokeObjectURL(url);
}

function downloadText(filename: string, text: string, type: string): void {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

async function readDirectoryRecursive(
  handle: FileSystemDirectoryHandle,
  prefix = '',
): Promise<{ relativePath: string; file: File }[]> {
  const files: { relativePath: string; file: File }[] = [];
  for await (const [name, entry] of handle.entries()) {
    const relativePath = prefix ? `${prefix}/${name}` : name;
    if (entry.kind === 'file') {
      files.push({
        relativePath,
        file: await (entry as FileSystemFileHandle).getFile(),
      });
    } else if (entry.kind === 'directory') {
      files.push(
        ...(await readDirectoryRecursive(
          entry as FileSystemDirectoryHandle,
          relativePath,
        )),
      );
    }
  }
  return files;
}

function createDefaultEngines(): Map<GradeEngineId, GradeEngine> {
  return new Map<GradeEngineId, GradeEngine>([
    ['api', createApiEngine()],
    ['pyodide', createPyodideEngine()],
  ]);
}

export function GradeView() {
  const [engineId, setEngineId] = useState<GradeEngineId>('api');
  const [samples, setSamples] = useState<GradeSampleRef[]>([]);
  const [sampleKey, setSampleKey] = useState('');
  const [useEntry, setUseEntry] = useState(true);
  const [includePreview, setIncludePreview] = useState(true);
  const [status, setStatus] = useState('Pick a sample or open a folder.');
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<GradeResult | null>(null);
  const [timing, setTiming] = useState<TimingSnapshot | null>(null);
  const [uploaded, setUploaded] = useState<
    { relativePath: string; file: File }[] | null
  >(null);
  const [engines] = useState(createDefaultEngines);
  const previewUrlRef = useRef<string | null>(null);
  const aliveRef = useRef(true);

  const engine = engines.get(engineId) ?? engines.get('api')!;
  const selectedSample = useMemo(
    () => samples.find((sample) => sample.sampleDir === sampleKey) ?? null,
    [samples, sampleKey],
  );
  const canRun = Boolean(uploaded?.length || selectedSample);

  const applyProgress = useCallback((progress: GradeProgress) => {
    if (!aliveRef.current) return;
    setStatus(progress.message);
    if (progress.timing) setTiming(progress.timing);
  }, []);

  useEffect(() => {
    aliveRef.current = true;
    void loadGradeSamples()
      .then((list) => {
        if (!aliveRef.current) return;
        setSamples(list);
        if (list[0]) {
          setSampleKey(list[0].sampleDir);
          setStatus(`Loaded ${list.length} sample(s). Ready to grade.`);
        } else {
          setStatus('No bundled samples found.');
        }
      })
      .catch((error: unknown) => {
        if (!aliveRef.current) return;
        setStatus(`Sample catalog failed: ${errorMessage(error)}`);
      });
    return () => {
      aliveRef.current = false;
      revokeBlobUrl(previewUrlRef.current);
      previewUrlRef.current = null;
      engines.get('pyodide')?.dispose?.();
    };
  }, [engines]);

  const runGrade = useCallback(async () => {
    if (!canRun) {
      setStatus('Pick a bundled sample or open a local folder first.');
      return;
    }
    setBusy(true);
    revokeBlobUrl(previewUrlRef.current);
    previewUrlRef.current = null;
    setResult(null);
    setTiming(null);
    try {
      await engine.prepare(applyProgress);
      const gradeResult = await engine.run(
        {
          sample: uploaded ? undefined : (selectedSample ?? undefined),
          uploadedFiles: uploaded ?? undefined,
          useEntry,
          includeCheckedPreview: includePreview,
        },
        applyProgress,
      );
      if (!aliveRef.current) {
        revokeBlobUrl(gradeResult.previewDataUrl);
        return;
      }
      previewUrlRef.current = gradeResult.previewDataUrl ?? null;
      setResult(gradeResult);
      if (gradeResult.timing) setTiming(gradeResult.timing);
      const errors = gradeResult.sheets.filter((sheet) => sheet.error).length;
      setStatus(
        `Done · ${gradeResult.sheetCount} sheet(s)` +
          (errors ? ` · ${errors} error(s)` : '') +
          (gradeResult.timing
            ? ` · ${(gradeResult.timing.total_ms / 1000).toFixed(2)}s`
            : ''),
      );
    } catch (error) {
      if (!aliveRef.current) return;
      setStatus(`Error: ${errorMessage(error)}`);
    } finally {
      if (aliveRef.current) setBusy(false);
    }
  }, [
    applyProgress,
    canRun,
    engine,
    selectedSample,
    uploaded,
    useEntry,
    includePreview,
  ]);

  const openFolder = async () => {
    const picker = (
      window as Window & {
        showDirectoryPicker?: () => Promise<FileSystemDirectoryHandle>;
      }
    ).showDirectoryPicker;
    if (!picker) {
      setStatus('Folder picker is not available in this browser.');
      return;
    }
    try {
      const handle = await picker.call(window);
      const files = await readDirectoryRecursive(handle);
      setUploaded(files);
      setStatus(`Loaded ${files.length} local file(s). Ready to grade.`);
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        setStatus('Folder picker cancelled.');
        return;
      }
      setStatus(`Folder error: ${errorMessage(error)}`);
    }
  };

  return (
    <div className="grade-view">
      <header className="grade-header">
        <div>
          <h1>Grade sheets</h1>
          <p className="grade-lede">
            Production grading UI. Default engine talks to the server API;
            Pyodide runs the real Python pipeline in your browser
            (offline-friendly).
          </p>
        </div>
      </header>

      <section className="grade-panel">
        <label className="grade-field">
          <span>Engine</span>
          <select
            value={engineId}
            disabled={busy}
            onChange={(event) => {
              const nextId = event.target.value as GradeEngineId;
              setEngineId(nextId);
              setStatus(
                engines.get(nextId)?.describe() ??
                  'Unknown engine selected.',
              );
            }}
          >
            {[...engines.values()].map((entry) => (
              <option key={entry.id} value={entry.id}>
                {entry.label}
              </option>
            ))}
          </select>
        </label>
        <p className="grade-hint">{engine.describe()}</p>

        <label className="grade-field">
          <span>Bundled sample</span>
          <select
            value={sampleKey}
            disabled={busy || Boolean(uploaded)}
            onChange={(event) => setSampleKey(event.target.value)}
          >
            {samples.map((sample) => (
              <option key={sample.sampleDir} value={sample.sampleDir}>
                {sample.name} ({sample.images.length})
              </option>
            ))}
          </select>
        </label>

        <div className="grade-actions">
          <button
            type="button"
            disabled={busy || !canRun}
            onClick={() => void runGrade()}
          >
            {busy ? 'Grading…' : 'Run grade'}
          </button>
          <button
            type="button"
            className="ghost"
            disabled={busy}
            onClick={() => void openFolder()}
          >
            Open local folder…
          </button>
          {uploaded && (
            <button
              type="button"
              className="ghost"
              disabled={busy}
              onClick={() => {
                setUploaded(null);
                setStatus('Cleared local folder; using bundled sample.');
              }}
            >
              Clear folder
            </button>
          )}
          <button
            type="button"
            className="ghost"
            disabled={!result?.csv}
            onClick={() =>
              downloadText(
                `${result?.engine ?? 'grade'}-results.csv`,
                result?.csv ?? '',
                'text/csv;charset=utf-8',
              )
            }
          >
            Download CSV
          </button>
        </div>

        <div className="grade-options">
          <label className="check">
            <input
              type="checkbox"
              checked={useEntry}
              disabled={busy || engineId === 'api'}
              onChange={(event) => setUseEntry(event.target.checked)}
            />
            Full entry routing (Pyodide)
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={includePreview}
              disabled={busy}
              onChange={(event) => setIncludePreview(event.target.checked)}
            />
            Checked-image preview (first sheet)
          </label>
        </div>

        <p className="grade-status" role="status">
          {uploaded
            ? `Source: ${uploaded.length} local file(s). `
            : selectedSample
              ? `Source: ${selectedSample.sampleDir}. `
              : ''}
          {status}
        </p>
      </section>

      <div className="grade-results">
        <section className="grade-panel">
          <h2>Step timings</h2>
          <table className="grade-timing">
            <thead>
              <tr>
                <th scope="col">Step</th>
                <th scope="col">Seconds</th>
              </tr>
            </thead>
            <tbody>
              {timing?.steps?.length ? (
                <>
                  {timing.steps.map((step, index) => (
                    <tr key={`${index}-${step.name}`}>
                      <td>{step.name}</td>
                      <td>{(step.ms / 1000).toFixed(2)}</td>
                    </tr>
                  ))}
                  <tr className="is-total">
                    <td>total ({timing.label})</td>
                    <td>{(timing.total_ms / 1000).toFixed(2)}</td>
                  </tr>
                </>
              ) : (
                <tr>
                  <td colSpan={2} className="empty">
                    Timings appear after each run.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </section>

        <section className="grade-panel">
          <h2>Results CSV</h2>
          <pre className="grade-csv">{result?.csv || '(empty)'}</pre>
        </section>

        <section className="grade-panel">
          <h2>Checked sheet</h2>
          {result?.previewDataUrl ? (
            <img
              className="grade-preview"
              src={result.previewDataUrl}
              alt="Checked sheet preview"
            />
          ) : (
            <p className="grade-hint">No preview for this run.</p>
          )}
        </section>
      </div>
    </div>
  );
}
