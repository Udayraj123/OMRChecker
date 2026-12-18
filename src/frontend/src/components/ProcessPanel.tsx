import { useState } from 'react';
import type { ProcessSheetResult } from '../services/templateApi';
import { orderResponseEntries } from '../layout/responseColumns';
import {
  saveProcessOutputs,
  type OutputDirectory,
} from '../services/saveProcessOutputs';

interface ProcessPanelProps {
  canProcess: boolean;
  isProcessing: boolean;
  result: ProcessSheetResult | null;
  markedImageUrl?: string | null;
  markedImage?: Blob | null;
  canSaveToFolder?: boolean;
  responseColumnOrder: readonly string[];
  errorMessage: string | null;
  onProcess: () => void;
}

type DirectoryPicker = (options: {
  mode: 'readwrite';
}) => Promise<OutputDirectory>;

const MAX_VISIBLE_FIELDS = 20;

function formatResponseValue(value: unknown): string {
  if (typeof value === 'string') return value;
  return JSON.stringify(value) ?? String(value);
}

function downloadResult(result: ProcessSheetResult): void {
  const blob = new Blob([JSON.stringify(result, null, 2)], {
    type: 'application/json',
  });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `${result.file_id || 'sheet'}-result.json`;
  anchor.click();
  URL.revokeObjectURL(url);
}

function directoryPicker(): DirectoryPicker | null {
  if (typeof window === 'undefined') return null;
  const picker = (
    window as Window & { showDirectoryPicker?: DirectoryPicker }
  ).showDirectoryPicker;
  return picker ? picker.bind(window) : null;
}

export function ProcessPanel({
  canProcess,
  isProcessing,
  result,
  markedImageUrl = null,
  markedImage = null,
  canSaveToFolder = directoryPicker() !== null,
  responseColumnOrder,
  errorMessage,
  onProcess,
}: ProcessPanelProps) {
  const [saveError, setSaveError] = useState<string | null>(null);
  const responseFields = result
    ? orderResponseEntries(result.response, responseColumnOrder)
    : [];
  const visibleFields = responseFields.slice(0, MAX_VISIBLE_FIELDS);
  const diagnosis = result?.diagnosis;
  const markedName = `${result?.file_id || 'sheet'}-marked.png`;

  const saveToFolder = async () => {
    if (!result) return;
    const picker = directoryPicker();
    if (!picker) return;
    try {
      const directory = await picker({ mode: 'readwrite' });
      await saveProcessOutputs(directory, result, markedImage);
      setSaveError(null);
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return;
      const message = error instanceof Error ? error.message : String(error);
      setSaveError(message);
    }
  };

  return (
    <aside className="process-panel">
      <div className="process-panel-header">
        <h2>Process sheet</h2>
        <button
          type="button"
          className="process-button"
          disabled={!canProcess || isProcessing}
          onClick={onProcess}
        >
          {isProcessing ? 'Processing…' : 'Process'}
        </button>
      </div>

      {!canProcess && (
        <p className="process-hint">Load a template and choose a sheet image.</p>
      )}

      {errorMessage && (
        <div className="process-error" role="alert">
          <strong>Request failed</strong>
          <p>{errorMessage}</p>
        </div>
      )}

      {result && (
        <div className="process-result">
          {markedImageUrl && (
            <img
              className="process-marked-image"
              src={markedImageUrl}
              alt="Checked sheet"
            />
          )}

          {result.score !== null && (
            <div className="process-score">
              <span>Score</span>
              <strong>{result.score}</strong>
            </div>
          )}

          {diagnosis ? (
            <div className="process-diagnosis" role="alert">
              <strong>{diagnosis.code}</strong>
              <span className="process-stage">{diagnosis.stage}</span>
              <p>{diagnosis.message}</p>
              {diagnosis.suggested_actions.length > 0 && (
                <>
                  <h3>Try next</h3>
                  <ul>
                    {diagnosis.suggested_actions.map((action) => (
                      <li key={action}>{action}</li>
                    ))}
                  </ul>
                </>
              )}
            </div>
          ) : (
            result.error_code !== null && (
              <div className="process-error" role="alert">
                <strong>Error code {result.error_code}</strong>
                <p>The server could not process this sheet.</p>
              </div>
            )
          )}

          {responseFields.length > 0 && (
            <div className="process-responses">
              <h3>Responses ({responseFields.length} fields)</h3>
              <dl>
                {visibleFields.map(([label, value]) => (
                  <div key={label}>
                    <dt>{label}</dt>
                    <dd>{formatResponseValue(value)}</dd>
                  </div>
                ))}
              </dl>
              {responseFields.length > MAX_VISIBLE_FIELDS && (
                <p className="process-hint">
                  Showing {MAX_VISIBLE_FIELDS} of {responseFields.length} fields.
                </p>
              )}
            </div>
          )}

          <button
            type="button"
            className="download-result-button"
            onClick={() => downloadResult(result)}
          >
            Download JSON result
          </button>
          {markedImageUrl && (
            <a
              className="download-result-button"
              href={markedImageUrl}
              download={markedName}
            >
              Download marked image
            </a>
          )}
          {canSaveToFolder && (
            <button
              type="button"
              className="download-result-button"
              onClick={() => void saveToFolder()}
            >
              Save to folder
            </button>
          )}
          {saveError && (
            <p className="process-error" role="alert">
              {saveError}
            </p>
          )}
        </div>
      )}
    </aside>
  );
}
