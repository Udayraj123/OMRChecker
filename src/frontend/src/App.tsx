/**
 * Production app: template editor + Grade (API / Pyodide engines).
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Canvas } from './components/Canvas';
import { Toolbar } from './components/Toolbar';
import { BlockPanel } from './components/BlockPanel';
import { ProcessPanel } from './components/ProcessPanel';
import { GradeView } from './grade/GradeView';
import type { TemplateLayout } from './types/layout';
import {
  templateApi,
  type EditorOptions,
  type PreviewPngResult,
  type ProcessSheetResult,
} from './services/templateApi';
import {
  applyBlockOriginDelta,
  applyFieldBlockDraft,
  type FieldBlockDraft,
} from './layout/patchTemplate';
import { readResponseColumnOrder } from './layout/responseColumns';
import './App.css';

type AppMode = 'editor' | 'grade';

function readBlockOrigin(
  template: Record<string, unknown>,
  blockName: string,
): [number, number] | null {
  const blocks = template.fieldBlocks as
    | Record<string, { origin?: number[] }>
    | undefined;
  const origin = blocks?.[blockName]?.origin;
  if (
    Array.isArray(origin) &&
    origin.length === 2 &&
    typeof origin[0] === 'number' &&
    typeof origin[1] === 'number'
  ) {
    return [origin[0], origin[1]];
  }
  return null;
}

function readRawBlock(
  template: Record<string, unknown>,
  blockName: string,
): Record<string, unknown> | null {
  const blocks = template.fieldBlocks;
  if (!blocks || typeof blocks !== 'object' || Array.isArray(blocks)) {
    return null;
  }
  return (
    (blocks as Record<string, Record<string, unknown>>)[blockName] ?? null
  );
}

function App() {
  const [mode, setMode] = useState<AppMode>('editor');
  const [templateJson, setTemplateJson] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [layout, setLayout] = useState<TemplateLayout | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [sheetFile, setSheetFile] = useState<File | null>(null);
  const [processResult, setProcessResult] =
    useState<ProcessSheetResult | null>(null);
  const [processError, setProcessError] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [markedImage, setMarkedImage] = useState<Blob | null>(null);
  const [markedImageUrl, setMarkedImageUrl] = useState<string | null>(null);
  const markedImageUrlRef = useRef<string | null>(null);
  const [selectedBlockName, setSelectedBlockName] = useState<string | null>(
    null,
  );
  const [editorOptions, setEditorOptions] = useState<EditorOptions | null>(null);
  const applyRequestId = useRef(0);
  const replaceMarkedImage = useCallback((blob: Blob | null) => {
    if (markedImageUrlRef.current) URL.revokeObjectURL(markedImageUrlRef.current);
    const nextUrl = blob ? URL.createObjectURL(blob) : null;
    markedImageUrlRef.current = nextUrl;
    setMarkedImage(blob);
    setMarkedImageUrl(nextUrl);
  }, []);

  useEffect(
    () => () => {
      if (markedImageUrlRef.current) URL.revokeObjectURL(markedImageUrlRef.current);
    },
    [],
  );
  const [status, setStatus] = useState<{
    message: string;
    ok: boolean;
  } | null>(null);

  useEffect(() => {
    void templateApi
      .fetchEditorOptions()
      .then(setEditorOptions)
      .catch((error: unknown) => {
        setStatus({ message: `Editor options failed: ${error}`, ok: false });
      });
  }, []);

  const fetchPreview = useCallback(
    async (
      template: Record<string, unknown>,
      image: File | null,
    ): Promise<PreviewPngResult | null> => {
      if (!image) return null;
      try {
        return await templateApi.fetchPreviewPng(image, template);
      } catch {
        // preview is best-effort after patches
        return null;
      }
    },
    [],
  );

  const applyTemplate = useCallback(
    async (
      nextTemplate: Record<string, unknown>,
      okMessage: string,
      interactionDelayMs = 0,
    ) => {
      const requestId = ++applyRequestId.current;
      const startedAt = performance.now();
      setStatus({ message: `${okMessage}; validating and previewing…`, ok: true });
      try {
        const layoutStartedAt = performance.now();
        const [layoutResult, previewResult] = await Promise.allSettled([
          templateApi.fetchLayout(nextTemplate).then((nextLayout) => ({
            nextLayout,
            elapsedMs: performance.now() - layoutStartedAt,
          })),
          fetchPreview(nextTemplate, sheetFile),
        ]);
        if (requestId !== applyRequestId.current) return;
        if (layoutResult.status === 'rejected') throw layoutResult.reason;

        setTemplateJson(nextTemplate);
        setLayout(layoutResult.value.nextLayout);
        setProcessResult(null);
        setProcessError(null);
        replaceMarkedImage(null);
        const preview =
          previewResult.status === 'fulfilled' ? previewResult.value : null;
        if (preview) setPreviewUrl(URL.createObjectURL(preview.blob));
        const timing = [
          interactionDelayMs > 0
            ? `debounce ${Math.round(interactionDelayMs)} ms`
            : null,
          `layout ${Math.round(layoutResult.value.elapsedMs)} ms`,
          preview
            ? `preview round-trip ${Math.round(preview.totalMs)} ms`
            : 'preview unavailable',
          preview?.serverTiming ?? null,
          `total ${Math.round(performance.now() - startedAt + interactionDelayMs)} ms`,
        ]
          .filter(Boolean)
          .join('; ');
        setStatus({ message: `${okMessage}\nTiming: ${timing}`, ok: true });
      } catch (error) {
        if (requestId !== applyRequestId.current) return;
        setStatus({ message: `Patch rejected: ${error}`, ok: false });
      }
    },
    [sheetFile, fetchPreview, replaceMarkedImage],
  );

  const handleBlockMoved = useCallback(
    (blockName: string, dx: number, dy: number) => {
      if (!templateJson || (dx === 0 && dy === 0)) return;
      const next = applyBlockOriginDelta(templateJson, blockName, dx, dy);
      void applyTemplate(
        next,
        `Moved ${blockName} by (${dx}, ${dy}); layout re-expanded in Python`,
        120,
      );
    },
    [templateJson, applyTemplate],
  );

  const handleApplyDraft = useCallback(
    (draft: FieldBlockDraft) => {
      if (!templateJson || !selectedBlockName) return;
      const next = applyFieldBlockDraft(
        templateJson,
        selectedBlockName,
        draft,
      );
      void applyTemplate(
        next,
        `Updated ${selectedBlockName}; layout re-expanded in Python`,
      );
    },
    [templateJson, selectedBlockName, applyTemplate],
  );

  const handleProcessSheet = useCallback(async () => {
    if (!templateJson || !sheetFile) return;
    setIsProcessing(true);
    setProcessResult(null);
    setProcessError(null);
    replaceMarkedImage(null);
    try {
      const processed = await templateApi.processSheet(
        sheetFile,
        templateJson,
        null,
        null,
        [],
        { includeMarkedImage: true },
      );
      const result = processed.result;
      replaceMarkedImage(processed.markedImage);
      setProcessResult(result);
      const failed = result.diagnosis !== null || result.error_code !== null;
      const message = failed
        ? (result.diagnosis?.message ??
          `Sheet processing failed with error code ${result.error_code}`)
        : `Processed ${Object.keys(result.response).length} response field(s)`;
      setStatus({ message, ok: !failed });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setProcessError(message);
      setStatus({ message: `Process failed: ${message}`, ok: false });
    } finally {
      setIsProcessing(false);
    }
  }, [sheetFile, templateJson, replaceMarkedImage]);

  const selectedBlock = useMemo(() => {
    if (!layout || !selectedBlockName) return null;
    return (
      layout.field_blocks.find((b) => b.name === selectedBlockName) ?? null
    );
  }, [layout, selectedBlockName]);

  const selectedOrigin =
    templateJson && selectedBlockName
      ? readBlockOrigin(templateJson, selectedBlockName)
      : null;
  const selectedRawBlock =
    templateJson && selectedBlockName
      ? readRawBlock(templateJson, selectedBlockName)
      : null;
  const bubbleFieldTypes = useMemo(() => {
    const builtins = Object.keys(editorOptions?.bubble_field_types ?? {});
    const custom = templateJson?.customBubbleFieldTypes;
    const customNames =
      custom && typeof custom === 'object' && !Array.isArray(custom)
        ? Object.keys(custom)
        : [];
    return [...builtins, ...customNames];
  }, [editorOptions, templateJson]);
  const responseColumnOrder = useMemo(
    () => readResponseColumnOrder(templateJson),
    [templateJson],
  );

  return (
    <div className="app">
      <div className="app-mode-bar" role="tablist" aria-label="App mode">
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'editor'}
          className={mode === 'editor' ? 'is-active' : undefined}
          onClick={() => setMode('editor')}
        >
          Template editor
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'grade'}
          className={mode === 'grade' ? 'is-active' : undefined}
          onClick={() => setMode('grade')}
        >
          Grade
        </button>
      </div>

      {mode === 'grade' ? (
        <GradeView />
      ) : (
        <>
          <Toolbar
            templateJson={templateJson}
            layout={layout}
            onTemplateLoaded={(template, nextLayout) => {
              setTemplateJson(template);
              setLayout(nextLayout);
              setProcessResult(null);
              setProcessError(null);
              replaceMarkedImage(null);
            }}
            onPreviewReady={(url) => {
              setPreviewUrl(url);
            }}
            onSheetFile={(file) => {
              setSheetFile(file);
              setProcessResult(null);
              setProcessError(null);
              replaceMarkedImage(null);
            }}
            onStatus={(message, ok) => setStatus({ message, ok })}
          />
          {status && (
            <div
              className={`validation-panel ${status.ok ? 'valid' : 'invalid'}`}
            >
              <div className="validation-title">
                {status.ok ? 'OK' : 'Error'}
              </div>
              <pre style={{ margin: 0, whiteSpace: 'pre-wrap' }}>
                {status.message}
              </pre>
            </div>
          )}
          <div style={{ display: 'flex', flex: 1, minHeight: 0 }}>
            <Canvas
              layout={layout}
              previewUrl={previewUrl}
              onBlockMoved={handleBlockMoved}
              onBlockSelected={setSelectedBlockName}
            />
            <BlockPanel
              block={selectedBlock}
              rawBlock={selectedRawBlock}
              detectionTypes={editorOptions?.field_detection_types ?? []}
              bubbleFieldTypes={bubbleFieldTypes}
              templateOrigin={selectedOrigin}
              onApplyDraft={handleApplyDraft}
            />
            <ProcessPanel
              canProcess={templateJson !== null && sheetFile !== null}
              isProcessing={isProcessing}
              result={processResult}
              markedImageUrl={markedImageUrl}
              markedImage={markedImage}
              responseColumnOrder={responseColumnOrder}
              errorMessage={processError}
              onProcess={() => void handleProcessSheet()}
            />
          </div>
        </>
      )}
    </div>
  );
}

export default App;
