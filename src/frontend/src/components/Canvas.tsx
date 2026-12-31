/**
 * Excalidraw view: grouped field blocks; drag moves block origin via parent patch.
 */

import { useEffect, useRef, useState } from 'react';
import { Excalidraw, exportToSvg } from '@excalidraw/excalidraw';
import type { ExcalidrawImperativeAPI } from '@excalidraw/excalidraw/types';
import '@excalidraw/excalidraw/index.css';
import type { TemplateLayout } from '../types/layout';
import {
  isFrameTranslationOnly,
  layoutToExcalidrawElements,
  planLayoutElements,
  preparePrintableElements,
} from '../layout/scanBoxes';

interface CanvasProps {
  layout: TemplateLayout | null;
  previewUrl: string | null;
  onBlockMoved: (blockName: string, dx: number, dy: number) => void;
  onBlockSelected: (blockName: string | null) => void;
}

type ElementLike = {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  angle?: number;
  locked?: boolean;
  groupIds?: readonly string[];
  customData?: { blockName?: string | null; role?: string };
};

type FrameGeometry = { x: number; y: number; width: number; height: number };

function frameGeometriesFromLayout(
  layout: TemplateLayout,
): Map<string, FrameGeometry> {
  const map = new Map<string, FrameGeometry>();
  for (const spec of planLayoutElements(layout)) {
    if (spec.role === 'frame' && spec.blockName) {
      map.set(spec.blockName, {
        x: spec.x,
        y: spec.y,
        width: spec.width,
        height: spec.height,
      });
    }
  }
  return map;
}

export const Canvas: React.FC<CanvasProps> = ({
  layout,
  previewUrl,
  onBlockMoved,
  onBlockSelected,
}) => {
  const [excalidrawAPI, setExcalidrawAPI] =
    useState<ExcalidrawImperativeAPI | null>(null);
  const [renderError, setRenderError] = useState<string | null>(null);
  const applyingLayout = useRef(false);
  const pointerActive = useRef(false);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const layoutFrames = useRef<Map<string, FrameGeometry>>(new Map());

  useEffect(() => {
    if (!layout || !excalidrawAPI) return;
    try {
      applyingLayout.current = true;
      layoutFrames.current = frameGeometriesFromLayout(layout);
      const elements = layoutToExcalidrawElements(layout);
      excalidrawAPI.updateScene({ elements });
      requestAnimationFrame(() => {
        try {
          excalidrawAPI.scrollToContent(elements, { fitToContent: true });
        } catch {
          // ignore zoom failures
        }
        applyingLayout.current = false;
      });
      setRenderError(null);
    } catch (error) {
      applyingLayout.current = false;
      setRenderError(String(error));
    }
  }, [layout, excalidrawAPI]);

  const handleChange = (elements: readonly ElementLike[]) => {
    if (applyingLayout.current || !layout || !excalidrawAPI)
      return;

    const frames = elements.filter(
      (el) => el.customData?.role === 'frame' && el.customData.blockName,
    );
    for (const frame of frames) {
      const blockName = frame.customData?.blockName as string;
      const baseline = layoutFrames.current.get(blockName);
      if (!baseline) continue;
      if (!isFrameTranslationOnly(frame, baseline)) {
        if (debounceRef.current) clearTimeout(debounceRef.current);
        applyingLayout.current = true;
        excalidrawAPI.updateScene({
          elements: layoutToExcalidrawElements(layout),
        });
        requestAnimationFrame(() => {
          applyingLayout.current = false;
        });
        return;
      }
    }
    if (!pointerActive.current) return;
    for (const frame of frames) {
      const blockName = frame.customData?.blockName as string;
      const baseline = layoutFrames.current.get(blockName);
      if (!baseline) continue;
      const dx = Math.round(frame.x - baseline.x);
      const dy = Math.round(frame.y - baseline.y);
      if (dx === 0 && dy === 0) continue;
      if (debounceRef.current) clearTimeout(debounceRef.current);
      debounceRef.current = setTimeout(() => {
        onBlockMoved(blockName, dx, dy);
      }, 120);
      break;
    }
  };

  const handlePrint = async () => {
    if (!layout || !excalidrawAPI) return;
    const printWindow = window.open('', '_blank');
    if (!printWindow) {
      setRenderError('Allow pop-ups to open the printable layout.');
      return;
    }
    try {
      const printable = preparePrintableElements(
        excalidrawAPI.getSceneElements(),
      );
      const svg = await exportToSvg({
        elements: printable,
        appState: {
          exportBackground: false,
          viewBackgroundColor: '#ffffff',
        },
        files: excalidrawAPI.getFiles(),
        exportPadding: 0,
      });
      const [pageWidth, pageHeight] = layout.template_dimensions;
      svg.setAttribute('viewBox', `0 0 ${pageWidth} ${pageHeight}`);
      svg.setAttribute('width', '100%');
      svg.setAttribute('height', '100%');
      svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');

      const style = printWindow.document.createElement('style');
      style.textContent = `
        @page { margin: 0; size: auto; }
        html, body { height: 100%; margin: 0; overflow: hidden; width: 100%; }
        svg { display: block; height: 100vh; width: 100vw; }
      `;
      printWindow.document.head.append(style);
      printWindow.document.title = 'OMR layout';
      printWindow.document.body.replaceChildren(
        printWindow.document.importNode(svg, true),
      );
      await printWindow.document.fonts.ready;
      printWindow.focus();
      printWindow.print();
      setRenderError(null);
    } catch (error) {
      printWindow.close();
      setRenderError(`Print export failed: ${error}`);
    }
  };

  return (
    <div style={styles.wrap}>
      {renderError && (
        <div style={styles.error}>Canvas render error: {renderError}</div>
      )}
      <div style={styles.row}>
        <div style={styles.canvasPane}>
          <Excalidraw
            excalidrawAPI={setExcalidrawAPI}
            theme="light"
            onChange={(elements, appState) => {
              const list = elements as unknown as ElementLike[];
              handleChange(list);
              const selectedIds = Object.keys(
                appState.selectedElementIds ?? {},
              ).filter((id) => appState.selectedElementIds[id]);
              if (!selectedIds.length) {
                onBlockSelected(null);
                return;
              }
              const selected = list.find((el) => selectedIds.includes(el.id));
              onBlockSelected(selected?.customData?.blockName ?? null);
            }}
            onPointerUpdate={(payload) => {
              pointerActive.current = payload.button === 'down';
            }}
            renderTopRightUI={() => (
              <button
                type="button"
                style={styles.printButton}
                onClick={() => void handlePrint()}
              >
                Print layout
              </button>
            )}
          />
        </div>
        {previewUrl && (
          <div style={styles.previewPane}>
            <div style={styles.previewTitle}>Pipeline preview</div>
            <img
              src={previewUrl}
              alt="Template preview"
              style={styles.previewImage}
            />
          </div>
        )}
      </div>
    </div>
  );
};

const styles: Record<string, React.CSSProperties> = {
  wrap: {
    height: 'calc(100vh - 100px)',
    width: '100%',
    display: 'flex',
    flexDirection: 'column',
    flex: 1,
    minHeight: 0,
  },
  error: { padding: 8, background: '#ffe6e6', color: '#660000' },
  row: { display: 'flex', flex: 1, minHeight: 0 },
  canvasPane: { flex: 1, minWidth: 0 },
  previewPane: {
    width: 360,
    borderLeft: '1px solid #ddd',
    padding: 8,
    overflow: 'auto',
    background: '#fafafa',
  },
  previewTitle: { fontWeight: 600, marginBottom: 8 },
  previewImage: { maxWidth: '100%', height: 'auto' },
  printButton: {
    padding: '8px 12px',
    backgroundColor: '#0066cc',
    color: 'white',
    border: 'none',
    borderRadius: 4,
    cursor: 'pointer',
  },
};
