/**
 * Toolbar for production template import, layout validation, preview and export.
 */

import React, { useRef } from 'react';
import type { TemplateLayout } from '../types/layout';
import { templateApi } from '../services/templateApi';

interface ToolbarProps {
  templateJson: Record<string, unknown> | null;
  layout: TemplateLayout | null;
  onTemplateLoaded: (template: Record<string, unknown>, layout: TemplateLayout) => void;
  onPreviewReady: (url: string | null) => void;
  onSheetFile?: (file: File | null) => void;
  onStatus: (message: string, ok: boolean) => void;
}

export const Toolbar: React.FC<ToolbarProps> = ({
  templateJson,
  layout,
  onTemplateLoaded,
  onPreviewReady,
  onSheetFile,
  onStatus,
}) => {
  const templateInputRef = useRef<HTMLInputElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);
  const referenceInputRef = useRef<HTMLInputElement>(null);

  const loadLayout = async (
    template: Record<string, unknown>,
    config?: Record<string, unknown> | null,
    assets: File[] = [],
  ) => {
    const nextLayout = await templateApi.fetchLayout(template, config, assets);
    onTemplateLoaded(template, nextLayout);
    onStatus(
      `Layout OK: ${nextLayout.field_blocks.length} block(s), schema keys available`,
      true,
    );
  };

  const handleLoadDemo = async () => {
    try {
      const template = await (await fetch('/demo/template.json')).json();
      await loadLayout(template);
      const imageResponse = await fetch('/demo/sheet.jpg');
      if (imageResponse.ok) {
        const blob = await imageResponse.blob();
        const image = new File([blob], 'sheet.jpg', { type: 'image/jpeg' });
        onSheetFile?.(image);
        const preview = await templateApi.fetchPreviewPng(image, template);
        onPreviewReady(URL.createObjectURL(preview.blob));
        onStatus(
          `Demo preview rendered in ${Math.round(preview.totalMs)} ms` +
            (preview.serverTiming ? ` (${preview.serverTiming})` : ''),
          true,
        );
      }
    } catch (error) {
      onStatus(`Demo failed: ${error}`, false);
    }
  };

  const handleTemplateFile = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const template = JSON.parse(await file.text());
      await loadLayout(template);
      onPreviewReady(null);
    } catch (error) {
      onStatus(`Import failed: ${error}`, false);
    }
  };

  const handlePreviewImage = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file || !templateJson) {
      onStatus('Load a template before choosing a sheet image', false);
      return;
    }
    try {
      onSheetFile?.(file);
      const preview = await templateApi.fetchPreviewPng(file, templateJson);
      onPreviewReady(URL.createObjectURL(preview.blob));
      onStatus(
        `Preview rendered in ${Math.round(preview.totalMs)} ms` +
          (preview.serverTiming ? ` (${preview.serverTiming})` : ''),
        true,
      );
    } catch (error) {
      onStatus(`Preview failed: ${error}`, false);
    }
  };

  const handleValidate = async () => {
    if (!templateJson) {
      onStatus('No template loaded', false);
      return;
    }
    try {
      await loadLayout(templateJson);
      onStatus('Template validates against the production schema and layout loader', true);
    } catch (error) {
      onStatus(`Invalid template: ${error}`, false);
    }
  };

  const handleExport = () => {
    if (!templateJson) {
      onStatus('No template to export', false);
      return;
    }
    const blob = new Blob([JSON.stringify(templateJson, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'template.json';
    anchor.click();
    URL.revokeObjectURL(url);
    onStatus('Downloaded production template.json', true);
  };

  const handleGenerate = async () => {
    const raw = window.prompt('Number of questions to generate', '20');
    if (raw == null) return;
    const questionCount = Number.parseInt(raw, 10);
    if (!Number.isFinite(questionCount) || questionCount < 1) {
      onStatus('Enter a positive question count', false);
      return;
    }
    try {
      const template = await templateApi.generateTemplate({
        questionCount,
        questionsPerColumn: 10,
        bubbleFieldType: 'QTYPE_MCQ4',
      });
      await loadLayout(template);
      onPreviewReady(null);
      onStatus(`Generated ${questionCount}-question template`, true);
    } catch (error) {
      onStatus(`Generate failed: ${error}`, false);
    }
  };

  const handleReferenceFile = async (
    event: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const meta = await templateApi.attachReference(file, file.name);
      onStatus(
        `Anchor OK: ${meta.filename} (${meta.width}x${meta.height}) → use as '${meta.relative_path}' in CropOnMarkers`,
        true,
      );
    } catch (error) {
      onStatus(`Anchor upload failed: ${error}`, false);
    }
  };

  return (
    <div style={styles.toolbar}>
      <button type="button" onClick={handleLoadDemo} style={styles.button}>
        Load demo
      </button>
      <button type="button" onClick={handleGenerate} style={styles.button}>
        Generate
      </button>
      <button
        type="button"
        onClick={() => templateInputRef.current?.click()}
        style={styles.button}
      >
        Import template
      </button>
      <input
        ref={templateInputRef}
        type="file"
        accept=".json,application/json"
        onChange={handleTemplateFile}
        style={{ display: 'none' }}
      />
      <button
        type="button"
        onClick={() => imageInputRef.current?.click()}
        style={styles.button}
        disabled={!templateJson}
      >
        Preview sheet
      </button>
      <input
        ref={imageInputRef}
        type="file"
        accept="image/*"
        onChange={handlePreviewImage}
        style={{ display: 'none' }}
      />
      <button
        type="button"
        onClick={() => referenceInputRef.current?.click()}
        style={styles.button}
      >
        Attach anchor
      </button>
      <input
        ref={referenceInputRef}
        type="file"
        accept="image/jpeg,image/png,.jpg,.jpeg,.png"
        onChange={handleReferenceFile}
        style={{ display: 'none' }}
      />
      <button type="button" onClick={handleValidate} style={styles.button} disabled={!layout}>
        Validate
      </button>
      <button type="button" onClick={handleExport} style={styles.button} disabled={!templateJson}>
        Export
      </button>
    </div>
  );
};

const styles = {
  toolbar: {
    display: 'flex',
    gap: '10px',
    padding: '10px',
    backgroundColor: '#f5f5f5',
    borderBottom: '1px solid #ddd',
    flexWrap: 'wrap',
  } as React.CSSProperties,
  button: {
    padding: '8px 16px',
    backgroundColor: '#0066cc',
    color: 'white',
    border: 'none',
    borderRadius: '4px',
    cursor: 'pointer',
    fontSize: '14px',
  } as React.CSSProperties,
};
