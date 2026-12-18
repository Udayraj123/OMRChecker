import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { ProcessPanel } from './ProcessPanel';
import type { ProcessSheetResult } from '../services/templateApi';

describe('ProcessPanel', () => {
  it('renders diagnosis details and suggested actions', () => {
    const result: ProcessSheetResult = {
      file_id: 'sheet.jpg',
      response: {},
      raw_response: {},
      score: null,
      is_multi_marked: false,
      is_identifier_multi_marked: false,
      error_code: 1,
      evaluation_meta: null,
      diagnosis: {
        stage: 'preprocess',
        code: 'PAGE_NOT_FOUND',
        message: 'Could not find the page boundary.',
        suggested_actions: [
          'Retake the photo in even lighting.',
          'Keep all page edges visible.',
        ],
        details: {},
      },
    };

    const markup = renderToStaticMarkup(
      <ProcessPanel
        canProcess
        isProcessing={false}
        result={result}
        responseColumnOrder={[]}
        errorMessage={null}
        onProcess={() => undefined}
      />,
    );

    expect(markup).toContain('PAGE_NOT_FOUND');
    expect(markup).toContain('Could not find the page boundary.');
    expect(markup).toContain('Retake the photo in even lighting.');
    expect(markup).toContain('Keep all page edges visible.');
  });

  it('falls back to the error code and message without a diagnosis', () => {
    const result: ProcessSheetResult = {
      file_id: 'sheet.jpg',
      response: {},
      raw_response: {},
      score: null,
      is_multi_marked: false,
      is_identifier_multi_marked: false,
      error_code: 1,
      evaluation_meta: null,
      diagnosis: null,
    };

    const markup = renderToStaticMarkup(
      <ProcessPanel
        canProcess
        isProcessing={false}
        result={result}
        responseColumnOrder={[]}
        errorMessage={null}
        onProcess={() => undefined}
      />,
    );

    expect(markup).toContain('Error code 1');
    expect(markup).toContain('The server could not process this sheet.');
  });

  it('shows the checked sheet beside the result when an image is present', () => {
    const result: ProcessSheetResult = {
      file_id: 'sheet.jpg',
      response: { q1: 'A' },
      raw_response: { q1: 'A' },
      score: 1,
      is_multi_marked: false,
      is_identifier_multi_marked: false,
      error_code: null,
      evaluation_meta: null,
      diagnosis: null,
    };

    const withImage = renderToStaticMarkup(
      <ProcessPanel
        canProcess
        isProcessing={false}
        result={result}
        markedImageUrl="blob:checked"
        canSaveToFolder
        responseColumnOrder={[]}
        errorMessage={null}
        onProcess={() => undefined}
      />,
    );
    const withoutImage = renderToStaticMarkup(
      <ProcessPanel
        canProcess
        isProcessing={false}
        result={result}
        responseColumnOrder={[]}
        errorMessage={null}
        onProcess={() => undefined}
      />,
    );

    expect(withImage).toContain('alt="Checked sheet"');
    expect(withImage).toContain('src="blob:checked"');
    expect(withImage).toContain('Download marked image');
    expect(withImage).toContain('Save to folder');
    expect(withoutImage).not.toContain('Checked sheet');
    expect(withoutImage).not.toContain('Save to folder');
  });
});
