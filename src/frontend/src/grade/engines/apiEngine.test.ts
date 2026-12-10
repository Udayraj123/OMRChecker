import { afterEach, describe, expect, it, vi } from 'vitest';
import { createApiEngine } from './apiEngine';

describe('createApiEngine', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('fails prepare when /health is down', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('nope', { status: 503 })),
    );
    const engine = createApiEngine();
    await expect(engine.prepare()).rejects.toThrow(/health/i);
  });

  it('grades a one-image sample through /process-sheet', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/health')) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (url.endsWith('/template.json')) {
        return new Response(JSON.stringify({ pageDimensions: [100, 100] }), {
          status: 200,
        });
      }
      if (url.endsWith('/config.json') || url.endsWith('/evaluation.json')) {
        return new Response(null, { status: 404 });
      }
      if (url.endsWith('/omr_marker.jpg')) {
        return new Response(null, { status: 404 });
      }
      if (url.includes('/samples/') && url.endsWith('.jpg')) {
        return new Response(new Uint8Array([1, 2, 3]), {
          status: 200,
          headers: { 'Content-Type': 'image/jpeg' },
        });
      }
      if (url.endsWith('/process-sheet')) {
        return new Response(
          JSON.stringify({
            file_id: 'sheet1.jpg',
            response: { q1: 'A' },
            raw_response: { q1: 'A' },
            score: null,
            is_multi_marked: false,
            is_identifier_multi_marked: false,
            error_code: null,
            evaluation_meta: null,
            diagnosis: null,
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      return new Response('missing', { status: 404 });
    });
    vi.stubGlobal('fetch', fetchMock);

    const engine = createApiEngine();
    await engine.prepare();
    const result = await engine.run({
      sample: {
        name: 'demo',
        sampleDir: '1-mobile-camera',
        images: ['MobileCamera/sheet1.jpg'],
      },
      includeCheckedPreview: false,
    });

    expect(result.engine).toBe('api');
    expect(result.sheetCount).toBe(1);
    expect(result.csv).toContain('sheet1.jpg');
    expect(result.csv).toContain('q1');
    expect(result.sheets[0]?.file_id).toBe('sheet1.jpg');
  });

  it('grades a local folder upload without treating JSON as images', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/health')) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (url.endsWith('/process-sheet')) {
        return new Response(
          JSON.stringify({
            file_id: 'sheet.jpg',
            response: { q1: 'B' },
            raw_response: { q1: 'B' },
            score: 1,
            is_multi_marked: false,
            is_identifier_multi_marked: false,
            error_code: null,
            evaluation_meta: null,
            diagnosis: null,
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      return new Response('missing', { status: 404 });
    });
    vi.stubGlobal('fetch', fetchMock);

    const engine = createApiEngine();
    await engine.prepare();
    const result = await engine.run({
      uploadedFiles: [
        {
          relativePath: 'template.json',
          file: new File(
            [JSON.stringify({ pageDimensions: [100, 100] })],
            'template.json',
            { type: 'application/json' },
          ),
        },
        {
          relativePath: 'notes.txt',
          file: new File(['ignore'], 'notes.txt', { type: 'text/plain' }),
        },
        {
          relativePath: 'inputs/sheet.jpg',
          file: new File([new Uint8Array([1, 2, 3])], 'sheet.jpg', {
            type: 'image/jpeg',
          }),
        },
      ],
      includeCheckedPreview: false,
    });

    expect(result.sheetCount).toBe(1);
    expect(result.csv).toContain('q1');
    expect(fetchMock).toHaveBeenCalledWith(
      '/process-sheet',
      expect.objectContaining({ method: 'POST' }),
    );
  });
});
