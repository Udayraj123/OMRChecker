import { afterEach, describe, expect, it, vi } from 'vitest';
import { templateApi } from './templateApi';

describe('templateApi', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('posts the sheet and template using the server multipart field names', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          file_id: 'sheet.jpg',
          response: { q1: 'A' },
          raw_response: { q1: 'A' },
          score: 1,
          is_multi_marked: false,
          is_identifier_multi_marked: false,
          error_code: null,
          evaluation_meta: null,
          diagnosis: null,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      ),
    );
    vi.stubGlobal('fetch', fetchMock);
    const image = new File(['sheet'], 'sheet.jpg', { type: 'image/jpeg' });

    const processed = await templateApi.processSheet(image, {
      templateDimensions: [100, 100],
    });

    expect(processed.result.response).toEqual({ q1: 'A' });
    expect(processed.markedImage).toBeNull();
    expect(fetchMock).toHaveBeenCalledOnce();
    const [url, request] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/process-sheet');
    expect(request.method).toBe('POST');
    expect(request.body).toBeInstanceOf(FormData);
    const form = request.body as FormData;
    expect(form.has('include_marked_image')).toBe(false);
    expect((form.get('image') as File).name).toBe('sheet.jpg');
    expect((form.get('template_json') as File).name).toBe('template.json');
  });

  it('reads the checked sheet from a multipart process response', async () => {
    const boundary = 'omrboundary';
    const result = {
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
    const png = new Uint8Array([137, 80, 78, 71, 13, 10, 1, 2]);
    const encoder = new TextEncoder();
    const chunks = [
      encoder.encode(
        `--${boundary}\r\nContent-Disposition: form-data; name="result"\r\nContent-Type: application/json\r\n\r\n`,
      ),
      encoder.encode(JSON.stringify(result)),
      encoder.encode('\r\n'),
      encoder.encode(
        `--${boundary}\r\nContent-Disposition: form-data; name="marked"; filename="marked.png"\r\nContent-Type: image/png\r\n\r\n`,
      ),
      png,
      encoder.encode(`\r\n--${boundary}--\r\n`),
    ];
    const length = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    const body = new Uint8Array(length);
    let offset = 0;
    for (const chunk of chunks) {
      body.set(chunk, offset);
      offset += chunk.length;
    }
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(body, {
        status: 200,
        headers: { 'Content-Type': `multipart/form-data; boundary=${boundary}` },
      }),
    );
    vi.stubGlobal('fetch', fetchMock);
    const image = new File(['sheet'], 'sheet.jpg', { type: 'image/jpeg' });

    const processed = await templateApi.processSheet(
      image,
      { templateDimensions: [100, 100] },
      null,
      null,
      [],
      { includeMarkedImage: true },
    );

    expect(processed.result.response).toEqual({ q1: 'A' });
    expect(new Uint8Array(await processed.markedImage!.arrayBuffer())).toEqual(
      png,
    );
    const form = fetchMock.mock.calls[0][1].body as FormData;
    expect(form.get('include_marked_image')).toBe('true');
  });

  it('surfaces the message from a structured API error', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail: {
              message: 'Sheet processing timed out',
              diagnosis: {
                stage: 'processing',
                code: 'PROCESSING_TIMEOUT',
                message: 'Sheet processing timed out',
                suggested_actions: [],
                details: {},
              },
            },
          }),
          { status: 504, headers: { 'Content-Type': 'application/json' } },
        ),
      ),
    );
    const image = new File(['sheet'], 'sheet.jpg', { type: 'image/jpeg' });

    await expect(
      templateApi.processSheet(image, { templateDimensions: [100, 100] }),
    ).rejects.toEqual(new Error('Sheet processing timed out'));
  });

  it('returns preview client and server timing metrics', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(new Blob(['png']), {
          status: 200,
          headers: {
            'Content-Type': 'image/png',
            'Server-Timing': 'preview;dur=900.0, encode;dur=20.0',
          },
        }),
      ),
    );
    const image = new File(['sheet'], 'sheet.jpg', { type: 'image/jpeg' });

    const result = await templateApi.fetchPreviewPng(image, {
      templateDimensions: [100, 100],
    });

    expect(result.blob).toBeInstanceOf(Blob);
    expect(result.serverTiming).toBe(
      'preview;dur=900.0, encode;dur=20.0',
    );
    expect(result.totalMs).toBeGreaterThanOrEqual(0);
  });

  it('loads editor choices from production registries', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            field_detection_types: ['BUBBLES_THRESHOLD', 'OCR', 'BARCODE_QR'],
            bubble_field_types: {
              QTYPE_MCQ4: {
                bubbleValues: ['A', 'B', 'C', 'D'],
                direction: 'horizontal',
              },
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
      ),
    );

    const options = await templateApi.fetchEditorOptions();

    expect(options.field_detection_types).toContain('OCR');
    expect(options.bubble_field_types.QTYPE_MCQ4.bubbleValues).toHaveLength(4);
  });
});
