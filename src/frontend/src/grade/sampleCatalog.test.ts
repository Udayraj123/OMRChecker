import { afterEach, describe, expect, it, vi } from 'vitest';
import { loadGradeSamples } from './sampleCatalog';

describe('loadGradeSamples', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('maps sample_cases.json into GradeSampleRef rows', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify([
            {
              name: 'demo',
              sampleDir: '1-mobile-camera',
              images: ['MobileCamera/sheet1.jpg'],
            },
          ]),
          { status: 200 },
        ),
      ),
    );
    const samples = await loadGradeSamples();
    expect(samples).toEqual([
      {
        name: 'demo',
        sampleDir: '1-mobile-camera',
        images: ['MobileCamera/sheet1.jpg'],
      },
    ]);
  });

  it('fails when the fixture is missing', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('missing', { status: 404 })),
    );
    await expect(loadGradeSamples()).rejects.toThrow(/sample_cases/);
  });
});
