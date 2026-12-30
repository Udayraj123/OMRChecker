import { describe, expect, it } from 'vitest';
import type { ProcessSheetResult } from './templateApi';
import {
  saveProcessOutputs,
  type OutputDirectory,
} from './saveProcessOutputs';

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

function fakeDirectory(): OutputDirectory & { files: Map<string, Blob> } {
  const files = new Map<string, Blob>();
  return {
    files,
    async getFileHandle(name: string) {
      return {
        async createWritable() {
          return {
            async write(data: Blob) {
              files.set(name, data);
            },
            async close() {
              return undefined;
            },
          };
        },
      };
    },
  };
}

describe('saveProcessOutputs', () => {
  it('writes the result json and the checked sheet into the directory', async () => {
    const directory = fakeDirectory();
    const marked = new Blob([new Uint8Array([1, 2, 3])], { type: 'image/png' });

    await saveProcessOutputs(directory, result, marked);

    expect(JSON.parse(await directory.files.get('sheet.jpg-result.json')!.text())).toEqual(
      result,
    );
    expect(
      new Uint8Array(
        await directory.files.get('sheet.jpg-marked.png')!.arrayBuffer(),
      ),
    ).toEqual(new Uint8Array([1, 2, 3]));
  });

  it('writes only the result when the sheet has no checked image', async () => {
    const directory = fakeDirectory();

    await saveProcessOutputs(directory, result, null);

    expect(directory.files.has('sheet.jpg-result.json')).toBe(true);
    expect(directory.files.has('sheet.jpg-marked.png')).toBe(false);
  });
});
