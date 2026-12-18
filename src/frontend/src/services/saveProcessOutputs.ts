/**
 * Write a process result and its checked sheet into a chosen directory.
 */

import type { ProcessSheetResult } from './templateApi';

export type WritableOutput = {
  write: (data: Blob) => Promise<void>;
  close: () => Promise<void>;
};

export type OutputDirectory = {
  getFileHandle: (
    name: string,
    options: { create: boolean },
  ) => Promise<{ createWritable: () => Promise<WritableOutput> }>;
};

export function processOutputNames(fileId: string): {
  resultName: string;
  markedName: string;
} {
  const stem = fileId || 'sheet';
  return {
    resultName: `${stem}-result.json`,
    markedName: `${stem}-marked.png`,
  };
}

async function writeBlob(
  directory: OutputDirectory,
  name: string,
  data: Blob,
): Promise<void> {
  const handle = await directory.getFileHandle(name, { create: true });
  const writable = await handle.createWritable();
  await writable.write(data);
  await writable.close();
}

export async function saveProcessOutputs(
  directory: OutputDirectory,
  result: ProcessSheetResult,
  markedImage: Blob | null,
): Promise<void> {
  const names = processOutputNames(result.file_id);
  await writeBlob(
    directory,
    names.resultName,
    new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' }),
  );
  if (markedImage) {
    await writeBlob(directory, names.markedName, markedImage);
  }
}
