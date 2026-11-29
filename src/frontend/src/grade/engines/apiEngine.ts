import { templateApi } from '../../services/templateApi';
import type {
  GradeEngine,
  GradeJob,
  GradeResult,
  GradeSheetSummary,
  GradeUploadedFile,
} from '../types';
import {
  IMAGE_NAME,
  assertSafeRelativePath,
  basename,
  elapsedMs,
  errorMessage,
  resultsCsvFromSheets,
  type CsvSheetRow,
} from '../util';

async function fetchJson(
  url: string,
): Promise<Record<string, unknown> | null> {
  const response = await fetch(url);
  if (response.status === 404) return null;
  if (!response.ok) {
    throw new Error(`Fetch failed (${response.status}): ${url}`);
  }
  return response.json() as Promise<Record<string, unknown>>;
}

async function fetchFile(url: string, name: string): Promise<File | null> {
  const response = await fetch(url);
  if (response.status === 404) return null;
  if (!response.ok) {
    throw new Error(`Fetch failed (${response.status}): ${url}`);
  }
  const blob = await response.blob();
  return new File([blob], name, {
    type: blob.type || 'application/octet-stream',
  });
}

async function readUploadedJson(
  files: GradeUploadedFile[],
  fileName: string,
): Promise<Record<string, unknown> | null> {
  const match = files.find(
    (entry) => basename(entry.relativePath).toLowerCase() === fileName,
  );
  if (!match?.file) return null;
  try {
    return JSON.parse(await match.file.text()) as Record<string, unknown>;
  } catch (error) {
    throw new Error(`Invalid ${fileName}: ${errorMessage(error)}`);
  }
}

/** Pull template/config/assets/images out of a local folder upload. */
async function materializeUploads(job: GradeJob): Promise<{
  template: Record<string, unknown> | null;
  config: Record<string, unknown> | null;
  evaluation: Record<string, unknown> | null;
  assets: File[];
  imageFiles: File[];
}> {
  let template = job.templateJson ?? null;
  let config = job.configJson ?? null;
  let evaluation = job.evaluationJson ?? null;
  const assets = [...(job.assets ?? [])];
  const imageFiles: File[] = [];
  const uploaded = job.uploadedFiles ?? [];

  if (uploaded.length > 0) {
    template = template ?? (await readUploadedJson(uploaded, 'template.json'));
    config = config ?? (await readUploadedJson(uploaded, 'config.json'));
    evaluation =
      evaluation ?? (await readUploadedJson(uploaded, 'evaluation.json'));
    for (const entry of uploaded) {
      if (!entry.file) continue;
      const name = basename(entry.relativePath);
      if (/^omr_marker\./i.test(name)) {
        assets.push(entry.file);
        continue;
      }
      if (IMAGE_NAME.test(name)) {
        imageFiles.push(entry.file);
      }
    }
  }

  return { template, config, evaluation, assets, imageFiles };
}

async function loadSampleAssets(
  sampleDir: string,
  images: string[],
): Promise<{
  template: Record<string, unknown>;
  config: Record<string, unknown> | null;
  evaluation: Record<string, unknown> | null;
  assets: File[];
  imageFiles: File[];
}> {
  assertSafeRelativePath(sampleDir, 'sampleDir');
  for (const rel of images) {
    assertSafeRelativePath(rel, 'sample image');
  }
  const root = `/samples/${sampleDir}`;
  const [template, config, evaluation, marker, ...imageFiles] =
    await Promise.all([
      fetchJson(`${root}/template.json`),
      fetchJson(`${root}/config.json`),
      fetchJson(`${root}/evaluation.json`),
      fetchFile(`${root}/omr_marker.jpg`, 'omr_marker.jpg'),
      ...images.map(async (rel) => {
        const name = basename(rel);
        const file = await fetchFile(`${root}/${rel}`, name);
        if (!file) {
          throw new Error(`Missing sample image: ${sampleDir}/${rel}`);
        }
        return file;
      }),
    ]);
  if (!template) {
    throw new Error(`Missing template.json for sample ${sampleDir}`);
  }
  return {
    template,
    config,
    evaluation,
    assets: marker ? [marker] : [],
    imageFiles,
  };
}

export function createApiEngine(): GradeEngine {
  return {
    id: 'api',
    label: 'Server API',
    describe: () =>
      'Uses /process-sheet on the OMRChecker server (full native pipeline).',
    async prepare(onProgress) {
      onProgress?.({ message: 'Checking API health…' });
      const response = await fetch('/health');
      if (!response.ok) {
        throw new Error(
          'API health check failed. Start the server (port 8000) or use Docker Compose.',
        );
      }
      onProgress?.({ message: 'API ready.' });
    },
    async run(job, onProgress) {
      const started = performance.now();
      const steps: { name: string; ms: number }[] = [];
      const note = (name: string, begin: number) => {
        steps.push({ name, ms: elapsedMs(begin) });
      };

      const fromUpload = await materializeUploads(job);
      let template = fromUpload.template;
      let config = fromUpload.config;
      let evaluation = fromUpload.evaluation;
      const assets = fromUpload.assets;
      const imageFiles = [...fromUpload.imageFiles];

      if (job.sample) {
        onProgress?.({
          message: `Loading sample ${job.sample.sampleDir}…`,
        });
        const loadStarted = performance.now();
        const sample = await loadSampleAssets(
          job.sample.sampleDir,
          job.sample.images,
        );
        template = template ?? sample.template;
        config = config ?? sample.config;
        evaluation = evaluation ?? sample.evaluation;
        assets.push(...sample.assets);
        imageFiles.push(...sample.imageFiles);
        note('load_sample', loadStarted);
      }

      if (!template) {
        throw new Error('API engine needs a template.json (sample or upload).');
      }
      if (imageFiles.length === 0) {
        throw new Error('API engine needs at least one sheet image.');
      }

      const sheets: GradeSheetSummary[] = [];
      const detailed: CsvSheetRow[] = [];
      let previewDataUrl: string | null = null;

      for (let index = 0; index < imageFiles.length; index += 1) {
        const image = imageFiles[index];
        onProgress?.({
          message: `Sheet ${index + 1}/${imageFiles.length}: ${image.name}`,
        });
        const sheetStarted = performance.now();
        try {
          const processed = await templateApi.processSheet(
            image,
            template,
            config,
            evaluation,
            assets,
            {
              includeMarkedImage:
                Boolean(job.includeCheckedPreview) && index === 0,
            },
          );
          sheets.push({
            file_id: processed.result.file_id,
            score: processed.result.score,
          });
          detailed.push({
            file_id: processed.result.file_id,
            score: processed.result.score,
            response: processed.result.response,
          });
          if (processed.markedImage && !previewDataUrl) {
            previewDataUrl = URL.createObjectURL(processed.markedImage);
          }
        } catch (error) {
          const message = errorMessage(error);
          sheets.push({ file_id: image.name, error: message });
          detailed.push({ file_id: image.name, error: message });
        }
        note(`sheet:${image.name}`, sheetStarted);
      }

      const timing = {
        label: 'api',
        total_ms: elapsedMs(started),
        steps,
      };
      onProgress?.({ message: 'Done', timing });
      return {
        engine: 'api',
        csv: resultsCsvFromSheets(detailed),
        sheetCount: sheets.length,
        sheets,
        previewDataUrl,
        timing,
      } satisfies GradeResult;
    },
  };
}
