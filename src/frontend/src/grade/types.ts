/** Shared Grade feature types (engine-agnostic). */

export type GradeEngineId = 'api' | 'pyodide';

export interface TimingStep {
  name: string;
  ms: number;
}

export interface TimingSnapshot {
  label: string;
  total_ms: number;
  steps: TimingStep[];
}

export interface GradeSampleRef {
  name: string;
  sampleDir: string;
  images: string[];
}

export interface GradeUploadedFile {
  relativePath: string;
  /** Browser File, or base64 for worker transfer. */
  file?: File;
  base64?: string;
}

export interface GradeJob {
  sample?: GradeSampleRef;
  /** Local folder / loose files (API needs template+images; Pyodide can run entry). */
  uploadedFiles?: GradeUploadedFile[];
  templateJson?: Record<string, unknown> | null;
  configJson?: Record<string, unknown> | null;
  evaluationJson?: Record<string, unknown> | null;
  assets?: File[];
  /** Prefer full entry CSV routing when the engine supports it. */
  useEntry?: boolean;
  /** Attach / return a checked-sheet preview when possible. */
  includeCheckedPreview?: boolean;
}

export interface GradeProgress {
  message: string;
  timing?: TimingSnapshot;
}

export interface GradeSheetSummary {
  file_id: string;
  error?: string;
  score?: number | null;
}

export interface GradeResult {
  engine: GradeEngineId;
  csv: string;
  sheetCount: number;
  sheets: GradeSheetSummary[];
  previewDataUrl?: string | null;
  timing?: TimingSnapshot;
  raw?: unknown;
}

export interface GradeEngine {
  readonly id: GradeEngineId;
  readonly label: string;
  /** Capabilities / readiness hint for the UI. */
  describe(): string;
  /** Warm caches / load runtime. Idempotent. */
  prepare(onProgress?: (progress: GradeProgress) => void): Promise<void>;
  run(
    job: GradeJob,
    onProgress?: (progress: GradeProgress) => void,
  ): Promise<GradeResult>;
  dispose?(): void;
}
