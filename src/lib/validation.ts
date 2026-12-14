import {
  ACCELERATOR_TYPES,
  GCP_REGIONS,
  MACHINE_TYPES,
  TrainingJobConfig,
} from './trainingTypes';

const GCP_PROJECT_ID_REGEX = /^[a-z][a-z0-9-]{4,28}[a-z0-9]$/;
const GCS_BUCKET_REGEX = /^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$/;
const SAFE_GCS_OBJECT_REGEX = /^[a-zA-Z0-9._\-/]+$/;

export interface ParsedGcsUri {
  bucket: string;
  objectPath: string;
}

export interface ValidationErrors {
  displayName?: string;
  projectId?: string;
  region?: string;
  baseModel?: string;
  containerImageUri?: string;
  pythonPackageUri?: string;
  pythonModuleName?: string;
  datasetUri?: string;
  outputModelUri?: string;
  epochs?: string;
  learningRate?: string;
  batchSize?: string;
  acceleratorCount?: string;
  trainingScript?: string;
}

export interface JsonlValidationResult {
  valid: boolean;
  lineCount: number;
  estimatedTokens: number;
  sampleFields: string[];
  error?: string;
  errorLine?: number;
}

export function isValidGcpProjectId(projectId: string): boolean {
  return GCP_PROJECT_ID_REGEX.test(projectId.trim());
}

export function parseGcsUri(uri: string): ParsedGcsUri | null {
  const trimmed = uri.trim();
  if (!trimmed.startsWith('gs://')) {
    return null;
  }
  const remainder = trimmed.slice(5);
  if (!remainder || remainder.includes('..') || remainder.includes('\\')) {
    return null;
  }
  const slashIndex = remainder.indexOf('/');
  const bucket = slashIndex === -1 ? remainder : remainder.slice(0, slashIndex);
  const objectPath = slashIndex === -1 ? '' : remainder.slice(slashIndex + 1);

  if (!GCS_BUCKET_REGEX.test(bucket)) {
    return null;
  }
  if (objectPath && !SAFE_GCS_OBJECT_REGEX.test(objectPath)) {
    return null;
  }
  return { bucket, objectPath };
}

export function isValidGcsUri(uri: string, requireObjectPath = false): boolean {
  const parsed = parseGcsUri(uri);
  if (!parsed) return false;
  if (requireObjectPath && parsed.objectPath.length === 0) return false;
  return true;
}

export function validateJsonlContent(rawContent: string): JsonlValidationResult {
  const lines = rawContent
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (lines.length === 0) {
    return {
      valid: false,
      lineCount: 0,
      estimatedTokens: 0,
      sampleFields: [],
      error: 'Dataset file is empty. Provide at least one JSON object per line.',
      errorLine: 1,
    };
  }

  let totalChars = 0;
  const fieldsSet = new Set<string>();

  for (let i = 0; i < lines.length; i++) {
    try {
      const parsed: unknown = JSON.parse(lines[i]);
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
        return {
          valid: false,
          lineCount: i,
          estimatedTokens: 0,
          sampleFields: Array.from(fieldsSet),
          error: `Line ${i + 1} must be a JSON object (e.g. {"input_text": "...", "output_text": "..."}).`,
          errorLine: i + 1,
        };
      }
      if (i < 5) {
        Object.keys(parsed as Record<string, unknown>).forEach((key) => fieldsSet.add(key));
      }
      totalChars += lines[i].length;
    } catch {
      return {
        valid: false,
        lineCount: i,
        estimatedTokens: 0,
        sampleFields: Array.from(fieldsSet),
        error: `Invalid JSON syntax on line ${i + 1}.`,
        errorLine: i + 1,
      };
    }
  }

  return {
    valid: true,
    lineCount: lines.length,
    estimatedTokens: Math.max(1, Math.round(totalChars / 4)),
    sampleFields: Array.from(fieldsSet).slice(0, 8),
  };
}

export function validateTrainingJobConfig(config: TrainingJobConfig): ValidationErrors {
  const errors: ValidationErrors = {};

  if (!config.displayName || config.displayName.trim().length < 3 || config.displayName.trim().length > 100) {
    errors.displayName = 'Job name must be between 3 and 100 characters.';
  }

  if (!isValidGcpProjectId(config.projectId)) {
    errors.projectId = 'Enter a valid GCP Project ID (6–30 lowercase letters, digits, or hyphens).';
  }

  const validRegions = new Set<string>(GCP_REGIONS.map((r) => r.id));
  if (!validRegions.has(config.region)) {
    errors.region = 'Select a supported Google Cloud Vertex AI region.';
  }

  if (!config.baseModel.trim()) {
    errors.baseModel = 'Select a base model to fine-tune.';
  }

  if (!config.containerImageUri.trim() || !/^[a-z0-9.-]+\/[a-zA-Z0-9._\-/:@]+$/.test(config.containerImageUri.trim())) {
    errors.containerImageUri = 'Provide a valid Artifact Registry or Container Registry image URI.';
  }

  if (config.jobType === 'CustomPythonPackageTrainingJob') {
    if (!config.pythonPackageUri || !isValidGcsUri(config.pythonPackageUri, true)) {
      errors.pythonPackageUri = 'Python package URI must be a valid gs://bucket/path/package.tar.gz URI.';
    }
    if (!config.pythonModuleName || !/^[a-zA-Z_][a-zA-Z0-9_.]*$/.test(config.pythonModuleName.trim())) {
      errors.pythonModuleName = 'Provide a valid Python module entrypoint (e.g. trainer.task).';
    }
  }

  if (!isValidGcsUri(config.datasetUri, true) || !config.datasetUri.trim().toLowerCase().endsWith('.jsonl')) {
    errors.datasetUri = 'Training dataset URI must be a gs:// URI ending in .jsonl.';
  }

  if (!isValidGcsUri(config.outputModelUri, false)) {
    errors.outputModelUri = 'Output destination must be a valid gs://bucket/path URI.';
  }

  const { epochs, learningRate, batchSize } = config.hyperparameters;
  if (!Number.isInteger(epochs) || epochs < 1 || epochs > 100) {
    errors.epochs = 'Epochs must be an integer between 1 and 100.';
  }

  if (!Number.isFinite(learningRate) || learningRate <= 0 || learningRate > 0.1) {
    errors.learningRate = 'Learning rate must be greater than 0 and at most 0.1.';
  }

  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 512) {
    errors.batchSize = 'Batch size must be an integer between 1 and 512.';
  }

  if (
    config.acceleratorType !== 'ACCELERATOR_TYPE_UNSPECIFIED' &&
    (!Number.isInteger(config.acceleratorCount) || config.acceleratorCount < 1 || config.acceleratorCount > 8)
  ) {
    errors.acceleratorCount = 'Accelerator count must be between 1 and 8.';
  }

  if (config.scriptMode === 'custom') {
    const trimmedScript = (config.trainingScript ?? '').trim();
    if (trimmedScript.length < 20) {
      errors.trainingScript = 'Paste a valid training script (at least 20 characters) or switch to a template.';
    } else if (trimmedScript.length > 60000) {
      errors.trainingScript = 'Training script exceeds the 60 KB limit.';
    }
  }

  return errors;
}

export function estimateHourlyCostUsd(
  machineType: string,
  acceleratorType: string,
  acceleratorCount: number,
): number {
  const machine = MACHINE_TYPES.find((m) => m.id === machineType);
  const accelerator = ACCELERATOR_TYPES.find((a) => a.id === acceleratorType);
  const machineCost = machine ? machine.hourlyUsd : 0.4;
  const accelUnits = acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED' ? 0 : Math.max(1, acceleratorCount);
  const accelCost = accelerator ? accelerator.hourlyUsd * accelUnits : 0;
  return Number((machineCost + accelCost).toFixed(2));
}

export function buildVertexModelRegistryUrl(projectId: string, region: string): string {
  const safeProject = encodeURIComponent(projectId.trim());
  const safeRegion = encodeURIComponent(region.trim());
  return `https://console.cloud.google.com/vertex-ai/models?project=${safeProject}&region=${safeRegion}`;
}

export function buildVertexJobConsoleUrl(projectId: string, region: string, jobId: string): string {
  const safeProject = encodeURIComponent(projectId.trim());
  const safeRegion = encodeURIComponent(region.trim());
  const safeJobId = encodeURIComponent(jobId.trim());
  return `https://console.cloud.google.com/vertex-ai/locations/${safeRegion}/training/${safeJobId}?project=${safeProject}`;
}

export function buildVertexCustomJobSpec(config: TrainingJobConfig) {
  const args = [
    `--base_model=${config.baseModel}`,
    `--objective=${config.trainingObjective || 'SFT'}`,
    `--dataset_uri=${config.datasetUri}`,
    `--output_dir=${config.outputModelUri}`,
    `--epochs=${config.hyperparameters.epochs}`,
    `--learning_rate=${config.hyperparameters.learningRate}`,
    `--batch_size=${config.hyperparameters.batchSize}`,
  ];

  if (config.hyperparameters.loraRank) {
    args.push(`--lora_rank=${config.hyperparameters.loraRank}`);
  }
  if (config.hyperparameters.lrScheduler) {
    args.push(`--lr_scheduler=${config.hyperparameters.lrScheduler}`);
  }
  if (config.hyperparameters.gradientAccumulationSteps) {
    args.push(`--gradient_accumulation_steps=${config.hyperparameters.gradientAccumulationSteps}`);
  }
  if (config.hyperparameters.maxSeqLength) {
    args.push(`--max_seq_length=${config.hyperparameters.maxSeqLength}`);
  }
  if (config.trainingObjective === 'DPO' && config.hyperparameters.dpoBeta) {
    args.push(`--dpo_beta=${config.hyperparameters.dpoBeta}`);
  }

  const machineSpec: Record<string, unknown> = {
    machineType: config.machineType,
  };

  if (config.acceleratorType !== 'ACCELERATOR_TYPE_UNSPECIFIED') {
    machineSpec.acceleratorType = config.acceleratorType;
    machineSpec.acceleratorCount = config.acceleratorCount;
  }

  const workerSpec: Record<string, unknown> = {
    machineSpec,
    replicaCount: '1',
  };

  if (config.jobType === 'CustomPythonPackageTrainingJob') {
    workerSpec.pythonPackageSpec = {
      executorImageUri: config.containerImageUri,
      packageUris: config.pythonPackageUri ? [config.pythonPackageUri] : [],
      pythonModule: config.pythonModuleName || 'trainer.task',
      args,
    };
  } else {
    workerSpec.containerSpec = {
      imageUri: config.containerImageUri,
      args,
    };
  }

  return {
    displayName: config.displayName.trim(),
    jobSpec: {
      baseOutputDirectory: {
        outputUriPrefix: config.outputModelUri.trim(),
      },
      workerPoolSpecs: [workerSpec],
    },
  };
}
