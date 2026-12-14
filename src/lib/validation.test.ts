import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildVertexCustomJobSpec,
  buildVertexJobConsoleUrl,
  buildVertexModelRegistryUrl,
  estimateHourlyCostUsd,
  isValidGcpProjectId,
  isValidGcsUri,
  parseGcsUri,
  validateJsonlContent,
  validateTrainingJobConfig,
} from './validation';
import { TrainingJobConfig } from './trainingTypes';

const validConfig: TrainingJobConfig = {
  displayName: 'gemma2-support-sft-v1',
  projectId: 'vertex-ml-prod-4029',
  region: 'us-central1',
  baseModel: 'gemma-2-9b-it',
  jobType: 'CustomContainerTrainingJob',
  containerImageUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
  datasetUri: 'gs://vertex-datasets-prod/support/train.jsonl',
  outputModelUri: 'gs://vertex-models-prod/gemma2-support-v1',
  machineType: 'g2-standard-12',
  acceleratorType: 'NVIDIA_L4',
  acceleratorCount: 1,
  hyperparameters: {
    epochs: 3,
    learningRate: 0.0002,
    batchSize: 16,
    loraRank: 16,
  },
  scriptMode: 'template',
  scriptTemplateId: 'gemma2-lora-sft',
  scriptName: 'Gemma 2 LoRA SFT (TRL + PEFT)',
};

test('isValidGcpProjectId accepts valid GCP project IDs and rejects invalid ones', () => {
  assert.equal(isValidGcpProjectId('vertex-ml-prod-4029'), true);
  assert.equal(isValidGcpProjectId('my-app-123'), true);
  assert.equal(isValidGcpProjectId('Invalid_Caps'), false);
  assert.equal(isValidGcpProjectId('ab'), false);
  assert.equal(isValidGcpProjectId('123-starts-with-number'), false);
});

test('parseGcsUri and isValidGcsUri enforce gs:// format and block traversal', () => {
  const parsed = parseGcsUri('gs://ml-bucket-1/datasets/train.jsonl');
  assert.deepEqual(parsed, { bucket: 'ml-bucket-1', objectPath: 'datasets/train.jsonl' });
  assert.equal(isValidGcsUri('gs://ml-bucket-1/datasets/train.jsonl', true), true);
  assert.equal(isValidGcsUri('gs://ml-bucket-1', true), false);
  assert.equal(isValidGcsUri('gs://ml-bucket-1', false), true);
  assert.equal(isValidGcsUri('https://storage.googleapis.com/bucket/file.jsonl', true), false);
  assert.equal(isValidGcsUri('gs://ml-bucket-1/../../etc/passwd', true), false);
});

test('validateJsonlContent validates multi-line JSONL and pinpoints syntax errors', () => {
  const goodJsonl = [
    '{"input_text": "Reset password", "output_text": "Click Forgot Password on login."}',
    '{"input_text": "Export billing CSV", "output_text": "Open Billing -> Exports -> Download CSV."}',
  ].join('\n');

  const okResult = validateJsonlContent(goodJsonl);
  assert.equal(okResult.valid, true);
  assert.equal(okResult.lineCount, 2);
  assert.ok(okResult.estimatedTokens > 10);
  assert.deepEqual(okResult.sampleFields, ['input_text', 'output_text']);

  const badJsonl = '{"input_text": "ok"}\nnot-json-line';
  const badResult = validateJsonlContent(badJsonl);
  assert.equal(badResult.valid, false);
  assert.equal(badResult.errorLine, 2);

  const arrayLine = '[1, 2, 3]';
  const arrayResult = validateJsonlContent(arrayLine);
  assert.equal(arrayResult.valid, false);
  assert.equal(arrayResult.errorLine, 1);
});

test('validateTrainingJobConfig passes valid job and catches malformed fields', () => {
  assert.deepEqual(validateTrainingJobConfig(validConfig), {});

  const invalid = validateTrainingJobConfig({
    ...validConfig,
    projectId: 'BAD',
    datasetUri: 'gs://bucket/file.csv',
    hyperparameters: { epochs: 0, learningRate: 2, batchSize: 1000 },
    scriptMode: 'custom',
    trainingScript: 'short',
  });

  assert.ok(invalid.projectId);
  assert.ok(invalid.datasetUri);
  assert.ok(invalid.epochs);
  assert.ok(invalid.learningRate);
  assert.ok(invalid.batchSize);
  assert.ok(invalid.trainingScript);
});

test('estimateHourlyCostUsd computes machine plus accelerator hourly cost', () => {
  assert.equal(estimateHourlyCostUsd('n1-standard-4', 'NVIDIA_TESLA_T4', 1), 0.54);
  assert.equal(estimateHourlyCostUsd('g2-standard-12', 'NVIDIA_L4', 2), 2.02);
  assert.equal(estimateHourlyCostUsd('n1-standard-4', 'ACCELERATOR_TYPE_UNSPECIFIED', 4), 0.19);
});

test('Vertex AI Console URLs and CustomJob spec construct valid payloads', () => {
  assert.equal(
    buildVertexModelRegistryUrl('my-proj-123', 'us-central1'),
    'https://console.cloud.google.com/vertex-ai/models?project=my-proj-123&region=us-central1',
  );
  assert.equal(
    buildVertexJobConsoleUrl('my-proj-123', 'us-central1', 'job-42'),
    'https://console.cloud.google.com/vertex-ai/locations/us-central1/training/job-42?project=my-proj-123',
  );

  const spec = buildVertexCustomJobSpec(validConfig);
  assert.equal(spec.displayName, 'gemma2-support-sft-v1');
  const worker = spec.jobSpec.workerPoolSpecs[0] as Record<string, unknown>;
  assert.ok(worker.containerSpec);
  assert.equal((worker.machineSpec as Record<string, unknown>).acceleratorType, 'NVIDIA_L4');

  const pkgSpec = buildVertexCustomJobSpec({
    ...validConfig,
    jobType: 'CustomPythonPackageTrainingJob',
    pythonPackageUri: 'gs://vertex-code/trainer-0.1.tar.gz',
    pythonModuleName: 'trainer.task',
  });
  const pkgWorker = pkgSpec.jobSpec.workerPoolSpecs[0] as Record<string, unknown>;
  assert.ok(pkgWorker.pythonPackageSpec);
});
