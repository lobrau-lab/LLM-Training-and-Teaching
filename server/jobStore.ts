import fs from 'node:fs';
import path from 'node:path';
import {
  TeachingSession,
  TrainingJob,
  TrainingScriptTemplate,
} from '../src/lib/trainingTypes';
import { LocalFinetuneJob } from '../src/lib/localFinetune';
import { BUILT_IN_SCRIPT_TEMPLATES } from '../src/lib/scriptTemplates';
import { buildVertexJobConsoleUrl, buildVertexModelRegistryUrl } from '../src/lib/validation';

interface PersistedData {
  jobs: TrainingJob[];
  customScripts: TrainingScriptTemplate[];
  teachingSessions: TeachingSession[];
  localJobs: LocalFinetuneJob[];
}

const DATA_DIR = path.resolve(process.cwd(), '.data');
const DATA_FILE = path.resolve(DATA_DIR, 'console-store.json');

function createSeedTeachingSessions(): TeachingSession[] {
  const now = Date.now();
  const threeHoursAgo = new Date(now - 3 * 60 * 60 * 1000).toISOString();
  const twoHoursAgo = new Date(now - 2 * 60 * 60 * 1000).toISOString();

  return [
    {
      id: 'ts-gcp-arch-distill',
      title: 'Cloud Architecture & BigQuery SQL Distillation',
      domainObjective:
        'Teach a compact Gemma 2 2B student model to optimize BigQuery queries, enforce least-privilege GCP IAM policies, and troubleshoot Vertex AI GPU memory budgets with structured chain-of-thought reasoning.',
      teacherModel: 'gemini-4-hydrogen',
      studentModel: 'gemini-3.5-flash-lite',
      targetVertexBaseModel: 'gemma-2-2b-it',
      strategy: 'dpo-preference-mining',
      minAcceptanceScore: 82,
      createdAt: threeHoursAgo,
      updatedAt: twoHoursAgo,
      lessons: [
        {
          id: 'lsn-seed-1',
          lessonNumber: 1,
          difficulty: 'Foundation',
          topicTag: 'BigQuery Partition Pruning',
          challengePrompt:
            'An analytics team runs a daily aggregation over a 6 TB clickstream table (`events`) filtered by `event_timestamp` and `tenant_id`. Queries currently scan all 6 TB and cost $37 per run. Propose concrete DDL and SQL optimizations to cut bytes scanned by >90%.',
          rubricCriteria: [
            'Specify daily time-unit partitioning on event_timestamp',
            'Recommend clustering by tenant_id (up to 4 columns ordered by filter selectivity)',
            'Avoid SELECT * and enforce require_partition_filter = true',
          ],
          studentInitialResponse:
            'Create an index on event_timestamp and tenant_id so BigQuery can look up rows faster, and enable query caching for repeated daily runs.',
          initialScore: 46,
          initialRubric: {
            accuracy: 38,
            reasoningDepth: 42,
            constraintAdherence: 48,
            clarity: 56,
          },
          teacherDiagnosis:
            'Incorrectly suggested traditional B-tree indexes (not used for BigQuery scan pruning) and omitted column projection and partition filter enforcement.',
          teacherCoachingFeedback:
            'BigQuery uses columnar storage blocks rather than row-level B-tree indexes. Re-evaluate how `PARTITION BY DATE(event_timestamp)` eliminates whole day blocks, how `CLUSTER BY tenant_id` sorts within partitions, and how to prevent accidental full-table scans in production.',
          studentRevisedResponse:
            'Recreate or migrate the table with `PARTITION BY DATE(event_timestamp)` and `CLUSTER BY tenant_id` with `OPTIONS (require_partition_filter = TRUE)`. Replace `SELECT *` with explicit column projection so Capacitor only reads referenced columns, and wrap the filter as `event_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 DAY)` (avoiding non-sargable functions on the partition column). Together, partition pruning + tenant clustering reduce a 6 TB scan to ~180 GB (>96% reduction).',
          teacherReasoningTrace:
            '1. Identify that BigQuery billing is driven by bytes scanned across columnar storage blocks, not row indexes.\n2. Partition on DATE(event_timestamp) to prune historical days and cluster by tenant_id for within-partition block skipping.\n3. Enforce require_partition_filter = TRUE and explicit column projection to guarantee sustained >90% scan reduction.',
          revisedScore: 93,
          revisedRubric: {
            accuracy: 95,
            reasoningDepth: 92,
            constraintAdherence: 94,
            clarity: 91,
          },
          masteryGain: 47,
          acceptedForTraining: true,
          createdAt: threeHoursAgo,
        },
        {
          id: 'lsn-seed-2',
          lessonNumber: 2,
          difficulty: 'Intermediate',
          topicTag: 'Vertex AI IAM Least Privilege',
          challengePrompt:
            'A custom Vertex AI training job needs to read JSONL files from `gs://corp-ml-raw` and write LoRA checkpoints to `gs://corp-ml-artifacts`. Design the exact service account IAM bindings without granting project-wide storage access.',
          rubricCriteria: [
            'Use a dedicated custom service account for the Vertex AI CustomJob',
            'Grant roles/storage.objectViewer strictly on gs://corp-ml-raw',
            'Grant roles/storage.objectAdmin or objectCreator+objectViewer strictly on gs://corp-ml-artifacts',
          ],
          studentInitialResponse:
            'Use the default Compute Engine service account and assign roles/storage.admin at the project level so training jobs can read datasets and save models without permission errors.',
          initialScore: 39,
          initialRubric: {
            accuracy: 32,
            reasoningDepth: 35,
            constraintAdherence: 28,
            clarity: 61,
          },
          teacherDiagnosis:
            'Violated the explicit constraint by granting project-wide `roles/storage.admin` to the over-privileged default Compute Engine service account.',
          teacherCoachingFeedback:
            'Never bind project-wide `storage.admin` or rely on the default Compute Engine SA. Create a dedicated training SA and apply bucket-level IAM bindings that separate read-only dataset access from write access on the artifacts bucket.',
          studentRevisedResponse:
            '1. Provision a dedicated service account `vertex-trainer@<project>.iam.gserviceaccount.com` and pass it via `serviceAccount` in the Vertex AI CustomJob spec.\n2. Bind `roles/storage.objectViewer` exclusively at the bucket resource level on `gs://corp-ml-raw`.\n3. Bind `roles/storage.objectUser` (or `objectCreator` + `objectViewer`) exclusively on `gs://corp-ml-artifacts` so checkpoints can be written and resumed without deleting buckets or accessing unrelated project storage.',
          teacherReasoningTrace:
            '1. Isolate workload identity with a dedicated training service account instead of the default Compute Engine SA.\n2. Split permissions by data direction: read-only objectViewer on input bucket, scoped objectUser on output artifacts bucket.\n3. Bind policies at the bucket resource boundary so no other project buckets are exposed.',
          revisedScore: 95,
          revisedRubric: {
            accuracy: 96,
            reasoningDepth: 94,
            constraintAdherence: 97,
            clarity: 93,
          },
          masteryGain: 56,
          acceptedForTraining: true,
          createdAt: twoHoursAgo,
        },
        {
          id: 'lsn-seed-3',
          lessonNumber: 3,
          difficulty: 'Adversarial',
          topicTag: 'GPU OOM Mitigation Plan',
          challengePrompt:
            'A team attempts to DPO-align `gemma-2-9b-it` with `batch_size=16`, `max_seq_length=4096` on a single `NVIDIA_L4` (24 GB VRAM) and hits `CUDA out of memory` at step 1. Explain why DPO triggers OOM faster than SFT and provide exact memory-safe hyperparameters.',
          rubricCriteria: [
            'Explain that DPO evaluates both policy and reference model log-probs (and chosen+rejected pairs simultaneously)',
            'Enable QLoRA 4-bit NF4 or PEFT reference-free adapter toggling (ref_model=None)',
            'Reduce per_device_train_batch_size to 1–2 with gradient_accumulation_steps=8–16 and gradient checkpointing',
          ],
          studentInitialResponse:
            'Lower the learning rate to 1e-5 and set epochs to 1 so the GPU uses less memory during DPO training.',
          initialScore: 34,
          initialRubric: {
            accuracy: 22,
            reasoningDepth: 28,
            constraintAdherence: 30,
            clarity: 56,
          },
          teacherDiagnosis:
            'Learning rate and epoch count do not reduce peak GPU VRAM allocation; failed to address DPO reference model overhead and activation memory.',
          teacherCoachingFeedback:
            'Think about what tensors sit in VRAM during a single DPO forward/backward step: each step processes both chosen and rejected sequences through both the active policy and reference model. How do `ref_model=None` with PEFT adapters, 4-bit NF4 quantization, activation checkpointing, and micro-batching solve peak VRAM?',
          studentRevisedResponse:
            'DPO doubles activation memory per step by scoring both `chosen` and `rejected` sequences and normally loads a frozen reference copy of the 9B model (~18 GB in BF16 alone), overflowing a 24 GB L4 immediately.\n\nMemory-safe L4 configuration:\n- Load `gemma-2-9b-it` in 4-bit NF4 (`BitsAndBytesConfig`) with LoRA `r=16` (~6.5 GB weights).\n- Pass `ref_model=None` to TRL `DPOTrainer` so it disables adapters temporarily to compute reference logits with zero extra model copy.\n- Enable `gradient_checkpointing=True`, set `per_device_train_batch_size=2` with `gradient_accumulation_steps=8` (preserving effective batch 16), and cap `max_length=2048` with `paged_adamw_8bit`.',
          teacherReasoningTrace:
            '1. Diagnose peak VRAM bottleneck: DPO doubles sequence pairs (chosen+rejected) and adds reference-model weights.\n2. Eliminate reference model copy via PEFT ref_model=None and compress base weights via 4-bit NF4.\n3. Trade micro-batch size for gradient accumulation steps plus activation checkpointing to fit cleanly inside 24 GB.',
          revisedScore: 96,
          revisedRubric: {
            accuracy: 97,
            reasoningDepth: 96,
            constraintAdherence: 96,
            clarity: 95,
          },
          masteryGain: 62,
          acceptedForTraining: true,
          createdAt: twoHoursAgo,
        },
      ],
    },
  ];
}

function createSeedJobs(): TrainingJob[] {
  const now = Date.now();
  const twoHoursAgo = new Date(now - 2 * 60 * 60 * 1000).toISOString();
  const oneHourAgo = new Date(now - 68 * 60 * 1000).toISOString();
  const twentyMinAgo = new Date(now - 20 * 60 * 1000).toISOString();
  const yesterday = new Date(now - 26 * 60 * 60 * 1000).toISOString();
  const yesterdayDone = new Date(now - 25 * 60 * 60 * 1000).toISOString();

  const defaultScript = BUILT_IN_SCRIPT_TEMPLATES[0];

  return [
    {
      id: 'vj-894120541',
      vertexResourceName: 'projects/vertex-ml-prod-4029/locations/us-central1/customJobs/894120541',
      displayName: 'gemma2-9b-customer-support-lora',
      projectId: 'vertex-ml-prod-4029',
      region: 'us-central1',
      baseModel: 'gemma-2-9b-it',
      trainingObjective: 'DISTILLATION',
      sourceSessionId: 'ts-gcp-arch-distill',
      sourceSessionTitle: 'Cloud Architecture & BigQuery SQL Distillation',
      jobType: 'CustomContainerTrainingJob',
      containerImageUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
      datasetUri: 'gs://vertex-ml-datasets-4029/support-qa/train_v4.jsonl',
      outputModelUri: 'gs://vertex-ml-models-4029/gemma2-9b-support-v4',
      machineType: 'g2-standard-12',
      acceleratorType: 'NVIDIA_L4',
      acceleratorCount: 1,
      hyperparameters: {
        epochs: 3,
        learningRate: 0.0002,
        batchSize: 16,
        loraRank: 16,
        lrScheduler: 'cosine',
        warmupRatio: 0.06,
        gradientAccumulationSteps: 2,
        maxSeqLength: 2048,
      },
      scriptMode: 'template',
      scriptTemplateId: defaultScript.id,
      scriptName: defaultScript.name,
      trainingScript: defaultScript.code,
      status: 'SUCCEEDED',
      executionMode: 'staging-preview',
      createdAt: twoHoursAgo,
      updatedAt: oneHourAgo,
      completedAt: oneHourAgo,
      progress: 100,
      currentEpoch: 3,
      trainingLoss: 0.412,
      evalLoss: 0.468,
      lossHistory: [
        { step: 100, epoch: 0.3, trainLoss: 1.482, evalLoss: 1.524 },
        { step: 301, epoch: 1.0, trainLoss: 0.984, evalLoss: 1.021 },
        { step: 500, epoch: 1.6, trainLoss: 0.742, evalLoss: 0.785 },
        { step: 602, epoch: 2.0, trainLoss: 0.618, evalLoss: 0.654 },
        { step: 780, epoch: 2.6, trainLoss: 0.491, evalLoss: 0.532 },
        { step: 903, epoch: 3.0, trainLoss: 0.412, evalLoss: 0.468 },
      ],
      estimatedHourlyUsd: 1.37,
      modelRegistryUrl: buildVertexModelRegistryUrl('vertex-ml-prod-4029', 'us-central1'),
      vertexJobUrl: buildVertexJobConsoleUrl('vertex-ml-prod-4029', 'us-central1', '894120541'),
      logs: [
        { timestamp: twoHoursAgo, severity: 'INFO', step: 'INIT', message: 'Submitted CustomContainerTrainingJob to Vertex AI (us-central1).' },
        { timestamp: twoHoursAgo, severity: 'INFO', step: 'PROVISION', message: 'Allocated 1x g2-standard-12 with 1x NVIDIA_L4 (24 GB VRAM).' },
        { timestamp: twoHoursAgo, severity: 'INFO', step: 'DATASET', message: 'Loaded 4,820 JSONL instruction pairs from gs://vertex-ml-datasets-4029/support-qa/train_v4.jsonl.' },
        { timestamp: oneHourAgo, severity: 'INFO', step: 'EPOCH 1/3', message: 'step=301 train_loss=0.984 eval_loss=1.021 lr=1.92e-04' },
        { timestamp: oneHourAgo, severity: 'INFO', step: 'EPOCH 2/3', message: 'step=602 train_loss=0.618 eval_loss=0.654 lr=1.04e-04' },
        { timestamp: oneHourAgo, severity: 'INFO', step: 'EPOCH 3/3', message: 'step=903 train_loss=0.412 eval_loss=0.468 lr=1.10e-05' },
        { timestamp: oneHourAgo, severity: 'INFO', step: 'EXPORT', message: 'Exported LoRA adapter & tokenizer to gs://vertex-ml-models-4029/gemma2-9b-support-v4 and registered in Vertex AI Model Registry.' },
      ],
    },
    {
      id: 'vj-894120788',
      vertexResourceName: 'projects/vertex-ml-prod-4029/locations/us-central1/customJobs/894120788',
      displayName: 'text-bison-002-sql-copilot-sft',
      projectId: 'vertex-ml-prod-4029',
      region: 'us-central1',
      baseModel: 'text-bison@002',
      trainingObjective: 'SFT',
      jobType: 'CustomPythonPackageTrainingJob',
      containerImageUri: 'us-docker.pkg.dev/vertex-ai/training/tf-gpu.2-15.py310:latest',
      pythonPackageUri: 'gs://vertex-ml-code-4029/packages/sql_trainer-0.3.tar.gz',
      pythonModuleName: 'trainer.task',
      datasetUri: 'gs://vertex-ml-datasets-4029/sql-pairs/bigquery_train.jsonl',
      outputModelUri: 'gs://vertex-ml-models-4029/text-bison-sql-v2',
      machineType: 'n1-standard-8',
      acceleratorType: 'NVIDIA_TESLA_T4',
      acceleratorCount: 2,
      hyperparameters: {
        epochs: 4,
        learningRate: 0.001,
        batchSize: 32,
        lrScheduler: 'cosine',
      },
      scriptMode: 'template',
      scriptTemplateId: BUILT_IN_SCRIPT_TEMPLATES[2].id,
      scriptName: BUILT_IN_SCRIPT_TEMPLATES[2].name,
      trainingScript: BUILT_IN_SCRIPT_TEMPLATES[2].code,
      status: 'RUNNING',
      executionMode: 'staging-preview',
      createdAt: twentyMinAgo,
      updatedAt: new Date(now - 30 * 1000).toISOString(),
      progress: 64,
      currentEpoch: 3,
      trainingLoss: 0.591,
      evalLoss: 0.635,
      lossHistory: [
        { step: 180, epoch: 1.0, trainLoss: 1.204, evalLoss: 1.261 },
        { step: 360, epoch: 2.0, trainLoss: 0.812, evalLoss: 0.849 },
        { step: 492, epoch: 2.8, trainLoss: 0.591, evalLoss: 0.635 },
      ],
      estimatedHourlyUsd: 1.08,
      modelRegistryUrl: buildVertexModelRegistryUrl('vertex-ml-prod-4029', 'us-central1'),
      vertexJobUrl: buildVertexJobConsoleUrl('vertex-ml-prod-4029', 'us-central1', '894120788'),
      logs: [
        { timestamp: twentyMinAgo, severity: 'INFO', step: 'INIT', message: 'Submitted CustomPythonPackageTrainingJob (trainer.task) to Vertex AI.' },
        { timestamp: twentyMinAgo, severity: 'INFO', step: 'PROVISION', message: 'Allocated 1x n1-standard-8 with 2x NVIDIA_TESLA_T4.' },
        { timestamp: twentyMinAgo, severity: 'INFO', step: 'EPOCH 1/4', message: 'step=180 train_loss=1.204 eval_loss=1.261' },
        { timestamp: twentyMinAgo, severity: 'INFO', step: 'EPOCH 2/4', message: 'step=360 train_loss=0.812 eval_loss=0.849' },
        { timestamp: new Date(now - 30 * 1000).toISOString(), severity: 'INFO', step: 'EPOCH 3/4', message: 'step=492 train_loss=0.591 eval_loss=0.635 — checkpoint written to GCS.' },
      ],
    },
    {
      id: 'vj-894118204',
      vertexResourceName: 'projects/vertex-ml-prod-4029/locations/europe-west4/customJobs/894118204',
      displayName: 'gemma2-27b-legal-clauses-full-sft',
      projectId: 'vertex-ml-prod-4029',
      region: 'europe-west4',
      baseModel: 'gemma-2-27b-it',
      trainingObjective: 'SFT',
      jobType: 'CustomContainerTrainingJob',
      containerImageUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
      datasetUri: 'gs://vertex-ml-datasets-eu/legal/contracts_2026.jsonl',
      outputModelUri: 'gs://vertex-ml-models-eu/gemma2-27b-legal',
      machineType: 'n1-standard-4',
      acceleratorType: 'NVIDIA_TESLA_T4',
      acceleratorCount: 1,
      hyperparameters: {
        epochs: 2,
        learningRate: 0.00002,
        batchSize: 8,
      },
      scriptMode: 'template',
      scriptTemplateId: BUILT_IN_SCRIPT_TEMPLATES[3].id,
      scriptName: BUILT_IN_SCRIPT_TEMPLATES[3].name,
      trainingScript: BUILT_IN_SCRIPT_TEMPLATES[3].code,
      status: 'FAILED',
      executionMode: 'staging-preview',
      createdAt: yesterday,
      updatedAt: yesterdayDone,
      completedAt: yesterdayDone,
      progress: 14,
      currentEpoch: 1,
      trainingLoss: 1.842,
      lossHistory: [
        { step: 25, epoch: 0.14, trainLoss: 1.842, evalLoss: 1.91 },
      ],
      estimatedHourlyUsd: 0.54,
      modelRegistryUrl: buildVertexModelRegistryUrl('vertex-ml-prod-4029', 'europe-west4'),
      vertexJobUrl: buildVertexJobConsoleUrl('vertex-ml-prod-4029', 'europe-west4', '894118204'),
      errorMessage: 'CUDA out of memory during backward pass on NVIDIA_TESLA_T4 (16 GB). Switch to QLoRA or A100 80GB.',
      logs: [
        { timestamp: yesterday, severity: 'INFO', step: 'INIT', message: 'Submitted CustomContainerTrainingJob to Vertex AI (europe-west4).' },
        { timestamp: yesterday, severity: 'WARNING', step: 'PREFLIGHT', message: 'gemma-2-27b-it full SFT exceeds recommended 16 GB VRAM budget for NVIDIA_TESLA_T4.' },
        { timestamp: yesterdayDone, severity: 'ERROR', step: 'EPOCH 1/2', message: 'torch.cuda.OutOfMemoryError: Tried to allocate 1.48 GiB on GPU 0 (15.74 GiB total capacity).' },
        { timestamp: yesterdayDone, severity: 'ERROR', step: 'TERMINATED', message: 'Worker replica 0 exited with non-zero status code 137.' },
      ],
    },
  ];
}

class JobStore {
  private state: PersistedData;

  constructor() {
    this.state = this.loadFromDisk();
  }

  private ensureSafeDataPath(): string {
    const resolved = path.resolve(DATA_FILE);
    if (!resolved.startsWith(DATA_DIR + path.sep)) {
      throw new Error('Resolved store path escapes .data directory.');
    }
    return resolved;
  }

  private loadFromDisk(): PersistedData {
    try {
      const target = this.ensureSafeDataPath();
      if (fs.existsSync(target)) {
        const raw = fs.readFileSync(target, 'utf-8');
        const parsed = JSON.parse(raw) as Partial<PersistedData>;
        return {
          jobs: Array.isArray(parsed.jobs) && parsed.jobs.length > 0 ? parsed.jobs : createSeedJobs(),
          customScripts: Array.isArray(parsed.customScripts) ? parsed.customScripts : [],
          teachingSessions:
            Array.isArray(parsed.teachingSessions) && parsed.teachingSessions.length > 0
              ? parsed.teachingSessions
              : createSeedTeachingSessions(),
          localJobs: Array.isArray(parsed.localJobs) ? parsed.localJobs : [],
        };
      }
    } catch {
      // Fall back to fresh seed state on first boot or unreadable file.
    }
    const seeded: PersistedData = {
      jobs: createSeedJobs(),
      customScripts: [],
      teachingSessions: createSeedTeachingSessions(),
      localJobs: [],
    };
    this.saveToDisk(seeded);
    return seeded;
  }

  private saveToDisk(data: PersistedData = this.state): void {
    try {
      fs.mkdirSync(DATA_DIR, { recursive: true });
      const target = this.ensureSafeDataPath();
      fs.writeFileSync(target, JSON.stringify(data, null, 2), 'utf-8');
    } catch {
      // In read-only container environments, keep in-memory state intact.
    }
  }

  listJobs(): TrainingJob[] {
    return [...this.state.jobs].sort(
      (a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime(),
    );
  }

  getJob(id: string): TrainingJob | undefined {
    return this.state.jobs.find((job) => job.id === id);
  }

  addJob(job: TrainingJob): TrainingJob {
    this.state.jobs = [job, ...this.state.jobs];
    this.saveToDisk();
    return job;
  }

  updateJob(id: string, updater: (job: TrainingJob) => TrainingJob): TrainingJob | undefined {
    const idx = this.state.jobs.findIndex((job) => job.id === id);
    if (idx === -1) return undefined;
    const updated = updater(this.state.jobs[idx]);
    this.state.jobs[idx] = updated;
    this.saveToDisk();
    return updated;
  }

  listCustomScripts(): TrainingScriptTemplate[] {
    return [...this.state.customScripts];
  }

  addCustomScript(script: TrainingScriptTemplate): TrainingScriptTemplate {
    this.state.customScripts = [script, ...this.state.customScripts];
    this.saveToDisk();
    return script;
  }

  deleteCustomScript(id: string): boolean {
    const before = this.state.customScripts.length;
    this.state.customScripts = this.state.customScripts.filter((s) => s.id !== id);
    if (this.state.customScripts.length !== before) {
      this.saveToDisk();
      return true;
    }
    return false;
  }

  listTeachingSessions(): TeachingSession[] {
    return [...this.state.teachingSessions].sort(
      (a, b) => new Date(b.updatedAt).getTime() - new Date(a.updatedAt).getTime(),
    );
  }

  getTeachingSession(id: string): TeachingSession | undefined {
    return this.state.teachingSessions.find((s) => s.id === id);
  }

  addTeachingSession(session: TeachingSession): TeachingSession {
    this.state.teachingSessions = [session, ...this.state.teachingSessions];
    this.saveToDisk();
    return session;
  }

  updateTeachingSession(
    id: string,
    updater: (session: TeachingSession) => TeachingSession,
  ): TeachingSession | undefined {
    const idx = this.state.teachingSessions.findIndex((s) => s.id === id);
    if (idx === -1) return undefined;
    const updated = updater(this.state.teachingSessions[idx]);
    this.state.teachingSessions[idx] = updated;
    this.saveToDisk();
    return updated;
  }

  listLocalJobs(): LocalFinetuneJob[] {
    return [...this.state.localJobs].sort(
      (a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime(),
    );
  }

  getLocalJob(id: string): LocalFinetuneJob | undefined {
    return this.state.localJobs.find((j) => j.id === id);
  }

  addLocalJob(job: LocalFinetuneJob): LocalFinetuneJob {
    this.state.localJobs = [job, ...this.state.localJobs];
    this.saveToDisk();
    return job;
  }

  updateLocalJob(
    id: string,
    updater: (job: LocalFinetuneJob) => LocalFinetuneJob,
  ): LocalFinetuneJob | undefined {
    const idx = this.state.localJobs.findIndex((j) => j.id === id);
    if (idx === -1) return undefined;
    const updated = updater(this.state.localJobs[idx]);
    this.state.localJobs[idx] = updated;
    this.saveToDisk();
    return updated;
  }
}

export const jobStore = new JobStore();
