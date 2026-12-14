export type JobStatus = 'PENDING' | 'RUNNING' | 'SUCCEEDED' | 'FAILED' | 'CANCELLED';

export type VertexJobType = 'CustomContainerTrainingJob' | 'CustomPythonPackageTrainingJob';

export type ScriptMode = 'template' | 'custom' | 'none';

export type LogSeverity = 'INFO' | 'WARNING' | 'ERROR';

export type TrainingObjective = 'SFT' | 'DPO' | 'DISTILLATION';

export type LrSchedulerType = 'cosine' | 'linear' | 'constant_with_warmup';

export interface LogEntry {
  timestamp: string;
  severity: LogSeverity;
  step: string;
  message: string;
}

export interface LossCheckpoint {
  step: number;
  epoch: number;
  trainLoss: number;
  evalLoss: number;
}

export interface TrainingHyperparameters {
  epochs: number;
  learningRate: number;
  batchSize: number;
  warmupRatio?: number;
  loraRank?: number;
  lrScheduler?: LrSchedulerType;
  weightDecay?: number;
  gradientAccumulationSteps?: number;
  maxSeqLength?: number;
  dpoBeta?: number;
}

export interface TrainingJobConfig {
  displayName: string;
  projectId: string;
  region: string;
  baseModel: string;
  trainingObjective?: TrainingObjective;
  sourceSessionId?: string;
  sourceSessionTitle?: string;
  jobType: VertexJobType;
  containerImageUri: string;
  pythonPackageUri?: string;
  pythonModuleName?: string;
  datasetUri: string;
  outputModelUri: string;
  machineType: string;
  acceleratorType: string;
  acceleratorCount: number;
  hyperparameters: TrainingHyperparameters;
  scriptMode: ScriptMode;
  scriptTemplateId?: string;
  scriptName?: string;
  trainingScript?: string;
}

export interface TrainingJob extends TrainingJobConfig {
  id: string;
  vertexResourceName: string;
  status: JobStatus;
  executionMode: 'vertex-live' | 'staging-preview';
  createdAt: string;
  updatedAt: string;
  completedAt?: string;
  progress: number;
  currentEpoch: number;
  trainingLoss?: number;
  evalLoss?: number;
  lossHistory?: LossCheckpoint[];
  estimatedHourlyUsd: number;
  modelRegistryUrl: string;
  vertexJobUrl: string;
  errorMessage?: string;
  logs: LogEntry[];
}

export interface TrainingScriptTemplate {
  id: string;
  name: string;
  category: 'LoRA / PEFT' | 'DPO Alignment' | 'Distillation' | 'Supervised Tuning' | 'Full SFT' | 'Custom Container';
  framework: string;
  compatibleModels: string[];
  description: string;
  recommendedJobType: VertexJobType;
  defaultContainerUri: string;
  code: string;
  isCustom?: boolean;
  createdAt?: string;
}

export interface StagedDatasetResult {
  fileName: string;
  gcsUri: string;
  lineCount: number;
  estimatedTokens: number;
  fileSizeBytes: number;
  sampleFields: string[];
  stagedToGcs: boolean;
  uploadedAt: string;
}

export interface CloudConnectionStatus {
  vertexAiConfigured: boolean;
  geminiConfigured?: boolean;
  authSource: 'service-account-json' | 'adc-file' | 'unconfigured';
  defaultProjectId: string;
  defaultRegion: string;
}

export interface BaseModelOption {
  id: string;
  label: string;
  family: string;
  parameters: string;
  paramBillions: number;
  recommendedMachine: string;
  recommendedAccelerator: string;
  defaultContainerUri: string;
  notes: string;
}

export interface MachineOption {
  id: string;
  vcpus: number;
  memoryGb: number;
  hourlyUsd: number;
  tier: string;
}

export interface AcceleratorOption {
  id: string;
  label: string;
  vramGb: number;
  hourlyUsd: number;
}

// Teacher-Student LLM Distillation Types
export type TeachingStrategy =
  | 'socratic-coaching'
  | 'cot-distillation'
  | 'adversarial-redteam'
  | 'dpo-preference-mining';

export type DifficultyTier = 'Foundation' | 'Intermediate' | 'Adversarial';

export type DistillationExportFormat = 'sft' | 'dpo';

export interface RubricScores {
  accuracy: number;
  reasoningDepth: number;
  constraintAdherence: number;
  clarity: number;
}

export interface TeachingLesson {
  id: string;
  lessonNumber: number;
  difficulty: DifficultyTier;
  topicTag: string;
  challengePrompt: string;
  rubricCriteria: string[];
  studentInitialResponse: string;
  initialScore: number;
  initialRubric: RubricScores;
  teacherDiagnosis: string;
  teacherCoachingFeedback: string;
  studentRevisedResponse: string;
  teacherReasoningTrace: string;
  revisedScore: number;
  revisedRubric: RubricScores;
  masteryGain: number;
  acceptedForTraining: boolean;
  createdAt: string;
}

export interface TeachingSession {
  id: string;
  title: string;
  domainObjective: string;
  teacherModel: string;
  studentModel: string;
  targetVertexBaseModel: string;
  strategy: TeachingStrategy;
  minAcceptanceScore: number;
  createdAt: string;
  updatedAt: string;
  stagedDatasetUri?: string;
  stagedFormat?: DistillationExportFormat;
  lessons: TeachingLesson[];
}

export const TEACHER_MODELS = [
  {
    id: 'gemini-4-hydrogen',
    label: 'Gemini 4 Flash (gemini-4-hydrogen)',
    notes: 'High-speed frontier teacher for Socratic coaching, rubric grading, and reasoning distillation.',
  },
] as const;

export const STUDENT_PROXY_MODELS = [
  {
    id: 'gemini-3.5-flash-lite',
    label: 'Gemini Flash Lite Student Proxy (gemini-3.5-flash-lite)',
    notes: 'Compact low-latency student simulator that surfaces realistic reasoning gaps for distillation.',
  },
] as const;

export const TEACHING_STRATEGIES: {
  id: TeachingStrategy;
  label: string;
  summary: string;
  recommendedObjective: TrainingObjective;
}[] = [
  {
    id: 'socratic-coaching',
    label: 'Socratic Coaching Loop',
    summary: 'Teacher diagnoses flaws without revealing the answer, guiding the student to self-correct.',
    recommendedObjective: 'SFT',
  },
  {
    id: 'cot-distillation',
    label: 'Chain-of-Thought Distillation',
    summary: 'Extracts verified step-by-step reasoning rationales so smaller student models learn how to think.',
    recommendedObjective: 'DISTILLATION',
  },
  {
    id: 'dpo-preference-mining',
    label: 'DPO Preference Mining',
    summary: 'Pairs the student’s flawed first attempt (rejected) against its teacher-refined revision (chosen).',
    recommendedObjective: 'DPO',
  },
  {
    id: 'adversarial-redteam',
    label: 'Adversarial Edge-Case Drilling',
    summary: 'Teacher targets edge cases, policy traps, and subtle constraints to harden reliability.',
    recommendedObjective: 'DPO',
  },
];

export const GCP_REGIONS = [
  { id: 'us-central1', label: 'us-central1 (Iowa)' },
  { id: 'us-east4', label: 'us-east4 (Northern Virginia)' },
  { id: 'us-west1', label: 'us-west1 (Oregon)' },
  { id: 'europe-west4', label: 'europe-west4 (Netherlands)' },
  { id: 'europe-west1', label: 'europe-west1 (Belgium)' },
  { id: 'asia-northeast1', label: 'asia-northeast1 (Tokyo)' },
  { id: 'asia-southeast1', label: 'asia-southeast1 (Singapore)' },
] as const;

export const BASE_MODELS: BaseModelOption[] = [
  {
    id: 'gemma-2-9b-it',
    label: 'Gemma 2 9B Instruct (gemma-2-9b-it)',
    family: 'Gemma',
    parameters: '9B',
    paramBillions: 9,
    recommendedMachine: 'g2-standard-12',
    recommendedAccelerator: 'NVIDIA_L4',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    notes: 'Balanced quality and single-node L4/A100 efficiency for LoRA SFT & DPO.',
  },
  {
    id: 'gemma-2-2b-it',
    label: 'Gemma 2 2B Instruct (gemma-2-2b-it)',
    family: 'Gemma',
    parameters: '2B',
    paramBillions: 2,
    recommendedMachine: 'n1-standard-4',
    recommendedAccelerator: 'NVIDIA_TESLA_T4',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    notes: 'Ideal compact student target for Teacher-Student knowledge distillation.',
  },
  {
    id: 'gemma-2-27b-it',
    label: 'Gemma 2 27B Instruct (gemma-2-27b-it)',
    family: 'Gemma',
    parameters: '27B',
    paramBillions: 27,
    recommendedMachine: 'a2-highgpu-1g',
    recommendedAccelerator: 'NVIDIA_A100_80GB',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    notes: 'High-capacity instruction tuning; requires A100 80GB or multi-GPU.',
  },
  {
    id: 'text-bison@002',
    label: 'PaLM 2 Text Bison (text-bison@002)',
    family: 'Vertex Foundation',
    parameters: 'Managed',
    paramBillions: 8,
    recommendedMachine: 'n1-standard-8',
    recommendedAccelerator: 'NVIDIA_TESLA_T4',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/tf-gpu.2-15.py310:latest',
    notes: 'Legacy Vertex AI supervised adapter tuning pipeline target.',
  },
  {
    id: 'gemini-4-hydrogen',
    label: 'Gemini 4 Flash (gemini-4-hydrogen)',
    family: 'Gemini',
    parameters: 'Managed',
    paramBillions: 12,
    recommendedMachine: 'n1-standard-8',
    recommendedAccelerator: 'NVIDIA_L4',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    notes: 'Supervised tuning orchestrator via Vertex AI SDK.',
  },
  {
    id: 'llama-3.1-8b-instruct',
    label: 'Llama 3.1 8B Instruct (Model Garden)',
    family: 'Model Garden',
    parameters: '8B',
    paramBillions: 8,
    recommendedMachine: 'g2-standard-12',
    recommendedAccelerator: 'NVIDIA_L4',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    notes: 'Open-weights student model deployed from Vertex AI Model Garden.',
  },
];

export const MACHINE_TYPES: MachineOption[] = [
  { id: 'n1-standard-4', vcpus: 4, memoryGb: 15, hourlyUsd: 0.19, tier: 'General Purpose' },
  { id: 'n1-standard-8', vcpus: 8, memoryGb: 30, hourlyUsd: 0.38, tier: 'General Purpose' },
  { id: 'g2-standard-4', vcpus: 4, memoryGb: 16, hourlyUsd: 0.28, tier: 'GPU Optimized' },
  { id: 'g2-standard-12', vcpus: 12, memoryGb: 48, hourlyUsd: 0.72, tier: 'GPU Optimized' },
  { id: 'a2-highgpu-1g', vcpus: 12, memoryGb: 85, hourlyUsd: 1.15, tier: 'Accelerator Optimized' },
  { id: 'a2-ultragpu-1g', vcpus: 12, memoryGb: 170, hourlyUsd: 1.65, tier: 'Accelerator Optimized' },
  { id: 'a3-highgpu-8g', vcpus: 208, memoryGb: 1872, hourlyUsd: 12.8, tier: 'Ultra Scale' },
];

export const ACCELERATOR_TYPES: AcceleratorOption[] = [
  { id: 'NVIDIA_TESLA_T4', label: 'NVIDIA Tesla T4 (16 GB)', vramGb: 16, hourlyUsd: 0.35 },
  { id: 'NVIDIA_L4', label: 'NVIDIA L4 (24 GB)', vramGb: 24, hourlyUsd: 0.65 },
  { id: 'NVIDIA_TESLA_V100', label: 'NVIDIA Tesla V100 (16 GB)', vramGb: 16, hourlyUsd: 2.48 },
  { id: 'NVIDIA_TESLA_A100', label: 'NVIDIA A100 (40 GB)', vramGb: 40, hourlyUsd: 2.93 },
  { id: 'NVIDIA_A100_80GB', label: 'NVIDIA A100 (80 GB)', vramGb: 80, hourlyUsd: 3.93 },
  { id: 'NVIDIA_H100_80GB', label: 'NVIDIA H100 (80 GB)', vramGb: 80, hourlyUsd: 8.75 },
  { id: 'ACCELERATOR_TYPE_UNSPECIFIED', label: 'None (CPU Only)', vramGb: 0, hourlyUsd: 0 },
];
