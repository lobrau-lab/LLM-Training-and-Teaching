import {
  CloudConnectionStatus,
  DifficultyTier,
  DistillationExportFormat,
  StagedDatasetResult,
  TeachingLesson,
  TeachingSession,
  TeachingStrategy,
  TrainingJob,
  TrainingJobConfig,
  TrainingScriptTemplate,
} from './trainingTypes';
import type {
  DetectedLocalModel,
  DeviceHardwareProfile,
  LocalFinetuneConfig,
  LocalFinetuneJob,
} from './localFinetune';

async function parseJsonResponse<T>(response: Response): Promise<T> {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message =
      (data as { error?: string }).error || `Request failed with status ${response.status}`;
    const err = new Error(message) as Error & { fieldErrors?: Record<string, string> };
    if ((data as { fieldErrors?: Record<string, string> }).fieldErrors) {
      err.fieldErrors = (data as { fieldErrors?: Record<string, string> }).fieldErrors;
    }
    throw err;
  }
  return data as T;
}

export async function fetchCloudStatus(): Promise<CloudConnectionStatus> {
  const res = await fetch('/api/status');
  return parseJsonResponse<CloudConnectionStatus>(res);
}

export async function fetchJobs(): Promise<TrainingJob[]> {
  const res = await fetch('/api/jobs');
  const data = await parseJsonResponse<{ jobs: TrainingJob[] }>(res);
  return data.jobs;
}

export async function fetchJobById(id: string): Promise<TrainingJob> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(id)}`);
  const data = await parseJsonResponse<{ job: TrainingJob }>(res);
  return data.job;
}

export async function createTrainingJob(config: TrainingJobConfig): Promise<TrainingJob> {
  const res = await fetch('/api/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
  });
  const data = await parseJsonResponse<{ job: TrainingJob }>(res);
  return data.job;
}

export async function cancelJobRequest(id: string): Promise<TrainingJob> {
  const res = await fetch(`/api/jobs/${encodeURIComponent(id)}/cancel`, {
    method: 'POST',
  });
  const data = await parseJsonResponse<{ job: TrainingJob }>(res);
  return data.job;
}

export async function uploadDatasetJsonl(
  file: File,
  targetBucketUri: string,
): Promise<StagedDatasetResult> {
  const formData = new FormData();
  formData.append('dataset', file);
  formData.append('targetBucketUri', targetBucketUri);

  const res = await fetch('/api/datasets/upload', {
    method: 'POST',
    body: formData,
  });
  const data = await parseJsonResponse<{ dataset: StagedDatasetResult }>(res);
  return data.dataset;
}

export async function fetchScripts(): Promise<{
  builtIn: TrainingScriptTemplate[];
  custom: TrainingScriptTemplate[];
}> {
  const res = await fetch('/api/scripts');
  return parseJsonResponse<{
    builtIn: TrainingScriptTemplate[];
    custom: TrainingScriptTemplate[];
  }>(res);
}

export async function saveCustomScript(payload: {
  name: string;
  category: TrainingScriptTemplate['category'];
  framework: string;
  description: string;
  recommendedJobType: TrainingScriptTemplate['recommendedJobType'];
  defaultContainerUri: string;
  compatibleModels: string[];
  code: string;
}): Promise<TrainingScriptTemplate> {
  const res = await fetch('/api/scripts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonResponse<{ script: TrainingScriptTemplate }>(res);
  return data.script;
}

export async function deleteCustomScript(id: string): Promise<void> {
  const res = await fetch(`/api/scripts/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
  await parseJsonResponse<{ deleted: boolean }>(res);
}

// Teacher-Student LLM Distillation API
export async function fetchTeachingSessions(): Promise<TeachingSession[]> {
  const res = await fetch('/api/distillation/sessions');
  const data = await parseJsonResponse<{ sessions: TeachingSession[] }>(res);
  return data.sessions;
}

export async function createTeachingSession(payload: {
  title: string;
  domainObjective: string;
  teacherModel: 'gemini-4-hydrogen';
  studentModel: 'gemini-3.5-flash-lite';
  targetVertexBaseModel: string;
  strategy: TeachingStrategy;
  minAcceptanceScore: number;
}): Promise<TeachingSession> {
  const res = await fetch('/api/distillation/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonResponse<{ session: TeachingSession }>(res);
  return data.session;
}

export async function runTeachingLesson(
  sessionId: string,
  payload: {
    difficulty?: DifficultyTier;
    customPrompt?: string;
  },
): Promise<{ lesson: TeachingLesson; session: TeachingSession }> {
  const res = await fetch(`/api/distillation/sessions/${encodeURIComponent(sessionId)}/teach`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJsonResponse<{ lesson: TeachingLesson; session: TeachingSession }>(res);
}

export async function stageTeachingSessionDataset(
  sessionId: string,
  payload: {
    format: DistillationExportFormat;
    includeReasoningTrace?: boolean;
    targetBucketUri: string;
  },
): Promise<{ dataset: StagedDatasetResult; session: TeachingSession }> {
  const res = await fetch(
    `/api/distillation/sessions/${encodeURIComponent(sessionId)}/stage-dataset`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
  );
  return parseJsonResponse<{ dataset: StagedDatasetResult; session: TeachingSession }>(res);
}

// On-Device Local Model Auto-Detection & Fine-Tuning API
export async function discoverLocalDevice(customScanDir?: string): Promise<{
  hardware: DeviceHardwareProfile;
  models: DetectedLocalModel[];
  liveDiscoveredCount: number;
}> {
  const res = customScanDir
    ? await fetch('/api/local/discover', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ customScanDir }),
      })
    : await fetch('/api/local/discover');
  return parseJsonResponse<{
    hardware: DeviceHardwareProfile;
    models: DetectedLocalModel[];
    liveDiscoveredCount: number;
  }>(res);
}

export async function fetchLocalFinetuneJobs(): Promise<LocalFinetuneJob[]> {
  const res = await fetch('/api/local/jobs');
  const data = await parseJsonResponse<{ jobs: LocalFinetuneJob[] }>(res);
  return data.jobs;
}

export async function startLocalFinetuneJob(payload: {
  config: LocalFinetuneConfig;
  selectedDocCount: number;
  compiledExamples: number;
  validExamples: number;
  totalTokens: number;
  estimatedMemoryGb: number;
  availableMemoryGb: number;
}): Promise<LocalFinetuneJob> {
  const res = await fetch('/api/local/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonResponse<{ job: LocalFinetuneJob }>(res);
  return data.job;
}

export async function cancelLocalFinetuneJob(id: string): Promise<LocalFinetuneJob> {
  const res = await fetch(`/api/local/jobs/${encodeURIComponent(id)}/cancel`, {
    method: 'POST',
  });
  const data = await parseJsonResponse<{ job: LocalFinetuneJob }>(res);
  return data.job;
}

export async function stageLocalCorpusToCloud(payload: {
  runName: string;
  targetBucketUri: string;
  jsonlContent: string;
}): Promise<StagedDatasetResult> {
  const res = await fetch('/api/local/stage-cloud', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await parseJsonResponse<{ dataset: StagedDatasetResult }>(res);
  return data.dataset;
}
