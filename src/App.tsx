import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Code2,
  Cpu,
  GraduationCap,
  HardDrive,
  Layers,
  Menu,
  Plus,
  ShieldCheck,
  X,
} from 'lucide-react';
import {
  cancelJobRequest,
  createTeachingSession,
  createTrainingJob,
  deleteCustomScript,
  fetchCloudStatus,
  fetchJobById,
  fetchJobs,
  fetchScripts,
  fetchTeachingSessions,
  runTeachingLesson,
  saveCustomScript,
  stageTeachingSessionDataset,
} from './lib/api';
import {
  BASE_MODELS,
  CloudConnectionStatus,
  DifficultyTier,
  DistillationExportFormat,
  TeachingSession,
  TeachingStrategy,
  TrainingJob,
  TrainingJobConfig,
  TrainingObjective,
  TrainingScriptTemplate,
  VertexJobType,
} from './lib/trainingTypes';
import { BUILT_IN_SCRIPT_TEMPLATES } from './lib/scriptTemplates';
import { recommendHyperparameters } from './lib/distillation';
import { JobsDashboard } from './components/JobsDashboard';
import { LaunchJobView } from './components/LaunchJobView';
import { JobDetailView } from './components/JobDetailView';
import { ScriptsLibraryView } from './components/ScriptsLibraryView';
import { TeachingStudioView } from './components/TeachingStudioView';
import { LocalFineTuningView } from './components/LocalFineTuningView';

type ConsoleView = 'jobs' | 'launch' | 'local-finetune' | 'teaching' | 'detail' | 'scripts';

export default function App() {
  const [activeView, setActiveView] = useState<ConsoleView>('jobs');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [cloudStatus, setCloudStatus] = useState<CloudConnectionStatus>({
    vertexAiConfigured: false,
    geminiConfigured: false,
    authSource: 'unconfigured',
    defaultProjectId: 'vertex-ml-prod-4029',
    defaultRegion: 'us-central1',
  });

  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [jobsLoading, setJobsLoading] = useState(true);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);

  const [builtInScripts, setBuiltInScripts] = useState<TrainingScriptTemplate[]>(
    BUILT_IN_SCRIPT_TEMPLATES,
  );
  const [customScripts, setCustomScripts] = useState<TrainingScriptTemplate[]>([]);
  const [launchDraft, setLaunchDraft] = useState<Partial<TrainingJobConfig> | null>(null);

  const [teachingSessions, setTeachingSessions] = useState<TeachingSession[]>([]);
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);

  const allScripts = useMemo(
    () => [...customScripts, ...builtInScripts],
    [customScripts, builtInScripts],
  );

  const selectedJob = useMemo(
    () => jobs.find((j) => j.id === selectedJobId) || null,
    [jobs, selectedJobId],
  );

  const loadJobs = useCallback(async (silent = false) => {
    if (!silent) setJobsLoading(true);
    try {
      const list = await fetchJobs();
      setJobs(list);
      setJobsError(null);
    } catch (err) {
      setJobsError(err instanceof Error ? err.message : 'Unable to load training jobs.');
    } finally {
      setJobsLoading(false);
    }
  }, []);

  const loadInitialData = useCallback(async () => {
    await Promise.all([
      fetchCloudStatus()
        .then((status) => setCloudStatus(status))
        .catch(() => {}),
      fetchScripts()
        .then(({ builtIn, custom }) => {
          setBuiltInScripts(builtIn);
          setCustomScripts(custom);
        })
        .catch(() => {}),
      fetchTeachingSessions()
        .then((sessions) => {
          setTeachingSessions(sessions);
          if (sessions.length > 0) {
            setSelectedSessionId((prev) => prev || sessions[0].id);
          }
        })
        .catch(() => {}),
      loadJobs(false),
    ]);
  }, [loadJobs]);

  useEffect(() => {
    loadInitialData();
  }, [loadInitialData]);

  // Poll active jobs so status transitions and logs update smoothly
  const hasActiveJobs = useMemo(
    () => jobs.some((j) => j.status === 'PENDING' || j.status === 'RUNNING'),
    [jobs],
  );

  useEffect(() => {
    if (!hasActiveJobs) return;
    const timer = window.setInterval(() => {
      loadJobs(true);
    }, 3000);
    return () => window.clearInterval(timer);
  }, [hasActiveJobs, loadJobs]);

  async function handleSelectJob(jobId: string) {
    setSelectedJobId(jobId);
    setActiveView('detail');
    setMobileMenuOpen(false);
    try {
      const fresh = await fetchJobById(jobId);
      setJobs((prev) => prev.map((j) => (j.id === fresh.id ? fresh : j)));
    } catch {
      // Keep existing job snapshot visible if refresh fails
    }
  }

  async function handleSubmitJob(config: TrainingJobConfig) {
    const created = await createTrainingJob(config);
    setJobs((prev) => [created, ...prev.filter((j) => j.id !== created.id)]);
    setLaunchDraft(null);
    setSelectedJobId(created.id);
    setActiveView('detail');
  }

  async function handleCancelJob(jobId: string) {
    const updated = await cancelJobRequest(jobId);
    setJobs((prev) => prev.map((j) => (j.id === updated.id ? updated : j)));
  }

  function handleCloneJob(config: TrainingJobConfig) {
    setLaunchDraft({
      ...config,
      displayName: `${config.displayName}-copy`,
    });
    setActiveView('launch');
  }

  function handleUseScriptInNewJob(script: TrainingScriptTemplate) {
    const objective: TrainingObjective =
      script.category === 'DPO Alignment'
        ? 'DPO'
        : script.category === 'Distillation'
          ? 'DISTILLATION'
          : 'SFT';

    setLaunchDraft({
      jobType: script.recommendedJobType,
      containerImageUri: script.defaultContainerUri,
      baseModel: script.compatibleModels[0] || 'gemma-2-9b-it',
      trainingObjective: objective,
      scriptMode: script.isCustom ? 'custom' : 'template',
      scriptTemplateId: script.isCustom ? undefined : script.id,
      scriptName: script.name,
      trainingScript: script.code,
    });
    setActiveView('launch');
  }

  async function handleSaveCustomScript(payload: {
    name: string;
    category: TrainingScriptTemplate['category'];
    framework: string;
    description: string;
    recommendedJobType: VertexJobType;
    defaultContainerUri: string;
    compatibleModels: string[];
    code: string;
  }) {
    const saved = await saveCustomScript(payload);
    setCustomScripts((prev) => [saved, ...prev]);
    return saved;
  }

  async function handleDeleteCustomScript(id: string) {
    await deleteCustomScript(id);
    setCustomScripts((prev) => prev.filter((s) => s.id !== id));
  }

  async function handleCreateTeachingSession(payload: {
    title: string;
    domainObjective: string;
    teacherModel: 'gemini-4-hydrogen';
    studentModel: 'gemini-3.5-flash-lite';
    targetVertexBaseModel: string;
    strategy: TeachingStrategy;
    minAcceptanceScore: number;
  }) {
    const created = await createTeachingSession(payload);
    setTeachingSessions((prev) => [created, ...prev]);
    setSelectedSessionId(created.id);
    return created;
  }

  async function handleRunTeachingLesson(
    sessionId: string,
    payload: { difficulty?: DifficultyTier; customPrompt?: string },
  ) {
    const { session } = await runTeachingLesson(sessionId, payload);
    setTeachingSessions((prev) => prev.map((s) => (s.id === session.id ? session : s)));
    return session;
  }

  async function handleStageAndLaunchFromTeaching(params: {
    session: TeachingSession;
    format: DistillationExportFormat;
    includeReasoningTrace: boolean;
    targetBucketUri: string;
  }) {
    const { dataset, session: updatedSession } = await stageTeachingSessionDataset(
      params.session.id,
      {
        format: params.format,
        includeReasoningTrace: params.includeReasoningTrace,
        targetBucketUri: params.targetBucketUri,
      },
    );

    setTeachingSessions((prev) =>
      prev.map((s) => (s.id === updatedSession.id ? updatedSession : s)),
    );

    const objective: TrainingObjective = params.format === 'dpo' ? 'DPO' : 'DISTILLATION';
    const baseModelId = updatedSession.targetVertexBaseModel || 'gemma-2-2b-it';
    const baseModelMeta = BASE_MODELS.find((m) => m.id === baseModelId);
    const recommended = recommendHyperparameters(baseModelId, objective);
    const matchingScriptId =
      objective === 'DPO' ? 'trl-dpo-alignment' : 'cot-teacher-distillation';
    const slug = updatedSession.title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 32);

    setLaunchDraft({
      displayName: `${baseModelId}-${objective.toLowerCase()}-${slug || 'distill'}`,
      projectId: cloudStatus.defaultProjectId,
      region: cloudStatus.defaultRegion,
      baseModel: baseModelId,
      trainingObjective: objective,
      sourceSessionId: updatedSession.id,
      sourceSessionTitle: updatedSession.title,
      jobType: 'CustomContainerTrainingJob',
      containerImageUri:
        baseModelMeta?.defaultContainerUri ||
        'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
      datasetUri: dataset.gcsUri,
      outputModelUri: `gs://vertex-ml-models-4029/${baseModelId}-${objective.toLowerCase()}`,
      machineType: baseModelMeta?.recommendedMachine || 'g2-standard-12',
      acceleratorType: baseModelMeta?.recommendedAccelerator || 'NVIDIA_L4',
      acceleratorCount: 1,
      hyperparameters: {
        epochs: recommended.epochs,
        learningRate: recommended.learningRate,
        batchSize: recommended.batchSize,
        loraRank: recommended.loraRank,
        lrScheduler: recommended.lrScheduler,
        gradientAccumulationSteps: recommended.gradientAccumulationSteps,
        maxSeqLength: recommended.maxSeqLength,
        dpoBeta: recommended.dpoBeta,
      },
      scriptMode: 'template',
      scriptTemplateId: matchingScriptId,
    });

    setActiveView('launch');
    return dataset;
  }

  function navigateTo(view: ConsoleView) {
    if (view === 'launch' && activeView !== 'launch') {
      setLaunchDraft(null);
    }
    setActiveView(view);
    setMobileMenuOpen(false);
  }

  const currentBreadcrumb =
    activeView === 'jobs'
      ? 'Fine-Tuning Jobs'
      : activeView === 'launch'
        ? 'New Training Job'
        : activeView === 'local-finetune'
          ? 'On-Device Fine-Tuning'
          : activeView === 'teaching'
            ? 'LLM Teaching Studio'
            : activeView === 'scripts'
              ? 'Training Scripts'
              : selectedJob?.displayName || 'Job Details';

  const navItems: { id: ConsoleView; label: string; Icon: typeof Layers }[] = [
    { id: 'jobs', label: 'Training Jobs', Icon: Layers },
    { id: 'launch', label: 'Launch Job', Icon: Cpu },
    { id: 'local-finetune', label: 'Fine-Tuning', Icon: HardDrive },
    { id: 'teaching', label: 'Teaching Studio', Icon: GraduationCap },
    { id: 'scripts', label: 'Training Scripts', Icon: Code2 },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/40 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Sidebar Navigation (256px) */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 bg-white border-r border-slate-200 flex flex-col transition-transform duration-200 lg:sticky lg:top-0 lg:h-screen lg:shrink-0 lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="h-16 px-5 border-b border-slate-200 flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => navigateTo('jobs')}
            className="flex items-center gap-2.5 text-left whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-blue-600 rounded"
          >
            <svg
              className="h-6 w-6 text-blue-600 shrink-0"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              aria-hidden="true"
            >
              <path d="M12 3L4 7.5v9L12 21l8-4.5v-9L12 3z" />
              <path d="M12 12l8-4.5M12 12v9M12 12L4 7.5" />
            </svg>
            <span className="font-display text-base font-semibold tracking-tight text-slate-900">
              Vertex LLM Console
            </span>
          </button>

          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close navigation menu"
            className="p-1.5 text-slate-500 hover:text-slate-900 lg:hidden"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        <nav aria-label="Primary" className="flex-1 p-3 space-y-1">
          {navItems.map(({ id, label, Icon }) => {
            const isCurrent =
              activeView === id || (id === 'jobs' && activeView === 'detail');
            return (
              <button
                key={id}
                type="button"
                onClick={() => navigateTo(id)}
                aria-current={isCurrent ? 'page' : undefined}
                className={`w-full flex items-center gap-2.5 px-3 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap ${
                  isCurrent
                    ? 'bg-blue-50 text-blue-700'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>

        {/* Server-Side Credentials Context (factual, no fake telemetry) */}
        <div className="p-4 border-t border-slate-200 text-xs space-y-1.5">
          <div className="flex items-center gap-1.5 font-medium text-slate-800">
            <ShieldCheck className="h-4 w-4 text-slate-500 shrink-0" aria-hidden="true" />
            <span>
              {cloudStatus.vertexAiConfigured
                ? 'Vertex AI Live Credentials'
                : 'Staging Preview Mode'}
            </span>
          </div>
          <p className="text-slate-500 leading-relaxed">
            {cloudStatus.vertexAiConfigured
              ? `Authenticated server-side (${cloudStatus.authSource === 'adc-file' ? 'ADC file' : 'Service Account Secret'}).`
              : 'Add GCP_SERVICE_ACCOUNT_JSON or ADC in Secrets to dispatch live Vertex AI jobs.'}
          </p>
        </div>
      </aside>

      {/* Main Workspace Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar Contract: Breadcrumb trail left + 1 Primary Action right */}
        <header className="h-16 bg-white border-b border-slate-200 px-4 sm:px-8 flex items-center justify-between gap-4 sticky top-0 z-20">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="p-2 -ml-2 text-slate-600 hover:text-slate-900 lg:hidden"
            >
              <Menu className="h-5 w-5" aria-hidden="true" />
            </button>

            <nav aria-label="Breadcrumb" className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-slate-400 hidden sm:inline whitespace-nowrap">
                Vertex AI
              </span>
              <span className="text-slate-300 hidden sm:inline" aria-hidden="true">
                /
              </span>
              <button
                type="button"
                onClick={() => navigateTo('jobs')}
                className="text-slate-500 hover:text-slate-900 transition-colors whitespace-nowrap"
              >
                LLM Training
              </button>
              <span className="text-slate-300" aria-hidden="true">
                /
              </span>
              <span className="font-medium text-slate-900 truncate">
                {currentBreadcrumb}
              </span>
            </nav>
          </div>

          <div className="shrink-0">
            {activeView !== 'launch' ? (
              <button
                type="button"
                onClick={() => navigateTo('launch')}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs sm:text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-lg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 transition-colors whitespace-nowrap shrink-0"
              >
                <Plus className="h-4 w-4" aria-hidden="true" />
                <span>New Training Job</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => navigateTo('jobs')}
                className="px-4 py-2 text-xs sm:text-sm font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                View All Jobs
              </button>
            )}
          </div>
        </header>

        {/* Main Viewport */}
        <main className="flex-1 w-full max-w-6xl mx-auto px-4 sm:px-8 py-6">
          {activeView === 'jobs' && (
            <JobsDashboard
              jobs={jobs}
              loading={jobsLoading}
              error={jobsError}
              onRefresh={() => loadJobs(false)}
              onSelectJob={handleSelectJob}
              onLaunchNew={() => navigateTo('launch')}
            />
          )}

          {activeView === 'launch' && (
            <LaunchJobView
              defaultProjectId={cloudStatus.defaultProjectId}
              defaultRegion={cloudStatus.defaultRegion}
              scripts={allScripts}
              initialDraft={launchDraft}
              onSubmitJob={handleSubmitJob}
              onSaveCustomScript={handleSaveCustomScript}
              onCancel={() => navigateTo('jobs')}
            />
          )}

          {activeView === 'local-finetune' && (
            <LocalFineTuningView
              defaultBucketPrefix="gs://vertex-ml-datasets-4029/personal-corpus"
              onStageCorpusToVertex={({ gcsUri, runName }) => {
                setLaunchDraft({
                  displayName: `${runName.slice(0, 48)}-cloud`,
                  projectId: cloudStatus.defaultProjectId,
                  region: cloudStatus.defaultRegion,
                  baseModel: 'gemma-2-9b-it',
                  trainingObjective: 'SFT',
                  datasetUri: gcsUri,
                  outputModelUri: `gs://vertex-ml-models-4029/${runName.slice(0, 40)}`,
                });
                setActiveView('launch');
              }}
            />
          )}

          {activeView === 'teaching' && (
            <TeachingStudioView
              sessions={teachingSessions}
              selectedSessionId={selectedSessionId}
              geminiConfigured={Boolean(cloudStatus.geminiConfigured)}
              onSelectSession={setSelectedSessionId}
              onCreateSession={handleCreateTeachingSession}
              onRunLesson={handleRunTeachingLesson}
              onStageAndLaunch={handleStageAndLaunchFromTeaching}
            />
          )}

          {activeView === 'detail' && selectedJob && (
            <JobDetailView
              job={selectedJob}
              onBack={() => navigateTo('jobs')}
              onRefresh={() => handleSelectJob(selectedJob.id)}
              onCancelJob={handleCancelJob}
              onCloneJob={handleCloneJob}
              onOpenTeachingSession={(sessionId) => {
                setSelectedSessionId(sessionId);
                setActiveView('teaching');
              }}
            />
          )}

          {activeView === 'scripts' && (
            <ScriptsLibraryView
              scripts={allScripts}
              onUseScript={handleUseScriptInNewJob}
              onCreateScript={handleSaveCustomScript}
              onDeleteScript={handleDeleteCustomScript}
            />
          )}
        </main>
      </div>
    </div>
  );
}
