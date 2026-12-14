import { useMemo, useState } from 'react';
import {
  ArrowLeft,
  ArrowUpRight,
  Copy,
  CopyCheck,
  Download,
  GraduationCap,
  RefreshCw,
  Square,
  Terminal,
} from 'lucide-react';
import { LogSeverity, TrainingJob, TrainingJobConfig } from '../lib/trainingTypes';
import { generateVertexPythonSdkSnippet } from '../lib/scriptTemplates';
import { buildVertexCustomJobSpec } from '../lib/validation';
import { StatusIndicator } from './StatusIndicator';
import { LossCurveChart } from './LossCurveChart';

interface JobDetailViewProps {
  job: TrainingJob;
  onBack: () => void;
  onRefresh: () => void;
  onCancelJob: (jobId: string) => Promise<void>;
  onCloneJob: (config: TrainingJobConfig) => void;
  onOpenTeachingSession?: (sessionId: string) => void;
}

type DetailTab = 'logs' | 'script' | 'sdk';

export function JobDetailView({
  job,
  onBack,
  onRefresh,
  onCancelJob,
  onCloneJob,
  onOpenTeachingSession,
}: JobDetailViewProps) {
  const [activeTab, setActiveTab] = useState<DetailTab>('logs');
  const [severityFilter, setSeverityFilter] = useState<'ALL' | LogSeverity>('ALL');
  const [logSearch, setLogSearch] = useState('');
  const [cancelling, setCancelling] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const filteredLogs = useMemo(() => {
    const q = logSearch.trim().toLowerCase();
    return job.logs.filter((entry) => {
      if (severityFilter !== 'ALL' && entry.severity !== severityFilter) {
        return false;
      }
      if (!q) return true;
      return (
        entry.message.toLowerCase().includes(q) ||
        entry.step.toLowerCase().includes(q)
      );
    });
  }, [job.logs, severityFilter, logSearch]);

  const pythonSdkSnippet = useMemo(() => generateVertexPythonSdkSnippet(job), [job]);
  const vertexPayloadJson = useMemo(
    () => JSON.stringify(buildVertexCustomJobSpec(job), null, 2),
    [job],
  );

  async function handleCancel() {
    setCancelling(true);
    try {
      await onCancelJob(job.id);
    } finally {
      setCancelling(false);
    }
  }

  function handleCopy(key: string, text: string) {
    navigator.clipboard.writeText(text).catch(() => {});
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1800);
  }

  function handleDownloadLogs() {
    const lines = job.logs.map(
      (l) => `${l.timestamp} [${l.severity}] [${l.step}] ${l.message}`,
    );
    const blob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${job.displayName}-logs.log`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const isActive = job.status === 'PENDING' || job.status === 'RUNNING';

  return (
    <div className="space-y-6">
      {/* Back navigation + Job Header */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
        <div>
          <button
            type="button"
            onClick={onBack}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 mb-2 transition-colors"
          >
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Back to Fine-Tuning Jobs</span>
          </button>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
              {job.displayName}
            </h1>
            <StatusIndicator status={job.status} />
          </div>
          <p className="mt-1 text-xs font-mono text-slate-500 break-all">
            {job.vertexResourceName}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          {job.status === 'SUCCEEDED' && (
            <a
              href={job.modelRegistryUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-white bg-emerald-700 hover:bg-emerald-800 rounded-lg transition-colors whitespace-nowrap"
            >
              <span>Evaluate in Model Registry</span>
              <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
            </a>
          )}

          <a
            href={job.vertexJobUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap"
          >
            <span>Vertex AI Console</span>
            <ArrowUpRight className="h-4 w-4 text-slate-400" aria-hidden="true" />
          </a>

          <button
            type="button"
            onClick={() => onCloneJob(job)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap"
          >
            <Copy className="h-4 w-4 text-slate-400" aria-hidden="true" />
            <span>Clone Config</span>
          </button>

          {isActive && (
            <button
              type="button"
              onClick={handleCancel}
              disabled={cancelling}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-sm font-medium text-red-700 bg-white border border-red-200 hover:bg-red-50 rounded-lg transition-colors whitespace-nowrap disabled:opacity-50"
            >
              <Square className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{cancelling ? 'Cancelling...' : 'Cancel Job'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Completion or Error Banner */}
      {job.status === 'SUCCEEDED' && (
        <div className="p-4 bg-emerald-50 border border-emerald-200 rounded-lg flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div className="text-sm text-emerald-900">
            <span className="font-semibold">Model artifacts exported.</span> Fine-tuned weights are stored at{' '}
            <code className="font-mono text-xs">{job.outputModelUri}</code> and ready for evaluation.
          </div>
          <a
            href={job.modelRegistryUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-800 hover:text-emerald-950 whitespace-nowrap"
          >
            <span>Open Vertex AI Model Registry</span>
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
        </div>
      )}

      {job.errorMessage && (
        <div role="alert" className="p-4 bg-red-50 border border-red-200 rounded-lg text-sm text-red-900">
          <span className="font-semibold">Failure diagnostic: </span>
          {job.errorMessage}
        </div>
      )}

      {/* Configuration & Metrics Summary Grid */}
      <div className="bg-white border border-slate-200 rounded-lg divide-y divide-slate-200">
        <div className="grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
          <div className="p-4">
            <div className="text-xs text-slate-500">Progress</div>
            <div className="mt-1.5 flex items-baseline gap-2">
              <span className="text-xl font-semibold font-mono tabular-nums text-slate-900">
                {job.progress}%
              </span>
              <span className="text-xs text-slate-500 font-mono tabular-nums">
                Epoch {job.currentEpoch}/{job.hyperparameters.epochs}
              </span>
            </div>
            <div className="mt-2 h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${
                  job.status === 'FAILED'
                    ? 'bg-red-600'
                    : job.status === 'SUCCEEDED'
                      ? 'bg-emerald-600'
                      : 'bg-blue-600'
                }`}
                style={{ width: `${job.progress}%` }}
              />
            </div>
          </div>

          <div className="p-4">
            <div className="text-xs text-slate-500">Training / Eval Loss</div>
            <div className="mt-1.5 text-xl font-semibold font-mono tabular-nums text-slate-900">
              {job.trainingLoss !== undefined ? job.trainingLoss.toFixed(3) : '—'}
              <span className="text-sm font-normal text-slate-400"> / </span>
              <span className="text-base font-medium text-slate-600">
                {job.evalLoss !== undefined ? job.evalLoss.toFixed(3) : '—'}
              </span>
            </div>
            <div className="mt-1 text-xs text-slate-500">Latest logged checkpoint</div>
          </div>

          <div className="p-4">
            <div className="text-xs text-slate-500">Compute Allocation</div>
            <div className="mt-1.5 text-sm font-semibold font-mono text-slate-900">
              {job.machineType}
            </div>
            <div className="mt-1 text-xs text-slate-600">
              {job.acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED'
                ? 'No GPU accelerator'
                : `${job.acceleratorCount}x ${job.acceleratorType}`}{' '}
              · ${job.estimatedHourlyUsd.toFixed(2)}/hr
            </div>
          </div>

          <div className="p-4">
            <div className="text-xs text-slate-500">Hyperparameters</div>
            <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-800 space-y-0.5">
              <div>LR: {job.hyperparameters.learningRate} · Batch: {job.hyperparameters.batchSize}</div>
              <div>
                Epochs: {job.hyperparameters.epochs}
                {job.hyperparameters.loraRank ? ` · LoRA r=${job.hyperparameters.loraRank}` : ''}
              </div>
            </div>
          </div>
        </div>

        <dl className="p-5 grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-3 text-xs">
          <div className="flex flex-col gap-0.5">
            <dt className="text-slate-500">Project & Region</dt>
            <dd className="font-mono text-slate-900">
              {job.projectId} · {job.region} · {job.executionMode === 'vertex-live' ? 'Live Vertex AI' : 'Staging Preview'}
            </dd>
          </div>
          <div className="flex flex-col gap-0.5">
            <dt className="text-slate-500">Base Model, Objective & Job Type</dt>
            <dd className="font-mono text-slate-900">
              {job.baseModel} · {job.trainingObjective || 'SFT'} · {job.jobType}
            </dd>
          </div>
          <div className="flex flex-col gap-0.5">
            <dt className="text-slate-500">Training Dataset (GCS JSONL)</dt>
            <dd className="font-mono text-slate-900 break-all">{job.datasetUri}</dd>
          </div>
          <div className="flex flex-col gap-0.5">
            <dt className="text-slate-500">Output Model Destination (GCS)</dt>
            <dd className="font-mono text-slate-900 break-all">{job.outputModelUri}</dd>
          </div>
          <div className="flex flex-col gap-0.5">
            <dt className="text-slate-500">Training Container Image</dt>
            <dd className="font-mono text-slate-900 break-all">{job.containerImageUri}</dd>
          </div>
          <div className="flex flex-col gap-0.5">
            <dt className="text-slate-500">Training Script & Lineage</dt>
            <dd className="text-slate-900 flex flex-wrap items-center gap-2">
              <span>
                {job.scriptMode === 'none'
                  ? 'Container default entrypoint'
                  : `${job.scriptName || 'Custom script'} (${job.scriptMode === 'custom' ? 'Pasted custom script' : 'Template'})`}
              </span>
              {job.sourceSessionId && onOpenTeachingSession && (
                <button
                  type="button"
                  onClick={() => onOpenTeachingSession(job.sourceSessionId!)}
                  className="inline-flex items-center gap-1 text-blue-700 hover:text-blue-900 font-medium"
                >
                  <GraduationCap className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{job.sourceSessionTitle || 'Open Teaching Session'}</span>
                </button>
              )}
            </dd>
          </div>
        </dl>

        {job.lossHistory && job.lossHistory.length > 0 && (
          <div className="p-5">
            <LossCurveChart checkpoints={job.lossHistory} />
          </div>
        )}
      </div>

      {/* Tabbed Logs / Training Script / Vertex AI SDK Viewer */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div role="tablist" aria-label="Job inspection tabs" className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg self-start">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'logs'}
              onClick={() => setActiveTab('logs')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                activeTab === 'logs' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Execution Logs ({job.logs.length})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'script'}
              onClick={() => setActiveTab('script')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                activeTab === 'script' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Training Script
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'sdk'}
              onClick={() => setActiveTab('sdk')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                activeTab === 'sdk' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Vertex AI SDK & Spec
            </button>
          </div>

          {activeTab === 'logs' && (
            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor="log-search" className="sr-only">
                Search logs
              </label>
              <input
                id="log-search"
                type="search"
                value={logSearch}
                onChange={(e) => setLogSearch(e.target.value)}
                placeholder="Filter logs..."
                className="px-2.5 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-md text-slate-900 focus:bg-white focus:border-blue-600 focus:outline-none w-44"
              />
              <select
                aria-label="Filter logs by severity"
                value={severityFilter}
                onChange={(e) => setSeverityFilter(e.target.value as 'ALL' | LogSeverity)}
                className="px-2.5 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-md text-slate-700 focus:bg-white focus:border-blue-600 focus:outline-none"
              >
                <option value="ALL">All severities</option>
                <option value="INFO">Info</option>
                <option value="WARNING">Warning</option>
                <option value="ERROR">Error</option>
              </select>
              <button
                type="button"
                onClick={onRefresh}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Refresh</span>
              </button>
              <button
                type="button"
                onClick={handleDownloadLogs}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Export</span>
              </button>
            </div>
          )}
        </div>

        {activeTab === 'logs' && (
          <div className="bg-slate-950 text-slate-100 font-mono text-xs p-4 max-h-[420px] overflow-y-auto space-y-2">
            {filteredLogs.length === 0 ? (
              <div className="py-8 text-center text-slate-400">
                No log entries match your current filter.
              </div>
            ) : (
              filteredLogs.map((entry, idx) => (
                <div
                  key={`${entry.timestamp}-${idx}`}
                  className="grid grid-cols-[auto_auto_1fr] gap-x-3 items-baseline leading-relaxed"
                >
                  <span className="text-slate-500 tabular-nums whitespace-nowrap">
                    {new Date(entry.timestamp).toLocaleTimeString([], {
                      hour12: false,
                      hour: '2-digit',
                      minute: '2-digit',
                      second: '2-digit',
                    })}
                  </span>
                  <span
                    className={`font-semibold whitespace-nowrap ${
                      entry.severity === 'ERROR'
                        ? 'text-red-400'
                        : entry.severity === 'WARNING'
                          ? 'text-amber-300'
                          : 'text-sky-400'
                    }`}
                  >
                    [{entry.step}]
                  </span>
                  <span className="text-slate-200 break-words">{entry.message}</span>
                </div>
              ))
            )}
          </div>
        )}

        {activeTab === 'script' && (
          <div className="p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs text-slate-600">
                <Terminal className="h-4 w-4 text-slate-400" aria-hidden="true" />
                <span>
                  {job.trainingScript
                    ? job.scriptName || 'Custom training script'
                    : 'No custom training script attached (container default entrypoint used).'}
                </span>
              </div>
              {job.trainingScript && (
                <button
                  type="button"
                  onClick={() => handleCopy('script', job.trainingScript || '')}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50"
                >
                  {copiedKey === 'script' ? (
                    <CopyCheck className="h-3.5 w-3.5 text-emerald-600" aria-hidden="true" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  <span>{copiedKey === 'script' ? 'Copied' : 'Copy Script'}</span>
                </button>
              )}
            </div>
            {job.trainingScript ? (
              <pre className="bg-slate-950 text-slate-100 font-mono text-xs p-4 rounded-lg overflow-x-auto max-h-[420px] leading-relaxed">
                <code>{job.trainingScript}</code>
              </pre>
            ) : (
              <div className="p-8 text-center text-sm text-slate-500 bg-slate-50 rounded-lg border border-slate-200">
                This job runs the default entrypoint packaged in <code className="font-mono text-xs">{job.containerImageUri}</code>.
              </div>
            )}
          </div>
        )}

        {activeTab === 'sdk' && (
          <div className="p-4 grid grid-cols-1 xl:grid-cols-2 gap-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold text-slate-700">
                  Vertex AI Python SDK ({job.jobType})
                </h3>
                <button
                  type="button"
                  onClick={() => handleCopy('python', pythonSdkSnippet)}
                  className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:text-blue-900"
                >
                  {copiedKey === 'python' ? 'Copied' : 'Copy Python'}
                </button>
              </div>
              <pre className="bg-slate-950 text-slate-100 font-mono text-xs p-4 rounded-lg overflow-x-auto max-h-[380px] leading-relaxed">
                <code>{pythonSdkSnippet}</code>
              </pre>
            </div>
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold text-slate-700">
                  @google-cloud/aiplatform CustomJob Payload
                </h3>
                <button
                  type="button"
                  onClick={() => handleCopy('json', vertexPayloadJson)}
                  className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:text-blue-900"
                >
                  {copiedKey === 'json' ? 'Copied' : 'Copy JSON'}
                </button>
              </div>
              <pre className="bg-slate-950 text-slate-100 font-mono text-xs p-4 rounded-lg overflow-x-auto max-h-[380px] leading-relaxed">
                <code>{vertexPayloadJson}</code>
              </pre>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
