import { useMemo, useState } from 'react';
import { ArrowUpRight, Plus, RefreshCw, Search } from 'lucide-react';
import { JobStatus, TrainingJob } from '../lib/trainingTypes';
import { StatusIndicator } from './StatusIndicator';

interface JobsDashboardProps {
  jobs: TrainingJob[];
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
  onSelectJob: (jobId: string) => void;
  onLaunchNew: () => void;
}

type StatusFilter = 'ALL' | JobStatus;

const FILTER_OPTIONS: { value: StatusFilter; label: string }[] = [
  { value: 'ALL', label: 'All' },
  { value: 'RUNNING', label: 'Running' },
  { value: 'SUCCEEDED', label: 'Succeeded' },
  { value: 'FAILED', label: 'Failed' },
  { value: 'CANCELLED', label: 'Cancelled' },
];

function formatRelativeTime(isoDate: string): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - new Date(isoDate).getTime()) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHours = Math.floor(diffMin / 60);
  if (diffHours < 24) return `${diffHours}h ago`;
  const diffDays = Math.floor(diffHours / 24);
  return `${diffDays}d ago`;
}

export function JobsDashboard({
  jobs,
  loading,
  error,
  onRefresh,
  onSelectJob,
  onLaunchNew,
}: JobsDashboardProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('ALL');

  const counts = useMemo(() => {
    const active = jobs.filter((j) => j.status === 'RUNNING' || j.status === 'PENDING').length;
    const succeeded = jobs.filter((j) => j.status === 'SUCCEEDED').length;
    const failed = jobs.filter((j) => j.status === 'FAILED').length;
    return { total: jobs.length, active, succeeded, failed };
  }, [jobs]);

  const filteredJobs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return jobs.filter((job) => {
      const matchesStatus =
        statusFilter === 'ALL'
          ? true
          : statusFilter === 'RUNNING'
            ? job.status === 'RUNNING' || job.status === 'PENDING'
            : job.status === statusFilter;
      if (!matchesStatus) return false;
      if (!q) return true;
      return (
        job.displayName.toLowerCase().includes(q) ||
        job.baseModel.toLowerCase().includes(q) ||
        job.region.toLowerCase().includes(q) ||
        job.projectId.toLowerCase().includes(q) ||
        job.id.toLowerCase().includes(q)
      );
    });
  }, [jobs, searchQuery, statusFilter]);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Fine-Tuning Jobs
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Monitor active Vertex AI training runs, inspect structured logs, and open completed models in Model Registry.
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="inline-flex items-center gap-2 self-start sm:self-auto px-3.5 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 transition-colors whitespace-nowrap shrink-0"
        >
          <RefreshCw className="h-4 w-4 text-slate-500" aria-hidden="true" />
          <span>Refresh Status</span>
        </button>
      </div>

      {/* Single-elevation Summary Metrics Strip */}
      <div className="bg-slate-200 border border-slate-200 rounded-lg overflow-hidden grid grid-cols-2 lg:grid-cols-4 gap-px">
        <div className="p-4 sm:p-5 bg-white">
          <div className="text-xs font-medium text-slate-500">Total Submitted Jobs</div>
          <div className="mt-2 text-2xl font-semibold text-slate-900 font-mono tabular-nums">
            {counts.total}
          </div>
          <div className="mt-1 text-xs text-slate-500">Tracked across projects</div>
        </div>
        <div className="p-4 sm:p-5 bg-white">
          <div className="text-xs font-medium text-slate-500">Active Runs</div>
          <div className="mt-2 text-2xl font-semibold text-blue-700 font-mono tabular-nums">
            {counts.active}
          </div>
          <div className="mt-1 text-xs text-slate-500">Pending or running now</div>
        </div>
        <div className="p-4 sm:p-5 bg-white">
          <div className="text-xs font-medium text-slate-500">Succeeded</div>
          <div className="mt-2 text-2xl font-semibold text-emerald-700 font-mono tabular-nums">
            {counts.succeeded}
          </div>
          <div className="mt-1 text-xs text-slate-500">Ready in Model Registry</div>
        </div>
        <div className="p-4 sm:p-5 bg-white">
          <div className="text-xs font-medium text-slate-500">Failed</div>
          <div className="mt-2 text-2xl font-semibold text-red-700 font-mono tabular-nums">
            {counts.failed}
          </div>
          <div className="mt-1 text-xs text-slate-500">Requires log inspection</div>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="p-4 bg-red-50 border border-red-200 rounded-lg text-sm text-red-800 flex items-center justify-between gap-4"
        >
          <span>{error}</span>
          <button
            type="button"
            onClick={onRefresh}
            className="text-xs font-semibold text-red-800 underline whitespace-nowrap"
          >
            Retry
          </button>
        </div>
      )}

      {/* Jobs Data Grid Container */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        {/* Toolbar */}
        <div className="p-4 border-b border-slate-200 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="relative flex-1 max-w-md">
            <Search
              className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400"
              aria-hidden="true"
            />
            <label htmlFor="jobs-search" className="sr-only">
              Filter training jobs
            </label>
            <input
              id="jobs-search"
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search by job name, base model, or region..."
              className="w-full pl-9 pr-3 py-2 text-sm bg-slate-50 border border-slate-200 rounded-lg text-slate-900 placeholder:text-slate-400 focus:bg-white focus:border-blue-600 focus:outline-none transition-colors"
            />
          </div>

          <div
            role="group"
            aria-label="Filter jobs by status"
            className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg"
          >
            {FILTER_OPTIONS.map((opt) => {
              const active = statusFilter === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setStatusFilter(opt.value)}
                  className={`px-2.5 sm:px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Table Content */}
        {loading && jobs.length === 0 ? (
          <div className="divide-y divide-slate-100" aria-busy="true" aria-label="Loading training jobs">
            {[0, 1, 2].map((idx) => (
              <div key={idx} className="px-5 py-4 flex items-center justify-between gap-4 animate-pulse">
                <div className="space-y-2 flex-1">
                  <div className="h-4 w-56 bg-slate-200 rounded" />
                  <div className="h-3 w-80 bg-slate-100 rounded" />
                </div>
                <div className="h-4 w-24 bg-slate-100 rounded" />
                <div className="h-4 w-20 bg-slate-100 rounded" />
              </div>
            ))}
          </div>
        ) : filteredJobs.length === 0 ? (
          <div className="px-6 py-14 text-center">
            <h2 className="text-base font-semibold text-slate-900">
              {jobs.length === 0 ? 'No training jobs submitted yet' : 'No matching training jobs'}
            </h2>
            <p className="mt-1 text-sm text-slate-600 max-w-md mx-auto">
              {jobs.length === 0
                ? 'Configure a base model, attach your JSONL dataset in Cloud Storage, and launch your first Vertex AI fine-tuning job.'
                : 'Adjust your search query or clear the active status filter to view all training jobs.'}
            </p>
            <div className="mt-5 flex items-center justify-center gap-3">
              {jobs.length > 0 ? (
                <button
                  type="button"
                  onClick={() => {
                    setSearchQuery('');
                    setStatusFilter('ALL');
                  }}
                  className="px-4 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors"
                >
                  Clear Filters
                </button>
              ) : null}
              <button
                type="button"
                onClick={onLaunchNew}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors whitespace-nowrap"
              >
                <Plus className="h-4 w-4" aria-hidden="true" />
                <span>New Training Job</span>
              </button>
            </div>
          </div>
        ) : (
          <>
            {/* Mobile Compact List View */}
            <div className="divide-y divide-slate-100 md:hidden">
              {filteredJobs.map((job) => (
                <div key={job.id} className="p-4 space-y-2.5">
                  <div className="flex items-start justify-between gap-3">
                    <button
                      type="button"
                      onClick={() => onSelectJob(job.id)}
                      className="text-left text-sm font-semibold text-slate-900 hover:text-blue-700 break-words"
                    >
                      {job.displayName}
                    </button>
                    <StatusIndicator status={job.status} />
                  </div>

                  <div className="text-xs text-slate-600 flex flex-wrap items-center gap-x-1.5 gap-y-0.5">
                    <span className="font-mono text-slate-800">{job.baseModel}</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono">{job.machineType}</span>
                    <span aria-hidden="true">·</span>
                    <span>{job.region}</span>
                  </div>

                  <div className="flex items-center justify-between pt-1 text-xs">
                    <span className="font-mono tabular-nums text-slate-500">
                      {job.progress}% · Epoch {job.currentEpoch}/{job.hyperparameters.epochs}
                      {job.trainingLoss !== undefined ? ` · loss ${job.trainingLoss.toFixed(3)}` : ''}
                    </span>
                    <div className="inline-flex items-center gap-3 shrink-0">
                      {job.status === 'SUCCEEDED' && (
                        <a
                          href={job.modelRegistryUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 font-medium text-emerald-700"
                        >
                          <span>Registry</span>
                          <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                        </a>
                      )}
                      <button
                        type="button"
                        onClick={() => onSelectJob(job.id)}
                        className="font-medium text-blue-700"
                      >
                        Inspect
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>

            {/* Desktop High-Density Table */}
            <div className="hidden md:block overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                    <th className="py-3 pl-5 pr-4">Job & Model</th>
                    <th className="py-3 px-4">Compute & Region</th>
                    <th className="py-3 px-4">Status</th>
                    <th className="py-3 px-4 text-right">Progress / Loss</th>
                    <th className="py-3 px-4 text-right">Submitted</th>
                    <th className="py-3 pl-4 pr-5 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-sm">
                  {filteredJobs.map((job) => (
                    <tr
                      key={job.id}
                      className="hover:bg-slate-50/90 transition-colors"
                    >
                      <td className="py-3.5 pl-5 pr-4 align-middle">
                        <button
                          type="button"
                          onClick={() => onSelectJob(job.id)}
                          className="text-left font-medium text-slate-900 hover:text-blue-700 focus-visible:outline-2 focus-visible:outline-blue-600 rounded transition-colors block"
                        >
                          {job.displayName}
                        </button>
                        <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-xs text-slate-500">
                          <span className="font-mono text-slate-700">{job.baseModel}</span>
                          <span aria-hidden="true">·</span>
                          <span>{job.jobType === 'CustomContainerTrainingJob' ? 'Custom Container' : 'Python Package'}</span>
                          <span aria-hidden="true">·</span>
                          <span className="font-mono">{job.id}</span>
                        </div>
                      </td>
                      <td className="py-3.5 px-4 align-middle">
                        <div className="text-xs font-mono text-slate-800">
                          {job.machineType}
                        </div>
                        <div className="mt-0.5 text-xs text-slate-500">
                          {job.acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED'
                            ? 'CPU only'
                            : `${job.acceleratorCount}x ${job.acceleratorType}`}{' '}
                          · {job.region}
                        </div>
                      </td>
                      <td className="py-3.5 px-4 align-middle">
                        <StatusIndicator status={job.status} />
                        <div className="mt-0.5 text-xs text-slate-500 font-mono tabular-nums">
                          Epoch {job.currentEpoch}/{job.hyperparameters.epochs}
                        </div>
                      </td>
                      <td className="py-3.5 px-4 align-middle text-right font-mono tabular-nums">
                        <div className="text-xs font-medium text-slate-900">
                          {job.progress}%
                        </div>
                        <div className="mt-0.5 text-xs text-slate-500">
                          {job.trainingLoss !== undefined
                            ? `loss ${job.trainingLoss.toFixed(3)}`
                            : 'initializing'}
                        </div>
                      </td>
                      <td className="py-3.5 px-4 align-middle text-right text-xs text-slate-600 font-mono tabular-nums whitespace-nowrap">
                        {formatRelativeTime(job.createdAt)}
                      </td>
                      <td className="py-3.5 pl-4 pr-5 align-middle text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-3">
                          {job.status === 'SUCCEEDED' && (
                            <a
                              href={job.modelRegistryUrl}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700 hover:text-emerald-900 transition-colors"
                              aria-label={`Open ${job.displayName} in Vertex AI Model Registry`}
                            >
                              <span>Registry</span>
                              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                            </a>
                          )}
                          <button
                            type="button"
                            onClick={() => onSelectJob(job.id)}
                            className="text-xs font-medium text-blue-700 hover:text-blue-900 transition-colors"
                            aria-label={`Inspect logs for ${job.displayName}`}
                          >
                            Inspect
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
