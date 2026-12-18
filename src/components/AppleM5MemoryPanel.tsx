import { useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  Gauge,
} from 'lucide-react';
import {
  AnalyticalMemoryBreakdown,
  CloudBreakEvenAssessment,
  DeviceHardwareProfile,
} from '../lib/localFinetune';

interface AppleM5MemoryPanelProps {
  hardware: DeviceHardwareProfile;
  memory: AnalyticalMemoryBreakdown;
  cloud: CloudBreakEvenAssessment;
}

export function AppleM5MemoryPanel({ hardware, memory, cloud }: AppleM5MemoryPanelProps) {
  const [showBreakEvenTable, setShowBreakEvenTable] = useState(false);
  const [copiedSysctl, setCopiedSysctl] = useState(false);

  const scaleMax = Math.max(hardware.totalMemoryGb, memory.totalPeakGb, 32);
  const pct = (gb: number) => `${Math.min(100, Math.max(0, (gb / scaleMax) * 100)).toFixed(1)}%`;
  const capMarkerLeft = `${Math.min(100, (memory.defaultMetalCapGb / scaleMax) * 100).toFixed(1)}%`;
  const sysctlCmd = 'sudo sysctl iogpu.wired_limit_mb=26624';

  return (
    <div className="space-y-3">
      {/* Analytical Mixed-Precision Memory Breakdown */}
      <div className="bg-slate-50/80 border border-slate-200 rounded-xl p-4 space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
            <Gauge className="h-4 w-4 text-blue-600 shrink-0" aria-hidden="true" />
            <span>Analytical Mixed-Precision Memory Math</span>
          </div>
          <div className="text-xs text-slate-600 tabular-nums">
            Peak{' '}
            <span
              className={`font-semibold ${
                memory.status === 'optimal'
                  ? 'text-emerald-700'
                  : memory.status === 'tight'
                    ? 'text-amber-700'
                    : 'text-rose-700'
              }`}
            >
              {memory.totalPeakGb.toFixed(2)} GB
            </span>{' '}
            · Default Metal cap {memory.defaultMetalCapGb} GB · Total RAM {hardware.totalMemoryGb} GB
          </div>
        </div>

        {/* Stacked Memory Bar with Metal Default Cap Marker */}
        <div className="relative pt-1">
          <div className="h-3 w-full bg-slate-200/80 rounded-full overflow-hidden flex">
            <div
              className="h-full bg-blue-600"
              style={{ width: pct(memory.weightsGb) }}
              title={`Weights: ${memory.weightsGb.toFixed(2)} GB`}
            />
            <div
              className="h-full bg-indigo-500"
              style={{ width: pct(memory.gradsAndOptimizerGb) }}
              title={`Grads + Optimizer: ${memory.gradsAndOptimizerGb.toFixed(2)} GB`}
            />
            <div
              className="h-full bg-amber-500"
              style={{ width: pct(memory.activationsAndLogitsGb) }}
              title={`Activations + FP32 Logits: ${memory.activationsAndLogitsGb.toFixed(2)} GB`}
            />
            <div
              className="h-full bg-slate-400"
              style={{ width: pct(memory.metalWorkspaceGb) }}
              title={`Metal Workspace: ${memory.metalWorkspaceGb.toFixed(2)} GB`}
            />
          </div>
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-slate-900/70"
            style={{ left: capMarkerLeft }}
            title={`Default macOS Metal working-set ceiling (~${memory.defaultMetalCapGb} GB)`}
            aria-hidden="true"
          />
        </div>

        {/* 4-Part Component Readout */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs tabular-nums">
          <div className="bg-white border border-slate-200/80 rounded-lg px-2.5 py-2">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
              <span className="h-2 w-2 rounded-full bg-blue-600" aria-hidden="true" />
              <span>Base + Adapter Weights</span>
            </div>
            <div className="font-semibold text-slate-900 mt-0.5">{memory.weightsGb.toFixed(2)} GB</div>
          </div>
          <div className="bg-white border border-slate-200/80 rounded-lg px-2.5 py-2">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
              <span className="h-2 w-2 rounded-full bg-indigo-500" aria-hidden="true" />
              <span>Grads + AdamW Opt</span>
            </div>
            <div className="font-semibold text-slate-900 mt-0.5">
              {memory.gradsAndOptimizerGb.toFixed(2)} GB
            </div>
          </div>
          <div className="bg-white border border-slate-200/80 rounded-lg px-2.5 py-2">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
              <span className="h-2 w-2 rounded-full bg-amber-500" aria-hidden="true" />
              <span>Acts + FP32 Logits</span>
            </div>
            <div className="font-semibold text-slate-900 mt-0.5">
              {memory.activationsAndLogitsGb.toFixed(2)} GB
            </div>
          </div>
          <div className="bg-white border border-slate-200/80 rounded-lg px-2.5 py-2">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
              <span className="h-2 w-2 rounded-full bg-slate-400" aria-hidden="true" />
              <span>Metal Workspace</span>
            </div>
            <div className="font-semibold text-slate-900 mt-0.5">
              {memory.metalWorkspaceGb.toFixed(2)} GB
            </div>
          </div>
        </div>

        {/* Dynamic Guardrail Warnings */}
        {memory.warnings.length > 0 && (
          <div className="space-y-1.5 pt-1">
            {memory.warnings.map((warn, idx) => (
              <div
                key={idx}
                className={`flex items-start gap-2 text-xs px-3 py-2 rounded-lg border ${
                  memory.status === 'exceeds'
                    ? 'bg-rose-50 border-rose-200 text-rose-800'
                    : 'bg-amber-50 border-amber-200 text-amber-900'
                }`}
              >
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{warn}</span>
              </div>
            ))}
          </div>
        )}

        {/* Conditional macOS Wired Cap Helper */}
        {memory.needsSysctlBoost && (
          <div className="flex flex-wrap items-center justify-between gap-2 bg-slate-900 text-slate-100 rounded-lg px-3 py-2 text-xs font-mono">
            <span>$ {sysctlCmd}  # Raises Metal cap to ~26 GB (resets on reboot)</span>
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(sysctlCmd).catch(() => {});
                setCopiedSysctl(true);
                setTimeout(() => setCopiedSysctl(false), 1800);
              }}
              className="inline-flex items-center gap-1 text-[11px] text-slate-300 hover:text-white"
            >
              {copiedSysctl ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
              <span>{copiedSysctl ? 'Copied' : 'Copy'}</span>
            </button>
          </div>
        )}
      </div>

      {/* Local M5 vs Cloud GPU Break-Even Advisor */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-4 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div className="flex items-start gap-2.5 min-w-0">
            {cloud.verdict === 'stay-local' ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0 mt-0.5" aria-hidden="true" />
            ) : (
              <Cpu className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" aria-hidden="true" />
            )}
            <div className="space-y-0.5">
              <div className="text-xs font-semibold text-slate-900">{cloud.headline}</div>
              <div className="text-xs text-slate-600">{cloud.reason}</div>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setShowBreakEvenTable((v) => !v)}
            aria-expanded={showBreakEvenTable}
            className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 hover:text-blue-700 whitespace-nowrap shrink-0 self-start sm:self-center"
          >
            <span>{showBreakEvenTable ? 'Hide Cloud Matrix' : 'Compare Local vs Cloud GPUs'}</span>
            {showBreakEvenTable ? (
              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
            )}
          </button>
        </div>

        {showBreakEvenTable && (
          <div className="border-t border-slate-200 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-2 font-medium">Hardware Tier</th>
                  <th className="px-3 py-2 font-medium">Memory / Cap</th>
                  <th className="px-3 py-2 font-medium">Bandwidth</th>
                  <th className="px-3 py-2 font-medium">2026 Rate</th>
                  <th className="px-4 py-2 font-medium text-right">Current Config</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {cloud.tiers.map((tier) => (
                  <tr key={tier.id} className="hover:bg-slate-50/70">
                    <td className="px-4 py-2.5 font-medium text-slate-900">
                      <div>{tier.name}</div>
                      <div className="text-[11px] font-normal text-slate-500">{tier.role}</div>
                    </td>
                    <td className="px-3 py-2.5 text-slate-600 tabular-nums whitespace-nowrap">
                      {tier.memoryLabel}
                    </td>
                    <td className="px-3 py-2.5 text-slate-600 tabular-nums whitespace-nowrap">
                      {tier.bandwidthLabel}
                    </td>
                    <td className="px-3 py-2.5 text-slate-700 font-mono whitespace-nowrap">
                      {tier.hourlyRate}
                    </td>
                    <td className="px-4 py-2.5 text-right whitespace-nowrap">
                      <span
                        className={`font-medium ${
                          tier.fitsCurrentRun ? 'text-emerald-700' : 'text-rose-600'
                        }`}
                      >
                        {tier.fitsCurrentRun ? 'Fits' : 'OOM'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
