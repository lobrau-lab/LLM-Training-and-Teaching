import {
  CheckCircle2,
  Clock,
  Loader2,
  Slash,
  XCircle,
} from 'lucide-react';
import { JobStatus } from '../lib/trainingTypes';

interface StatusIndicatorProps {
  status: JobStatus;
}

const STATUS_META: Record<
  JobStatus,
  { label: string; textClass: string; Icon: typeof CheckCircle2; spin?: boolean }
> = {
  SUCCEEDED: {
    label: 'Succeeded',
    textClass: 'text-emerald-700',
    Icon: CheckCircle2,
  },
  RUNNING: {
    label: 'Running',
    textClass: 'text-blue-700',
    Icon: Loader2,
    spin: true,
  },
  PENDING: {
    label: 'Pending',
    textClass: 'text-amber-700',
    Icon: Clock,
  },
  FAILED: {
    label: 'Failed',
    textClass: 'text-red-700',
    Icon: XCircle,
  },
  CANCELLED: {
    label: 'Cancelled',
    textClass: 'text-slate-500',
    Icon: Slash,
  },
};

export function StatusIndicator({ status }: StatusIndicatorProps) {
  const { label, textClass, Icon, spin } = STATUS_META[status];
  return (
    <span className={`inline-flex items-center gap-1.5 text-xs font-medium whitespace-nowrap ${textClass}`}>
      <Icon
        className={`h-3.5 w-3.5 shrink-0 ${spin ? 'animate-spin' : ''}`}
        aria-hidden="true"
      />
      <span>{label}</span>
    </span>
  );
}
