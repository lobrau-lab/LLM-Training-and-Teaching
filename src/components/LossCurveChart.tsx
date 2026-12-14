import { LossCheckpoint } from '../lib/trainingTypes';

interface LossCurveChartProps {
  checkpoints: LossCheckpoint[];
}

export function LossCurveChart({ checkpoints }: LossCurveChartProps) {
  if (checkpoints.length === 0) {
    return (
      <div className="p-6 text-center text-xs text-slate-500">
        Waiting for first epoch checkpoint metrics to plot training and evaluation loss.
      </div>
    );
  }

  const width = 640;
  const height = 180;
  const padLeft = 44;
  const padRight = 18;
  const padTop = 16;
  const padBottom = 28;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const allLosses = checkpoints.flatMap((c) => [c.trainLoss, c.evalLoss]);
  const minLoss = Math.max(0, Math.floor((Math.min(...allLosses) - 0.1) * 10) / 10);
  const maxLoss = Math.ceil((Math.max(...allLosses) + 0.1) * 10) / 10;
  const lossRange = Math.max(0.2, maxLoss - minLoss);

  const maxStep = Math.max(...checkpoints.map((c) => c.step), 1);
  const minStep = checkpoints.length === 1 ? 0 : Math.min(...checkpoints.map((c) => c.step));
  const stepRange = Math.max(1, maxStep - minStep);

  const toX = (step: number) =>
    padLeft + (checkpoints.length === 1 ? plotW / 2 : ((step - minStep) / stepRange) * plotW);
  const toY = (loss: number) =>
    padTop + ((maxLoss - loss) / lossRange) * plotH;

  const trainPath = checkpoints
    .map((c, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(c.step).toFixed(1)} ${toY(c.trainLoss).toFixed(1)}`)
    .join(' ');

  const evalPath = checkpoints
    .map((c, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(c.step).toFixed(1)} ${toY(c.evalLoss).toFixed(1)}`)
    .join(' ');

  const yTicks = [maxLoss, minLoss + lossRange / 2, minLoss];

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-medium text-slate-700">Convergence Trajectory (Train vs Eval Loss)</span>
        <div className="flex items-center gap-4 text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3.5 bg-blue-600" aria-hidden="true" />
            <span>Train loss</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3.5 border-t-2 border-dashed border-emerald-600" aria-hidden="true" />
            <span>Eval loss</span>
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto block"
        role="img"
        aria-label="Training and evaluation loss curve across training steps"
      >
        {yTicks.map((tick, i) => {
          const y = toY(tick);
          return (
            <g key={i}>
              <line
                x1={padLeft}
                y1={y}
                x2={width - padRight}
                y2={y}
                stroke="#e2e8f0"
                strokeWidth="1"
              />
              <text
                x={padLeft - 8}
                y={y + 3.5}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {checkpoints.length > 1 && (
          <>
            <path
              d={evalPath}
              fill="none"
              stroke="#059669"
              strokeWidth="2"
              strokeDasharray="5 4"
            />
            <path d={trainPath} fill="none" stroke="#2563eb" strokeWidth="2.25" />
          </>
        )}

        {checkpoints.map((c) => (
          <g key={c.step}>
            <circle cx={toX(c.step)} cy={toY(c.evalLoss)} r="3" fill="#059669" />
            <circle cx={toX(c.step)} cy={toY(c.trainLoss)} r="3.5" fill="#2563eb" />
            <text
              x={toX(c.step)}
              y={height - 8}
              textAnchor="middle"
              className="fill-slate-500 text-[10px] font-mono"
            >
              s{c.step}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}
