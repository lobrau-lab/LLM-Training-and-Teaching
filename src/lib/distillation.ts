import {
  ACCELERATOR_TYPES,
  BASE_MODELS,
  LrSchedulerType,
  TeachingLesson,
  TrainingObjective,
} from './trainingTypes';

export interface SessionDistillationMetrics {
  totalLessons: number;
  acceptedSftCount: number;
  minedDpoCount: number;
  meanInitialScore: number;
  meanRevisedScore: number;
  avgMasteryGain: number;
  acceptanceRatePct: number;
}

export interface VramAssessment {
  status: 'optimal' | 'tight' | 'oom-risk';
  estimatedVramGb: number;
  availableVramGb: number;
  advisory: string;
}

export interface RecommendedHyperparams {
  epochs: number;
  learningRate: number;
  batchSize: number;
  gradientAccumulationSteps: number;
  loraRank: number | undefined;
  lrScheduler: LrSchedulerType;
  warmupRatio: number;
  weightDecay: number;
  maxSeqLength: number;
  dpoBeta: number;
  rationale: string;
}

export function computeSessionMetrics(lessons: TeachingLesson[]): SessionDistillationMetrics {
  if (lessons.length === 0) {
    return {
      totalLessons: 0,
      acceptedSftCount: 0,
      minedDpoCount: 0,
      meanInitialScore: 0,
      meanRevisedScore: 0,
      avgMasteryGain: 0,
      acceptanceRatePct: 0,
    };
  }

  let sumInitial = 0;
  let sumRevised = 0;
  let acceptedSftCount = 0;
  let minedDpoCount = 0;

  for (const lesson of lessons) {
    sumInitial += lesson.initialScore;
    sumRevised += lesson.revisedScore;
    if (lesson.acceptedForTraining) {
      acceptedSftCount += 1;
    }
    if (lesson.acceptedForTraining && lesson.revisedScore > lesson.initialScore) {
      minedDpoCount += 1;
    }
  }

  const meanInitialScore = Number((sumInitial / lessons.length).toFixed(1));
  const meanRevisedScore = Number((sumRevised / lessons.length).toFixed(1));
  const avgMasteryGain = Number((meanRevisedScore - meanInitialScore).toFixed(1));
  const acceptanceRatePct = Math.round((acceptedSftCount / lessons.length) * 100);

  return {
    totalLessons: lessons.length,
    acceptedSftCount,
    minedDpoCount,
    meanInitialScore,
    meanRevisedScore,
    avgMasteryGain,
    acceptanceRatePct,
  };
}

export function formatLessonsToSftJsonl(
  lessons: TeachingLesson[],
  includeReasoningTrace = true,
): string {
  const accepted = lessons.filter((l) => l.acceptedForTraining);
  const rows = accepted.map((lesson) => {
    const outputText =
      includeReasoningTrace && lesson.teacherReasoningTrace.trim().length > 0
        ? `<reasoning>\n${lesson.teacherReasoningTrace.trim()}\n</reasoning>\n\n${lesson.studentRevisedResponse.trim()}`
        : lesson.studentRevisedResponse.trim();

    return JSON.stringify({
      input_text: lesson.challengePrompt.trim(),
      output_text: outputText,
      difficulty: lesson.difficulty,
      topic: lesson.topicTag,
      teacher_score: lesson.revisedScore,
    });
  });

  return rows.join('\n');
}

export function formatLessonsToDpoJsonl(lessons: TeachingLesson[]): string {
  const candidates = lessons.filter(
    (l) => l.acceptedForTraining && l.revisedScore > l.initialScore,
  );
  const rows = candidates.map((lesson) =>
    JSON.stringify({
      prompt: lesson.challengePrompt.trim(),
      chosen: lesson.studentRevisedResponse.trim(),
      rejected: lesson.studentInitialResponse.trim(),
      chosen_score: lesson.revisedScore,
      rejected_score: lesson.initialScore,
      score_delta: Number((lesson.revisedScore - lesson.initialScore).toFixed(1)),
      topic: lesson.topicTag,
    }),
  );

  return rows.join('\n');
}

export function assessVramFeasibility(params: {
  baseModel: string;
  acceleratorType: string;
  acceleratorCount: number;
  loraRank?: number;
  batchSize: number;
  maxSeqLength?: number;
  objective?: TrainingObjective;
}): VramAssessment {
  const model = BASE_MODELS.find((m) => m.id === params.baseModel);
  const accel = ACCELERATOR_TYPES.find((a) => a.id === params.acceleratorType);

  const paramB = model?.paramBillions ?? 8;
  const availableVramGb =
    params.acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED'
      ? 0
      : (accel?.vramGb ?? 16) * Math.max(1, params.acceleratorCount);

  const isLora = Boolean(params.loraRank && params.loraRank > 0);
  // Approximate BF16 memory footprint: weights (~2 GB/B) + optimizer/activations
  const weightsGb = isLora ? paramB * 1.15 : paramB * 2.1;
  const optimizerGb = isLora ? paramB * 0.25 : paramB * 4.0;
  const seqFactor = (params.maxSeqLength ?? 2048) / 2048;
  const dpoMultiplier = params.objective === 'DPO' ? 1.35 : 1.0; // Reference model logits overhead
  const activationGb = Math.max(1.5, params.batchSize * 0.22 * seqFactor * dpoMultiplier);

  const estimatedVramGb = Number((weightsGb + optimizerGb + activationGb).toFixed(1));

  if (availableVramGb === 0) {
    return {
      status: 'oom-risk',
      estimatedVramGb,
      availableVramGb: 0,
      advisory:
        'CPU-only node selected. Attach at least 1 GPU (NVIDIA_L4 or NVIDIA_TESLA_T4) for LLM fine-tuning.',
    };
  }

  const ratio = estimatedVramGb / availableVramGb;
  if (ratio > 0.92) {
    return {
      status: 'oom-risk',
      estimatedVramGb,
      availableVramGb,
      advisory: `Estimated ${estimatedVramGb} GB exceeds ${availableVramGb} GB VRAM. Enable LoRA, lower batch size with gradient accumulation, or select NVIDIA_A100_80GB.`,
    };
  }
  if (ratio > 0.75) {
    return {
      status: 'tight',
      estimatedVramGb,
      availableVramGb,
      advisory: `VRAM headroom is tight (${estimatedVramGb} / ${availableVramGb} GB). Gradient checkpointing and bf16 mixed precision are recommended.`,
    };
  }

  return {
    status: 'optimal',
    estimatedVramGb,
    availableVramGb,
    advisory: `Healthy VRAM margin (${estimatedVramGb} / ${availableVramGb} GB) for ${isLora ? 'LoRA' : 'full-parameter'} ${params.objective || 'SFT'}.`,
  };
}

export function recommendHyperparameters(
  baseModel: string,
  objective: TrainingObjective,
): RecommendedHyperparams {
  const model = BASE_MODELS.find((m) => m.id === baseModel);
  const paramB = model?.paramBillions ?? 8;

  if (objective === 'DPO') {
    return {
      epochs: 2,
      learningRate: paramB >= 20 ? 0.00001 : 0.00005,
      batchSize: paramB >= 20 ? 4 : 8,
      gradientAccumulationSteps: 4,
      loraRank: 16,
      lrScheduler: 'cosine',
      warmupRatio: 0.1,
      weightDecay: 0.01,
      maxSeqLength: 2048,
      dpoBeta: 0.1,
      rationale:
        'DPO alignment converges in 1–2 epochs with lower learning rate (5e-5) and beta=0.1 to prevent policy drift from the reference model.',
    };
  }

  if (objective === 'DISTILLATION') {
    return {
      epochs: 4,
      learningRate: paramB <= 3 ? 0.0003 : 0.00015,
      batchSize: paramB <= 3 ? 16 : 8,
      gradientAccumulationSteps: 2,
      loraRank: 32,
      lrScheduler: 'cosine',
      warmupRatio: 0.06,
      weightDecay: 0.01,
      maxSeqLength: 3072,
      dpoBeta: 0.1,
      rationale:
        'Teacher-Student CoT distillation benefits from higher LoRA capacity (r=32), longer sequence window (3072 tokens) for reasoning traces, and cosine decay.',
    };
  }

  return {
    epochs: 3,
    learningRate: paramB <= 3 ? 0.00025 : 0.0002,
    batchSize: paramB >= 20 ? 4 : 16,
    gradientAccumulationSteps: paramB >= 20 ? 4 : 2,
    loraRank: 16,
    lrScheduler: 'cosine',
    warmupRatio: 0.05,
    weightDecay: 0.01,
    maxSeqLength: 2048,
    dpoBeta: 0.1,
    rationale:
      'Standard LoRA SFT baseline with cosine warmup balances domain adaptation and catastrophic-forgetting protection.',
  };
}
