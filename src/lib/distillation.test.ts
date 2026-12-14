import test from 'node:test';
import assert from 'node:assert/strict';
import {
  assessVramFeasibility,
  computeSessionMetrics,
  formatLessonsToDpoJsonl,
  formatLessonsToSftJsonl,
  recommendHyperparameters,
} from './distillation';
import { TeachingLesson } from './trainingTypes';

const sampleLessons: TeachingLesson[] = [
  {
    id: 'lsn-1',
    lessonNumber: 1,
    difficulty: 'Foundation',
    topicTag: 'BigQuery Partitioning',
    challengePrompt: 'Optimize a 5TB BigQuery query scanning an unpartitioned events table.',
    rubricCriteria: ['Partition by event_date', 'Cluster by user_id', 'Avoid SELECT *'],
    studentInitialResponse: 'Add an index on event_date and select all columns.',
    initialScore: 48,
    initialRubric: { accuracy: 40, reasoningDepth: 45, constraintAdherence: 50, clarity: 58 },
    teacherDiagnosis: 'BigQuery does not use traditional B-tree indexes; missed partitioning and column pruning.',
    teacherCoachingFeedback: 'Reconsider how BigQuery organizes columnar storage blocks by date and sort keys.',
    studentRevisedResponse: 'Partition the table by DATE(event_timestamp), cluster by user_id, and project only required columns.',
    teacherReasoningTrace: '1. Identify full-table scan cost driver. 2. Apply date partitioning to prune partitions. 3. Add clustering keys for filter predicates.',
    revisedScore: 91,
    revisedRubric: { accuracy: 92, reasoningDepth: 90, constraintAdherence: 92, clarity: 90 },
    masteryGain: 43,
    acceptedForTraining: true,
    createdAt: '2026-12-13T10:00:00.000Z',
  },
  {
    id: 'lsn-2',
    lessonNumber: 2,
    difficulty: 'Adversarial',
    topicTag: 'IAM Least Privilege',
    challengePrompt: 'Grant a Vertex AI training service account read-only access to one GCS bucket.',
    rubricCriteria: ['Use roles/storage.objectViewer', 'Scope to bucket level'],
    studentInitialResponse: 'Grant roles/owner on the project.',
    initialScore: 30,
    initialRubric: { accuracy: 20, reasoningDepth: 25, constraintAdherence: 20, clarity: 55 },
    teacherDiagnosis: 'Severe privilege escalation via project-level Owner role.',
    teacherCoachingFeedback: 'Identify the narrowest predefined Cloud Storage read role scoped strictly to the bucket.',
    studentRevisedResponse: 'Grant roles/storage.objectViewer on the specific bucket only.',
    teacherReasoningTrace: 'Apply least-privilege IAM at the bucket resource boundary rather than project level.',
    revisedScore: 94,
    revisedRubric: { accuracy: 96, reasoningDepth: 92, constraintAdherence: 96, clarity: 92 },
    masteryGain: 64,
    acceptedForTraining: true,
    createdAt: '2026-12-13T10:05:00.000Z',
  },
  {
    id: 'lsn-3',
    lessonNumber: 3,
    difficulty: 'Intermediate',
    topicTag: 'Below Threshold Case',
    challengePrompt: 'Write a regex for RFC-5322 emails.',
    rubricCriteria: ['Handle quoted local parts'],
    studentInitialResponse: 'Use .*@.*',
    initialScore: 60,
    initialRubric: { accuracy: 60, reasoningDepth: 60, constraintAdherence: 60, clarity: 60 },
    teacherDiagnosis: 'Still incomplete.',
    teacherCoachingFeedback: 'Refine domain validation.',
    studentRevisedResponse: 'Use ^[a-z]+@[a-z]+$',
    teacherReasoningTrace: 'Needs TLD handling.',
    revisedScore: 65,
    revisedRubric: { accuracy: 65, reasoningDepth: 65, constraintAdherence: 65, clarity: 65 },
    masteryGain: 5,
    acceptedForTraining: false,
    createdAt: '2026-12-13T10:10:00.000Z',
  },
];

test('computeSessionMetrics calculates averages, mastery lift, and SFT/DPO yield accurately', () => {
  const metrics = computeSessionMetrics(sampleLessons);
  assert.equal(metrics.totalLessons, 3);
  assert.equal(metrics.acceptedSftCount, 2);
  assert.equal(metrics.minedDpoCount, 2);
  assert.equal(metrics.meanInitialScore, 46);
  assert.equal(metrics.meanRevisedScore, 83.3);
  assert.equal(metrics.avgMasteryGain, 37.3);
  assert.equal(metrics.acceptanceRatePct, 67);

  const empty = computeSessionMetrics([]);
  assert.equal(empty.totalLessons, 0);
  assert.equal(empty.avgMasteryGain, 0);
});

test('formatLessonsToSftJsonl exports only accepted lessons and embeds reasoning traces when enabled', () => {
  const withCot = formatLessonsToSftJsonl(sampleLessons, true).split('\n');
  assert.equal(withCot.length, 2);
  const first = JSON.parse(withCot[0]) as Record<string, unknown>;
  assert.ok(String(first.output_text).includes('<reasoning>'));
  assert.equal(first.teacher_score, 91);

  const withoutCot = formatLessonsToSftJsonl(sampleLessons, false).split('\n');
  const firstPlain = JSON.parse(withoutCot[0]) as Record<string, unknown>;
  assert.equal(String(firstPlain.output_text).includes('<reasoning>'), false);
});

test('formatLessonsToDpoJsonl exports chosen vs rejected preference pairs with score delta', () => {
  const lines = formatLessonsToDpoJsonl(sampleLessons).split('\n');
  assert.equal(lines.length, 2);
  const pair = JSON.parse(lines[1]) as Record<string, unknown>;
  assert.equal(pair.chosen, 'Grant roles/storage.objectViewer on the specific bucket only.');
  assert.equal(pair.rejected, 'Grant roles/owner on the project.');
  assert.equal(pair.score_delta, 64);
});

test('assessVramFeasibility detects OOM risk on under-provisioned GPUs and optimal fit on L4/A100', () => {
  const oomFullSft = assessVramFeasibility({
    baseModel: 'gemma-2-27b-it',
    acceleratorType: 'NVIDIA_TESLA_T4',
    acceleratorCount: 1,
    loraRank: undefined,
    batchSize: 8,
    objective: 'SFT',
  });
  assert.equal(oomFullSft.status, 'oom-risk');

  const optimalLora = assessVramFeasibility({
    baseModel: 'gemma-2-9b-it',
    acceleratorType: 'NVIDIA_L4',
    acceleratorCount: 1,
    loraRank: 16,
    batchSize: 8,
    objective: 'SFT',
  });
  assert.equal(optimalLora.status, 'optimal');

  const cpuOnly = assessVramFeasibility({
    baseModel: 'gemma-2-2b-it',
    acceleratorType: 'ACCELERATOR_TYPE_UNSPECIFIED',
    acceleratorCount: 0,
    loraRank: 16,
    batchSize: 8,
  });
  assert.equal(cpuOnly.status, 'oom-risk');
});

test('recommendHyperparameters adapts schedule and LoRA rank to DPO and DISTILLATION objectives', () => {
  const dpo = recommendHyperparameters('gemma-2-9b-it', 'DPO');
  assert.equal(dpo.epochs, 2);
  assert.equal(dpo.dpoBeta, 0.1);
  assert.ok(dpo.learningRate <= 0.00005);

  const distill = recommendHyperparameters('gemma-2-2b-it', 'DISTILLATION');
  assert.equal(distill.loraRank, 32);
  assert.equal(distill.maxSeqLength, 3072);
});
