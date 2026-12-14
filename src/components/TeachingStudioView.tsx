import { FormEvent, useMemo, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  Download,
  GraduationCap,
  Loader2,
  Play,
  Plus,
  Rocket,
  XCircle,
} from 'lucide-react';
import {
  BASE_MODELS,
  DifficultyTier,
  DistillationExportFormat,
  RubricScores,
  StagedDatasetResult,
  STUDENT_PROXY_MODELS,
  TEACHER_MODELS,
  TEACHING_STRATEGIES,
  TeachingSession,
  TeachingStrategy,
} from '../lib/trainingTypes';
import {
  computeSessionMetrics,
  formatLessonsToDpoJsonl,
  formatLessonsToSftJsonl,
} from '../lib/distillation';

interface TeachingStudioViewProps {
  sessions: TeachingSession[];
  selectedSessionId: string | null;
  geminiConfigured: boolean;
  onSelectSession: (sessionId: string) => void;
  onCreateSession: (payload: {
    title: string;
    domainObjective: string;
    teacherModel: 'gemini-4-hydrogen';
    studentModel: 'gemini-3.5-flash-lite';
    targetVertexBaseModel: string;
    strategy: TeachingStrategy;
    minAcceptanceScore: number;
  }) => Promise<TeachingSession>;
  onRunLesson: (
    sessionId: string,
    payload: { difficulty?: DifficultyTier; customPrompt?: string },
  ) => Promise<TeachingSession>;
  onStageAndLaunch: (params: {
    session: TeachingSession;
    format: DistillationExportFormat;
    includeReasoningTrace: boolean;
    targetBucketUri: string;
  }) => Promise<StagedDatasetResult>;
}

const RUBRIC_LABELS: { key: keyof RubricScores; label: string }[] = [
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'reasoningDepth', label: 'Reasoning' },
  { key: 'constraintAdherence', label: 'Constraints' },
  { key: 'clarity', label: 'Clarity' },
];

export function TeachingStudioView({
  sessions,
  selectedSessionId,
  geminiConfigured,
  onSelectSession,
  onCreateSession,
  onRunLesson,
  onStageAndLaunch,
}: TeachingStudioViewProps) {
  const activeSession =
    sessions.find((s) => s.id === selectedSessionId) || sessions[0] || null;

  const [selectedLessonId, setSelectedLessonId] = useState<string | null>(null);
  const [creatingSession, setCreatingSession] = useState(false);

  // New session form state
  const [newTitle, setNewTitle] = useState('');
  const [newObjective, setNewObjective] = useState('');
  const [newTargetBaseModel, setNewTargetBaseModel] = useState('gemma-2-2b-it');
  const [newStrategy, setNewStrategy] = useState<TeachingStrategy>('dpo-preference-mining');
  const [newMinScore, setNewMinScore] = useState('82');
  const [createError, setCreateError] = useState<string | null>(null);
  const [creatingSubmit, setCreatingSubmit] = useState(false);

  // Live teaching round runner state
  const [difficultyChoice, setDifficultyChoice] = useState<'auto' | DifficultyTier>('auto');
  const [customPrompt, setCustomPrompt] = useState('');
  const [teachingRunning, setTeachingRunning] = useState(false);
  const [teachingError, setTeachingError] = useState<string | null>(null);

  // Export & Vertex AI Launch bridge state
  const [exportFormat, setExportFormat] = useState<DistillationExportFormat>('dpo');
  const [includeReasoningTrace, setIncludeReasoningTrace] = useState(true);
  const [targetBucketUri, setTargetBucketUri] = useState(
    'gs://vertex-ml-datasets-4029/distilled',
  );
  const [stagingToVertex, setStagingToVertex] = useState(false);
  const [stageError, setStageError] = useState<string | null>(null);
  const [showJsonlPreview, setShowJsonlPreview] = useState(false);

  const metrics = useMemo(
    () => computeSessionMetrics(activeSession?.lessons ?? []),
    [activeSession],
  );

  const activeLesson = useMemo(() => {
    if (!activeSession || activeSession.lessons.length === 0) return null;
    const found = activeSession.lessons.find((l) => l.id === selectedLessonId);
    return found || activeSession.lessons[activeSession.lessons.length - 1];
  }, [activeSession, selectedLessonId]);

  const generatedJsonl = useMemo(() => {
    if (!activeSession) return '';
    return exportFormat === 'dpo'
      ? formatLessonsToDpoJsonl(activeSession.lessons)
      : formatLessonsToSftJsonl(activeSession.lessons, includeReasoningTrace);
  }, [activeSession, exportFormat, includeReasoningTrace]);

  const exportRowCount = generatedJsonl ? generatedJsonl.split('\n').length : 0;

  async function handleCreateSubmit(e: FormEvent) {
    e.preventDefault();
    setCreateError(null);
    if (newTitle.trim().length < 3) {
      setCreateError('Session title must be at least 3 characters.');
      return;
    }
    if (newObjective.trim().length < 10) {
      setCreateError('Describe the domain skill you want the Teacher LLM to instill (min 10 characters).');
      return;
    }

    setCreatingSubmit(true);
    try {
      const created = await onCreateSession({
        title: newTitle.trim(),
        domainObjective: newObjective.trim(),
        teacherModel: 'gemini-4-hydrogen',
        studentModel: 'gemini-3.5-flash-lite',
        targetVertexBaseModel: newTargetBaseModel,
        strategy: newStrategy,
        minAcceptanceScore: Math.max(50, Math.min(98, Number(newMinScore) || 82)),
      });
      onSelectSession(created.id);
      setSelectedLessonId(null);
      setCreatingSession(false);
      setNewTitle('');
      setNewObjective('');
    } catch (err) {
      setCreateError(err instanceof Error ? err.message : 'Unable to create session.');
    } finally {
      setCreatingSubmit(false);
    }
  }

  async function handleRunTeachingRound(e: FormEvent) {
    e.preventDefault();
    if (!activeSession) return;
    setTeachingError(null);
    setTeachingRunning(true);
    try {
      const updated = await onRunLesson(activeSession.id, {
        difficulty: difficultyChoice === 'auto' ? undefined : difficultyChoice,
        customPrompt: customPrompt.trim() || undefined,
      });
      const latest = updated.lessons[updated.lessons.length - 1];
      if (latest) {
        setSelectedLessonId(latest.id);
      }
      setCustomPrompt('');
    } catch (err) {
      setTeachingError(
        err instanceof Error ? err.message : 'Failed to execute Teacher-Student lesson.',
      );
    } finally {
      setTeachingRunning(false);
    }
  }

  function handleDownloadJsonl() {
    if (!generatedJsonl || !activeSession) return;
    const blob = new Blob([generatedJsonl + '\n'], {
      type: 'application/jsonl;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${activeSession.id}-${exportFormat}.jsonl`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleStageAndLaunchClick() {
    if (!activeSession) return;
    setStageError(null);
    setStagingToVertex(true);
    try {
      await onStageAndLaunch({
        session: activeSession,
        format: exportFormat,
        includeReasoningTrace,
        targetBucketUri: targetBucketUri.trim(),
      });
    } catch (err) {
      setStageError(err instanceof Error ? err.message : 'Failed to stage distilled dataset.');
    } finally {
      setStagingToVertex(false);
    }
  }

  const strategyMeta = TEACHING_STRATEGIES.find((s) => s.id === activeSession?.strategy);

  return (
    <div className="space-y-6 pb-8">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            LLM Teaching Studio
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Use a frontier Teacher LLM to coach, grade, and distill reasoning into a smaller Student LLM, then export verified SFT or DPO pairs straight to Vertex AI.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setCreatingSession((prev) => !prev)}
          className="inline-flex items-center gap-1.5 self-start sm:self-auto px-3.5 py-2 text-sm font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap"
        >
          <Plus className="h-4 w-4 text-slate-500" aria-hidden="true" />
          <span>{creatingSession ? 'Close Session Form' : 'New Teaching Session'}</span>
        </button>
      </div>

      {/* Create New Teaching Session Panel */}
      {creatingSession && (
        <form
          onSubmit={handleCreateSubmit}
          className="bg-white border border-slate-200 rounded-lg p-6 space-y-4"
        >
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Create Teacher-Student Distillation Session
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Define the Teacher model, target Vertex AI Student base model, and curriculum pedagogy.
            </p>
          </div>

          {createError && (
            <div role="alert" className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-800">
              {createError}
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="md:col-span-2">
              <label htmlFor="session-title" className="block text-xs font-medium text-slate-700 mb-1.5">
                Session Title
              </label>
              <input
                id="session-title"
                type="text"
                value={newTitle}
                onChange={(e) => setNewTitle(e.target.value)}
                placeholder="Financial Compliance Reasoning Distillation"
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="session-student-target" className="block text-xs font-medium text-slate-700 mb-1.5">
                Target Vertex AI Student Model
              </label>
              <select
                id="session-student-target"
                value={newTargetBaseModel}
                onChange={(e) => setNewTargetBaseModel(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                {BASE_MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label htmlFor="session-objective" className="block text-xs font-medium text-slate-700 mb-1.5">
              Curriculum Objective & Target Skills
            </label>
            <textarea
              id="session-objective"
              rows={2}
              value={newObjective}
              onChange={(e) => setNewObjective(e.target.value)}
              placeholder="Teach a compact Gemma 2 2B model to audit SQL queries for PII leaks, apply least-privilege controls, and explain step-by-step fixes."
              className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label htmlFor="session-strategy" className="block text-xs font-medium text-slate-700 mb-1.5">
                Teaching Strategy
              </label>
              <select
                id="session-strategy"
                value={newStrategy}
                onChange={(e) => setNewStrategy(e.target.value as TeachingStrategy)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                {TEACHING_STRATEGIES.map((st) => (
                  <option key={st.id} value={st.id}>
                    {st.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="session-teacher-ro" className="block text-xs font-medium text-slate-700 mb-1.5">
                Teacher → Student Loop Pair
              </label>
              <input
                id="session-teacher-ro"
                type="text"
                readOnly
                value={`${TEACHER_MODELS[0].id} → ${STUDENT_PROXY_MODELS[0].id}`}
                className="w-full px-3 py-2 text-xs font-mono bg-slate-50 border border-slate-200 rounded-lg text-slate-700"
              />
            </div>

            <div>
              <label htmlFor="session-min-score" className="block text-xs font-medium text-slate-700 mb-1.5">
                Acceptance Quality Gate (0–100)
              </label>
              <input
                id="session-min-score"
                type="number"
                min={50}
                max={98}
                value={newMinScore}
                onChange={(e) => setNewMinScore(e.target.value)}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>
          </div>

          <div className="flex items-center justify-end gap-3 pt-1">
            <button
              type="button"
              onClick={() => setCreatingSession(false)}
              className="px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={creatingSubmit}
              className="px-4 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-lg disabled:opacity-50"
            >
              {creatingSubmit ? 'Creating...' : 'Create Session'}
            </button>
          </div>
        </form>
      )}

      {/* Session Switcher + Active Context */}
      {activeSession && (
        <>
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <div className="flex-1 min-w-0">
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                  <span className="font-mono text-slate-800">{activeSession.teacherModel}</span>
                  <ArrowRight className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                  <span className="font-mono text-slate-800">{activeSession.targetVertexBaseModel}</span>
                  <span aria-hidden="true">·</span>
                  <span>{strategyMeta?.label || activeSession.strategy}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">
                    Pass gate &ge;{activeSession.minAcceptanceScore}/100
                  </span>
                </div>
                <h2 className="mt-1 text-lg font-semibold text-slate-900">
                  {activeSession.title}
                </h2>
                <p className="mt-1 text-sm text-slate-600">{activeSession.domainObjective}</p>
              </div>

              {sessions.length > 1 && (
                <div className="shrink-0">
                  <label htmlFor="active-session-select" className="block text-xs font-medium text-slate-500 mb-1">
                    Active Session
                  </label>
                  <select
                    id="active-session-select"
                    value={activeSession.id}
                    onChange={(e) => {
                      onSelectSession(e.target.value);
                      setSelectedLessonId(null);
                    }}
                    className="px-3 py-2 text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg text-slate-800 focus:bg-white focus:border-blue-600 focus:outline-none"
                  >
                    {sessions.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.title} ({s.lessons.length} lessons)
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            {/* 4-Stage Teacher-Student Loop Architecture Strip */}
            <div className="pt-4 border-t border-slate-200 grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
              <div>
                <div className="font-semibold text-slate-900">01. Curriculum Prompt</div>
                <div className="mt-0.5 text-slate-500">
                  Teacher crafts progressive domain tasks with verifiable rubrics.
                </div>
              </div>
              <div>
                <div className="font-semibold text-slate-900">02. Cold Student Attempt</div>
                <div className="mt-0.5 text-slate-500">
                  Student answers unassisted, exposing genuine reasoning blind spots.
                </div>
              </div>
              <div>
                <div className="font-semibold text-slate-900">03. Socratic Critique</div>
                <div className="mt-0.5 text-slate-500">
                  Teacher scores 4 rubric axes and coaches without giving away the key.
                </div>
              </div>
              <div>
                <div className="font-semibold text-slate-900">04. Revision & Pair Mining</div>
                <div className="mt-0.5 text-slate-500">
                  Student self-corrects; high-lift pairs export as SFT or DPO JSONL.
                </div>
              </div>
            </div>
          </div>

          {/* Mastery & Distillation Yield Strip */}
          <div className="bg-slate-200 border border-slate-200 rounded-lg overflow-hidden grid grid-cols-2 lg:grid-cols-4 gap-px">
            <div className="p-4 sm:p-5 bg-white">
              <div className="text-xs font-medium text-slate-500">Student Mastery Shift</div>
              <div className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {metrics.totalLessons > 0
                  ? `${metrics.meanInitialScore} → ${metrics.meanRevisedScore}`
                  : '—'}
              </div>
              <div className="mt-1 text-xs text-slate-500">Mean cold vs post-coaching</div>
            </div>
            <div className="p-4 sm:p-5 bg-white">
              <div className="text-xs font-medium text-slate-500">Average Mastery Lift</div>
              <div className="mt-2 text-2xl font-semibold font-mono tabular-nums text-emerald-700">
                {metrics.totalLessons > 0
                  ? `${metrics.avgMasteryGain >= 0 ? '+' : ''}${metrics.avgMasteryGain}`
                  : '—'}
              </div>
              <div className="mt-1 text-xs text-slate-500">Points gained per lesson</div>
            </div>
            <div className="p-4 sm:p-5 bg-white">
              <div className="text-xs font-medium text-slate-500">Accepted SFT Traces</div>
              <div className="mt-2 text-2xl font-semibold font-mono tabular-nums text-blue-700">
                {metrics.acceptedSftCount}
                <span className="text-sm font-normal text-slate-400"> / {metrics.totalLessons}</span>
              </div>
              <div className="mt-1 text-xs text-slate-500">
                {metrics.acceptanceRatePct}% passed quality gate
              </div>
            </div>
            <div className="p-4 sm:p-5 bg-white">
              <div className="text-xs font-medium text-slate-500">Mined DPO Pairs</div>
              <div className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {metrics.minedDpoCount}
              </div>
              <div className="mt-1 text-xs text-slate-500">Chosen vs rejected pairs</div>
            </div>
          </div>

          {/* Live Teacher-Student Round Runner */}
          <form
            onSubmit={handleRunTeachingRound}
            className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
          >
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Run Live Teacher-Student Coaching Round
                </h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  Executes a live multi-turn {activeSession.teacherModel} &rarr; {activeSession.studentModel} distillation loop on the server.
                  {!geminiConfigured && ' (Requires GEMINI_API_KEY in Settings > Secrets.)'}
                </p>
              </div>
              <button
                type="submit"
                disabled={teachingRunning}
                className="inline-flex items-center justify-center gap-2 px-4 py-2 text-sm font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-lg transition-colors whitespace-nowrap disabled:opacity-60"
              >
                {teachingRunning ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    <span>Teaching Round in Progress...</span>
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" aria-hidden="true" />
                    <span>Teach Next Lesson</span>
                  </>
                )}
              </button>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-4 gap-3">
              <div>
                <label htmlFor="lesson-difficulty" className="block text-xs font-medium text-slate-700 mb-1">
                  Difficulty Tier
                </label>
                <select
                  id="lesson-difficulty"
                  value={difficultyChoice}
                  onChange={(e) => setDifficultyChoice(e.target.value as 'auto' | DifficultyTier)}
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-900 focus:bg-white focus:border-blue-600 focus:outline-none"
                >
                  <option value="auto">Auto-Escalate Curriculum</option>
                  <option value="Foundation">Foundation</option>
                  <option value="Intermediate">Intermediate</option>
                  <option value="Adversarial">Adversarial Edge Case</option>
                </select>
              </div>

              <div className="lg:col-span-3">
                <label htmlFor="lesson-custom-prompt" className="block text-xs font-medium text-slate-700 mb-1">
                  Custom Challenge Prompt (Optional — leave blank to let Teacher invent the next lesson)
                </label>
                <input
                  id="lesson-custom-prompt"
                  type="text"
                  value={customPrompt}
                  onChange={(e) => setCustomPrompt(e.target.value)}
                  placeholder="e.g. Explain how to configure VPC Service Controls around Vertex AI Workbench and GCS."
                  className="w-full px-3 py-2 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-900 placeholder:text-slate-400 focus:bg-white focus:border-blue-600 focus:outline-none"
                />
              </div>
            </div>

            {teachingError && (
              <div role="alert" className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-800">
                {teachingError}
              </div>
            )}
          </form>

          {/* Lesson Transcript Explorer */}
          <div className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 lg:grid-cols-12 overflow-hidden">
            {/* Lesson List */}
            <div className="lg:col-span-4 border-b lg:border-b-0 lg:border-r border-slate-200 divide-y divide-slate-100">
              <div className="px-5 py-3.5 bg-slate-50/70 text-xs font-semibold text-slate-600">
                Distillation Curriculum ({activeSession.lessons.length})
              </div>
              {activeSession.lessons.length === 0 ? (
                <div className="p-8 text-center text-xs text-slate-500">
                  No lessons taught yet in this session. Click <strong className="text-slate-700">Teach Next Lesson</strong> above to run the first Teacher-Student coaching loop.
                </div>
              ) : (
                activeSession.lessons.map((lesson) => {
                  const isSelected = activeLesson?.id === lesson.id;
                  return (
                    <button
                      key={lesson.id}
                      type="button"
                      onClick={() => setSelectedLessonId(lesson.id)}
                      className={`w-full text-left px-5 py-4 transition-colors block ${
                        isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`text-sm font-semibold ${
                            isSelected ? 'text-blue-900' : 'text-slate-900'
                          }`}
                        >
                          {String(lesson.lessonNumber).padStart(2, '0')}. {lesson.topicTag}
                        </span>
                        {lesson.acceptedForTraining ? (
                          <CheckCircle2
                            className="h-4 w-4 text-emerald-600 shrink-0"
                            aria-label="Accepted for training"
                          />
                        ) : (
                          <XCircle
                            className="h-4 w-4 text-amber-600 shrink-0"
                            aria-label="Below quality threshold"
                          />
                        )}
                      </div>
                      <div className="mt-1 flex items-center justify-between text-xs text-slate-500">
                        <span>{lesson.difficulty}</span>
                        <span className="font-mono tabular-nums text-slate-700">
                          {lesson.initialScore} &rarr; {lesson.revisedScore}{' '}
                          <span className="text-emerald-700 font-medium">
                            ({lesson.masteryGain >= 0 ? '+' : ''}{lesson.masteryGain})
                          </span>
                        </span>
                      </div>
                    </button>
                  );
                })
              )}
            </div>

            {/* Active Lesson Detailed Side-by-Side Comparison */}
            <div className="lg:col-span-8 p-6 space-y-5">
              {activeLesson ? (
                <>
                  <div className="pb-4 border-b border-slate-200 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="text-xs text-slate-500 flex items-center gap-2">
                        <GraduationCap className="h-4 w-4 text-blue-600" aria-hidden="true" />
                        <span>Lesson {activeLesson.lessonNumber}</span>
                        <span aria-hidden="true">·</span>
                        <span>{activeLesson.difficulty}</span>
                        <span aria-hidden="true">·</span>
                        <span className={activeLesson.acceptedForTraining ? 'text-emerald-700 font-medium' : 'text-amber-700 font-medium'}>
                          {activeLesson.acceptedForTraining ? 'Accepted for Distillation' : 'Filtered Out (Below Gate)'}
                        </span>
                      </div>
                      <div className="text-xs font-mono tabular-nums font-semibold text-slate-900">
                        Score {activeLesson.initialScore} &rarr; {activeLesson.revisedScore} (
                        <span className="text-emerald-700">
                          {activeLesson.masteryGain >= 0 ? '+' : ''}{activeLesson.masteryGain} pts
                        </span>
                        )
                      </div>
                    </div>

                    <h3 className="text-base font-semibold text-slate-900">
                      {activeLesson.topicTag}
                    </h3>
                    <p className="text-sm text-slate-800 leading-relaxed">
                      {activeLesson.challengePrompt}
                    </p>
                    <ul className="pt-1 space-y-1 text-xs text-slate-600 list-disc pl-4">
                      {activeLesson.rubricCriteria.map((criterion, idx) => (
                        <li key={idx}>{criterion}</li>
                      ))}
                    </ul>
                  </div>

                  {/* Cold Student Attempt vs Post-Coaching Revised Attempt */}
                  <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                    <div className="border border-slate-200 rounded-lg p-4 space-y-2.5 bg-slate-50/60">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-slate-800">
                          Student Initial Attempt (DPO Rejected)
                        </span>
                        <span className="font-mono tabular-nums font-semibold text-red-700">
                          {activeLesson.initialScore}/100
                        </span>
                      </div>
                      <p className="text-xs text-slate-700 leading-relaxed whitespace-pre-wrap">
                        {activeLesson.studentInitialResponse}
                      </p>
                    </div>

                    <div className="border border-emerald-200 rounded-lg p-4 space-y-2.5 bg-emerald-50/30">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-semibold text-slate-900">
                          Student Revised Response (DPO Chosen)
                        </span>
                        <span className="font-mono tabular-nums font-semibold text-emerald-700">
                          {activeLesson.revisedScore}/100
                        </span>
                      </div>
                      <p className="text-xs text-slate-800 leading-relaxed whitespace-pre-wrap">
                        {activeLesson.studentRevisedResponse}
                      </p>
                    </div>
                  </div>

                  {/* 4-Axis Rubric Comparison Bars */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-3 border-y border-slate-200">
                    {RUBRIC_LABELS.map(({ key, label }) => {
                      const before = activeLesson.initialRubric[key];
                      const after = activeLesson.revisedRubric[key];
                      return (
                        <div key={key} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="text-slate-600">{label}</span>
                            <span className="font-mono tabular-nums text-slate-900">
                              {before}&rarr;{after}
                            </span>
                          </div>
                          <div className="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-blue-600"
                              style={{ width: `${after}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {/* Teacher Socratic Critique + Distilled Reasoning Trace */}
                  <div className="grid grid-cols-1 xl:grid-cols-2 gap-4 text-xs">
                    <div className="space-y-1.5">
                      <div className="font-semibold text-slate-900">
                        Teacher Diagnosis & Socratic Coaching
                      </div>
                      <p className="text-slate-600 leading-relaxed">
                        <strong className="text-slate-800">Gap identified:</strong>{' '}
                        {activeLesson.teacherDiagnosis}
                      </p>
                      <p className="text-slate-700 leading-relaxed">
                        <strong className="text-slate-800">Coaching prompt:</strong>{' '}
                        {activeLesson.teacherCoachingFeedback}
                      </p>
                    </div>

                    <div className="space-y-1.5">
                      <div className="font-semibold text-slate-900">
                        Distilled &lt;reasoning&gt; Trace (for CoT SFT)
                      </div>
                      <pre className="p-3 bg-slate-950 text-slate-100 font-mono text-[11px] rounded-lg whitespace-pre-wrap leading-relaxed">
                        {activeLesson.teacherReasoningTrace}
                      </pre>
                    </div>
                  </div>
                </>
              ) : (
                <div className="py-16 text-center text-sm text-slate-500">
                  Run your first teaching round to inspect student attempts, teacher Socratic critiques, and distilled reasoning traces.
                </div>
              )}
            </div>
          </div>

          {/* One-Click Bridge: Stage Distilled JSONL & Launch Vertex AI Fine-Tuning Job */}
          <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Export Distilled Dataset & Launch Vertex AI Fine-Tuning
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Compile accepted teaching rounds into a Vertex-ready JSONL dataset, stage it to Cloud Storage, and pre-configure a DPO or CoT Distillation job.
                </p>
              </div>

              <div
                role="group"
                aria-label="Distillation dataset format"
                className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg self-start lg:self-auto"
              >
                <button
                  type="button"
                  onClick={() => setExportFormat('dpo')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    exportFormat === 'dpo'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  DPO Pairs ({metrics.minedDpoCount})
                </button>
                <button
                  type="button"
                  onClick={() => setExportFormat('sft')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    exportFormat === 'sft'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  CoT SFT ({metrics.acceptedSftCount})
                </button>
              </div>
            </div>

            {stageError && (
              <div role="alert" className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-800">
                {stageError}
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-end">
              <div className="lg:col-span-6">
                <label htmlFor="distill-bucket-uri" className="block text-xs font-medium text-slate-700 mb-1.5">
                  Target Cloud Storage Bucket Prefix
                </label>
                <input
                  id="distill-bucket-uri"
                  type="text"
                  value={targetBucketUri}
                  onChange={(e) => setTargetBucketUri(e.target.value)}
                  className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>

              <div className="lg:col-span-6 flex flex-wrap items-center justify-start lg:justify-end gap-2.5">
                {exportFormat === 'sft' && (
                  <label className="inline-flex items-center gap-2 text-xs text-slate-700 mr-auto lg:mr-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={includeReasoningTrace}
                      onChange={(e) => setIncludeReasoningTrace(e.target.checked)}
                      className="rounded border-slate-300 text-blue-600 focus:ring-blue-600"
                    />
                    <span>Embed &lt;reasoning&gt; trace</span>
                  </label>
                )}

                <button
                  type="button"
                  onClick={() => setShowJsonlPreview((p) => !p)}
                  className="px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap"
                >
                  {showJsonlPreview ? 'Hide JSONL' : `Preview JSONL (${exportRowCount})`}
                </button>

                <button
                  type="button"
                  disabled={exportRowCount === 0}
                  onClick={handleDownloadJsonl}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap disabled:opacity-50"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Download</span>
                </button>

                <button
                  type="button"
                  disabled={stagingToVertex || exportRowCount === 0}
                  onClick={handleStageAndLaunchClick}
                  className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-lg transition-colors whitespace-nowrap disabled:opacity-50"
                >
                  <Rocket className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>
                    {stagingToVertex
                      ? 'Staging to GCS...'
                      : `Stage & Launch ${exportFormat === 'dpo' ? 'DPO' : 'Distillation'} Job`}
                  </span>
                </button>
              </div>
            </div>

            {showJsonlPreview && (
              <pre className="bg-slate-950 text-slate-100 font-mono text-xs p-4 rounded-lg overflow-x-auto max-h-60 leading-relaxed">
                <code>{generatedJsonl || '# No accepted records yet.'}</code>
              </pre>
            )}
          </section>
        </>
      )}
    </div>
  );
}
