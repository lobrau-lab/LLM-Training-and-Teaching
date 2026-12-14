import crypto from 'node:crypto';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import {
  DifficultyTier,
  RubricScores,
  TeachingLesson,
  TeachingSession,
} from '../src/lib/trainingTypes';

const ALLOWED_TEACHER_MODELS = new Set(['gemini-4-hydrogen']);
const ALLOWED_STUDENT_MODELS = new Set(['gemini-3.5-flash-lite']);

function createGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    const err = new Error(
      'GEMINI_API_KEY is not configured in server secrets. Add a valid Gemini API key in Settings > Secrets to run live Teacher-Student LLM teaching rounds.',
    ) as Error & { statusCode?: number };
    err.statusCode = 503;
    throw err;
  }

  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

export function isGeminiConfigured(): boolean {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  return Boolean(apiKey && apiKey !== 'MY_GEMINI_API_KEY');
}

function clampScore(value: unknown): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return 50;
  return Math.max(0, Math.min(100, Math.round(n)));
}

function averageRubric(rubric: RubricScores): number {
  return Math.round(
    (rubric.accuracy + rubric.reasoningDepth + rubric.constraintAdherence + rubric.clarity) / 4,
  );
}

function pickNextDifficulty(existingLessons: TeachingLesson[], requested?: DifficultyTier): DifficultyTier {
  if (requested) return requested;
  const count = existingLessons.length;
  if (count === 0) return 'Foundation';
  if (count === 1) return 'Intermediate';
  return 'Adversarial';
}

export async function runLiveTeachingLesson(params: {
  session: TeachingSession;
  difficulty?: DifficultyTier;
  customPrompt?: string;
}): Promise<TeachingLesson> {
  const { session } = params;
  const ai = createGeminiClient();

  const teacherModel = ALLOWED_TEACHER_MODELS.has(session.teacherModel)
    ? session.teacherModel
    : 'gemini-4-hydrogen';
  const studentModel = ALLOWED_STUDENT_MODELS.has(session.studentModel)
    ? session.studentModel
    : 'gemini-3.5-flash-lite';

  const difficulty = pickNextDifficulty(session.lessons, params.difficulty);
  const previousTopics = session.lessons.map((l) => l.topicTag).slice(-6);

  // Stage 1: Teacher designs a challenge & rubric (or structures the user's custom prompt)
  const challengeResponse = await ai.models.generateContent({
    model: teacherModel,
    contents: params.customPrompt?.trim()
      ? `Create a concise grading rubric and short topic tag for this user-supplied challenge prompt.\nDomain Objective: ${session.domainObjective}\nDifficulty: ${difficulty}\nChallenge Prompt: ${params.customPrompt.trim()}`
      : `Design one realistic, concrete ${difficulty}-level training challenge prompt for a smaller student LLM being trained on: "${session.domainObjective}".\nTeaching Strategy: ${session.strategy}\nAvoid repeating these prior topics: ${previousTopics.join(', ') || 'None yet'}.\nKeep the challenge prompt focused (2–4 sentences) with explicit technical constraints so we can evaluate reasoning quality.`,
    config: {
      systemInstruction:
        'You are a Staff ML Curriculum Architect designing high-signal fine-tuning lessons for LLM distillation.',
      responseMimeType: 'application/json',
      thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          topicTag: {
            type: Type.STRING,
            description: 'Short 2–4 word topic label for this lesson.',
          },
          challengePrompt: {
            type: Type.STRING,
            description: 'The exact task prompt to give the student LLM.',
          },
          rubricCriteria: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
            description: '3 to 4 concrete, verifiable grading requirements.',
          },
        },
        required: ['topicTag', 'challengePrompt', 'rubricCriteria'],
      },
    },
  });

  const challengeParsed = JSON.parse((challengeResponse.text ?? '{}').trim()) as {
    topicTag?: string;
    challengePrompt?: string;
    rubricCriteria?: string[];
  };

  const topicTag = (challengeParsed.topicTag || `${difficulty} Lesson`).slice(0, 80);
  const challengePrompt = (params.customPrompt?.trim() || challengeParsed.challengePrompt || '').trim();
  const rubricCriteria = Array.isArray(challengeParsed.rubricCriteria) && challengeParsed.rubricCriteria.length > 0
    ? challengeParsed.rubricCriteria.slice(0, 5).map((c) => String(c))
    : ['Accurate technical solution', 'Explicit step-by-step reasoning', 'Adheres to all constraints'];

  if (!challengePrompt) {
    throw new Error('Teacher model returned an empty challenge prompt.');
  }

  // Stage 2: Student LLM attempts the challenge cold (compact zero-shot baseline)
  const studentInitialRes = await ai.models.generateContent({
    model: studentModel,
    contents: challengePrompt,
    config: {
      systemInstruction: `You are a compact student LLM (${session.targetVertexBaseModel}) answering cold before fine-tuning. Give a brief, direct answer in under 120 words without asking follow-up questions.`,
    },
  });

  const studentInitialResponse = (studentInitialRes.text ?? '').trim();
  if (!studentInitialResponse) {
    throw new Error('Student model returned an empty initial attempt.');
  }

  // Stage 3: Teacher grades the initial attempt and writes Socratic coaching feedback
  const critiqueRes = await ai.models.generateContent({
    model: teacherModel,
    contents: `Evaluate the Student LLM's initial attempt against the rubric and provide Socratic coaching feedback.\n\nDomain Objective: ${session.domainObjective}\nStrategy: ${session.strategy}\nChallenge Prompt:\n${challengePrompt}\n\nRubric Criteria:\n- ${rubricCriteria.join('\n- ')}\n\nStudent Initial Attempt:\n${studentInitialResponse}`,
    config: {
      systemInstruction:
        'You are an exacting Senior LLM Teacher conducting Socratic distillation. Grade strictly (a shallow or partial answer should score 40–72, not 90+). In teacherCoachingFeedback, give targeted hints and point out missing edge cases or reasoning steps so the student can produce a gold-standard revision.',
      responseMimeType: 'application/json',
      thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          accuracy: { type: Type.INTEGER, description: '0-100 score for factual/technical accuracy' },
          reasoningDepth: { type: Type.INTEGER, description: '0-100 score for depth of reasoning' },
          constraintAdherence: { type: Type.INTEGER, description: '0-100 score for following constraints' },
          clarity: { type: Type.INTEGER, description: '0-100 score for structure and clarity' },
          teacherDiagnosis: {
            type: Type.STRING,
            description: 'Concise 1-2 sentence diagnosis of gaps or errors in the initial response.',
          },
          teacherCoachingFeedback: {
            type: Type.STRING,
            description: 'Actionable Socratic coaching feedback (2-4 sentences) guiding the student to improve.',
          },
        },
        required: [
          'accuracy',
          'reasoningDepth',
          'constraintAdherence',
          'clarity',
          'teacherDiagnosis',
          'teacherCoachingFeedback',
        ],
      },
    },
  });

  const critiqueParsed = JSON.parse((critiqueRes.text ?? '{}').trim()) as {
    accuracy?: number;
    reasoningDepth?: number;
    constraintAdherence?: number;
    clarity?: number;
    teacherDiagnosis?: string;
    teacherCoachingFeedback?: string;
  };

  const initialRubric: RubricScores = {
    accuracy: clampScore(critiqueParsed.accuracy),
    reasoningDepth: clampScore(critiqueParsed.reasoningDepth),
    constraintAdherence: clampScore(critiqueParsed.constraintAdherence),
    clarity: clampScore(critiqueParsed.clarity),
  };
  const initialScore = averageRubric(initialRubric);
  const teacherDiagnosis =
    (critiqueParsed.teacherDiagnosis || 'Initial response missed key rubric details.').trim();
  const teacherCoachingFeedback =
    (critiqueParsed.teacherCoachingFeedback || 'Address every rubric constraint with concrete technical reasoning.').trim();

  // Stage 4: Student revises its answer guided by Teacher coaching
  const studentRevisionRes = await ai.models.generateContent({
    model: studentModel,
    contents: `Original Challenge:\n${challengePrompt}\n\nYour Previous Attempt:\n${studentInitialResponse}\n\nTeacher Coaching Feedback:\n${teacherCoachingFeedback}\n\nWrite an improved, thorough, production-grade revised response that fully resolves the teacher's critique.`,
    config: {
      systemInstruction: `You are a student LLM (${session.targetVertexBaseModel}) actively learning from a teacher LLM. Apply every piece of coaching feedback rigorously and produce a clear, complete final response (150–260 words).`,
    },
  });

  const studentRevisedResponse = (studentRevisionRes.text ?? '').trim();
  if (!studentRevisedResponse) {
    throw new Error('Student model returned an empty revised response.');
  }

  // Stage 5: Teacher grades the revision and distills a clean reasoning rationale trace
  const finalEvalRes = await ai.models.generateContent({
    model: teacherModel,
    contents: `Re-evaluate the Student LLM's REVISED response against the same rubric and distill a concise step-by-step reasoning rationale suitable for Chain-of-Thought fine-tuning.\n\nChallenge Prompt:\n${challengePrompt}\n\nRubric Criteria:\n- ${rubricCriteria.join('\n- ')}\n\nInitial Score: ${initialScore}/100\nStudent Revised Response:\n${studentRevisedResponse}`,
    config: {
      systemInstruction:
        'You are an LLM Distillation Evaluator. Score the revised response objectively across the 4 rubric dimensions and write a crisp 3-step reasoning trace capturing the key decision process.',
      responseMimeType: 'application/json',
      thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          accuracy: { type: Type.INTEGER },
          reasoningDepth: { type: Type.INTEGER },
          constraintAdherence: { type: Type.INTEGER },
          clarity: { type: Type.INTEGER },
          teacherReasoningTrace: {
            type: Type.STRING,
            description: 'Concise 3-step reasoning trace for CoT distillation.',
          },
        },
        required: ['accuracy', 'reasoningDepth', 'constraintAdherence', 'clarity', 'teacherReasoningTrace'],
      },
    },
  });

  const finalParsed = JSON.parse((finalEvalRes.text ?? '{}').trim()) as {
    accuracy?: number;
    reasoningDepth?: number;
    constraintAdherence?: number;
    clarity?: number;
    teacherReasoningTrace?: string;
  };

  const revisedRubric: RubricScores = {
    accuracy: clampScore(finalParsed.accuracy),
    reasoningDepth: clampScore(finalParsed.reasoningDepth),
    constraintAdherence: clampScore(finalParsed.constraintAdherence),
    clarity: clampScore(finalParsed.clarity),
  };
  const revisedScore = averageRubric(revisedRubric);
  const masteryGain = revisedScore - initialScore;

  return {
    id: `lsn-${crypto.randomBytes(5).toString('hex')}`,
    lessonNumber: session.lessons.length + 1,
    difficulty,
    topicTag,
    challengePrompt,
    rubricCriteria,
    studentInitialResponse,
    initialScore,
    initialRubric,
    teacherDiagnosis,
    teacherCoachingFeedback,
    studentRevisedResponse,
    teacherReasoningTrace: (
      finalParsed.teacherReasoningTrace ||
      '1. Identify core technical constraints.\n2. Eliminate unsafe or naive defaults.\n3. Verify production-ready solution against rubric.'
    ).trim(),
    revisedScore,
    revisedRubric,
    masteryGain,
    acceptedForTraining: revisedScore >= session.minAcceptanceScore,
    createdAt: new Date().toISOString(),
  };
}
