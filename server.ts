import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import dotenv from 'dotenv';
import express, { NextFunction, Request, Response } from 'express';
import multer from 'multer';
import { z } from 'zod';
import { createServer as createViteServer } from 'vite';
import { BUILT_IN_SCRIPT_TEMPLATES } from './src/lib/scriptTemplates';
import {
  formatLessonsToDpoJsonl,
  formatLessonsToSftJsonl,
} from './src/lib/distillation';
import {
  TeachingSession,
  TrainingJobConfig,
  TrainingScriptTemplate,
} from './src/lib/trainingTypes';
import { validateTrainingJobConfig } from './src/lib/validation';
import { jobStore } from './server/jobStore';
import { runLiveTeachingLesson } from './server/distillationService';
import {
  cancelTrainingJob,
  getCloudConnectionStatus,
  refreshLiveJobIfNeeded,
  stageDatasetFile,
  submitTrainingJob,
} from './server/vertexService';

dotenv.config();

const PORT = Number(process.env.PORT) || 3000;
const IS_PRODUCTION = process.env.NODE_ENV === 'production';

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 10 * 1024 * 1024, // 10 MB max for JSONL upload
    files: 1,
  },
  fileFilter: (_req, file, cb) => {
    const lower = file.originalname.toLowerCase();
    if (lower.endsWith('.jsonl') || lower.endsWith('.ndjson') || file.mimetype === 'application/jsonl' || file.mimetype === 'application/x-ndjson' || file.mimetype === 'text/plain' || file.mimetype === 'application/octet-stream') {
      cb(null, true);
    } else {
      cb(new Error('Only .jsonl files are supported for dataset staging.'));
    }
  },
});

const jobSubmissionSchema = z.object({
  displayName: z.string().min(3).max(100),
  projectId: z.string().min(6).max(30),
  region: z.string().min(3).max(40),
  baseModel: z.string().min(2).max(120),
  trainingObjective: z.enum(['SFT', 'DPO', 'DISTILLATION']).optional(),
  sourceSessionId: z.string().max(80).optional(),
  sourceSessionTitle: z.string().max(160).optional(),
  jobType: z.enum(['CustomContainerTrainingJob', 'CustomPythonPackageTrainingJob']),
  containerImageUri: z.string().min(5).max(300),
  pythonPackageUri: z.string().max(400).optional(),
  pythonModuleName: z.string().max(120).optional(),
  datasetUri: z.string().min(8).max(500),
  outputModelUri: z.string().min(6).max(500),
  machineType: z.string().min(3).max(60),
  acceleratorType: z.string().min(3).max(60),
  acceleratorCount: z.number().int().min(0).max(8),
  hyperparameters: z.object({
    epochs: z.number().int().min(1).max(100),
    learningRate: z.number().positive().max(0.1),
    batchSize: z.number().int().min(1).max(512),
    warmupRatio: z.number().min(0).max(0.5).optional(),
    loraRank: z.number().int().min(4).max(256).optional(),
    lrScheduler: z.enum(['cosine', 'linear', 'constant_with_warmup']).optional(),
    weightDecay: z.number().min(0).max(0.5).optional(),
    gradientAccumulationSteps: z.number().int().min(1).max(64).optional(),
    maxSeqLength: z.number().int().min(256).max(16384).optional(),
    dpoBeta: z.number().min(0.01).max(1.0).optional(),
  }),
  scriptMode: z.enum(['template', 'custom', 'none']),
  scriptTemplateId: z.string().max(100).optional(),
  scriptName: z.string().max(140).optional(),
  trainingScript: z.string().max(60000).optional(),
});

const customScriptSchema = z.object({
  name: z.string().min(3).max(120),
  category: z.enum([
    'LoRA / PEFT',
    'DPO Alignment',
    'Distillation',
    'Supervised Tuning',
    'Full SFT',
    'Custom Container',
  ]),
  framework: z.string().min(2).max(100),
  description: z.string().min(5).max(400),
  recommendedJobType: z.enum(['CustomContainerTrainingJob', 'CustomPythonPackageTrainingJob']),
  defaultContainerUri: z.string().min(5).max(300),
  compatibleModels: z.array(z.string().max(80)).max(12),
  code: z.string().min(20).max(60000),
});

const createTeachingSessionSchema = z.object({
  title: z.string().min(3).max(120),
  domainObjective: z.string().min(10).max(800),
  teacherModel: z.enum(['gemini-4-hydrogen']),
  studentModel: z.enum(['gemini-3.5-flash-lite']),
  targetVertexBaseModel: z.string().min(2).max(100),
  strategy: z.enum([
    'socratic-coaching',
    'cot-distillation',
    'adversarial-redteam',
    'dpo-preference-mining',
  ]),
  minAcceptanceScore: z.number().int().min(50).max(98).default(80),
});

const runLessonSchema = z.object({
  difficulty: z.enum(['Foundation', 'Intermediate', 'Adversarial']).optional(),
  customPrompt: z.string().max(2000).optional(),
});

const stageSessionDatasetSchema = z.object({
  format: z.enum(['sft', 'dpo']),
  includeReasoningTrace: z.boolean().optional(),
  targetBucketUri: z.string().min(6).max(400),
});

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '2mb' }));

  // Cloud connection status (never exposes credentials or secrets)
  app.get('/api/status', (_req: Request, res: Response) => {
    res.json(getCloudConnectionStatus());
  });

  // List all submitted fine-tuning jobs
  app.get('/api/jobs', async (_req: Request, res: Response, next: NextFunction) => {
    try {
      const jobs = jobStore.listJobs();
      const synced = await Promise.all(jobs.map((job) => refreshLiveJobIfNeeded(job)));
      res.json({ jobs: synced });
    } catch (err) {
      next(err);
    }
  });

  // Get single job detail + logs
  app.get('/api/jobs/:id', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const jobId = String(req.params.id || '');
      if (!/^[a-zA-Z0-9_-]{3,80}$/.test(jobId)) {
        res.status(400).json({ error: 'Invalid job ID format.' });
        return;
      }
      const job = jobStore.getJob(jobId);
      if (!job) {
        res.status(404).json({ error: 'Training job not found.' });
        return;
      }
      const synced = await refreshLiveJobIfNeeded(job);
      res.json({ job: synced });
    } catch (err) {
      next(err);
    }
  });

  // Submit a new Vertex AI fine-tuning job
  app.post('/api/jobs', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const parsed = jobSubmissionSchema.safeParse(req.body);
      if (!parsed.success) {
        res.status(400).json({
          error: 'Invalid training job configuration.',
          details: parsed.error.flatten().fieldErrors,
        });
        return;
      }

      const config = parsed.data as TrainingJobConfig;
      const domainErrors = validateTrainingJobConfig(config);
      if (Object.keys(domainErrors).length > 0) {
        res.status(400).json({
          error: 'Training job validation failed.',
          fieldErrors: domainErrors,
        });
        return;
      }

      const created = await submitTrainingJob(config);
      res.status(201).json({ job: created });
    } catch (err) {
      next(err);
    }
  });

  // Cancel a pending or running training job
  app.post('/api/jobs/:id/cancel', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const jobId = String(req.params.id || '');
      if (!/^[a-zA-Z0-9_-]{3,80}$/.test(jobId)) {
        res.status(400).json({ error: 'Invalid job ID format.' });
        return;
      }
      const updated = await cancelTrainingJob(jobId);
      if (!updated) {
        res.status(404).json({ error: 'Training job not found.' });
        return;
      }
      res.json({ job: updated });
    } catch (err) {
      next(err);
    }
  });

  // Upload and stage a local JSONL dataset to Google Cloud Storage
  app.post('/api/datasets/upload', upload.single('dataset'), async (req: Request, res: Response, next: NextFunction) => {
    try {
      if (!req.file) {
        res.status(400).json({ error: 'Attach a .jsonl file under the "dataset" form field.' });
        return;
      }
      const targetBucketUri = String(req.body?.targetBucketUri || '').trim();
      if (!targetBucketUri) {
        res.status(400).json({ error: 'Specify a target Cloud Storage URI (e.g. gs://my-bucket/datasets).' });
        return;
      }

      const result = await stageDatasetFile({
        fileName: req.file.originalname,
        buffer: req.file.buffer,
        targetBucketUri,
      });

      res.status(201).json({ dataset: result });
    } catch (err) {
      if (err instanceof Error) {
        res.status(400).json({ error: err.message });
        return;
      }
      next(err);
    }
  });

  // Training Scripts Library (built-in + user-saved custom scripts)
  app.get('/api/scripts', (_req: Request, res: Response) => {
    res.json({
      builtIn: BUILT_IN_SCRIPT_TEMPLATES,
      custom: jobStore.listCustomScripts(),
    });
  });

  app.post('/api/scripts', (req: Request, res: Response) => {
    const parsed = customScriptSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({
        error: 'Invalid training script payload.',
        details: parsed.error.flatten().fieldErrors,
      });
      return;
    }

    const script: TrainingScriptTemplate = {
      id: `custom-${crypto.randomBytes(5).toString('hex')}`,
      name: parsed.data.name,
      category: parsed.data.category,
      framework: parsed.data.framework,
      compatibleModels: parsed.data.compatibleModels,
      description: parsed.data.description,
      recommendedJobType: parsed.data.recommendedJobType,
      defaultContainerUri: parsed.data.defaultContainerUri,
      code: parsed.data.code,
      isCustom: true,
      createdAt: new Date().toISOString(),
    };

    const saved = jobStore.addCustomScript(script);
    res.status(201).json({ script: saved });
  });

  app.delete('/api/scripts/:id', (req: Request, res: Response) => {
    const id = String(req.params.id || '');
    if (!/^custom-[a-z0-9]{10}$/.test(id)) {
      res.status(400).json({ error: 'Only custom user scripts can be deleted.' });
      return;
    }
    const deleted = jobStore.deleteCustomScript(id);
    if (!deleted) {
      res.status(404).json({ error: 'Custom script not found.' });
      return;
    }
    res.json({ deleted: true });
  });

  // Teacher-Student LLM Distillation Studio Routes
  app.get('/api/distillation/sessions', (_req: Request, res: Response) => {
    res.json({ sessions: jobStore.listTeachingSessions() });
  });

  app.post('/api/distillation/sessions', (req: Request, res: Response) => {
    const parsed = createTeachingSessionSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({
        error: 'Invalid teaching session configuration.',
        details: parsed.error.flatten().fieldErrors,
      });
      return;
    }

    const now = new Date().toISOString();
    const session: TeachingSession = {
      id: `ts-${crypto.randomBytes(5).toString('hex')}`,
      title: parsed.data.title.trim(),
      domainObjective: parsed.data.domainObjective.trim(),
      teacherModel: parsed.data.teacherModel,
      studentModel: parsed.data.studentModel,
      targetVertexBaseModel: parsed.data.targetVertexBaseModel,
      strategy: parsed.data.strategy,
      minAcceptanceScore: parsed.data.minAcceptanceScore,
      createdAt: now,
      updatedAt: now,
      lessons: [],
    };

    const created = jobStore.addTeachingSession(session);
    res.status(201).json({ session: created });
  });

  app.post('/api/distillation/sessions/:id/teach', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const sessionId = String(req.params.id || '');
      if (!/^[a-zA-Z0-9_-]{3,80}$/.test(sessionId)) {
        res.status(400).json({ error: 'Invalid teaching session ID.' });
        return;
      }

      const session = jobStore.getTeachingSession(sessionId);
      if (!session) {
        res.status(404).json({ error: 'Teaching session not found.' });
        return;
      }

      const parsed = runLessonSchema.safeParse(req.body ?? {});
      if (!parsed.success) {
        res.status(400).json({ error: 'Invalid lesson parameters.' });
        return;
      }

      const lesson = await runLiveTeachingLesson({
        session,
        difficulty: parsed.data.difficulty,
        customPrompt: parsed.data.customPrompt,
      });

      const updatedSession = jobStore.updateTeachingSession(sessionId, (existing) => ({
        ...existing,
        updatedAt: new Date().toISOString(),
        lessons: [...existing.lessons, lesson],
      }));

      res.status(201).json({ lesson, session: updatedSession });
    } catch (err) {
      const typed = err as Error & { statusCode?: number };
      if (typed.statusCode) {
        res.status(typed.statusCode).json({ error: typed.message });
        return;
      }
      next(err);
    }
  });

  app.post('/api/distillation/sessions/:id/stage-dataset', async (req: Request, res: Response, next: NextFunction) => {
    try {
      const sessionId = String(req.params.id || '');
      if (!/^[a-zA-Z0-9_-]{3,80}$/.test(sessionId)) {
        res.status(400).json({ error: 'Invalid teaching session ID.' });
        return;
      }

      const session = jobStore.getTeachingSession(sessionId);
      if (!session) {
        res.status(404).json({ error: 'Teaching session not found.' });
        return;
      }

      const parsed = stageSessionDatasetSchema.safeParse(req.body);
      if (!parsed.success) {
        res.status(400).json({ error: 'Invalid dataset staging options.' });
        return;
      }

      const jsonlText =
        parsed.data.format === 'dpo'
          ? formatLessonsToDpoJsonl(session.lessons)
          : formatLessonsToSftJsonl(session.lessons, parsed.data.includeReasoningTrace ?? true);

      if (!jsonlText.trim()) {
        res.status(400).json({
          error:
            parsed.data.format === 'dpo'
              ? 'No qualifying DPO pairs yet. Run at least one teaching lesson where the student improves above the acceptance threshold.'
              : 'No accepted lessons yet. Run a teaching lesson above the acceptance threshold before staging.',
        });
        return;
      }

      const safeSlug = session.title
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, 40) || 'distilled';

      const staged = await stageDatasetFile({
        fileName: `${safeSlug}-${parsed.data.format}.jsonl`,
        buffer: Buffer.from(jsonlText + '\n', 'utf-8'),
        targetBucketUri: parsed.data.targetBucketUri,
      });

      const updatedSession = jobStore.updateTeachingSession(sessionId, (existing) => ({
        ...existing,
        updatedAt: new Date().toISOString(),
        stagedDatasetUri: staged.gcsUri,
        stagedFormat: parsed.data.format,
      }));

      res.status(201).json({ dataset: staged, session: updatedSession });
    } catch (err) {
      if (err instanceof Error) {
        res.status(400).json({ error: err.message });
        return;
      }
      next(err);
    }
  });

  // Structured API error handler (no stack traces leaked to browser)
  app.use('/api', (err: unknown, _req: Request, res: Response, _next: NextFunction) => {
    const message = err instanceof Error ? err.message : 'Unexpected server error.';
    const status = err instanceof multer.MulterError ? 400 : 500;
    res.status(status).json({ error: message });
  });

  if (!IS_PRODUCTION) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      const indexFile = path.resolve(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Google Cloud LLM Training Console listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
