import { ChangeEvent, FormEvent, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Code2,
  Copy,
  CopyCheck,
  Download,
  GraduationCap,
  Play,
  Save,
  Sliders,
  Upload,
} from 'lucide-react';
import {
  ACCELERATOR_TYPES,
  BASE_MODELS,
  GCP_REGIONS,
  LrSchedulerType,
  MACHINE_TYPES,
  ScriptMode,
  StagedDatasetResult,
  TrainingJobConfig,
  TrainingObjective,
  TrainingScriptTemplate,
  VertexJobType,
} from '../lib/trainingTypes';
import {
  estimateHourlyCostUsd,
  validateTrainingJobConfig,
  ValidationErrors,
} from '../lib/validation';
import {
  assessVramFeasibility,
  recommendHyperparameters,
} from '../lib/distillation';
import { generateVertexPythonSdkSnippet } from '../lib/scriptTemplates';
import { uploadDatasetJsonl } from '../lib/api';

interface LaunchJobViewProps {
  defaultProjectId: string;
  defaultRegion: string;
  scripts: TrainingScriptTemplate[];
  initialDraft: Partial<TrainingJobConfig> | null;
  onSubmitJob: (config: TrainingJobConfig) => Promise<void>;
  onSaveCustomScript: (script: {
    name: string;
    category: TrainingScriptTemplate['category'];
    framework: string;
    description: string;
    recommendedJobType: VertexJobType;
    defaultContainerUri: string;
    compatibleModels: string[];
    code: string;
  }) => Promise<TrainingScriptTemplate>;
  onCancel: () => void;
}

const SAMPLE_JSONL_CONTENT = [
  JSON.stringify({
    input_text: 'Summarize the SLA response window for Priority-1 cloud incidents.',
    output_text: 'Priority-1 production incidents receive an initial engineering response within 15 minutes and continuous hourly updates until resolved.',
  }),
  JSON.stringify({
    input_text: 'How do I export a Vertex AI tuned model to Cloud Storage?',
    output_text: 'Specify a baseOutputDirectory gs:// URI when launching the CustomContainerTrainingJob so checkpoints and final weights are written directly to Cloud Storage.',
  }),
  JSON.stringify({
    input_text: 'What JSONL keys are recommended for instruction fine-tuning?',
    output_text: 'Provide one JSON object per line containing input_text and output_text (or prompt and completion) string fields.',
  }),
].join('\n');

const CUSTOM_SCRIPT_STARTER = `"""Custom Vertex AI LLM Fine-Tuning Script."""
import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--dataset_uri", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=os.environ.get("AIP_MODEL_DIR", "./outputs"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    print(f"Starting custom fine-tuning for {args.base_model} using {args.dataset_uri}")
    # Add your PyTorch / Transformers / JAX training loop here and write artifacts to args.output_dir


if __name__ == "__main__":
    main()
`;

export function LaunchJobView({
  defaultProjectId,
  defaultRegion,
  scripts,
  initialDraft,
  onSubmitJob,
  onSaveCustomScript,
  onCancel,
}: LaunchJobViewProps) {
  const firstTemplate = scripts[0];

  const [displayName, setDisplayName] = useState(
    initialDraft?.displayName || `gemma2-sft-${new Date().toISOString().slice(5, 10).replace('-', '')}`,
  );
  const [projectId, setProjectId] = useState(initialDraft?.projectId || defaultProjectId);
  const [region, setRegion] = useState(initialDraft?.region || defaultRegion);
  const [baseModel, setBaseModel] = useState(initialDraft?.baseModel || 'gemma-2-9b-it');
  const [trainingObjective, setTrainingObjective] = useState<TrainingObjective>(
    initialDraft?.trainingObjective || 'SFT',
  );
  const [sourceSessionId, setSourceSessionId] = useState<string | undefined>(
    initialDraft?.sourceSessionId,
  );
  const [sourceSessionTitle, setSourceSessionTitle] = useState<string | undefined>(
    initialDraft?.sourceSessionTitle,
  );
  const [jobType, setJobType] = useState<VertexJobType>(
    initialDraft?.jobType || 'CustomContainerTrainingJob',
  );
  const [containerImageUri, setContainerImageUri] = useState(
    initialDraft?.containerImageUri ||
      'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
  );
  const [pythonPackageUri, setPythonPackageUri] = useState(
    initialDraft?.pythonPackageUri || 'gs://vertex-ml-code-4029/packages/trainer-0.1.tar.gz',
  );
  const [pythonModuleName, setPythonModuleName] = useState(
    initialDraft?.pythonModuleName || 'trainer.task',
  );
  const [datasetUri, setDatasetUri] = useState(
    initialDraft?.datasetUri || 'gs://vertex-ml-datasets-4029/instructions/train.jsonl',
  );
  const [outputModelUri, setOutputModelUri] = useState(
    initialDraft?.outputModelUri || 'gs://vertex-ml-models-4029/gemma2-9b-custom',
  );
  const [machineType, setMachineType] = useState(initialDraft?.machineType || 'g2-standard-12');
  const [acceleratorType, setAcceleratorType] = useState(
    initialDraft?.acceleratorType || 'NVIDIA_L4',
  );
  const [acceleratorCount, setAcceleratorCount] = useState(initialDraft?.acceleratorCount ?? 1);
  const [epochs, setEpochs] = useState(String(initialDraft?.hyperparameters?.epochs ?? 3));
  const [learningRate, setLearningRate] = useState(
    String(initialDraft?.hyperparameters?.learningRate ?? 0.0002),
  );
  const [batchSize, setBatchSize] = useState(String(initialDraft?.hyperparameters?.batchSize ?? 16));
  const [loraRank, setLoraRank] = useState(String(initialDraft?.hyperparameters?.loraRank ?? 16));
  const [lrScheduler, setLrScheduler] = useState<LrSchedulerType>(
    initialDraft?.hyperparameters?.lrScheduler || 'cosine',
  );
  const [gradAccumSteps, setGradAccumSteps] = useState(
    String(initialDraft?.hyperparameters?.gradientAccumulationSteps ?? 2),
  );
  const [maxSeqLength, setMaxSeqLength] = useState(
    String(initialDraft?.hyperparameters?.maxSeqLength ?? 2048),
  );
  const [dpoBeta, setDpoBeta] = useState(
    String(initialDraft?.hyperparameters?.dpoBeta ?? 0.1),
  );

  const [scriptMode, setScriptMode] = useState<ScriptMode>(initialDraft?.scriptMode || 'template');
  const [selectedTemplateId, setSelectedTemplateId] = useState(
    initialDraft?.scriptTemplateId || firstTemplate?.id || 'gemma2-lora-sft',
  );
  const [customScriptName, setCustomScriptName] = useState(
    initialDraft?.scriptName || 'custom_finetune.py',
  );
  const [customScriptCode, setCustomScriptCode] = useState(
    initialDraft?.scriptMode === 'custom' && initialDraft?.trainingScript
      ? initialDraft.trainingScript
      : CUSTOM_SCRIPT_STARTER,
  );

  // Dataset upload & staging state
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [stagingBucketInput, setStagingBucketInput] = useState(
    'gs://vertex-ml-datasets-4029/staged',
  );
  const [uploadingFile, setUploadingFile] = useState(false);
  const [stagedDataset, setStagedDataset] = useState<StagedDatasetResult | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Submission & helper UI state
  const [errors, setErrors] = useState<ValidationErrors>({});
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [showSdkPreview, setShowSdkPreview] = useState(false);
  const [copiedSdk, setCopiedSdk] = useState(false);
  const [savingScript, setSavingScript] = useState(false);
  const [savedScriptNotice, setSavedScriptNotice] = useState<string | null>(null);

  useEffect(() => {
    if (!initialDraft) return;
    if (initialDraft.displayName) setDisplayName(initialDraft.displayName);
    if (initialDraft.projectId) setProjectId(initialDraft.projectId);
    if (initialDraft.region) setRegion(initialDraft.region);
    if (initialDraft.baseModel) setBaseModel(initialDraft.baseModel);
    if (initialDraft.trainingObjective) setTrainingObjective(initialDraft.trainingObjective);
    setSourceSessionId(initialDraft.sourceSessionId);
    setSourceSessionTitle(initialDraft.sourceSessionTitle);
    if (initialDraft.jobType) setJobType(initialDraft.jobType);
    if (initialDraft.containerImageUri) setContainerImageUri(initialDraft.containerImageUri);
    if (initialDraft.pythonPackageUri) setPythonPackageUri(initialDraft.pythonPackageUri);
    if (initialDraft.pythonModuleName) setPythonModuleName(initialDraft.pythonModuleName);
    if (initialDraft.datasetUri) setDatasetUri(initialDraft.datasetUri);
    if (initialDraft.outputModelUri) setOutputModelUri(initialDraft.outputModelUri);
    if (initialDraft.machineType) setMachineType(initialDraft.machineType);
    if (initialDraft.acceleratorType) setAcceleratorType(initialDraft.acceleratorType);
    if (initialDraft.acceleratorCount !== undefined) setAcceleratorCount(initialDraft.acceleratorCount);
    if (initialDraft.hyperparameters) {
      setEpochs(String(initialDraft.hyperparameters.epochs));
      setLearningRate(String(initialDraft.hyperparameters.learningRate));
      setBatchSize(String(initialDraft.hyperparameters.batchSize));
      if (initialDraft.hyperparameters.loraRank) {
        setLoraRank(String(initialDraft.hyperparameters.loraRank));
      }
      if (initialDraft.hyperparameters.lrScheduler) {
        setLrScheduler(initialDraft.hyperparameters.lrScheduler);
      }
      if (initialDraft.hyperparameters.gradientAccumulationSteps) {
        setGradAccumSteps(String(initialDraft.hyperparameters.gradientAccumulationSteps));
      }
      if (initialDraft.hyperparameters.maxSeqLength) {
        setMaxSeqLength(String(initialDraft.hyperparameters.maxSeqLength));
      }
      if (initialDraft.hyperparameters.dpoBeta) {
        setDpoBeta(String(initialDraft.hyperparameters.dpoBeta));
      }
    }
    if (initialDraft.scriptMode) setScriptMode(initialDraft.scriptMode);
    if (initialDraft.scriptTemplateId) setSelectedTemplateId(initialDraft.scriptTemplateId);
    if (initialDraft.scriptMode === 'custom' && initialDraft.trainingScript) {
      setCustomScriptCode(initialDraft.trainingScript);
      if (initialDraft.scriptName) setCustomScriptName(initialDraft.scriptName);
    }
  }, [initialDraft]);

  const selectedTemplate = useMemo(
    () => scripts.find((s) => s.id === selectedTemplateId) || scripts[0],
    [scripts, selectedTemplateId],
  );

  const selectedModelMeta = useMemo(
    () => BASE_MODELS.find((m) => m.id === baseModel),
    [baseModel],
  );

  const hourlyEstimate = useMemo(
    () => estimateHourlyCostUsd(machineType, acceleratorType, acceleratorCount),
    [machineType, acceleratorType, acceleratorCount],
  );

  const vramCheck = useMemo(
    () =>
      assessVramFeasibility({
        baseModel,
        acceleratorType,
        acceleratorCount,
        loraRank: loraRank ? Number(loraRank) : undefined,
        batchSize: Number(batchSize) || 8,
        maxSeqLength: Number(maxSeqLength) || 2048,
        objective: trainingObjective,
      }),
    [baseModel, acceleratorType, acceleratorCount, loraRank, batchSize, maxSeqLength, trainingObjective],
  );

  const recommendedPreset = useMemo(
    () => recommendHyperparameters(baseModel, trainingObjective),
    [baseModel, trainingObjective],
  );

  function applyRecommendedPreset() {
    setEpochs(String(recommendedPreset.epochs));
    setLearningRate(String(recommendedPreset.learningRate));
    setBatchSize(String(recommendedPreset.batchSize));
    setGradAccumSteps(String(recommendedPreset.gradientAccumulationSteps));
    setLoraRank(recommendedPreset.loraRank ? String(recommendedPreset.loraRank) : '');
    setLrScheduler(recommendedPreset.lrScheduler);
    setMaxSeqLength(String(recommendedPreset.maxSeqLength));
    setDpoBeta(String(recommendedPreset.dpoBeta));
  }

  function handleObjectiveChange(nextObj: TrainingObjective) {
    setTrainingObjective(nextObj);
    if (scriptMode === 'template') {
      if (nextObj === 'DPO') {
        const dpoTpl = scripts.find((s) => s.id === 'trl-dpo-alignment');
        if (dpoTpl) setSelectedTemplateId(dpoTpl.id);
      } else if (nextObj === 'DISTILLATION') {
        const cotTpl = scripts.find((s) => s.id === 'cot-teacher-distillation');
        if (cotTpl) setSelectedTemplateId(cotTpl.id);
      } else {
        const sftTpl = scripts.find((s) => s.id === 'gemma2-lora-sft');
        if (sftTpl) setSelectedTemplateId(sftTpl.id);
      }
    }
  }

  const currentConfig: TrainingJobConfig = useMemo(() => {
    const resolvedScript =
      scriptMode === 'template'
        ? selectedTemplate?.code
        : scriptMode === 'custom'
          ? customScriptCode
          : undefined;

    const resolvedScriptName =
      scriptMode === 'template'
        ? selectedTemplate?.name
        : scriptMode === 'custom'
          ? customScriptName.trim() || 'custom_finetune.py'
          : undefined;

    return {
      displayName: displayName.trim(),
      projectId: projectId.trim(),
      region,
      baseModel,
      trainingObjective,
      sourceSessionId,
      sourceSessionTitle,
      jobType,
      containerImageUri: containerImageUri.trim(),
      pythonPackageUri:
        jobType === 'CustomPythonPackageTrainingJob' ? pythonPackageUri.trim() : undefined,
      pythonModuleName:
        jobType === 'CustomPythonPackageTrainingJob' ? pythonModuleName.trim() : undefined,
      datasetUri: datasetUri.trim(),
      outputModelUri: outputModelUri.trim(),
      machineType,
      acceleratorType,
      acceleratorCount:
        acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED' ? 0 : acceleratorCount,
      hyperparameters: {
        epochs: Number(epochs),
        learningRate: Number(learningRate),
        batchSize: Number(batchSize),
        loraRank: loraRank ? Number(loraRank) : undefined,
        lrScheduler,
        gradientAccumulationSteps: Number(gradAccumSteps) || 1,
        maxSeqLength: Number(maxSeqLength) || 2048,
        dpoBeta: trainingObjective === 'DPO' ? Number(dpoBeta) || 0.1 : undefined,
      },
      scriptMode,
      scriptTemplateId: scriptMode === 'template' ? selectedTemplate?.id : undefined,
      scriptName: resolvedScriptName,
      trainingScript: resolvedScript,
    };
  }, [
    displayName,
    projectId,
    region,
    baseModel,
    trainingObjective,
    sourceSessionId,
    sourceSessionTitle,
    jobType,
    containerImageUri,
    pythonPackageUri,
    pythonModuleName,
    datasetUri,
    outputModelUri,
    machineType,
    acceleratorType,
    acceleratorCount,
    epochs,
    learningRate,
    batchSize,
    loraRank,
    lrScheduler,
    gradAccumSteps,
    maxSeqLength,
    dpoBeta,
    scriptMode,
    selectedTemplate,
    customScriptName,
    customScriptCode,
  ]);

  const sdkSnippet = useMemo(
    () => generateVertexPythonSdkSnippet(currentConfig),
    [currentConfig],
  );

  function handleBaseModelChange(nextModelId: string) {
    setBaseModel(nextModelId);
    const model = BASE_MODELS.find((m) => m.id === nextModelId);
    if (model) {
      setMachineType(model.recommendedMachine);
      setAcceleratorType(model.recommendedAccelerator);
      setContainerImageUri(model.defaultContainerUri);
    }
  }

  async function handleFileSelect(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    setUploadingFile(true);

    try {
      const result = await uploadDatasetJsonl(file, stagingBucketInput);
      setStagedDataset(result);
      setDatasetUri(result.gcsUri);
      setErrors((prev) => ({ ...prev, datasetUri: undefined }));
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Failed to upload dataset.');
    } finally {
      setUploadingFile(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  }

  function handleDownloadSampleJsonl() {
    const blob = new Blob([SAMPLE_JSONL_CONTENT + '\n'], {
      type: 'application/jsonl;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'sample-llm-finetune.jsonl';
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleSaveCustomToLibrary() {
    if (customScriptCode.trim().length < 20) {
      setErrors((prev) => ({
        ...prev,
        trainingScript: 'Paste at least 20 characters before saving to the library.',
      }));
      return;
    }
    setSavingScript(true);
    setSavedScriptNotice(null);
    try {
      const saved = await onSaveCustomScript({
        name: customScriptName.trim() || 'Custom Training Script',
        category: 'Custom Container',
        framework: 'Custom Python Script',
        description: `Custom fine-tuning script saved from Launch Job (${baseModel}).`,
        recommendedJobType: jobType,
        defaultContainerUri: containerImageUri.trim(),
        compatibleModels: [baseModel],
        code: customScriptCode,
      });
      setSavedScriptNotice(`Saved "${saved.name}" to your Training Scripts library.`);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Could not save script.');
    } finally {
      setSavingScript(false);
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setSubmitError(null);

    const validationErrors = validateTrainingJobConfig(currentConfig);
    setErrors(validationErrors);
    if (Object.keys(validationErrors).length > 0) {
      return;
    }

    setSubmitting(true);
    try {
      await onSubmitJob(currentConfig);
    } catch (err) {
      const typedErr = err as Error & { fieldErrors?: ValidationErrors };
      if (typedErr.fieldErrors) {
        setErrors(typedErr.fieldErrors);
      }
      setSubmitError(typedErr.message || 'Failed to launch training job.');
    } finally {
      setSubmitting(false);
    }
  }

  const errorCount = Object.values(errors).filter(Boolean).length;

  return (
    <form onSubmit={handleSubmit} noValidate className="space-y-6 pb-8">
      {/* Header */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Configure LLM Fine-Tuning Job
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Define your Google Cloud Vertex AI project, stage a JSONL dataset, tune hyperparameters, and attach an optional or custom training script.
          </p>
        </div>
        <div className="text-left sm:text-right">
          <div className="text-xs text-slate-500">Estimated Compute Rate</div>
          <div className="text-lg font-semibold font-mono tabular-nums text-slate-900">
            ${hourlyEstimate.toFixed(2)}
            <span className="text-xs font-normal text-slate-500"> / hr</span>
          </div>
        </div>
      </div>

      {submitError && (
        <div role="alert" className="p-4 bg-red-50 border border-red-200 rounded-lg text-sm text-red-800">
          {submitError}
        </div>
      )}

      {errorCount > 0 && (
        <div role="alert" className="p-4 bg-amber-50 border border-amber-200 rounded-lg text-sm text-amber-900">
          Please fix {errorCount} validation {errorCount === 1 ? 'issue' : 'issues'} highlighted below before launching the job.
        </div>
      )}

      {sourceSessionTitle && (
        <div className="p-4 bg-blue-50 border border-blue-200 rounded-lg flex items-center gap-2.5 text-xs text-blue-900">
          <GraduationCap className="h-4 w-4 text-blue-700 shrink-0" aria-hidden="true" />
          <span>
            <strong className="font-semibold">Distilled from LLM Teaching Studio:</strong>{' '}
            {sourceSessionTitle} — dataset URI, {trainingObjective} objective, and matching training script have been pre-loaded.
          </span>
        </div>
      )}

      {/* Section 1: Project & Model Setup */}
      <section className="bg-white border border-slate-200 rounded-lg">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              1. Project, Base Model & Training Objective
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Select target Google Cloud Project, Vertex AI region, foundation base model, and training paradigm.
            </p>
          </div>

          <div
            role="group"
            aria-label="Training objective"
            className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg self-start lg:self-auto"
          >
            {(
              [
                { id: 'SFT', label: 'Supervised (SFT)' },
                { id: 'DPO', label: 'Preference (DPO)' },
                { id: 'DISTILLATION', label: 'CoT Distillation' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => handleObjectiveChange(opt.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                  trainingObjective === opt.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="p-6 space-y-5">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            <div>
              <label htmlFor="job-display-name" className="block text-xs font-medium text-slate-700 mb-1.5">
                Job Display Name
              </label>
              <input
                id="job-display-name"
                type="text"
                value={displayName}
                onChange={(e) => {
                  setDisplayName(e.target.value);
                  setErrors((prev) => ({ ...prev, displayName: undefined }));
                }}
                placeholder="gemma2-support-sft-v1"
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
              {errors.displayName && (
                <p className="mt-1 text-xs text-red-600">{errors.displayName}</p>
              )}
            </div>

            <div>
              <label htmlFor="gcp-project-id" className="block text-xs font-medium text-slate-700 mb-1.5">
                Google Cloud Project ID
              </label>
              <input
                id="gcp-project-id"
                type="text"
                value={projectId}
                onChange={(e) => {
                  setProjectId(e.target.value);
                  setErrors((prev) => ({ ...prev, projectId: undefined }));
                }}
                placeholder="my-gcp-project-id"
                className="w-full px-3 py-2 text-sm font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
              {errors.projectId && (
                <p className="mt-1 text-xs text-red-600">{errors.projectId}</p>
              )}
            </div>

            <div>
              <label htmlFor="gcp-region" className="block text-xs font-medium text-slate-700 mb-1.5">
                Vertex AI Region
              </label>
              <select
                id="gcp-region"
                value={region}
                onChange={(e) => setRegion(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                {GCP_REGIONS.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.label}
                  </option>
                ))}
              </select>
              {errors.region && <p className="mt-1 text-xs text-red-600">{errors.region}</p>}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div>
              <label htmlFor="base-model" className="block text-xs font-medium text-slate-700 mb-1.5">
                Base Model for Fine-Tuning
              </label>
              <select
                id="base-model"
                value={baseModel}
                onChange={(e) => handleBaseModelChange(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                {BASE_MODELS.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.label}
                  </option>
                ))}
              </select>
              {selectedModelMeta && (
                <p className="mt-1.5 text-xs text-slate-500">
                  {selectedModelMeta.family} · {selectedModelMeta.parameters} · {selectedModelMeta.notes}
                </p>
              )}
            </div>

            <div>
              <span className="block text-xs font-medium text-slate-700 mb-1.5">
                Vertex AI Training Job Type
              </span>
              <div
                role="group"
                aria-label="Vertex AI Training Job Type"
                className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg"
              >
                <button
                  type="button"
                  onClick={() => setJobType('CustomContainerTrainingJob')}
                  className={`px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    jobType === 'CustomContainerTrainingJob'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  CustomContainerTrainingJob
                </button>
                <button
                  type="button"
                  onClick={() => setJobType('CustomPythonPackageTrainingJob')}
                  className={`px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    jobType === 'CustomPythonPackageTrainingJob'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  CustomPythonPackageTrainingJob
                </button>
              </div>
              <p className="mt-1.5 text-xs text-slate-500">
                Dispatched server-side via <code className="font-mono">@google-cloud/aiplatform</code> JobServiceClient.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 pt-1">
            <div>
              <label htmlFor="container-uri" className="block text-xs font-medium text-slate-700 mb-1.5">
                {jobType === 'CustomContainerTrainingJob'
                  ? 'Training Container Image URI'
                  : 'Pre-built Executor Container Image URI'}
              </label>
              <input
                id="container-uri"
                type="text"
                value={containerImageUri}
                onChange={(e) => {
                  setContainerImageUri(e.target.value);
                  setErrors((prev) => ({ ...prev, containerImageUri: undefined }));
                }}
                className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
              {errors.containerImageUri && (
                <p className="mt-1 text-xs text-red-600">{errors.containerImageUri}</p>
              )}
            </div>

            {jobType === 'CustomPythonPackageTrainingJob' && (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <label htmlFor="python-pkg-uri" className="block text-xs font-medium text-slate-700 mb-1.5">
                    Python Package GCS URI
                  </label>
                  <input
                    id="python-pkg-uri"
                    type="text"
                    value={pythonPackageUri}
                    onChange={(e) => {
                      setPythonPackageUri(e.target.value);
                      setErrors((prev) => ({ ...prev, pythonPackageUri: undefined }));
                    }}
                    placeholder="gs://bucket/trainer-0.1.tar.gz"
                    className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
                  />
                  {errors.pythonPackageUri && (
                    <p className="mt-1 text-xs text-red-600">{errors.pythonPackageUri}</p>
                  )}
                </div>
                <div>
                  <label htmlFor="python-module" className="block text-xs font-medium text-slate-700 mb-1.5">
                    Python Module Entrypoint
                  </label>
                  <input
                    id="python-module"
                    type="text"
                    value={pythonModuleName}
                    onChange={(e) => {
                      setPythonModuleName(e.target.value);
                      setErrors((prev) => ({ ...prev, pythonModuleName: undefined }));
                    }}
                    placeholder="trainer.task"
                    className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
                  />
                  {errors.pythonModuleName && (
                    <p className="mt-1 text-xs text-red-600">{errors.pythonModuleName}</p>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Section 2: Dataset Configuration & Local JSONL Staging */}
      <section className="bg-white border border-slate-200 rounded-lg">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              2. Dataset Configuration & Cloud Storage Staging
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Specify GCS URIs directly or upload a local JSONL file to validate and stage to your Cloud Storage bucket.
            </p>
          </div>
          <button
            type="button"
            onClick={handleDownloadSampleJsonl}
            className="inline-flex items-center gap-1.5 self-start sm:self-auto px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 border border-slate-200 rounded-md hover:bg-slate-100 transition-colors whitespace-nowrap"
          >
            <Download className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
            <span>Download Sample JSONL</span>
          </button>
        </div>

        <div className="p-6 space-y-5">
          {/* Local JSONL Upload Stager */}
          <div className="p-4 bg-slate-50 border border-dashed border-slate-300 rounded-lg space-y-3">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-end">
              <div className="flex-1">
                <label htmlFor="staging-bucket-uri" className="block text-xs font-medium text-slate-700 mb-1.5">
                  Target Cloud Storage Bucket Prefix (for local JSONL upload)
                </label>
                <input
                  id="staging-bucket-uri"
                  type="text"
                  value={stagingBucketInput}
                  onChange={(e) => setStagingBucketInput(e.target.value)}
                  placeholder="gs://my-training-bucket/datasets"
                  className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>

              <div className="shrink-0">
                <input
                  ref={fileInputRef}
                  id="jsonl-file-upload"
                  type="file"
                  accept=".jsonl,.ndjson,application/jsonl,text/plain"
                  onChange={handleFileSelect}
                  className="sr-only"
                />
                <button
                  type="button"
                  disabled={uploadingFile}
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-slate-900 bg-white border border-slate-300 rounded-lg hover:bg-slate-100 focus-visible:outline-2 focus-visible:outline-blue-600 transition-colors whitespace-nowrap disabled:opacity-50"
                >
                  <Upload className="h-4 w-4 text-blue-600" aria-hidden="true" />
                  <span>{uploadingFile ? 'Validating & Staging...' : 'Upload Local JSONL'}</span>
                </button>
              </div>
            </div>

            {uploadError && (
              <p role="alert" className="text-xs text-red-700 font-medium">
                {uploadError}
              </p>
            )}

            {stagedDataset && (
              <div className="pt-2 border-t border-slate-200 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-700">
                <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700">
                  <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>
                    {stagedDataset.stagedToGcs
                      ? 'Uploaded to Cloud Storage'
                      : 'Validated & staged (local preview)'}
                  </span>
                </span>
                <span className="font-mono">{stagedDataset.fileName}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">{stagedDataset.lineCount} examples</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  ~{stagedDataset.estimatedTokens.toLocaleString()} tokens
                </span>
                {stagedDataset.sampleFields.length > 0 && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>Keys: {stagedDataset.sampleFields.join(', ')}</span>
                  </>
                )}
              </div>
            )}
          </div>

          {/* GCS URI fields */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div>
              <label htmlFor="dataset-gcs-uri" className="block text-xs font-medium text-slate-700 mb-1.5">
                Training Dataset Cloud Storage URI (.jsonl)
              </label>
              <input
                id="dataset-gcs-uri"
                type="text"
                value={datasetUri}
                onChange={(e) => {
                  setDatasetUri(e.target.value);
                  setErrors((prev) => ({ ...prev, datasetUri: undefined }));
                }}
                placeholder="gs://your-bucket/datasets/train.jsonl"
                className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
              {errors.datasetUri && (
                <p className="mt-1 text-xs text-red-600">{errors.datasetUri}</p>
              )}
            </div>

            <div>
              <label htmlFor="output-model-uri" className="block text-xs font-medium text-slate-700 mb-1.5">
                Tuned Model Output Destination URI (GCS)
              </label>
              <input
                id="output-model-uri"
                type="text"
                value={outputModelUri}
                onChange={(e) => {
                  setOutputModelUri(e.target.value);
                  setErrors((prev) => ({ ...prev, outputModelUri: undefined }));
                }}
                placeholder="gs://your-bucket/models/tuned-output"
                className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
              {errors.outputModelUri && (
                <p className="mt-1 text-xs text-red-600">{errors.outputModelUri}</p>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Section 3: Training Job Configuration (Hyperparameters + Compute) */}
      <section className="bg-white border border-slate-200 rounded-lg">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              3. Hyperparameters & Compute Infrastructure
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Configure optimization schedule, sequence length, and worker pool GPU accelerator sizing.
            </p>
          </div>
          <button
            type="button"
            onClick={applyRecommendedPreset}
            className="inline-flex items-center gap-1.5 self-start sm:self-auto px-3 py-1.5 text-xs font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 rounded-md transition-colors whitespace-nowrap"
          >
            <Sliders className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Apply Recommended {trainingObjective} Schedule</span>
          </button>
        </div>

        <div className="p-6 space-y-5">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-5">
            <div>
              <label htmlFor="hp-epochs" className="block text-xs font-medium text-slate-700 mb-1.5">
                Epochs
              </label>
              <input
                id="hp-epochs"
                type="number"
                min={1}
                max={100}
                step={1}
                value={epochs}
                onChange={(e) => {
                  setEpochs(e.target.value);
                  setErrors((prev) => ({ ...prev, epochs: undefined }));
                }}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
              {errors.epochs && <p className="mt-1 text-xs text-red-600">{errors.epochs}</p>}
            </div>

            <div>
              <label htmlFor="hp-lr" className="block text-xs font-medium text-slate-700 mb-1.5">
                Learning Rate
              </label>
              <input
                id="hp-lr"
                type="number"
                min={0.000001}
                max={0.1}
                step={0.00005}
                value={learningRate}
                onChange={(e) => {
                  setLearningRate(e.target.value);
                  setErrors((prev) => ({ ...prev, learningRate: undefined }));
                }}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
              {errors.learningRate && (
                <p className="mt-1 text-xs text-red-600">{errors.learningRate}</p>
              )}
            </div>

            <div>
              <label htmlFor="hp-batch-size" className="block text-xs font-medium text-slate-700 mb-1.5">
                Batch Size
              </label>
              <input
                id="hp-batch-size"
                type="number"
                min={1}
                max={512}
                step={1}
                value={batchSize}
                onChange={(e) => {
                  setBatchSize(e.target.value);
                  setErrors((prev) => ({ ...prev, batchSize: undefined }));
                }}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
              {errors.batchSize && (
                <p className="mt-1 text-xs text-red-600">{errors.batchSize}</p>
              )}
            </div>

            <div>
              <label htmlFor="hp-lora-rank" className="block text-xs font-medium text-slate-700 mb-1.5">
                LoRA Rank (Optional)
              </label>
              <select
                id="hp-lora-rank"
                value={loraRank}
                onChange={(e) => setLoraRank(e.target.value)}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                <option value="8">r = 8</option>
                <option value="16">r = 16</option>
                <option value="32">r = 32</option>
                <option value="64">r = 64</option>
                <option value="">None (Full SFT)</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-5">
            <div>
              <label htmlFor="hp-scheduler" className="block text-xs font-medium text-slate-700 mb-1.5">
                LR Scheduler
              </label>
              <select
                id="hp-scheduler"
                value={lrScheduler}
                onChange={(e) => setLrScheduler(e.target.value as LrSchedulerType)}
                className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                <option value="cosine">cosine</option>
                <option value="linear">linear</option>
                <option value="constant_with_warmup">constant_with_warmup</option>
              </select>
            </div>

            <div>
              <label htmlFor="hp-grad-accum" className="block text-xs font-medium text-slate-700 mb-1.5">
                Gradient Accum Steps
              </label>
              <input
                id="hp-grad-accum"
                type="number"
                min={1}
                max={64}
                value={gradAccumSteps}
                onChange={(e) => setGradAccumSteps(e.target.value)}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="hp-max-seq" className="block text-xs font-medium text-slate-700 mb-1.5">
                Max Sequence Length
              </label>
              <select
                id="hp-max-seq"
                value={maxSeqLength}
                onChange={(e) => setMaxSeqLength(e.target.value)}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                <option value="1024">1,024 tokens</option>
                <option value="2048">2,048 tokens</option>
                <option value="3072">3,072 tokens</option>
                <option value="4096">4,096 tokens</option>
              </select>
            </div>

            {trainingObjective === 'DPO' ? (
              <div>
                <label htmlFor="hp-dpo-beta" className="block text-xs font-medium text-slate-700 mb-1.5">
                  DPO KL Penalty (beta)
                </label>
                <input
                  id="hp-dpo-beta"
                  type="number"
                  min={0.01}
                  max={1.0}
                  step={0.05}
                  value={dpoBeta}
                  onChange={(e) => setDpoBeta(e.target.value)}
                  className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>
            ) : (
              <div className="flex items-end">
                <p className="text-xs text-slate-500 leading-relaxed pb-1">
                  Effective batch: <strong className="font-mono text-slate-800">{(Number(batchSize) || 1) * (Number(gradAccumSteps) || 1)}</strong> samples/step
                </p>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-5 pt-1">
            <div>
              <label htmlFor="machine-type" className="block text-xs font-medium text-slate-700 mb-1.5">
                Machine Type
              </label>
              <select
                id="machine-type"
                value={machineType}
                onChange={(e) => setMachineType(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                {MACHINE_TYPES.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id} ({m.vcpus} vCPU · {m.memoryGb} GB)
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="accelerator-type" className="block text-xs font-medium text-slate-700 mb-1.5">
                Accelerator
              </label>
              <select
                id="accelerator-type"
                value={acceleratorType}
                onChange={(e) => setAcceleratorType(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                {ACCELERATOR_TYPES.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="accelerator-count" className="block text-xs font-medium text-slate-700 mb-1.5">
                Accelerator Count
              </label>
              <select
                id="accelerator-count"
                value={acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED' ? 0 : acceleratorCount}
                disabled={acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED'}
                onChange={(e) => setAcceleratorCount(Number(e.target.value))}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none disabled:bg-slate-100 disabled:text-slate-400"
              >
                {acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED' ? (
                  <option value={0}>0 (CPU Only)</option>
                ) : (
                  [1, 2, 4, 8].map((n) => (
                    <option key={n} value={n}>
                      {n} GPU{n > 1 ? 's' : ''}
                    </option>
                  ))
                )}
              </select>
              {errors.acceleratorCount && (
                <p className="mt-1 text-xs text-red-600">{errors.acceleratorCount}</p>
              )}
            </div>
          </div>

          {/* Real-Time GPU VRAM Feasibility Advisory */}
          <div
            className={`p-3.5 rounded-lg border text-xs flex items-start gap-2.5 ${
              vramCheck.status === 'oom-risk'
                ? 'bg-red-50 border-red-200 text-red-900'
                : vramCheck.status === 'tight'
                  ? 'bg-amber-50 border-amber-200 text-amber-900'
                  : 'bg-slate-50 border-slate-200 text-slate-700'
            }`}
          >
            {vramCheck.status === 'optimal' ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0 mt-0.5" aria-hidden="true" />
            ) : (
              <AlertTriangle
                className={`h-4 w-4 shrink-0 mt-0.5 ${
                  vramCheck.status === 'oom-risk' ? 'text-red-600' : 'text-amber-600'
                }`}
                aria-hidden="true"
              />
            )}
            <div className="space-y-0.5">
              <div className="font-semibold">
                Pre-flight GPU Memory Check · Estimated {vramCheck.estimatedVramGb} GB / {vramCheck.availableVramGb} GB VRAM
              </div>
              <div>{vramCheck.advisory}</div>
            </div>
          </div>
        </div>
      </section>

      {/* Section 4: Optional Training Scripts & Paste Custom Script */}
      <section className="bg-white border border-slate-200 rounded-lg">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              4. Training Script (Optional Templates or Custom Script)
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Choose a curated fine-tuning script, paste your own custom Python training script, or rely on the container default.
            </p>
          </div>

          <div
            role="group"
            aria-label="Training script mode"
            className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg self-start sm:self-auto"
          >
            <button
              type="button"
              onClick={() => setScriptMode('template')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                scriptMode === 'template'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Use Template
            </button>
            <button
              type="button"
              onClick={() => setScriptMode('custom')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                scriptMode === 'custom'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Paste Custom Script
            </button>
            <button
              type="button"
              onClick={() => setScriptMode('none')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                scriptMode === 'none'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              None (Container Default)
            </button>
          </div>
        </div>

        <div className="p-6 space-y-4">
          {scriptMode === 'template' && selectedTemplate && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-end">
                <div className="lg:col-span-2">
                  <label htmlFor="script-template-select" className="block text-xs font-medium text-slate-700 mb-1.5">
                    Select Fine-Tuning Script Template
                  </label>
                  <select
                    id="script-template-select"
                    value={selectedTemplate.id}
                    onChange={(e) => {
                      const next = scripts.find((s) => s.id === e.target.value);
                      if (next) {
                        setSelectedTemplateId(next.id);
                        setJobType(next.recommendedJobType);
                        setContainerImageUri(next.defaultContainerUri);
                      }
                    }}
                    className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
                  >
                    {scripts.map((tpl) => (
                      <option key={tpl.id} value={tpl.id}>
                        {tpl.name} — {tpl.category}{tpl.isCustom ? ' (Saved)' : ''}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="flex justify-start lg:justify-end">
                  <button
                    type="button"
                    onClick={() => {
                      setCustomScriptName(`${selectedTemplate.id}_custom.py`);
                      setCustomScriptCode(selectedTemplate.code);
                      setScriptMode('custom');
                    }}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 rounded-lg transition-colors whitespace-nowrap"
                  >
                    <Code2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Customize in Editor</span>
                  </button>
                </div>
              </div>

              <div className="text-xs text-slate-600 flex flex-wrap items-center gap-2">
                <span className="font-medium text-slate-800">{selectedTemplate.framework}</span>
                <span aria-hidden="true">·</span>
                <span>{selectedTemplate.description}</span>
              </div>

              <pre className="bg-slate-950 text-slate-100 font-mono text-xs p-4 rounded-lg overflow-x-auto max-h-72 leading-relaxed">
                <code>{selectedTemplate.code}</code>
              </pre>
            </div>
          )}

          {scriptMode === 'custom' && (
            <div className="space-y-4">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
                <div className="flex-1 max-w-sm">
                  <label htmlFor="custom-script-name" className="block text-xs font-medium text-slate-700 mb-1.5">
                    Custom Script Filename / Label
                  </label>
                  <input
                    id="custom-script-name"
                    type="text"
                    value={customScriptName}
                    onChange={(e) => setCustomScriptName(e.target.value)}
                    placeholder="custom_lora_train.py"
                    className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
                  />
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setCustomScriptCode(CUSTOM_SCRIPT_STARTER)}
                    className="px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap"
                  >
                    Reset Starter
                  </button>
                  <button
                    type="button"
                    disabled={savingScript}
                    onClick={handleSaveCustomToLibrary}
                    className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap disabled:opacity-50"
                  >
                    <Save className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{savingScript ? 'Saving...' : 'Save to Script Library'}</span>
                  </button>
                </div>
              </div>

              {savedScriptNotice && (
                <p className="text-xs font-medium text-emerald-700">{savedScriptNotice}</p>
              )}

              <div>
                <label htmlFor="custom-script-editor" className="block text-xs font-medium text-slate-700 mb-1.5">
                  Paste Your Custom Python Training Script
                </label>
                <textarea
                  id="custom-script-editor"
                  rows={14}
                  value={customScriptCode}
                  onChange={(e) => {
                    setCustomScriptCode(e.target.value);
                    setErrors((prev) => ({ ...prev, trainingScript: undefined }));
                  }}
                  spellCheck={false}
                  placeholder="# Paste your PyTorch, JAX, or Vertex AI fine-tuning script here..."
                  className="w-full p-4 font-mono text-xs bg-slate-950 text-slate-100 border border-slate-300 rounded-lg focus:border-blue-600 focus:outline-none leading-relaxed"
                />
                {errors.trainingScript && (
                  <p className="mt-1 text-xs text-red-600">{errors.trainingScript}</p>
                )}
              </div>
            </div>
          )}

          {scriptMode === 'none' && (
            <div className="p-4 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-600 leading-relaxed">
              No script override attached. Vertex AI will launch{' '}
              <code className="font-mono text-slate-900">{containerImageUri}</code> directly with CLI flags for{' '}
              <code className="font-mono">--base_model</code>, <code className="font-mono">--dataset_uri</code>,{' '}
              <code className="font-mono">--output_dir</code>, <code className="font-mono">--epochs</code>,{' '}
              <code className="font-mono">--learning_rate</code>, and <code className="font-mono">--batch_size</code>.
            </div>
          )}

          {/* Collapsible Vertex AI Python SDK Preview */}
          <div className="pt-3 border-t border-slate-200">
            <div className="flex items-center justify-between">
              <button
                type="button"
                aria-expanded={showSdkPreview}
                onClick={() => setShowSdkPreview((prev) => !prev)}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 hover:text-blue-700 transition-colors"
              >
                <Code2 className="h-4 w-4 text-slate-400" aria-hidden="true" />
                <span>
                  {showSdkPreview
                    ? 'Hide Vertex AI Python SDK Launcher Preview'
                    : 'Preview Generated Vertex AI Python SDK Launcher'}
                </span>
              </button>

              {showSdkPreview && (
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard.writeText(sdkSnippet).catch(() => {});
                    setCopiedSdk(true);
                    setTimeout(() => setCopiedSdk(false), 1800);
                  }}
                  className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:text-blue-900"
                >
                  {copiedSdk ? (
                    <CopyCheck className="h-3.5 w-3.5 text-emerald-600" aria-hidden="true" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  <span>{copiedSdk ? 'Copied' : 'Copy Python'}</span>
                </button>
              )}
            </div>

            {showSdkPreview && (
              <pre className="mt-3 bg-slate-950 text-slate-100 font-mono text-xs p-4 rounded-lg overflow-x-auto leading-relaxed">
                <code>{sdkSnippet}</code>
              </pre>
            )}
          </div>
        </div>
      </section>

      {/* Primary Action Footer */}
      <div className="flex flex-col-reverse gap-3 sm:flex-row sm:items-center sm:justify-between pt-2">
        <button
          type="button"
          onClick={onCancel}
          className="px-4 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors"
        >
          Cancel
        </button>

        <button
          type="submit"
          disabled={submitting}
          className="inline-flex items-center justify-center gap-2 px-6 py-2.5 text-sm font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-lg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 transition-colors whitespace-nowrap disabled:opacity-60"
        >
          <Play className="h-4 w-4" aria-hidden="true" />
          <span>{submitting ? 'Submitting to Vertex AI...' : 'Start Training Job'}</span>
        </button>
      </div>
    </form>
  );
}
