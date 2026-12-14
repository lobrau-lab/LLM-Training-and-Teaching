import { FormEvent, useState } from 'react';
import { ArrowRight, Copy, CopyCheck, Plus, Trash2 } from 'lucide-react';
import {
  TrainingScriptTemplate,
  VertexJobType,
} from '../lib/trainingTypes';

interface ScriptsLibraryViewProps {
  scripts: TrainingScriptTemplate[];
  onUseScript: (script: TrainingScriptTemplate) => void;
  onCreateScript: (payload: {
    name: string;
    category: TrainingScriptTemplate['category'];
    framework: string;
    description: string;
    recommendedJobType: VertexJobType;
    defaultContainerUri: string;
    compatibleModels: string[];
    code: string;
  }) => Promise<TrainingScriptTemplate>;
  onDeleteScript: (id: string) => Promise<void>;
}

export function ScriptsLibraryView({
  scripts,
  onUseScript,
  onCreateScript,
  onDeleteScript,
}: ScriptsLibraryViewProps) {
  const [selectedId, setSelectedId] = useState<string>(scripts[0]?.id || '');
  const [creatingNew, setCreatingNew] = useState(false);
  const [copied, setCopied] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // New custom script form fields
  const [name, setName] = useState('');
  const [category, setCategory] = useState<TrainingScriptTemplate['category']>('LoRA / PEFT');
  const [framework, setFramework] = useState('PyTorch 2.4 · Custom');
  const [description, setDescription] = useState('');
  const [recommendedJobType, setRecommendedJobType] = useState<VertexJobType>(
    'CustomContainerTrainingJob',
  );
  const [code, setCode] = useState('');
  const [formError, setFormError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const activeScript = scripts.find((s) => s.id === selectedId) || scripts[0];

  async function handleSaveNew(e: FormEvent) {
    e.preventDefault();
    setFormError(null);
    if (name.trim().length < 3) {
      setFormError('Script name must be at least 3 characters.');
      return;
    }
    if (description.trim().length < 5) {
      setFormError('Provide a short description of what this script fine-tunes.');
      return;
    }
    if (code.trim().length < 20) {
      setFormError('Paste at least 20 characters of Python training code.');
      return;
    }

    setSaving(true);
    try {
      const created = await onCreateScript({
        name: name.trim(),
        category,
        framework: framework.trim() || 'Python',
        description: description.trim(),
        recommendedJobType,
        defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
        compatibleModels: ['gemma-2-9b-it', 'gemma-2-2b-it'],
        code,
      });
      setSelectedId(created.id);
      setCreatingNew(false);
      setName('');
      setDescription('');
      setCode('');
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Failed to save custom script.');
    } finally {
      setSaving(false);
    }
  }

  async function handleDelete(id: string) {
    setDeletingId(id);
    try {
      await onDeleteScript(id);
      if (selectedId === id) {
        const next = scripts.find((s) => s.id !== id);
        setSelectedId(next?.id || '');
      }
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Training Scripts Library
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Reuse production Vertex AI fine-tuning templates or save your own pasted Python training scripts for custom models.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setCreatingNew((prev) => !prev)}
          className="inline-flex items-center gap-1.5 self-start sm:self-auto px-3.5 py-2 text-sm font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap"
        >
          <Plus className="h-4 w-4 text-slate-500" aria-hidden="true" />
          <span>{creatingNew ? 'Close Script Editor' : 'Add Custom Script'}</span>
        </button>
      </div>

      {creatingNew && (
        <form
          onSubmit={handleSaveNew}
          className="bg-white border border-slate-200 rounded-lg p-6 space-y-4"
        >
          <h2 className="text-base font-semibold text-slate-900">
            Paste & Save Custom Fine-Tuning Script
          </h2>

          {formError && (
            <div role="alert" className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-800">
              {formError}
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label htmlFor="new-script-name" className="block text-xs font-medium text-slate-700 mb-1.5">
                Script Name
              </label>
              <input
                id="new-script-name"
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Gemma 2 DPO Alignment"
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="new-script-category" className="block text-xs font-medium text-slate-700 mb-1.5">
                Category
              </label>
              <select
                id="new-script-category"
                value={category}
                onChange={(e) => setCategory(e.target.value as TrainingScriptTemplate['category'])}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                <option value="LoRA / PEFT">LoRA / PEFT</option>
                <option value="DPO Alignment">DPO Alignment</option>
                <option value="Distillation">Distillation</option>
                <option value="Supervised Tuning">Supervised Tuning</option>
                <option value="Full SFT">Full SFT</option>
                <option value="Custom Container">Custom Container</option>
              </select>
            </div>

            <div>
              <label htmlFor="new-script-jobtype" className="block text-xs font-medium text-slate-700 mb-1.5">
                Recommended Job Type
              </label>
              <select
                id="new-script-jobtype"
                value={recommendedJobType}
                onChange={(e) => setRecommendedJobType(e.target.value as VertexJobType)}
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                <option value="CustomContainerTrainingJob">CustomContainerTrainingJob</option>
                <option value="CustomPythonPackageTrainingJob">CustomPythonPackageTrainingJob</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label htmlFor="new-script-framework" className="block text-xs font-medium text-slate-700 mb-1.5">
                Framework / Dependencies
              </label>
              <input
                id="new-script-framework"
                type="text"
                value={framework}
                onChange={(e) => setFramework(e.target.value)}
                placeholder="PyTorch 2.4 · TRL · Accelerate"
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="new-script-desc" className="block text-xs font-medium text-slate-700 mb-1.5">
                Description
              </label>
              <input
                id="new-script-desc"
                type="text"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="Reads JSONL from GCS and writes LoRA weights to AIP_MODEL_DIR."
                className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label htmlFor="new-script-code" className="block text-xs font-medium text-slate-700 mb-1.5">
              Python Training Script Code
            </label>
            <textarea
              id="new-script-code"
              rows={10}
              value={code}
              onChange={(e) => setCode(e.target.value)}
              spellCheck={false}
              placeholder="import argparse&#10;..."
              className="w-full p-4 font-mono text-xs bg-slate-950 text-slate-100 border border-slate-300 rounded-lg focus:border-blue-600 focus:outline-none leading-relaxed"
            />
          </div>

          <div className="flex items-center justify-end gap-3">
            <button
              type="button"
              onClick={() => setCreatingNew(false)}
              className="px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving}
              className="px-4 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-lg disabled:opacity-50"
            >
              {saving ? 'Saving...' : 'Save Custom Script'}
            </button>
          </div>
        </form>
      )}

      {/* Split Master-Detail Script Browser */}
      <div className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 lg:grid-cols-12 overflow-hidden">
        <div className="lg:col-span-4 border-b lg:border-b-0 lg:border-r border-slate-200 divide-y divide-slate-100">
          {scripts.map((script) => {
            const isSelected = activeScript?.id === script.id;
            return (
              <button
                key={script.id}
                type="button"
                onClick={() => setSelectedId(script.id)}
                className={`w-full text-left px-5 py-4 transition-colors block ${
                  isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <span
                    className={`text-sm font-semibold ${
                      isSelected ? 'text-blue-900' : 'text-slate-900'
                    }`}
                  >
                    {script.name}
                  </span>
                </div>
                <div className="mt-1 text-xs text-slate-500">
                  {script.category}
                  {script.isCustom ? ' · Custom Saved' : ' · Built-in Template'}
                </div>
                <p className="mt-1.5 text-xs text-slate-600 line-clamp-2">
                  {script.description}
                </p>
              </button>
            );
          })}
        </div>

        <div className="lg:col-span-8 p-6 flex flex-col gap-4">
          {activeScript ? (
            <>
              <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between pb-4 border-b border-slate-200">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900">
                    {activeScript.name}
                  </h2>
                  <div className="mt-1 text-xs text-slate-500 flex flex-wrap items-center gap-2">
                    <span>{activeScript.framework}</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono">{activeScript.recommendedJobType}</span>
                  </div>
                  <p className="mt-2 text-sm text-slate-600">{activeScript.description}</p>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  {activeScript.isCustom && (
                    <button
                      type="button"
                      disabled={deletingId === activeScript.id}
                      onClick={() => handleDelete(activeScript.id)}
                      aria-label={`Delete custom script ${activeScript.name}`}
                      className="inline-flex items-center gap-1 px-3 py-2 text-xs font-medium text-red-700 bg-white border border-red-200 rounded-lg hover:bg-red-50 disabled:opacity-50"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Delete</span>
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard.writeText(activeScript.code).catch(() => {});
                      setCopied(true);
                      setTimeout(() => setCopied(false), 1800);
                    }}
                    className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap"
                  >
                    {copied ? (
                      <CopyCheck className="h-3.5 w-3.5 text-emerald-600" aria-hidden="true" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    <span>{copied ? 'Copied' : 'Copy'}</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => onUseScript(activeScript)}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-lg transition-colors whitespace-nowrap"
                  >
                    <span>Use in New Job</span>
                    <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>

              <pre className="bg-slate-950 text-slate-100 font-mono text-xs p-4 rounded-lg overflow-x-auto max-h-[480px] leading-relaxed">
                <code>{activeScript.code}</code>
              </pre>
            </>
          ) : (
            <div className="py-16 text-center text-sm text-slate-500">
              Select a script template from the list to inspect its code.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
