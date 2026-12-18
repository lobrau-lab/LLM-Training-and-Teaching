import { DragEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  CloudUpload,
  Copy,
  Cpu,
  Download,
  FileCode2,
  FileText,
  FolderOpen,
  HardDrive,
  Loader2,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  cancelLocalFinetuneJob,
  discoverLocalDevice,
  fetchLocalFinetuneJobs,
  stageLocalCorpusToCloud,
  startLocalFinetuneJob,
} from '../lib/api';
import {
  APPLE_M5_PRESETS,
  assessCloudBreakEven,
  autoConfigureLocalTraining,
  compileCorpusToJsonl,
  CorpusDocument,
  CorpusFormatStrategy,
  CorpusSourceType,
  DetectedLocalModel,
  DeviceHardwareProfile,
  estimateAnalyticalMemory,
  extractTextFromPdfBytes,
  generateOnDeviceTrainerBundle,
  inspectModelFileHeader,
  LOCAL_BACKEND_LABELS,
  LOCAL_FORMAT_OPTIONS,
  LocalFinetuneBackend,
  LocalFinetuneConfig,
  LocalFinetuneJob,
  LocalFinetuneMethod,
  LocalFinetuneObjective,
  LocalModelFormat,
  parseObsidianMarkdown,
} from '../lib/localFinetune';
import { AppleM5MemoryPanel } from './AppleM5MemoryPanel';
import { GoogleDriveConnector } from './GoogleDriveConnector';

interface LocalFineTuningViewProps {
  defaultBucketPrefix: string;
  onStageCorpusToVertex: (payload: {
    gcsUri: string;
    runName: string;
    baseModelHint: string;
    exampleCount: number;
  }) => void;
}

interface FileSystemEntryLike {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
  fullPath?: string;
  file?: (cb: (file: File) => void) => void;
  createReader?: () => { readEntries: (cb: (entries: FileSystemEntryLike[]) => void) => void };
}

interface DirectoryPickerHandle {
  name: string;
  entries?: () => AsyncIterable<[string, DirectoryPickerHandle & { kind: 'file' | 'directory'; getFile?: () => Promise<File> }]>;
}

function createInitialSampleCorpus(): CorpusDocument[] {
  const now = new Date().toISOString();
  const obsidian1 = parseObsidianMarkdown(
    `---
title: EVRBIN Custom Tensor Architecture Notes
tags: [evrbin, architecture, quantization]
---
# EVRBIN Custom Tensor Architecture Notes

My homegrown \`.evrbin\` model format stores a 256-byte binary header (\`EVRB\` magic + version + tensor block index) followed by contiguous aligned attention and MLP weight blocks.

## Fine-Tuning Strategy
- Preserve the 256-byte header verbatim during delta-patch updates so existing inference loaders stay backward compatible.
- Attach rank-16 low-rank delta adapters to Q/K/V/O projections before fusing back into the \`.evrbin\` checkpoint.
- Cross-reference [[MLX Unified Memory Tuning]] and [[Sparse Attention Kernels]] for fast Apple Silicon iterations.
`,
    'ObsidianVault/Research/EVRBIN-Architecture.md',
    'obsidian',
  );

  const obsidian2 = parseObsidianMarkdown(
    `---
title: MLX Unified Memory Tuning
tags: [omlx, mlx-serve, apple-silicon]
---
# MLX Unified Memory Tuning

Running \`oMLX\` and \`MLX-Serve\` on Apple Silicon benefits from 4-bit quantized weights and gradient checkpointing during \`mlx_lm.lora\` fine-tuning.

## Key Observations
- Keep \`batch_size\` between 2 and 4 when \`max_seq_length=4096\` on 32-64 GB unified memory.
- After LoRA convergence, run \`mlx_lm.fuse\` to emit a single drop-in safetensors checkpoint for live serving in [[Local Inference Stack]].
`,
    'ObsidianVault/Systems/MLX-Unified-Memory.md',
    'obsidian',
  );

  const paper1 = parseObsidianMarkdown(
    `# Parameter-Efficient Personal Knowledge Distillation (Research Paper Excerpt)

## Abstract
Fine-tuning compact on-device language models (1B-12B parameters) over curated personal research vaults, structured markdown wikilinks, and long-form technical documents significantly outperforms prompt-only retrieval when reasoning across multi-hop personal notes.

## Methodology
Chunking documents with 512-token windows and 64-token overlap while preserving section headings and Obsidian tags yields higher recall and lower evaluation perplexity across both LoRA and native binary delta updates.
`,
    'Papers/Personal-Knowledge-Distillation-2026.md',
    'research-paper',
  );

  return [
    { ...obsidian1, id: 'sample-obs-1', selected: true, modifiedAt: now },
    { ...obsidian2, id: 'sample-obs-2', selected: true, modifiedAt: now },
    { ...paper1, id: 'sample-paper-1', selected: true, modifiedAt: now },
  ];
}

const CORPUS_EXTS = ['.md', '.markdown', '.txt', '.tex', '.canvas', '.json', '.jsonl', '.csv', '.pdf'];
const MODEL_EXTS = ['.safetensors', '.gguf', '.evrbin', '.modelfile'];

async function readDroppedEntries(
  items: DataTransferItemList,
): Promise<{ file: File; relativePath: string }[]> {
  const results: { file: File; relativePath: string }[] = [];

  async function walkEntry(entry: FileSystemEntryLike, prefix: string): Promise<void> {
    if (entry.name === '.obsidian' || entry.name === '.git' || entry.name === '.trash') return;
    if (entry.isFile && entry.file) {
      const file = await new Promise<File>((resolve) => entry.file!(resolve));
      results.push({ file, relativePath: prefix ? `${prefix}/${entry.name}` : entry.name });
    } else if (entry.isDirectory && entry.createReader) {
      const reader = entry.createReader();
      const entries = await new Promise<FileSystemEntryLike[]>((resolve) => {
        const collected: FileSystemEntryLike[] = [];
        const readBatch = () => {
          reader.readEntries((batch) => {
            if (!batch || batch.length === 0) {
              resolve(collected);
            } else {
              collected.push(...batch);
              readBatch();
            }
          });
        };
        readBatch();
      });
      const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
      for (const child of entries) {
        if (results.length >= 400) break;
        await walkEntry(child, nextPrefix);
      }
    }
  }

  const webkitEntries: FileSystemEntryLike[] = [];
  for (let i = 0; i < items.length; i += 1) {
    const item = items[i] as DataTransferItem & { webkitGetAsEntry?: () => FileSystemEntryLike | null };
    const entry = item.webkitGetAsEntry?.();
    if (entry) webkitEntries.push(entry);
  }

  if (webkitEntries.length > 0) {
    for (const entry of webkitEntries) {
      await walkEntry(entry, '');
    }
    return results;
  }

  // Fallback for browsers without webkitGetAsEntry
  for (let i = 0; i < items.length; i += 1) {
    const file = items[i].getAsFile();
    if (file) {
      results.push({ file, relativePath: file.webkitRelativePath || file.name });
    }
  }
  return results;
}

async function readFileHeaderSlice(file: File, bytes = 8192): Promise<Uint8Array> {
  const slice = file.slice(0, Math.min(file.size, bytes));
  const buffer = await slice.arrayBuffer();
  return new Uint8Array(buffer);
}

export function LocalFineTuningView({
  defaultBucketPrefix,
  onStageCorpusToVertex,
}: LocalFineTuningViewProps) {
  const [hardware, setHardware] = useState<DeviceHardwareProfile | null>(null);
  const [models, setModels] = useState<DetectedLocalModel[]>([]);
  const [liveCount, setLiveCount] = useState(0);
  const [discovering, setDiscovering] = useState(true);
  const [discoveryError, setDiscoveryError] = useState<string | null>(null);
  const [customScanDir, setCustomScanDir] = useState('');

  const [formatFilter, setFormatFilter] = useState<LocalModelFormat | 'ALL'>('ALL');
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [modelDropActive, setModelDropActive] = useState(false);
  const [modelScanNotice, setModelScanNotice] = useState<string | null>(null);

  // Knowledge corpus state (Obsidian + Google Docs + Drive + Papers)
  const [corpusDocs, setCorpusDocs] = useState<CorpusDocument[]>(() => createInitialSampleCorpus());
  const [corpusSearch, setCorpusSearch] = useState('');
  const [corpusSourceFilter, setCorpusSourceFilter] = useState<CorpusSourceType | 'ALL'>('ALL');
  const [corpusDropActive, setCorpusDropActive] = useState(false);
  const [corpusIngestNotice, setCorpusIngestNotice] = useState<string | null>(null);
  const [previewDocId, setPreviewDocId] = useState<string | null>(null);

  // Target hardware profile (defaults to Apple M5 32 GB Pro so M5 memory math works even from a cloud preview host)
  const [hardwarePreset, setHardwarePreset] = useState<'m5-pro-32gb' | 'm5-air-32gb' | 'detected-host'>(
    'm5-pro-32gb',
  );

  // Auto-configured fine-tuning plan state
  const [config, setConfig] = useState<LocalFinetuneConfig | null>(null);
  const [autoRationale, setAutoRationale] = useState<string>('');

  // Output preview tabs & active runs
  const [bundleTab, setBundleTab] = useState<'script' | 'jsonl'>('script');
  const [copiedCommand, setCopiedCommand] = useState(false);
  const [localJobs, setLocalJobs] = useState<LocalFinetuneJob[]>([]);
  const [launchingRun, setLaunchingRun] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);
  const [stagingCloud, setStagingCloud] = useState(false);

  const obsidianFolderInputRef = useRef<HTMLInputElement | null>(null);
  const researchFilesInputRef = useRef<HTMLInputElement | null>(null);
  const modelFolderInputRef = useRef<HTMLInputElement | null>(null);

  const runDeviceDiscovery = useCallback(async (dirOverride?: string) => {
    setDiscovering(true);
    setDiscoveryError(null);
    try {
      const result = await discoverLocalDevice(dirOverride);
      setHardware(result.hardware);
      if (result.hardware.acceleratorHint === 'apple-silicon-metal' && result.hardware.totalMemoryGb >= 24) {
        setHardwarePreset('detected-host');
      }
      setLiveCount(result.liveDiscoveredCount);
      setModels((prev) => {
        const browserScanned = prev.filter((m) => m.source === 'browser-scan');
        const merged = [...browserScanned];
        const seen = new Set(browserScanned.map((m) => m.filePath));
        for (const item of result.models) {
          if (!seen.has(item.filePath)) {
            merged.push(item);
            seen.add(item.filePath);
          }
        }
        return merged;
      });
      setSelectedModelId((prev) => prev || result.models[0]?.id || null);
    } catch (err) {
      setDiscoveryError(
        err instanceof Error ? err.message : 'Unable to scan local device runtimes.',
      );
    } finally {
      setDiscovering(false);
    }
  }, []);

  const loadLocalJobs = useCallback(async () => {
    try {
      const list = await fetchLocalFinetuneJobs();
      setLocalJobs(list);
    } catch {
      // Keep current list on transient polling errors
    }
  }, []);

  useEffect(() => {
    runDeviceDiscovery();
    loadLocalJobs();
  }, [runDeviceDiscovery, loadLocalJobs]);

  const hasRunningLocalJob = useMemo(
    () => localJobs.some((j) => j.status === 'RUNNING'),
    [localJobs],
  );

  useEffect(() => {
    if (!hasRunningLocalJob) return;
    const timer = window.setInterval(() => {
      loadLocalJobs();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasRunningLocalJob, loadLocalJobs]);

  const selectedModel = useMemo(
    () => models.find((m) => m.id === selectedModelId) || models[0] || null,
    [models, selectedModelId],
  );

  const selectedDocs = useMemo(
    () => corpusDocs.filter((d) => d.selected),
    [corpusDocs],
  );

  const activeHardware = useMemo<DeviceHardwareProfile>(() => {
    if (hardwarePreset === 'detected-host' && hardware) {
      return hardware;
    }
    const basePreset =
      hardwarePreset === 'm5-air-32gb'
        ? APPLE_M5_PRESETS['m5-air-32gb']
        : APPLE_M5_PRESETS['m5-pro-32gb'];
    return {
      ...basePreset,
      runtimeProbes: hardware?.runtimeProbes ?? basePreset.runtimeProbes,
    };
  }, [hardwarePreset, hardware]);

  // Re-run auto-configuration whenever the selected model or active target hardware changes
  const applyAutoConfigure = useCallback(
    (model: DetectedLocalModel | null, hw: DeviceHardwareProfile | null, docs: CorpusDocument[]) => {
      if (!model || !hw) return;
      const plan = autoConfigureLocalTraining(model, hw, docs);
      setConfig(plan.config);
      setAutoRationale(plan.rationale);
    },
    [],
  );

  useEffect(() => {
    if (selectedModel && activeHardware) {
      applyAutoConfigure(selectedModel, activeHardware, selectedDocs);
    }
    // Only auto-reset config when model selection or hardware profile changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedModel?.id, activeHardware.hostname, activeHardware.thermalProfile]);

  const compiledCorpus = useMemo(() => {
    return compileCorpusToJsonl(
      corpusDocs,
      config?.corpusStrategy || 'instruction-qa',
      config?.chunkSizeTokens || 512,
      config?.chunkOverlapTokens || 64,
    );
  }, [corpusDocs, config?.corpusStrategy, config?.chunkSizeTokens, config?.chunkOverlapTokens]);

  const liveMemory = useMemo(() => {
    if (!selectedModel || !config) return null;
    return estimateAnalyticalMemory(selectedModel, config, activeHardware);
  }, [selectedModel, config, activeHardware]);

  const cloudAssessment = useMemo(() => {
    if (!liveMemory || !config) return null;
    return assessCloudBreakEven(liveMemory, config, compiledCorpus.trainCount, activeHardware);
  }, [liveMemory, config, compiledCorpus.trainCount, activeHardware]);

  const trainerBundle = useMemo(() => {
    if (!config) return null;
    return generateOnDeviceTrainerBundle(
      config,
      {
        trainCount: compiledCorpus.trainCount,
        validCount: compiledCorpus.validCount,
      },
      liveMemory ?? undefined,
    );
  }, [config, compiledCorpus.trainCount, compiledCorpus.validCount, liveMemory]);

  const filteredModels = useMemo(() => {
    if (formatFilter === 'ALL') return models;
    return models.filter((m) => m.format === formatFilter);
  }, [models, formatFilter]);

  const filteredCorpus = useMemo(() => {
    const q = corpusSearch.trim().toLowerCase();
    return corpusDocs.filter((doc) => {
      if (corpusSourceFilter !== 'ALL' && doc.source !== corpusSourceFilter) return false;
      if (!q) return true;
      return (
        doc.title.toLowerCase().includes(q) ||
        doc.pathOrId.toLowerCase().includes(q) ||
        doc.tags.some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [corpusDocs, corpusSearch, corpusSourceFilter]);

  // Ingest local model files (header-only slice — never loads multi-GB files into browser RAM)
  async function ingestModelFiles(entries: { file: File; relativePath: string }[]) {
    const found: DetectedLocalModel[] = [];
    for (const { file, relativePath } of entries) {
      const lower = file.name.toLowerCase();
      const isCandidate =
        MODEL_EXTS.some((ext) => lower.endsWith(ext)) || lower === 'modelfile';
      if (!isCandidate) continue;

      const header = await readFileHeaderSlice(file, 8192);
      const inspected = inspectModelFileHeader(
        file.name,
        relativePath || file.name,
        file.size,
        header,
        'browser-scan',
      );
      if (inspected) found.push(inspected);
    }

    if (found.length === 0) {
      setModelScanNotice(
        'No .evrbin, .gguf, .safetensors, or Modelfile files were found in that selection.',
      );
      return;
    }

    setModels((prev) => {
      const existingPaths = new Set(prev.map((m) => m.filePath));
      const fresh = found.filter((m) => !existingPaths.has(m.filePath));
      return [...fresh, ...prev];
    });
    setSelectedModelId(found[0].id);
    setFormatFilter('ALL');
    setModelScanNotice(
      `Detected ${found.length} on-device model file${found.length === 1 ? '' : 's'} (${found.map((m) => m.runtimeLabel).join(', ')}). Auto-configured for "${found[0].name}".`,
    );
  }

  async function handleScanLocalModelFolder() {
    const win = window as Window & {
      showDirectoryPicker?: () => Promise<DirectoryPickerHandle>;
    };
    if (typeof win.showDirectoryPicker === 'function') {
      try {
        const rootHandle = await win.showDirectoryPicker();
        const collected: { file: File; relativePath: string }[] = [];

        async function walkHandle(handle: DirectoryPickerHandle, prefix: string, depth: number) {
          if (depth > 3 || collected.length >= 120 || !handle.entries) return;
          for await (const [name, child] of handle.entries()) {
            if (name === '.git' || name === 'node_modules') continue;
            const rel = prefix ? `${prefix}/${name}` : name;
            if (child.kind === 'file' && child.getFile) {
              const lower = name.toLowerCase();
              if (MODEL_EXTS.some((ext) => lower.endsWith(ext)) || lower === 'modelfile') {
                const file = await child.getFile();
                collected.push({ file, relativePath: rel });
              }
            } else if (child.kind === 'directory') {
              await walkHandle(child, rel, depth + 1);
            }
          }
        }

        await walkHandle(rootHandle, rootHandle.name, 0);
        await ingestModelFiles(collected);
        return;
      } catch (err) {
        if ((err as { name?: string })?.name === 'AbortError') return;
      }
    }
    modelFolderInputRef.current?.click();
  }

  async function handleModelDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setModelDropActive(false);
    const entries = await readDroppedEntries(e.dataTransfer.items);
    await ingestModelFiles(entries);
  }

  // Ingest Obsidian vault folders, markdown notes, and research papers (PDF/LaTeX/TXT)
  async function ingestCorpusFiles(
    entries: { file: File; relativePath: string }[],
    defaultSource: CorpusSourceType,
  ) {
    const imported: CorpusDocument[] = [];
    for (const { file, relativePath } of entries) {
      const lower = file.name.toLowerCase();
      if (relativePath.includes('/.obsidian/') || file.name.startsWith('.')) continue;
      if (!CORPUS_EXTS.some((ext) => lower.endsWith(ext))) continue;
      if (file.size > 15 * 1024 * 1024) continue; // Cap at 15 MB per note/paper

      let rawText = '';
      let source: CorpusSourceType = defaultSource;
      if (lower.endsWith('.pdf')) {
        source = 'research-paper';
        const buf = await file.arrayBuffer();
        rawText = extractTextFromPdfBytes(new Uint8Array(buf), file.name);
      } else {
        rawText = await file.text();
        if (lower.endsWith('.tex')) source = 'research-paper';
      }

      if (!rawText.trim()) continue;
      const parsed = parseObsidianMarkdown(rawText, relativePath || file.name, source);
      imported.push({
        ...parsed,
        id: `doc-${relativePath.replace(/[^a-zA-Z0-9]+/g, '-').toLowerCase().slice(-32)}-${file.size}`,
        selected: true,
        modifiedAt: new Date(file.lastModified || Date.now()).toISOString(),
      });
    }

    if (imported.length === 0) {
      setCorpusIngestNotice(
        'No readable Markdown (.md), text, LaTeX, JSONL, or PDF notes were found in the dropped files.',
      );
      return;
    }

    setCorpusDocs((prev) => {
      const withoutSamplesIfReal = prev.filter((d) => !d.id.startsWith('sample-'));
      const existingKeys = new Set(withoutSamplesIfReal.map((d) => d.pathOrId));
      const fresh = imported.filter((d) => !existingKeys.has(d.pathOrId));
      return [...fresh, ...withoutSamplesIfReal];
    });
    setCorpusIngestNotice(
      `Imported ${imported.length} note${imported.length === 1 ? '' : 's'} & paper${imported.length === 1 ? '' : 's'} into your selectable fine-tuning corpus.`,
    );
  }

  async function handleCorpusDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setCorpusDropActive(false);
    const entries = await readDroppedEntries(e.dataTransfer.items);

    // If the user dropped a model file onto the main corpus dropzone by mistake, route it cleanly!
    const modelEntries = entries.filter(({ file }) => {
      const lower = file.name.toLowerCase();
      return MODEL_EXTS.some((ext) => lower.endsWith(ext)) || lower === 'modelfile';
    });
    const noteEntries = entries.filter(({ file }) => {
      const lower = file.name.toLowerCase();
      return CORPUS_EXTS.some((ext) => lower.endsWith(ext));
    });

    if (modelEntries.length > 0) {
      await ingestModelFiles(modelEntries);
    }
    if (noteEntries.length > 0) {
      await ingestCorpusFiles(noteEntries, 'obsidian');
    } else if (modelEntries.length === 0) {
      setCorpusIngestNotice('Drop an Obsidian vault folder, .md/.txt/.pdf research papers, or model files.');
    }
  }

  function handleImportGoogleDriveDocs(docs: CorpusDocument[]) {
    setCorpusDocs((prev) => {
      const existingIds = new Set(prev.map((d) => d.id));
      const fresh = docs.filter((d) => !existingIds.has(d.id));
      return [...fresh, ...prev];
    });
  }

  function toggleDocSelection(id: string) {
    setCorpusDocs((prev) =>
      prev.map((doc) => (doc.id === id ? { ...doc, selected: !doc.selected } : doc)),
    );
  }

  function selectCorpusSubset(mode: 'all' | 'none' | CorpusSourceType) {
    setCorpusDocs((prev) =>
      prev.map((doc) => ({
        ...doc,
        selected: mode === 'all' ? true : mode === 'none' ? false : doc.source === mode,
      })),
    );
  }

  function removeCorpusDoc(id: string) {
    setCorpusDocs((prev) => prev.filter((d) => d.id !== id));
    if (previewDocId === id) setPreviewDocId(null);
  }

  function triggerDownload(filename: string, content: string, mime = 'text/plain') {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  async function handleStartLocalFinetune() {
    if (!config || !liveMemory) return;
    if (selectedDocs.length === 0 || compiledCorpus.trainCount === 0) {
      setLaunchError('Select at least one Obsidian note, Google Doc, or research paper to compile a training corpus.');
      return;
    }

    setLaunchingRun(true);
    setLaunchError(null);
    try {
      const created = await startLocalFinetuneJob({
        config,
        selectedDocCount: selectedDocs.length,
        compiledExamples: compiledCorpus.trainCount,
        validExamples: compiledCorpus.validCount,
        totalTokens: compiledCorpus.totalTokens,
        estimatedMemoryGb: liveMemory.totalPeakGb,
        availableMemoryGb: activeHardware.totalMemoryGb,
      });
      setLocalJobs((prev) => [created, ...prev]);
    } catch (err) {
      setLaunchError(err instanceof Error ? err.message : 'Unable to start on-device fine-tuning run.');
    } finally {
      setLaunchingRun(false);
    }
  }

  async function handleCancelLocalJob(id: string) {
    try {
      const updated = await cancelLocalFinetuneJob(id);
      setLocalJobs((prev) => prev.map((j) => (j.id === updated.id ? updated : j)));
    } catch {
      // Ignore transient cancel failure
    }
  }

  async function handleStageToVertexCloud() {
    if (!config || !compiledCorpus.trainJsonl.trim()) return;
    setStagingCloud(true);
    setLaunchError(null);
    try {
      const staged = await stageLocalCorpusToCloud({
        runName: config.runName,
        targetBucketUri: defaultBucketPrefix,
        jsonlContent: compiledCorpus.trainJsonl,
      });
      onStageCorpusToVertex({
        gcsUri: staged.gcsUri,
        runName: config.runName,
        baseModelHint: config.modelName,
        exampleCount: compiledCorpus.trainCount,
      });
    } catch (err) {
      setLaunchError(
        err instanceof Error ? err.message : 'Unable to stage compiled corpus to Google Cloud Storage.',
      );
    } finally {
      setStagingCloud(false);
    }
  }

  const previewDoc = corpusDocs.find((d) => d.id === previewDocId) || null;
  const obsidianCount = corpusDocs.filter((d) => d.source === 'obsidian').length;
  const googleCount = corpusDocs.filter(
    (d) => d.source === 'google-docs' || d.source === 'google-drive',
  ).length;
  const paperCount = corpusDocs.filter((d) => d.source === 'research-paper').length;

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4">
        <div className="space-y-1">
          <h1 className="font-display text-2xl font-semibold tracking-tight text-slate-900">
            On-Device Fine-Tuning
          </h1>
          <p className="text-sm text-slate-600 max-w-2xl">
            Auto-detect local LLM models (SafeTensors, GGUF, oMLX, MLX-Serve, Ollama, llama.cpp,
            and custom <span className="font-mono text-slate-800">.evrbin</span>), ingest your
            Obsidian vault, research papers, and Google Docs, and auto-configure on-device training.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleScanLocalModelFolder}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors"
          >
            <FolderOpen className="h-4 w-4 text-slate-500" aria-hidden="true" />
            <span>Scan Device Models Folder</span>
          </button>

          <button
            type="button"
            onClick={() => runDeviceDiscovery(customScanDir || undefined)}
            disabled={discovering}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors disabled:opacity-60"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 text-slate-500 ${discovering ? 'animate-spin' : ''}`}
              aria-hidden="true"
            />
            <span>{discovering ? 'Scanning...' : 'Re-Detect Device'}</span>
          </button>
        </div>
      </div>

      {/* Hidden Directory / File Inputs for fallback folder browsing */}
      <input
        ref={modelFolderInputRef}
        type="file"
        multiple
        webkitdirectory=""
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files || []).map((file) => ({
            file,
            relativePath: file.webkitRelativePath || file.name,
          }));
          if (files.length > 0) ingestModelFiles(files);
          e.target.value = '';
        }}
      />
      <input
        ref={obsidianFolderInputRef}
        type="file"
        multiple
        webkitdirectory=""
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files || []).map((file) => ({
            file,
            relativePath: file.webkitRelativePath || file.name,
          }));
          if (files.length > 0) ingestCorpusFiles(files, 'obsidian');
          e.target.value = '';
        }}
      />
      <input
        ref={researchFilesInputRef}
        type="file"
        multiple
        accept=".md,.markdown,.txt,.pdf,.tex,.json,.jsonl,.canvas,.csv"
        className="hidden"
        onChange={(e) => {
          const files = Array.from(e.target.files || []).map((file) => ({
            file,
            relativePath: file.name,
          }));
          if (files.length > 0) ingestCorpusFiles(files, 'research-paper');
          e.target.value = '';
        }}
      />

      {/* Target Hardware Envelope Selector (Apple M5 32 GB Pro / Air / Detected Host) */}
      <div className="bg-white border border-slate-200 rounded-xl px-4 py-3 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
        <div className="space-y-0.5 min-w-0">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
            <Cpu className="h-4 w-4 text-blue-600 shrink-0" aria-hidden="true" />
            <span>Target Local Hardware Profile</span>
          </div>
          <p className="text-xs text-slate-500 truncate">
            {activeHardware.osVersionNote || activeHardware.acceleratorLabel}
          </p>
        </div>

        <div
          role="group"
          aria-label="Target hardware profile"
          className="flex flex-wrap items-center gap-1.5 shrink-0"
        >
          <button
            type="button"
            onClick={() => setHardwarePreset('m5-pro-32gb')}
            aria-pressed={hardwarePreset === 'm5-pro-32gb'}
            className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-colors ${
              hardwarePreset === 'm5-pro-32gb'
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 bg-slate-100 hover:bg-slate-200'
            }`}
          >
            Apple M5 MacBook Pro · 32 GB
          </button>
          <button
            type="button"
            onClick={() => setHardwarePreset('m5-air-32gb')}
            aria-pressed={hardwarePreset === 'm5-air-32gb'}
            className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-colors ${
              hardwarePreset === 'm5-air-32gb'
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 bg-slate-100 hover:bg-slate-200'
            }`}
          >
            Apple M5 MacBook Air · 32 GB (Fanless)
          </button>
          <button
            type="button"
            onClick={() => setHardwarePreset('detected-host')}
            aria-pressed={hardwarePreset === 'detected-host'}
            className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-colors ${
              hardwarePreset === 'detected-host'
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 bg-slate-100 hover:bg-slate-200'
            }`}
          >
            Detected Host ({hardware ? `${hardware.totalMemoryGb} GB` : '...'})
          </button>
        </div>
      </div>

      {/* 4-Column Hardware & Corpus Summary Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-px bg-slate-200 border border-slate-200 rounded-xl overflow-hidden">
        <div className="bg-white p-4 space-y-1">
          <div className="text-xs text-slate-500">Detected Models</div>
          <div className="text-2xl font-semibold text-slate-900 tabular-nums">
            {models.length}
          </div>
          <div className="text-xs text-slate-500">
            {liveCount > 0 ? `${liveCount} live on host` : '7 formats ready to select'}
          </div>
        </div>

        <div className="bg-white p-4 space-y-1">
          <div className="text-xs text-slate-500">Selected Corpus</div>
          <div className="text-2xl font-semibold text-slate-900 tabular-nums">
            {selectedDocs.length}
            <span className="text-sm font-normal text-slate-400"> / {corpusDocs.length}</span>
          </div>
          <div className="text-xs text-slate-500 tabular-nums">
            {compiledCorpus.totalTokens.toLocaleString()} est. tokens
          </div>
        </div>

        <div className="bg-white p-4 space-y-1">
          <div className="text-xs text-slate-500">Compiled JSONL Split</div>
          <div className="text-2xl font-semibold text-blue-600 tabular-nums">
            {compiledCorpus.trainCount}
            <span className="text-sm font-normal text-slate-400">
              {' '}
              train · {compiledCorpus.validCount} val
            </span>
          </div>
          <div className="text-xs text-slate-500">
            {obsidianCount} Obsidian · {googleCount} Drive · {paperCount} papers
          </div>
        </div>

        <div className="bg-white p-4 space-y-1">
          <div className="text-xs text-slate-500">Analytical Peak Memory</div>
          <div
            className={`text-2xl font-semibold tabular-nums ${
              !liveMemory || liveMemory.status === 'optimal'
                ? 'text-emerald-600'
                : liveMemory.status === 'tight'
                  ? 'text-amber-600'
                  : 'text-rose-600'
            }`}
          >
            {liveMemory ? liveMemory.totalPeakGb.toFixed(1) : '—'} GB
            <span className="text-sm font-normal text-slate-400">
              {' '}
              / {activeHardware.totalMemoryGb} GB
            </span>
          </div>
          <div className="text-xs text-slate-500 truncate">
            {activeHardware.memoryBandwidthGbs
              ? `${activeHardware.memoryBandwidthGbs} GB/s · ~${activeHardware.metalDefaultCapGb ?? 24} GB Metal cap`
              : activeHardware.acceleratorLabel}
          </div>
        </div>
      </div>

      {discoveryError && (
        <div className="flex items-start gap-2.5 px-4 py-3 text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-xl">
          <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{discoveryError}</span>
        </div>
      )}

      {/* SECTION 1: AUTO-DETECTED ON-DEVICE MODELS & RUNTIMES */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              1. Auto-Detected Local Models &amp; Runtimes
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Select any detected model below or drag-and-drop your local weight files (including{' '}
              <span className="font-mono text-slate-700">.evrbin</span>) to inspect headers and
              auto-configure training.
            </p>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              runDeviceDiscovery(customScanDir);
            }}
            className="flex items-center gap-2"
          >
            <input
              type="text"
              value={customScanDir}
              onChange={(e) => setCustomScanDir(e.target.value)}
              placeholder="~/evrbin or ~/models"
              aria-label="Custom on-device model directory to scan"
              className="w-48 px-3 py-1.5 text-xs font-mono bg-slate-50 border border-slate-200 rounded-lg focus:outline-none focus:border-blue-500"
            />
            <button
              type="submit"
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap"
            >
              Scan Path
            </button>
          </form>
        </div>

        {/* Format Filter Tabs */}
        <div
          role="group"
          aria-label="Filter detected models by format"
          className="flex flex-wrap items-center gap-1.5 border-b border-slate-100 pb-3"
        >
          <button
            type="button"
            onClick={() => setFormatFilter('ALL')}
            className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-colors ${
              formatFilter === 'ALL'
                ? 'bg-slate-900 text-white'
                : 'text-slate-600 hover:bg-slate-100'
            }`}
          >
            All Formats ({models.length})
          </button>
          {LOCAL_FORMAT_OPTIONS.map((opt) => {
            const count = models.filter((m) => m.format === opt.id).length;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => setFormatFilter(opt.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-colors ${
                  formatFilter === opt.id
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {opt.label} ({count})
              </button>
            );
          })}
        </div>

        {/* Model Dropzone (reads header bytes only) */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setModelDropActive(true);
          }}
          onDragLeave={() => setModelDropActive(false)}
          onDrop={handleModelDrop}
          className={`border border-dashed rounded-xl px-4 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 transition-colors ${
            modelDropActive
              ? 'border-blue-500 bg-blue-50/70'
              : 'border-slate-300 bg-slate-50/60'
          }`}
        >
          <div className="flex items-center gap-2.5 text-xs text-slate-600">
            <HardDrive className="h-4 w-4 text-slate-400 shrink-0" aria-hidden="true" />
            <span>
              Drag &amp; drop local <span className="font-mono text-slate-800">.evrbin</span>,{' '}
              <span className="font-mono text-slate-800">.gguf</span>,{' '}
              <span className="font-mono text-slate-800">.safetensors</span>, or{' '}
              <span className="font-mono text-slate-800">Modelfile</span> folders here — inspects
              only the 8 KB header on device.
            </span>
          </div>
          <button
            type="button"
            onClick={handleScanLocalModelFolder}
            className="text-xs font-medium text-blue-600 hover:text-blue-700 whitespace-nowrap shrink-0 self-start sm:self-auto"
          >
            Browse model folder
          </button>
        </div>

        {modelScanNotice && (
          <p className="text-xs text-blue-700 bg-blue-50 border border-blue-200 rounded-lg px-3 py-2">
            {modelScanNotice}
          </p>
        )}

        {/* Selectable Models Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {filteredModels.map((model) => {
            const isSelected = selectedModel?.id === model.id;
            return (
              <button
                key={model.id}
                type="button"
                onClick={() => setSelectedModelId(model.id)}
                aria-pressed={isSelected}
                className={`text-left p-4 rounded-xl border transition-colors flex flex-col gap-2 ${
                  isSelected
                    ? 'border-blue-600 bg-blue-50/40 ring-1 ring-blue-600/20'
                    : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/60'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-sm font-semibold text-slate-900 truncate">
                      {model.name}
                    </div>
                    <div className="text-xs text-slate-500 mt-0.5 flex flex-wrap items-center gap-x-1.5 gap-y-0.5">
                      <span
                        className={`font-medium ${
                          model.format === 'evrbin' ? 'text-blue-700' : 'text-slate-700'
                        }`}
                      >
                        {model.runtimeLabel}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="tabular-nums">{model.parameterEstimate}</span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono text-[11px]">{model.quantization}</span>
                      <span aria-hidden="true">·</span>
                      <span className="tabular-nums">{model.sizeLabel}</span>
                    </div>
                  </div>
                  <div
                    className={`h-5 w-5 rounded-full border flex items-center justify-center shrink-0 mt-0.5 ${
                      isSelected
                        ? 'bg-blue-600 border-blue-600 text-white'
                        : 'border-slate-300 bg-white'
                    }`}
                  >
                    {isSelected && <Check className="h-3 w-3" aria-hidden="true" />}
                  </div>
                </div>

                <div className="text-[11px] font-mono text-slate-500 truncate">
                  {model.filePath}
                </div>

                <div className="flex items-center justify-between gap-2 text-[11px] text-slate-500 pt-1 border-t border-slate-100">
                  <span>
                    {model.source === 'live-runtime'
                      ? 'Live local runtime'
                      : model.source === 'device-filesystem'
                        ? 'Detected on disk'
                        : model.source === 'browser-scan'
                          ? 'Scanned from your device'
                          : 'Auto-detected profile'}
                  </span>
                  <span className="tabular-nums">
                    Ctx {(model.contextLength / 1024).toFixed(0)}k
                  </span>
                </div>

                {model.evrbinMeta && (
                  <div className="text-[11px] font-mono text-blue-700 bg-blue-50/80 border border-blue-100 rounded-md px-2.5 py-1.5">
                    Header: {model.evrbinMeta.magic} {model.evrbinMeta.version} · Offset{' '}
                    {model.evrbinMeta.headerBytes} B · {model.evrbinMeta.tensorBlocks} tensor blocks
                  </div>
                )}
              </button>
            );
          })}
        </div>

        {/* Local Runtime Loopback Probes */}
        {hardware && hardware.runtimeProbes.length > 0 && (
          <div className="pt-2 border-t border-slate-100 flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs text-slate-500">
            <span className="font-medium text-slate-700">Local Runtime Probes:</span>
            {hardware.runtimeProbes.map((probe) => (
              <span key={probe.runtime} className="inline-flex items-center gap-1.5">
                <span
                  className={`h-2 w-2 rounded-full ${
                    probe.reachable ? 'bg-emerald-500' : 'bg-slate-300'
                  }`}
                  aria-hidden="true"
                />
                <span className="text-slate-700">{probe.label}</span>
                <span className="font-mono text-[11px] text-slate-400">
                  {probe.endpoint.replace('http://127.0.0.1', '')}
                </span>
                <span>
                  {probe.reachable ? `(${probe.modelsFound} live)` : 'standby'}
                </span>
              </span>
            ))}
          </div>
        )}
      </section>

      {/* SECTION 2: KNOWLEDGE CORPUS — OBSIDIAN VAULT, PAPERS & GOOGLE DRIVE / DOCS */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              2. Personal Knowledge Corpus (Obsidian, Google Docs &amp; Papers)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Drag-and-drop your entire Obsidian vault and research papers, pull all of your Google
              Docs via Google Drive, and toggle individual files for fine-tuning.
            </p>
          </div>
          <div className="text-xs text-slate-500 tabular-nums shrink-0">
            {selectedDocs.length} of {corpusDocs.length} selected ·{' '}
            {compiledCorpus.totalTokens.toLocaleString()} tokens
          </div>
        </div>

        {/* Dual Ingestion Row: Obsidian/Papers Dropzone + Real Google Drive Connector */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Obsidian Vault & Research Papers Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setCorpusDropActive(true);
            }}
            onDragLeave={() => setCorpusDropActive(false)}
            onDrop={handleCorpusDrop}
            className={`border-2 border-dashed rounded-xl p-4 flex flex-col justify-between gap-3 transition-colors ${
              corpusDropActive
                ? 'border-blue-500 bg-blue-50/70'
                : 'border-slate-300 bg-slate-50/70'
            }`}
          >
            <div className="space-y-1.5">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <BookOpen className="h-4 w-4 text-blue-600 shrink-0" aria-hidden="true" />
                <span>Obsidian Vault &amp; Research Papers</span>
              </div>
              <p className="text-xs text-slate-500 leading-relaxed">
                Drag and drop an entire Obsidian vault folder or individual notes &amp; papers (
                <span className="font-mono">.md</span>, <span className="font-mono">.pdf</span>,{' '}
                <span className="font-mono">.tex</span>, <span className="font-mono">.txt</span>,{' '}
                <span className="font-mono">.jsonl</span>). Frontmatter, <span className="font-mono">#tags</span>, and{' '}
                <span className="font-mono">[[wikilinks]]</span> are parsed automatically.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                type="button"
                onClick={() => obsidianFolderInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors"
              >
                <FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Select Obsidian Vault Folder</span>
              </button>
              <button
                type="button"
                onClick={() => researchFilesInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors"
              >
                <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Add Notes / PDF Papers</span>
              </button>
            </div>

            {corpusIngestNotice && (
              <p className="text-xs text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-2">
                {corpusIngestNotice}
              </p>
            )}
          </div>

          {/* Real Google Drive & Google Docs Connector */}
          <GoogleDriveConnector onImportDocuments={handleImportGoogleDriveDocs} />
        </div>

        {/* Selectable Corpus Controls & List */}
        <div className="border border-slate-200 rounded-xl overflow-hidden">
          <div className="bg-slate-50 px-4 py-2.5 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5">
            <div className="relative flex-1 max-w-sm">
              <Search
                className="h-3.5 w-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2"
                aria-hidden="true"
              />
              <input
                type="search"
                value={corpusSearch}
                onChange={(e) => setCorpusSearch(e.target.value)}
                placeholder="Filter notes, docs, or #tags..."
                aria-label="Filter corpus notes and documents"
                className="w-full pl-8 pr-3 py-1.5 text-xs bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-500"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={corpusSourceFilter}
                onChange={(e) => setCorpusSourceFilter(e.target.value as CorpusSourceType | 'ALL')}
                aria-label="Filter corpus by source"
                className="px-2.5 py-1.5 text-xs bg-white border border-slate-200 rounded-lg text-slate-700"
              >
                <option value="ALL">All Sources ({corpusDocs.length})</option>
                <option value="obsidian">Obsidian ({obsidianCount})</option>
                <option value="google-docs">
                  Google Docs ({corpusDocs.filter((d) => d.source === 'google-docs').length})
                </option>
                <option value="google-drive">
                  Google Drive ({corpusDocs.filter((d) => d.source === 'google-drive').length})
                </option>
                <option value="research-paper">Research Papers ({paperCount})</option>
              </select>

              <button
                type="button"
                onClick={() => selectCorpusSubset('all')}
                className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg"
              >
                Select All
              </button>
              <button
                type="button"
                onClick={() => selectCorpusSubset('none')}
                className="px-2.5 py-1.5 text-xs font-medium text-slate-600 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg"
              >
                Clear Selection
              </button>
            </div>
          </div>

          <div className="divide-y divide-slate-100 max-h-80 overflow-y-auto">
            {filteredCorpus.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">
                No documents match the current filter. Drop Obsidian notes or sign in to Google
                Drive above to add your research library.
              </div>
            ) : (
              filteredCorpus.map((doc) => {
                const sourceLabel =
                  doc.source === 'obsidian'
                    ? 'Obsidian'
                    : doc.source === 'google-docs'
                      ? 'Google Docs'
                      : doc.source === 'google-drive'
                        ? 'Google Drive'
                        : 'Research Paper';
                return (
                  <div
                    key={doc.id}
                    className={`px-4 py-3 flex items-start gap-3 transition-colors ${
                      doc.selected ? 'bg-white' : 'bg-slate-50/50 opacity-75'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={doc.selected}
                      onChange={() => toggleDocSelection(doc.id)}
                      aria-label={`Select "${doc.title}" for fine-tuning`}
                      className="mt-1 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
                    />
                    <div className="flex-1 min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <button
                          type="button"
                          onClick={() =>
                            setPreviewDocId((prev) => (prev === doc.id ? null : doc.id))
                          }
                          className="text-left text-sm font-medium text-slate-900 hover:text-blue-700 truncate"
                        >
                          {doc.title}
                        </button>
                        <div className="flex items-center gap-2 text-xs text-slate-500 tabular-nums shrink-0">
                          <span className="font-medium text-slate-700">{sourceLabel}</span>
                          <span aria-hidden="true">·</span>
                          <span>{doc.wordCount.toLocaleString()} words</span>
                          <span aria-hidden="true">·</span>
                          <span>~{doc.estimatedTokens.toLocaleString()} tok</span>
                        </div>
                      </div>

                      <div className="text-xs text-slate-500 truncate">{doc.excerpt}</div>

                      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-400 font-mono">
                        <span className="truncate max-w-xs">{doc.pathOrId}</span>
                        {doc.tags.length > 0 && (
                          <span className="text-slate-500">
                            {doc.tags
                              .slice(0, 4)
                              .map((t) => `#${t}`)
                              .join(' ')}
                          </span>
                        )}
                        {doc.wikilinks.length > 0 && (
                          <span className="text-blue-600">
                            {doc.wikilinks.length} wikilink{doc.wikilinks.length === 1 ? '' : 's'}
                          </span>
                        )}
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={() => removeCorpusDoc(doc.id)}
                      aria-label={`Remove "${doc.title}" from corpus`}
                      className="p-1.5 text-slate-400 hover:text-rose-600 rounded transition-colors shrink-0"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                );
              })
            )}
          </div>

          {previewDoc && (
            <div className="bg-slate-950 text-slate-100 p-4 border-t border-slate-200 space-y-2">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-white">
                  Extracted Text Preview: {previewDoc.title}
                </span>
                <button
                  type="button"
                  onClick={() => setPreviewDocId(null)}
                  className="text-slate-400 hover:text-white"
                >
                  Close
                </button>
              </div>
              <pre className="text-xs font-mono text-slate-300 whitespace-pre-wrap max-h-48 overflow-y-auto leading-relaxed">
                {previewDoc.content.slice(0, 2400)}
                {previewDoc.content.length > 2400 ? '\n... (truncated preview)' : ''}
              </pre>
            </div>
          )}
        </div>
      </section>

      {/* SECTION 3: AUTO-CONFIGURED ON-DEVICE TRAINING PLAN */}
      {config && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                3. Auto-Configured On-Device Fine-Tuning Pipeline
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Every setting is auto-tuned for your selected model and hardware, and remains fully
                selectable.
              </p>
            </div>

            <button
              type="button"
              onClick={() => applyAutoConfigure(selectedModel, activeHardware, selectedDocs)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 border border-blue-200 rounded-lg transition-colors self-start sm:self-auto"
            >
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Re-Run Auto-Configure</span>
            </button>
          </div>

          {/* Rationale Banner */}
          {liveMemory && (
            <div
              className={`px-4 py-3 rounded-xl border text-xs flex items-start gap-2.5 ${
                liveMemory.status === 'optimal'
                  ? 'bg-emerald-50/70 border-emerald-200 text-emerald-900'
                  : liveMemory.status === 'tight'
                    ? 'bg-amber-50/80 border-amber-200 text-amber-900'
                    : 'bg-rose-50/80 border-rose-200 text-rose-900'
              }`}
            >
              {liveMemory.status === 'exceeds' ? (
                <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
              ) : (
                <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
              )}
              <div className="space-y-0.5">
                <div className="font-medium">{autoRationale}</div>
                <div className="opacity-85 tabular-nums">
                  Live analytical peak: {liveMemory.totalPeakGb.toFixed(2)} GB /{' '}
                  {activeHardware.totalMemoryGb} GB RAM (default Metal cap{' '}
                  {liveMemory.defaultMetalCapGb} GB ·{' '}
                  {liveMemory.status === 'optimal'
                    ? 'Fits cleanly under macOS GPU working-set limit'
                    : liveMemory.status === 'tight'
                      ? 'Tight fit — enable --grad-checkpoint or raise wired_limit_mb'
                      : 'Exceeds physical memory — switch to 4-bit QLoRA/ORPO or offload to cloud GPU'}
                  ).
                </div>
              </div>
            </div>
          )}

          {/* Selectable Training Options Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div>
              <label
                htmlFor="local-run-name"
                className="block text-xs font-medium text-slate-700 mb-1"
              >
                Run Name
              </label>
              <input
                id="local-run-name"
                type="text"
                value={config.runName}
                onChange={(e) => setConfig({ ...config, runName: e.target.value })}
                className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-500"
              />
            </div>

            <div>
              <label
                htmlFor="local-backend"
                className="block text-xs font-medium text-slate-700 mb-1"
              >
                On-Device Training Backend
              </label>
              <select
                id="local-backend"
                value={config.backend}
                onChange={(e) =>
                  setConfig({ ...config, backend: e.target.value as LocalFinetuneBackend })
                }
                className="w-full px-3 py-2 text-xs bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-500"
              >
                {(Object.keys(LOCAL_BACKEND_LABELS) as LocalFinetuneBackend[]).map((key) => (
                  <option key={key} value={key}>
                    {LOCAL_BACKEND_LABELS[key]}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="local-method"
                className="block text-xs font-medium text-slate-700 mb-1"
              >
                Adaptation Method
              </label>
              <select
                id="local-method"
                value={config.method}
                onChange={(e) =>
                  setConfig({ ...config, method: e.target.value as LocalFinetuneMethod })
                }
                className="w-full px-3 py-2 text-xs bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-500"
              >
                <option value="qlora">QLoRA (4-bit Low-Rank Adapter)</option>
                <option value="lora">LoRA (BF16/FP16 Adapter)</option>
                <option value="dora">DoRA (Weight-Decomposed LoRA)</option>
                <option value="evrbin-native-delta">.evrbin Native Binary Delta</option>
                <option value="full">Full Parameter Fine-Tuning</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="local-corpus-strategy"
                className="block text-xs font-medium text-slate-700 mb-1"
              >
                Corpus Compilation Mode
              </label>
              <select
                id="local-corpus-strategy"
                value={config.corpusStrategy}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    corpusStrategy: e.target.value as CorpusFormatStrategy,
                  })
                }
                className="w-full px-3 py-2 text-xs bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-500"
              >
                <option value="instruction-qa">Instruction / Q&amp;A Pairs (ChatML)</option>
                <option value="research-synthesis">Research Synthesis &amp; Citations</option>
                <option value="continued-pretraining">Continued Pretraining (Raw CPT Text)</option>
              </select>
            </div>
          </div>

          {/* Training Objective & Precision Row */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label
                htmlFor="local-objective"
                className="block text-xs font-medium text-slate-700 mb-1"
              >
                Training Objective
              </label>
              <select
                id="local-objective"
                value={config.objective ?? 'sft'}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    objective: e.target.value as LocalFinetuneObjective,
                  })
                }
                className="w-full px-3 py-2 text-xs bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-500"
              >
                <option value="sft">SFT (Supervised Instruction Tuning)</option>
                <option value="orpo">ORPO (Reference-Free Preference · Best for 32 GB)</option>
                <option value="dpo">DPO (Preference + Reference Model RAM)</option>
                <option value="grpo">GRPO (Rollout-Heavy RL · Cloud Advised)</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="local-quant"
                className="block text-xs font-medium text-slate-700 mb-1"
              >
                Weight Precision / Quantization
              </label>
              <select
                id="local-quant"
                value={config.quantization}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    quantization: e.target.value as LocalFinetuneConfig['quantization'],
                  })
                }
                className="w-full px-3 py-2 text-xs bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-500"
              >
                <option value="4-bit">4-bit Quantized (MLX 4-bit / QLoRA)</option>
                <option value="8-bit">8-bit Quantized</option>
                <option value="bf16">BF16 (Recommended non-quantized on M5)</option>
                <option value="fp16">FP16 (Risk of gradient overflow — prefer BF16)</option>
                <option value="native-evr">Native .evrbin Tensor Precision</option>
              </select>
            </div>

            <div>
              <label
                htmlFor="local-output-path"
                className="block text-xs font-medium text-slate-700 mb-1"
              >
                On-Device Output Artifact Path
              </label>
              <input
                id="local-output-path"
                type="text"
                value={config.outputPath}
                onChange={(e) => setConfig({ ...config, outputPath: e.target.value })}
                className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-200 rounded-lg focus:outline-none focus:border-blue-500"
              />
            </div>
          </div>

          {/* Numeric Hyperparameters Row (including M5 Grad Accum & LoRA Layers) */}
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
            <div>
              <label htmlFor="loc-epochs" className="block text-[11px] font-medium text-slate-600 mb-1">
                Epochs
              </label>
              <input
                id="loc-epochs"
                type="number"
                min={1}
                max={20}
                value={config.epochs}
                onChange={(e) => setConfig({ ...config, epochs: Math.max(1, Number(e.target.value) || 1) })}
                className="w-full px-2.5 py-1.5 text-xs tabular-nums bg-white border border-slate-200 rounded-lg"
              />
            </div>
            <div>
              <label htmlFor="loc-lr" className="block text-[11px] font-medium text-slate-600 mb-1">
                Learning Rate
              </label>
              <input
                id="loc-lr"
                type="number"
                step="0.00001"
                value={config.learningRate}
                onChange={(e) =>
                  setConfig({ ...config, learningRate: Math.max(0.000001, Number(e.target.value) || 0.0001) })
                }
                className="w-full px-2.5 py-1.5 text-xs tabular-nums bg-white border border-slate-200 rounded-lg"
              />
            </div>
            <div>
              <label htmlFor="loc-batch" className="block text-[11px] font-medium text-slate-600 mb-1">
                Batch Size
              </label>
              <input
                id="loc-batch"
                type="number"
                min={1}
                max={64}
                value={config.batchSize}
                onChange={(e) =>
                  setConfig({ ...config, batchSize: Math.max(1, Number(e.target.value) || 1) })
                }
                className="w-full px-2.5 py-1.5 text-xs tabular-nums bg-white border border-slate-200 rounded-lg"
              />
            </div>
            <div>
              <label htmlFor="loc-grad-accum" className="block text-[11px] font-medium text-slate-600 mb-1">
                Grad Accum
              </label>
              <input
                id="loc-grad-accum"
                type="number"
                min={1}
                max={64}
                value={config.gradAccumulationSteps ?? 8}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    gradAccumulationSteps: Math.max(1, Number(e.target.value) || 1),
                  })
                }
                className="w-full px-2.5 py-1.5 text-xs tabular-nums bg-white border border-slate-200 rounded-lg"
              />
            </div>
            <div>
              <label htmlFor="loc-layers" className="block text-[11px] font-medium text-slate-600 mb-1">
                LoRA Layers
              </label>
              <input
                id="loc-layers"
                type="number"
                min={-1}
                max={80}
                value={config.numLayers ?? 16}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    numLayers: Number(e.target.value) || 16,
                  })
                }
                className="w-full px-2.5 py-1.5 text-xs tabular-nums bg-white border border-slate-200 rounded-lg"
              />
            </div>
            <div>
              <label htmlFor="loc-rank" className="block text-[11px] font-medium text-slate-600 mb-1">
                LoRA Rank (r)
              </label>
              <input
                id="loc-rank"
                type="number"
                min={4}
                max={128}
                step={4}
                value={config.loraRank}
                onChange={(e) =>
                  setConfig({ ...config, loraRank: Math.max(4, Number(e.target.value) || 16) })
                }
                className="w-full px-2.5 py-1.5 text-xs tabular-nums bg-white border border-slate-200 rounded-lg"
              />
            </div>
            <div>
              <label htmlFor="loc-chunk" className="block text-[11px] font-medium text-slate-600 mb-1">
                Chunk Tokens
              </label>
              <input
                id="loc-chunk"
                type="number"
                min={128}
                max={4096}
                step={64}
                value={config.chunkSizeTokens}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    chunkSizeTokens: Math.max(128, Number(e.target.value) || 512),
                  })
                }
                className="w-full px-2.5 py-1.5 text-xs tabular-nums bg-white border border-slate-200 rounded-lg"
              />
            </div>
            <div>
              <label htmlFor="loc-seq" className="block text-[11px] font-medium text-slate-600 mb-1">
                Max Seq Len
              </label>
              <input
                id="loc-seq"
                type="number"
                min={256}
                max={32768}
                step={256}
                value={config.maxSeqLength}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    maxSeqLength: Math.max(256, Number(e.target.value) || 2048),
                  })
                }
                className="w-full px-2.5 py-1.5 text-xs tabular-nums bg-white border border-slate-200 rounded-lg"
              />
            </div>
          </div>

          {/* M5 Memory & Thermal Execution Flags */}
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2 pt-1 text-xs text-slate-700">
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={config.gradCheckpoint !== false}
                onChange={(e) => setConfig({ ...config, gradCheckpoint: e.target.checked })}
                className="rounded border-slate-300 text-blue-600 focus:ring-blue-600"
              />
              <span>
                <span className="font-mono text-slate-900">--grad-checkpoint</span>{' '}
                <span className="text-slate-500">(mandatory &gt;8 GB)</span>
              </span>
            </label>
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={config.maskPrompt !== false}
                onChange={(e) => setConfig({ ...config, maskPrompt: e.target.checked })}
                className="rounded border-slate-300 text-blue-600 focus:ring-blue-600"
              />
              <span>
                <span className="font-mono text-slate-900">--mask-prompt</span>{' '}
                <span className="text-slate-500">(loss on assistant tokens only)</span>
              </span>
            </label>
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(config.enableAirSegmentation)}
                onChange={(e) => setConfig({ ...config, enableAirSegmentation: e.target.checked })}
                className="rounded border-slate-300 text-blue-600 focus:ring-blue-600"
              />
              <span>
                <span className="font-mono text-slate-900">--resume-adapter-file</span>{' '}
                <span className="text-slate-500">(MacBook Air segmented runs)</span>
              </span>
            </label>
          </div>

          {/* Dedicated Homegrown .evrbin Parameters */}
          {(config.modelFormat === 'evrbin' || config.backend === 'evrbin-trainer') && (
            <div className="bg-blue-50/60 border border-blue-200 rounded-xl p-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label
                  htmlFor="evrbin-offset"
                  className="block text-xs font-medium text-blue-900 mb-1"
                >
                  .evrbin Binary Header Offset (bytes)
                </label>
                <input
                  id="evrbin-offset"
                  type="number"
                  min={64}
                  max={65536}
                  step={64}
                  value={config.evrbinHeaderOffset ?? 256}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      evrbinHeaderOffset: Math.max(64, Number(e.target.value) || 256),
                    })
                  }
                  className="w-full px-3 py-1.5 text-xs font-mono bg-white border border-blue-200 rounded-lg"
                />
              </div>
              <div>
                <label
                  htmlFor="evrbin-mode"
                  className="block text-xs font-medium text-blue-900 mb-1"
                >
                  .evrbin Checkpoint Write Mode
                </label>
                <select
                  id="evrbin-mode"
                  value={config.evrbinCheckpointMode ?? 'delta-patch'}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      evrbinCheckpointMode: e.target.value as 'delta-patch' | 'full-rewrite',
                    })
                  }
                  className="w-full px-3 py-1.5 text-xs bg-white border border-blue-200 rounded-lg"
                >
                  <option value="delta-patch">
                    Delta Patch (preserve header + fuse LoRA deltas)
                  </option>
                  <option value="full-rewrite">
                    Full Binary Rewrite (emit standalone .evrbin)
                  </option>
                </select>
              </div>
            </div>
          )}

          {/* Analytical Mixed-Precision Memory Breakdown & Local vs Cloud GPU Break-Even Advisor */}
          {liveMemory && cloudAssessment && (
            <AppleM5MemoryPanel
              hardware={activeHardware}
              memory={liveMemory}
              cloud={cloudAssessment}
            />
          )}

          {/* Auto-Generated Trainer Bundle & Compiled JSONL Preview */}
          {trainerBundle && (
            <div className="border border-slate-200 rounded-xl overflow-hidden">
              <div className="bg-slate-50 px-4 py-2.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1" role="tablist">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={bundleTab === 'script'}
                    onClick={() => setBundleTab('script')}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg transition-colors ${
                      bundleTab === 'script'
                        ? 'bg-white text-slate-900 border border-slate-200'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <FileCode2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Auto-Generated Trainer ({trainerBundle.scriptFilename})</span>
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={bundleTab === 'jsonl'}
                    onClick={() => setBundleTab('jsonl')}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg transition-colors ${
                      bundleTab === 'jsonl'
                        ? 'bg-white text-slate-900 border border-slate-200'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>
                      Compiled JSONL ({compiledCorpus.trainCount} train / {compiledCorpus.validCount} val)
                    </span>
                  </button>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(trainerBundle.command).catch(() => {});
                      setCopiedCommand(true);
                      setTimeout(() => setCopiedCommand(false), 2000);
                    }}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg"
                  >
                    {copiedCommand ? (
                      <Check className="h-3.5 w-3.5 text-emerald-600" aria-hidden="true" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    <span>{copiedCommand ? 'Copied CLI' : 'Copy CLI Command'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      triggerDownload(trainerBundle.scriptFilename, trainerBundle.scriptContent)
                    }
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Download {trainerBundle.scriptFilename}</span>
                  </button>
                  <button
                    type="button"
                    disabled={!compiledCorpus.trainJsonl}
                    onClick={() =>
                      triggerDownload(
                        `${config.runName}-train.jsonl`,
                        compiledCorpus.trainJsonl + '\n',
                        'application/jsonl',
                      )
                    }
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg disabled:opacity-50"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Download train.jsonl</span>
                  </button>
                </div>
              </div>

              {bundleTab === 'script' ? (
                <div className="bg-slate-950 text-slate-100 p-4 space-y-3">
                  <div className="text-[11px] font-mono text-emerald-400 bg-slate-900 border border-slate-800 rounded-lg px-3 py-2 overflow-x-auto">
                    $ {trainerBundle.command}
                  </div>
                  <pre className="text-xs font-mono text-slate-300 overflow-x-auto max-h-60 leading-relaxed">
                    {trainerBundle.scriptContent}
                  </pre>
                </div>
              ) : (
                <div className="bg-slate-950 text-slate-100 p-4 space-y-2">
                  {compiledCorpus.trainJsonl ? (
                    <pre className="text-xs font-mono text-slate-300 overflow-x-auto max-h-64 leading-relaxed">
                      {compiledCorpus.trainJsonl.split('\n').slice(0, 6).join('\n')}
                      {compiledCorpus.trainCount > 6
                        ? `\n... (+${compiledCorpus.trainCount - 6} more JSONL records)`
                        : ''}
                    </pre>
                  ) : (
                    <div className="text-xs text-slate-400">
                      Select at least one document in Section 2 to generate training records.
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {launchError && (
            <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
              {launchError}
            </div>
          )}

          {/* Action Footer */}
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pt-2 border-t border-slate-100">
            <button
              type="button"
              onClick={handleStageToVertexCloud}
              disabled={stagingCloud || compiledCorpus.trainCount === 0}
              className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors disabled:opacity-50"
            >
              {stagingCloud ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              ) : (
                <CloudUpload className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
              )}
              <span>Optional: Offload Corpus to Vertex AI Cloud</span>
            </button>

            <button
              type="button"
              onClick={handleStartLocalFinetune}
              disabled={launchingRun || compiledCorpus.trainCount === 0}
              className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-lg transition-colors disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
            >
              {launchingRun ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <Play className="h-4 w-4" aria-hidden="true" />
              )}
              <span>
                {launchingRun ? 'Starting On-Device Run...' : 'Start On-Device Fine-Tuning'}
              </span>
            </button>
          </div>
        </section>
      )}

      {/* SECTION 4: ACTIVE & RECENT ON-DEVICE RUNS */}
      {localJobs.length > 0 && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                4. On-Device Fine-Tuning Runs ({localJobs.length})
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Live progress, loss trajectory, and downloadable local execution bundles for your
                device runs.
              </p>
            </div>
            <button
              type="button"
              onClick={loadLocalJobs}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Refresh</span>
            </button>
          </div>

          <div className="space-y-4">
            {localJobs.map((job) => (
              <div
                key={job.id}
                className="border border-slate-200 rounded-xl overflow-hidden"
              >
                <div className="p-4 bg-white space-y-3">
                  <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <Cpu className="h-4 w-4 text-blue-600 shrink-0" aria-hidden="true" />
                        <span className="text-sm font-semibold text-slate-900 truncate">
                          {job.config.runName}
                        </span>
                        <span
                          className={`text-xs font-medium ${
                            job.status === 'SUCCEEDED'
                              ? 'text-emerald-700'
                              : job.status === 'RUNNING'
                                ? 'text-blue-700'
                                : 'text-slate-500'
                          }`}
                        >
                          · {job.status}
                        </span>
                      </div>
                      <div className="text-xs text-slate-500 mt-0.5">
                        {job.config.modelName} ({job.config.modelFormat}) · {job.config.backend} ·{' '}
                        {job.selectedDocCount} docs ({job.compiledExamples} examples)
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => triggerDownload(job.scriptFilename, job.generatedScript)}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg"
                      >
                        <Download className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>{job.scriptFilename}</span>
                      </button>
                      {job.status === 'RUNNING' && (
                        <button
                          type="button"
                          onClick={() => handleCancelLocalJob(job.id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-lg"
                        >
                          <Square className="h-3 w-3" aria-hidden="true" />
                          <span>Cancel</span>
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Progress & Loss Bar */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs text-slate-600 tabular-nums">
                      <span>
                        Progress {job.progress}% · Epoch {job.currentEpoch}/{job.config.epochs}
                      </span>
                      <span>
                        Train loss {job.trainLoss.toFixed(3)} · Eval loss {job.evalLoss.toFixed(3)}
                      </span>
                    </div>
                    <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className={`h-full transition-all duration-300 ${
                          job.status === 'SUCCEEDED'
                            ? 'bg-emerald-600'
                            : job.status === 'CANCELLED'
                              ? 'bg-slate-400'
                              : 'bg-blue-600'
                        }`}
                        style={{ width: `${job.progress}%` }}
                      />
                    </div>
                  </div>
                </div>

                {/* Structured Logs Strip */}
                <div className="bg-slate-950 text-slate-200 px-4 py-3 font-mono text-[11px] space-y-1">
                  <div className="flex items-center gap-1.5 text-slate-400 pb-1">
                    <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>On-Device Execution Log</span>
                  </div>
                  {job.logs.map((entry, i) => (
                    <div key={i} className="flex items-start gap-2 leading-relaxed">
                      <span className="text-slate-500 shrink-0 tabular-nums">
                        {new Date(entry.timestamp).toLocaleTimeString()}
                      </span>
                      <span className="text-blue-400 shrink-0">[{entry.step}]</span>
                      <span className="text-slate-200 break-words">{entry.message}</span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
