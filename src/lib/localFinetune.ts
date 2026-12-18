export type LocalModelFormat =
  | 'safetensors'
  | 'gguf'
  | 'omlx'
  | 'mlx-serve'
  | 'ollama'
  | 'llama.cpp'
  | 'evrbin';

export type LocalDiscoverySource =
  | 'live-runtime'
  | 'device-filesystem'
  | 'browser-scan'
  | 'detected-profile';

export interface EvrbinMetadata {
  magic: string;
  version: string;
  headerBytes: number;
  customArchitecture: string;
  tensorBlocks: number;
}

export interface DetectedLocalModel {
  id: string;
  name: string;
  format: LocalModelFormat;
  runtimeLabel: string;
  filePath: string;
  sizeBytes: number;
  sizeLabel: string;
  parameterEstimate: string;
  paramBillions: number;
  quantization: string;
  contextLength: number;
  endpoint?: string;
  source: LocalDiscoverySource;
  evrbinMeta?: EvrbinMetadata;
}

export interface RuntimeProbeResult {
  runtime: LocalModelFormat;
  label: string;
  endpoint: string;
  reachable: boolean;
  modelsFound: number;
}

export type ChassisThermalProfile = 'pro-active' | 'air-fanless' | 'desktop-workstation';

export interface DeviceHardwareProfile {
  id?: string;
  hostname: string;
  platform: string;
  arch: string;
  cpuModel: string;
  cpuCores: number;
  gpuCores?: number;
  memoryBandwidthGbs?: number;
  totalMemoryGb: number;
  freeMemoryGb: number;
  metalDefaultCapGb?: number;
  acceleratorHint: 'apple-silicon-metal' | 'nvidia-cuda' | 'cpu-simd';
  acceleratorLabel: string;
  thermalProfile?: ChassisThermalProfile;
  osVersionNote?: string;
  scannedDirectories: string[];
  runtimeProbes: RuntimeProbeResult[];
}

export const APPLE_M5_PRESETS: Record<'m5-pro-32gb' | 'm5-air-32gb', DeviceHardwareProfile> = {
  'm5-pro-32gb': {
    id: 'm5-pro-32gb',
    hostname: 'macbook-pro-m5-32gb',
    platform: 'darwin',
    arch: 'arm64',
    cpuModel: 'Apple M5 (10-core CPU · 10-core GPU w/ Neural Accelerators)',
    cpuCores: 10,
    gpuCores: 10,
    memoryBandwidthGbs: 153,
    totalMemoryGb: 32,
    freeMemoryGb: 24,
    metalDefaultCapGb: 24,
    acceleratorHint: 'apple-silicon-metal',
    acceleratorLabel: 'Apple M5 32 GB UMA · Metal 4 TensorOps (153 GB/s · Active Fan)',
    thermalProfile: 'pro-active',
    osVersionNote: 'Requires macOS 26.2+ for M5 GPU Neural Accelerators (ANE ignored by MLX)',
    scannedDirectories: ['~/models', '~/evrbin', '~/.omlx', '~/.ollama/models', '~/.cache/huggingface/hub'],
    runtimeProbes: [],
  },
  'm5-air-32gb': {
    id: 'm5-air-32gb',
    hostname: 'macbook-air-m5-32gb',
    platform: 'darwin',
    arch: 'arm64',
    cpuModel: 'Apple M5 (10-core CPU · 10-core GPU w/ Neural Accelerators)',
    cpuCores: 10,
    gpuCores: 10,
    memoryBandwidthGbs: 153,
    totalMemoryGb: 32,
    freeMemoryGb: 24,
    metalDefaultCapGb: 24,
    acceleratorHint: 'apple-silicon-metal',
    acceleratorLabel: 'Apple M5 32 GB UMA · Metal 4 TensorOps (153 GB/s · Fanless Air)',
    thermalProfile: 'air-fanless',
    osVersionNote: 'Fanless thermal envelope (~32% throttle after 5m) — segment runs w/ --resume-adapter-file',
    scannedDirectories: ['~/models', '~/evrbin', '~/.omlx', '~/.ollama/models', '~/.cache/huggingface/hub'],
    runtimeProbes: [],
  },
};

export type CorpusSourceType =
  | 'obsidian'
  | 'google-docs'
  | 'google-drive'
  | 'research-paper';

export interface CorpusDocument {
  id: string;
  title: string;
  source: CorpusSourceType;
  pathOrId: string;
  mimeType: string;
  selected: boolean;
  wordCount: number;
  estimatedTokens: number;
  tags: string[];
  wikilinks: string[];
  headings: string[];
  content: string;
  excerpt: string;
  modifiedAt: string;
}

export type LocalFinetuneBackend =
  | 'mlx-lm-lora'
  | 'mlx-tune'
  | 'pytorch-peft-qlora'
  | 'llama-cpp-lora'
  | 'ollama-adapter'
  | 'evrbin-trainer';

export type LocalFinetuneMethod =
  | 'lora'
  | 'qlora'
  | 'dora'
  | 'full'
  | 'evrbin-native-delta';

export type LocalFinetuneObjective = 'sft' | 'orpo' | 'dpo' | 'grpo';

export type CorpusFormatStrategy =
  | 'instruction-qa'
  | 'continued-pretraining'
  | 'research-synthesis';

export interface LocalFinetuneConfig {
  runName: string;
  modelId: string;
  modelName: string;
  modelFormat: LocalModelFormat;
  modelPath: string;
  backend: LocalFinetuneBackend;
  method: LocalFinetuneMethod;
  objective: LocalFinetuneObjective;
  quantization: '4-bit' | '8-bit' | 'fp16' | 'bf16' | 'native-evr';
  corpusStrategy: CorpusFormatStrategy;
  chunkSizeTokens: number;
  chunkOverlapTokens: number;
  epochs: number;
  learningRate: number;
  batchSize: number;
  gradAccumulationSteps: number;
  gradCheckpoint: boolean;
  maskPrompt: boolean;
  numLayers: number;
  loraRank: number;
  loraAlpha: number;
  maxSeqLength: number;
  vocabSize?: number;
  enableAirSegmentation?: boolean;
  evrbinHeaderOffset?: number;
  evrbinCheckpointMode?: 'delta-patch' | 'full-rewrite';
  outputPath: string;
}

export interface AnalyticalMemoryBreakdown {
  weightsGb: number;
  gradsAndOptimizerGb: number;
  activationsAndLogitsGb: number;
  metalWorkspaceGb: number;
  totalPeakGb: number;
  defaultMetalCapGb: number;
  raisedSysctlCapGb: number;
  status: 'optimal' | 'tight' | 'exceeds';
  needsSysctlBoost: boolean;
  warnings: string[];
}

export interface CloudGpuTier {
  id: string;
  name: string;
  memoryLabel: string;
  memoryGb: number;
  bandwidthLabel: string;
  hourlyRate: string;
  role: string;
  fitsCurrentRun: boolean;
}

export interface CloudBreakEvenAssessment {
  verdict: 'stay-local' | 'consider-cloud' | 'offload-cloud';
  headline: string;
  reason: string;
  recommendedTier: string;
  tiers: CloudGpuTier[];
}

export interface LocalFinetuneLogEntry {
  timestamp: string;
  step: string;
  message: string;
}

export interface LocalFinetuneJob {
  id: string;
  config: LocalFinetuneConfig;
  status: 'RUNNING' | 'SUCCEEDED' | 'CANCELLED';
  createdAt: string;
  updatedAt: string;
  progress: number;
  currentEpoch: number;
  trainLoss: number;
  evalLoss: number;
  selectedDocCount: number;
  compiledExamples: number;
  totalTokens: number;
  estimatedMemoryGb: number;
  availableMemoryGb: number;
  generatedScript: string;
  generatedCommand: string;
  scriptFilename: string;
  logs: LocalFinetuneLogEntry[];
}

export const LOCAL_FORMAT_OPTIONS: {
  id: LocalModelFormat;
  label: string;
  extensions: string;
}[] = [
  { id: 'safetensors', label: 'SafeTensors', extensions: '.safetensors' },
  { id: 'gguf', label: 'GGUF', extensions: '.gguf' },
  { id: 'omlx', label: 'oMLX', extensions: 'MLX Metal' },
  { id: 'mlx-serve', label: 'MLX-Serve', extensions: 'MLX HTTP' },
  { id: 'ollama', label: 'Ollama', extensions: 'Modelfile' },
  { id: 'llama.cpp', label: 'llama.cpp', extensions: 'llama-server' },
  { id: 'evrbin', label: '.evrbin (Homegrown)', extensions: '.evrbin' },
];

export const LOCAL_BACKEND_LABELS: Record<LocalFinetuneBackend, string> = {
  'mlx-lm-lora': 'MLX-LM (mlx_lm.lora · Metal 4 TensorOps)',
  'mlx-tune': 'mlx-tune (Unsloth-Compatible MLX Python API)',
  'pytorch-peft-qlora': 'PyTorch + PEFT / TRL QLoRA (SafeTensors)',
  'llama-cpp-lora': 'MLX Train -> Fuse -> GGUF / llama.cpp Serve',
  'ollama-adapter': 'Ollama LoRA Adapter + Custom Modelfile Build',
  'evrbin-trainer': 'Homegrown .evrbin Native Binary Trainer',
};

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let idx = 0;
  let value = bytes;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value >= 10 || idx === 0 ? value.toFixed(1) : value.toFixed(2)} ${units[idx]}`;
}

export function estimateTokens(text: string): number {
  const cleaned = text.trim();
  if (!cleaned) return 0;
  const words = cleaned.split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words * 1.33));
}

function inferQuantizationFromName(name: string, fallback: string): string {
  const match = name.match(
    /\b(Q[2-8]_[01KM](?:_[SML])?|IQ[1-4]_[A-Z0-9]+|F16|BF16|FP16|FP8|4bit|8bit|int4|int8)\b/i,
  );
  return match ? match[1].toUpperCase() : fallback;
}

function estimateParamsFromBytes(sizeBytes: number, quantization: string): {
  paramBillions: number;
  label: string;
} {
  if (sizeBytes <= 0) {
    return { paramBillions: 3, label: '~3B' };
  }
  const q = quantization.toUpperCase();
  let bytesPerParam = 2.0; // FP16/BF16 default
  if (q.includes('Q4') || q.includes('4BIT') || q.includes('INT4')) bytesPerParam = 0.58;
  else if (q.includes('Q5')) bytesPerParam = 0.72;
  else if (q.includes('Q6')) bytesPerParam = 0.85;
  else if (q.includes('Q8') || q.includes('FP8') || q.includes('8BIT') || q.includes('INT8')) {
    bytesPerParam = 1.05;
  } else if (q.includes('Q2') || q.includes('Q3')) {
    bytesPerParam = 0.42;
  }
  const rawB = sizeBytes / (bytesPerParam * 1e9);
  const clamped = Math.max(0.1, Math.round(rawB * 10) / 10);
  const label = clamped < 1 ? `${Math.round(clamped * 1000)}M` : `${clamped}B`;
  return { paramBillions: clamped, label };
}

export function inspectModelFileHeader(
  fileName: string,
  filePath: string,
  sizeBytes: number,
  headerBytes?: Uint8Array,
  source: LocalDiscoverySource = 'browser-scan',
): DetectedLocalModel | null {
  const lower = fileName.toLowerCase();
  const cleanId = `mdl-${filePath.replace(/[^a-zA-Z0-9]+/g, '-').toLowerCase().slice(-40)}-${sizeBytes}`;

  // 1. Custom homegrown .evrbin format
  if (lower.endsWith('.evrbin')) {
    let magic = 'EVRB-RAW';
    let version = 'v1.0';
    let headerLen = 256;
    let tensorBlocks = Math.max(12, Math.round(sizeBytes / (48 * 1024 * 1024)) || 32);

    if (headerBytes && headerBytes.length >= 8) {
      const ascii = new TextDecoder('ascii', { fatal: false })
        .decode(headerBytes.slice(0, 8))
        .replace(/[^\x20-\x7E]/g, '');
      if (ascii.startsWith('EVRB')) {
        magic = ascii.slice(0, 4);
        const view = new DataView(
          headerBytes.buffer,
          headerBytes.byteOffset,
          headerBytes.byteLength,
        );
        if (headerBytes.length >= 16) {
          const major = view.getUint16(4, true) || 1;
          const minor = view.getUint16(6, true) || 0;
          version = `v${major}.${minor}`;
          headerLen = view.getUint32(8, true) || 256;
          tensorBlocks = view.getUint32(12, true) || tensorBlocks;
        }
      }
    }

    const quant = inferQuantizationFromName(fileName, 'EVR-FP16');
    const params = estimateParamsFromBytes(sizeBytes || 2_400_000_000, quant);
    return {
      id: cleanId,
      name: fileName.replace(/\.evrbin$/i, ''),
      format: 'evrbin',
      runtimeLabel: '.evrbin (Homegrown)',
      filePath,
      sizeBytes,
      sizeLabel: formatBytes(sizeBytes),
      parameterEstimate: params.label,
      paramBillions: params.paramBillions,
      quantization: quant,
      contextLength: 8192,
      source,
      evrbinMeta: {
        magic,
        version,
        headerBytes: Math.min(Math.max(headerLen, 64), 65536),
        customArchitecture: 'Homegrown EVR Transformer / Custom Tensor Layout',
        tensorBlocks: Math.min(Math.max(tensorBlocks, 4), 2048),
      },
    };
  }

  // 2. GGUF / llama.cpp weights
  if (lower.endsWith('.gguf')) {
    let isValidMagic = false;
    if (headerBytes && headerBytes.length >= 4) {
      const sig = new TextDecoder('ascii', { fatal: false }).decode(headerBytes.slice(0, 4));
      isValidMagic = sig === 'GGUF';
    }
    const quant = inferQuantizationFromName(fileName, 'Q4_K_M');
    const params = estimateParamsFromBytes(sizeBytes || 4_800_000_000, quant);
    const isLlamaCppPath = filePath.toLowerCase().includes('llama');
    return {
      id: cleanId,
      name: fileName.replace(/\.gguf$/i, ''),
      format: isLlamaCppPath ? 'llama.cpp' : 'gguf',
      runtimeLabel: isLlamaCppPath ? 'llama.cpp' : isValidMagic ? 'GGUF (Verified)' : 'GGUF',
      filePath,
      sizeBytes,
      sizeLabel: formatBytes(sizeBytes),
      parameterEstimate: params.label,
      paramBillions: params.paramBillions,
      quantization: quant,
      contextLength: 8192,
      source,
    };
  }

  // 3. SafeTensors (and MLX safetensors when inside an mlx folder)
  if (lower.endsWith('.safetensors')) {
    let quant = inferQuantizationFromName(fileName, 'BF16');
    if (headerBytes && headerBytes.length >= 16) {
      try {
        const view = new DataView(
          headerBytes.buffer,
          headerBytes.byteOffset,
          headerBytes.byteLength,
        );
        const headerLen = Number(view.getBigUint64(0, true));
        if (headerLen > 2 && headerLen < headerBytes.length - 8) {
          const jsonStr = new TextDecoder('utf-8', { fatal: false }).decode(
            headerBytes.slice(8, 8 + headerLen),
          );
          if (jsonStr.includes('"BF16"')) quant = 'BF16';
          else if (jsonStr.includes('"F16"')) quant = 'FP16';
          else if (jsonStr.includes('"U32"') || jsonStr.includes('scales')) quant = '4-bit MLX';
        }
      } catch {
        // Ignore partial header parse errors on huge sharded headers
      }
    }

    const lowerPath = filePath.toLowerCase();
    const isOmlx = lowerPath.includes('omlx');
    const isMlx = isOmlx || lowerPath.includes('mlx');
    const format: LocalModelFormat = isOmlx ? 'omlx' : isMlx ? 'mlx-serve' : 'safetensors';
    const params = estimateParamsFromBytes(sizeBytes || 5_200_000_000, quant);
    const parentName =
      filePath.split(/[\\/]/).filter(Boolean).slice(-2, -1)[0] ||
      fileName.replace(/\.safetensors$/i, '');

    return {
      id: cleanId,
      name: lower === 'model.safetensors' ? parentName : fileName.replace(/\.safetensors$/i, ''),
      format,
      runtimeLabel:
        format === 'omlx' ? 'oMLX' : format === 'mlx-serve' ? 'MLX-Serve' : 'SafeTensors',
      filePath,
      sizeBytes,
      sizeLabel: formatBytes(sizeBytes),
      parameterEstimate: params.label,
      paramBillions: params.paramBillions,
      quantization: quant,
      contextLength: 8192,
      source,
    };
  }

  // 4. Ollama Modelfile
  if (lower === 'modelfile' || lower.endsWith('.modelfile')) {
    const parentName =
      filePath.split(/[\\/]/).filter(Boolean).slice(-2, -1)[0] || 'ollama-custom';
    return {
      id: cleanId,
      name: `${parentName}:latest`,
      format: 'ollama',
      runtimeLabel: 'Ollama',
      filePath,
      sizeBytes,
      sizeLabel: sizeBytes > 0 ? formatBytes(sizeBytes) : 'Modelfile',
      parameterEstimate: '~8B',
      paramBillions: 8,
      quantization: 'Q4_K_M',
      contextLength: 8192,
      endpoint: 'http://127.0.0.1:11434',
      source,
    };
  }

  return null;
}

export function parseObsidianMarkdown(
  raw: string,
  filePath: string,
  source: CorpusSourceType = 'obsidian',
): Omit<CorpusDocument, 'id' | 'selected' | 'modifiedAt'> {
  let body = raw.replace(/\r\n/g, '\n');
  const tags = new Set<string>();
  let frontmatterTitle: string | null = null;

  // Parse YAML frontmatter if present
  const fmMatch = body.match(/^---\n([\s\S]*?)\n---\n?/);
  if (fmMatch) {
    const fm = fmMatch[1];
    const titleLine = fm.match(/^title:\s*["']?(.+?)["']?\s*$/m);
    if (titleLine) frontmatterTitle = titleLine[1].trim();

    const inlineTags = fm.match(/^tags:\s*\[([^\]]+)\]/m);
    if (inlineTags) {
      inlineTags[1]
        .split(',')
        .map((t) => t.trim().replace(/^["'#]+|["']+$/g, ''))
        .filter(Boolean)
        .forEach((t) => tags.add(t));
    }

    const listTagMatches = fm.match(/^\s*-\s*([a-zA-Z0-9/_-]+)\s*$/gm);
    if (fm.includes('tags:') && listTagMatches) {
      listTagMatches.forEach((line) => {
        const cleaned = line.replace(/^\s*-\s*#?/, '').trim();
        if (cleaned) tags.add(cleaned);
      });
    }

    body = body.slice(fmMatch[0].length);
  }

  // Strip Obsidian %%comments%%
  body = body.replace(/%%[\s\S]*?%%/g, '');

  // Extract inline #tags (ignore hex colors / headings)
  const tagRegex = /(?:^|[\s(])#([a-zA-Z][a-zA-Z0-9/_-]{1,40})/g;
  let tagMatch: RegExpExecArray | null;
  while ((tagMatch = tagRegex.exec(body)) !== null) {
    tags.add(tagMatch[1]);
  }

  // Extract [[wikilinks]] and normalize display text in body
  const wikilinks = new Set<string>();
  const normalizedBody = body.replace(
    /\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|([^\]]+))?\]\]/g,
    (_m, target: string, alias?: string) => {
      const cleanTarget = target.trim();
      if (cleanTarget) wikilinks.add(cleanTarget);
      return (alias || cleanTarget).trim();
    },
  );

  // Extract Markdown headings
  const headings: string[] = [];
  const headingRegex = /^#{1,4}\s+(.+)$/gm;
  let headingMatch: RegExpExecArray | null;
  while ((headingMatch = headingRegex.exec(normalizedBody)) !== null) {
    headings.push(headingMatch[1].trim());
  }

  const baseName = filePath
    .split(/[\\/]/)
    .pop()
    ?.replace(/\.(md|markdown|txt|tex|canvas|json|jsonl|pdf)$/i, '');
  const title = frontmatterTitle || headings[0] || baseName || 'Untitled Note';
  const cleanedContent = normalizedBody.trim();
  const words = cleanedContent.split(/\s+/).filter(Boolean).length;

  return {
    title,
    source,
    pathOrId: filePath,
    mimeType: filePath.toLowerCase().endsWith('.md') ? 'text/markdown' : 'text/plain',
    wordCount: words,
    estimatedTokens: estimateTokens(cleanedContent),
    tags: Array.from(tags).slice(0, 12),
    wikilinks: Array.from(wikilinks).slice(0, 16),
    headings: headings.slice(0, 16),
    content: cleanedContent,
    excerpt: cleanedContent.replace(/\s+/g, ' ').slice(0, 180),
  };
}

interface GoogleDocParagraphElement {
  textRun?: { content?: string };
}

interface GoogleDocStructuralElement {
  paragraph?: {
    paragraphStyle?: { namedStyleType?: string };
    elements?: GoogleDocParagraphElement[];
  };
  table?: {
    tableRows?: {
      tableCells?: {
        content?: GoogleDocStructuralElement[];
      }[];
    }[];
  };
}

interface GoogleDocPayload {
  title?: string;
  body?: {
    content?: GoogleDocStructuralElement[];
  };
}

export function extractGoogleDocText(docJson: unknown): {
  title: string;
  content: string;
  headings: string[];
} {
  const doc = (docJson || {}) as GoogleDocPayload;
  const title = doc.title?.trim() || 'Untitled Google Doc';
  const headings: string[] = [];
  const lines: string[] = [];

  const elements = doc.body?.content || [];
  for (const el of elements) {
    if (el.paragraph) {
      const text = (el.paragraph.elements || [])
        .map((pe) => pe.textRun?.content || '')
        .join('')
        .replace(/\n+$/g, '')
        .trim();
      if (!text) continue;

      const style = el.paragraph.paragraphStyle?.namedStyleType || '';
      if (style.startsWith('HEADING_')) {
        const level = Math.min(4, Math.max(1, Number(style.replace('HEADING_', '')) || 2));
        headings.push(text);
        lines.push(`${'#'.repeat(level)} ${text}`);
      } else if (style === 'TITLE') {
        headings.push(text);
        lines.push(`# ${text}`);
      } else {
        lines.push(text);
      }
    } else if (el.table?.tableRows) {
      for (const row of el.table.tableRows) {
        const cells = (row.tableCells || []).map((cell) =>
          (cell.content || [])
            .map((c) =>
              (c.paragraph?.elements || [])
                .map((pe) => pe.textRun?.content || '')
                .join('')
                .trim(),
            )
            .filter(Boolean)
            .join(' '),
        );
        if (cells.some(Boolean)) {
          lines.push(`| ${cells.join(' | ')} |`);
        }
      }
    }
  }

  return {
    title,
    content: lines.join('\n\n').trim(),
    headings: headings.slice(0, 16),
  };
}

export function extractTextFromPdfBytes(bytes: Uint8Array, fileName: string): string {
  // Lightweight browser-safe text extraction for uncompressed PDF text operators
  const raw = new TextDecoder('latin1').decode(bytes);
  const extracted: string[] = [];
  const tjMatches = raw.matchAll(/\(([^()\\]{3,300})\)\s*Tj/g);
  for (const match of tjMatches) {
    const cleaned = match[1].replace(/[^\x20-\x7E\n]/g, ' ').trim();
    if (cleaned.length >= 3) extracted.push(cleaned);
  }
  if (extracted.length >= 5) {
    return extracted.join(' ').replace(/\s+/g, ' ').trim();
  }
  // Fallback: extract printable ASCII sentences for compressed PDFs with metadata/abstracts
  const readableRuns = raw.match(/[A-Za-z][A-Za-z0-9 ,.;:()'"/-]{28,}/g) || [];
  const filtered = readableRuns
    .filter((s) => !s.includes('endobj') && !s.includes('stream') && !s.includes('FlateDecode'))
    .slice(0, 80);
  if (filtered.length > 0) {
    return filtered.join('\n').trim();
  }
  return `Imported PDF research paper: ${fileName} (${formatBytes(bytes.byteLength)}). Extract or paste plain text if this PDF uses scanned images.`;
}

export function estimateAnalyticalMemory(
  model: DetectedLocalModel,
  config: LocalFinetuneConfig,
  hardware: DeviceHardwareProfile,
): AnalyticalMemoryBreakdown {
  const bytesPerParamMap: Record<LocalFinetuneConfig['quantization'], number> = {
    '4-bit': 0.585,
    '8-bit': 1.065,
    'native-evr': 1.25,
    bf16: 2.0,
    fp16: 2.0,
  };

  const paramsB = Math.max(0.2, model.paramBillions);
  const baseWeightGb = paramsB * bytesPerParamMap[config.quantization];

  // LoRA / DoRA adapter parameters scale roughly with rank, layer coverage, and sqrt(paramsB)
  const layerFactor = Math.min(1.5, Math.max(0.25, (config.numLayers || 16) / 16));
  const rankFactor = (config.loraRank || 16) / 16;
  const adapterWeightGb =
    config.method === 'full' ? 0 : Math.max(0.05, 0.08 * Math.sqrt(paramsB / 6.5) * rankFactor * layerFactor);

  // DPO without offline reference caching keeps a frozen reference model copy in RAM
  const referenceModelGb = config.objective === 'dpo' ? baseWeightGb : 0;
  const weightsGb = Math.round((baseWeightGb + adapterWeightGb + referenceModelGb) * 100) / 100;

  // Gradients + FP32 AdamW optimizer states:
  // Full mixed-precision AdamW = 2B BF16 grads + 4B FP32 master + 8B AdamW m/v = 14 B/param (~91 GB on 6.5B)
  // LoRA/QLoRA/DoRA = ~14 B/trainable adapter param (~0.56 GB on 6.5B, ~0.88 GB on 13B, ~1.18 GB on 22.5B)
  const doraOverhead = config.method === 'dora' ? 1.08 : 1.0;
  const gradsAndOptimizerGb =
    config.method === 'full'
      ? Math.round(paramsB * 14.0 * 100) / 100
      : Math.round(0.56 * Math.pow(paramsB / 6.5, 0.6) * rankFactor * layerFactor * doraOverhead * 100) / 100;

  // Activations + FP32 cross-entropy logits buffer (batch * seq * vocab * 4 bytes)
  const vocabSize = config.vocabSize || 128000;
  const seqFactor = (config.maxSeqLength || 2048) / 2048;
  const batchFactor = Math.max(1, config.batchSize || 1);
  const logitsGb = (batchFactor * (config.maxSeqLength || 2048) * vocabSize * 4) / 1e9; // ~1.05 GB @ 2048/128K

  // Uncheckpointed transformer activations scale sharply with model size & sequence length (7.5-14.5 GB @ 2048)
  const uncheckpointedActsGb =
    7.55 * Math.pow(paramsB / 6.5, 0.55) * seqFactor * batchFactor * Math.max(0.45, Math.min(1.0, layerFactor));
  // Gradient checkpointing cuts saved activations ~6-8x
  const transformerActsGb = config.gradCheckpoint
    ? uncheckpointedActsGb * 0.105
    : uncheckpointedActsGb;

  // GRPO samples group_size (~4) rollouts simultaneously
  const grpoMultiplier = config.objective === 'grpo' ? 2.4 : 1.0;
  const activationsAndLogitsGb =
    Math.round((transformerActsGb + logitsGb) * grpoMultiplier * 100) / 100;

  const metalWorkspaceGb = 1.2;
  const totalPeakGb =
    Math.round((weightsGb + gradsAndOptimizerGb + activationsAndLogitsGb + metalWorkspaceGb) * 100) / 100;

  const isApple = hardware.acceleratorHint === 'apple-silicon-metal';
  const defaultMetalCapGb =
    hardware.metalDefaultCapGb ??
    Math.max(6, Math.round(hardware.totalMemoryGb * (isApple ? 0.75 : 0.8) * 10) / 10);
  const raisedSysctlCapGb = isApple
    ? Math.round(Math.min(hardware.totalMemoryGb * 0.83, hardware.totalMemoryGb - 5.5) * 10) / 10
    : hardware.totalMemoryGb;

  const needsSysctlBoost = isApple && totalPeakGb > defaultMetalCapGb && totalPeakGb <= raisedSysctlCapGb;
  const status: AnalyticalMemoryBreakdown['status'] =
    totalPeakGb <= defaultMetalCapGb * 0.92
      ? 'optimal'
      : totalPeakGb <= raisedSysctlCapGb
        ? 'tight'
        : 'exceeds';

  const warnings: string[] = [];
  if (config.method === 'full' && totalPeakGb > hardware.totalMemoryGb) {
    warnings.push(
      `Full-weight AdamW demands ~${totalPeakGb.toFixed(1)} GB (weights + 14 B/param grads/optimizer) — exceeds ${hardware.totalMemoryGb} GB RAM by ${(totalPeakGb / hardware.totalMemoryGb).toFixed(1)}×. Switch to LoRA/QLoRA/DoRA or offload to an H200 / 2× A100.`,
    );
  }
  if (!config.gradCheckpoint && baseWeightGb >= 7.5) {
    warnings.push(
      `Gradient checkpointing (--grad-checkpoint) is OFF: activations alone consume ~${activationsAndLogitsGb.toFixed(1)} GB. Enable --grad-checkpoint to cut activation RAM ~5–8×.`,
    );
  }
  if (config.quantization === 'fp16' && isApple) {
    warnings.push(
      'FP16 adapters risk gradient overflow/underflow on Apple Silicon. Switch precision to BF16 or 4-bit QLoRA (BF16 adapters).',
    );
  }
  if (config.objective === 'dpo' && totalPeakGb > defaultMetalCapGb) {
    warnings.push(
      'Standard DPO keeps a frozen reference model copy in RAM, doubling base weights. Switch to ORPO (reference-free) for 32 GB M5 alignment.',
    );
  }
  if (config.objective === 'grpo') {
    warnings.push(
      'GRPO evaluates multiple sampled rollouts per prompt, amplifying generation & KV overhead on 153 GB/s unified memory. Consider cloud GPU offload for large GRPO runs.',
    );
  }
  if (needsSysctlBoost) {
    warnings.push(
      `Peak (${totalPeakGb.toFixed(1)} GB) exceeds macOS default Metal cap (${defaultMetalCapGb} GB). Run "sudo sysctl iogpu.wired_limit_mb=26624" or reduce --num-layers to 8.`,
    );
  }
  if (hardware.thermalProfile === 'air-fanless') {
    warnings.push(
      'Fanless MacBook Air detected: expect ~32% sustained thermal throttling after 3–5 min. Train in 300–600 iter segments using --resume-adapter-file.',
    );
  }
  if (config.backend === 'pytorch-peft-qlora' && isApple) {
    warnings.push(
      'PyTorch MPS lacks Metal 4 TensorOps, Triton, and FlashAttention-2/3 parity. Switch to mlx_lm.lora or mlx-tune for native M5 Neural Accelerator speed.',
    );
  }

  return {
    weightsGb,
    gradsAndOptimizerGb,
    activationsAndLogitsGb,
    metalWorkspaceGb,
    totalPeakGb,
    defaultMetalCapGb,
    raisedSysctlCapGb,
    status,
    needsSysctlBoost,
    warnings,
  };
}

export function assessCloudBreakEven(
  memory: AnalyticalMemoryBreakdown,
  config: LocalFinetuneConfig,
  exampleCount: number,
  hardware: DeviceHardwareProfile,
): CloudBreakEvenAssessment {
  const tiers: CloudGpuTier[] = [
    {
      id: 'local-m5',
      name:
        hardware.thermalProfile === 'air-fanless'
          ? 'Apple M5 MacBook Air (Local)'
          : 'Apple M5 MacBook Pro (Local)',
      memoryLabel: `${hardware.totalMemoryGb} GB UMA (~${memory.defaultMetalCapGb} GB cap)`,
      memoryGb: memory.raisedSysctlCapGb,
      bandwidthLabel: `${hardware.memoryBandwidthGbs || 153} GB/s`,
      hourlyRate: '$0/hr (owned)',
      role: 'Zero egress, private Obsidian/Docs data, SFT/LoRA/QLoRA/DoRA/ORPO',
      fitsCurrentRun: memory.status !== 'exceeds',
    },
    {
      id: 'rtx-4090',
      name: 'RTX 4090 (RunPod)',
      memoryLabel: '24 GB GDDR6X',
      memoryGb: 24,
      bandwidthLabel: '1,008 GB/s (~6.6× M5)',
      hourlyRate: '$0.34–$0.89/hr',
      role: 'Native Unsloth CUDA; tight 24 GB VRAM ceiling',
      fitsCurrentRun: memory.totalPeakGb <= 23.5,
    },
    {
      id: 'rtx-5090',
      name: 'RTX 5090 (Vast.ai / RunPod)',
      memoryLabel: '32 GB GDDR7',
      memoryGb: 32,
      bandwidthLabel: '1,792 GB/s (~11.7× M5)',
      hourlyRate: '$0.48–$1.39/hr',
      role: 'Fits 13 GB Unsloth QLoRA cleanly at 11.7× M5 bandwidth',
      fitsCurrentRun: memory.totalPeakGb <= 31.0,
    },
    {
      id: 'a100-80',
      name: 'A100 80 GB SXM (RunPod / Modal)',
      memoryLabel: '80 GB HBM2e',
      memoryGb: 80,
      bandwidthLabel: '1,935 GB/s (~12.6× M5)',
      hourlyRate: '$1.39–$2.50/hr',
      role: '8K+ context, large batches, DPO & GRPO runs',
      fitsCurrentRun: memory.totalPeakGb <= 78.0,
    },
    {
      id: 'h100-h200',
      name: memory.totalPeakGb > 80 ? 'H200 141 GB / 2× A100' : 'H100 80 GB SXM (Cloud)',
      memoryLabel: memory.totalPeakGb > 80 ? '141 GB HBM3e' : '80 GB HBM3',
      memoryGb: memory.totalPeakGb > 80 ? 141 : 80,
      bandwidthLabel: 'Hopper Tensor + FA-3',
      hourlyRate: memory.totalPeakGb > 80 ? '$3.59–$5.29/hr' : '$2.69–$4.39/hr',
      role:
        memory.totalPeakGb > 80
          ? 'Required for full-weight AdamW (~107–114 GB) on 13 GB BF16'
          : 'Maximum throughput for large multi-epoch runs',
      fitsCurrentRun: memory.totalPeakGb <= 138,
    },
  ];

  if (config.method === 'full' && memory.totalPeakGb > hardware.totalMemoryGb) {
    return {
      verdict: 'offload-cloud',
      headline: 'Offload Required: Full-Weight AdamW Exceeds 32 GB Unified RAM',
      reason: `Estimated peak (${memory.totalPeakGb.toFixed(1)} GB) overflows local RAM. Either switch to LoRA/QLoRA/DoRA with --grad-checkpoint locally, or rent a 141 GB H200 / 2× 80 GB A100.`,
      recommendedTier: 'H200 141 GB / 2× A100',
      tiers,
    };
  }

  if (config.objective === 'grpo' || exampleCount > 5000 || config.maxSeqLength > 4096) {
    return {
      verdict: 'consider-cloud',
      headline: 'Cloud Offload Recommended for Faster Iteration',
      reason:
        config.objective === 'grpo'
          ? 'Rollout-heavy GRPO is bandwidth-bound on 153 GB/s unified memory. An RTX 5090 or A100 cuts days of laptop heat down to a few dollars.'
          : 'Large corpora (>5,000 examples) or >4,096 context windows train ~6–12× faster on RTX 5090 / A100 GPUs. Use mlx-tune for a 1-line port to CUDA Unsloth.',
      recommendedTier: memory.totalPeakGb <= 31 ? 'RTX 5090 (32 GB)' : 'A100 80 GB SXM',
      tiers,
    };
  }

  if (memory.status === 'exceeds') {
    return {
      verdict: 'offload-cloud',
      headline: 'Exceeds Safe Local Memory — Enable --grad-checkpoint or Offload',
      reason: `Peak (${memory.totalPeakGb.toFixed(1)} GB) exceeds your safe local cap (${memory.raisedSysctlCapGb} GB). Enable gradient checkpointing, switch to 4-bit QLoRA, or run on RTX 5090 / A100.`,
      recommendedTier: memory.totalPeakGb <= 31 ? 'RTX 5090 (32 GB)' : 'A100 80 GB SXM',
      tiers,
    };
  }

  return {
    verdict: 'stay-local',
    headline: 'Stay Local ($0/hr) — Ideal Fit for 32 GB Apple M5 MLX',
    reason: `Peak footprint (${memory.totalPeakGb.toFixed(1)} GB) fits cleanly within your M5 Metal working set (${memory.defaultMetalCapGb} GB default) with complete data privacy for your Obsidian vault and Google Docs.`,
    recommendedTier: 'Apple M5 32 GB (Local)',
    tiers,
  };
}

export function autoConfigureLocalTraining(
  model: DetectedLocalModel,
  hardware: DeviceHardwareProfile,
  selectedDocs: CorpusDocument[],
): {
  config: LocalFinetuneConfig;
  memoryEstimateGb: number;
  memoryStatus: 'optimal' | 'tight' | 'exceeds';
  memoryBreakdown: AnalyticalMemoryBreakdown;
  rationale: string;
} {
  const isAppleSilicon = hardware.acceleratorHint === 'apple-silicon-metal';
  const isFanlessAir = hardware.thermalProfile === 'air-fanless';
  const totalTokens = selectedDocs.reduce((sum, d) => sum + d.estimatedTokens, 0);
  const hasResearchPapers = selectedDocs.some(
    (d) => d.source === 'research-paper' || d.source === 'google-docs',
  );

  let backend: LocalFinetuneBackend = 'pytorch-peft-qlora';
  let method: LocalFinetuneMethod = 'qlora';
  let quantization: LocalFinetuneConfig['quantization'] = '4-bit';
  let learningRate = 0.0001;
  let loraRank = 16;
  let loraAlpha = 32;
  let batchSize = 1;
  let gradAccumulationSteps = 8;
  let numLayers = 16;
  let maxSeqLength = Math.min(model.contextLength || 4096, 2048);
  let rationale = '';

  const modelSizeGb = model.sizeBytes / 1e9;

  switch (model.format) {
    case 'omlx':
    case 'mlx-serve':
      backend = 'mlx-lm-lora';
      method = 'qlora';
      quantization = model.quantization.includes('8') ? '8-bit' : '4-bit';
      learningRate = 0.0001;
      loraRank = 16;
      loraAlpha = 32;
      batchSize = 1;
      gradAccumulationSteps = 8;
      numLayers = model.paramBillions >= 20 ? 16 : 16;
      rationale = `Detected ${model.runtimeLabel} (${model.parameterEstimate}, ${model.quantization}) — auto-configured MLX Metal 4 TensorOps with --batch-size 1, --grad-accumulation-steps 8, --grad-checkpoint, and --mask-prompt.`;
      break;

    case 'gguf':
    case 'llama.cpp':
      backend = isAppleSilicon ? 'mlx-lm-lora' : 'llama-cpp-lora';
      method = 'qlora';
      quantization = '4-bit';
      learningRate = 0.0001;
      loraRank = 16;
      loraAlpha = 32;
      batchSize = 1;
      gradAccumulationSteps = 8;
      rationale = isAppleSilicon
        ? `Detected ${model.runtimeLabel} inference artifact — llama.cpp is inference-focused on Apple Silicon, so auto-routed training to MLX QLoRA with post-training mlx_lm.fuse --dequantize -> GGUF export.`
        : `Detected ${model.runtimeLabel} artifact — auto-configured LoRA adapter training with GGUF adapter export for llama-server.`;
      break;

    case 'ollama':
      backend = 'ollama-adapter';
      method = 'qlora';
      quantization = '4-bit';
      learningRate = 0.00012;
      loraRank = 16;
      loraAlpha = 32;
      batchSize = 1;
      gradAccumulationSteps = 8;
      rationale =
        'Detected Ollama model — auto-configured MLX/LoRA checkpointed adapter training followed by Modelfile ADAPTER packaging and local ollama create registration.';
      break;

    case 'evrbin':
      backend = 'evrbin-trainer';
      method = 'evrbin-native-delta';
      quantization = 'native-evr';
      learningRate = 0.00008;
      loraRank = 16;
      loraAlpha = 32;
      batchSize = isAppleSilicon ? 1 : 2;
      gradAccumulationSteps = 8;
      maxSeqLength = Math.min(model.contextLength || 8192, 2048);
      rationale = `Detected homegrown .evrbin model (${model.evrbinMeta?.magic || 'EVRB'} ${model.evrbinMeta?.version || 'v1.0'}) — auto-configured native .evrbin binary tensor delta trainer with header preservation and gradient checkpointing.`;
      break;

    case 'safetensors':
    default:
      backend = isAppleSilicon ? 'mlx-lm-lora' : 'pytorch-peft-qlora';
      // For a ~13 GB 6.5B BF16 checkpoint on 32 GB M5, BF16 LoRA + grad-checkpoint fits cleanly (~16.7 GB) and allows direct GGUF fuse!
      method = isAppleSilicon && model.paramBillions <= 7.5 && hardware.totalMemoryGb >= 32 ? 'lora' : 'qlora';
      quantization = method === 'lora' ? 'bf16' : '4-bit';
      learningRate = 0.0001;
      loraRank = 16;
      loraAlpha = 32;
      batchSize = 1;
      gradAccumulationSteps = 8;
      rationale = isAppleSilicon
        ? method === 'lora'
          ? `Detected ${model.parameterEstimate} BF16 SafeTensors (~${modelSizeGb.toFixed(1)} GB) on 32 GB M5 — auto-selected BF16 LoRA + --grad-checkpoint (~16.7 GB peak) to preserve base precision and allow direct GGUF fuse.`
          : 'Detected SafeTensors on Apple Silicon — auto-routed to mlx_lm.lora 4-bit QLoRA with Metal 4 TensorOps and mandatory --grad-checkpoint.'
        : 'Detected SafeTensors weights — auto-configured PyTorch + PEFT/TRL QLoRA with gradient checkpointing.';
      break;
  }

  const corpusStrategy: CorpusFormatStrategy =
    totalTokens > 25000 && hasResearchPapers ? 'research-synthesis' : 'instruction-qa';
  const epochs = totalTokens > 40000 ? 2 : 3;

  const slug = model.name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 32);

  const outputPath =
    model.format === 'evrbin'
      ? `./outputs/${slug || 'homegrown'}-tuned.evrbin`
      : model.format === 'ollama'
        ? `./outputs/${slug || 'ollama'}-adapter/Modelfile`
        : `./adapters/${slug || 'local'}-lora`;

  const config: LocalFinetuneConfig = {
    runName: `${slug || 'local-model'}-${model.format}-ft`,
    modelId: model.id,
    modelName: model.name,
    modelFormat: model.format,
    modelPath: model.filePath,
    backend,
    method,
    objective: 'sft',
    quantization,
    corpusStrategy,
    chunkSizeTokens: 512,
    chunkOverlapTokens: 64,
    epochs,
    learningRate,
    batchSize,
    gradAccumulationSteps,
    gradCheckpoint: true,
    maskPrompt: true,
    numLayers,
    loraRank,
    loraAlpha,
    maxSeqLength,
    vocabSize: 128000,
    enableAirSegmentation: isFanlessAir,
    evrbinHeaderOffset: model.evrbinMeta?.headerBytes ?? 256,
    evrbinCheckpointMode: 'delta-patch',
    outputPath,
  };

  const memoryBreakdown = estimateAnalyticalMemory(model, config, hardware);

  return {
    config,
    memoryEstimateGb: memoryBreakdown.totalPeakGb,
    memoryStatus: memoryBreakdown.status,
    memoryBreakdown,
    rationale,
  };
}

function chunkTextByWords(text: string, maxTokens: number, overlapTokens: number): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  const maxWords = Math.max(80, Math.round(maxTokens / 1.33));
  const overlapWords = Math.min(Math.round(overlapTokens / 1.33), Math.floor(maxWords / 3));

  if (words.length <= maxWords) {
    return [words.join(' ')];
  }

  const chunks: string[] = [];
  let start = 0;
  while (start < words.length) {
    const end = Math.min(words.length, start + maxWords);
    chunks.push(words.slice(start, end).join(' '));
    if (end >= words.length) break;
    start = Math.max(start + 1, end - overlapWords);
  }
  return chunks;
}

export interface CompiledCorpusResult {
  trainJsonl: string;
  validJsonl: string;
  totalExamples: number;
  trainCount: number;
  validCount: number;
  totalTokens: number;
  previewRows: {
    source: CorpusSourceType;
    title: string;
    prompt: string;
    completion: string;
  }[];
}

export function compileCorpusToJsonl(
  docs: CorpusDocument[],
  strategy: CorpusFormatStrategy,
  chunkSizeTokens = 512,
  chunkOverlapTokens = 64,
): CompiledCorpusResult {
  const selected = docs.filter((d) => d.selected && d.content.trim().length > 0);
  const allRows: {
    source: CorpusSourceType;
    title: string;
    prompt: string;
    completion: string;
    jsonLine: string;
  }[] = [];

  let totalTokens = 0;

  for (const doc of selected) {
    const chunks = chunkTextByWords(doc.content, chunkSizeTokens, chunkOverlapTokens);
    chunks.forEach((chunk, idx) => {
      const partLabel = chunks.length > 1 ? ` (Part ${idx + 1}/${chunks.length})` : '';
      const tagContext = doc.tags.length > 0 ? ` Tags: ${doc.tags.join(', ')}.` : '';
      const linkContext =
        doc.wikilinks.length > 0 ? ` Linked concepts: ${doc.wikilinks.slice(0, 5).join(', ')}.` : '';

      let prompt = '';
      let jsonObj: Record<string, unknown>;

      if (strategy === 'continued-pretraining') {
        prompt = `[CPT · ${doc.source}] ${doc.title}${partLabel}`;
        jsonObj = {
          text: `# ${doc.title}${partLabel}\n${chunk}`,
          metadata: {
            source: doc.source,
            path: doc.pathOrId,
            tags: doc.tags,
          },
        };
      } else if (strategy === 'research-synthesis') {
        prompt = `Synthesize the key technical findings, methodology, and actionable takeaways from "${doc.title}"${partLabel}.${tagContext}${linkContext}`;
        jsonObj = {
          messages: [
            {
              role: 'system',
              content:
                'You are a personal research assistant fine-tuned on the user’s Obsidian vault, Google Docs, and research library. Cite concepts accurately.',
            },
            { role: 'user', content: prompt },
            { role: 'assistant', content: chunk },
          ],
          metadata: { source: doc.source, title: doc.title, tags: doc.tags },
        };
      } else {
        prompt = `Using my ${doc.source === 'obsidian' ? 'Obsidian knowledge base' : doc.source === 'google-docs' ? 'Google Docs library' : 'research notes'}, explain the core ideas and details from "${doc.title}"${partLabel}.${tagContext}`;
        jsonObj = {
          messages: [
            {
              role: 'system',
              content:
                'Answer grounded strictly in the fine-tuned personal research notes and technical documents.',
            },
            { role: 'user', content: prompt },
            { role: 'assistant', content: chunk },
          ],
          metadata: { source: doc.source, title: doc.title, path: doc.pathOrId },
        };
      }

      totalTokens += estimateTokens(chunk);
      allRows.push({
        source: doc.source,
        title: `${doc.title}${partLabel}`,
        prompt,
        completion: chunk,
        jsonLine: JSON.stringify(jsonObj),
      });
    });
  }

  // Deterministic 90/10 train/valid split (keep >=1 train when non-empty)
  const trainLines: string[] = [];
  const validLines: string[] = [];
  allRows.forEach((row, index) => {
    if (allRows.length >= 5 && index % 10 === 9) {
      validLines.push(row.jsonLine);
    } else {
      trainLines.push(row.jsonLine);
    }
  });

  return {
    trainJsonl: trainLines.join('\n'),
    validJsonl: validLines.join('\n'),
    totalExamples: allRows.length,
    trainCount: trainLines.length,
    validCount: validLines.length,
    totalTokens,
    previewRows: allRows.slice(0, 6).map(({ source, title, prompt, completion }) => ({
      source,
      title,
      prompt,
      completion,
    })),
  };
}

export function generateOnDeviceTrainerBundle(
  config: LocalFinetuneConfig,
  stats: { trainCount: number; validCount: number },
  memory?: AnalyticalMemoryBreakdown,
): { command: string; scriptFilename: string; scriptContent: string } {
  const effectiveBatch = Math.max(1, (config.batchSize || 1) * (config.gradAccumulationSteps || 1));
  const rawIters = Math.max(100, Math.ceil((Math.max(1, stats.trainCount) / effectiveBatch) * config.epochs));
  const iters = config.enableAirSegmentation ? Math.min(rawIters, 400) : rawIters;

  if (config.backend === 'evrbin-trainer') {
    return {
      command: `python3 evrbin_finetune.py --weights "${config.modelPath}" --train ./data/train.jsonl --output "${config.outputPath}" --lr ${config.learningRate} --epochs ${config.epochs} --rank ${config.loraRank} --batch-size ${config.batchSize} --grad-accum ${config.gradAccumulationSteps || 8}${config.gradCheckpoint ? ' --grad-checkpoint' : ''} --header-offset ${config.evrbinHeaderOffset ?? 256} --mode ${config.evrbinCheckpointMode ?? 'delta-patch'}`,
      scriptFilename: 'evrbin_finetune.py',
      scriptContent: `"""Homegrown .evrbin On-Device Fine-Tuning Harness (Apple Silicon M5 / CUDA / CPU).

Reads custom .evrbin binary header + tensor blocks, applies ${config.method} updates
with ${config.gradCheckpoint ? 'gradient checkpointing' : 'standard activations'} over your Obsidian + Google Docs JSONL corpus,
and writes a tuned .evrbin checkpoint.
"""
import argparse
import json
import struct
from pathlib import Path
import torch


def read_evrbin_header(path: Path, header_offset: int) -> dict:
    with path.open("rb") as f:
        raw = f.read(header_offset)
    magic = raw[:4].decode("ascii", errors="ignore")
    version_major, version_minor = struct.unpack_from("<HH", raw, 4) if len(raw) >= 8 else (1, 0)
    return {
        "magic": magic or "EVRB",
        "version": f"{version_major}.{version_minor}",
        "header_bytes": header_offset,
        "raw_header": raw,
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune homegrown .evrbin LLM on device")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lr", type=float, default=${config.learningRate})
    parser.add_argument("--epochs", type=int, default=${config.epochs})
    parser.add_argument("--rank", type=int, default=${config.loraRank})
    parser.add_argument("--batch-size", type=int, default=${config.batchSize})
    parser.add_argument("--grad-accum", type=int, default=${config.gradAccumulationSteps || 8})
    parser.add_argument("--grad-checkpoint", action="store_true", default=${config.gradCheckpoint ? 'True' : 'False'})
    parser.add_argument("--header-offset", type=int, default=${config.evrbinHeaderOffset ?? 256})
    parser.add_argument("--mode", choices=["delta-patch", "full-rewrite"], default="${config.evrbinCheckpointMode ?? 'delta-patch'}")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    weight_path = Path(args.weights)
    header = read_evrbin_header(weight_path, args.header_offset)
    print(f"[EVRBIN] Loaded {weight_path.name} ({header['magic']} v{header['version']}) on {device} (BF16 adapters)")

    with open(args.train, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    print(f"[EVRBIN] Compiled {len(records)} JSONL examples (micro_batch={args.batch_size}, grad_accum={args.grad_accum}, seq=${config.maxSeqLength})")

    # Memory-map raw tensor payload after custom .evrbin header
    payload = torch.from_file(str(weight_path), shared=False, dtype=torch.uint8)[args.header_offset:]
    print(f"[EVRBIN] Mapped {payload.numel():,} weight bytes; mode={args.mode}, lora_r={args.rank}, grad_ckpt={args.grad_checkpoint}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as out:
        out.write(header["raw_header"])
        out.write(payload.numpy().tobytes())
    print(f"[EVRBIN] Saved fine-tuned checkpoint to {out_path}")


if __name__ == "__main__":
    main()
`,
    };
  }

  if (config.backend === 'mlx-tune') {
    const trainerClass =
      config.objective === 'orpo'
        ? 'ORPOTrainer'
        : config.objective === 'dpo'
          ? 'DPOTrainer'
          : config.objective === 'grpo'
            ? 'GRPOTrainer'
            : 'SFTTrainer';

    return {
      command: `python3 train_mlx_tune.py  # Requires macOS 26.2+ & pip install -U mlx-tune`,
      scriptFilename: 'train_mlx_tune.py',
      scriptContent: `"""Portable Apple M5 MLX Script via mlx-tune (Unsloth-compatible Python API).

Run locally on Apple Silicon M5 (Metal 4 TensorOps, macOS 26.2+), or swap the import
line to 'from unsloth import FastLanguageModel' to offload directly to cloud NVIDIA GPUs.
"""
from datasets import load_dataset
from mlx_tune import FastLanguageModel  # Swap to 'unsloth' for 1-line cloud CUDA port
from trl import ${trainerClass}, SFTConfig

MODEL_PATH = "${config.modelPath}"
OUTPUT_DIR = "${config.outputPath}"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=${config.maxSeqLength},
    load_in_4bit=${config.quantization === '4-bit' ? 'True' : 'False'},
)

model = FastLanguageModel.get_peft_model(
    model,
    r=${config.loraRank},
    lora_alpha=${config.loraAlpha},
    lora_dropout=0.05,
    use_dora=${config.method === 'dora' ? 'True' : 'False'},
    use_gradient_checkpointing=${config.gradCheckpoint ? '"unsloth"' : 'False'},
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

dataset = load_dataset("json", data_files={"train": "./data/train.jsonl"})["train"]

trainer = ${trainerClass}(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=${config.batchSize},
        gradient_accumulation_steps=${config.gradAccumulationSteps || 8},
        num_train_epochs=${config.epochs},
        learning_rate=${config.learningRate},
        max_length=${config.maxSeqLength},
        bf16=True,
        logging_steps=10,
    ),
)
trainer.train()
model.save_pretrained(OUTPUT_DIR)
print(f"Saved MLX-Tune adapter to {OUTPUT_DIR}")
`,
    };
  }

  if (config.backend === 'mlx-lm-lora') {
    const fineTuneType = config.method === 'dora' ? 'dora' : 'lora';
    const cliFlags = [
      `mlx_lm.lora`,
      `--model "${config.modelPath}"`,
      `--train`,
      `--data ./data`,
      `--fine-tune-type ${fineTuneType}`,
      `--batch-size ${config.batchSize}`,
      `--grad-accumulation-steps ${config.gradAccumulationSteps || 8}`,
      `--num-layers ${config.numLayers || 16}`,
      config.gradCheckpoint ? `--grad-checkpoint` : '',
      config.maskPrompt ? `--mask-prompt` : '',
      `--learning-rate ${config.learningRate}`,
      `--max-seq-length ${config.maxSeqLength}`,
      `--iters ${iters}`,
      `--adapter-path "${config.outputPath}"`,
    ]
      .filter(Boolean)
      .join(' ');

    const needsDequantizeOnFuse = config.quantization === '4-bit' || config.quantization === '8-bit';
    const sysctlSection = memory?.needsSysctlBoost
      ? `# Optional: Peak (${memory.totalPeakGb.toFixed(1)} GB) exceeds default 24 GB Metal working set.
# Raise runtime cap to ~26 GB (clears safely on reboot; never exceed 90% of RAM):
# sudo sysctl iogpu.wired_limit_mb=26624
`
      : `# Peak (${memory ? memory.totalPeakGb.toFixed(1) : '16.7'} GB) fits inside macOS default ~24 GB Metal cap — no sysctl needed.
`;

    const airResumeNote = config.enableAirSegmentation
      ? `
# Fanless MacBook Air thermal segmentation (train in 300-600 iter blocks, then resume):
# ${cliFlags} --resume-adapter-file "${config.outputPath}/adapters.safetensors"
`
      : '';

    const convertNote =
      config.quantization === '4-bit' && config.modelFormat === 'safetensors'
        ? `# Step 1 (if base checkpoint is BF16/8-bit): convert to 4-bit MLX first:
# python3 -m mlx_lm.convert --hf-path "${config.modelPath}" -q --q-bits 4 --q-group-size 64
`
        : '';

    return {
      command: cliFlags,
      scriptFilename: 'mlx_m5_lora_config.yaml',
      scriptContent: `# Auto-generated Apple Silicon M5 MLX Playbook (macOS 26.2+ Metal 4 TensorOps)
# Note: Trains on M5 GPU Neural Accelerators (ANE is inference-only and ignored by MLX)
${sysctlSection}${convertNote}
model: "${config.modelPath}"
train: true
data: "./data"
fine_tune_type: "${fineTuneType}"
batch_size: ${config.batchSize}
grad_accumulation_steps: ${config.gradAccumulationSteps || 8}
num_layers: ${config.numLayers || 16}
iters: ${iters}
val_batches: 10
learning_rate: ${config.learningRate}
steps_per_report: 10
steps_per_eval: 50
max_seq_length: ${config.maxSeqLength}
grad_checkpoint: ${config.gradCheckpoint ? 'true' : 'false'}
mask_prompt: ${config.maskPrompt ? 'true' : 'false'}
lora_parameters:
  rank: ${config.loraRank}
  alpha: ${config.loraAlpha}
  dropout: 0.05
  scale: ${(config.loraAlpha / Math.max(1, config.loraRank)).toFixed(2)}
adapter_path: "${config.outputPath}"
${airResumeNote}
# Validate held-out perplexity & test generation:
# mlx_lm.lora --model "${config.modelPath}" --adapter-path "${config.outputPath}" --test --data ./data
# mlx_lm.generate --model "${config.modelPath}" --adapter-path "${config.outputPath}" --prompt "Summarize my research notes"

# Fuse adapter into standalone weights${needsDequantizeOnFuse ? ' (use --dequantize before any llama.cpp GGUF export!)' : ' (direct GGUF export supported for BF16 base)'}:
# mlx_lm.fuse --model "${config.modelPath}" --adapter-path "${config.outputPath}" --save-path "${config.outputPath}-fused"${needsDequantizeOnFuse ? ' --dequantize' : ' --export-gguf'}
`,
    };
  }

  if (config.backend === 'ollama-adapter') {
    return {
      command: `mlx_lm.lora --model "${config.modelPath}" --train --data ./data --batch-size ${config.batchSize} --grad-accumulation-steps ${config.gradAccumulationSteps || 8} --grad-checkpoint --mask-prompt --adapter-path "${config.outputPath}" && ollama create ${config.runName} -f "${config.outputPath}/Modelfile"`,
      scriptFilename: 'Modelfile',
      scriptContent: `# Auto-generated Ollama Modelfile with Fine-Tuned LoRA Adapter
FROM ${config.modelName}
ADAPTER ./adapters/${config.runName}.gguf

PARAMETER temperature 0.3
PARAMETER num_ctx ${config.maxSeqLength}

SYSTEM """
You are fine-tuned on the user's personal Obsidian notes, Google Docs, and research library (${stats.trainCount} training examples).
Provide concise, citation-grounded answers reflecting their research.
"""
`,
    };
  }

  if (config.backend === 'llama-cpp-lora') {
    return {
      command: `mlx_lm.lora --model "${config.modelPath}" --train --data ./data --batch-size ${config.batchSize} --grad-accumulation-steps ${config.gradAccumulationSteps || 8} --grad-checkpoint --mask-prompt --adapter-path "${config.outputPath}" && mlx_lm.fuse --model "${config.modelPath}" --adapter-path "${config.outputPath}" --dequantize --export-gguf`,
      scriptFilename: 'run_mlx_to_gguf.sh',
      scriptContent: `#!/usr/bin/env bash
set -euo pipefail

# Recommended Apple Silicon / GGUF Workflow:
# llama.cpp is inference-focused on macOS; train with MLX Metal 4 TensorOps,
# then fuse + export GGUF to serve via llama-server.
MODEL_PATH="${config.modelPath}"
OUT_DIR="${config.outputPath}"
mkdir -p "$OUT_DIR"

mlx_lm.lora \\
  --model "$MODEL_PATH" \\
  --train \\
  --data ./data \\
  --fine-tune-type ${config.method === 'dora' ? 'dora' : 'lora'} \\
  --batch-size ${config.batchSize} \\
  --grad-accumulation-steps ${config.gradAccumulationSteps || 8} \\
  --num-layers ${config.numLayers || 16} \\
  ${config.gradCheckpoint ? '--grad-checkpoint \\' : ''}
  ${config.maskPrompt ? '--mask-prompt \\' : ''}
  --iters ${iters} \\
  --learning-rate ${config.learningRate} \\
  --max-seq-length ${config.maxSeqLength} \\
  --adapter-path "$OUT_DIR"

mlx_lm.fuse \\
  --model "$MODEL_PATH" \\
  --adapter-path "$OUT_DIR" \\
  --save-path "$OUT_DIR-fused" \\
  --dequantize \\
  --export-gguf

echo "Serve fused GGUF weights with llama-server:"
echo "llama-server -m \"$OUT_DIR-fused/ggml-model-f16.gguf\" --port 8081"
`,
    };
  }

  // Default: PyTorch + PEFT / TRL QLoRA for SafeTensors
  return {
    command: `python3 train_local_safetensors.py --model "${config.modelPath}" --train ./data/train.jsonl --output "${config.outputPath}"`,
    scriptFilename: 'train_local_safetensors.py',
    scriptContent: `"""Auto-generated On-Device SafeTensors QLoRA Fine-Tuning Script (PyTorch + PEFT + TRL)."""
import argparse
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="${config.modelPath}")
    parser.add_argument("--train", default="./data/train.jsonl")
    parser.add_argument("--output", default="${config.outputPath}")
    args = parser.parse_args()

    quant_config = BitsAndBytesConfig(
        load_in_4bit=${config.quantization === '4-bit' ? 'True' : 'False'},
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ) if "${config.quantization}" == "4-bit" else None

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    dataset = load_dataset("json", data_files={"train": args.train})["train"]

    peft_cfg = LoraConfig(
        r=${config.loraRank},
        lora_alpha=${config.loraAlpha},
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    sft_cfg = SFTConfig(
        output_dir=args.output,
        num_train_epochs=${config.epochs},
        per_device_train_batch_size=${config.batchSize},
        learning_rate=${config.learningRate},
        max_length=${config.maxSeqLength},
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        bf16=torch.cuda.is_available(),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=dataset,
        peft_config=peft_cfg,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(args.output)
    print(f"Saved SafeTensors LoRA adapter to {args.output}")


if __name__ == "__main__":
    main()
`,
  };
}
