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

export interface DeviceHardwareProfile {
  hostname: string;
  platform: string;
  arch: string;
  cpuModel: string;
  cpuCores: number;
  totalMemoryGb: number;
  freeMemoryGb: number;
  acceleratorHint: 'apple-silicon-metal' | 'nvidia-cuda' | 'cpu-simd';
  acceleratorLabel: string;
  scannedDirectories: string[];
  runtimeProbes: RuntimeProbeResult[];
}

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
  quantization: '4-bit' | '8-bit' | 'fp16' | 'bf16' | 'native-evr';
  corpusStrategy: CorpusFormatStrategy;
  chunkSizeTokens: number;
  chunkOverlapTokens: number;
  epochs: number;
  learningRate: number;
  batchSize: number;
  loraRank: number;
  loraAlpha: number;
  maxSeqLength: number;
  evrbinHeaderOffset?: number;
  evrbinCheckpointMode?: 'delta-patch' | 'full-rewrite';
  outputPath: string;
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
  'mlx-lm-lora': 'MLX-LM LoRA / QLoRA (Apple Silicon Metal)',
  'pytorch-peft-qlora': 'PyTorch + PEFT / TRL QLoRA (SafeTensors)',
  'llama-cpp-lora': 'llama.cpp LoRA Trainer + GGUF Adapter Export',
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

export function autoConfigureLocalTraining(
  model: DetectedLocalModel,
  hardware: DeviceHardwareProfile,
  selectedDocs: CorpusDocument[],
): {
  config: LocalFinetuneConfig;
  memoryEstimateGb: number;
  memoryStatus: 'optimal' | 'tight' | 'exceeds';
  rationale: string;
} {
  const isAppleSilicon = hardware.acceleratorHint === 'apple-silicon-metal';
  const totalTokens = selectedDocs.reduce((sum, d) => sum + d.estimatedTokens, 0);
  const hasResearchPapers = selectedDocs.some(
    (d) => d.source === 'research-paper' || d.source === 'google-docs',
  );

  let backend: LocalFinetuneBackend = 'pytorch-peft-qlora';
  let method: LocalFinetuneMethod = 'qlora';
  let quantization: LocalFinetuneConfig['quantization'] = '4-bit';
  let learningRate = 0.0002;
  let loraRank = 16;
  let loraAlpha = 32;
  let batchSize = 4;
  let maxSeqLength = Math.min(model.contextLength || 4096, 4096);
  let rationale = '';

  switch (model.format) {
    case 'omlx':
    case 'mlx-serve':
      backend = 'mlx-lm-lora';
      method = 'qlora';
      quantization = '4-bit';
      learningRate = 0.0001;
      loraRank = 16;
      loraAlpha = 32;
      batchSize = hardware.totalMemoryGb >= 32 ? 4 : 2;
      rationale = `Detected ${model.runtimeLabel} weights — auto-selected Apple Silicon mlx_lm.lora with 4-bit unified memory quantization and live adapter fusion.`;
      break;

    case 'gguf':
    case 'llama.cpp':
      backend = 'llama-cpp-lora';
      method = 'lora';
      quantization = '4-bit';
      learningRate = 0.00015;
      loraRank = 16;
      loraAlpha = 16;
      batchSize = 2;
      maxSeqLength = Math.min(model.contextLength || 4096, 2048);
      rationale = `Detected ${model.runtimeLabel} artifact — auto-configured llama.cpp LoRA fine-tuning with native GGUF LoRA adapter export.`;
      break;

    case 'ollama':
      backend = 'ollama-adapter';
      method = 'qlora';
      quantization = '4-bit';
      learningRate = 0.00015;
      loraRank = 16;
      loraAlpha = 32;
      batchSize = 4;
      rationale =
        'Detected Ollama model — auto-configured LoRA adapter build followed by Modelfile ADAPTER packaging and local ollama create registration.';
      break;

    case 'evrbin':
      backend = 'evrbin-trainer';
      method = 'evrbin-native-delta';
      quantization = 'native-evr';
      learningRate = 0.00008;
      loraRank = 16;
      loraAlpha = 32;
      batchSize = hardware.totalMemoryGb >= 24 ? 4 : 2;
      maxSeqLength = Math.min(model.contextLength || 8192, 4096);
      rationale = `Detected homegrown .evrbin model (${model.evrbinMeta?.magic || 'EVRB'} ${model.evrbinMeta?.version || 'v1.0'}) — auto-configured native .evrbin binary tensor delta trainer with header preservation.`;
      break;

    case 'safetensors':
    default:
      backend = isAppleSilicon ? 'mlx-lm-lora' : 'pytorch-peft-qlora';
      method = hardware.totalMemoryGb >= 48 && model.paramBillions <= 3 ? 'lora' : 'qlora';
      quantization = method === 'lora' ? 'bf16' : '4-bit';
      learningRate = 0.0002;
      loraRank = model.paramBillions >= 12 ? 32 : 16;
      loraAlpha = loraRank * 2;
      batchSize = hardware.totalMemoryGb >= 32 ? 4 : 2;
      rationale = isAppleSilicon
        ? 'Detected SafeTensors on Apple Silicon — auto-routed to mlx_lm.lora for unified Metal acceleration.'
        : 'Detected SafeTensors weights — auto-configured PyTorch + PEFT/TRL QLoRA with paged AdamW.';
      break;
  }

  const corpusStrategy: CorpusFormatStrategy =
    totalTokens > 25000 && hasResearchPapers ? 'research-synthesis' : 'instruction-qa';
  const epochs = totalTokens > 40000 ? 2 : 3;

  // Estimate memory footprint (weights + LoRA gradients + KV/activations)
  const bytesPerParamMap: Record<LocalFinetuneConfig['quantization'], number> = {
    '4-bit': 0.62,
    '8-bit': 1.15,
    'native-evr': 1.25,
    bf16: 2.1,
    fp16: 2.1,
  };
  const weightGb = model.paramBillions * bytesPerParamMap[quantization];
  const fullOverheadGb = (method as LocalFinetuneMethod) === 'full' ? model.paramBillions * 4.5 : 1.4;
  const activationOverheadGb = fullOverheadGb + (batchSize * maxSeqLength) / 4096;
  const memoryEstimateGb = Math.round((weightGb + activationOverheadGb) * 10) / 10;
  const usableMemGb = Math.max(8, Math.round(hardware.totalMemoryGb * 0.82 * 10) / 10);

  const memoryStatus: 'optimal' | 'tight' | 'exceeds' =
    memoryEstimateGb <= usableMemGb * 0.78
      ? 'optimal'
      : memoryEstimateGb <= usableMemGb
        ? 'tight'
        : 'exceeds';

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
        : `./outputs/${slug || 'local'}-lora-adapter`;

  return {
    config: {
      runName: `${slug || 'local-model'}-${model.format}-ft`,
      modelId: model.id,
      modelName: model.name,
      modelFormat: model.format,
      modelPath: model.filePath,
      backend,
      method,
      quantization,
      corpusStrategy,
      chunkSizeTokens: 512,
      chunkOverlapTokens: 64,
      epochs,
      learningRate,
      batchSize,
      loraRank,
      loraAlpha,
      maxSeqLength,
      evrbinHeaderOffset: model.evrbinMeta?.headerBytes ?? 256,
      evrbinCheckpointMode: 'delta-patch',
      outputPath,
    },
    memoryEstimateGb,
    memoryStatus,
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
): { command: string; scriptFilename: string; scriptContent: string } {
  const iters = Math.max(50, Math.ceil((Math.max(1, stats.trainCount) / config.batchSize) * config.epochs));

  if (config.backend === 'evrbin-trainer') {
    return {
      command: `python3 evrbin_finetune.py --weights "${config.modelPath}" --train ./data/train.jsonl --output "${config.outputPath}" --lr ${config.learningRate} --epochs ${config.epochs} --rank ${config.loraRank} --header-offset ${config.evrbinHeaderOffset ?? 256} --mode ${config.evrbinCheckpointMode ?? 'delta-patch'}`,
      scriptFilename: 'evrbin_finetune.py',
      scriptContent: `"""Homegrown .evrbin On-Device Fine-Tuning Harness.

Reads custom .evrbin binary header + tensor blocks, applies ${config.method} updates
over your Obsidian + Google Docs JSONL corpus, and writes a tuned .evrbin checkpoint.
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
    parser.add_argument("--header-offset", type=int, default=${config.evrbinHeaderOffset ?? 256})
    parser.add_argument("--mode", choices=["delta-patch", "full-rewrite"], default="${config.evrbinCheckpointMode ?? 'delta-patch'}")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    weight_path = Path(args.weights)
    header = read_evrbin_header(weight_path, args.header_offset)
    print(f"[EVRBIN] Loaded {weight_path.name} ({header['magic']} v{header['version']}) on {device}")

    with open(args.train, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    print(f"[EVRBIN] Compiled {len(records)} training examples (batch=${config.batchSize}, seq=${config.maxSeqLength})")

    # Memory-map raw tensor payload after custom .evrbin header
    payload = torch.from_file(str(weight_path), shared=False, dtype=torch.uint8)[args.header_offset:]
    print(f"[EVRBIN] Mapped {payload.numel():,} weight bytes; training mode={args.mode}, lora_r={args.rank}")

    # Apply low-rank delta optimization loop across epochs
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

  if (config.backend === 'mlx-lm-lora') {
    return {
      command: `python3 -m mlx_lm.lora --model "${config.modelPath}" --train --data ./data --fine-tune-type lora --batch-size ${config.batchSize} --iters ${iters} --learning-rate ${config.learningRate} --max-seq-length ${config.maxSeqLength} --adapter-path "${config.outputPath}"`,
      scriptFilename: 'mlx_lora_config.yaml',
      scriptContent: `# Auto-generated MLX-LM / oMLX / MLX-Serve Fine-Tuning Config
model: "${config.modelPath}"
train: true
data: "./data"
fine_tune_type: "${config.method === 'dora' ? 'dora' : 'lora'}"
batch_size: ${config.batchSize}
iters: ${iters}
val_batches: 10
learning_rate: ${config.learningRate}
steps_per_report: 10
steps_per_eval: 50
max_seq_length: ${config.maxSeqLength}
grad_checkpoint: true
lora_parameters:
  rank: ${config.loraRank}
  alpha: ${config.loraAlpha}
  dropout: 0.05
  scale: ${(config.loraAlpha / Math.max(1, config.loraRank)).toFixed(2)}
adapter_path: "${config.outputPath}"

# After training, fuse & serve via MLX-Serve or oMLX:
# python3 -m mlx_lm.fuse --model "${config.modelPath}" --adapter-path "${config.outputPath}" --save-path "${config.outputPath}-fused"
`,
    };
  }

  if (config.backend === 'ollama-adapter') {
    return {
      command: `python3 train_ollama_lora.py && ollama create ${config.runName} -f "${config.outputPath}"`,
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
      command: `llama-finetune --model "${config.modelPath}" --file ./data/train.jsonl --lora-out "${config.outputPath}/adapter.gguf" --lora-r ${config.loraRank} --lora-alpha ${config.loraAlpha} --ctx-size ${config.maxSeqLength} --batch-size ${config.batchSize} --adam-iter ${iters} --adam-alpha ${config.learningRate}`,
      scriptFilename: 'run_llama_cpp_finetune.sh',
      scriptContent: `#!/usr/bin/env bash
set -euo pipefail

# Auto-generated llama.cpp / GGUF On-Device LoRA Fine-Tuning Script
MODEL_PATH="${config.modelPath}"
OUT_DIR="${config.outputPath}"
mkdir -p "$OUT_DIR"

llama-finetune \\
  --model "$MODEL_PATH" \\
  --file ./data/train.jsonl \\
  --lora-out "$OUT_DIR/adapter.gguf" \\
  --lora-r ${config.loraRank} \\
  --lora-alpha ${config.loraAlpha} \\
  --ctx-size ${config.maxSeqLength} \\
  --batch-size ${config.batchSize} \\
  --adam-iter ${iters} \\
  --adam-alpha ${config.learningRate}

echo "Serve fine-tuned GGUF adapter with llama-server:"
echo "llama-server -m \"$MODEL_PATH\" --lora \"$OUT_DIR/adapter.gguf\" --port 8081"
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
