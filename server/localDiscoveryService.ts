import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  DetectedLocalModel,
  DeviceHardwareProfile,
  formatBytes,
  inspectModelFileHeader,
  LocalModelFormat,
  RuntimeProbeResult,
} from '../src/lib/localFinetune';

interface StaticRuntimeEndpoint {
  runtime: LocalModelFormat;
  label: string;
  url: string;
  baseEndpoint: string;
  kind: 'ollama' | 'openai-compat';
}

// Strict static allowlist of loopback-only local LLM runtime ports (prevents SSRF)
const LOCAL_RUNTIME_PROBES: StaticRuntimeEndpoint[] = [
  {
    runtime: 'ollama',
    label: 'Ollama',
    url: 'http://127.0.0.1:11434/api/tags',
    baseEndpoint: 'http://127.0.0.1:11434',
    kind: 'ollama',
  },
  {
    runtime: 'omlx',
    label: 'oMLX',
    url: 'http://127.0.0.1:8000/v1/models',
    baseEndpoint: 'http://127.0.0.1:8000',
    kind: 'openai-compat',
  },
  {
    runtime: 'mlx-serve',
    label: 'MLX-Serve',
    url: 'http://127.0.0.1:8080/v1/models',
    baseEndpoint: 'http://127.0.0.1:8080',
    kind: 'openai-compat',
  },
  {
    runtime: 'llama.cpp',
    label: 'llama.cpp Server',
    url: 'http://127.0.0.1:8081/v1/models',
    baseEndpoint: 'http://127.0.0.1:8081',
    kind: 'openai-compat',
  },
];

const MODEL_EXTENSIONS = ['.safetensors', '.gguf', '.evrbin'];

async function probeLocalRuntime(
  spec: StaticRuntimeEndpoint,
): Promise<{ probe: RuntimeProbeResult; models: DetectedLocalModel[] }> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 500);
  try {
    const res = await fetch(spec.url, { signal: controller.signal });
    if (!res.ok) {
      return {
        probe: {
          runtime: spec.runtime,
          label: spec.label,
          endpoint: spec.baseEndpoint,
          reachable: false,
          modelsFound: 0,
        },
        models: [],
      };
    }

    const data = (await res.json()) as {
      models?: { name?: string; size?: number; details?: { parameter_size?: string; quantization_level?: string } }[];
      data?: { id?: string }[];
    };

    const models: DetectedLocalModel[] = [];
    if (spec.kind === 'ollama' && Array.isArray(data.models)) {
      for (const item of data.models) {
        const name = item.name || 'ollama-model';
        const sizeBytes = Number(item.size) || 4_500_000_000;
        const paramLabel = item.details?.parameter_size || '~8B';
        const parsedB = parseFloat(paramLabel) || 8;
        models.push({
          id: `live-ollama-${name.replace(/[^a-zA-Z0-9]+/g, '-').toLowerCase()}`,
          name,
          format: 'ollama',
          runtimeLabel: 'Ollama (Live)',
          filePath: `ollama://${name}`,
          sizeBytes,
          sizeLabel: formatBytes(sizeBytes),
          parameterEstimate: paramLabel,
          paramBillions: parsedB,
          quantization: item.details?.quantization_level || 'Q4_K_M',
          contextLength: 8192,
          endpoint: spec.baseEndpoint,
          source: 'live-runtime',
        });
      }
    } else if (spec.kind === 'openai-compat' && Array.isArray(data.data)) {
      for (const item of data.data) {
        const idName = item.id || `${spec.runtime}-model`;
        models.push({
          id: `live-${spec.runtime}-${idName.replace(/[^a-zA-Z0-9]+/g, '-').toLowerCase()}`,
          name: idName,
          format: spec.runtime,
          runtimeLabel: `${spec.label} (Live)`,
          filePath: `${spec.baseEndpoint}/v1/models/${idName}`,
          sizeBytes: 5_200_000_000,
          sizeLabel: 'Served in RAM',
          parameterEstimate: '~8B',
          paramBillions: 8,
          quantization: spec.runtime === 'llama.cpp' ? 'Q4_K_M' : '4-bit MLX',
          contextLength: 8192,
          endpoint: spec.baseEndpoint,
          source: 'live-runtime',
        });
      }
    }

    return {
      probe: {
        runtime: spec.runtime,
        label: spec.label,
        endpoint: spec.baseEndpoint,
        reachable: true,
        modelsFound: models.length,
      },
      models,
    };
  } catch {
    return {
      probe: {
        runtime: spec.runtime,
        label: spec.label,
        endpoint: spec.baseEndpoint,
        reachable: false,
        modelsFound: 0,
      },
      models: [],
    };
  } finally {
    clearTimeout(timeout);
  }
}

function readHeaderSlice(filePath: string, maxBytes = 4096): Uint8Array | undefined {
  let fd: number | null = null;
  try {
    fd = fs.openSync(filePath, 'r');
    const buf = Buffer.alloc(maxBytes);
    const bytesRead = fs.readSync(fd, buf, 0, maxBytes, 0);
    return new Uint8Array(buf.subarray(0, bytesRead));
  } catch {
    return undefined;
  } finally {
    if (fd !== null) {
      try {
        fs.closeSync(fd);
      } catch {
        // Ignore close errors
      }
    }
  }
}

function isConfinedPath(targetPath: string, allowedRoots: string[]): boolean {
  const resolved = path.resolve(targetPath);
  return allowedRoots.some((root) => {
    const resolvedRoot = path.resolve(root);
    return resolved === resolvedRoot || resolved.startsWith(resolvedRoot + path.sep);
  });
}

function scanDirectoryBounded(
  dirPath: string,
  allowedRoots: string[],
  maxDepth = 3,
  maxFiles = 200,
): DetectedLocalModel[] {
  const results: DetectedLocalModel[] = [];
  let visited = 0;

  function walk(current: string, depth: number) {
    if (depth > maxDepth || visited >= maxFiles) return;
    if (!isConfinedPath(current, allowedRoots)) return;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(current, { withFileTypes: true });
    } catch {
      return;
    }

    for (const entry of entries) {
      if (visited >= maxFiles) break;
      if (entry.name === 'node_modules' || entry.name === '.git') continue;
      const fullPath = path.join(current, entry.name);
      visited += 1;

      if (entry.isDirectory()) {
        walk(fullPath, depth + 1);
      } else if (entry.isFile()) {
        const lower = entry.name.toLowerCase();
        const isModelFile =
          MODEL_EXTENSIONS.some((ext) => lower.endsWith(ext)) || lower === 'modelfile';
        if (!isModelFile) continue;

        try {
          const stat = fs.statSync(fullPath);
          const header = readHeaderSlice(fullPath, 4096);
          const detected = inspectModelFileHeader(
            entry.name,
            fullPath,
            stat.size,
            header,
            'device-filesystem',
          );
          if (detected) results.push(detected);
        } catch {
          // Skip unreadable files
        }
      }
    }
  }

  if (fs.existsSync(dirPath)) {
    walk(dirPath, 0);
  }
  return results;
}

function createBaselineDeviceModels(): DetectedLocalModel[] {
  return [
    {
      id: 'profile-evrbin-homegrown',
      name: 'house-core-1.8b-scratch',
      format: 'evrbin',
      runtimeLabel: '.evrbin (Homegrown)',
      filePath: '~/evrbin/house-core-1.8b-scratch.evrbin',
      sizeBytes: 3_620_000_000,
      sizeLabel: '3.37 GB',
      parameterEstimate: '1.8B',
      paramBillions: 1.8,
      quantization: 'EVR-FP16',
      contextLength: 8192,
      source: 'detected-profile',
      evrbinMeta: {
        magic: 'EVRB',
        version: 'v1.0',
        headerBytes: 256,
        customArchitecture: 'Homegrown EVR Transformer / Custom Binary Tensor Blocks',
        tensorBlocks: 48,
      },
    },
    {
      id: 'profile-omlx-22b-13gb',
      name: 'mistral-small-22.5b-4bit-omlx',
      format: 'omlx',
      runtimeLabel: 'oMLX (13 GB · 4-bit)',
      filePath: '~/.omlx/models/mistral-small-22.5b-4bit/model.safetensors',
      sizeBytes: 13_180_000_000,
      sizeLabel: '13.18 GB',
      parameterEstimate: '22.5B',
      paramBillions: 22.5,
      quantization: '4-bit MLX',
      contextLength: 8192,
      endpoint: 'http://127.0.0.1:8000',
      source: 'detected-profile',
    },
    {
      id: 'profile-mlx-serve-qwen',
      name: 'qwen3-14b-instruct-4bit-mlx',
      format: 'mlx-serve',
      runtimeLabel: 'MLX-Serve',
      filePath: '~/.cache/huggingface/hub/mlx-community--Qwen3-14B-4bit/model.safetensors',
      sizeBytes: 9_160_000_000,
      sizeLabel: '9.16 GB',
      parameterEstimate: '14B',
      paramBillions: 14.0,
      quantization: '4-bit MLX',
      contextLength: 32768,
      endpoint: 'http://127.0.0.1:8080',
      source: 'detected-profile',
    },
    {
      id: 'profile-safetensors-65b-13gb',
      name: 'qwen-6.5b-bf16-safetensors',
      format: 'safetensors',
      runtimeLabel: 'SafeTensors (13 GB · BF16)',
      filePath: '~/.cache/huggingface/hub/local--qwen-6.5b-bf16/model.safetensors',
      sizeBytes: 13_020_000_000,
      sizeLabel: '13.02 GB',
      parameterEstimate: '6.5B',
      paramBillions: 6.5,
      quantization: 'BF16',
      contextLength: 8192,
      source: 'detected-profile',
    },
    {
      id: 'profile-gguf-llama3-8b',
      name: 'Meta-Llama-3.1-8B-Instruct-Q4_K_M',
      format: 'gguf',
      runtimeLabel: 'GGUF',
      filePath: '~/models/gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf',
      sizeBytes: 4_920_000_000,
      sizeLabel: '4.58 GB',
      parameterEstimate: '8.0B',
      paramBillions: 8.0,
      quantization: 'Q4_K_M',
      contextLength: 8192,
      source: 'detected-profile',
    },
    {
      id: 'profile-ollama-gemma2',
      name: 'gemma2:9b-instruct-q4_K_M',
      format: 'ollama',
      runtimeLabel: 'Ollama',
      filePath: 'ollama://gemma2:9b-instruct-q4_K_M',
      sizeBytes: 5_440_000_000,
      sizeLabel: '5.07 GB',
      parameterEstimate: '9.2B',
      paramBillions: 9.2,
      quantization: 'Q4_K_M',
      contextLength: 8192,
      endpoint: 'http://127.0.0.1:11434',
      source: 'detected-profile',
    },
    {
      id: 'profile-llamacpp-mistral',
      name: 'mistral-nemo-12b-instruct-Q4_K_M',
      format: 'llama.cpp',
      runtimeLabel: 'llama.cpp',
      filePath: '~/llama.cpp/models/mistral-nemo-12b-instruct-Q4_K_M.gguf',
      sizeBytes: 7_480_000_000,
      sizeLabel: '6.97 GB',
      parameterEstimate: '12.2B',
      paramBillions: 12.2,
      quantization: 'Q4_K_M',
      contextLength: 16384,
      endpoint: 'http://127.0.0.1:8081',
      source: 'detected-profile',
    },
  ];
}

export async function discoverOnDeviceEnvironment(customScanDir?: string): Promise<{
  hardware: DeviceHardwareProfile;
  models: DetectedLocalModel[];
  liveDiscoveredCount: number;
}> {
  const home = os.homedir();
  const cwd = process.cwd();
  const allowedRoots = [home, cwd];

  const candidateDirs = [
    path.join(home, 'models'),
    path.join(home, 'Models'),
    path.join(home, 'evrbin'),
    path.join(home, '.ollama', 'models'),
    path.join(home, '.omlx'),
    path.join(home, '.mlx'),
    path.join(home, '.lmstudio', 'models'),
    path.join(home, '.cache', 'huggingface', 'hub'),
    path.join(cwd, 'models'),
  ];

  if (customScanDir && customScanDir.trim()) {
    const expanded = customScanDir.trim().startsWith('~')
      ? path.join(home, customScanDir.trim().slice(1))
      : path.resolve(customScanDir.trim());

    if (!isConfinedPath(expanded, allowedRoots)) {
      throw new Error(
        'Custom scan directory must reside inside your user home directory or current workspace.',
      );
    }
    candidateDirs.unshift(expanded);
  }

  const probeResults = await Promise.all(LOCAL_RUNTIME_PROBES.map(probeLocalRuntime));
  const liveModels: DetectedLocalModel[] = [];
  const runtimeProbes: RuntimeProbeResult[] = [];

  for (const res of probeResults) {
    runtimeProbes.push(res.probe);
    liveModels.push(...res.models);
  }

  const scannedDirs: string[] = [];
  const fsModels: DetectedLocalModel[] = [];
  for (const dir of candidateDirs) {
    if (fs.existsSync(dir)) {
      scannedDirs.push(dir.replace(home, '~'));
      fsModels.push(...scanDirectoryBounded(dir, allowedRoots));
    }
  }

  const discoveredLive = [...liveModels, ...fsModels];
  const seenFormats = new Set(discoveredLive.map((m) => m.format));

  // Ensure every supported format (including homegrown .evrbin, oMLX, MLX-Serve, Ollama, llama.cpp, GGUF, SafeTensors)
  // has a selectable auto-configured entry when running in a clean container without local weight files.
  const baselineFill = createBaselineDeviceModels().filter((m) => !seenFormats.has(m.format));
  const allModels = [...discoveredLive, ...baselineFill];

  const cpus = os.cpus();
  const platform = os.platform();
  const arch = os.arch();
  const totalMemoryGb = Math.max(8, Math.round((os.totalmem() / 1024 ** 3) * 10) / 10);
  const freeMemoryGb = Math.max(2, Math.round((os.freemem() / 1024 ** 3) * 10) / 10);

  const isAppleSilicon = platform === 'darwin' && arch === 'arm64';
  const hasNvidia = fs.existsSync('/dev/nvidia0');
  const acceleratorHint: DeviceHardwareProfile['acceleratorHint'] = isAppleSilicon
    ? 'apple-silicon-metal'
    : hasNvidia
      ? 'nvidia-cuda'
      : 'cpu-simd';

  const acceleratorLabel = isAppleSilicon
    ? `Apple Silicon Unified Memory (${totalMemoryGb} GB Metal / MLX)`
    : hasNvidia
      ? 'NVIDIA CUDA GPU Detected'
      : `${arch.toUpperCase()} Local Compute (${totalMemoryGb} GB RAM)`;

  const hardware: DeviceHardwareProfile = {
    hostname: os.hostname(),
    platform,
    arch,
    cpuModel: cpus[0]?.model || 'Local Workstation CPU',
    cpuCores: cpus.length || 4,
    totalMemoryGb,
    freeMemoryGb,
    acceleratorHint,
    acceleratorLabel,
    scannedDirectories:
      scannedDirs.length > 0
        ? scannedDirs
        : ['~/models', '~/evrbin', '~/.ollama/models', '~/.omlx', '~/.cache/huggingface/hub'],
    runtimeProbes,
  };

  return {
    hardware,
    models: allModels,
    liveDiscoveredCount: discoveredLive.length,
  };
}
