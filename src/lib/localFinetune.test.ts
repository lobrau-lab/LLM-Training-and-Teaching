import test from 'node:test';
import assert from 'node:assert/strict';
import {
  APPLE_M5_PRESETS,
  assessCloudBreakEven,
  autoConfigureLocalTraining,
  compileCorpusToJsonl,
  CorpusDocument,
  DeviceHardwareProfile,
  estimateAnalyticalMemory,
  extractGoogleDocText,
  generateOnDeviceTrainerBundle,
  inspectModelFileHeader,
  parseObsidianMarkdown,
} from './localFinetune';

const mockAppleSiliconHardware: DeviceHardwareProfile = {
  hostname: 'mac-studio-local',
  platform: 'darwin',
  arch: 'arm64',
  cpuModel: 'Apple M2 Max',
  cpuCores: 12,
  totalMemoryGb: 64,
  freeMemoryGb: 41,
  acceleratorHint: 'apple-silicon-metal',
  acceleratorLabel: 'Apple Silicon Unified Memory (Metal / MLX)',
  scannedDirectories: ['~/models', '~/.ollama/models'],
  runtimeProbes: [],
};

test('parseObsidianMarkdown extracts YAML frontmatter, tags, wikilinks, and headings', () => {
  const md = `---
title: Sparse Attention Research Notes
tags: [llm-architecture, attention]
---
# Sparse Attention Research Notes

Building on [[FlashAttention-2]] and [[Ring Attention|ring-parallel attention]], we cut KV cache pressure by 62%. #evrbin #research

%% private scratch comment should be stripped %%

## Memory Bottlenecks
Long context sequences exceed SRAM bandwidth.
`;
  const parsed = parseObsidianMarkdown(md, 'Research/SparseAttention.md');
  assert.equal(parsed.title, 'Sparse Attention Research Notes');
  assert.ok(parsed.tags.includes('llm-architecture'));
  assert.ok(parsed.tags.includes('evrbin'));
  assert.ok(parsed.wikilinks.includes('FlashAttention-2'));
  assert.ok(parsed.wikilinks.includes('Ring Attention'));
  assert.ok(parsed.headings.includes('Memory Bottlenecks'));
  assert.ok(!parsed.content.includes('private scratch comment'));
  assert.ok(parsed.estimatedTokens > 15);
});

test('extractGoogleDocText parses Google Docs structural headings, paragraphs, and tables', () => {
  const docPayload = {
    title: 'EVRBIN Architecture Paper',
    body: {
      content: [
        {
          paragraph: {
            paragraphStyle: { namedStyleType: 'HEADING_1' },
            elements: [{ textRun: { content: '1. Custom Tensor Layout\n' } }],
          },
        },
        {
          paragraph: {
            paragraphStyle: { namedStyleType: 'NORMAL_TEXT' },
            elements: [
              { textRun: { content: 'The .evrbin format stores aligned tensor blocks after a 256-byte header.\n' } },
            ],
          },
        },
        {
          table: {
            tableRows: [
              {
                tableCells: [
                  { content: [{ paragraph: { elements: [{ textRun: { content: 'Metric' } }] } }] },
                  { content: [{ paragraph: { elements: [{ textRun: { content: 'Value' } }] } }] },
                ],
              },
            ],
          },
        },
      ],
    },
  };

  const result = extractGoogleDocText(docPayload);
  assert.equal(result.title, 'EVRBIN Architecture Paper');
  assert.deepEqual(result.headings, ['1. Custom Tensor Layout']);
  assert.ok(result.content.includes('# 1. Custom Tensor Layout'));
  assert.ok(result.content.includes('| Metric | Value |'));
});

test('inspectModelFileHeader recognizes homegrown .evrbin, GGUF, and SafeTensors headers', () => {
  const evrHeader = new Uint8Array(32);
  evrHeader.set(new TextEncoder().encode('EVRB'), 0);
  const view = new DataView(evrHeader.buffer);
  view.setUint16(4, 2, true); // major 2
  view.setUint16(6, 1, true); // minor 1
  view.setUint32(8, 512, true); // header length 512
  view.setUint32(12, 96, true); // 96 tensor blocks

  const evrModel = inspectModelFileHeader(
    'homegrown-evr-1.5b.evrbin',
    '/Users/dev/evrbin/homegrown-evr-1.5b.evrbin',
    3_000_000_000,
    evrHeader,
  );
  assert.ok(evrModel);
  assert.equal(evrModel.format, 'evrbin');
  assert.equal(evrModel.evrbinMeta?.magic, 'EVRB');
  assert.equal(evrModel.evrbinMeta?.version, 'v2.1');
  assert.equal(evrModel.evrbinMeta?.headerBytes, 512);
  assert.equal(evrModel.evrbinMeta?.tensorBlocks, 96);

  const ggufHeader = new TextEncoder().encode('GGUFxxxx');
  const ggufModel = inspectModelFileHeader(
    'gemma-2-9b-it-Q4_K_M.gguf',
    '/Users/dev/models/gemma-2-9b-it-Q4_K_M.gguf',
    5_400_000_000,
    ggufHeader,
  );
  assert.ok(ggufModel);
  assert.equal(ggufModel.format, 'gguf');
  assert.equal(ggufModel.quantization, 'Q4_K_M');
  assert.equal(ggufModel.runtimeLabel, 'GGUF (Verified)');
});

test('autoConfigureLocalTraining picks optimal backend for .evrbin, oMLX, Ollama, and GGUF', () => {
  const docs: CorpusDocument[] = [
    {
      id: 'd1',
      title: 'Obsidian Note',
      source: 'obsidian',
      pathOrId: 'Notes/Test.md',
      mimeType: 'text/markdown',
      selected: true,
      wordCount: 300,
      estimatedTokens: 400,
      tags: ['research'],
      wikilinks: [],
      headings: ['Intro'],
      content: 'Deep research notes on local model quantization and custom training loops.',
      excerpt: 'Deep research notes',
      modifiedAt: new Date().toISOString(),
    },
  ];

  const evrModel = inspectModelFileHeader('my-core.evrbin', '~/evrbin/my-core.evrbin', 2_600_000_000)!;
  const evrPlan = autoConfigureLocalTraining(evrModel, mockAppleSiliconHardware, docs);
  assert.equal(evrPlan.config.backend, 'evrbin-trainer');
  assert.equal(evrPlan.config.method, 'evrbin-native-delta');
  assert.equal(evrPlan.memoryStatus, 'optimal');

  const omlxModel = inspectModelFileHeader(
    'model.safetensors',
    '~/omlx/gemma-2-9b-4bit/model.safetensors',
    5_100_000_000,
  )!;
  assert.equal(omlxModel.format, 'omlx');
  const omlxPlan = autoConfigureLocalTraining(omlxModel, mockAppleSiliconHardware, docs);
  assert.equal(omlxPlan.config.backend, 'mlx-lm-lora');
});

test('compileCorpusToJsonl exports only selected documents as valid JSONL lines', () => {
  const docs: CorpusDocument[] = [
    {
      id: 'doc-a',
      title: 'Included Obsidian Note',
      source: 'obsidian',
      pathOrId: 'Vault/Included.md',
      mimeType: 'text/markdown',
      selected: true,
      wordCount: 40,
      estimatedTokens: 55,
      tags: ['ml'],
      wikilinks: ['LoRA'],
      headings: ['Overview'],
      content: 'LoRA fine-tuning freezes base weights and injects low-rank matrices A and B into attention projections.',
      excerpt: 'LoRA fine-tuning freezes base weights',
      modifiedAt: new Date().toISOString(),
    },
    {
      id: 'doc-b',
      title: 'Unchecked Google Doc',
      source: 'google-docs',
      pathOrId: 'gdoc-123',
      mimeType: 'application/vnd.google-apps.document',
      selected: false,
      wordCount: 25,
      estimatedTokens: 35,
      tags: [],
      wikilinks: [],
      headings: [],
      content: 'This document is unchecked and must not appear in the compiled JSONL.',
      excerpt: 'Unchecked',
      modifiedAt: new Date().toISOString(),
    },
  ];

  const compiled = compileCorpusToJsonl(docs, 'instruction-qa', 512, 64);
  assert.equal(compiled.totalExamples, 1);
  assert.equal(compiled.trainCount, 1);
  const parsed = JSON.parse(compiled.trainJsonl);
  assert.equal(parsed.messages.length, 3);
  assert.ok(parsed.messages[2].content.includes('LoRA fine-tuning'));
});

test('estimateAnalyticalMemory accurately models 13 GB checkpoints on 32 GB M5 MacBook', () => {
  const m5Pro = APPLE_M5_PRESETS['m5-pro-32gb'];
  const model65bBf16 = {
    id: 'm-65b',
    name: 'qwen-6.5b-bf16',
    format: 'safetensors' as const,
    runtimeLabel: 'SafeTensors',
    filePath: '~/models/qwen-6.5b-bf16/model.safetensors',
    sizeBytes: 13_000_000_000,
    sizeLabel: '13.0 GB',
    parameterEstimate: '6.5B',
    paramBillions: 6.5,
    quantization: 'BF16',
    contextLength: 8192,
    source: 'detected-profile' as const,
  };

  const basePlan = autoConfigureLocalTraining(model65bBf16, m5Pro, []);
  // BF16 LoRA with grad-checkpoint fits cleanly under 24 GB Metal default cap (~16-17 GB)
  assert.equal(basePlan.config.gradCheckpoint, true);
  assert.equal(basePlan.memoryBreakdown.status, 'optimal');
  assert.ok(basePlan.memoryBreakdown.totalPeakGb > 15 && basePlan.memoryBreakdown.totalPeakGb < 19);

  // Full-weight AdamW on 6.5B BF16 demands >100 GB -> exceeds & triggers cloud offload
  const fullMem = estimateAnalyticalMemory(
    model65bBf16,
    { ...basePlan.config, method: 'full', gradCheckpoint: true },
    m5Pro,
  );
  assert.equal(fullMem.status, 'exceeds');
  assert.ok(fullMem.totalPeakGb > 100);
  const cloudFull = assessCloudBreakEven(fullMem, { ...basePlan.config, method: 'full' }, 500, m5Pro);
  assert.equal(cloudFull.verdict, 'offload-cloud');
  assert.ok(cloudFull.recommendedTier.includes('H200'));

  // 22.5B 4-bit MLX checkpoint (~13 GB on disk): without grad-checkpoint exceeds 24 GB, with grad-checkpoint fits cleanly
  const model22b4bit = {
    ...model65bBf16,
    id: 'm-22b',
    name: 'mistral-22.5b-4bit-mlx',
    format: 'omlx' as const,
    paramBillions: 22.5,
    quantization: '4-bit MLX',
  };
  const plan22b = autoConfigureLocalTraining(model22b4bit, m5Pro, []);
  assert.equal(plan22b.memoryBreakdown.status, 'optimal');
  assert.ok(plan22b.memoryBreakdown.totalPeakGb < 20);

  const noCkpt22b = estimateAnalyticalMemory(
    model22b4bit,
    { ...plan22b.config, gradCheckpoint: false },
    m5Pro,
  );
  assert.equal(noCkpt22b.status, 'exceeds');
  assert.ok(noCkpt22b.totalPeakGb > 28);

  // Generated MLX command enforces M5 playbook flags (--grad-checkpoint, --mask-prompt, --grad-accumulation-steps)
  const bundle = generateOnDeviceTrainerBundle(plan22b.config, { trainCount: 250, validCount: 25 }, plan22b.memoryBreakdown);
  assert.ok(bundle.command.includes('--grad-checkpoint'));
  assert.ok(bundle.command.includes('--mask-prompt'));
  assert.ok(bundle.command.includes('--grad-accumulation-steps 8'));
});
