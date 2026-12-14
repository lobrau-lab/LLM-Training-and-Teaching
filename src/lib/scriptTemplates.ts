import { TrainingJobConfig, TrainingScriptTemplate } from './trainingTypes';

export const BUILT_IN_SCRIPT_TEMPLATES: TrainingScriptTemplate[] = [
  {
    id: 'gemma2-lora-sft',
    name: 'Gemma 2 LoRA SFT (TRL + PEFT)',
    category: 'LoRA / PEFT',
    framework: 'PyTorch 2.4 · HuggingFace TRL · PEFT',
    compatibleModels: ['gemma-2-2b-it', 'gemma-2-9b-it', 'gemma-2-27b-it', 'llama-3.1-8b-instruct'],
    description:
      'Parameter-efficient LoRA supervised fine-tuning reading JSONL directly from Google Cloud Storage and exporting merged adapters to AIP_MODEL_DIR.',
    recommendedJobType: 'CustomContainerTrainingJob',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    code: `"""Vertex AI Custom Training Script: Gemma 2 LoRA Supervised Fine-Tuning."""
import argparse
import json
import os
from datasets import Dataset
from google.cloud import storage
from peft import LoraConfig, get_peft_model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer


def download_jsonl_from_gcs(gcs_uri: str, local_path: str) -> list[dict]:
    bucket_name, blob_path = gcs_uri.replace("gs://", "", 1).split("/", 1)
    client = storage.Client()
    client.bucket(bucket_name).blob(blob_path).download_to_filename(local_path)
    records = []
    with open(local_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def format_example(row: dict) -> dict:
    prompt = row.get("input_text") or row.get("prompt") or row.get("instruction", "")
    completion = row.get("output_text") or row.get("completion") or row.get("response", "")
    return {"text": f"<start_of_turn>user\\n{prompt}<end_of_turn>\\n<start_of_turn>model\\n{completion}<end_of_turn>"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--dataset_uri", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=os.environ.get("AIP_MODEL_DIR", "./outputs"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lora_rank", type=int, default=16)
    args = parser.parse_args()

    rows = download_jsonl_from_gcs(args.dataset_uri, "/tmp/train.jsonl")
    dataset = Dataset.from_list([format_example(r) for r in rows])

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir="/tmp/checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        optim="paged_adamw_8bit",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=2048,
        args=training_args,
    )
    trainer.train()
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved fine-tuned LoRA artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
`,
  },
  {
    id: 'qlora-4bit-single-gpu',
    name: 'QLoRA 4-bit Memory-Efficient Fine-Tuning',
    category: 'LoRA / PEFT',
    framework: 'PyTorch 2.4 · bitsandbytes · PEFT',
    compatibleModels: ['gemma-2-9b-it', 'gemma-2-27b-it', 'llama-3.1-8b-instruct'],
    description:
      'NormalFloat4 (NF4) double-quantized QLoRA script enabling 9B–27B model fine-tuning on single L4 or T4 GPUs with gradient checkpointing.',
    recommendedJobType: 'CustomContainerTrainingJob',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    code: `"""Vertex AI Custom Training Script: 4-bit QLoRA with bitsandbytes."""
import argparse
import os
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--dataset_uri", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=os.environ.get("AIP_MODEL_DIR", "./outputs"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1.5e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=32)
    args = parser.parse_args()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("json", data_files={"train": args.dataset_uri}, split="train")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        max_seq_length=1024,
        args=TrainingArguments(
            output_dir="/tmp/qlora_ckpt",
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=4,
            learning_rate=args.learning_rate,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=5,
            lr_scheduler_type="cosine",
        ),
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
`,
  },
  {
    id: 'vertex-supervised-adapter',
    name: 'Vertex AI Supervised Tuning Orchestrator',
    category: 'Supervised Tuning',
    framework: 'Vertex AI Python SDK (google-cloud-aiplatform)',
    compatibleModels: ['text-bison@002', 'gemini-1.5-pro-002'],
    description:
      'Python package entrypoint that submits and monitors a managed Vertex AI foundation model supervised tuning run and registers the model.',
    recommendedJobType: 'CustomPythonPackageTrainingJob',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/tf-gpu.2-15.py310:latest',
    code: `"""Vertex AI CustomPythonPackageTrainingJob: Managed Supervised Tuning Orchestrator."""
import argparse
import time
import vertexai
from vertexai.tuning import sft


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_id", type=str, required=True)
    parser.add_argument("--region", type=str, default="us-central1")
    parser.add_argument("--base_model", type=str, default="text-bison@002")
    parser.add_argument("--dataset_uri", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    vertexai.init(project=args.project_id, location=args.region, staging_bucket=args.output_dir)

    tuning_job = sft.train(
        source_model=args.base_model,
        train_dataset=args.dataset_uri,
        epochs=args.epochs,
        learning_rate_multiplier=max(0.1, min(10.0, args.learning_rate * 1000)),
        tuned_model_display_name=f"{args.base_model}-sft-{int(time.time())}",
    )

    while not tuning_job.has_ended:
        print(f"[Vertex SFT] Job state: {tuning_job.state.name}")
        time.sleep(30)
        tuning_job.refresh()

    print("Tuned Model Name:", tuning_job.tuned_model_name)
    print("Tuned Model Endpoint:", tuning_job.tuned_model_endpoint_name)


if __name__ == "__main__":
    main()
`,
  },
  {
    id: 'distributed-fsdp-full-sft',
    name: 'Full-Parameter Distributed SFT (FSDP)',
    category: 'Full SFT',
    framework: 'PyTorch FSDP · Accelerate',
    compatibleModels: ['gemma-2-9b-it', 'gemma-2-27b-it', 'llama-3.1-8b-instruct'],
    description:
      'Multi-GPU Fully Sharded Data Parallel (FSDP) training script for full-weight instruction tuning on A100/H100 worker pools.',
    recommendedJobType: 'CustomContainerTrainingJob',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    code: `"""Vertex AI Multi-GPU FSDP Full-Weight Fine-Tuning Script."""
import argparse
import os
import torch
from accelerate import Accelerator
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--dataset_uri", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=os.environ.get("AIP_MODEL_DIR", "./outputs"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    accelerator = Accelerator()
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    dataset = load_dataset("json", data_files=args.dataset_uri, split="train")

    def tokenize(batch):
        texts = [f"{i}\\n{o}" for i, o in zip(batch["input_text"], batch["output_text"])]
        encoded = tokenizer(texts, truncation=True, max_length=2048, padding="max_length")
        encoded["labels"] = encoded["input_ids"].copy()
        return encoded

    tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

    training_args = TrainingArguments(
        output_dir="/tmp/fsdp_out",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        bf16=True,
        fsdp="full_shard auto_wrap",
        save_strategy="epoch",
        logging_steps=10,
        report_to="tensorboard",
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized)
    trainer.train()

    if accelerator.is_main_process:
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
`,
  },
  {
    id: 'trl-dpo-alignment',
    name: 'Gemma 2 DPO Preference Alignment (TRL DPOTrainer)',
    category: 'DPO Alignment',
    framework: 'PyTorch 2.4 · TRL DPOTrainer · PEFT',
    compatibleModels: ['gemma-2-2b-it', 'gemma-2-9b-it', 'llama-3.1-8b-instruct'],
    description:
      'Direct Preference Optimization training on chosen/rejected preference pairs mined in the LLM Teaching Studio.',
    recommendedJobType: 'CustomContainerTrainingJob',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    code: `"""Vertex AI Custom Training Script: Direct Preference Optimization (DPO) from Teacher-Student Pairs."""
import argparse
import os
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--dataset_uri", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=os.environ.get("AIP_MODEL_DIR", "./outputs"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--dpo_beta", type=float, default=0.1)
    parser.add_argument("--lr_scheduler", type=str, default="cosine")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # Expects JSONL with {prompt, chosen, rejected} produced by Teaching Studio
    dataset = load_dataset("json", data_files={"train": args.dataset_uri}, split="train")

    peft_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )

    training_args = DPOConfig(
        output_dir="/tmp/dpo_checkpoints",
        beta=args.dpo_beta,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler,
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Exported DPO-aligned model to {args.output_dir}")


if __name__ == "__main__":
    main()
`,
  },
  {
    id: 'cot-teacher-distillation',
    name: 'Teacher-Student CoT Rationale Distillation SFT',
    category: 'Distillation',
    framework: 'PyTorch 2.4 · TRL SFTTrainer · Rationale Masking',
    compatibleModels: ['gemma-2-2b-it', 'gemma-2-9b-it', 'llama-3.1-8b-instruct'],
    description:
      'Transfers step-by-step <reasoning> traces and teacher-verified answers from a frontier Teacher LLM into a compact Student LLM.',
    recommendedJobType: 'CustomContainerTrainingJob',
    defaultContainerUri: 'us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest',
    code: `"""Vertex AI Custom Training Script: Teacher-Student Chain-of-Thought Rationale Distillation."""
import argparse
import os
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer


def format_distillation_example(row: dict) -> dict:
    return {
        "text": (
            f"<start_of_turn>user\\n{row['input_text']}<end_of_turn>\\n"
            f"<start_of_turn>model\\n{row['output_text']}<end_of_turn>"
        )
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--dataset_uri", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=os.environ.get("AIP_MODEL_DIR", "./outputs"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1.5e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--max_seq_length", type=int, default=3072)
    parser.add_argument("--lr_scheduler", type=str, default="cosine")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_rank * 2,
            target_modules="all-linear",
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
        ),
    )

    raw_ds = load_dataset("json", data_files={"train": args.dataset_uri}, split="train")
    dataset = raw_ds.map(format_distillation_example)

    # Train strictly on teacher reasoning + student target completion tokens
    collator = DataCollatorForCompletionOnlyLM(
        response_template="<start_of_turn>model\\n",
        tokenizer=tokenizer,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        data_collator=collator,
        max_seq_length=args.max_seq_length,
        args=TrainingArguments(
            output_dir="/tmp/distill_ckpt",
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=2,
            learning_rate=args.learning_rate,
            lr_scheduler_type=args.lr_scheduler,
            warmup_ratio=0.06,
            bf16=True,
            logging_steps=5,
            save_strategy="epoch",
        ),
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Exported distilled student model to {args.output_dir}")


if __name__ == "__main__":
    main()
`,
  },
];

export function generateVertexPythonSdkSnippet(config: TrainingJobConfig): string {
  const isPythonPkg = config.jobType === 'CustomPythonPackageTrainingJob';
  const argsList = [
    `"--base_model=${config.baseModel}"`,
    `"--objective=${config.trainingObjective || 'SFT'}"`,
    `"--dataset_uri=${config.datasetUri}"`,
    `"--output_dir=${config.outputModelUri}"`,
    `"--epochs=${config.hyperparameters.epochs}"`,
    `"--learning_rate=${config.hyperparameters.learningRate}"`,
    `"--batch_size=${config.hyperparameters.batchSize}"`,
  ];

  if (config.hyperparameters.lrScheduler) {
    argsList.push(`"--lr_scheduler=${config.hyperparameters.lrScheduler}"`);
  }
  if (config.trainingObjective === 'DPO' && config.hyperparameters.dpoBeta) {
    argsList.push(`"--dpo_beta=${config.hyperparameters.dpoBeta}"`);
  }
  if (config.hyperparameters.maxSeqLength) {
    argsList.push(`"--max_seq_length=${config.hyperparameters.maxSeqLength}"`);
  }

  if (isPythonPkg) {
    return `from google.cloud import aiplatform

aiplatform.init(
    project="${config.projectId}",
    location="${config.region}",
    staging_bucket="${config.outputModelUri}",
)

job = aiplatform.CustomPythonPackageTrainingJob(
    display_name="${config.displayName}",
    python_package_gcs_uri="${config.pythonPackageUri || 'gs://your-bucket/packages/trainer-0.1.tar.gz'}",
    python_module_name="${config.pythonModuleName || 'trainer.task'}",
    container_uri="${config.containerImageUri}",
)

model = job.run(
    args=[
        ${argsList.join(',\n        ')}
    ],
    replica_count=1,
    machine_type="${config.machineType}",
    accelerator_type="${config.acceleratorType}",
    accelerator_count=${config.acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED' ? 0 : config.acceleratorCount},
    sync=False,
)
`;
  }

  return `from google.cloud import aiplatform

aiplatform.init(
    project="${config.projectId}",
    location="${config.region}",
    staging_bucket="${config.outputModelUri}",
)

job = aiplatform.CustomContainerTrainingJob(
    display_name="${config.displayName}",
    container_uri="${config.containerImageUri}",
)

model = job.run(
    args=[
        ${argsList.join(',\n        ')}
    ],
    replica_count=1,
    machine_type="${config.machineType}",
    accelerator_type="${config.acceleratorType}",
    accelerator_count=${config.acceleratorType === 'ACCELERATOR_TYPE_UNSPECIFIED' ? 0 : config.acceleratorCount},
    sync=False,
)
`;
}
