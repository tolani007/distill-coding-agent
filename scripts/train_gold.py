#!/usr/bin/env python3
"""Stage 2 cross-tokenizer distillation with TRL GOLDTrainer.

Distills cocoa-org/Mocha-Coder-32B (Qwen 2.5 32B coding agent) into
focustiki/eigentiki (Gemma 2 9B Stage 1 coding agent) across Off-Policy,
Hybrid, and On-Policy GOLD configurations.
"""

import argparse
import gc
import json
import os
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl.experimental.gold import GOLDConfig, GOLDTrainer

CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ '<|im_start|>system\n' + (message['content'] | trim) + '<|im_end|>\n' }}"
    "{% elif message['role'] == 'user' %}"
    "{{ '<|im_start|>user\n' + (message['content'] | trim) + '<|im_end|>\n' }}"
    "{% elif message['role'] == 'tool' %}"
    "{{ '<|im_start|>user\n<tool_response>\n' + (message['content'] | trim) + '\n</tool_response><|im_end|>\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ '<|im_start|>assistant\n' + (message['content'] | trim) + '<|im_end|>\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def load_student_and_tokenizer(cfg: dict, student_4bit: bool):
    """Load Stage 1 eigentiki tokenizer and continue training Stage 1 LoRA directly on Gemma 2 9B.

    Continuing directly on the Stage 1 PeftModel ensures the saved Stage 2 checkpoint
    is a single standalone LoRA adapter compatible with standard google/gemma-2-9b-it.
    """
    stage1_repo = cfg["student"]["stage1_adapter"]
    base_repo = cfg["student"]["base_model"]

    tokenizer = AutoTokenizer.from_pretrained(stage1_repo)
    tokenizer.chat_template = CHAT_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs = {
        "dtype": torch.bfloat16,
        "device_map": {"": 0},
        "attn_implementation": "eager",
    }
    if student_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    base_model = AutoModelForCausalLM.from_pretrained(base_repo, **model_kwargs)
    base_model.enable_input_require_grads()
    student = PeftModel.from_pretrained(base_model, stage1_repo, is_trainable=True)
    student.enable_input_require_grads()
    return student, tokenizer, None


def build_teacher_kwargs(cfg: dict) -> dict:
    kwargs = {
        "dtype": torch.bfloat16,
        "device_map": {"": 0},
    }
    if cfg["teacher"].get("load_in_4bit", True):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg["teacher"].get("quant_type", "nf4"),
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    return kwargs


def load_teacher_once(cfg: dict):
    """Instantiate the frozen 32B teacher once so all sweep runs share it in GPU memory."""
    print(f"Loading frozen teacher model: {cfg['teacher']['model_name']} ...")
    teacher = AutoModelForCausalLM.from_pretrained(
        cfg["teacher"]["model_name"],
        **build_teacher_kwargs(cfg),
    ).eval()
    return teacher


def run_single_config(cfg: dict, run_cfg: dict, teacher_model, train_ds, eval_ds, student_4bit: bool, use_wandb: bool):
    run_name = run_cfg["name"]
    out_dir = Path(cfg["output"]["checkpoint_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if use_wandb:
        import wandb

        wandb.init(
            project=cfg["tracking"]["project"],
            name=run_name,
            config={**cfg["distillation"], **run_cfg},
            reinit=True,
        )

    student_model, student_tokenizer, peft_cfg = load_student_and_tokenizer(cfg, student_4bit=student_4bit)
    distill_cfg = cfg["distillation"]

    gold_args = GOLDConfig(
        output_dir=str(out_dir),
        lmbda=float(run_cfg["lmbda"]),
        beta=float(run_cfg["beta"]),
        learning_rate=float(run_cfg["learning_rate"]),
        max_steps=int(run_cfg["max_steps"]),
        per_device_train_batch_size=int(run_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(run_cfg["gradient_accumulation_steps"]),
        max_length=int(distill_cfg["max_length"]),
        max_completion_length=int(distill_cfg["max_completion_length"]),
        packing=False,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        lr_scheduler_type="cosine",
        warmup_steps=15,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="no",
        report_to="wandb" if use_wandb else "none",
        run_name=run_name,
        teacher_tokenizer_name_or_path=cfg["teacher"]["tokenizer_name"],
        use_uld_loss=bool(distill_cfg["use_uld_loss"]),
        uld_use_hybrid_loss=bool(distill_cfg["uld_use_hybrid_loss"]),
        uld_crossentropy_weight=float(distill_cfg["uld_crossentropy_weight"]),
        uld_distillation_weight=float(distill_cfg["uld_distillation_weight"]),
        uld_student_temperature=float(distill_cfg["uld_student_temperature"]),
        uld_teacher_temperature=float(distill_cfg["uld_teacher_temperature"]),
    )

    trainer = GOLDTrainer(
        model=student_model,
        teacher_model=teacher_model,
        processing_class=student_tokenizer,
        args=gold_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_cfg,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    student_tokenizer.save_pretrained(str(adapter_dir))

    train_loss = train_result.training_loss
    if train_loss is None:
        losses = [x["loss"] for x in trainer.state.log_history if "loss" in x]
        train_loss = sum(losses) / len(losses) if losses else 0.0

    summary = {
        "name": run_name,
        "lmbda": run_cfg["lmbda"],
        "beta": run_cfg["beta"],
        "learning_rate": run_cfg["learning_rate"],
        "max_steps": run_cfg["max_steps"],
        "train_loss": float(train_loss),
        "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
        "adapter_dir": str(adapter_dir),
    }

    if use_wandb:
        import wandb

        wandb.finish()

    del trainer, student_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Stage 2 GOLD distillation experiments.")
    parser.add_argument("--config", default="configs/stage2_gold.yaml")
    parser.add_argument("--run", default="all", help="Run name from sweep list, or 'all'")
    parser.add_argument("--student-4bit", action="store_true", help="Load student in 4-bit for 40GB GPUs")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ds_repo = cfg["data"]["output_hub_dataset"]
    train_ds = load_dataset(ds_repo, split="train")
    eval_ds = load_dataset(ds_repo, split="test")

    use_wandb = (not args.no_wandb) and bool(os.environ.get("WANDB_API_KEY"))
    selected = [r for r in cfg["sweep"] if args.run in ("all", r["name"])]
    if not selected:
        raise ValueError(f"No sweep config matched --run={args.run}")

    teacher_model = load_teacher_once(cfg)
    results = []
    for run_cfg in selected:
        print(f"\n=== Starting {run_cfg['name']} (lmbda={run_cfg['lmbda']}, beta={run_cfg['beta']}) ===")
        res = run_single_config(cfg, run_cfg, teacher_model, train_ds, eval_ds, args.student_4bit, use_wandb)
        results.append(res)
        print("Finished run:", json.dumps(res, indent=2))

    Path(cfg["output"]["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    log_path = Path(cfg["output"]["checkpoint_dir"]) / "sweep_log.json"
    log_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved sweep summary to {log_path}")


if __name__ == "__main__":
    main()
