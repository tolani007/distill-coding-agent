# distill-coding-agent (Stage 2: Cross-Tokenizer Distillation)

I built this repository as **Stage 2** of my open-source coding agent training series. In Stage 1 ([sft-coding-agent](https://github.com/tolani007/sft-coding-agent)), I trained **`focustiki/eigentiki`** (`Gemma 2 9B`) with Supervised Fine-Tuning (SFT) and exact `-100` completion-only loss masking on `6,238` multi-turn coding traces (`0.4379` eval loss, `65.24%` HumanEval `pass@1` with `0.0%` skill loss).

In **Stage 2**, I transfer long-horizon repository bug-fixing instincts and competitive Python coding skills from **`cocoa-org/Mocha-Coder-32B`** (`62.6%` SWE-bench Verified, `Qwen2ForCausalLM` 32B) into **`focustiki/eigentiki`** (`Gemma 2 9B`) using **General Online Logit Distillation (`GOLDTrainer`)** in Hugging Face TRL.

## Key Engineering Solutions in Stage 2

1. **Cross-Tokenizer Hybrid ULD Distillation (`GOLDTrainer`):**
   `Mocha-Coder-32B` uses the Qwen 2.5 tokenizer (`152,064` tokens), while `focustiki/eigentiki` uses Gemma 2 (`256,000` tokens). Standard `GKDTrainer` fails across mismatched vocabularies. I use TRL's `GOLDTrainer` (`use_uld_loss=True`, `uld_use_hybrid_loss=True`, `packing=False`) to align UTF-8 character spans across Qwen and Gemma tokenizers, combining Jensen-Shannon Divergence on shared tokens with Universal Logit Distillation on split tokens.
2. **Decision-Step Prefix Unrolling (`scripts/build_distill_dataset.py`):**
   Passing raw multi-turn `messages` directly into `GOLDTrainer` slices `assistant_indices[-1]` and silently drops all intermediate `<tool_call>` turns. My dataset builder unrolls multi-turn traces into explicit `(prompt, completion)` decision steps at every tool call and post-error recovery turn.
3. **Leak-Checked 80/20 Task Blend (`focustiki/distill-coding-agent-mix`):**
   I blend **80% long-horizon multi-turn agent decision steps** (`4,800` train / `480` eval) with **20% single-turn Python coding problems** (`1,200` train / `120` eval, filtered for zero overlap against all 164 HumanEval problems and all 25 repo benchmark tasks).
4. **Dual Scoreboard (`notebooks/eval_stage2.ipynb`):**
   Single-turn HumanEval alone cannot measure multi-turn repository skills. I evaluate Base Gemma 2, Stage 1 `focustiki/eigentiki`, and Stage 2 `focustiki/eigentiki-v2` on **both** a **25-task Multi-Turn Python Repo Bug-Fix Benchmark** (up to 10 real `bash`, `read`, `write`, and `edit` turns verified by `pytest`) and full **164-problem HumanEval (`pass@1`)**.

## Project Links

* **Stage 2 Distilled Model:** https://huggingface.co/focustiki/eigentiki-v2
* **Stage 2 Distillation Dataset:** https://huggingface.co/datasets/focustiki/distill-coding-agent-mix
* **Stage 1 SFT Model:** https://huggingface.co/focustiki/eigentiki
* **Stage 1 Repository:** https://github.com/tolani007/sft-coding-agent

## Repository Layout

* `configs/stage2_gold.yaml`: Student, teacher, LoRA, Hybrid ULD, and 3-run sweep settings.
* `scripts/build_distill_dataset.py`: Unrolls multi-turn agent steps, filters 20% Python tasks for zero benchmark leakage, and uploads Parquet splits to Hugging Face Hub.
* `scripts/verify_alignment.py`: Verifies student and teacher chat rendering, byte-span alignment, and vocabulary overlap on CPU before GPU runs.
* `scripts/train_gold.py`: Standalone CLI script for Off-Policy (`lmbda=0.0`), Hybrid (`lmbda=0.5`), and On-Policy (`lmbda=1.0`) `GOLDTrainer` runs.
* `scripts/run_repo_benchmark.py`: Sandboxed multi-turn `pytest` repository evaluator (`bash`, `read`, `write`, `edit`).
* `benchmarks/repo_tasks.json`: 25 self-contained multi-file Python bug-fixing repositories with `pytest` test suites.
* `notebooks/stage2_distillation.ipynb`: One-click Google Colab Pro G4 (95 GB VRAM) 3-run distillation sweep and Hub upload.
* `notebooks/eval_stage2.ipynb`: 3-way Dual Benchmark comparing Base Gemma 2, Stage 1 `eigentiki`, and Stage 2 `eigentiki-v2`.

## Stage 2 Benchmark Results

| Model | Multi-Turn Repo Bug-Fix (`25` Repos, `pytest`) | HumanEval `pass@1` (`164` Problems) | Tool Format JSON Rate |
|---|---|---|---|
| `unsloth/gemma-2-9b-it-bnb-4bit` (Base) | Pending GPU eval | `65.24%` (`107 / 164`) | `100.0%` (`5 / 5`) |
| `focustiki/eigentiki` (Stage 1 SFT) | Pending GPU eval | `65.24%` (`107 / 164`) | `100.0%` (`5 / 5`) |
| `focustiki/eigentiki-v2` (Stage 2 GOLD) | Pending GPU eval | Pending GPU eval | Pending GPU eval |

## Quick Start on Google Colab (Works on 15 GiB T4, L4, A100, or G4)

1. Open `notebooks/stage2_distillation.ipynb` in Google Colab:
   * **On a 15 GiB T4 or 22.5 GiB L4:** Automatically runs **Time-Multiplexed Two-Phase Distillation** (`focustiki/eigentiki` collects live on-policy states and frees VRAM, `unsloth/Qwen2.5-Coder-14B-Instruct-bnb-4bit` generates AST/JSON-verified off-policy and on-policy teacher targets and frees VRAM, then Unsloth QLoRA runs all 3 sweep configs under `10.2 GiB` peak VRAM).
   * **On a 40/80 GiB A100 or 95 GiB G4:** Automatically runs live two-model `GOLDTrainer` (`cocoa-org/Mocha-Coder-32B` + `focustiki/eigentiki`).
2. Add `HF_TOKEN` and `WANDB_API_KEY` to Colab Secrets and click **Run all** to execute the 3-run sweep and push the winning adapter to `focustiki/eigentiki-v2`.
3. Open `notebooks/eval_stage2.ipynb` (also T4-safe in `~6.2 GiB VRAM`) to run the 25-task Multi-Turn Repo Bug-Fix Benchmark and 164-problem HumanEval across Base, Stage 1, and Stage 2.
