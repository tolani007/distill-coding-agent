# distill-coding-agent (Stages 2 to 4: Distillation, Fair Harness, and Multi GPU AsyncGRPO)

I built this repository to train **`eigentiki`** (`Gemma 2 9B`) from a supervised base checkpoint into a multi turn software engineering and headless 3D Blender `4.2.3 LTS` (`bpy`) coding agent.

In Stage 1 ([sft-coding-agent](https://github.com/tolani007/sft-coding-agent)), I trained **`focustiki/eigentiki`** on `6,238` multi turn coding traces (`0 / 25` multi file repo bug repair, `107 / 164` = `65.24%` HumanEval `pass@1`). Across Stages 2, 2.5, 3, and 4 in this repository, I added cross tokenizer distillation, a strict read only `tests/` coding harness, and two GPU asynchronous Group Relative Policy Optimization (`AsyncGRPO`) with `vLLM` runtime multi LoRA hot swapping, `safeagents` tool safety checks, headless Blender `4.2.3 LTS` verification, and exact QR SVD LoRA task vector merging.

## Live Visual Teaching Dashboard and Published Checkpoints

* **Live Visual Teaching Stream (Modal):** https://tolani007--eigentiki-v4-live-stream-dashboard.us-east.modal.run
* **Stage 4 SWE Specialist (`eigentiki-v4-pi`):** https://huggingface.co/focustiki/eigentiki-v4-pi
* **Stage 4 SWE + Headless Blender 4.2 Agent (`eigentiki-v4-blender`):** https://huggingface.co/focustiki/eigentiki-v4-blender
* **Stage 3 Single Turn Patch GRPO (`eigentiki-v3`):** https://huggingface.co/focustiki/eigentiki-v3
* **Stage 2.5 Execution Verified Distill (`eigentiki-v2`):** https://huggingface.co/focustiki/eigentiki-v2
* **Stage 2 Distillation Dataset:** https://huggingface.co/datasets/focustiki/distill-coding-agent-mix
* **Stage 1 SFT Checkpoint (`eigentiki`):** https://huggingface.co/focustiki/eigentiki

## How Stage 4 Works in Plain English

1. **Fair Read Only Test Harness (`scripts/run_repo_benchmark.py` and `harbor_grpo/atif_eigentiki.py`):**
   I lock every `tests/` folder as read only and run `safeagents` checks before any tool runs. If the agent tries to edit a test file, exit early, or call the internet, my harness blocks the tool call and assigns `0.0` reward. I also include the clean file list in the initial prompt and repair minor JSON quote or regex backslash slips automatically.
2. **Two GPU `vLLM` + `PyTorch` `AsyncGRPO` Split (`harbor_grpo/modal_async_grpo.py` and `harbor_grpo/vllm_lora_worker.py`):**
   I run two `80 GB` to `141 GB` data center GPUs (`H100` / `H200`) inside one `16` vCPU container. Physical GPU 0 runs `vLLM 0.23.0` with `PunicaWrapperGPU` multi LoRA CUDA graphs (`541+ tok/s`) to sample `8` multi turn coding rollouts per task in parallel. Physical GPU 1 computes token masked clipped GRPO updates (`clip_eps=0.20`, `beta_kl=0.03` anchored to `focustiki/eigentiki-v3`) on assistant `<think>` and `<tool_call>` tokens only, then hot swaps fresh LoRA weights straight into GPU 0 through `/dev/shm` in under `0.25` seconds.
3. **Difficulty Variance Screening (`harbor_grpo/screen_difficulty.py`):**
   Following `UltraTerminal`, I keep rollout groups in the `1/8` to `7/8` pass band where some attempts pass and some fail. That gives every gradient update clear winners and clear losers instead of zero variance `0/8` or `8/8` noise.
4. **Headless Blender `4.2.3 LTS` (`bpy`) 3D Engineering (`harbor_grpo/blender/`):**
   I built `150` training tasks (`benchmarks/blender_train_tasks.json`) and `30` zero leakage held out evaluation tasks (`benchmarks/blender_bench_30.json`) across five 3D families: `bmesh_geometry`, `hierarchy_constraints`, `shader_nodes`, `camera_render`, and `asset_export`. Every rollout runs real headless `blender --background -noaudio -t 2` and streams live `256x256` Cycles PNG renders to the visual dashboard.
5. **Exact QR Factored Rank 32 SVD Task Vector Merging (`harbor_grpo/svd_lora_merge_eval.py`):**
   I combine complementary `r=32, alpha=64` `AsyncGRPO` adapters in `float32` using exact `[96, 96]` QR factored Eckart Young SVD (`Model Soups` / `Task Arithmetic`) and select the Pareto optimal checkpoints on GPU.

## Full Stage 1 to Stage 4 Verified Benchmark Progression

| Model / Checkpoint | Strict 25 Repo Suite (Read Only `tests/`) | SWE Dev (`10` Repos) | `BlenderBench 30` (Blender `4.2.3 LTS`) | Valid Tool JSON | HumanEval `pass@1` (`164`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `focustiki/eigentiki` (Stage 1 SFT) | `0 / 25` (`0.0%`) | N/A | N/A | `73.1%` | `107 / 164` (`65.24%`) |
| `focustiki/eigentiki-v2` (Stage 2.5 Verified Distill) | `3 / 25` (non readonly) | `8 / 10` (non readonly) | N/A | `93.5%` | `111 / 164` (`67.68%`) |
| `focustiki/eigentiki-v3` (Stage 3, Pre R1 Guard) | `4 / 25` (non readonly) | N/A | N/A | `88.5%` | `112 / 164` (`68.29%`) |
| `focustiki/eigentiki-v3` (Strict R1 Read Only Baseline) | `2 / 25` (`8.0%`) | `6 / 10` (`60.0%`) | `8 / 30` (`26.7%`, `bmesh 0/6`) | `100.0%` | `112 / 164` (`68.29%`) |
| Stage 4.5 Warmstart + `AsyncGRPO` (`24` Steps, 5 3D Families) | `0 / 25` (`0.0%`) | N/A | `12 / 30` (`40.0%`, **`hierarchy 6/6`**) | `95.4%` | `104 / 164` (`63.41%`) |
| QR SVD 3 Way Ablation (`0.20*v3 + 0.45*r1_bl + 0.35*s45_bl`) | **`4 / 25` (`16.0%`)** | N/A | `10 / 30` (`33.3%`, 3 families) | `98.5%` | `105 / 164` (`64.02%`) |
| **`focustiki/eigentiki-v4-pi`** (`svd_50v3_50r1pi`, Published) | **`3 / 25` (`12.0%`, `+50%` rel)** | **`9 / 10` (`90.0%`)** | SWE Specialist | **`100.0%`** | `106 / 164` (`64.63%`) |
| **`focustiki/eigentiki-v4-blender`** (`r1_pure_grpo_blender`, Published) | **`3 / 25` (`12.0%`, `+50%` rel)** | N/A | **`13 / 30` (`43.3%`)** / `12 / 30` greedy (**`bmesh 6/6`**, **`export 6/6`**) | `98.2%` | **`108 / 164` (`65.85%`)** |

## Repository Layout

* `scripts/run_repo_benchmark.py`: Sandboxed multi turn `pytest` and headless Blender `4.2.3 LTS` tool runner (`bash`, `read`, `write`, `edit`) with read only `tests/` protection, two pass JSON repair, `temperature=0.4` loop breaker, and process group timeout cleanup.
* `harbor_grpo/atif_eigentiki.py`: `safeagents` tool safety filter and `atif-scan` ATIF trajectory audit plugin.
* `harbor_grpo/blender/Dockerfile.blender` & `harbor_grpo/blender/build_blender_tasks.py`: Reproducible headless Blender `4.2.3 LTS` container spec and zero leakage generator for `150` 3D training tasks plus `BlenderBench 30`.
* `harbor_grpo/convert_to_harbor.py`: Converts all `310` SWE and Blender tasks into `Harbor` (`task.toml`, `instruction.md`, `Dockerfile`, `workspace/`, `tests/`) bundles.
* `harbor_grpo/screen_difficulty.py`: `UltraTerminal` group pass rate screener (`1/8` to `7/8`) and group normalized advantage computation.
* `harbor_grpo/vllm_lora_worker.py`: Dedicated GPU 0 `vLLM` (`PunicaWrapperGPU`) multi LoRA HTTP rollout worker with `/dev/shm` zero downtime adapter hot swapping.
* `harbor_grpo/modal_async_grpo.py`: Two GPU (`2x H100` / `2x H200`) live streamed `AsyncGRPO` trainer on Modal.
* `harbor_grpo/async_grpo_eigentiki.py` & `harbor_grpo/launcher_hf_jobs.sh`: Official Hugging Face `TRL` `HarnessAsyncGRPOTrainer` + `openenv harbor serve` + `hf jobs run --flavor h200x2` launcher.
* `harbor_grpo/warmstart_trajectories.py`: Zero leakage train split trajectory builder for 5 family 3D warmstart experiments.
* `harbor_grpo/svd_lora_merge_eval.py`: Exact `[96, 96]` QR factored rank 32 SVD LoRA task vector merger and `vLLM` Pareto selector.
* `harbor_grpo/plain_narrator.py` & `harbor_grpo/live_stream_dashboard.py`: ASD STE100 plain English live narrator and deployed Modal visual teaching dashboard.
* `harbor_grpo/run_faang_eval_matrix.py`: Continuous batching `vLLM` evaluator across `Strict 25 Repo`, `SWE Dev 10`, `BlenderBench 30`, and `HumanEval (164)`.
* `notebooks/stage2_distillation.ipynb`, `notebooks/stage3_grpo_rl.ipynb`, `notebooks/eval_stage2.ipynb`: T4 ready Colab notebooks covering Stage 2.5 distillation, Stage 3 patch GRPO, and SHA tracked evaluation (including `eigentiki-v4-pi` and `eigentiki-v4-blender`).
* `tests/test_stage2_pipeline.py`: `26` unit and acceptance tests covering dataset zero leakage, R1 fair harness guards, `safeagents`, `Harbor` bundle export, process group timeout safety, assistant token masking, and ASD STE100 plain text sanitization.

## Quick Verification and Launch Commands

```bash
# 1. Run all 26 unit and acceptance tests locally
python3 -m pytest -v

# 2. Verify all 25 held out SWE repositories (0/25 buggy -> 25/25 gold patched)
python3 scripts/run_repo_benchmark.py --verify-suite

# 3. Run the 2 GPU live streamed AsyncGRPO pipeline on Modal
modal run harbor_grpo/modal_async_grpo.py

# 4. Run QR SVD LoRA task vector merging and Pareto checkpoint selection on Modal
modal run harbor_grpo/svd_lora_merge_eval.py

# 5. Dry run the Hugging Face Jobs 2x H200 Harbor + TRL launcher
bash harbor_grpo/launcher_hf_jobs.sh --dry-run
```
