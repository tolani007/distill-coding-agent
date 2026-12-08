# distill-coding-agent (Stages 2 to 5: Distillation, Fair Harness, Multi GPU AsyncGRPO, Blender 4.2 LTS, and SWE bench Verified)

I built this repository to train **`eigentiki`** (`Gemma 2 9B`) from a supervised checkpoint into two specialized multi turn coding agents:
1. **`focustiki/eigentiki-v4-pi`:** My large repository Python SWE specialist (**`12.50%` = `2 / 16` on gold verified containerized `princeton-nlp/SWE-bench_Verified`**, **`2.0x`** `eigentiki-v3`, `98.9%` valid tool JSON; **`9 / 10` = `90.0%` on Strict SWE Dev**; **`3 / 25` = `12.0%` on Strict 25 Repo** with `100.0%` valid tool JSON).
2. **`focustiki/eigentiki-v5-blender`:** My five family headless Blender `4.2.3 LTS` (`bpy`) 3D and modular Python SWE agent (**`30 / 30` = `100.0%` across all five 3D families on held out `BlenderBench 30`**, **`4 / 25` = `16.0%` on Strict 25 Repo** (`2.0x` strict `eigentiki-v3`), and **`107 / 164` = `65.24%` on HumanEval**, with **`100.0%` valid tool JSON** across all three suites).

## Live Visual Teaching Dashboard, Interactive ZeroGPU Studio, and Published Checkpoints

* **Interactive ZeroGPU 3D Blender + SWE Browser Studio:** https://huggingface.co/spaces/focustiki/eigentiki-v5-studio
* **Live Visual Teaching Stream (Modal):** https://tolani007--eigentiki-v4-live-stream-dashboard.us-east.modal.run
* **Stage 5 Five Family Blender 4.2 + SWE Agent (`eigentiki-v5-blender`):** https://huggingface.co/focustiki/eigentiki-v5-blender
* **Stage 4 SWE Specialist Evaluated on `SWE bench Verified` (`eigentiki-v4-pi`):** https://huggingface.co/focustiki/eigentiki-v4-pi
* **Stage 4 Cold Start SWE + Blender Agent (`eigentiki-v4-blender`):** https://huggingface.co/focustiki/eigentiki-v4-blender
* **Stage 3 Single Turn Patch GRPO (`eigentiki-v3`):** https://huggingface.co/focustiki/eigentiki-v3
* **Stage 2.5 Execution Verified Distill (`eigentiki-v2`):** https://huggingface.co/focustiki/eigentiki-v2
* **Stage 2 Distillation Dataset:** https://huggingface.co/datasets/focustiki/distill-coding-agent-mix
* **Stage 1 SFT Checkpoint (`eigentiki`, [sft-coding-agent](https://github.com/tolani007/sft-coding-agent)):** https://huggingface.co/focustiki/eigentiki

## Full Stage 1 to Stage 5 Verified Benchmark Progression

| Model / Checkpoint | Strict 25 Repo (Read Only `tests/`) | `SWE bench Verified` (`16` Gold Containers, BM25 RepoMap) | `BlenderBench 30` (Blender `4.2.3 LTS`) | Valid Tool JSON | HumanEval `pass@1` (`164`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `focustiki/eigentiki` (Stage 1 SFT) | `0 / 25` (`0.0%`) | N/A | N/A | `73.1%` | `107 / 164` (`65.24%`) |
| `focustiki/eigentiki-v2` (Stage 2.5 Distill) | `3 / 25` (non readonly) | N/A | N/A | `93.5%` | `111 / 164` (`67.68%`) |
| `focustiki/eigentiki-v3` (Strict R1 Baseline) | `2 / 25` (`8.0%`) | `1 / 16` (`6.25%`) | `8 / 30` (`26.7%`) | `100.0%` (`90.7%` SWE bench) | `112 / 164` (`68.29%`) |
| **`focustiki/eigentiki-v4-pi`** (Stage 4 SWE Specialist) | **`3 / 25` (`12.0%`, `9/10` dev)** | **`2 / 16` (`12.50%`, `2.0x` v3)** | SWE Specialist | **`100.0%` (`98.9%` SWE bench)** | `106 / 164` (`64.63%`) |
| `focustiki/eigentiki-v4-blender` (Stage 4 Cold Start RL) | `3 / 25` (`12.0%`) | N/A | `13 / 30` (`43.3%`, `bmesh 6/6`) | `98.2%` | `108 / 164` (`65.85%`) |
| Stage 5 Round 1 (Per Family 3D Curriculum + SVD) | **`4 / 25` (`16.0%`)** | `0 / 16` (blind shell) | `20 / 30` (`66.7%`, `shader 6/6`, `hierarchy 6/6`) | `93.3%` | `107 / 164` (`65.24%`) |
| **`focustiki/eigentiki-v5-blender`** (Stage 5.5 Full 5 Family GRPO) | **`4 / 25` (`16.0%`, `2.0x` v3)** | `0 / 16` (3D specialist) | **`30 / 30` (`100.0%`, `6/6` all 5 families)** | **`100.0%`** | **`107 / 164` (`65.24%`)** |

### Five Family `BlenderBench 30` Progression (Base `Gemma 2 9B` vs `eigentiki-v3` vs `v4-blender` vs `v5-blender`)

| Headless Blender `4.2.3 LTS` 3D Family | Base `unsloth/gemma-2-9b-it` (No LoRA) | `eigentiki-v3` (Pre RL) | `eigentiki-v4-blender` (Stage 4) | Stage 5 Round 1 | **`eigentiki-v5-blender` (Stage 5.5 Final)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `bmesh_geometry` (baked vertex extents + unit scale) | `0 / 6` (`0.0%`) | `0 / 6` (`0.0%`) | **`6 / 6` (`100.0%`)** | `2 / 6` (`33.3%`) | **`6 / 6` (`100.0%`)** |
| `hierarchy_constraints` (collections, parenting, `TRACK_TO`) | `0 / 6` (`0.0%`) | `2 / 6` (`33.3%`) | `1 / 6` (`16.7%`) | **`6 / 6` (`100.0%`)** | **`6 / 6` (`100.0%`)** |
| `shader_nodes` (`Noise -> ColorRamp -> Principled BSDF`) | `0 / 6` (`0.0%`) | `0 / 6` (`0.0%`) | `0 / 6` (`0.0%`) | **`6 / 6` (`100.0%`)** | **`6 / 6` (`100.0%`)** |
| `camera_render` (`256x256` Cycles studio framing & lighting) | `0 / 6` (`0.0%`) | `0 / 6` (`0.0%`) | `0 / 6` (`0.0%`) | `0 / 6` (`0.0%`) | **`6 / 6` (`100.0%`)** |
| `asset_export` (`.obj` round trip geometry verification) | `0 / 6` (`0.0%`) | `6 / 6` (`100.0%`) | **`6 / 6` (`100.0%`)** | **`6 / 6` (`100.0%`)** | **`6 / 6` (`100.0%`)** |
| **Total Held Out `BlenderBench 30` Score** | **`0 / 30` (`0.0%`)** | **`8 / 30` (`26.7%`)** | **`13 / 30` (`43.3%`)** | **`20 / 30` (`66.7%`)** | **`30 / 30` (`100.0%`)** |

## Key Engineering Solutions Across Stages 4 and 5

1. **Fair Read Only `tests/` Harness and `safeagents` Guard (`scripts/run_repo_benchmark.py`, `harbor_grpo/atif_eigentiki.py`):**
   I block every `edit`, `write`, or shell redirection targeting `tests/`, block forced `sys.exit(0)` hooks, and assign `0.0` reward to blocked rollouts (`13,000+` live tool calls inspected across cloud runs). I also run every subprocess in its own process group (`os.killpg`) with `CUDA_VISIBLE_DEVICES=""` so parallel headless Blender `4.2.3 LTS` Cycles renders never contend with `vLLM` or `PyTorch` GPU contexts (`0` NVIDIA `Xid 109` stalls).
2. **Two GPU `vLLM` + `PyTorch` `AsyncGRPO` Engine (`harbor_grpo/vllm_lora_worker.py`, `harbor_grpo/modal_async_grpo.py`):**
   Physical GPU 0 runs `vLLM 0.23.0` with `PunicaWrapperGPU` multi LoRA CUDA graphs (`541+ tok/s`) to sample `8` multi turn rollouts per task. Physical GPU 1 runs token masked clipped GRPO (`clip_eps=0.20`, `beta_kl=0.03..0.05`) on assistant `<think>` and `<tool_call>` tokens only, then hot swaps updated LoRA weights into GPU 0 via `/dev/shm` in `<0.25s`.
3. **Dedicated Per Family Stage 5 Curriculum (`harbor_grpo/modal_stage5_curriculum.py`, `harbor_grpo/modal_stage5_refinement.py`):**
   Giving `shader_nodes`, `camera_render` (compact surgical `edit` trajectories), `hierarchy_constraints`, and `bmesh_geometry` dedicated per family rollout blocks prevented easy `8/8` `.obj` tasks from starving harder 3D APIs and proved that joint online `AsyncGRPO` (`30 / 30`) outperforms linear SVD weight averaging (`14 / 30`) by `+53.3` percentage points on procedural 3D code.
4. **Gold Verified Containerized `SWE bench Verified` Harbor Evaluator (`harbor_grpo/eval_swebench_verified.py`):**
   I evaluate models on official `princeton-nlp/SWE-bench_Verified` git repositories stripped of `.git` history, admitted only after passing a two check container gate (`0 / 16` unpatched -> `16 / 16` human PR gold patched), paired with a zero leakage Okapi BM25 workspace RepoMap and line range `read(path, start_line, end_line)` tool.

## Quick Verification and Launch Commands

```bash
# 1. Run all 30 local unit, safety, curriculum, and zero leakage tests
python3 -m pytest -v

# 2. Verify all 25 held out SWE repositories (0/25 buggy -> 25/25 gold patched)
python3 scripts/run_repo_benchmark.py --verify-suite

# 3. Run Stage 5 dedicated 5 family AsyncGRPO curriculum + SWE bench Verified on Modal
modal run harbor_grpo/modal_stage5_curriculum.py

# 4. Run Stage 5.5 30/30 5 family polish + BM25 RepoMap SWE bench Verified on Modal
modal run harbor_grpo/modal_stage5_refinement.py

# 5. Compare Base Gemma 2 9B (0/30) vs focustiki/eigentiki-v5-blender (30/30) across all 30 Blender 4.2 tasks on Modal
modal run harbor_grpo/compare_base_vs_blender.py

# 6. Compare Base Gemma 2 9B vs focustiki/eigentiki-v5-blender locally on a single GPU (zero extra VRAM via disable_adapter)
python3 harbor_grpo/compare_base_vs_blender.py --local --task-id bbench_04_30_torus_studio_render --load-in-4bit

# 7. Dry run the Hugging Face Jobs 2x H200 Harbor + TRL launcher
bash harbor_grpo/launcher_hf_jobs.sh --dry-run
```
