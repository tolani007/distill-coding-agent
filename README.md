# distill-coding-agent (Stages 2 to 7: Distillation, Fair Harness, Multi GPU AsyncGRPO, 4 View Vision Language GeoNodes RL, Unified 0 / 1 / 4 View Atlas + Metric Scale Anchors, and SWE bench Verified)

I built this repository to train **`eigentiki`** from supervised checkpoints into four specialized multi turn coding and 3D computer graphics agents:
1. **`focustiki/eigentiki-v7-atlas-blender` (`Qwen/Qwen2.5-VL-7B-Instruct` BF16 exact rank `64` convex LoRA, `lora_alpha=128`, `392` LLM only LoRA tensors, `visual.*` excluded):** My unified `0 / 1 / 4` view Blender `4.2.3 LTS` (`bpy`) and **Geometry Nodes** RL agent built by adapting World Labs **`Atlas: Autoregressive View Synthesis from Reconstruction to Generation`** (https://arxiv.org/abs/2612.12474). It combines `16` Farthest Point Sampled (`FPS`) metric depth `Scale Anchors`, `RICE` SE(3) invariant relative camera poses, and coarse to fine keyframe editing (**`30 / 32` = `93.8%` on held out Stage 6 GeoNodes & Multi Object 3D** with **`8 / 8` = `100.0%` on `geonodes_arch_join` portals** up from `4 / 8` in Stage 6; **`30 / 30` = `100.0%` on held out `BlenderBench 30`**; **`25 / 25` = `100.0%` execution on `BlenderGym` 5 domain 3D editing** with **`0.00105` Photometric Loss** (`14.6x` lower than Base `0.01529`), **`0.07395` 3D Chamfer Distance** (`5.35x` lower than Base `0.39534`), and **`0.7960` VLM Judge** (`+71.4%` over Base `0.4645`); monotonic `0 -> 1 -> 4` view improvement on **`AtlasBench 36`** in Chamfer Distance (`1.1281 -> 0.7419 -> 0.7336`), Fixed Camera Photometric Loss (`0.0630 -> 0.0381 -> 0.0300`), and Scale Error (`1.3438 -> 0.7311 -> 0.6524`); and **`62.6%` lower `1` view metric scale error** with `16` FPS Scale Anchors (`1.9542 -> 0.7311`, `4.5x` structural solve lift)).
2. **`focustiki/eigentiki-v6-blender-vl` (`Qwen/Qwen2.5-VL-7B-Instruct` BF16 rank `32` LoRA):** My native 4 view Cycles visual feedback (`FRONT`, `SIDE`, `TOP`, `ANGLED`), ground BFS floating check, and shrunk BVH overlap check agent (**`27 / 32` = `84.4%` on Stage 6 GeoNodes & Multi Object 3D**, **`30 / 30` = `100.0%` on `BlenderBench 30`**, **`2 / 25` = `8.0%` on Strict 25 Repo**, and **`114 / 164` = `69.51%` on HumanEval**, with `100.0%` valid tool JSON).
3. **`focustiki/eigentiki-v5-blender` (`Gemma 2 9B`):** My five family headless Blender `4.2.3 LTS` (`bpy`) 3D and modular Python SWE agent (**`30 / 30` = `100.0%` on held out `BlenderBench 30`** vs `0 / 30` on base `Gemma 2 9B`, **`4 / 25` = `16.0%` on Strict 25 Repo** (`2.0x` strict `eigentiki-v3`), and **`107 / 164` = `65.24%` on HumanEval**, with `100.0%` valid tool JSON).
4. **`focustiki/eigentiki-v4-pi` (`Gemma 2 9B`):** My large repository Python SWE specialist (**`12.50%` = `2 / 16` on gold verified containerized `princeton-nlp/SWE-bench_Verified`**, **`2.0x`** `eigentiki-v3`, `98.9%` valid tool JSON; **`9 / 10` = `90.0%` on Strict SWE Dev**; **`3 / 25` = `12.0%` on Strict 25 Repo**).

## Live Visual Teaching Dashboard, Interactive ZeroGPU Studios, Datasets, and Checkpoints

* **Stage 7 Interactive Unified `0 / 1 / 4` View Atlas + `16` FPS Scale Anchors ZeroGPU Studio (`Qwen2.5-VL-7B` + `Depth-Anything-V2`):** https://huggingface.co/spaces/focustiki/eigentiki-v7-studio
* **Stage 6 Interactive 4 View Visual + GeoNodes ZeroGPU Studio (`Qwen2.5-VL-7B`):** https://huggingface.co/spaces/focustiki/eigentiki-v6-studio
* **Stage 5 Interactive 3D Blender + SWE ZeroGPU Studio (`Gemma 2 9B`):** https://huggingface.co/spaces/focustiki/eigentiki-v5-studio
* **Live Visual Teaching Stream (Modal):** https://tolani007--eigentiki-v4-live-stream-dashboard.us-east.modal.run
* **Stage 7 Unified `0 / 1 / 4` View Atlas + Scale Anchors RL Agent (`eigentiki-v7-atlas-blender`):** https://huggingface.co/focustiki/eigentiki-v7-atlas-blender
* **Stage 7 Curated Blender 4.2 + Scale Anchors + RICE Poses Dataset (`528` Verified Rows):** https://huggingface.co/datasets/focustiki/eigentiki-blender-v7-atlas
* **World Labs `Atlas` Paper Page (Linked to Stage 7 Model, Dataset, and Studio):** https://huggingface.co/papers/2612.12474
* **Stage 6 Vision Language 4 View 3D + GeoNodes RL Agent (`eigentiki-v6-blender-vl`):** https://huggingface.co/focustiki/eigentiki-v6-blender-vl
* **Stage 6 Unified Permissive Blender 4.2 + GeoNodes Dataset (`456` Verified Rows, `10` Families):** https://huggingface.co/datasets/focustiki/eigentiki-blender-v6-grpo
* **Stage 5 Five Family Blender 4.2 + SWE Agent (`eigentiki-v5-blender`):** https://huggingface.co/focustiki/eigentiki-v5-blender
* **Stage 4 SWE Specialist Evaluated on `SWE bench Verified` (`eigentiki-v4-pi`):** https://huggingface.co/focustiki/eigentiki-v4-pi
* **Stage 4 Cold Start SWE + Blender Agent (`eigentiki-v4-blender`):** https://huggingface.co/focustiki/eigentiki-v4-blender
* **Stage 3 Single Turn Patch GRPO (`eigentiki-v3`):** https://huggingface.co/focustiki/eigentiki-v3
* **Stage 2.5 Execution Verified Distill (`eigentiki-v2`):** https://huggingface.co/focustiki/eigentiki-v2
* **Stage 2 Distillation Dataset:** https://huggingface.co/datasets/focustiki/distill-coding-agent-mix
* **Stage 1 SFT Checkpoint (`eigentiki`, [sft-coding-agent](https://github.com/tolani007/sft-coding-agent)):** https://huggingface.co/focustiki/eigentiki

## Stage 7 (`eigentiki-v7-atlas-blender`) Unified `0 / 1 / 4` View Spectrum & `Scale Anchor` Results

### Held Out `AtlasBench 36` (`12` Unseen 3D Scenes Evaluated Across `0`, `1`, and `4` Input Views)

| Conditioning Mode on Unseen `AtlasBench 36` Scenes | Structural 3D Pass (`0` Floating, `0` Overlaps) | Strict Metric Target Match | Fixed Camera Photometric Loss (lower better) | 3D Chamfer Distance (lower better) | Metric Scale Error `\|log2(s_hat)\|` (lower better) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1` View WITHOUT Scale Anchors (Ablation)** | `2 / 12` (`16.7%`) | `0 / 12` (`0.0%`) | `0.1018` | `1.1629` | `1.9542` |
| **`0` Views (Pure Text + `RICE` Null `S`)** | `9 / 12` (`75.0%`) | `0 / 12` (`0.0%`) | `0.0630` | `1.1281` | `1.3438` |
| **`1` View WITH `16` FPS Metric Scale Anchors** | **`9 / 12` (`75.0%`, `4.5x` lift)** | `1 / 12` (`8.3%`) | `0.0381` | `0.7419` | **`0.7311` (`62.6%` error drop)** |
| **`4` Views (`2x2` Grid + `RICE` SE(3) + Ortho Hull + Anchors)** | `6 / 12` (`50.0%`) | **`3 / 12` (`25.0%`, `~1.02x` exact meters)** | **`0.0300`** | **`0.7336`** | **`0.6524`** |

### Stage 7 vs Stage 6 vs Base `Qwen/Qwen2.5-VL-7B-Instruct` Across All Held Out Suites

| Benchmark Suite | Base `Qwen/Qwen2.5-VL-7B-Instruct` | Stage 6 (`eigentiki-v6-blender-vl`) | **Stage 7 (`eigentiki-v7-atlas-blender`)** |
| :--- | :---: | :---: | :---: |
| **Stage 6 GeoNodes & Multi Object 3D (`32` Held Out Tasks)** | `0 / 32` (`0.0%`) | `27 / 32` (`84.4%`) | **`30 / 32` (`93.8%`, `+9.4%` over v6)** |
| **Geometry Nodes Architectural Portals (`Transform + JoinGeometry`)** | `0 / 8` (`0.0%`) | `4 / 8` (`50.0%`) | **`8 / 8` (`100.0%`, `2.0x` v6)** |
| **Multi Object Grounding (`0` Floating Parts via Ground BFS)** | `0 / 8` (`0.0%`) | `7 / 8` (`87.5%`) | **`8 / 8` (`100.0%`)** |
| **Multi Object Architectural Walls (`0` Overlaps via Shrunk BVH)** | `0 / 8` (`0.0%`) | `8 / 8` (`100.0%`) | **`8 / 8` (`100.0%`)** |
| **Procedural Geometry Nodes (`MeshLine -> InstanceOnPoints`)** | `0 / 8` (`0.0%`) | `8 / 8` (`100.0%`) | **`6 / 8` (`75.0%`)** |
| **Held Out `BlenderBench 30` (All 5 Core 3D Families)** | N/A | `30 / 30` (`100.0%`) | **`30 / 30` (`100.0%`, `6/6` all 5 families)** |
| **`BlenderGym` 25 Task Execution Rate** | `25 / 25` (no op baseline) | `22 / 25` (`88.0%`) | **`25 / 25` (`100.0%`)** |
| **`BlenderGym` Photometric Loss (`PL`, lower better)** | `0.01529` | `0.03290` (`0.00328` solved) | **`0.00105` (`14.6x` lower than Base)** |
| **`BlenderGym` Negative Visual Distance (`N-Visual`, lower better)** | `0.0409` | `0.0681` | **`0.0022` (`18.6x` lower than Base)** |
| **`BlenderGym` 3D Chamfer Distance (`CD`, lower better)** | `0.39534` | `0.39069` | **`0.07395` (`5.35x` lower than Base)** |
| **`BlenderGym` Frozen 4 View VLM Rubric Judge (higher better)** | `0.4645` | `0.6295` | **`0.7960` (`+71.4%` over Base)** |
| **Valid Tool JSON Rate (`Strict 25 Repo` / 3D Suites)** | `75.6%` (`0.0%` on Stage 6) | `100.0%` | **`100.0%`** |
| **HumanEval `pass@1` (`164` Problems)** | N/A | `114 / 164` (`69.51%`) | **`106 / 164` (`64.63%`; `107 / 164` = `65.24%` pre merge)** |
| **Local Mathematical, Zero Leakage, and Safety `pytest` Suite** | N/A | `39 / 39` (`100.0%`) | **`50 / 50` (`100.0%`)** |

## Full Stage 1 to Stage 7 Verified Agent Lineup

| Model / Checkpoint | Backbone | Primary Strength | `BlenderBench 30` | Stage 6 GeoNodes + Multi Object `32` | `Strict 25 Repo` / `SWE bench Verified` | HumanEval `pass@1` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `focustiki/eigentiki` (Stage 1 SFT) | `Gemma 2 9B` | Single turn SFT baseline | N/A | N/A | `0 / 25` (`0.0%`) | `107 / 164` (`65.24%`) |
| `focustiki/eigentiki-v3` (Stage 3 GRPO) | `Gemma 2 9B` | Single turn patch GRPO | `8 / 30` (`26.7%`) | N/A | `2 / 25` (`8.0%`) / `1 / 16` (`6.25%`) | `112 / 164` (`68.29%`) |
| **`focustiki/eigentiki-v4-pi`** (Stage 4 SWE) | `Gemma 2 9B` | Large repo Python SWE + BM25 RepoMap | SWE Specialist | N/A | **`3 / 25` (`12.0%`) / `2 / 16` (`12.50%`)** | `106 / 164` (`64.63%`) |
| **`focustiki/eigentiki-v5-blender`** (Stage 5.5) | `Gemma 2 9B` | 5 family Blender `4.2` + Python SWE | **`30 / 30` (`100.0%`)** | Blind text model | **`4 / 25` (`16.0%`)** | `107 / 164` (`65.24%`) |
| **`focustiki/eigentiki-v6-blender-vl`** (Stage 6) | `Qwen2.5-VL-7B` | 4 view visual feedback + GeoNodes + SWE | **`30 / 30` (`100.0%`)** | `27 / 32` (`84.4%`) | `2 / 25` (`8.0%`) | **`114 / 164` (`69.51%`)** |
| **`focustiki/eigentiki-v7-atlas-blender`** (Stage 7) | `Qwen2.5-VL-7B` | **Unified `0 / 1 / 4` view Atlas + `16` FPS Scale Anchors + Keyframe 3D RL** | **`30 / 30` (`100.0%`)** | **`30 / 32` (`93.8%`, `8/8` portals)** | `0 / 25` (`100.0%` JSON; `1 / 25` pre merge) | `106 / 164` (`64.63%`) |

## Key Engineering Solutions Across Stages 4 to 7

1. **Stage 7 Unified `0 / 1 / 4` View Spectrum, `16` FPS Metric `Scale Anchors`, and `RICE` SE(3) Camera Poses (`harbor_grpo/blender/atlas_v7_render.py`, `harbor_grpo/v7_atlas_rollout.py`):**
   Translating World Labs `Atlas` (`arXiv:2612.12474`) into executable Blender `4.2.3 LTS` Python, I implemented SE(3) invariant pairwise relative camera operators `M_{ij} = T_i^{-1} T_j`, the orthogonal reflection missing camera marker `S = diag(1, 1, 1, -1)` (`||M - S||_F >= 2.0`), `16` Farthest Point Sampled `(u, v, z_m, log2_z)` foreground depth anchors via Blender BVH ray casting (plus `depth-anything/Depth-Anything-V2-Small-hf` for user uploaded 2D photos in `focustiki/eigentiki-v7-studio`), and fixed camera 4 view Photometric verification so auto zoom never masks metric scale errors.
2. **Exact Full Rank (`r=64, lora_alpha=128`) Block Concatenation Convex LoRA (`harbor_grpo/eval_stage7_pareto.py`):**
   Truncating a convex blend of two rank `32` (`alpha=64`) adapters back down to rank `32` via SVD discards `32` singular directions and drops `BlenderBench 30` from `30 / 30` to `25 / 30`. Constructing `B_cat = [0.85 * B_v7, 0.15 * B_v6]` and `A_cat = [A_v7; A_v6]` at `r=64, lora_alpha=128` (`alpha / r = 2.0` unchanged) realizes `0.85 * dW_v7 + 0.15 * dW_v6` with zero truncation error (`< 1e-6`) inside a standard PEFT / `vLLM` / ZeroGPU checkpoint, outperforming both rank `32` SVD truncation and decoupled Attention vs MLP splits.
3. **Algebraic Python Scale Bindings & `KL <= 0.05` Rollback Guard (`harbor_grpo/modal_stage7_atlas_grpo.py`):**
   Binding target dimensions and back projected anchor diagonals to algebraic Python variables (`half_x = (span_w - post_t) * 0.5; z_top = post_h + lintel_h * 0.5`) eliminated float rounding gaps, lifting `geonodes_arch_join` from `4 / 8` to `8 / 8` and `BlenderGym` to `25 / 25` (`0.00105` PL), while an online `KL <= 0.05` rollback guard automatically reverted two late GRPO KL spikes to preserve `30 / 30` `BlenderBench 30`.
4. **Fair Read Only `tests/` Harness, Process Group Isolation, and Two GPU `vLLM` + `PyTorch` `AsyncGRPO` (`scripts/run_repo_benchmark.py`, `harbor_grpo/vllm_vlm_lora_worker.py`):**
   Every subprocess runs in its own process group (`os.killpg`) with `CUDA_VISIBLE_DEVICES=""` and read only `tests/` (`0.0` reward on any `safeagents` block), while GPU 0 (`vLLM 0.23.0` Multi LoRA) and GPU 1 (token masked clipped GRPO with `0` loss on `<|image_pad|>=151655` vision tokens) hot swap LoRA weights via `/dev/shm` in `<0.25s`.

## Quick Verification and Launch Commands

```bash
# 1. Run all 50 local Stage 2 to Stage 7 unit, RICE SE(3), FPS Scale Anchor, 3D geometry, and zero leakage tests
python3 -m pytest -v

# 2. Curate and verify the Stage 7 unified 0/1/4 view + Scale Anchor dataset (528 rows) on Modal
modal run harbor_grpo/curate_hf_blender_v7_atlas.py

# 3. Run Stage 7 two GPU Clean Context Keyframe Warmstart + Multimodal AsyncGRPO on Modal
modal run harbor_grpo/modal_stage7_atlas_grpo.py --max-steps 12

# 4. Run Stage 7 H100 Exact Rank 64 Convex LoRA Pareto selection & Gates 2 to 6 evaluation on Modal
modal run harbor_grpo/eval_stage7_pareto.py

# 5. Deploy and smoke test the dedicated Stage 7 ZeroGPU Studio (focustiki/eigentiki-v7-studio)
modal run space_studio_v7/deploy_space_v7.py

# 6. Dry run the Stage 7 Hugging Face Jobs 2x H200 launcher (--max-lora-rank 64)
bash harbor_grpo/launcher_hf_jobs_v7.sh --dry-run
```
