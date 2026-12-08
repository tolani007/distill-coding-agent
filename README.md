# distill-coding-agent (Stages 2 to 6: Distillation, Fair Harness, Multi GPU AsyncGRPO, 4 View Vision Language Blender 4.2 + GeoNodes RL, and SWE bench Verified)

I built this repository to train **`eigentiki`** from supervised checkpoints into three specialized multi turn coding and 3D computer graphics agents:
1. **`focustiki/eigentiki-v6-blender-vl` (`Qwen/Qwen2.5-VL-7B-Instruct` BF16 LoRA, `392` LLM only LoRA tensors, `visual.*` excluded):** My native Vision Language 3D Blender `4.2.3 LTS` (`bpy`) and **Geometry Nodes** RL agent with `512x512` `2x2` 4 view Cycles visual feedback (`FRONT`, `SIDE`, `TOP`, `ANGLED`), ground BFS floating part checks, inward shrunk BVH wall overlap checks, `.glb` export, and a frozen 4 view VLM rubric judge (**`27 / 32` = `84.4%` on held out Stage 6 GeoNodes & Multi Object 3D** vs **`0 / 32` = `0.0%`** on base `Qwen2.5-VL-7B` and **`23 / 32` = `71.9%`** on Turn 1 blind; **`30 / 30` = `100.0%` on held out `BlenderBench 30`**; **`+33.4%` higher VLM visual judge score** and lower 3D Chamfer Distance than base `Qwen2.5-VL-7B` on `BlenderGym` 5 domain 3D editing with `0.0000` Photometric Loss across all `15 / 15` `placement`, `lighting`, and `geometry` tasks; **`2 / 25` = `8.0%` on Strict 25 Repo** vs `0 / 25` on base `Qwen2.5-VL-7B`; and **`114 / 164` = `69.51%` on HumanEval**, with **`100.0%` valid tool JSON**).
2. **`focustiki/eigentiki-v5-blender` (`Gemma 2 9B`):** My five family headless Blender `4.2.3 LTS` (`bpy`) 3D and modular Python SWE agent (**`30 / 30` = `100.0%` across all five 3D families on held out `BlenderBench 30`** vs `0 / 30` on base `Gemma 2 9B`, **`4 / 25` = `16.0%` on Strict 25 Repo** (`2.0x` strict `eigentiki-v3`), and **`107 / 164` = `65.24%` on HumanEval**, with **`100.0%` valid tool JSON** across all three suites).
3. **`focustiki/eigentiki-v4-pi` (`Gemma 2 9B`):** My large repository Python SWE specialist (**`12.50%` = `2 / 16` on gold verified containerized `princeton-nlp/SWE-bench_Verified`**, **`2.0x`** `eigentiki-v3`, `98.9%` valid tool JSON; **`9 / 10` = `90.0%` on Strict SWE Dev**; **`3 / 25` = `12.0%` on Strict 25 Repo** with `100.0%` valid tool JSON).

## Live Visual Teaching Dashboard, Interactive ZeroGPU Studios, Datasets, and Checkpoints

* **Stage 6 Interactive 4 View Visual + GeoNodes ZeroGPU Studio (`Qwen2.5-VL-7B`):** https://huggingface.co/spaces/focustiki/eigentiki-v6-studio
* **Stage 5 Interactive 3D Blender + SWE ZeroGPU Studio (`Gemma 2 9B`):** https://huggingface.co/spaces/focustiki/eigentiki-v5-studio
* **Live Visual Teaching Stream (Modal):** https://tolani007--eigentiki-v4-live-stream-dashboard.us-east.modal.run
* **Stage 6 Vision Language 4 View 3D + GeoNodes RL Agent (`eigentiki-v6-blender-vl`):** https://huggingface.co/focustiki/eigentiki-v6-blender-vl
* **Stage 6 Unified Permissive Blender 4.2 + GeoNodes Dataset (`456` Verified Rows, `10` Families):** https://huggingface.co/datasets/focustiki/eigentiki-blender-v6-grpo
* **Stage 5 Five Family Blender 4.2 + SWE Agent (`eigentiki-v5-blender`):** https://huggingface.co/focustiki/eigentiki-v5-blender
* **Stage 4 SWE Specialist Evaluated on `SWE bench Verified` (`eigentiki-v4-pi`):** https://huggingface.co/focustiki/eigentiki-v4-pi
* **Stage 4 Cold Start SWE + Blender Agent (`eigentiki-v4-blender`):** https://huggingface.co/focustiki/eigentiki-v4-blender
* **Stage 3 Single Turn Patch GRPO (`eigentiki-v3`):** https://huggingface.co/focustiki/eigentiki-v3
* **Stage 2.5 Execution Verified Distill (`eigentiki-v2`):** https://huggingface.co/focustiki/eigentiki-v2
* **Stage 2 Distillation Dataset:** https://huggingface.co/datasets/focustiki/distill-coding-agent-mix
* **Stage 1 SFT Checkpoint (`eigentiki`, [sft-coding-agent](https://github.com/tolani007/sft-coding-agent)):** https://huggingface.co/focustiki/eigentiki

## Stage 6 (`eigentiki-v6-blender-vl`) 4 View Visual Feedback & 3D RL Results

| Benchmark Suite | Base `Qwen/Qwen2.5-VL-7B-Instruct` | `eigentiki-v6-blender-vl` (Turn 1 Blind) | **`eigentiki-v6-blender-vl` (3 Visual Turns)** |
| :--- | :---: | :---: | :---: |
| **Stage 6 GeoNodes & Multi Object 3D (`32` Held Out Tasks)** | `0 / 32` (`0.0%`) | `23 / 32` (`71.9%`) | **`27 / 32` (`84.4%`, `+12.5%` visual lift)** |
| **Multi Object Grounding Family (`0` Floating Parts via Ground BFS)** | `0 / 8` (`0.0%`) | `3 / 8` (`37.5%`) | **`7 / 8` (`87.5%`, `2.3x` blind Turn 1)** |
| **Procedural Geometry Nodes (`MeshLine -> InstanceOnPoints`)** | `0 / 8` (`0.0%`) | `8 / 8` (`100.0%`) | **`8 / 8` (`100.0%`)** |
| **Multi Object Architectural Walls (`0` Overlaps via Shrunk BVH)** | `0 / 8` (`0.0%`) | `8 / 8` (`100.0%`) | **`8 / 8` (`100.0%`)** |
| **Geometry Nodes Architectural Portals (`Transform + JoinGeometry`)** | `0 / 8` (`0.0%`) | `4 / 8` (`50.0%`) | **`4 / 8` (`50.0%`)** |
| **Held Out `BlenderBench 30` (All 5 Core 3D Families)** | N/A | N/A | **`30 / 30` (`100.0%`, `6/6` all 5 families)** |
| **`BlenderGym` 5 Domain 3D Chamfer Distance (`CD`, lower better)** | `0.39534` (`2.15` on GeoNodes) | `0.39069` | **`0.39069` (`0.309` on GeoNodes, `0.0` on placement/lighting/material)** |
| **`BlenderGym` Frozen 4 View VLM Rubric Judge (higher better)** | `0.4720` | `0.6300` | **`0.6295` (`+33.4%` over Base)** |
| **`BlenderGym` Photometric Loss (`PL`, `22` solved / `25` penalized)** | `0.01529` (no op baseline) | `0.00328` solved (`0.0329` w/ pen.) | **`0.00328` solved (`0.0000` on `15 / 15` placement, lighting, geometry)** |
| **Held Out `Qwen/BlenderWorld` Zero Shot Sample** | N/A | N/A | **`1 / 12` (`8.3%`, `100%` valid `.glb`)** |
| **Strict 25 Repo Python Bug Suite (Read Only `tests/`)** | `0 / 25` (`0.0%`, `75.6%` JSON) | N/A | **`2 / 25` (`8.0%`, `100.0%` valid tool JSON)** |
| **HumanEval `pass@1` (`164` Problems)** | N/A | N/A | **`114 / 164` (`69.51%`)** |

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

## Key Engineering Solutions Across Stages 4, 5, and 6

1. **Fair Read Only `tests/` Harness and `safeagents` Guard (`scripts/run_repo_benchmark.py`, `harbor_grpo/atif_eigentiki.py`):**
   I block every `edit`, `write`, or shell redirection targeting `tests/`, block forced `sys.exit(0)` hooks, and assign `0.0` reward to blocked rollouts (`13,000+` live tool calls inspected across cloud runs). I also run every subprocess in its own process group (`os.killpg`) with `CUDA_VISIBLE_DEVICES=""` so parallel headless Blender `4.2.3 LTS` Cycles renders never contend with `vLLM` or `PyTorch` GPU contexts (`0` NVIDIA `Xid 109` stalls).
2. **Two GPU `vLLM` + `PyTorch` `AsyncGRPO` Engine (`harbor_grpo/vllm_lora_worker.py`, `harbor_grpo/vllm_vlm_lora_worker.py`):**
   Physical GPU 0 runs `vLLM 0.23.0` with `PunicaWrapperGPU` multi LoRA CUDA graphs to sample `8` multi turn rollouts per task (and in Stage 6, runs the frozen 4 view VLM rubric judge at `lora_request=None`). Physical GPU 1 runs token masked clipped GRPO (`clip_eps=0.20`, `beta_kl=0.04`) strictly on assistant `<think>` and `<tool_call>` tokens (`0` loss on `<|image_pad|>=151655` vision tokens), then hot swaps updated LoRA weights into GPU 0 via `/dev/shm` in `<0.25s`.
3. **Stage 6 Native 4 View Visual Feedback + Exact 3D Mesh Verification (`harbor_grpo/blender/render_and_verify.py`, `harbor_grpo/vlm_processor.py`):**
   Inspired by `BlenderGym` (`arXiv:2504.01786`), `VIGA` (`arXiv:2601.11109v3`), and World Labs `3D as Code`, every Blender rollout renders four `256x256` Cycles cameras (`FRONT`, `SIDE`, `TOP`, `ANGLED`), stitches a `512x512` `2x2` PNG grid natively inside Blender `4.2.3` (`numpy` + `zlib`, zero Pillow dependency inside Blender), exports a realized world space `.glb`, and checks ground seeded BFS floating reachability plus inward shrunk (`6 mm`) BVH volumetric overlap. Closed loop 3 turn visual feedback more than doubled multi object grounding solve rate from `3 / 8` (`37.5%`) blind on Turn 1 up to **`7 / 8` (`87.5%`)** on Turn 3.
4. **Unified Permissive Blender 4.2 + GeoNodes Dataset Curation (`harbor_grpo/curate_hf_blender_v6.py`):**
   I audited `16` Hugging Face Blender datasets, rejected `12` Non Commercial (`cc-by-nc-sa-4.0`) or scriptless sources, execution verified every candidate in headless Blender `4.2.3 LTS`, dropped `328` rows via `8` gram decontamination against all `5` held out benchmarks, and published `456` verified rows across `10` 3D task families to `focustiki/eigentiki-blender-v6-grpo`.
5. **Dedicated Per Family Curriculum & Containerized `SWE bench Verified` (`harbor_grpo/modal_stage5_refinement.py`, `harbor_grpo/eval_swebench_verified.py`):**
   Both Stage 5.5 (`Gemma 2 9B`) and Stage 6 (`Qwen2.5-VL-7B`) independently confirmed that joint online `AsyncGRPO` outperforms post hoc QR SVD LoRA weight interpolation on procedural 3D code (`104.0` vs `88.5` Pareto score in Stage 6; `30 / 30` vs `14 / 30` in Stage 5.5).

## Quick Verification and Launch Commands

```bash
# 1. Run all 39 local Stage 2 to Stage 6 unit, 3D geometry, VLM mask, safety, and zero leakage tests
python3 -m pytest -v

# 2. Verify all 25 held out SWE repositories (0/25 buggy -> 25/25 gold patched)
python3 scripts/run_repo_benchmark.py --verify-suite

# 3. Curate and verify the unified permissive Blender 4.2 + GeoNodes dataset on Modal
modal run harbor_grpo/curate_hf_blender_v6.py

# 4. Run Stage 6 two GPU Qwen2.5 VL 7B 4 view visual AsyncGRPO + Gates 2 to 5 evaluation on Modal
modal run harbor_grpo/modal_stage6_vl_grpo.py --max-steps 16

# 5. Deploy and smoke test the Stage 6 ZeroGPU 4 View Visual + GeoNodes Studio
modal run space_studio_v6/deploy_space_v6.py

# 6. Dry run the Stage 6 Hugging Face Jobs 2x H200 launcher
bash harbor_grpo/launcher_hf_jobs_v6.sh --dry-run

# 7. Run Stage 5.5 Gemma 2 9B 30/30 5 family polish + BM25 RepoMap SWE bench Verified on Modal
modal run harbor_grpo/modal_stage5_refinement.py

# 8. Compare Base Gemma 2 9B (0/30) vs focustiki/eigentiki-v5-blender (30/30) across all 30 Blender 4.2 tasks
modal run harbor_grpo/compare_base_vs_blender.py
```
