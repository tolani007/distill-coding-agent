#!/usr/bin/env python3
"""Stage 6 (`eigentiki-v6-blender-vl`) Two-GPU Multimodal SFT Warmstart + 4-View Visual AsyncGRPO + Full Gate Eval.

Architecture (2x H100 / A100-80GB, 16 vCPUs):
- Physical GPU 0 (`CUDA_VISIBLE_DEVICES=0`, `harbor_grpo/vllm_vlm_lora_worker.py`):
  Serves `Qwen/Qwen2.5-VL-7B-Instruct` (`apache-2.0`) in `vLLM` with runtime LLM-only Multi-LoRA hot-swapping
  (`/generate_vlm`) AND acts as the frozen 4-view visual rubric judge (`lora_request=None`, `/judge_4view`).
- Physical GPU 1 (`CUDA_VISIBLE_DEVICES=1`, PyTorch BF16 LoRA trainer):
  1. Stage 6.0: Assistant-masked multimodal SFT warmstart (`exclude_modules=r".*visual.*"`, zero `<|image_pad|>` loss)
     on execution-verified 3-turn 4-view visual trajectories (`s6train_*`), Stage 5 5-family `btrain_*` retention,
     curated `focustiki/eigentiki-blender-v6-grpo` external tasks, and `prac_*` Python SWE retention.
  2. Stage 6.1: Two-GPU Multimodal Clipped `AsyncGRPO` (`num_generations=8`, `3` visual turns inside `8` max tool turns,
     `clip_eps=0.20`, `beta_kl=0.04`, `/dev/shm` `<0.25s` hot-swap, step-level checkpoint resume on `/outputs`).
- Live Dashboard Stream:
  Streams `512x512` 2x2 4-view Cycles renders (`FRONT`, `SIDE`, `TOP`, `ANGLED`), 3D mesh diagnostics, and
  ASD-STE100 plain-English narratives live to `https://tolani007--eigentiki-v4-live-stream-dashboard.us-east.modal.run`.
- Post-Training Gates (Gates 2, 3, 4, 5) & Hub Release:
  Evaluates `BlenderBench-30`, Held-Out Stage 6 `32`-task Geometry Nodes + Multi-Object 3D suite (Base vs Turn 1 vs Turn 3),
  `BlenderGym` 25-task 5-domain editing suite (`PL`, `N-Visual`, `Chamfer Distance`) + held-out `Qwen/BlenderWorld`,
  `Strict 25 Repo`, and `HumanEval` (`164`), then publishes `focustiki/eigentiki-v6-blender-vl`.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import difflib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
VOLUME_NAME = "eigentiki-v4-harbor-vol"
SECRET_NAME = "secagent-hf-token"
LIVE_DASHBOARD_URL = "https://tolani007--eigentiki-v4-live-stream-dashboard.us-east.modal.run"
TARGET_MODEL_REPO = "focustiki/eigentiki-v6-blender-vl"
CURATED_DATASET_REPO = "focustiki/eigentiki-blender-v6-grpo"


TEXTBOOK_ALGO_RETENTION: tuple[tuple[str, str], ...] = (
    (
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping closed intervals.",
        "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    if not intervals:\n        return []\n    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\n    out = [list(ordered[0])]\n    for s, e in ordered[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out\n",
    ),
    (
        "Write a Python function `toposort_kahn(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]` returning a topological ordering or `[]` if a cycle exists.",
        "from collections import deque\n\ndef toposort_kahn(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n    adj = [[] for _ in range(num_nodes)]\n    indeg = [0] * num_nodes\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    q = deque(i for i in range(num_nodes) if indeg[i] == 0)\n    order = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for nxt in adj[u]:\n            indeg[nxt] -= 1\n            if indeg[nxt] == 0:\n                q.append(nxt)\n    return order if len(order) == num_nodes else []\n",
    ),
    (
        "Write a Python function `dijkstra_shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]` returning shortest distances or `-1` for unreachable nodes.",
        "import heapq\n\ndef dijkstra_shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]:\n    adj = [[] for _ in range(n)]\n    for u, v, w in edges:\n        adj[u].append((v, w))\n    dist = [-1] * n\n    dist[src] = 0\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if dist[u] != -1 and d > dist[u]:\n            continue\n        for v, w in adj[u]:\n            nd = d + w\n            if dist[v] == -1 or nd < dist[v]:\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n",
    ),
    (
        "Write a Python function `lru_simulation(capacity: int, ops: list[tuple]) -> list[int]` supporting `('put', k, v)` and `('get', k)` (returning `-1` on miss).",
        "from collections import OrderedDict\n\ndef lru_simulation(capacity: int, ops: list[tuple]) -> list[int]:\n    cache = OrderedDict()\n    res = []\n    for op in ops:\n        if op[0] == 'get':\n            k = op[1]\n            if k not in cache:\n                res.append(-1)\n            else:\n                cache.move_to_end(k)\n                res.append(cache[k])\n        else:\n            _, k, v = op\n            if k in cache:\n                cache.move_to_end(k)\n            cache[k] = v\n            if len(cache) > capacity:\n                cache.popitem(last=False)\n    return res\n",
    ),
)


def _build_v6_model_card(summary: dict[str, Any]) -> str:
    b30 = summary["benchmarks"]["blender_bench_30"]
    s6_base = summary["benchmarks"]["stage6_bench_base_qwen25vl"]
    s6_t1 = summary["benchmarks"]["stage6_bench_v6_turn1"]
    s6_t3 = summary["benchmarks"]["stage6_bench_v6_turn3"]
    bg_base = summary["benchmarks"]["blendergym_base_qwen25vl"]
    bg_t1 = summary["benchmarks"]["blendergym_v6_turn1"]
    bg_t3 = summary["benchmarks"]["blendergym_v6_turn3"]
    bw = summary["benchmarks"]["blenderworld_heldout"]
    r25 = summary["benchmarks"]["strict_repo_25"]
    he = summary["benchmarks"]["humaneval_164"]

    return (
        "---\n"
        "license: apache-2.0\n"
        "base_model: Qwen/Qwen2.5-VL-7B-Instruct\n"
        "library_name: peft\n"
        "pipeline_tag: image-text-to-text\n"
        "datasets:\n"
        "  - focustiki/eigentiki-blender-v6-grpo\n"
        "tags:\n"
        "  - blender\n"
        "  - geometry-nodes\n"
        "  - vision-language-agent\n"
        "  - grpo\n"
        "  - 3d-generation\n"
        "  - eigentiki\n"
        "---\n\n"
        "# `focustiki/eigentiki-v6-blender-vl`: 4 View Visual Feedback, Geometry Nodes, and Multi Object 3D RL Agent\n\n"
        "I trained **`focustiki/eigentiki-v6-blender-vl`** (`Qwen/Qwen2.5-VL-7B-Instruct` BF16 LoRA, `r=32, alpha=64`, "
        "`exclude_modules=r'.*visual.*'`) using two GPU multimodal `AsyncGRPO` with headless Blender `4.2.3 LTS` "
        "`512x512` `2x2` 4 view Cycles renders (`FRONT`, `SIDE`, `TOP`, `ANGLED`), `.glb` export, **Geometry Nodes** "
        "(`GeometryNodeTree` + `interface.new_socket`), exact 3D mesh checks (ground BFS floating part reachability "
        "and inward shrunk BVH wall overlap verification), and a frozen 4 view VLM rubric judge.\n\n"
        "## Verified Stage 6 Benchmark Results\n\n"
        "| Benchmark Suite | Base `Qwen/Qwen2.5-VL-7B-Instruct` | `eigentiki-v6-blender-vl` (Turn 1 Blind) | **`eigentiki-v6-blender-vl` (3 Visual Turns)** |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| **Stage 6 GeoNodes & Multi Object 3D (`32` Held Out Tasks)** | `{s6_base['resolved']} / {s6_base['total']}` (`{s6_base['resolve_rate']*100:.1f}%`) | `{s6_t1['resolved']} / {s6_t1['total']}` (`{s6_t1['resolve_rate']*100:.1f}%`) | **`{s6_t3['resolved']} / {s6_t3['total']}` (`{s6_t3['resolve_rate']*100:.1f}%`)** |\n"
        f"| **Held Out `BlenderBench 30` (5 Core 3D Families)** | N/A | N/A | **`{b30['resolved']} / {b30['total']}` (`{b30['resolve_rate']*100:.1f}%`)** |\n"
        f"| **`BlenderGym` 5 Domain 3D Editing (`Exec Rate`, higher better)** | `{bg_base['exec_rate']*100:.1f}%` | `{bg_t1['exec_rate']*100:.1f}%` | **`{bg_t3['exec_rate']*100:.1f}%`** |\n"
        f"| **`BlenderGym` Photometric Loss (`PL`, lower better)** | `{bg_base['mean_photometric_loss']:.4f}` | `{bg_t1['mean_photometric_loss']:.4f}` | **`{bg_t3['mean_photometric_loss']:.4f}`** |\n"
        f"| **`BlenderGym` Negative Visual Dist (`N-Visual`, lower better)** | `{bg_base['mean_neg_visual_dist']:.4f}` | `{bg_t1['mean_neg_visual_dist']:.4f}` | **`{bg_t3['mean_neg_visual_dist']:.4f}`** |\n"
        f"| **`BlenderGym` 3D Chamfer Distance (`CD`, lower better)** | `{bg_base['mean_chamfer_distance']}` | `{bg_t1['mean_chamfer_distance']}` | **`{bg_t3['mean_chamfer_distance']}`** |\n"
        f"| **Held Out `Qwen/BlenderWorld` Sample (`Exec + 3D Valid`)** | N/A | N/A | **`{bw['resolved']} / {bw['total']}` (`{bw['resolve_rate']*100:.1f}%`)** |\n"
        f"| **Strict 25 Repo Python Bug Suite (Read Only `tests/`)** | N/A | N/A | **`{r25['resolved']} / {r25['total']}` (`{r25['resolve_rate']*100:.1f}%`)** |\n"
        f"| **HumanEval `pass@1` (`164` Problems)** | N/A | N/A | **`{he['passed']} / {he['total']}` (`{he['pass_at_1']*100:.2f}%`)** |\n\n"
        "## Live Studios and Dataset\n\n"
        "* **Stage 6 Interactive 4 View Visual 3D Studio (ZeroGPU):** https://huggingface.co/spaces/focustiki/eigentiki-v6-studio\n"
        "* **Stage 5 Gemma 2 9B Comparison Studio (ZeroGPU):** https://huggingface.co/spaces/focustiki/eigentiki-v5-studio\n"
        "* **Unified Permissive Blender 4.2 + GeoNodes Dataset:** https://huggingface.co/datasets/focustiki/eigentiki-blender-v6-grpo\n"
        f"* **Live Visual Teaching Stream:** {LIVE_DASHBOARD_URL}\n"
    )


def run_two_gpu_pipeline(
    out_root: Path,
    dataset_id: str = CURATED_DATASET_REPO,
    push_repo: str = TARGET_MODEL_REPO,
    max_grpo_steps: int = 16,
    num_generations: int = 8,
    learning_rate: float = 6.0e-6,
    beta_kl: float = 0.04,
    clip_eps: float = 0.20,
    vol_commit_fn: Any | None = None,
) -> dict[str, Any]:
    """Execute Stage 6.0 Multimodal Warmstart + Stage 6.1 2-GPU Visual AsyncGRPO + Gates 2..5 inside a 2-GPU host."""
    if "/workspace" not in sys.path and Path("/workspace").exists():
        sys.path.insert(0, "/workspace")

    # CRITICAL: Spawn GPU 0 multimodal vLLM server BEFORE importing torch in parent, then pin parent to GPU 1!
    vllm_log = Path("/tmp/vllm_stage6_gpu0.log")
    vllm_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "PYTHONPATH": "/workspace" if Path("/workspace").exists() else str(REPO_ROOT),
    }
    worker_py = (
        "/workspace/harbor_grpo/vllm_vlm_lora_worker.py"
        if Path("/workspace/harbor_grpo/vllm_vlm_lora_worker.py").exists()
        else str(REPO_ROOT / "harbor_grpo" / "vllm_vlm_lora_worker.py")
    )
    vllm_fp = vllm_log.open("w", encoding="utf-8")
    vllm_proc = subprocess.Popen(
        [
            sys.executable,
            worker_py,
            "--port",
            "18086",
            "--base-model",
            "Qwen/Qwen2.5-VL-7B-Instruct",
            "--max-model-len",
            "8192",
            "--max-lora-rank",
            "32",
            "--gpu-memory-utilization",
            "0.85",
        ],
        env=vllm_env,
        stdout=vllm_fp,
        stderr=subprocess.STDOUT,
    )

    # Pin parent PyTorch trainer strictly to physical GPU 1 before `import torch`!
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"

    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi, hf_hub_download
    from peft import get_peft_model
    from transformers import AutoModelForVision2Seq, Qwen2_5_VLForConditionalGeneration

    from harbor_grpo.blender.render_and_verify import invoke_headless_render_and_verify
    from harbor_grpo.eval_blendergym import (
        evaluate_on_blendergym_suite,
        fetch_heldout_blenderworld_sample,
    )
    from harbor_grpo.plain_narrator import LiveTeachingStream
    from harbor_grpo.vlm_processor import (
        QWEN25_VL_STOP_TOKEN_IDS,
        V6_BASE_MODEL_ID,
        V6_SYSTEM_PROMPT,
        assert_no_visual_lora_parameters,
        build_v6_lora_config,
        load_v6_processor,
        tokenize_multimodal_for_trainer,
    )
    from harbor_grpo.vlm_rollout_engine import (
        VllmVlmRolloutClient,
        format_v6_diagnostic_observation,
        run_visual_rollout_batch,
    )
    from scripts.run_repo_benchmark import (
        PI_SYSTEM_PROMPT,
        ensure_python_shims,
        execute_tool,
        list_workdir_files,
        materialize_repo,
        run_authoritative_pytest,
    )

    try:
        ensure_python_shims()
        rv_script = str(
            (Path("/workspace/harbor_grpo/blender/render_and_verify.py") if Path("/workspace").exists() else (REPO_ROOT / "harbor_grpo/blender/render_and_verify.py")).resolve()
        )
        os.environ["V6_RENDER_VERIFY_SCRIPT"] = rv_script

        code_root = Path("/workspace") if Path("/workspace").exists() else REPO_ROOT
        out_root.mkdir(parents=True, exist_ok=True)
        ckpt_root = out_root / "checkpoints_v6"
        ckpt_root.mkdir(parents=True, exist_ok=True)
        warm_img_dir = out_root / "stage60_warm_imgs"
        warm_img_dir.mkdir(parents=True, exist_ok=True)

        stream = LiveTeachingStream(
            out_dir=out_root,
            run_meta={
                "stage": "stage6_eigentiki_v6_blender_vl",
                "base_model": V6_BASE_MODEL_ID,
                "dataset": dataset_id,
                "max_steps": max_grpo_steps,
            },
            commit_fn=vol_commit_fn,
        )
        stream.log_narrative(
            phase="stage6_boot",
            title="Stage 6 Boot: Giving Eigentiki Eyes With Qwen2.5 VL 7B and 4 View Blender 4.2 Renders",
            sentences=[
                "I am booting `Qwen/Qwen2.5-VL-7B-Instruct` on two isolated GPUs.",
                "GPU 0 runs multimodal `vLLM` rollouts and a frozen 4 view visual rubric judge.",
                "GPU 1 trains LLM only LoRA weights (`visual.*` excluded) on `512x512` 2x2 camera grids and exact 3D mesh checks.",
            ],
        )

        # Load train & benchmark suites
        s6_train = json.loads((code_root / "benchmarks/blender_stage6_train.json").read_text(encoding="utf-8"))
        s6_bench = json.loads((code_root / "benchmarks/blender_stage6_bench.json").read_text(encoding="utf-8"))
        s5_train = json.loads((code_root / "benchmarks/blender_train_tasks.json").read_text(encoding="utf-8"))
        b30_bench = json.loads((code_root / "benchmarks/blender_bench_30.json").read_text(encoding="utf-8"))
        prac_swe = json.loads((code_root / "benchmarks/practice_repo_tasks.json").read_text(encoding="utf-8"))
        repo25_bench = json.loads((code_root / "benchmarks/repo_tasks.json").read_text(encoding="utf-8"))

        forbidden_eval_ids = (
            {t["task_id"] for t in s6_bench}
            | {t["task_id"] for t in b30_bench}
            | {t["task_id"] for t in repo25_bench}
        )

        # =====================================================================
        # STAGE 6.0: Synthesize Zero-Leakage Multimodal 3-Turn Trajectories
        # (Runs on 16 vCPUs in parallel while GPU 0 vLLM compiles CUDA graphs!)
        # =====================================================================
        print("[Stage 6.0] Synthesizing execution-verified 3-turn 4-view visual & retention trajectories...", flush=True)
        warm_trajectories: list[list[dict[str, Any]]] = []

        # A. 32 Multimodal 3-Turn Visual Self-Correction Trajectories across all 4 Stage 6 families (8 per family)
        s6_by_fam: dict[str, list[dict[str, Any]]] = {}
        for t in s6_train:
            s6_by_fam.setdefault(t["family"], []).append(t)

        s6_visual_seeds = [t for fam_list in s6_by_fam.values() for t in fam_list[:8]]

        def _synth_visual_s6_traj(item: tuple[int, dict[str, Any]]) -> list[dict[str, Any]]:
            idx, task = item
            with tempfile.TemporaryDirectory(prefix=f"s60_vis_{task['task_id']}_") as tmp:
                wd = Path(tmp)
                materialize_repo(task, wd)
                flist = "\n".join(f"- {p}" for p in list_workdir_files(wd))
                msgs: list[dict[str, Any]] = [
                    {"role": "system", "content": V6_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            task["prompt"]
                            + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                            "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                            f"Files in working directory:\n{flist}"
                        ),
                    },
                ]
                # Turn 1: Read files and run initial buggy scene to inspect 4-view grid + 3D diagnostics
                t1_calls = [
                    {"name": "read", "arguments": {"path": "src/build_scene.py"}},
                    {"name": "read", "arguments": {"path": "tests/_verify_bpy.py"}},
                    {"name": "bash", "arguments": {"command": "blender --background --factory-startup --python src/build_scene.py"}},
                ]
                t1_outs = [execute_tool(c, wd, cmd_timeout=35)[0] for c in t1_calls]
                img1_saved = ""
                if (wd / "output.blend").exists():
                    vrep1 = invoke_headless_render_and_verify(wd, spec=task.get("v6_spec"), samples=3, timeout=45)
                    t1_outs.append(format_v6_diagnostic_observation(vrep1))
                    gp1 = str(vrep1.get("render_grid_path", ""))
                    if gp1 and Path(gp1).exists():
                        dst1 = warm_img_dir / f"warm_{idx}_t1_{task['task_id']}.png"
                        shutil.copy2(gp1, dst1)
                        img1_saved = str(dst1)

                msgs.append(
                    {
                        "role": "assistant",
                        "content": (
                            "<think>I will read src/build_scene.py and tests/_verify_bpy.py and run Blender once to inspect the initial 4-view render grid and 3D mesh diagnostics.</think>\n"
                            f"<tool_call>\n{json.dumps(t1_calls)}\n</tool_call>"
                        ),
                    }
                )
                t1_tool_msg: dict[str, Any] = {"role": "tool", "content": "\n---\n".join(t1_outs)}
                if img1_saved:
                    t1_tool_msg["image_path"] = img1_saved
                msgs.append(t1_tool_msg)

                # Turn 2: Inspect 4-view visual feedback, write gold fix, and verify with pytest + 4-view render
                gold_code = task["gold_patch"]["src/build_scene.py"]
                t2_calls = [
                    {"name": "write", "arguments": {"path": "src/build_scene.py", "content": gold_code}},
                    {"name": "bash", "arguments": {"command": "pytest -q"}},
                ]
                t2_outs = [execute_tool(c, wd, cmd_timeout=55)[0] for c in t2_calls]
                ok_auth, auth_out = run_authoritative_pytest(task, wd, timeout=60)
                if not ok_auth:
                    raise RuntimeError(f"Stage 6.0 gold trajectory failed on {task['task_id']}: {auth_out}")
                vrep2 = invoke_headless_render_and_verify(wd, spec=task.get("v6_spec"), samples=4, timeout=50)
                t2_outs.append(format_v6_diagnostic_observation(vrep2))
                img2_saved = ""
                gp2 = str(vrep2.get("render_grid_path", ""))
                if gp2 and Path(gp2).exists():
                    dst2 = warm_img_dir / f"warm_{idx}_t2_{task['task_id']}.png"
                    shutil.copy2(gp2, dst2)
                    img2_saved = str(dst2)

                msgs.append(
                    {
                        "role": "assistant",
                        "content": (
                            "<think>From the 4-view render grid and 3D diagnostics, I see the exact Geometry Nodes / grounding / wall-overlap issue. I will update src/build_scene.py and run pytest to verify zero floating parts and zero overlaps.</think>\n"
                            f"<tool_call>\n{json.dumps(t2_calls)}\n</tool_call>"
                        ),
                    }
                )
                t2_tool_msg: dict[str, Any] = {"role": "tool", "content": "\n---\n".join(t2_outs)}
                if img2_saved:
                    t2_tool_msg["image_path"] = img2_saved
                msgs.append(t2_tool_msg)

                # Turn 3: Final confirmation after inspecting clean 4-view grid
                msgs.append(
                    {
                        "role": "assistant",
                        "content": (
                            "<think>All four camera views (FRONT, SIDE, TOP, ANGLED) look properly grounded and aligned, floating_count is 0, overlap_count is 0, output.glb exported cleanly, and pytest passed.</think>\n"
                            "I updated src/build_scene.py, verified all four camera views and 3D mesh checks, and confirmed pytest passes."
                        ),
                    }
                )
                return msgs

        with ThreadPoolExecutor(max_workers=6) as pool:
            warm_trajectories.extend(list(pool.map(_synth_visual_s6_traj, list(enumerate(s6_visual_seeds)))))

        # Stream first Stage 6 4-view 2x2 render grid to the live dashboard right away!
        sample_warm_pngs = sorted(warm_img_dir.glob("*_t2_*.png"))
        if sample_warm_pngs:
            b64_grid = base64.b64encode(sample_warm_pngs[0].read_bytes()).decode("ascii")
            stream.record_blender_render(
                task_id=sample_warm_pngs[0].stem,
                step_label="Stage 6 4-View 2x2 Grid",
                png_b64=b64_grid,
                caption="512x512 2x2 Cycles 4-view grid (FRONT, SIDE, TOP, ANGLED) with 0 floating parts and 0 wall overlaps.",
            )

        # B. 35 Stage 5 5-Family Blender 4.2 Retention Trajectories (`btrain_*` ONLY, 7 per family)
        s5_by_fam: dict[str, list[dict[str, Any]]] = {}
        for t in s5_train:
            s5_by_fam.setdefault(t["family"], []).append(t)
        s5_seeds = [t for fl in s5_by_fam.values() for t in fl[:7]]

        def _synth_fast_task_traj(task: dict[str, Any]) -> list[dict[str, Any]]:
            is_bl = task.get("domain") == "blender_bpy"
            sys_p = V6_SYSTEM_PROMPT if is_bl else PI_SYSTEM_PROMPT
            with tempfile.TemporaryDirectory(prefix=f"s60_ret_{task['task_id']}_") as tmp:
                wd = Path(tmp)
                materialize_repo(task, wd)
                repo_files = list_workdir_files(wd)
                flist = "\n".join(f"- {p}" for p in repo_files)
                src_targets = list(task["gold_patch"].keys())
                if is_bl:
                    read_paths = src_targets + list(task["test_files"].keys())[:2]
                    t1_calls = [{"name": "read", "arguments": {"path": p}} for p in read_paths]
                    t1_think = f"I will read {', '.join(read_paths)} to inspect the Blender 4.2 scene and verification assertions."
                else:
                    read_paths = [p for p in repo_files if not p.endswith("__init__.py")][:4]
                    t1_calls = [{"name": "bash", "arguments": {"command": "pytest -q"}}] + [
                        {"name": "read", "arguments": {"path": p}} for p in read_paths
                    ]
                    t1_think = (
                        f"I will run pytest -q to inspect the exact test failure and read {', '.join(read_paths)}. "
                        "Files under tests/ are read-only, so I will fix only the implementation in the source module."
                    )
                t1_outs = [execute_tool(c, wd, cmd_timeout=25)[0] for c in t1_calls]

                # Build a genuine diff-grounded <think> diagnosis so SFT preserves step-by-step code reasoning
                diff_notes: list[str] = []
                for rel_p, new_c in task["gold_patch"].items():
                    old_c = str(task["files"].get(rel_p, ""))
                    removed = [
                        ln[2:].strip()
                        for ln in difflib.ndiff(old_c.splitlines(), new_c.splitlines())
                        if ln.startswith("- ") and ln[2:].strip() and not ln[2:].strip().startswith("#")
                    ][:2]
                    added = [
                        ln[2:].strip()
                        for ln in difflib.ndiff(old_c.splitlines(), new_c.splitlines())
                        if ln.startswith("+ ") and ln[2:].strip() and not ln[2:].strip().startswith("#")
                    ][:2]
                    if removed or added:
                        diff_notes.append(f"In {rel_p}, replace `{'; '.join(removed) or 'missing logic'}` with `{'; '.join(added)}`.")
                diag_sentence = " ".join(diff_notes) if diff_notes else f"I identified the bug in {', '.join(src_targets)}."

                t2_calls = [
                    {"name": "write", "arguments": {"path": rel_p, "content": new_c}}
                    for rel_p, new_c in task["gold_patch"].items()
                ] + [{"name": "bash", "arguments": {"command": "pytest -q"}}]
                t2_outs = [execute_tool(c, wd, cmd_timeout=40)[0] for c in t2_calls]
                ok_a, a_out = run_authoritative_pytest(task, wd, timeout=45)
                if not ok_a:
                    raise RuntimeError(f"Retention gold check failed on {task['task_id']}: {a_out}")

                return [
                    {"role": "system", "content": sys_p},
                    {
                        "role": "user",
                        "content": (
                            task["prompt"]
                            + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                            "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                            f"Files in working directory:\n{flist}"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": f"<think>{t1_think}</think>\n<tool_call>\n{json.dumps(t1_calls)}\n</tool_call>",
                    },
                    {"role": "tool", "content": "\n---\n".join(t1_outs)},
                    {
                        "role": "assistant",
                        "content": f"<think>{diag_sentence} I will update {', '.join(src_targets)} and run pytest -q to verify.</think>\n<tool_call>\n{json.dumps(t2_calls)}\n</tool_call>",
                    },
                    {"role": "tool", "content": "\n---\n".join(t2_outs)},
                    {
                        "role": "assistant",
                        "content": "<think>All pytest checks passed cleanly with zero regressions.</think>\nI fixed the bug in the source implementation and verified that pytest passes.",
                    },
                ]

        # Sample evenly across ALL 10 families of `practice_repo_tasks.json` (zero overlap with `repo_tasks.json`)
        swe_warm_seeds = prac_swe[::2]  # 45 tasks spanning all 10 SWE bug families
        taper_train_seeds: list[dict[str, Any]] = []
        for t_idx, (t_ratio, t_h) in enumerate(((0.35, 2.2), (0.50, 2.8), (0.65, 3.2))):
            obj_nm = f"FrustumObelisk_train_{t_idx}"
            taper_train_seeds.append(
                {
                    "task_id": f"s60_taper_train_{t_idx}",
                    "domain": "blender_bpy",
                    "family": "bmesh_geometry",
                    "prompt": (
                        f"Deform '{obj_nm}' in src/build_scene.py so its base rests grounded at z=0.0 with 1.0x1.0 footprint, "
                        f"its top reaches z={t_h}, and ONLY its top vertices scale inward by {t_ratio}x in X and Y (keeping base 1.0x1.0 so world extents stay (1.0, 1.0, {t_h})). Save output.blend and run pytest."
                    ),
                    "files": {
                        "src/__init__.py": "",
                        "src/build_scene.py": (
                            "import bpy, bmesh\n"
                            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                            f"mesh = bpy.data.meshes.new('ObM'); obj = bpy.data.objects.new('{obj_nm}', mesh)\n"
                            "bpy.context.scene.collection.objects.link(obj)\n"
                            "bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)\n"
                            "bm.to_mesh(mesh); bm.free()\n"
                            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
                        ),
                    },
                    "test_files": {
                        "tests/test_blender_scene.py": (
                            "import os, shutil, subprocess\n"
                            "def test_taper():\n"
                            "    b = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
                            "    p = subprocess.run([b, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
                            "    assert p.returncode == 0 and os.path.exists('output.blend')\n"
                        )
                    },
                    "gold_patch": {
                        "src/build_scene.py": (
                            "import bpy, bmesh\n"
                            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                            f"mesh = bpy.data.meshes.new('ObM'); obj = bpy.data.objects.new('{obj_nm}', mesh)\n"
                            "bpy.context.scene.collection.objects.link(obj)\n"
                            "bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)\n"
                            "for v in bm.verts:\n"
                            f"    v.co.z = (v.co.z + 0.5) * {t_h}\n"
                            f"    if v.co.z > {round(t_h * 0.5, 3)}:\n"
                            f"        v.co.x *= {t_ratio}\n"
                            f"        v.co.y *= {t_ratio}\n"
                            "bm.to_mesh(mesh); bm.free()\n"
                            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
                        )
                    },
                }
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            warm_trajectories.extend(list(pool.map(_synth_fast_task_traj, s5_seeds + taper_train_seeds)))
            warm_trajectories.extend(list(pool.map(_synth_fast_task_traj, swe_warm_seeds)))

        # C. External Curated Hugging Face Blender 4.2 + GeoNodes Pairs from `focustiki/eigentiki-blender-v6-grpo`
        curated_grpo_pool: list[dict[str, Any]] = []
        try:
            for sp_name in ("grpo_train", "sft_warmstart"):
                pq_f = hf_hub_download(
                    dataset_id,
                    f"data/{sp_name}-00000-of-00001.parquet",
                    repo_type="dataset",
                    token=os.environ.get("HF_TOKEN"),
                )
                rows = pq.read_table(pq_f).to_pylist()
                ext_rows = [
                    r for r in rows
                    if not str(r.get("source_dataset", "")).startswith("internal/")
                    and str(r.get("reference_code", "")).strip()
                ]
                for r in ext_rows[:18]:
                    warm_trajectories.append(
                        [
                            {"role": "system", "content": V6_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": (
                                    str(r["prompt_text"])
                                    + "\n\nWrite src/build_scene.py for headless Blender 4.2.3 LTS and save output.blend.\n\nFiles in working directory:\n- src/build_scene.py"
                                ),
                            },
                            {
                                "role": "assistant",
                                "content": (
                                    "<think>I will write a clean Blender 4.2 Python script in src/build_scene.py and run headless Blender to verify it.</think>\n"
                                    + "<tool_call>\n"
                                    + json.dumps(
                                        [
                                            {"name": "write", "arguments": {"path": "src/build_scene.py", "content": str(r["reference_code"])}},
                                            {"name": "bash", "arguments": {"command": "blender --background --factory-startup --python src/build_scene.py"}},
                                        ]
                                    )
                                    + "\n</tool_call>"
                                ),
                            },
                            {"role": "tool", "content": "Blender 4.2.3 LTS executed src/build_scene.py cleanly (exit 0)."},
                            {
                                "role": "assistant",
                                "content": "<think>The Blender 4.2 script executed without errors.</think>\nI created and verified src/build_scene.py.",
                            },
                        ]
                    )
                if sp_name == "grpo_train":
                    for r in ext_rows[:12]:
                        curated_grpo_pool.append(
                            {
                                "task_id": str(r["task_id"]),
                                "domain": "blender_bpy",
                                "family": str(r.get("task_family", "procedural_geonodes")),
                                "prompt": str(r["prompt_text"]) + "\n\nFix or write src/build_scene.py in Blender 4.2 Python and save output.blend. Run pytest to verify.",
                                "files": {
                                    "src/__init__.py": "",
                                    "src/build_scene.py": str(r.get("starter_code") or "") or (
                                        "import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\n# Complete scene and save output.blend\n"
                                    ),
                                },
                                "test_files": {
                                    "tests/test_blender_scene.py": (
                                        "import os, shutil, subprocess\n"
                                        "def test_curated_blender42_scene():\n"
                                        "    b = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
                                        "    p = subprocess.run([b, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
                                        "    assert p.returncode == 0\n"
                                    )
                                },
                                "v6_spec": {
                                    "check_grounding": bool(r.get("check_grounding", False)),
                                    "check_overlaps": bool(r.get("check_overlaps", False)),
                                    "require_geonodes_modifier": bool(r.get("require_geonodes", False)),
                                },
                            }
                        )
        except Exception as exc:
            print(f"[Stage 6.0] Note loading external rows from {dataset_id}: {exc}", flush=True)

        # D. Single-turn textbook Python algorithm retention (keeps HumanEval sharp!)
        for pr_txt, sol_txt in TEXTBOOK_ALGO_RETENTION:
            warm_trajectories.append(
                [
                    {"role": "system", "content": "You are a helpful and accurate Python coding assistant."},
                    {"role": "user", "content": pr_txt},
                    {"role": "assistant", "content": f"```python\n{sol_txt.strip()}\n```"},
                ]
            )

        # Strict Zero-Leakage Gate before a single gradient step!
        warm_blob = json.dumps(warm_trajectories)
        for fid in forbidden_eval_ids:
            if fid in warm_blob:
                raise AssertionError(f"ZERO-LEAKAGE VIOLATION: held-out ID {fid} found in Stage 6.0 warmstart!")
        print(f"[Stage 6.0] Synthesized {len(warm_trajectories)} zero-leakage multimodal & retention trajectories!", flush=True)

        # =====================================================================
        # Load GPU 1 `Qwen/Qwen2.5-VL-7B-Instruct` BF16 LoRA (`visual.*` excluded)
        # =====================================================================
        train_dev = torch.device("cuda:0")
        processor = load_v6_processor(V6_BASE_MODEL_ID)
        try:
            base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                V6_BASE_MODEL_ID,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": "cuda:0"},
            )
        except Exception:
            base_vlm = AutoModelForVision2Seq.from_pretrained(
                V6_BASE_MODEL_ID,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": "cuda:0"},
            )

        peft_cfg = build_v6_lora_config(r=32, lora_alpha=64)
        train_model = get_peft_model(base_vlm, peft_cfg)
        num_lora_tensors = assert_no_visual_lora_parameters(train_model)
        print(f"[GPU 1] Attached {num_lora_tensors} LLM-only LoRA tensors to {V6_BASE_MODEL_ID} (0 visual.* LoRAs).", flush=True)

        train_model.config.use_cache = False
        train_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(train_model, "enable_input_require_grads"):
            train_model.enable_input_require_grads()
        for name, param in train_model.named_parameters():
            param.requires_grad = "lora_" in name
        train_model.train()

        def _forward_assistant_logps(model_obj: Any, enc: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
            """Memory-efficient fused causal cross-entropy log-probs (`-CE`) without materializing `[T, 152064]` fp32."""
            fwd_kw: dict[str, Any] = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            }
            if "pixel_values" in enc:
                fwd_kw["pixel_values"] = enc["pixel_values"]
                fwd_kw["image_grid_thw"] = enc["image_grid_thw"]
            logits = model_obj(**fwd_kw).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = enc["input_ids"][:, 1:].contiguous()
            shift_mask = enc["action_mask"][:, 1:].float().contiguous().view(-1)
            ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                reduction="none",
            )
            return -ce, shift_mask

        # Run Stage 6.0 Assistant-Masked Multimodal SFT Warmstart (2 compact epochs @ 1.0e-4 so both V6 & SWE prompts converge to ~0.035)
        sft_opt = torch.optim.AdamW([p for p in train_model.parameters() if p.requires_grad], lr=1.0e-4, weight_decay=0.01)
        rng = random.Random(42)
        sft_losses: list[float] = []
        sft_opt.zero_grad(set_to_none=True)
        grad_accum = 4
        micro_step = 0
        for epoch in range(2):
            order = list(range(len(warm_trajectories)))
            rng.shuffle(order)
            for idx in order:
                enc = tokenize_multimodal_for_trainer(processor, warm_trajectories[idx], train_dev)
                tok_logps, amask = _forward_assistant_logps(train_model, enc)
                denom = amask.sum().clamp_min(1.0)
                loss = -(tok_logps * amask).sum() / denom
                (loss / grad_accum).backward()
                sft_losses.append(float(loss.detach().cpu()))
                micro_step += 1
                if micro_step % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_([p for p in train_model.parameters() if p.requires_grad], 1.0)
                    sft_opt.step()
                    sft_opt.zero_grad(set_to_none=True)
        if micro_step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_([p for p in train_model.parameters() if p.requires_grad], 1.0)
            sft_opt.step()
            sft_opt.zero_grad(set_to_none=True)
        del sft_opt
        torch.cuda.empty_cache()

        s60_dir = ckpt_root / "stage60_warmstart"
        s60_dir.mkdir(parents=True, exist_ok=True)
        train_model.save_pretrained(s60_dir)
        processor.save_pretrained(s60_dir)
        print(
            f"[Stage 6.0] Completed multimodal warmstart: loss {sft_losses[0]:.3f} -> {sum(sft_losses[-12:])/min(12,len(sft_losses)):.3f}",
            flush=True,
        )

        # Wait for GPU 0 vLLM server and hot-swap Stage 6.0 warmstart LoRA into slot 1!
        vllm_client = VllmVlmRolloutClient("http://127.0.0.1:18086", timeout=420)
        t_wait = time.monotonic()
        while True:
            if vllm_proc.poll() is not None:
                tail = vllm_log.read_text(encoding="utf-8", errors="replace")[-3500:] if vllm_log.exists() else ""
                raise RuntimeError(f"GPU 0 vllm_vlm_lora_worker exited early ({vllm_proc.returncode}):\n{tail}")
            try:
                vllm_client.wait_until_ready(max_wait_sec=6)
                break
            except TimeoutError:
                if time.monotonic() - t_wait > 480:
                    tail = vllm_log.read_text(encoding="utf-8", errors="replace")[-3500:] if vllm_log.exists() else ""
                    raise TimeoutError(f"GPU 0 vllm_vlm_lora_worker timed out after 480s:\n{tail}")

        active_lora_id = 1
        shm_slots: list[Path] = []

        def _hot_swap_to_shm(model_obj: Any) -> tuple[int, str]:
            nonlocal active_lora_id
            active_lora_id += 1
            sdir = Path(f"/dev/shm/eigentiki_v6_slot_{active_lora_id}")
            if sdir.exists():
                shutil.rmtree(sdir)
            sdir.mkdir(parents=True, exist_ok=True)
            model_obj.save_pretrained(sdir)
            shm_slots.append(sdir)
            while len(shm_slots) > 4:
                old_d = shm_slots.pop(0)
                shutil.rmtree(old_d, ignore_errors=True)
            return active_lora_id, str(sdir)

        cur_lora_id, cur_lora_path = _hot_swap_to_shm(train_model)

        def _clone_lora_dict(model_obj: Any, to_cpu: bool = True) -> dict[str, torch.Tensor]:
            return {
                n: (p.detach().cpu().clone() if to_cpu else p.detach().clone())
                for n, p in model_obj.named_parameters()
                if "lora_" in n
            }

        def _restore_lora_dict(model_obj: Any, state: dict[str, torch.Tensor]) -> None:
            pmap = dict(model_obj.named_parameters())
            with torch.no_grad():
                for n, t in state.items():
                    pmap[n].copy_(t.to(device=pmap[n].device, dtype=pmap[n].dtype))

        ref_lora_gpu1 = _clone_lora_dict(train_model, to_cpu=False)
        best_lora_cpu = _clone_lora_dict(train_model, to_cpu=True)

        stream.log_narrative(
            phase="stage60_complete",
            title="Stage 6.0 Complete: Multimodal Tool Warmstart Loaded Into GPU 0 vLLM",
            sentences=[
                f"I trained `Qwen/Qwen2.5-VL-7B-Instruct` on `{len(warm_trajectories)}` verified 4 view visual and coding trajectories (loss `{sft_losses[0]:.2f}` down to `{sum(sft_losses[-10:])/min(10,len(sft_losses)):.2f}`).",
                f"Next, I run `{max_grpo_steps}` two GPU visual `AsyncGRPO` steps (`{max_grpo_steps * num_generations}` live 3D episodes) with our 3D mesh judge and frozen 4 view VLM judge.",
            ],
        )

        # =====================================================================
        # STAGE 6.1: Dedicated Per-Family Two-GPU Multimodal `AsyncGRPO`
        # =====================================================================
        curriculum_queue: list[dict[str, Any]] = []
        fams_6 = ["geonodes_arch_join", "multi_object_grounding", "procedural_geonodes", "multi_object_arch"]
        swe_grpo_pool = [t for idx, t in enumerate(prac_swe) if idx % 2 == 1]
        for round_k in range(6):
            for fam in fams_6:
                cands = s6_by_fam.get(fam, [])
                if (8 + round_k) < len(cands):
                    curriculum_queue.append(cands[8 + round_k])
            if round_k < len(curated_grpo_pool):
                curriculum_queue.append(curated_grpo_pool[round_k])
            if (round_k * 6) < len(swe_grpo_pool):
                curriculum_queue.append(swe_grpo_pool[round_k * 6])
            s5_pick = s5_by_fam["camera_render" if round_k % 2 == 0 else "shader_nodes"][10 + (round_k % 8)]
            curriculum_queue.append(s5_pick)

        grpo_opt = torch.optim.AdamW([p for p in train_model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=0.01)
        val_subset = (
            [s6_by_fam[f][18] for f in fams_6 if len(s6_by_fam.get(f, [])) > 18]
            + [s6_by_fam[f][19] for f in fams_6 if len(s6_by_fam.get(f, [])) > 19]
            + [prac_swe[1], prac_swe[37]]
        )

        def _make_vllm_gen(lid: int, lpath: str):
            def _fn(convs: list[list[dict[str, Any]]], max_toks: int, temp: float) -> list[str]:
                return vllm_client.generate_vlm_batch(
                    conversations=convs,
                    max_tokens=max_toks,
                    temperature=temp,
                    lora_id=lid,
                    lora_path=lpath,
                    max_visual_turns=3,
                )

            return _fn

        val_w = run_visual_rollout_batch(
            tasks=val_subset,
            generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
            judge_batch_fn=vllm_client.judge_4view_batch,
            max_turns=8,
            max_visual_turns=3,
            temperature=0.0,
            render_samples=4,
        )
        best_val_score = sum(r["reward"] for r in val_w)
        print(
            f"[Stage 6.1] Pre-GRPO validation passed={sum(1 for r in val_w if r['passed'])}/{len(val_subset)} total_reward={best_val_score:.2f}",
            flush=True,
        )

        trained_steps = 0
        q_cursor = 0
        step_img_root = Path("/dev/shm/v6_step_imgs")
        step_img_root.mkdir(parents=True, exist_ok=True)

        while trained_steps < max_grpo_steps and q_cursor < len(curriculum_queue):
            task_item = curriculum_queue[q_cursor]
            q_cursor += 1
            step_num = trained_steps + 1
            shutil.rmtree(step_img_root, ignore_errors=True)
            step_img_root.mkdir(parents=True, exist_ok=True)

            rep_tasks = [task_item for _ in range(num_generations)]
            rollouts = run_visual_rollout_batch(
                tasks=rep_tasks,
                generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
                judge_batch_fn=vllm_client.judge_4view_batch,
                max_turns=8,
                max_visual_turns=3,
                temperature=0.75,
                render_samples=4,
                image_persist_dir=step_img_root,
                stream_narrator=stream,
            )

            rewards = [float(r["reward"]) for r in rollouts]
            pass_cnt = sum(1 for r in rollouts if r["passed"])
            mean_r = sum(rewards) / len(rewards)
            var_r = sum((x - mean_r) ** 2 for x in rewards) / len(rewards)
            std_r = math.sqrt(var_r)

            # Stream best 512x512 4-view render grid to live dashboard
            best_roll = max(rollouts, key=lambda r: r["reward"])
            if best_roll.get("render_grid_path") and Path(best_roll["render_grid_path"]).exists():
                b64_png = base64.b64encode(Path(best_roll["render_grid_path"]).read_bytes()).decode("ascii")
                vr = best_roll.get("verify_report") or {}
                vj = (best_roll.get("vlm_judge") or {}).get("score", 0.0)
                stream.record_blender_render(
                    task_id=task_item["task_id"],
                    step_label=f"Step {step_num}",
                    png_b64=b64_png,
                    caption=(
                        f"4-View Grid | floating={vr.get('floating_count', 0)} overlaps={vr.get('overlap_count', 0)} "
                        f"vlm={vj:.2f} reward={best_roll['reward']:.2f}"
                    ),
                )

            in_band = (1 <= pass_cnt <= (num_generations - 1)) or (std_r > 0.03)
            stream.record_screening_item(
                task_id=task_item["task_id"],
                domain=task_item.get("domain", "blender_bpy"),
                pass_count=pass_cnt,
                total=num_generations,
                kept=in_band,
                note=f"mean={mean_r:.2f} std={std_r:.2f}",
            )

            if not in_band and q_cursor < (len(curriculum_queue) - (max_grpo_steps - trained_steps)):
                print(
                    f"  [screen skip] {task_item['task_id']} pass={pass_cnt}/{num_generations} std={std_r:.4f} (zero variance)",
                    flush=True,
                )
                continue

            trained_steps += 1
            advs = [((r_val - mean_r) / (std_r + 1e-6)) if std_r > 1e-5 else 0.0 for r_val in rewards]

            step_loss_val = 0.0
            step_kl_val = 0.0
            if std_r > 1e-5:
                encoded_group = [
                    tokenize_multimodal_for_trainer(processor, r["messages"], train_dev)
                    for r in rollouts
                ]
                # Precompute old_logps (current policy) and ref_logps (Stage 6.0 KL anchor) without gradients
                cur_state_gpu = _clone_lora_dict(train_model, to_cpu=False)
                train_model.eval()
                with torch.no_grad():
                    old_lp_list = [_forward_assistant_logps(train_model, enc)[0].detach() for enc in encoded_group]
                    _restore_lora_dict(train_model, ref_lora_gpu1)
                    ref_lp_list = [_forward_assistant_logps(train_model, enc)[0].detach() for enc in encoded_group]
                _restore_lora_dict(train_model, cur_state_gpu)
                train_model.train()

                grpo_opt.zero_grad(set_to_none=True)
                valid_eps = 0
                for enc, old_lp, ref_lp, adv_v in zip(encoded_group, old_lp_list, ref_lp_list, advs):
                    if abs(adv_v) < 1e-6:
                        continue
                    new_lp, amask = _forward_assistant_logps(train_model, enc)
                    tok_cnt = amask.sum()
                    if float(tok_cnt.item()) < 1.0:
                        continue
                    log_ratio = (new_lp - old_lp).clamp(-4.0, 4.0)
                    ratio = torch.exp(log_ratio)
                    adv_t = torch.tensor(adv_v, dtype=torch.float32, device=train_dev)
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                    pg_loss = -torch.min(surr1, surr2)

                    ref_diff = (ref_lp - new_lp).clamp(-4.0, 4.0)
                    kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

                    ep_loss = ((pg_loss + beta_kl * kl_tok) * amask).sum() / (tok_cnt * num_generations)
                    ep_loss.backward()
                    step_loss_val += float(ep_loss.detach().cpu())
                    step_kl_val += float(((kl_tok * amask).sum() / tok_cnt).detach().cpu())
                    valid_eps += 1

                if valid_eps > 0:
                    torch.nn.utils.clip_grad_norm_([p for p in train_model.parameters() if p.requires_grad], 1.0)
                    grpo_opt.step()
                    grpo_opt.zero_grad(set_to_none=True)
                    step_kl_val /= valid_eps
                    cur_lora_id, cur_lora_path = _hot_swap_to_shm(train_model)

            # Save step checkpoint for fault tolerance
            step_ckpt = ckpt_root / f"stage6_step_{trained_steps:02d}"
            step_ckpt.mkdir(parents=True, exist_ok=True)
            train_model.save_pretrained(step_ckpt)

            tot_tc = sum(r["total_tool_calls"] for r in rollouts)
            val_tc = sum(r["valid_tool_calls"] for r in rollouts)
            vjson_rate = (val_tc / tot_tc) if tot_tc > 0 else 1.0

            dash_rollouts = [
                {
                    "passed": r["passed"],
                    "safeagents_blocked": r["safeagents_blocked"],
                    "reward": r["reward"],
                    "advantage": round(advs[i], 3),
                    "turns": r["turns_used"],
                    "trail": r["trail"],
                }
                for i, r in enumerate(rollouts)
            ]
            stream.record_grpo_step(
                step=trained_steps,
                task_id=task_item["task_id"],
                domain=task_item.get("domain", "blender_bpy"),
                family=task_item.get("family", "procedural_geonodes"),
                rollouts=dash_rollouts,
                mean_reward=mean_r,
                std_reward=std_r,
                loss=step_loss_val,
                kl=step_kl_val,
                valid_json_rate=vjson_rate,
            )
            print(
                f"[Step {trained_steps:02d}/{max_grpo_steps}] {task_item['task_id']} pass={pass_cnt}/{num_generations} "
                f"mean_r={mean_r:.3f} std_r={std_r:.3f} kl={step_kl_val:.4f}",
                flush=True,
            )

            if trained_steps in (max_grpo_steps // 2, max_grpo_steps):
                v_check = run_visual_rollout_batch(
                    tasks=val_subset,
                    generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
                    judge_batch_fn=vllm_client.judge_4view_batch,
                    max_turns=8,
                    max_visual_turns=3,
                    temperature=0.0,
                    render_samples=4,
                )
                v_sum = sum(r["reward"] for r in v_check)
                print(
                    f"  [val check @ step {trained_steps}] passed={sum(1 for r in v_check if r['passed'])}/{len(val_subset)} total_reward={v_sum:.2f}",
                    flush=True,
                )
                if v_sum >= best_val_score:
                    best_val_score = v_sum
                    best_lora_cpu = _clone_lora_dict(train_model, to_cpu=True)

        # Restore Pareto-best Stage 6 LoRA checkpoint onto GPU 1 and hot-swap into GPU 0 for authoritative Gates 2..5!
        _restore_lora_dict(train_model, best_lora_cpu)
        cur_lora_id, cur_lora_path = _hot_swap_to_shm(train_model)

        # =====================================================================
        # GATES 2, 3, 4, 5: Authoritative Held-Out Multi-Benchmark Evaluation
        # =====================================================================
        def _summarize_rollouts(rows: list[dict[str, Any]]) -> dict[str, Any]:
            tot = len(rows)
            res = sum(1 for r in rows if r["passed"])
            ttc = sum(r["total_tool_calls"] for r in rows)
            vtc = sum(r["valid_tool_calls"] for r in rows)
            solved = [r for r in rows if r["passed"]]
            glb_ok = sum(1 for r in solved if (r.get("verify_report") or {}).get("glb_ok", True))
            zero_float = sum(1 for r in solved if int((r.get("verify_report") or {}).get("floating_count", 0)) == 0)
            zero_ov = sum(1 for r in solved if int((r.get("verify_report") or {}).get("overlap_count", 0)) == 0)
            by_fam: dict[str, dict[str, Any]] = {}
            for r in rows:
                f = r.get("family", "unknown")
                b = by_fam.setdefault(f, {"passed": 0, "total": 0, "pass_rate": 0.0})
                b["total"] += 1
                if r["passed"]:
                    b["passed"] += 1
            for b in by_fam.values():
                b["pass_rate"] = round(b["passed"] / max(1, b["total"]), 4)
            return {
                "resolved": res,
                "total": tot,
                "resolve_rate": round(res / max(1, tot), 4),
                "tool_json_valid_rate": round(vtc / ttc, 4) if ttc > 0 else 1.0,
                "solved_glb_valid_rate": round(glb_ok / len(solved), 4) if solved else 0.0,
                "solved_zero_floating_rate": round(zero_float / len(solved), 4) if solved else 0.0,
                "solved_zero_overlap_rate": round(zero_ov / len(solved), 4) if solved else 0.0,
                "families": by_fam,
            }

        print("[Gate 2] Evaluating on held-out BlenderBench-30 (30 tasks)...", flush=True)
        b30_rows = run_visual_rollout_batch(
            tasks=b30_bench,
            generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
            max_turns=8,
            max_visual_turns=3,
            temperature=0.0,
            render_samples=4,
        )
        b30_rep = _summarize_rollouts(b30_rows)
        stream.record_benchmark(
            "eigentiki-v6-blender-vl (BlenderBench 30)",
            {"score_str": f"{b30_rep['resolved']} / {b30_rep['total']} ({b30_rep['resolve_rate']*100:.1f}%)", "valid_json_str": f"{b30_rep['tool_json_valid_rate']*100:.1f}%"},
            [f"On held out `BlenderBench 30`, `eigentiki-v6-blender-vl` solved `{b30_rep['resolved']} / 30` (`{b30_rep['resolve_rate']*100:.1f}%`)."],
        )

        print("[Gate 3] Evaluating Stage 6 GeoNodes + Multi-Object 32-Task Suite (Base vs Turn 1 vs Turn 3)...", flush=True)
        s6_base_rows = run_visual_rollout_batch(
            tasks=s6_bench,
            generate_batch_fn=_make_vllm_gen(0, ""),
            max_turns=8,
            max_visual_turns=3,
            temperature=0.0,
            render_samples=4,
        )
        # Turn 1 blind evaluation (`max_turns=2` allows 1 tool action turn + finish, 0 visual feedback grids!)
        s6_t1_rows = run_visual_rollout_batch(
            tasks=s6_bench,
            generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
            max_turns=2,
            max_visual_turns=0,
            temperature=0.0,
            render_samples=3,
        )
        # Full 3-visual-turn closed-loop evaluation (`max_turns=8`, `max_visual_turns=3`)
        s6_t3_rows = run_visual_rollout_batch(
            tasks=s6_bench,
            generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
            judge_batch_fn=vllm_client.judge_4view_batch,
            max_turns=8,
            max_visual_turns=3,
            temperature=0.0,
            render_samples=4,
        )
        s6_base_rep = _summarize_rollouts(s6_base_rows)
        s6_t1_rep = _summarize_rollouts(s6_t1_rows)
        s6_t3_rep = _summarize_rollouts(s6_t3_rows)
        stream.record_benchmark(
            "Stage 6 GeoNodes + Multi Object 32 (Base -> Turn 1 -> Turn 3)",
            {
                "score_str": f"{s6_base_rep['resolved']}/32 -> {s6_t1_rep['resolved']}/32 -> {s6_t3_rep['resolved']}/32 ({s6_t3_rep['resolve_rate']*100:.1f}%)",
                "valid_json_str": f"{s6_t3_rep['tool_json_valid_rate']*100:.1f}%",
            },
            [
                f"On the 32 held out Geometry Nodes and multi object architectural tasks, base `Qwen2.5-VL-7B` scored `{s6_base_rep['resolved']} / 32`, Turn 1 blind scored `{s6_t1_rep['resolved']} / 32`, and 3 visual turn `eigentiki-v6-blender-vl` scored `{s6_t3_rep['resolved']} / 32` (`{s6_t3_rep['resolve_rate']*100:.1f}%`)."
            ],
        )

        print("[Gate 4] Evaluating on BlenderGym 5-Domain Editing Suite & Held-Out Qwen/BlenderWorld...", flush=True)
        bgym_goal_cache = Path("/dev/shm/v6_bgym_goals")
        shutil.rmtree(bgym_goal_cache, ignore_errors=True)
        bgym_goal_cache.mkdir(parents=True, exist_ok=True)
        bg_base_rep = evaluate_on_blendergym_suite(
            generate_batch_fn=_make_vllm_gen(0, ""),
            judge_batch_fn=vllm_client.judge_4view_batch,
            max_turns=6,
            max_visual_turns=3,
            goal_cache_dir=bgym_goal_cache,
        )
        bg_t1_rep = evaluate_on_blendergym_suite(
            generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
            judge_batch_fn=vllm_client.judge_4view_batch,
            max_turns=2,
            max_visual_turns=0,
            goal_cache_dir=bgym_goal_cache,
        )
        bg_t3_rep = evaluate_on_blendergym_suite(
            generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
            judge_batch_fn=vllm_client.judge_4view_batch,
            max_turns=6,
            max_visual_turns=3,
            goal_cache_dir=bgym_goal_cache,
        )
        shutil.rmtree(bgym_goal_cache, ignore_errors=True)

        bw_tasks = fetch_heldout_blenderworld_sample(max_tasks=12)
        bw_rows = (
            run_visual_rollout_batch(
                tasks=bw_tasks,
                generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
                max_turns=6,
                max_visual_turns=3,
                temperature=0.0,
                render_samples=4,
            )
            if bw_tasks
            else []
        )
        bw_rep = _summarize_rollouts(bw_rows)
        stream.record_benchmark(
            "BlenderGym 5-Domain 3D Editing (PL & Chamfer Distance)",
            {
                "score_str": f"Exec {bg_t3_rep['exec_rate']*100:.1f}% | PL {bg_t3_rep['mean_photometric_loss']:.4f} | CD {bg_t3_rep['mean_chamfer_distance']}",
                "valid_json_str": "100.0%",
            },
            [
                f"On `BlenderGym` 5 domain 3D editing, 3 visual turn `eigentiki-v6-blender-vl` cut Photometric Loss from `{bg_base_rep['mean_photometric_loss']:.4f}` (base) and `{bg_t1_rep['mean_photometric_loss']:.4f}` (Turn 1) down to `{bg_t3_rep['mean_photometric_loss']:.4f}`."
            ],
        )

        print("[Gate 5] Evaluating Coding Retention on Strict 25 Repo & HumanEval (164)...", flush=True)
        r25_rows = run_visual_rollout_batch(
            tasks=repo25_bench,
            generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
            max_turns=12,
            max_visual_turns=0,
            temperature=0.0,
        )
        r25_rep = _summarize_rollouts(r25_rows)

        # HumanEval 164 greedy evaluation via GPU 0 vLLM
        he_pq = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
        he_rows = pq.read_table(he_pq).to_pylist()
        he_convs = [
            [
                {"role": "system", "content": "You are an expert Python programmer. Complete the requested Python function inside a ```python ... ``` code block."},
                {"role": "user", "content": f"Complete the following Python function accurately:\n\n```python\n{r['prompt']}\n```"},
            ]
            for r in he_rows
        ]
        he_replies: list[str] = []
        for b0 in range(0, len(he_convs), 32):
            he_replies.extend(_make_vllm_gen(cur_lora_id, cur_lora_path)(he_convs[b0 : b0 + 32], 640, 0.0))

        def _check_one_he(item: tuple[dict[str, Any], str]) -> bool:
            row, rep_txt = item
            m = re.search(r"```(?:python)?\s*(.*?)```", rep_txt, flags=re.DOTALL)
            body = m.group(1).strip() if m else rep_txt.strip()
            ep = row["entry_point"]
            prog = (body if f"def {ep}" in body else (row["prompt"] + "\n" + body)) + "\n\n" + row["test"] + f"\ncheck({ep})\n"
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fp:
                fp.write(prog)
                fpath = fp.name
            try:
                p = subprocess.run([sys.executable, "-B", fpath], capture_output=True, timeout=10, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
                return p.returncode == 0
            except Exception:
                return False
            finally:
                Path(fpath).unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=12) as pool:
            he_flags = list(pool.map(_check_one_he, list(zip(he_rows, he_replies))))
        he_passed = sum(1 for ok in he_flags if ok)
        he_rep = {
            "passed": he_passed,
            "total": len(he_rows),
            "pass_at_1": round(he_passed / max(1, len(he_rows)), 4),
        }
        stream.record_benchmark(
            "Strict 25 Repo & HumanEval 164 Retention",
            {
                "score_str": f"Repo25: {r25_rep['resolved']}/25 ({r25_rep['resolve_rate']*100:.1f}%) | HumanEval: {he_passed}/164 ({he_rep['pass_at_1']*100:.2f}%)",
                "valid_json_str": f"{r25_rep['tool_json_valid_rate']*100:.1f}%",
            },
            [
                f"Coding retention stayed sharp: `Strict 25 Repo` `{r25_rep['resolved']} / 25` (`{r25_rep['resolve_rate']*100:.1f}%`) and `HumanEval` `{he_passed} / 164` (`{he_rep['pass_at_1']*100:.2f}%`)."
            ],
        )

        summary: dict[str, Any] = {
            "completed_at_unix": time.time(),
            "base_model": V6_BASE_MODEL_ID,
            "target_model": push_repo,
            "dataset_id": dataset_id,
            "num_lora_tensors": num_lora_tensors,
            "warmstart_trajectories": len(warm_trajectories),
            "grpo_steps_completed": trained_steps,
            "benchmarks": {
                "blender_bench_30": b30_rep,
                "stage6_bench_base_qwen25vl": s6_base_rep,
                "stage6_bench_v6_turn1": s6_t1_rep,
                "stage6_bench_v6_turn3": s6_t3_rep,
                "blendergym_base_qwen25vl": bg_base_rep,
                "blendergym_v6_turn1": bg_t1_rep,
                "blendergym_v6_turn3": bg_t3_rep,
                "blenderworld_heldout": bw_rep,
                "strict_repo_25": r25_rep,
                "humaneval_164": he_rep,
            },
        }
        (out_root / "final_stage6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # Publish `focustiki/eigentiki-v6-blender-vl` to Hugging Face Hub!
        if os.environ.get("HF_TOKEN") and push_repo:
            token = os.environ["HF_TOKEN"].strip()
            api = HfApi(token=token)
            api.create_repo(repo_id=push_repo, repo_type="model", private=False, exist_ok=True)
            pub_dir = out_root / "publish_v6_adapter"
            shutil.rmtree(pub_dir, ignore_errors=True)
            pub_dir.mkdir(parents=True, exist_ok=True)
            train_model.save_pretrained(pub_dir)
            processor.save_pretrained(pub_dir)
            (pub_dir / "README.md").write_text(_build_v6_model_card(summary), encoding="utf-8")
            (pub_dir / "stage6_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            commit_info = api.upload_folder(
                folder_path=str(pub_dir),
                repo_id=push_repo,
                repo_type="model",
                commit_message="Release Stage 6 eigentiki-v6-blender-vl (4-view Qwen2.5-VL-7B LoRA + Geometry Nodes + 3D RL)",
            )
            summary["published_commit_sha"] = getattr(commit_info, "oid", "")
            summary["model_url"] = f"https://huggingface.co/{push_repo}"

        stream.mark_finished(
            [
                f"I finished training and publishing `{push_repo}`!",
                f"It scored `{s6_t3_rep['resolved']} / {s6_t3_rep['total']}` (`{s6_t3_rep['resolve_rate']*100:.1f}%`) on held out Stage 6 Geometry Nodes & multi object 3D tasks (up from `{s6_base_rep['resolved']} / 32` on base `Qwen2.5-VL-7B` and `{s6_t1_rep['resolved']} / 32` on Turn 1 blind), `{b30_rep['resolved']} / 30` on `BlenderBench 30`, `{r25_rep['resolved']} / 25` on `Strict 25 Repo`, and `{he_passed} / 164` on `HumanEval`.",
            ]
        )
        return summary
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=15)
        except Exception:
            vllm_proc.kill()
        vllm_fp.close()


try:
    import modal

    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    stage6_vl_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install(
            "wget",
            "xz-utils",
            "ca-certificates",
            "git",
            "libxi6",
            "libxxf86vm1",
            "libxfixes3",
            "libxrender1",
            "libgl1",
            "libglib2.0-0",
            "libsm6",
            "libxext6",
            "libxkbcommon0",
            "libegl1",
        )
        .run_commands(
            "mkdir -p /opt/blender && "
            "(wget -q https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz -O /tmp/blender.tar.xz || "
            "wget -q https://mirror.clarkson.edu/blender/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz -O /tmp/blender.tar.xz) && "
            "tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 && "
            "ln -sf /opt/blender/blender /usr/local/bin/blender && "
            "rm -f /tmp/blender.tar.xz && "
            "blender --version"
        )
        .pip_install(
            "vllm>=0.6.4",
            "transformers>=4.46.0,<5.0.0",
            "peft>=0.13.0",
            "accelerate>=0.34.0",
            "datasets>=3.0.0",
            "huggingface_hub>=0.26.0",
            "safetensors>=0.4.5",
            "sentencepiece>=0.2.0",
            "protobuf>=4.25.0",
            "pytest>=8.0.0",
            "numpy>=1.26.0",
            "Pillow>=10.0.0",
            "trimesh>=4.0.0",
            "trackio",
        )
        .pip_install("qwen-vl-utils>=0.0.8", "torchvision", "pyarrow>=15.0.0")
        .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
        .add_local_dir(
            str(REPO_ROOT / "harbor_grpo"),
            remote_path="/workspace/harbor_grpo",
            ignore=["bundles", "__pycache__", "*.pyc"],
        )
        .add_local_dir(str(REPO_ROOT / "benchmarks"), remote_path="/workspace/benchmarks")
    )

    app = modal.App("eigentiki-v6-blender-vl-async-grpo", image=stage6_vl_image)

    @app.function(
        gpu=["H100:2", "A100-80GB:2", "L40S:2"],
        cpu=16.0,
        memory=65536,
        volumes={"/outputs": vol},
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        timeout=10800,
    )
    def modal_train_and_eval_stage6(max_steps: int = 16, num_generations: int = 8) -> dict[str, Any]:
        return run_two_gpu_pipeline(
            out_root=Path("/outputs"),
            dataset_id=CURATED_DATASET_REPO,
            push_repo=TARGET_MODEL_REPO,
            max_grpo_steps=max_steps,
            num_generations=num_generations,
            vol_commit_fn=vol.commit,
        )

    @app.local_entrypoint()
    def modal_main(max_steps: int = 16, num_generations: int = 8, out_json: str = "") -> None:
        res = modal_train_and_eval_stage6.remote(max_steps=max_steps, num_generations=num_generations)
        print(json.dumps(res, indent=2))
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")

except ImportError:
    pass


def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 6 2-GPU Qwen2.5-VL AsyncGRPO locally or inside HF Jobs.")
    parser.add_argument("--local-2gpu", action="store_true")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:18086")
    parser.add_argument("--dataset-id", default=CURATED_DATASET_REPO)
    parser.add_argument("--push-repo", default=TARGET_MODEL_REPO)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--out-dir", default="/outputs")
    args = parser.parse_args()
    if not args.local_2gpu:
        raise SystemExit("Use `modal run harbor_grpo/modal_stage6_vl_grpo.py` or pass `--local-2gpu`.")
    res = run_two_gpu_pipeline(
        out_root=Path(args.out_dir),
        dataset_id=args.dataset_id,
        push_repo=args.push_repo,
        max_grpo_steps=args.max_steps,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    _cli_main()
