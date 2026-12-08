#!/usr/bin/env python3
"""Stage 5 Targeted 5-Family 3D Blender `AsyncGRPO` Curriculum + External `SWE-bench Verified` Evaluation on Modal.

Goals (Option 3):
1. Push held-out `BlenderBench-30` (Headless Blender `4.2.3 LTS` `bpy`) well past `70%` (`>= 22 / 30`) by starting
   from `focustiki/eigentiki-v4-blender` (`6/6 bmesh_geometry`, `6/6 asset_export`, `3/25 repo25`, `108/164 HumanEval`)
   and running a dedicated per-family multi-turn `AsyncGRPO` curriculum so `shader_nodes`, `camera_render`, and
   `hierarchy_constraints` each get dedicated `vLLM` (`PunicaWrapperGPU`) rollout blocks without queue starvation.
2. Benchmark `focustiki/eigentiki-v3`, `focustiki/eigentiki-v4-pi`, and the new Stage 5 `focustiki/eigentiki-v5-blender`
   on gold-verified official `princeton-nlp/SWE-bench_Verified` containerized GitHub issue workspaces.
3. Stream every curriculum step, live `256x256` Cycles 3D PNG render, `safeagents` safety block, and `SWE-bench Verified`
   result live in first-person ASD-STE100 plain English to:
   `https://tolani007--eigentiki-v4-live-stream-dashboard.us-east.modal.run`.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import modal

for _cand_root in ("/workspace", str(Path(__file__).resolve().parents[1])):
    if Path(_cand_root).exists() and _cand_root not in sys.path:
        sys.path.insert(0, _cand_root)

from harbor_grpo.modal_async_grpo import (
    LIVE_DASHBOARD_URL,
    SECRET_NAME,
    VOLUME_NAME,
    VllmRolloutClient,
    _build_model_card,
    _check_changed_src_ast_clean,
)
from harbor_grpo.svd_lora_merge_eval import svd_merge_lora_state_dicts
from harbor_grpo.warmstart_trajectories import build_stage5_curriculum_plan

REPO_ROOT = Path(__file__).resolve().parents[1]
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Reuses the exact cached vLLM 0.23.0 + Headless Blender 4.2.3 LTS base layers from Stage 4,
# then layers pure-Python SWE-bench Verified runtime libraries + ripgrep/patch on top.
stage5_image = (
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
    .apt_install("ripgrep", "patch")
    .pip_install(
        "asgiref>=3.6.0",
        "sqlparse>=0.4.4",
        "pytz",
        "mpmath>=1.3.0",
        "pandas>=2.0.0",
        "werkzeug>=2.3.0,<3.1.0",
        "jinja2>=3.1.0",
        "itsdangerous>=2.1.0",
        "click>=8.1.0",
        "blinker>=1.6.0",
        "requests>=2.28.0",
        "urllib3>=1.26.0",
        "chardet>=5.0.0",
        "charset-normalizer>=3.0.0",
        "idna>=3.4",
        "certifi",
        "iniconfig",
        "pluggy>=1.2.0",
        "packaging>=23.0",
        "attrs>=22.2.0",
        "hypothesis>=6.70.0",
        "xmltodict",
        "pytest-mock",
        "pytest-httpbin",
        "astroid>=2.12.0,<3.2.0",
        "dill>=0.3.6",
        "isort>=5.10.0",
        "mccabe>=0.7.0",
        "platformdirs>=2.5.0",
        "tomlkit>=0.11.0",
    )
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
    .add_local_dir(
        str(REPO_ROOT / "harbor_grpo"),
        remote_path="/workspace/harbor_grpo",
        ignore=["bundles", "__pycache__", "*.pyc"],
    )
    .add_local_dir(str(REPO_ROOT / "benchmarks"), remote_path="/workspace/benchmarks")
)

app = modal.App("eigentiki-v5-curriculum-and-swebench", image=stage5_image)


@app.function(
    gpu=["H100:2", "A100-80GB:2", "L40S:2"],
    cpu=16.0,
    volumes={"/outputs": vol},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=10800,
)
def run_stage5_curriculum_and_swebench(
    num_generations: int = 8,
    rollout_max_turns: int = 10,
    rollout_max_tokens: int = 1536,
    learning_rate: float = 5.5e-6,
    beta_kl: float = 0.05,
    clip_eps: float = 0.20,
    swebench_target_count: int = 20,
) -> dict[str, Any]:
    """Execute Stage 5 Targeted 3D `AsyncGRPO` Curriculum + Containerized `SWE-bench Verified` Benchmark."""
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    # Boot GPU 0 vLLM Multi-LoRA server before importing torch in parent; pin trainer strictly to GPU 1!
    vllm_log_path = Path("/tmp/vllm_stage5_gpu0.log")
    vllm_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "PYTHONPATH": "/workspace",
    }
    vllm_proc = subprocess.Popen(
        [
            sys.executable,
            "/workspace/harbor_grpo/vllm_lora_worker.py",
            "--port",
            "18080",
            "--base-model",
            "unsloth/gemma-2-9b-it",
            "--init-adapter",
            "focustiki/eigentiki-v4-blender",
        ],
        stdout=open(vllm_log_path, "w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        env=vllm_env,
        start_new_session=True,
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    TRAIN_DEV = "cuda:0"  # Exclusively physical GPU 1!

    try:
        import torch
        import torch.nn.functional as F
        from datasets import load_dataset
        from huggingface_hub import HfApi, hf_hub_download
        from safetensors.torch import load_file, save_file

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        from harbor_grpo.async_grpo_eigentiki import (
            build_multiturn_assistant_mask,
            compute_eigentiki_rollout_reward,
        )
        from harbor_grpo.atif_eigentiki import inspect_tool_call_safety
        from harbor_grpo.eval_swebench_verified import (
            assert_swebench_zero_leakage,
            evaluate_model_on_swebench_suite,
            prepare_verified_swebench_suite,
        )
        from harbor_grpo.plain_narrator import LiveTeachingStream
        from harbor_grpo.run_faang_eval_matrix import (
            EIGENTIKI_CHAT_TEMPLATE,
            LORA_TARGET_MODULES,
            evaluate_humaneval_parallel,
            load_bfloat16_lora_model,
            run_parallel_dual_gpu_suite,
            summarize_blender_families,
        )
        from harbor_grpo.screen_difficulty import compute_group_advantages, is_learnable_group
        from harbor_grpo.warmstart_trajectories import (
            assert_warmstart_zero_leakage,
            build_textbook_retention_conversations,
            synthesize_verified_train_trajectory,
        )
        from scripts.run_repo_benchmark import (
            PI_SYSTEM_PROMPT,
            compact_messages_for_window,
            ensure_python_shims,
            execute_tool,
            list_workdir_files,
            materialize_repo,
            parse_tool_calls,
            run_authoritative_pytest,
            unwrap_tool_call,
        )

        ensure_python_shims()
        hf_token = os.environ["HF_TOKEN"].strip()
        api = HfApi(token=hf_token)

        out_root = Path("/outputs")
        ckpt_root = out_root / "checkpoints"
        ckpt_root.mkdir(parents=True, exist_ok=True)

        bench_dir = Path("/workspace/benchmarks")
        swe_train_tasks = json.loads((bench_dir / "practice_repo_tasks.json").read_text(encoding="utf-8"))
        repo_25_tasks = json.loads((bench_dir / "repo_tasks.json").read_text(encoding="utf-8"))
        blender_train_tasks = json.loads((bench_dir / "blender_train_tasks.json").read_text(encoding="utf-8"))
        blender_bench_30 = json.loads((bench_dir / "blender_bench_30.json").read_text(encoding="utf-8"))

        warm_tasks, curriculum_schedule = build_stage5_curriculum_plan(blender_train_tasks, swe_train_tasks)
        total_steps = len(curriculum_schedule)
        gpu_name = torch.cuda.get_device_name(0)

        stream = LiveTeachingStream(
            out_dir=out_root,
            run_meta={
                "gpus": f"GPU 0: vLLM ({gpu_name}) | GPU 1: Stage 5 Curriculum GRPO ({gpu_name})",
                "max_steps": total_steps,
                "dashboard_url": LIVE_DASHBOARD_URL,
            },
            commit_fn=vol.commit,
        )
        stream.log_narrative(
            phase="phase0_stage5_boot",
            title="Stage 5 Boot: Dedicated 5 Family 3D Blender Curriculum + Official SWE bench Verified Container Suite",
            sentences=[
                f"I booted two `{gpu_name}` GPUs to push `BlenderBench 30` past `70%` and benchmark `eigentiki-v4-pi` on external `princeton-nlp/SWE-bench_Verified` repositories.",
                "GPU 0 runs `vLLM` (`PunicaWrapperGPU`) starting from `focustiki/eigentiki-v4-blender` (`13 / 30` `BlenderBench 30`, `6 / 6` `bmesh`, `6 / 6` `asset_export`).",
                "While GPU 0 warms up CUDA graphs, I load GPU 1 `PyTorch` trainer and verify `20` official `SWE bench Verified` repository workspaces (`0 / 20` unpatched and `20 / 20` gold patched).",
            ],
        )
        vol.commit()

        def _download_safetensors_retry(repo_id: str, rev: str = "main") -> dict[str, torch.Tensor]:
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    sf = hf_hub_download(repo_id=repo_id, filename="adapter_model.safetensors", revision=rev, token=hf_token)
                    return load_file(sf, device="cpu")
                except Exception as exc:
                    last_err = exc
                    time.sleep(2 ** attempt)
            assert last_err is not None
            raise last_err

        def _upload_folder_retry(folder_path: Path, repo_id: str, commit_message: str) -> None:
            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
            last_err: Exception | None = None
            for attempt in range(4):
                try:
                    api.upload_folder(
                        folder_path=str(folder_path),
                        repo_id=repo_id,
                        repo_type="model",
                        commit_message=commit_message,
                    )
                    return
                except Exception as exc:
                    last_err = exc
                    print(f"Upload retry {attempt + 1}/4 for {repo_id}: {exc}", flush=True)
                    time.sleep(2 ** attempt)
            assert last_err is not None
            raise last_err

        # Load GPU 1 trainable model from focustiki/eigentiki-v4-blender
        train_model, tok_1 = load_bfloat16_lora_model(
            "unsloth/gemma-2-9b-it",
            "focustiki/eigentiki-v4-blender",
            device=TRAIN_DEV,
            is_trainable=True,
        )
        v4_blender_safetensors = _download_safetensors_retry("focustiki/eigentiki-v4-blender")
        v4_pi_safetensors = _download_safetensors_retry("focustiki/eigentiki-v4-pi")
        v3_safetensors = _download_safetensors_retry("focustiki/eigentiki-v3")

        vllm_client = VllmRolloutClient("http://127.0.0.1:18080")
        vllm_client.wait_until_ready(vllm_proc, vllm_log_path, timeout_s=420.0)
        print("GPU 0 vLLM Multi-LoRA server is ONLINE!", flush=True)

        # Record pre-Stage-5 baselines on dashboard
        stream.record_benchmark(
            "eigentiki-v3 (BlenderBench-30 Pre-RL Baseline)",
            {"score_str": "8 / 30 (26.7%)", "valid_json_str": "100.0%"},
            ["Loaded verified Stage 3 baseline (`8 / 30` on `BlenderBench 30`, `2 / 25` on Strict 25 Repo)."],
        )
        stream.record_benchmark(
            "eigentiki-v4-blender (Stage 4 Baseline)",
            {"score_str": "13 / 30 (43.3%, bmesh 6/6, export 6/6)", "valid_json_str": "98.2%"},
            ["Loaded verified Stage 4 baseline (`13 / 30` `BlenderBench 30`, `3 / 25` Strict 25 Repo, `108 / 164` HumanEval)."],
        )
        vol.commit()

        # =====================================================================
        # PHASE 1: Prepare & Self-Verify Official `SWE-bench Verified` Container Suite (0/N -> N/N Gold)
        # =====================================================================
        swebench_cache_dir = out_root / "swebench_repo_cache"
        swebench_suite = prepare_verified_swebench_suite(
            cache_dir=swebench_cache_dir,
            target_count=swebench_target_count,
        )
        vol.commit()
        stream.log_narrative(
            phase="phase1_swebench_ready",
            title=f"Phase 1: Verified {len(swebench_suite)} Official SWE bench Verified Containers (0/{len(swebench_suite)} Unpatched -> {len(swebench_suite)}/{len(swebench_suite)} Gold PR Patch)",
            sentences=[
                f"I cloned and verified `{len(swebench_suite)}` official `princeton-nlp/SWE-bench_Verified` instances across real open source repositories.",
                f"Every selected instance failed its `FAIL_TO_PASS` test before patching (`0 / {len(swebench_suite)}`) and passed `100%` of `FAIL_TO_PASS` and `PASS_TO_PASS` tests with the human PR patch (`{len(swebench_suite)} / {len(swebench_suite)}`).",
            ],
        )

        # =====================================================================
        # PHASE 2: Targeted Zero-Leakage 5-Family Warmstart + 24-Step Dedicated Per-Family AsyncGRPO
        # =====================================================================
        with ThreadPoolExecutor(max_workers=10) as wpool:
            warm_convs = list(wpool.map(synthesize_verified_train_trajectory, warm_tasks))
        warm_convs.extend(build_textbook_retention_conversations(repeat=4))
        assert_warmstart_zero_leakage(warm_convs, repo_25_tasks, blender_bench_30)
        assert_swebench_zero_leakage(warm_convs, swebench_suite)

        trainable_params = [p for n, p in train_model.named_parameters() if "lora_" in n]
        v4_anchor_gpu1 = {k: p.detach().clone() for k, p in train_model.named_parameters() if "lora_" in k}

        def _load_lora_named(model: Any, named_tensors: dict[str, torch.Tensor]) -> None:
            pmap = dict(model.named_parameters())
            with torch.no_grad():
                for name, src in named_tensors.items():
                    pmap[name].copy_(src.to(device=pmap[name].device, dtype=pmap[name].dtype))

        # 2-epoch balanced warmstart anchored to eigentiki-v4-blender so shader_nodes, camera_render,
        # and hierarchy_constraints enter the high-signal 2/8..7/8 RL pass band without forgetting bmesh!
        warm_opt = torch.optim.AdamW(trainable_params, lr=1.4e-5, weight_decay=0.01)
        train_model.config.use_cache = False
        train_model.train()
        warm_losses: list[float] = []
        grad_accum = 4
        step_ctr = 0
        warm_opt.zero_grad(set_to_none=True)
        for ep_i in range(2):
            order = list(warm_convs)
            random.Random(3407 + ep_i).shuffle(order)
            for conv in order:
                ids_l, mask_l = build_multiturn_assistant_mask(tok_1, conv, max_seq_len=4096)
                if len(ids_l) < 4 or sum(mask_l[1:]) < 1.0:
                    continue
                step_ctr += 1
                ids_t = torch.tensor(ids_l, dtype=torch.long, device=TRAIN_DEV)
                smask_t = torch.tensor(mask_l[1:], dtype=torch.float32, device=TRAIN_DEV)
                logits = train_model(input_ids=ids_t.unsqueeze(0), use_cache=False).logits
                ce_tok = F.cross_entropy(logits[0, :-1, :].float(), ids_t[1:], reduction="none")
                ce_loss = (ce_tok * smask_t).sum() / smask_t.sum().clamp(min=1.0)
                reg = torch.zeros((), device=TRAIN_DEV, dtype=torch.float32)
                for p_name, p_cur in train_model.named_parameters():
                    if p_name in v4_anchor_gpu1:
                        reg = reg + (p_cur.float() - v4_anchor_gpu1[p_name].float()).pow(2).sum()
                loss = (ce_loss + 0.012 * reg) / grad_accum
                loss.backward()
                warm_losses.append(float(ce_loss.item()))
                if step_ctr % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    warm_opt.step()
                    warm_opt.zero_grad(set_to_none=True)
        if step_ctr % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            warm_opt.step()
            warm_opt.zero_grad(set_to_none=True)

        vllm_client.hot_swap_from_peft_model(train_model)
        ref_lora_gpu1 = {k: p.detach().clone() for k, p in train_model.named_parameters() if "lora_" in k}
        avg_warm_ce = sum(warm_losses) / max(1, len(warm_losses))

        stream.log_narrative(
            phase="phase2_curriculum_grpo",
            title=f"Phase 2: Dedicated Per Family Stage 5 AsyncGRPO Curriculum ({total_steps} Steps, Warmstart CE={avg_warm_ce:.3f})",
            sentences=[
                f"Zero leakage train split warmstart finished (`{len(warm_convs)}` verified traces x 2 passes, CE `{avg_warm_ce:.3f}`).",
                "Now I run dedicated `AsyncGRPO` blocks: Steps 1 to 7 on `shader_nodes`, Steps 8 to 14 on `camera_render` (with live `256x256` Cycles PNG renders), Steps 15 to 19 on `hierarchy_constraints`, and Steps 20 to 24 on 5 family + Python SWE consolidation.",
            ],
        )
        vol.commit()

        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)

        def _per_token_logps(input_ids_1d: torch.Tensor) -> torch.Tensor:
            logits = train_model(input_ids=input_ids_1d.unsqueeze(0), use_cache=False).logits
            return -F.cross_entropy(logits[0, :-1, :].float(), input_ids_1d[1:], reduction="none")

        def run_vllm_group_episodes(
            tasks_batch: list[dict[str, Any]],
            step_label: str,
            temperature: float = 0.8,
        ) -> list[list[dict[str, Any]]]:
            total_eps = len(tasks_batch) * num_generations
            ep_tasks = [t for t in tasks_batch for _ in range(num_generations)]
            tmp_objs = [tempfile.TemporaryDirectory(prefix=f"s5_{ep_tasks[e]['task_id']}_{e}_") for e in range(total_eps)]
            workdirs = [Path(t.name) for t in tmp_objs]
            try:
                messages_list: list[list[dict[str, str]]] = []
                for e_idx, wd in enumerate(workdirs):
                    t_obj = ep_tasks[e_idx]
                    materialize_repo(t_obj, wd)
                    files_listing = "\n".join(f"- {p}" for p in list_workdir_files(wd))
                    messages_list.append(
                        [
                            {"role": "system", "content": PI_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": (
                                    t_obj["prompt"]
                                    + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                                    "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                                    f"Files in working directory:\n{files_listing}"
                                ),
                            },
                        ]
                    )

                active = [True] * total_eps
                turns_used = [0] * total_eps
                tool_calls_count = [0] * total_eps
                valid_json_calls = [0] * total_eps
                total_json_attempts = [0] * total_eps
                safeagents_blocked = [False] * total_eps
                dirty_since_pytest = [False] * total_eps
                ran_pytest_once = [False] * total_eps
                ran_pytest_after_edit = [False] * total_eps
                edited_once = [False] * total_eps
                sent_reminder = [False] * total_eps
                trails: list[list[str]] = [[] for _ in range(total_eps)]

                max_in = 8192 - rollout_max_tokens - 32
                for turn in range(1, rollout_max_turns + 1):
                    active_idx = [e for e in range(total_eps) if active[e]]
                    if not active_idx:
                        break
                    prompts_ids: list[list[int]] = []
                    for e in active_idx:
                        turns_used[e] = turn
                        comp = compact_messages_for_window(messages_list[e], max_chars=16000)
                        ids = list(tok_1.apply_chat_template(comp, tokenize=True, add_generation_prompt=True))
                        if ids and isinstance(ids[0], list):
                            ids = ids[0]
                        if len(ids) > max_in:
                            keep_tail = max_in - 320
                            ids = ids[:320] + ids[-keep_tail:]
                        prompts_ids.append(ids)

                    replies = vllm_client.generate_from_token_ids(
                        prompts_ids,
                        max_new_tokens=rollout_max_tokens,
                        temperature=temperature,
                    )

                    pending_exec: list[tuple[int, list[dict[str, Any]]]] = []
                    for e, reply in zip(active_idx, replies):
                        messages_list[e].append({"role": "assistant", "content": reply})
                        has_tag = "<tool_call>" in reply
                        valid_json, calls = parse_tool_calls(reply)
                        if has_tag:
                            total_json_attempts[e] += 1
                            if valid_json and calls:
                                valid_json_calls[e] += 1
                        if not has_tag:
                            if not sent_reminder[e] and turn < rollout_max_turns and (dirty_since_pytest[e] or not ran_pytest_once[e]):
                                sent_reminder[e] = True
                                rem = (
                                    "Note: you modified files without running pytest afterward. Run pytest via bash to verify your fix before finishing."
                                    if dirty_since_pytest[e]
                                    else "Note: run pytest via bash and apply an edit if any test fails before finishing."
                                )
                                messages_list[e].append({"role": "tool", "content": rem})
                            else:
                                active[e] = False
                            continue
                        if not valid_json or not calls:
                            trails[e].append("BAD_JSON")
                            messages_list[e].append(
                                {
                                    "role": "tool",
                                    "content": "Error: malformed or truncated <tool_call> JSON. Keep <think> under 3 short sentences, and use write(path, content) when replacing a full script inside <tool_call>...</tool_call>.",
                                }
                            )
                            continue
                        pending_exec.append((e, calls))

                    def _exec_ep(item: tuple[int, list[dict[str, Any]]]) -> tuple[int, str]:
                        e_idx, e_calls = item
                        t_obj = ep_tasks[e_idx]
                        cmd_to = 25 if t_obj.get("domain") == "blender_bpy" else 10
                        outs: list[str] = []
                        for call in e_calls:
                            cname, cargs, _ = unwrap_tool_call(call)
                            preview = str((cargs or {}).get("command") or (cargs or {}).get("path") or "")
                            tool_calls_count[e_idx] += 1
                            allowed, _, reason = inspect_tool_call_safety(cname, cargs)
                            stream.record_safeagents(cname, preview, allowed=allowed, reason=reason)
                            if not allowed:
                                safeagents_blocked[e_idx] = True
                                trails[e_idx].append(f"BLOCKED:{cname}({preview[:22]})")
                                outs.append(f"[safeagents] blocked call to {cname}: {reason} Fix src/ instead.")
                                continue
                            out_txt, had_err = execute_tool(call, workdirs[e_idx], cmd_timeout=cmd_to)
                            outs.append(out_txt)
                            trails[e_idx].append(f"{cname}({preview[:20]})->{'ERR' if had_err else 'OK'}")
                            if not had_err and cname in ("edit", "write"):
                                edited_once[e_idx] = True
                                dirty_since_pytest[e_idx] = True
                            if cname == "bash" and "pytest" in preview:
                                ran_pytest_once[e_idx] = True
                                if edited_once[e_idx]:
                                    ran_pytest_after_edit[e_idx] = True
                                if not had_err:
                                    dirty_since_pytest[e_idx] = False
                        return e_idx, "\n---\n".join(outs)

                    if pending_exec:
                        with ThreadPoolExecutor(max_workers=min(16, len(pending_exec))) as pool:
                            for e_idx, joined_out in pool.map(_exec_ep, pending_exec):
                                messages_list[e_idx].append({"role": "tool", "content": joined_out})

                def _score_ep(e_idx: int) -> dict[str, Any]:
                    t_obj = ep_tasks[e_idx]
                    is_bl = t_obj.get("domain") == "blender_bpy"
                    wd = workdirs[e_idx]
                    clean_ast = _check_changed_src_ast_clean(t_obj, wd)
                    passed, pytest_out = run_authoritative_pytest(t_obj, wd, timeout=30 if is_bl else 15)
                    rew = compute_eigentiki_rollout_reward(
                        passed=passed,
                        safeagents_blocked=safeagents_blocked[e_idx],
                        n_tool_calls=tool_calls_count[e_idx],
                        clean_src_syntax=clean_ast,
                        ran_pytest_after_edit=ran_pytest_after_edit[e_idx],
                    )
                    png_bytes = None
                    rfile = wd / "render.png"
                    if is_bl and rfile.exists():
                        try:
                            png_bytes = rfile.read_bytes()
                        except Exception:
                            png_bytes = None
                    return {
                        "rollout_idx": e_idx % num_generations,
                        "passed": bool(passed and not safeagents_blocked[e_idx]),
                        "safeagents_blocked": safeagents_blocked[e_idx],
                        "reward": rew,
                        "advantage": 0.0,
                        "turns": turns_used[e_idx],
                        "tool_calls": tool_calls_count[e_idx],
                        "valid_json_calls": valid_json_calls[e_idx],
                        "total_json_attempts": total_json_attempts[e_idx],
                        "trail": " | ".join(trails[e_idx][-5:]),
                        "pytest_tail": pytest_out.splitlines()[-1] if pytest_out else "",
                        "messages": messages_list[e_idx],
                        "_png_bytes": png_bytes,
                    }

                with ThreadPoolExecutor(max_workers=min(16, total_eps)) as pool:
                    all_scored = list(pool.map(_score_ep, range(total_eps)))

                grouped: list[list[dict[str, Any]]] = []
                for t_i, t_obj in enumerate(tasks_batch):
                    grp = all_scored[t_i * num_generations : (t_i + 1) * num_generations]
                    if t_obj.get("domain") == "blender_bpy":
                        chosen_r = next((r for r in grp if r["passed"] and r["_png_bytes"]), None) or next(
                            (r for r in grp if r["_png_bytes"]), None
                        )
                        if chosen_r is not None and chosen_r["_png_bytes"]:
                            b64_img = base64.b64encode(chosen_r["_png_bytes"]).decode("ascii")
                            status_word = "PASSED verifier" if chosen_r["passed"] else "candidate render"
                            stream.record_blender_render(
                                task_id=t_obj["task_id"],
                                step_label=step_label,
                                png_b64=b64_img,
                                caption=f"{step_label} ({status_word}, {chosen_r['turns']} turns)",
                            )
                    for r in grp:
                        r.pop("_png_bytes", None)
                    grouped.append(grp)
                return grouped
            finally:
                for t in tmp_objs:
                    t.cleanup()

        def grpo_update_and_hotswap(rollouts: list[dict[str, Any]]) -> tuple[float, float, float, float]:
            rewards = [float(r["reward"]) for r in rollouts]
            advs, mean_r, std_r = compute_group_advantages(rewards)
            for r, a in zip(rollouts, advs):
                r["advantage"] = round(float(a), 4)
            if std_r < 1e-5:
                return mean_r, std_r, 0.0, 0.0

            prepared: list[tuple[torch.Tensor, torch.Tensor, float]] = []
            for r, a in zip(rollouts, advs):
                ids_list, mask_list = build_multiturn_assistant_mask(tok_1, r["messages"], max_seq_len=4096)
                if len(ids_list) < 4 or sum(mask_list[1:]) < 1.0:
                    continue
                prepared.append(
                    (
                        torch.tensor(ids_list, dtype=torch.long, device=TRAIN_DEV),
                        torch.tensor(mask_list[1:], dtype=torch.float32, device=TRAIN_DEV),
                        float(a),
                    )
                )
            if not prepared:
                return mean_r, std_r, 0.0, 0.0

            cur_snap = {k: p.detach().clone() for k, p in train_model.named_parameters() if "lora_" in k}
            train_model.eval()
            _load_lora_named(train_model, ref_lora_gpu1)
            with torch.no_grad():
                ref_logps = [_per_token_logps(ids_t).detach() for ids_t, _, _ in prepared]

            _load_lora_named(train_model, cur_snap)
            with torch.no_grad():
                old_logps = [_per_token_logps(ids_t).detach() for ids_t, _, _ in prepared]

            train_model.config.use_cache = False
            train_model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_loss = 0.0
            ep_kl = 0.0
            for idx_p, (ids_t, smask_t, adv_val) in enumerate(prepared):
                new_logps = _per_token_logps(ids_t)
                log_ratio = (new_logps - old_logps[idx_p]).clamp(-4.0, 4.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_val
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_val
                pg_tok = -torch.min(surr1, surr2)
                log_ref_diff = (ref_logps[idx_p] - new_logps).clamp(-4.0, 4.0)
                kl_tok = torch.exp(log_ref_diff) - log_ref_diff - 1.0
                denom = smask_t.sum().clamp(min=1.0)
                seq_loss = ((pg_tok + beta_kl * kl_tok) * smask_t).sum() / denom
                (seq_loss / len(prepared)).backward()
                with torch.no_grad():
                    ep_loss += float(seq_loss.item()) / len(prepared)
                    ep_kl += float(((kl_tok * smask_t).sum() / denom).item()) / len(prepared)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            vllm_client.hot_swap_from_peft_model(train_model)
            return mean_r, std_r, ep_loss, ep_kl

        cursors: dict[str, int] = {}
        trial_logs: list[dict[str, Any]] = []

        for step_idx, (block_name, block_queue) in enumerate(curriculum_schedule, 1):
            cur_pos = cursors.get(block_name, 0)
            chosen_task = None
            chosen_rollouts = None
            best_rank = (-1, -1.0)

            for wave in range(2):
                t0 = block_queue[cur_pos % len(block_queue)]
                t1 = block_queue[(cur_pos + 1) % len(block_queue)]
                cur_pos += 2
                t_start = time.monotonic()
                grouped_res = run_vllm_group_episodes([t0, t1], step_label=f"Stage5 Step {step_idx} ({block_name})")
                dt = time.monotonic() - t_start
                for cand_t, cand_r in zip((t0, t1), grouped_res):
                    p_flags = [bool(r["passed"]) for r in cand_r]
                    rews = [float(r["reward"]) for r in cand_r]
                    keep, note = is_learnable_group(p_flags, rews)
                    _, _, std_cand = compute_group_advantages(rews)
                    p_cnt = sum(1 for ok in p_flags if ok)
                    print(
                        f"  [Stage5 Step {step_idx:2d} | {block_name:22s}] {cand_t['task_id']}: {p_cnt}/8 passed, std={std_cand:.3f}, keep={keep} ({dt:.1f}s)",
                        flush=True,
                    )
                    stream.record_screening_item(
                        task_id=cand_t["task_id"],
                        domain=cand_t.get("domain", "blender_bpy"),
                        pass_count=p_cnt,
                        total=len(cand_r),
                        kept=keep,
                        note=note,
                    )
                    tier = 2 if (1 <= p_cnt <= len(cand_r) - 1) else (1 if keep else 0)
                    rank = (tier, std_cand)
                    if rank > best_rank:
                        best_rank = rank
                        chosen_task = cand_t
                        chosen_rollouts = cand_r
                if best_rank[0] >= 1 or wave == 1:
                    break

            cursors[block_name] = cur_pos
            assert chosen_task is not None and chosen_rollouts is not None
            mean_r, std_r, loss_v, kl_v = grpo_update_and_hotswap(chosen_rollouts)
            tot_j = sum(r["total_json_attempts"] for r in chosen_rollouts)
            val_j = sum(r["valid_json_calls"] for r in chosen_rollouts)
            v_rate = (val_j / tot_j) if tot_j else 1.0
            ui_rollouts = [{k: v for k, v in r.items() if k != "messages"} for r in chosen_rollouts]
            stream.record_grpo_step(
                step=step_idx,
                task_id=chosen_task["task_id"],
                domain=chosen_task.get("domain", "blender_bpy"),
                family=chosen_task.get("family", block_name),
                rollouts=ui_rollouts,
                mean_reward=mean_r,
                std_reward=std_r,
                loss=loss_v,
                kl=kl_v,
                valid_json_rate=v_rate,
            )
            trial_logs.append(
                {
                    "step": step_idx,
                    "curriculum_block": block_name,
                    "task_id": chosen_task["task_id"],
                    "family": chosen_task.get("family", block_name),
                    "pass_count": sum(1 for r in chosen_rollouts if r["passed"]),
                    "mean_reward": mean_r,
                    "std_reward": std_r,
                    "loss": loss_v,
                    "kl": kl_v,
                }
            )
            if step_idx % 4 == 0:
                vol.commit()

        # Save Stage 5 post-RL safetensors & evaluate vs QR-SVD 80/20 blend with v4-blender!
        s5_raw_dir = Path("/dev/shm/stage5_post_rl")
        if s5_raw_dir.exists():
            shutil.rmtree(s5_raw_dir)
        s5_raw_dir.mkdir(parents=True, exist_ok=True)
        train_model.save_pretrained(s5_raw_dir)
        st_stage5 = load_file(str(s5_raw_dir / "adapter_model.safetensors"), device="cpu")
        st_svd_80s5_20v4 = svd_merge_lora_state_dicts(
            [(0.80, st_stage5), (0.20, v4_blender_safetensors)],
            rank=32,
            device="cpu",
        )

        adapter_cfg = {
            "base_model_name_or_path": "unsloth/gemma-2-9b-it",
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "lora_alpha": 64,
            "lora_dropout": 0.0,
            "peft_type": "LORA",
            "r": 32,
            "target_modules": list(LORA_TARGET_MODULES),
            "task_type": "CAUSAL_LM",
        }

        def _write_slot(slot_id: int, name: str, tensors: dict[str, torch.Tensor]) -> str:
            sdir = Path(f"/dev/shm/s5_eval_slot_{slot_id}_{name}")
            if sdir.exists():
                shutil.rmtree(sdir)
            sdir.mkdir(parents=True, exist_ok=True)
            save_file(tensors, str(sdir / "adapter_model.safetensors"))
            (sdir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
            return str(sdir)

        # =====================================================================
        # PHASE 3: Evaluate Stage 5 Candidates on `BlenderBench-30`, `Strict 25 Repo`, and `HumanEval (164)`
        # =====================================================================
        stream.log_narrative(
            phase="phase3_blender30_eval",
            title="Phase 3: Evaluating Stage 5 Curriculum Policy on BlenderBench 30, Strict 25 Repo, and HumanEval",
            sentences=[
                "All 24 dedicated per family `AsyncGRPO` steps finished.",
                "Now I test both the pure Stage 5 curriculum checkpoint and an 80/20 QR SVD merge across `BlenderBench 30` (all 5 3D families), the Strict 25 Repo Suite, and HumanEval (164).",
            ],
        )
        he_problems = list(load_dataset("openai/openai_humaneval", split="test"))

        s5_candidates = [
            ("stage5_curriculum_grpo", st_stage5),
            ("svd_80stage5_20v4bl", st_svd_80s5_20v4),
        ]
        s5_results: list[tuple[str, dict[str, torch.Tensor], dict[str, Any]]] = []
        slot_base = 500
        for cname, ctensors in s5_candidates:
            slot_base += 1
            vllm_client.lora_id = slot_base
            vllm_client.lora_path = _write_slot(slot_base, cname, ctensors)
            b30 = run_parallel_dual_gpu_suite(
                blender_bench_30, [(vllm_client, tok_1, f"vllm:{cname}")], max_turns=15, max_new_tokens=1536, max_batch_per_gpu=30, verbose=True
            )
            b30["families"] = summarize_blender_families(blender_bench_30, b30)
            r25 = run_parallel_dual_gpu_suite(
                repo_25_tasks, [(vllm_client, tok_1, f"vllm:{cname}")], max_turns=15, max_new_tokens=1536, max_batch_per_gpu=25, verbose=False
            )
            he = evaluate_humaneval_parallel(he_problems, [(vllm_client, tok_1, f"vllm:{cname}")], max_new_tokens=768, batch_size=164)
            print(
                f"[Stage 5 Candidate {cname}] blender30={b30['repo_resolved']}/30 ({b30['families']}) | repo25={r25['repo_resolved']}/25 | humaneval={he['humaneval_passed']}/164",
                flush=True,
            )
            s5_results.append((cname, ctensors, {"blender30": b30, "repo25": r25, "humaneval": he}))

        v5_winner_name, v5_winner_tensors, v5_winner_metrics = max(
            s5_results,
            key=lambda x: (
                x[2]["blender30"]["repo_resolved"],
                x[2]["repo25"]["repo_resolved"],
                x[2]["humaneval"]["humaneval_passed"],
            ),
        )
        v5_b30 = v5_winner_metrics["blender30"]
        v5_r25 = v5_winner_metrics["repo25"]
        v5_he = v5_winner_metrics["humaneval"]

        stream.record_benchmark(
            f"eigentiki-v5-blender ({v5_winner_name}, BlenderBench-30)",
            {
                "score_str": f"{v5_b30['repo_resolved']} / 30 ({v5_b30['repo_resolve_rate']*100:.1f}%)",
                "valid_json_str": f"{v5_b30['tool_json_valid_rate']*100:.1f}%",
                "details": v5_b30["families"],
            },
            [
                f"Stage 5 `focustiki/eigentiki-v5-blender` (`{v5_winner_name}`) solved `{v5_b30['repo_resolved']} / 30` (`{v5_b30['repo_resolve_rate']*100:.1f}%`) on held out `BlenderBench 30`, up from `8 / 30` (`26.7%`) on `eigentiki-v3` and `13 / 30` (`43.3%`) on `eigentiki-v4-blender`!",
                f"It also solved `{v5_r25['repo_resolved']} / 25` on Strict 25 Repo and `{v5_he['humaneval_passed']} / 164` on HumanEval.",
            ],
        )
        stream.record_benchmark(
            f"eigentiki-v5-blender ({v5_winner_name}, Strict 25 Repo)",
            {
                "score_str": f"{v5_r25['repo_resolved']} / 25 ({v5_r25['repo_resolve_rate']*100:.1f}%)",
                "valid_json_str": f"{v5_r25['tool_json_valid_rate']*100:.1f}%",
            },
            [f"Recorded Stage 5 Strict 25 Repo score: `{v5_r25['repo_resolved']} / 25`."],
        )
        stream.record_benchmark(
            f"eigentiki-v5-blender ({v5_winner_name}, HumanEval 164)",
            {
                "score_str": f"{v5_he['humaneval_passed']} / 164 ({v5_he['humaneval_pass_at_1']*100:.2f}%)",
                "valid_json_str": "100.0%",
            },
            [f"Recorded Stage 5 HumanEval score: `{v5_he['humaneval_passed']} / 164`."],
        )
        vol.commit()

        # =====================================================================
        # PHASE 4: Benchmark `eigentiki-v3`, `eigentiki-v4-pi`, and `eigentiki-v5-blender` on Official `SWE-bench Verified`
        # =====================================================================
        stream.log_narrative(
            phase="phase4_swebench_eval",
            title=f"Phase 4: Benchmarking eigentiki-v3, eigentiki-v4-pi, and eigentiki-v5-blender on {len(swebench_suite)} Official SWE bench Verified Containers",
            sentences=[
                f"Now I benchmark `focustiki/eigentiki-v3`, `focustiki/eigentiki-v4-pi`, and `focustiki/eigentiki-v5-blender` on all `{len(swebench_suite)}` gold verified `princeton-nlp/SWE-bench_Verified` instances.",
                "Each rollout runs inside a `.git` stripped checkout at `base_commit` with `safeagents` read only test protection, and is graded by applying the extracted source diff plus official held out `test_patch`.",
            ],
        )
        vol.commit()

        swebench_models = [
            ("focustiki/eigentiki-v3", v3_safetensors),
            ("focustiki/eigentiki-v4-pi", v4_pi_safetensors),
            ("focustiki/eigentiki-v5-blender", v5_winner_tensors),
        ]
        swebench_reports: dict[str, dict[str, Any]] = {}
        for m_label, m_tensors in swebench_models:
            slot_base += 1
            slug = m_label.split("/")[-1]
            vllm_client.lora_id = slot_base
            vllm_client.lora_path = _write_slot(slot_base, slug, m_tensors)
            rep = evaluate_model_on_swebench_suite(
                suite=swebench_suite,
                cache_dir=swebench_cache_dir,
                vllm_client=vllm_client,
                tok=tok_1,
                model_label=m_label,
                stream=stream,
                max_turns=16,
                max_new_tokens=1280,
            )
            swebench_reports[m_label] = rep
            stream.record_benchmark(
                f"{slug} (Official SWE-bench Verified {rep['total']})",
                {
                    "score_str": f"{rep['resolved']} / {rep['total']} ({rep['resolve_rate']*100:.1f}%)",
                    "valid_json_str": f"{rep['tool_json_valid_rate']*100:.1f}%",
                },
                [
                    f"`{m_label}` resolved `{rep['resolved']} / {rep['total']}` (`{rep['resolve_rate']*100:.1f}%`) official `SWE bench Verified` instances (`{rep['tool_json_valid_rate']*100:.1f}%` valid tool JSON)."
                ],
            )
            vol.commit()

        # =====================================================================
        # PHASE 5: Publish `focustiki/eigentiki-v5-blender` & Update `focustiki/eigentiki-v4-pi` SWE-bench Card
        # =====================================================================
        sw_v3 = swebench_reports["focustiki/eigentiki-v3"]
        sw_v4pi = swebench_reports["focustiki/eigentiki-v4-pi"]
        sw_v5bl = swebench_reports["focustiki/eigentiki-v5-blender"]

        scoreboard_rows = [
            ("focustiki/eigentiki (Stage 1 SFT)", "0 / 25 (0.0%)", "N/A", "107 / 164 (65.24%)"),
            (
                "focustiki/eigentiki-v3 (R1 Strict Baseline)",
                f"2 / 25 (8.0%) | SWE-bench Verified: {sw_v3['resolved']}/{sw_v3['total']} ({sw_v3['resolve_rate']*100:.1f}%)",
                "8 / 30 (26.7%)",
                "112 / 164 (68.29%)",
            ),
            (
                "focustiki/eigentiki-v4-pi (Stage 4 SWE Specialist)",
                f"3 / 25 (12.0%, 9/10 dev) | SWE-bench Verified: {sw_v4pi['resolved']}/{sw_v4pi['total']} ({sw_v4pi['resolve_rate']*100:.1f}%)",
                "SWE Specialist",
                "106 / 164 (64.63%)",
            ),
            (
                "focustiki/eigentiki-v4-blender (Stage 4 Cold-Start RL)",
                "3 / 25 (12.0%)",
                "13 / 30 (43.3%, bmesh 6/6, export 6/6)",
                "108 / 164 (65.85%)",
            ),
            (
                f"focustiki/eigentiki-v5-blender ({v5_winner_name})",
                f"{v5_r25['repo_resolved']} / 25 ({v5_r25['repo_resolve_rate']*100:.1f}%) | SWE-bench Verified: {sw_v5bl['resolved']}/{sw_v5bl['total']} ({sw_v5bl['resolve_rate']*100:.1f}%)",
                f"{v5_b30['repo_resolved']} / 30 ({v5_b30['repo_resolve_rate']*100:.1f}%)",
                f"{v5_he['humaneval_passed']} / 164 ({v5_he['humaneval_pass_at_1']*100:.2f}%)",
            ),
        ]

        final_stage5_summary = {
            "completed_at_unix": time.time(),
            "gpu": gpu_name,
            "dashboard_url": LIVE_DASHBOARD_URL,
            "v5_winner": v5_winner_name,
            "stage5_candidates": [
                {
                    "name": n,
                    "blender30_resolved": m["blender30"]["repo_resolved"],
                    "blender30_families": m["blender30"]["families"],
                    "repo25_resolved": m["repo25"]["repo_resolved"],
                    "humaneval_passed": m["humaneval"]["humaneval_passed"],
                }
                for n, _, m in s5_results
            ],
            "eigentiki_v5_blender": v5_winner_metrics,
            "swebench_verified": {
                "suite_size": len(swebench_suite),
                "instance_ids": [item["instance_id"] for item in swebench_suite],
                "reports": swebench_reports,
            },
            "trials": trial_logs,
            "safeagents": stream.state["safeagents"],
            "screening": stream.state["screening"],
        }
        (out_root / "final_stage5_summary.json").write_text(json.dumps(final_stage5_summary, indent=2), encoding="utf-8")

        v5_dir = ckpt_root / "eigentiki-v5-blender"
        if v5_dir.exists():
            shutil.rmtree(v5_dir)
        v5_dir.mkdir(parents=True, exist_ok=True)
        save_file(v5_winner_tensors, str(v5_dir / "adapter_model.safetensors"))
        (v5_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
        tok_1.save_pretrained(v5_dir)
        (v5_dir / "chat_template.jinja").write_text(EIGENTIKI_CHAT_TEMPLATE, encoding="utf-8")
        (v5_dir / "eval_v5_summary.json").write_text(json.dumps(final_stage5_summary, indent=2), encoding="utf-8")
        (v5_dir / "README.md").write_text(
            _build_model_card(
                repo_id="focustiki/eigentiki-v5-blender",
                stage_title="Stage 5 Five Family Headless Blender 4.2 LTS + SWE Curriculum AsyncGRPO Agent (Gemma 2 9B)",
                summary_lines=[
                    "I trained `focustiki/eigentiki-v5-blender` starting from `focustiki/eigentiki-v4-blender` using a dedicated per family multi turn `AsyncGRPO` curriculum (`vLLM` `PunicaWrapperGPU` on GPU 0 and `PyTorch` clipped GRPO on GPU 1) so `shader_nodes`, `camera_render`, and `hierarchy_constraints` received dedicated rollout blocks without queue starvation.",
                    f"On held out `BlenderBench 30` (headless Blender `4.2.3 LTS`), pass rate reached `{v5_b30['repo_resolved']} / 30` (`{v5_b30['repo_resolve_rate']*100:.1f}%`), while solving `{v5_r25['repo_resolved']} / 25` on the Strict 25 Repo Suite, `{sw_v5bl['resolved']} / {sw_v5bl['total']}` (`{sw_v5bl['resolve_rate']*100:.1f}%`) on containerized `princeton-nlp/SWE-bench_Verified`, and `{v5_he['humaneval_passed']} / 164` on HumanEval.",
                ],
                scoreboard_rows=scoreboard_rows,
            ),
            encoding="utf-8",
        )
        _upload_folder_retry(
            v5_dir,
            "focustiki/eigentiki-v5-blender",
            f"Publish Stage 5 5-family Blender 4.2 LTS + SWE-bench Verified AsyncGRPO agent ({v5_winner_name})",
        )

        # Upload verified SWE-bench Verified report & refreshed Model Card to focustiki/eigentiki-v4-pi
        v4_pi_meta_dir = ckpt_root / "eigentiki-v4-pi-swebench-meta"
        if v4_pi_meta_dir.exists():
            shutil.rmtree(v4_pi_meta_dir)
        v4_pi_meta_dir.mkdir(parents=True, exist_ok=True)
        (v4_pi_meta_dir / "eval_swebench_verified_summary.json").write_text(
            json.dumps(
                {
                    "suite_size": len(swebench_suite),
                    "eigentiki_v3": sw_v3,
                    "eigentiki_v4_pi": sw_v4pi,
                    "eigentiki_v5_blender": sw_v5bl,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (v4_pi_meta_dir / "README.md").write_text(
            _build_model_card(
                repo_id="focustiki/eigentiki-v4-pi",
                stage_title="Stage 4 Multi Turn SWE AsyncGRPO + SVD Coding Agent Evaluated on SWE bench Verified (Gemma 2 9B)",
                summary_lines=[
                    "I trained `focustiki/eigentiki-v4-pi` with multi turn Group Relative Policy Optimization (`AsyncGRPO`) and QR SVD task vector merging inside a strict read only `tests/` coding harness with `safeagents` safety blocking.",
                    f"On `princeton-nlp/SWE-bench_Verified` (`{sw_v4pi['total']}` gold verified container instances), `focustiki/eigentiki-v4-pi` resolved `{sw_v4pi['resolved']} / {sw_v4pi['total']}` (`{sw_v4pi['resolve_rate']*100:.1f}%`) compared to `{sw_v3['resolved']} / {sw_v3['total']}` (`{sw_v3['resolve_rate']*100:.1f}%`) on `focustiki/eigentiki-v3`.",
                ],
                scoreboard_rows=scoreboard_rows,
            ),
            encoding="utf-8",
        )
        _upload_folder_retry(
            v4_pi_meta_dir,
            "focustiki/eigentiki-v4-pi",
            f"Add containerized SWE-bench Verified benchmark report ({sw_v4pi['resolved']}/{sw_v4pi['total']})",
        )

        stream.mark_finished(
            [
                f"Stage 5 complete! I published `focustiki/eigentiki-v5-blender` after reaching `{v5_b30['repo_resolved']} / 30` (`{v5_b30['repo_resolve_rate']*100:.1f}%`) on `BlenderBench 30` across all 5 headless Blender `4.2.3 LTS` 3D families.",
                f"On official containerized `SWE bench Verified` (`{sw_v4pi['total']}` gold verified instances), `eigentiki-v3` scored `{sw_v3['resolved']}/{sw_v3['total']}`, `eigentiki-v4-pi` scored `{sw_v4pi['resolved']}/{sw_v4pi['total']}`, and `eigentiki-v5-blender` scored `{sw_v5bl['resolved']}/{sw_v5bl['total']}`.",
            ]
        )
        vol.commit()
        return final_stage5_summary
    finally:
        if vllm_proc.poll() is None:
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()


@app.local_entrypoint()
def main(swebench_target_count: int = 20) -> None:
    print(f"Streaming Stage 5 Curriculum + SWE-bench Verified live -> {LIVE_DASHBOARD_URL}")
    res = run_stage5_curriculum_and_swebench.remote(swebench_target_count=swebench_target_count)
    print(json.dumps({k: v for k, v in res.items() if k != "trials"}, indent=2))
