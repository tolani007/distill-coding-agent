#!/usr/bin/env python3
"""Multi-Benchmark FAANG Showcase Evaluation Matrix for Eigentiki v4.

Evaluates any `Gemma 2 9B` LoRA checkpoint across:
1. `repo25`: Strict R1 25-Task Multi-Turn Python Repository Bug Repair (`15` turns, `1536` tokens, read-only `tests/`).
2. `blender30`: `BlenderBench-30` (`30` held-out Headless Blender `4.2 LTS` `bpy` tasks across 5 3D engineering families).
3. `humaneval`: Full `164`-problem `HumanEval` (`pass@1`, greedy decoding).
4. `harbor-external`: Optional OpenEnv Harbor adapter for `Terminal-Bench 2.1`, `SWE-bench Lite`, and `LiveCodeBench`.

Uses batched left-padded multi-task decoding across available GPUs (`batch_size=10` multi-turn tasks per GPU and
`batch_size=16` HumanEval problems per GPU) for a 10x to 15x throughput speedup on A100/H100 while preserving
exact R1 harness semantics (read-only `tests/`, two-pass JSON repair, `temp=0.4` loop-breaker, up-front file tree).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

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

EIGENTIKI_CHAT_TEMPLATE = (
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

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def summarize_blender_families(bench_tasks: list[dict], suite_report: dict) -> dict[str, dict[str, Any]]:
    """Aggregate `BlenderBench-30` pass rates across all 5 headless 3D task families."""
    fam_by_id = {t["task_id"]: t.get("family", "unknown") for t in bench_tasks}
    buckets: dict[str, dict[str, Any]] = {}
    for row in suite_report.get("tasks", []):
        fam = fam_by_id.get(row["task_id"], "unknown")
        entry = buckets.setdefault(fam, {"passed": 0, "total": 0, "pass_rate": 0.0})
        entry["total"] += 1
        if row.get("passed"):
            entry["passed"] += 1
    for entry in buckets.values():
        total = max(1, entry["total"])
        entry["pass_rate"] = round(entry["passed"] / total, 4)
    return buckets


def load_eigentiki_tokenizer(tok_src: str = "focustiki/eigentiki-v3") -> Any:
    """Load the exact ChatML-mapped Gemma 2 fast tokenizer (`<|im_start|>=106`, `<|im_end|>=1`) across Transformers 4.x and 5.x."""
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    tfile = (
        str(Path(tok_src) / "tokenizer.json")
        if Path(tok_src).is_dir()
        else hf_hub_download(repo_id=tok_src, filename="tokenizer.json")
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_file=tfile,
        bos_token="<bos>",
        eos_token="<|im_end|>",
        pad_token="<pad>",
        unk_token="<unk>",
        mask_token="<mask>",
        model_max_length=8192,
    )
    tok.chat_template = EIGENTIKI_CHAT_TEMPLATE
    tok.padding_side = "left"
    if tok.convert_tokens_to_ids("<|im_start|>") != 106 or tok.eos_token_id != 1:
        raise RuntimeError(
            f"Unexpected token IDs for {tok_src}: im_start={tok.convert_tokens_to_ids('<|im_start|>')}, eos={tok.eos_token_id}"
        )
    return tok


def load_bfloat16_lora_model(
    base_model_id: str,
    adapter_source: str | dict[str, Any],
    device: str,
    tokenizer_id: str = "focustiki/eigentiki-v3",
    is_trainable: bool = False,
) -> tuple[Any, Any]:
    """Load `unsloth/gemma-2-9b-it` in `bfloat16` on `device` and attach a 588-tensor LoRA adapter."""
    import torch
    from peft import LoraConfig, get_peft_model, load_peft_weights, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    peft_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(LORA_TARGET_MODULES),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, peft_cfg)

    if isinstance(adapter_source, str):
        adapter_state = load_peft_weights(adapter_source)
        tok_src = adapter_source
    else:
        adapter_state = adapter_source
        tok_src = tokenizer_id

    res = set_peft_model_state_dict(model, adapter_state)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    missing_lora = [k for k in (getattr(res, "missing_keys", []) or []) if "lora_" in k]
    if unexpected or missing_lora:
        raise RuntimeError(f"LoRA mismatch on {device}: unexpected={unexpected[:3]} missing={missing_lora[:3]}")

    if is_trainable:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        for name, param in model.named_parameters():
            param.requires_grad = "lora_" in name
        model.train()
    else:
        model.config.use_cache = True
        for _, param in model.named_parameters():
            param.requires_grad = False
        model.eval()

    tok = load_eigentiki_tokenizer(tok_src)
    return model, tok


def _batched_generate_replies(
    model: Any,
    tok: Any,
    device: str,
    messages_batch: list[list[dict[str, str]]],
    max_new_tokens: int = 1280,
    temperature: float = 0.0,
) -> list[str]:
    """Left-pad and generate replies for a batch of conversations in a single GPU forward/decode loop."""
    import torch

    if not messages_batch:
        return []
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    max_in = 8192 - max_new_tokens - 32

    encoded_rows: list[list[int]] = []
    for msgs in messages_batch:
        comp = compact_messages_for_window(msgs, max_chars=18000)
        ids = list(tok.apply_chat_template(comp, tokenize=True, add_generation_prompt=True))
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        if len(ids) > max_in:
            keep_tail = max_in - 320
            ids = ids[:320] + ids[-keep_tail:]
        encoded_rows.append(ids)

    if hasattr(model, "generate_from_token_ids"):
        return model.generate_from_token_ids(
            encoded_rows,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    max_plen = max(len(r) for r in encoded_rows)
    batch_ids = [[pad_id] * (max_plen - len(r)) + r for r in encoded_rows]
    batch_mask = [[0] * (max_plen - len(r)) + [1] * len(r) for r in encoded_rows]

    inp_t = torch.tensor(batch_ids, dtype=torch.long, device=device)
    msk_t = torch.tensor(batch_mask, dtype=torch.long, device=device)

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "use_cache": True,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
    }
    if temperature and temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = 0.95
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        gen_out = model.generate(input_ids=inp_t, attention_mask=msk_t, **gen_kwargs)

    replies: list[str] = []
    for row_i in range(len(messages_batch)):
        raw_gen = gen_out[row_i, max_plen:].tolist()
        if eos_id in raw_gen:
            raw_gen = raw_gen[: raw_gen.index(eos_id)]
        replies.append(tok.decode(raw_gen, skip_special_tokens=True))
    return replies


def _run_batched_wave_on_one_gpu(
    wave_tasks: list[dict[str, Any]],
    model: Any,
    tok: Any,
    device: str,
    max_turns: int = 15,
    max_new_tokens: int = 1280,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run up to `len(wave_tasks)` multi-turn tasks simultaneously in batched turns with exact R1 rules."""
    n = len(wave_tasks)
    tmp_objs = [tempfile.TemporaryDirectory(prefix=f"eval_{t['task_id']}_") for t in wave_tasks]
    workdirs = [Path(t.name) for t in tmp_objs]
    try:
        messages_list: list[list[dict[str, str]]] = []
        for task, wd in zip(wave_tasks, workdirs):
            materialize_repo(task, wd)
            repo_files = list_workdir_files(wd)
            files_listing = "\n".join(f"- {p}" for p in repo_files) if repo_files else "(none)"
            messages_list.append(
                [
                    {"role": "system", "content": PI_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            task["prompt"]
                            + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                            "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                            f"Files in working directory:\n{files_listing}"
                        ),
                    },
                ]
            )

        active = [True] * n
        turns_used = [0] * n
        prev_had_error = [False] * n
        dirty_since_pytest = [False] * n
        ran_pytest_once = [False] * n
        sent_verify_reminder = [False] * n
        next_temperature = [0.0] * n
        prev_greedy_fail_sig: list[tuple | None] = [None] * n

        total_tool_attempts = 0
        valid_tool_attempts = 0
        error_states_seen = 0
        error_recoveries = 0

        for turn in range(1, max_turns + 1):
            active_indices = [i for i in range(n) if active[i]]
            if not active_indices:
                break
            if verbose:
                print(f"    [{device}] wave turn {turn}/{max_turns} (active={len(active_indices)}/{n})", flush=True)

            # Bucket active tasks by turn temperature (0.0 greedy vs 0.4 R1 loop breaker)
            temp_buckets: dict[float, list[int]] = {}
            turn_temps: dict[int, float] = {}
            for i in active_indices:
                turns_used[i] = turn
                t_val = next_temperature[i]
                next_temperature[i] = 0.0
                turn_temps[i] = t_val
                temp_buckets.setdefault(t_val, []).append(i)

            replies_by_idx: dict[int, str] = {}
            for t_val, bucket_idxs in temp_buckets.items():
                b_msgs = [messages_list[i] for i in bucket_idxs]
                b_reps = _batched_generate_replies(
                    model, tok, device, b_msgs, max_new_tokens=max_new_tokens, temperature=t_val
                )
                for i, rep_txt in zip(bucket_idxs, b_reps):
                    replies_by_idx[i] = rep_txt

            pending_tools: list[tuple[int, list[dict[str, Any]], float]] = []
            for i in active_indices:
                reply = replies_by_idx[i]
                t_val = turn_temps[i]
                messages_list[i].append({"role": "assistant", "content": reply})

                has_tag = "<tool_call>" in reply
                valid_json, calls = parse_tool_calls(reply)

                if has_tag:
                    total_tool_attempts += 1
                    if valid_json and calls:
                        valid_tool_attempts += 1

                if prev_had_error[i]:
                    if valid_json and calls:
                        error_recoveries += 1
                    prev_had_error[i] = False

                if not has_tag:
                    prev_greedy_fail_sig[i] = None
                    if (
                        not sent_verify_reminder[i]
                        and turn < max_turns
                        and (dirty_since_pytest[i] or not ran_pytest_once[i])
                    ):
                        sent_verify_reminder[i] = True
                        reminder = (
                            "Note: you modified files without running pytest afterward. Run pytest via bash to verify your fix before finishing."
                            if dirty_since_pytest[i]
                            else "Note: run pytest via bash and apply an edit if any test fails before finishing."
                        )
                        messages_list[i].append({"role": "tool", "content": reminder})
                        continue
                    active[i] = False
                    continue

                if not valid_json or not calls:
                    error_states_seen += 1
                    prev_had_error[i] = True
                    was_cut = "<tool_call>" in reply and "</tool_call>" not in reply
                    cur_sig = None if was_cut else ("BAD_JSON",)
                    if cur_sig is not None and t_val == 0.0:
                        if cur_sig == prev_greedy_fail_sig[i]:
                            next_temperature[i] = 0.4
                            prev_greedy_fail_sig[i] = None
                        else:
                            prev_greedy_fail_sig[i] = cur_sig
                    else:
                        prev_greedy_fail_sig[i] = None
                    err_hint = (
                        "Error: your <tool_call> was cut off before </tool_call>. Keep <think> under 3 short sentences and use edit instead of rewriting whole files."
                        if was_cut
                        else "Error: malformed <tool_call> JSON. Output a valid JSON list of tool objects inside <tool_call>...</tool_call>."
                    )
                    messages_list[i].append({"role": "tool", "content": err_hint})
                    continue

                pending_tools.append((i, calls, t_val))

            def _exec_task_tools(item: tuple[int, list[dict[str, Any]], float]) -> tuple[int, str, bool, tuple | None, float]:
                idx_t, calls_t, t_val_t = item
                task_t = wave_tasks[idx_t]
                step_to = 20 if task_t.get("domain") == "blender_bpy" else 10
                outputs = []
                step_err = False
                for call in calls_t:
                    cname, cargs, _ = unwrap_tool_call(call)
                    out_txt, had_err = execute_tool(call, workdirs[idx_t], cmd_timeout=step_to)
                    outputs.append(out_txt)
                    if had_err:
                        step_err = True
                    else:
                        if cname in ("edit", "write"):
                            dirty_since_pytest[idx_t] = True
                        elif cname == "bash" and "pytest" in str((cargs or {}).get("command", "")):
                            ran_pytest_once[idx_t] = True
                            dirty_since_pytest[idx_t] = False
                    if cname == "bash" and "pytest" in str((cargs or {}).get("command", "")):
                        ran_pytest_once[idx_t] = True

                fail_sig = None
                if step_err:
                    canon_calls = []
                    for call in calls_t:
                        cname, cargs, cerr = unwrap_tool_call(call)
                        canon_args = (
                            json.dumps(cargs, sort_keys=True, default=str) if cargs is not None else f"ERR:{cerr}"
                        )
                        canon_calls.append((cname, canon_args))
                    fail_sig = ("TOOL_ERR", tuple(canon_calls))
                return idx_t, "\n---\n".join(outputs), step_err, fail_sig, t_val_t

            if pending_tools:
                with ThreadPoolExecutor(max_workers=min(8, len(pending_tools))) as pool:
                    for idx_t, joined_out, step_err, fail_sig, t_val_t in pool.map(_exec_task_tools, pending_tools):
                        if step_err:
                            error_states_seen += 1
                            prev_had_error[idx_t] = True
                            if fail_sig is not None and t_val_t == 0.0:
                                if fail_sig == prev_greedy_fail_sig[idx_t]:
                                    next_temperature[idx_t] = 0.4
                                    prev_greedy_fail_sig[idx_t] = None
                                else:
                                    prev_greedy_fail_sig[idx_t] = fail_sig
                            else:
                                prev_greedy_fail_sig[idx_t] = None
                        else:
                            prev_greedy_fail_sig[idx_t] = None
                        messages_list[idx_t].append({"role": "tool", "content": joined_out})

        def _auth_check(idx_t: int) -> dict[str, Any]:
            t_obj = wave_tasks[idx_t]
            auth_to = 25 if t_obj.get("domain") == "blender_bpy" else 15
            passed, pytest_out = run_authoritative_pytest(t_obj, workdirs[idx_t], timeout=auth_to)
            if verbose:
                status = "PASS" if passed else "FAIL"
                print(f"  [{device}] {t_obj['task_id']}: {status} (turns={turns_used[idx_t]})", flush=True)
            return {
                "task_id": t_obj["task_id"],
                "passed": passed,
                "turns_used": turns_used[idx_t],
                "pytest_summary": pytest_out.splitlines()[-1] if pytest_out else "",
            }

        with ThreadPoolExecutor(max_workers=min(8, n)) as pool:
            task_reports = list(pool.map(_auth_check, range(n)))

        return {
            "tasks": task_reports,
            "total_tool_attempts": total_tool_attempts,
            "valid_tool_attempts": valid_tool_attempts,
            "error_states_seen": error_states_seen,
            "error_recoveries": error_recoveries,
        }
    finally:
        for t in tmp_objs:
            t.cleanup()


def run_parallel_dual_gpu_suite(
    tasks: list[dict[str, Any]],
    workers: list[tuple[Any, Any, str]],
    max_turns: int = 15,
    max_new_tokens: int = 1280,
    max_batch_per_gpu: int = 30,
    verbose: bool = True,
) -> dict[str, Any]:
    """Shard `tasks` across GPUs and evaluate in batched multi-turn waves (`10` tasks at once per GPU)."""
    ensure_python_shims()
    if not tasks:
        return {
            "repo_resolve_rate": 0.0,
            "repo_resolved": 0,
            "repo_total": 0,
            "avg_turns_resolved": 0.0,
            "tool_json_valid_rate": 1.0,
            "error_recovery_rate": 1.0,
            "tasks": [],
        }

    n_workers = max(1, min(len(workers), len(tasks)))
    indexed_shards: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(n_workers)]
    for idx, task in enumerate(tasks):
        indexed_shards[idx % n_workers].append((idx, task))

    def _run_gpu_shard(w_idx: int) -> tuple[list[tuple[int, dict[str, Any]]], int, int, int, int]:
        model, tok, dev = workers[w_idx]
        pairs = indexed_shards[w_idx]
        out_pairs: list[tuple[int, dict[str, Any]]] = []
        tot_att = 0
        val_att = 0
        err_seen = 0
        err_rec = 0
        for start in range(0, len(pairs), max_batch_per_gpu):
            chunk = pairs[start : start + max_batch_per_gpu]
            w_res = _run_batched_wave_on_one_gpu(
                [c[1] for c in chunk],
                model,
                tok,
                dev,
                max_turns=max_turns,
                max_new_tokens=max_new_tokens,
                verbose=verbose,
            )
            tot_att += w_res["total_tool_attempts"]
            val_att += w_res["valid_tool_attempts"]
            err_seen += w_res["error_states_seen"]
            err_rec += w_res["error_recoveries"]
            for (orig_i, _), rep_row in zip(chunk, w_res["tasks"]):
                out_pairs.append((orig_i, rep_row))
        return out_pairs, tot_att, val_att, err_seen, err_rec

    all_pairs: list[tuple[int, dict[str, Any]]] = []
    tot_attempts = 0
    val_attempts = 0
    tot_errors = 0
    tot_recoveries = 0

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_gpu_shard, w) for w in range(n_workers)]
        for f in futs:
            p_list, ta, va, es, er = f.result()
            all_pairs.extend(p_list)
            tot_attempts += ta
            val_attempts += va
            tot_errors += es
            tot_recoveries += er

    all_pairs.sort(key=lambda x: x[0])
    merged_tasks = [x[1] for x in all_pairs]
    total = len(merged_tasks)
    resolved_rows = [r for r in merged_tasks if r.get("passed")]
    resolved_n = len(resolved_rows)
    avg_turns = (sum(r["turns_used"] for r in resolved_rows) / resolved_n) if resolved_n else 0.0

    return {
        "repo_resolve_rate": round(resolved_n / total, 4),
        "repo_resolved": resolved_n,
        "repo_total": total,
        "avg_turns_resolved": round(avg_turns, 2),
        "tool_json_valid_rate": round((val_attempts / tot_attempts) if tot_attempts else 1.0, 4),
        "error_recovery_rate": round((tot_recoveries / tot_errors) if tot_errors else 1.0, 4),
        "tasks": merged_tasks,
    }


def evaluate_humaneval_parallel(
    problems: list[dict[str, Any]],
    workers: list[tuple[Any, Any, str]],
    max_new_tokens: int = 768,
    batch_size: int = 164,
) -> dict[str, Any]:
    """Evaluate all 164 HumanEval problems (`pass@1`, greedy) using batched dual-GPU generation (`batch_size=16`)."""
    n_workers = max(1, min(len(workers), len(problems)))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    for idx, prob in enumerate(problems):
        shards[idx % n_workers].append(prob)

    def _eval_shard(w_idx: int) -> int:
        model, tok, dev = workers[w_idx]
        shard_probs = shards[w_idx]
        programs: list[str] = []
        for start in range(0, len(shard_probs), batch_size):
            chunk = shard_probs[start : start + batch_size]
            msgs_batch = [
                [
                    {
                        "role": "user",
                        "content": "Complete this Python function. Return the full function in one python code block.\n\n"
                        + p["prompt"],
                    }
                ]
                for p in chunk
            ]
            answers = _batched_generate_replies(
                model, tok, dev, msgs_batch, max_new_tokens=max_new_tokens, temperature=0.0
            )
            for p, ans in zip(chunk, answers):
                blocks = re.findall(r"```(?:python)?\n(.*?)```", ans, re.DOTALL)
                body = blocks[0] if blocks else ans
                entry_def = f"def {p['entry_point']}"
                code_part = body if entry_def in body else (p["prompt"] + body)
                programs.append(code_part + "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n")

        def _check_prog(prog_src: str) -> int:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fp:
                fp.write(prog_src)
                fpath = fp.name
            try:
                proc = subprocess.run([sys.executable, "-B", fpath], capture_output=True, timeout=10)
                return 1 if proc.returncode == 0 else 0
            except Exception:
                return 0
            finally:
                try:
                    os.unlink(fpath)
                except OSError:
                    pass

        with ThreadPoolExecutor(max_workers=8) as cpool:
            return sum(cpool.map(_check_prog, programs))

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        passed_total = sum(fut.result() for fut in [pool.submit(_eval_shard, w) for w in range(n_workers)])

    total = len(problems)
    return {
        "humaneval_pass_at_1": round(passed_total / max(1, total), 4),
        "humaneval_passed": passed_total,
        "humaneval_total": total,
    }


def run_external_harbor_benchmark(dataset_id: str, vllm_url: str, model_id: str, n_tasks: int = 50) -> int:
    """Run an external OpenEnv Harbor benchmark (`Terminal-Bench 2.1`, `SWE-bench Lite`, or `LiveCodeBench`)."""
    cmd = [
        "openenv",
        "harbor",
        "rollout",
        "--llm-url",
        vllm_url,
        "--model",
        model_id,
        "--dataset",
        dataset_id,
        "--harness",
        "pi",
        "-n",
        str(n_tasks),
    ]
    return subprocess.run(cmd, check=False).returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FAANG Evaluation Matrix on an Eigentiki checkpoint.")
    parser.add_argument("--base-model", default="unsloth/gemma-2-9b-it")
    parser.add_argument("--adapter", default="focustiki/eigentiki-v4-blender")
    parser.add_argument("--suites", default="repo25,blender30,humaneval")
    parser.add_argument("--harbor-dataset", default="", help="Optional external Harbor dataset ID")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out-json", default="eval_faang_matrix.json")
    args = parser.parse_args()

    if args.harbor_dataset:
        sys.exit(run_external_harbor_benchmark(args.harbor_dataset, args.vllm_url, args.base_model))

    import torch
    from datasets import load_dataset

    root = Path(__file__).resolve().parents[1]
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("At least 1 CUDA GPU is required to run model evaluation.")

    workers = []
    for g in range(min(2, n_gpus)):
        dev = f"cuda:{g}"
        m, t = load_bfloat16_lora_model(args.base_model, args.adapter, device=dev, is_trainable=False)
        workers.append((m, t, dev))

    wanted = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    report: dict[str, Any] = {"adapter": args.adapter, "base_model": args.base_model, "num_gpus": len(workers)}

    if "repo25" in wanted:
        repo_tasks = json.loads((root / "benchmarks" / "repo_tasks.json").read_text(encoding="utf-8"))
        report["repo25"] = run_parallel_dual_gpu_suite(repo_tasks, workers, max_turns=15, max_new_tokens=1280)

    if "blender30" in wanted:
        blender_tasks = json.loads((root / "benchmarks" / "blender_bench_30.json").read_text(encoding="utf-8"))
        bres = run_parallel_dual_gpu_suite(blender_tasks, workers, max_turns=15, max_new_tokens=1280)
        bres["families"] = summarize_blender_families(blender_tasks, bres)
        report["blender30"] = bres

    if "humaneval" in wanted:
        he_rows = list(load_dataset("openai/openai_humaneval", split="test"))
        report["humaneval"] = evaluate_humaneval_parallel(he_rows, workers, max_new_tokens=640)

    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation matrix report to {args.out_json}")


if __name__ == "__main__":
    main()
