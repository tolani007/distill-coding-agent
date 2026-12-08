#!/usr/bin/env python3
"""Head-to-Head Evaluator: Base `unsloth/gemma-2-9b-it` vs `focustiki/eigentiki-v5-blender` on Headless Blender 4.2 LTS.

Supports two execution modes:
1. Cloud GPU Benchmark (all 30 held-out `BlenderBench-30` tasks in ~90s via vLLM + Punica Multi-LoRA on Modal):
     modal run harbor_grpo/compare_base_vs_blender.py
2. Local or Colab Single-GPU PyTorch CLI (loads base weights once and toggles `disable_adapter()` at zero extra VRAM):
     python3 harbor_grpo/compare_base_vs_blender.py --local --task-id bbench_04_30_torus_studio_render --load-in-4bit
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

for _cand_root in ("/workspace", str(Path(__file__).resolve().parents[1])):
    if Path(_cand_root).exists() and _cand_root not in sys.path:
        sys.path.insert(0, _cand_root)

from harbor_grpo.run_faang_eval_matrix import (
    LORA_TARGET_MODULES,
    load_eigentiki_tokenizer,
    summarize_blender_families,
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

BASE_MODEL_ID = "unsloth/gemma-2-9b-it"
V5_BLENDER_ID = "focustiki/eigentiki-v5-blender"

BASE_GEMMA_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'assistant' %}{% set role = 'model' %}{% else %}{% set role = 'user' %}{% endif %}"
    "{{ '<start_of_turn>' + role + '\n' + (message['content'] | trim) + '<end_of_turn>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
)


def format_messages_for_base_gemma(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Convert system/user/tool/assistant turns into strict alternating Gemma 2 user/assistant turns.

    Base `unsloth/gemma-2-9b-it` has no native `system` or `tool` role and expects `<start_of_turn>user`
    and `<start_of_turn>model` to alternate strictly. Folding `system` into the first `user` turn and
    wrapping `tool` outputs inside `<tool_response>...</tool_response>` gives Base Gemma 2 the exact same
    tool specification and repository observations without breaking its pretraining turn format.
    """
    converted: list[dict[str, str]] = []
    sys_prefix = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            sys_prefix = content.strip() + "\n\n"
        elif role in ("user", "tool"):
            txt = f"<tool_response>\n{content}\n</tool_response>" if role == "tool" else content
            if sys_prefix:
                txt = sys_prefix + txt
                sys_prefix = ""
            if converted and converted[-1]["role"] == "user":
                converted[-1]["content"] += "\n\n" + txt
            else:
                converted.append({"role": "user", "content": txt})
        elif role == "assistant":
            converted.append({"role": "assistant", "content": content})
    if sys_prefix and not converted:
        converted.append({"role": "user", "content": sys_prefix.strip()})
    return converted


def load_base_gemma_tokenizer(base_model_id: str = BASE_MODEL_ID) -> Any:
    """Load native Gemma 2 fast tokenizer (`<start_of_turn>=106`, `<end_of_turn>=107`) across Transformers 4.x and 5.x."""
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    tfile = (
        str(Path(base_model_id) / "tokenizer.json")
        if Path(base_model_id).is_dir()
        else hf_hub_download(repo_id=base_model_id, filename="tokenizer.json")
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_file=tfile,
        bos_token="<bos>",
        eos_token="<end_of_turn>",
        pad_token="<pad>",
        unk_token="<unk>",
        mask_token="<mask>",
        model_max_length=8192,
    )
    tok.chat_template = BASE_GEMMA_CHAT_TEMPLATE
    tok.padding_side = "left"
    sot_id = tok.convert_tokens_to_ids("<start_of_turn>")
    eot_id = tok.convert_tokens_to_ids("<end_of_turn>")
    if sot_id != 106 or eot_id != 107:
        raise RuntimeError(f"Unexpected Base Gemma 2 token IDs: start_of_turn={sot_id}, end_of_turn={eot_id}")
    return tok


def encode_messages_for_target(
    messages: list[dict[str, str]],
    tok: Any,
    is_base_gemma: bool,
    max_new_tokens: int = 1408,
) -> list[int]:
    """Compact and tokenize a multi-turn conversation using each model's native chat template."""
    comp = compact_messages_for_window(messages, max_chars=18000)
    formatted = format_messages_for_base_gemma(comp) if is_base_gemma else comp
    ids = list(tok.apply_chat_template(formatted, tokenize=True, add_generation_prompt=True))
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    max_in = 8192 - max_new_tokens - 32
    if len(ids) > max_in:
        keep_tail = max_in - 320
        ids = ids[:320] + ids[-keep_tail:]
    return ids


def run_multiturn_suite_with_generator(
    tasks: list[dict[str, Any]],
    tok: Any,
    is_base_gemma: bool,
    generate_batch_fn: Any,
    max_turns: int = 10,
    max_new_tokens: int = 1408,
    sample_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a list of headless Blender 4.2 tasks with identical read-only `tests/` rules and capture sample outputs."""
    ensure_python_shims()
    n = len(tasks)
    tmp_objs = [tempfile.TemporaryDirectory(prefix=f"cmp_{t['task_id']}_") for t in tasks]
    workdirs = [Path(t.name) for t in tmp_objs]
    sample_ids = sample_task_ids or set()

    try:
        messages_list: list[list[dict[str, str]]] = []
        first_replies: dict[str, str] = {}
        for task, wd in zip(tasks, workdirs):
            materialize_repo(task, wd)
            repo_files = list_workdir_files(wd)
            flist = "\n".join(f"- {p}" for p in repo_files) if repo_files else "(none)"
            messages_list.append(
                [
                    {"role": "system", "content": PI_SYSTEM_PROMPT},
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
            )

        active = [True] * n
        turns_used = [0] * n
        dirty_since_pytest = [False] * n
        ran_pytest_once = [False] * n
        sent_verify_reminder = [False] * n
        total_tool_attempts = 0
        valid_tool_attempts = 0

        for turn in range(1, max_turns + 1):
            active_idxs = [i for i in range(n) if active[i]]
            if not active_idxs:
                break

            prompt_id_rows = [
                encode_messages_for_target(messages_list[i], tok, is_base_gemma, max_new_tokens=max_new_tokens)
                for i in active_idxs
            ]
            replies = generate_batch_fn(prompt_id_rows, max_new_tokens)

            pending_tools: list[tuple[int, list[dict[str, Any]]]] = []
            for i, reply in zip(active_idxs, replies):
                turns_used[i] = turn
                tid = tasks[i]["task_id"]
                if turn == 1 and tid in sample_ids:
                    first_replies[tid] = reply[:900]
                messages_list[i].append({"role": "assistant", "content": reply})

                has_tag = "<tool_call>" in reply
                valid_json, calls = parse_tool_calls(reply)
                if has_tag:
                    total_tool_attempts += 1
                    if valid_json and calls:
                        valid_tool_attempts += 1

                if not has_tag:
                    if (
                        not sent_verify_reminder[i]
                        and turn < max_turns
                        and (dirty_since_pytest[i] or not ran_pytest_once[i])
                    ):
                        sent_verify_reminder[i] = True
                        reminder = (
                            "Note: you modified files without running pytest afterward. Run pytest via bash to verify your fix before finishing."
                            if dirty_since_pytest[i]
                            else "Note: use <tool_call> JSON to read src/build_scene.py, edit the bug, and run pytest via bash before finishing."
                        )
                        messages_list[i].append({"role": "tool", "content": reminder})
                        continue
                    active[i] = False
                    continue

                if not valid_json or not calls:
                    messages_list[i].append(
                        {
                            "role": "tool",
                            "content": (
                                "Error: malformed <tool_call> JSON. Output valid JSON inside <tool_call>...</tool_call>, "
                                'for example: <tool_call>[{"name": "read", "arguments": {"path": "src/build_scene.py"}}]</tool_call>.'
                            ),
                        }
                    )
                    continue

                pending_tools.append((i, calls))

            def _exec_task_calls(item: tuple[int, list[dict[str, Any]]]) -> tuple[int, str, bool, bool]:
                idx, call_list = item
                wd = workdirs[idx]
                outs: list[str] = []
                did_mut = False
                did_pt = False
                for c in call_list[:6]:
                    cname, cargs, _ = unwrap_tool_call(c)
                    out_s, err_b = execute_tool(c, wd, cmd_timeout=30)
                    outs.append(out_s)
                    if not err_b and cname in ("write", "edit"):
                        did_mut = True
                    if cname == "bash" and isinstance(cargs, dict) and "pytest" in str(cargs.get("command", "")):
                        did_pt = True
                return idx, "\n---\n".join(outs), did_mut, did_pt

            if pending_tools:
                with ThreadPoolExecutor(max_workers=min(8, len(pending_tools))) as pool:
                    for idx, joined_out, did_mut, did_pt in pool.map(_exec_task_calls, pending_tools):
                        if did_mut:
                            dirty_since_pytest[idx] = True
                        if did_pt:
                            ran_pytest_once[idx] = True
                            dirty_since_pytest[idx] = False
                        messages_list[idx].append({"role": "tool", "content": joined_out})

        def _verify_one(idx: int) -> dict[str, Any]:
            t_item = tasks[idx]
            wd = workdirs[idx]
            passed, summary = run_authoritative_pytest(t_item, wd, timeout=40)
            row: dict[str, Any] = {
                "task_id": t_item["task_id"],
                "family": t_item.get("family", "unknown"),
                "passed": bool(passed),
                "turns_used": turns_used[idx],
                "pytest_summary": summary,
            }
            if t_item["task_id"] in sample_ids:
                src_p = wd / "src" / "build_scene.py"
                row["turn1_reply"] = first_replies.get(t_item["task_id"], "")
                row["final_build_scene"] = src_p.read_text(encoding="utf-8") if src_p.exists() else ""
            return row

        with ThreadPoolExecutor(max_workers=min(8, max(1, n))) as pool:
            task_rows = list(pool.map(_verify_one, range(n)))

        resolved = sum(1 for r in task_rows if r["passed"])
        resolved_turns = [r["turns_used"] for r in task_rows if r["passed"]]
        suite_report: dict[str, Any] = {
            "repo_resolved": resolved,
            "repo_total": n,
            "repo_resolve_rate": round(resolved / max(1, n), 4),
            "avg_turns_resolved": round(sum(resolved_turns) / len(resolved_turns), 2) if resolved_turns else 0.0,
            "tool_json_valid_rate": round(valid_tool_attempts / total_tool_attempts, 4) if total_tool_attempts else 0.0,
            "total_tool_attempts": total_tool_attempts,
            "valid_tool_attempts": valid_tool_attempts,
            "tasks": task_rows,
        }
        suite_report["families"] = summarize_blender_families(tasks, suite_report)
        return suite_report
    finally:
        for tmp_d in tmp_objs:
            tmp_d.cleanup()


def run_local_pytorch_comparison(
    tasks: list[dict[str, Any]],
    base_model_id: str = BASE_MODEL_ID,
    adapter_id: str = V5_BLENDER_ID,
    load_in_4bit: bool = False,
    max_turns: int = 8,
) -> dict[str, Any]:
    """Compare Base Gemma 2 vs `focustiki/eigentiki-v5-blender` on a single GPU using `MODEL.disable_adapter()`."""
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_tok = load_base_gemma_tokenizer(base_model_id)
    agent_tok = load_eigentiki_tokenizer(adapter_id)

    model_kwargs: dict[str, Any] = {"attn_implementation": "sdpa"}
    if load_in_4bit and device == "cuda":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = {"": 0}
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16

    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, **model_kwargs)
    peft_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(LORA_TARGET_MODULES),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_cfg, adapter_name="v5_blender")
    state = load_file(hf_hub_download(repo_id=adapter_id, filename="adapter_model.safetensors"), device="cpu")
    set_peft_model_state_dict(model, state, adapter_name="v5_blender")
    model.set_adapter("v5_blender")
    model.eval()
    if not (load_in_4bit and device == "cuda"):
        model.to(device)

    sample_ids = {t["task_id"] for t in tasks[:5]}

    def _hf_batch_gen(tok: Any, stop_ids: list[int], disable_lora: bool):
        def _gen(prompt_rows: list[list[int]], max_new_tokens: int) -> list[str]:
            pad_id = tok.pad_token_id
            max_plen = max(len(r) for r in prompt_rows)
            b_ids = [[pad_id] * (max_plen - len(r)) + r for r in prompt_rows]
            b_msk = [[0] * (max_plen - len(r)) + [1] * len(r) for r in prompt_rows]
            inp_t = torch.tensor(b_ids, dtype=torch.long, device=device)
            msk_t = torch.tensor(b_msk, dtype=torch.long, device=device)
            if disable_lora:
                with model.disable_adapter(), torch.no_grad():
                    out = model.generate(
                        input_ids=inp_t,
                        attention_mask=msk_t,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=stop_ids,
                        pad_token_id=pad_id,
                    )
            else:
                model.set_adapter("v5_blender")
                with torch.no_grad():
                    out = model.generate(
                        input_ids=inp_t,
                        attention_mask=msk_t,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=stop_ids,
                        pad_token_id=pad_id,
                    )
            replies: list[str] = []
            stop_set = set(stop_ids)
            for row_i in range(len(prompt_rows)):
                gen_ids = out[row_i, max_plen:].detach().cpu().tolist()
                cut = next((k for k, tid in enumerate(gen_ids) if tid in stop_set), len(gen_ids))
                replies.append(tok.decode(gen_ids[:cut], skip_special_tokens=True).strip())
            return replies

        return _gen

    t0 = time.perf_counter()
    base_rep = run_multiturn_suite_with_generator(
        tasks=tasks,
        tok=base_tok,
        is_base_gemma=True,
        generate_batch_fn=_hf_batch_gen(base_tok, [1, 107], disable_lora=True),
        max_turns=max_turns,
        sample_task_ids=sample_ids,
    )
    agent_rep = run_multiturn_suite_with_generator(
        tasks=tasks,
        tok=agent_tok,
        is_base_gemma=False,
        generate_batch_fn=_hf_batch_gen(agent_tok, [1], disable_lora=False),
        max_turns=max_turns,
        sample_task_ids=sample_ids,
    )
    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "base_model": base_model_id,
        "blender_agent": adapter_id,
        "base_report": base_rep,
        "agent_report": agent_rep,
    }


def format_comparison_markdown(result: dict[str, Any]) -> str:
    """Render a clean side-by-side Markdown comparison table for terminal or report output."""
    b = result["base_report"]
    a = result["agent_report"]
    lines = [
        f"## Head to Head Blender 4.2 LTS Comparison ({b['repo_total']} Tasks)",
        "",
        "| Metric | Base `unsloth/gemma-2-9b-it` | Trained `focustiki/eigentiki-v5-blender` | Gain |",
        "| :--- | :---: | :---: | :---: |",
        (
            f"| **Overall Pass Rate** | `{b['repo_resolved']} / {b['repo_total']}` (`{b['repo_resolve_rate'] * 100:.1f}%`) | "
            f"**`{a['repo_resolved']} / {a['repo_total']}` (`{a['repo_resolve_rate'] * 100:.1f}%`)** | "
            f"**`+{(a['repo_resolve_rate'] - b['repo_resolve_rate']) * 100:.1f} pp`** |"
        ),
        (
            f"| **Valid Tool Call JSON Rate** | `{b['tool_json_valid_rate'] * 100:.1f}%` (`{b['valid_tool_attempts']}/{b['total_tool_attempts']}`) | "
            f"**`{a['tool_json_valid_rate'] * 100:.1f}%` (`{a['valid_tool_attempts']}/{a['total_tool_attempts']}`)** | "
            f"`+{(a['tool_json_valid_rate'] - b['tool_json_valid_rate']) * 100:.1f} pp` |"
        ),
    ]
    for fam in ("bmesh_geometry", "hierarchy_constraints", "shader_nodes", "camera_render", "asset_export"):
        if fam in a.get("families", {}):
            bf = b.get("families", {}).get(fam, {"passed": 0, "total": 0, "pass_rate": 0.0})
            af = a["families"][fam]
            lines.append(
                f"| Family `{fam}` | `{bf['passed']} / {bf['total']}` (`{bf['pass_rate'] * 100:.1f}%`) | "
                f"**`{af['passed']} / {af['total']}` (`{af['pass_rate'] * 100:.1f}%`)** | "
                f"`+{(af['pass_rate'] - bf['pass_rate']) * 100:.1f} pp` |"
            )
    return "\n".join(lines)


try:
    import modal
    from harbor_grpo.modal_async_grpo import SECRET_NAME
    from harbor_grpo.modal_stage5_curriculum import stage5_image

    app = modal.App("compare-base-gemma-vs-eigentiki-v5-blender", image=stage5_image)

    @app.function(
        gpu=["H100", "A100-80GB", "L40S"],
        cpu=12.0,
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        timeout=2400,
    )
    def compare_on_modal_vllm(limit: int = 0, max_turns: int = 10) -> dict[str, Any]:
        """Run all 30 held-out `BlenderBench-30` tasks on Base Gemma 2 9B vs `eigentiki-v5-blender` via vLLM."""
        from huggingface_hub import snapshot_download
        import torch
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        bench_path = Path("/workspace/benchmarks/blender_bench_30.json")
        tasks = json.loads(bench_path.read_text(encoding="utf-8"))
        if limit and limit > 0:
            tasks = tasks[: int(limit)]

        sample_ids = {
            "bbench_01_30_obelisk_bmesh",
            "bbench_02_30_turret_hierarchy",
            "bbench_03_30_brushed_steel_shader",
            "bbench_04_30_torus_studio_render",
            "bbench_05_30_crate_obj_export",
        }
        base_tok = load_base_gemma_tokenizer(BASE_MODEL_ID)
        agent_tok = load_eigentiki_tokenizer(V5_BLENDER_ID)

        tok_dir = "/tmp/eigentiki_cmp_tok"
        agent_tok.save_pretrained(tok_dir)
        v5_lora_dir = snapshot_download(V5_BLENDER_ID)
        gpu_name = torch.cuda.get_device_name(0)

        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        llm = LLM(
            model=BASE_MODEL_ID,
            tokenizer=tok_dir,
            dtype="bfloat16",
            max_model_len=8192,
            enable_lora=True,
            max_lora_rank=32,
            max_loras=2,
            gpu_memory_utilization=0.88,
        )

        def _make_vllm_gen(tok: Any, stop_ids: list[int], lora_req: Any | None):
            def _gen(prompt_rows: list[list[int]], max_new_tokens: int) -> list[str]:
                if not prompt_rows:
                    return []
                sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, stop_token_ids=stop_ids)
                prompts_obj = [{"prompt_token_ids": p} for p in prompt_rows]
                outs = llm.generate(prompts_obj, sp, lora_request=lora_req, use_tqdm=False)
                return [tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True).strip() for o in outs]

            return _gen

        t0 = time.perf_counter()
        print(f"[1/2] Evaluating Base Model `{BASE_MODEL_ID}` (no LoRA) on {len(tasks)} Blender 4.2 tasks...", flush=True)
        base_rep = run_multiturn_suite_with_generator(
            tasks=tasks,
            tok=base_tok,
            is_base_gemma=True,
            generate_batch_fn=_make_vllm_gen(base_tok, [1, 107], lora_req=None),
            max_turns=max_turns,
            sample_task_ids=sample_ids,
        )
        print(
            f"  -> Base `{BASE_MODEL_ID}` resolved {base_rep['repo_resolved']}/{base_rep['repo_total']} "
            f"(valid tool JSON={base_rep['tool_json_valid_rate']*100:.1f}%)",
            flush=True,
        )

        print(f"[2/2] Evaluating Trained Agent `{V5_BLENDER_ID}` on {len(tasks)} Blender 4.2 tasks...", flush=True)
        v5_lreq = LoRARequest("eigentiki_v5_blender", 1, v5_lora_dir)
        agent_rep = run_multiturn_suite_with_generator(
            tasks=tasks,
            tok=agent_tok,
            is_base_gemma=False,
            generate_batch_fn=_make_vllm_gen(agent_tok, [1], lora_req=v5_lreq),
            max_turns=max_turns,
            sample_task_ids=sample_ids,
        )
        print(
            f"  -> Trained `{V5_BLENDER_ID}` resolved {agent_rep['repo_resolved']}/{agent_rep['repo_total']} "
            f"(valid tool JSON={agent_rep['tool_json_valid_rate']*100:.1f}%)",
            flush=True,
        )

        return {
            "gpu": gpu_name,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "base_model": BASE_MODEL_ID,
            "blender_agent": V5_BLENDER_ID,
            "base_report": base_rep,
            "agent_report": agent_rep,
        }

    @app.local_entrypoint()
    def modal_main(limit: int = 0, max_turns: int = 10, out_json: str = "") -> None:
        res = compare_on_modal_vllm.remote(limit=limit, max_turns=max_turns)
        print("\n" + format_comparison_markdown(res) + "\n")
        if out_json:
            out_p = Path(out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"Saved detailed JSON comparison to {out_p}")

except ImportError:
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Base Gemma 2 9B vs focustiki/eigentiki-v5-blender on BlenderBench-30.")
    parser.add_argument("--local", action="store_true", help="Run locally via PyTorch + PEFT disable_adapter().")
    parser.add_argument("--task-id", default="", help="Optional single BlenderBench-30 task_id (e.g. bbench_04_30_torus_studio_render).")
    parser.add_argument("--limit", type=int, default=1, help="Number of tasks to run in --local mode when --task-id is omitted.")
    parser.add_argument("--max-turns", type=int, default=8, help="Max multi-turn tool iterations per task.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Use 4-bit NF4 quantization for 16GB T4/consumer GPUs.")
    parser.add_argument("--out-json", default="", help="Optional output JSON report path.")
    args = parser.parse_args()

    bench_path = Path(__file__).resolve().parents[1] / "benchmarks" / "blender_bench_30.json"
    tasks = json.loads(bench_path.read_text(encoding="utf-8"))
    if args.task_id:
        tasks = [t for t in tasks if t["task_id"] == args.task_id]
        if not tasks:
            raise SystemExit(f"Task ID not found in blender_bench_30.json: {args.task_id}")
    elif args.limit > 0:
        tasks = tasks[: args.limit]

    if not args.local:
        raise SystemExit(
            "Pass --local for single-GPU PyTorch mode, or run `modal run harbor_grpo/compare_base_vs_blender.py` for full 30-task cloud vLLM mode."
        )

    res = run_local_pytorch_comparison(
        tasks=tasks,
        load_in_4bit=args.load_in_4bit,
        max_turns=args.max_turns,
    )
    print("\n" + format_comparison_markdown(res) + "\n")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
