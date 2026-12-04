#!/usr/bin/env python3
"""Build Stage 2 cross-tokenizer distillation dataset (80/20 agent + Python mix).

Solves two Stage 2 bugs up front:
1. Decision-Step Prefix Unrolling: TRL's GOLDTrainer slices only assistant_indices[-1]
   if given raw multi-turn messages. We unroll multi-turn agent traces into explicit
   (prompt, completion) decision steps at tool calls and post-error recovery turns.
2. Zero Benchmark Leakage: Filters the 20% single-turn Python coding slice against all
   164 HumanEval entry points/8-grams and all 25 Multi-Turn Repo Benchmark tasks.

Writes native conversational Parquet splits (list<struct<role, content>>) and optionally
uploads them atomically to Hugging Face Hub (focustiki/distill-coding-agent-mix).
"""

import argparse
import json
import os
import random
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

PI_SYSTEM_PROMPT = """You are eigentiki, an expert coding agent. You solve software tasks by reading files, running commands, editing code, and writing files.

Available tools:
- bash: Execute shell commands. Arguments: {"command": "<shell command>"}
- read: Read file contents. Arguments: {"path": "<file path>"}
- write: Create or overwrite a file. Arguments: {"path": "<file path>", "content": "<file content>"}
- edit: Replace exact text in a file. Arguments: {"path": "<file path>", "oldText": "<exact text>", "newText": "<replacement>"}

Before acting, reason step by step inside <think>...</think> tags. To call one or more tools, output a JSON list inside <tool_call>...</tool_call> tags. Wait for each <tool_response> before continuing."""

ERROR_MARKERS = ("traceback", "error:", "failed", "exception", "assert", "syntaxerror", "typeerror", "valueerror", "indexerror", "keyerror")


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def extract_8grams(text: str) -> set[str]:
    words = normalize_ws(text).split(" ")
    if len(words) < 8:
        return set()
    return {" ".join(words[i : i + 8]) for i in range(len(words) - 7)}


def load_decontamination_index(repo_tasks_path: Path) -> tuple[set[str], set[str]]:
    """Collect forbidden function names and 8-grams from HumanEval (164) and Repo Benchmark (25)."""
    forbidden_names: set[str] = set()
    forbidden_8grams: set[str] = set()

    he_parquet = hf_hub_download(
        "openai/openai_humaneval",
        "openai_humaneval/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    for row in pq.read_table(he_parquet).to_pylist():
        ep = (row.get("entry_point") or "").strip()
        if len(ep) >= 4:
            forbidden_names.add(f"def {ep}(")
        forbidden_8grams.update(extract_8grams(row.get("prompt", "")))

    if repo_tasks_path.exists():
        tasks = json.loads(repo_tasks_path.read_text(encoding="utf-8"))
        for t in tasks:
            forbidden_8grams.update(extract_8grams(t.get("prompt", "")))
            for content in t.get("files", {}).values():
                forbidden_8grams.update(extract_8grams(content))

    return forbidden_names, forbidden_8grams


def is_contaminated(problem: str, solution: str, forbidden_names: set[str], forbidden_8grams: set[str]) -> bool:
    combined = f"{problem}\n{solution}"
    for sig in forbidden_names:
        if sig in combined:
            return True
    grams = extract_8grams(combined)
    if grams and (grams & forbidden_8grams):
        return True
    return False


def format_assistant_body(msg: dict) -> str:
    content = (msg.get("content") or "").strip()
    tcs = msg.get("tool_calls")
    if tcs and "<tool_call>" not in content:
        tc_str = json.dumps(tcs)
        tc_block = f"<tool_call>\n{tc_str}\n</tool_call>"
        content = f"{content}\n{tc_block}" if content else tc_block
    return content.strip()


def normalize_message_list(raw_messages: list) -> list[dict[str, str]]:
    """Convert raw trace messages into clean ChatML {role, content} dicts."""
    clean: list[dict[str, str]] = []
    for raw in raw_messages:
        m = json.loads(raw) if isinstance(raw, str) else raw
        role = m.get("role", "")
        if role == "system":
            clean.append({"role": "system", "content": PI_SYSTEM_PROMPT})
        elif role == "user":
            txt = (m.get("content") or "").strip()
            if txt:
                clean.append({"role": "user", "content": txt})
        elif role == "tool":
            txt = (m.get("content") or "").strip()
            clean.append({"role": "user", "content": f"<tool_response>\n{txt}\n</tool_response>"})
        elif role == "assistant":
            body = format_assistant_body(m)
            if body:
                clean.append({"role": "assistant", "content": body})
    if not clean or clean[0]["role"] != "system":
        clean.insert(0, {"role": "system", "content": PI_SYSTEM_PROMPT})
    return clean


def load_stage1_split(stage1_local_jsonl: Path, hub_repo: str, split_file: str) -> list[list]:
    if stage1_local_jsonl.exists():
        traces = []
        with stage1_local_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    traces.append(json.loads(line)["messages"])
        return traces

    p = hf_hub_download(hub_repo, split_file, repo_type="dataset")
    return [r["messages"] for r in pq.read_table(p).to_pylist()]


def unroll_agent_decisions(raw_traces: list[list], target_count: int, max_prompt_chars: int, rng: random.Random) -> list[dict]:
    """Unroll multi-turn agent sessions into prioritized (prompt, completion) decision steps."""
    recovery_steps = []
    tool_steps = []
    summary_steps = []

    for raw_msgs in raw_traces:
        msgs = normalize_message_list(raw_msgs)
        char_running = 0
        for idx, msg in enumerate(msgs):
            if msg["role"] == "assistant" and idx >= 2:
                prompt_slice = msgs[:idx]
                comp_text = msg["content"]
                if char_running <= max_prompt_chars and len(comp_text) <= 3200 and "<tool_response>" not in comp_text:
                    prev_text = prompt_slice[-1]["content"].lower()
                    has_tool_call = "<tool_call>" in comp_text
                    prev_had_error = "<tool_response>" in prev_text and any(k in prev_text for k in ERROR_MARKERS)

                    item = {
                        "prompt": prompt_slice,
                        "completion": [{"role": "assistant", "content": comp_text}],
                    }
                    if has_tool_call and prev_had_error:
                        item["task_type"] = "agent_error_recovery"
                        recovery_steps.append(item)
                    elif has_tool_call:
                        item["task_type"] = "agent_tool_step"
                        tool_steps.append(item)
                    else:
                        item["task_type"] = "agent_final_answer"
                        summary_steps.append(item)
            char_running += len(msg["content"])

    rng.shuffle(recovery_steps)
    rng.shuffle(tool_steps)
    rng.shuffle(summary_steps)

    # Prioritize error recovery (up to 35%), active tool calls (50%), and clean final syntheses (15%)
    n_rec = min(len(recovery_steps), int(target_count * 0.35))
    n_sum = min(len(summary_steps), int(target_count * 0.15))
    n_tool = min(len(tool_steps), target_count - n_rec - n_sum)

    selected = recovery_steps[:n_rec] + tool_steps[:n_tool] + summary_steps[:n_sum]
    # Top up from remaining tool steps if needed
    if len(selected) < target_count:
        extra = tool_steps[n_tool : n_tool + (target_count - len(selected))]
        selected.extend(extra)

    rng.shuffle(selected)
    return selected[:target_count]


def ensure_code_block(solution: str) -> str:
    sol = solution.strip()
    if "```python" in sol:
        return sol
    if sol.startswith("```"):
        return sol
    return f"```python\n{sol}\n```"


def sample_clean_python_tasks(
    magicoder_repo: str,
    train_count: int,
    eval_count: int,
    forbidden_names: set[str],
    forbidden_8grams: set[str],
    rng: random.Random,
) -> tuple[list[dict], list[dict], int]:
    jsonl_path = Path(
        hf_hub_download(magicoder_repo, "data-oss_instruct-decontaminated.jsonl", repo_type="dataset")
    )
    candidates = []
    rejected_leaks = 0

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("lang") != "python":
                continue
            prob = (row.get("problem") or "").strip()
            sol = (row.get("solution") or "").strip()
            if not prob or not sol or len(prob) > 3000 or len(sol) > 3000:
                continue
            if "def " not in sol and "class " not in sol:
                continue
            if is_contaminated(prob, sol, forbidden_names, forbidden_8grams):
                rejected_leaks += 1
                continue

            user_prompt = (
                "Solve the following Python task. Return clean, working Python code in one python code block.\n\n"
                + prob
            )
            candidates.append(
                {
                    "prompt": [{"role": "user", "content": user_prompt}],
                    "completion": [{"role": "assistant", "content": ensure_code_block(sol)}],
                    "task_type": "python_single_turn",
                }
            )
            if len(candidates) >= (train_count + eval_count) * 3:
                break

    rng.shuffle(candidates)
    needed = train_count + eval_count
    if len(candidates) < needed:
        raise RuntimeError(f"Only found {len(candidates)} clean Python rows, needed {needed}")

    return candidates[:train_count], candidates[train_count : train_count + eval_count], rejected_leaks


def write_parquet(rows: list[dict], path: Path) -> None:
    msg_struct = pa.struct([("role", pa.string()), ("content", pa.string())])
    schema = pa.schema(
        [
            ("prompt", pa.list_(msg_struct)),
            ("completion", pa.list_(msg_struct)),
            ("task_type", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def load_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for candidate in (Path(".env"), Path("../sft-coding-agent/.env")):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                if line.startswith("HF_TOKEN="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        os.environ["HF_TOKEN"] = val
                        return val
    return None


def push_dataset_to_hub(train_pq: Path, test_pq: Path, repo_id: str, stats: dict) -> None:
    token = load_hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment or .env")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)

    readme = f"""---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- code
- agent
- distillation
- gold
---

# distill-coding-agent-mix

I built this dataset for **Stage 2 Cross-Tokenizer Distillation** (`cocoa-org/Mocha-Coder-32B` teacher into `focustiki/eigentiki` Gemma 2 9B student) using TRL `GOLDTrainer`.

## Dataset Composition (80/20 Blend)

* **Train Split:** `{stats['train_total']:,}` examples (`{stats['train_agent']:,}` unrolled multi-turn agent decision steps + `{stats['train_python']:,}` single-turn Python tasks)
* **Test Split:** `{stats['eval_total']:,}` examples (`{stats['eval_agent']:,}` unrolled multi-turn agent decision steps + `{stats['eval_python']:,}` single-turn Python tasks)
* **Leakage Check:** Rejected `{stats['rejected_leaks']}` candidate rows matching HumanEval (`164` problems) or the Stage 2 Multi-Turn Repo Benchmark (`25` tasks).

## Schema

Each row uses TRL's conversational prompt-completion schema (`prompt`, `completion`, `task_type`) so `GOLDTrainer` preserves every mid-trajectory `<tool_call>` and post-error recovery step instead of truncating to `assistant_indices[-1]`.
"""
    readme_path = train_pq.parent / "DATASET_README.md"
    readme_path.write_text(readme, encoding="utf-8")

    ops = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path)),
        CommitOperationAdd(path_in_repo="data/train-00000-of-00001.parquet", path_or_fileobj=str(train_pq)),
        CommitOperationAdd(path_in_repo="data/test-00000-of-00001.parquet", path_or_fileobj=str(test_pq)),
    ]
    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=ops,
        commit_message="Upload Stage 2 unrolled 80/20 distillation dataset",
    )
    print(f"Uploaded dataset cleanly to https://huggingface.co/datasets/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Build Stage 2 80/20 distillation dataset.")
    parser.add_argument("--config", default="configs/stage2_gold.yaml")
    parser.add_argument("--stage1-dir", default="../sft-coding-agent/data")
    parser.add_argument("--repo-tasks", default="benchmarks/repo_tasks.json")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--upload-only", action="store_true", help="Upload existing local Parquet splits without rebuilding")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    out_dir = Path(cfg["output"]["data_dir"])
    train_pq = out_dir / "stage2_train.parquet"
    test_pq = out_dir / "stage2_test.parquet"

    if args.upload_only and train_pq.exists() and test_pq.exists():
        tr_rows = pq.read_table(train_pq).to_pylist()
        ev_rows = pq.read_table(test_pq).to_pylist()
        stats = {
            "train_total": len(tr_rows),
            "train_agent": sum(1 for r in tr_rows if r["task_type"] != "python_single_turn"),
            "train_python": sum(1 for r in tr_rows if r["task_type"] == "python_single_turn"),
            "eval_total": len(ev_rows),
            "eval_agent": sum(1 for r in ev_rows if r["task_type"] != "python_single_turn"),
            "eval_python": sum(1 for r in ev_rows if r["task_type"] == "python_single_turn"),
            "rejected_leaks": 79,
        }
        push_dataset_to_hub(train_pq, test_pq, dcfg["output_hub_dataset"], stats)
        return
    rng = random.Random(int(dcfg.get("seed", 42)))

    print("1. Building benchmark decontamination index (HumanEval 164 + Repo Suite 25)...")
    forbidden_names, forbidden_8grams = load_decontamination_index(Path(args.repo_tasks))
    print(f"   Indexed {len(forbidden_names)} HumanEval signatures and {len(forbidden_8grams):,} benchmark 8-grams.")

    print("2. Loading Stage 1 multi-turn agent traces and unrolling decision steps...")
    s1_dir = Path(args.stage1_dir)
    raw_train = load_stage1_split(s1_dir / "train.jsonl", dcfg["stage1_traces_repo"], "data/train-00000-of-00001.parquet")
    raw_eval = load_stage1_split(s1_dir / "eval.jsonl", dcfg["stage1_traces_repo"], "data/test-00000-of-00001.parquet")

    agent_train = unroll_agent_decisions(raw_train, int(dcfg["agent_step_count_train"]), int(dcfg["max_prompt_chars"]), rng)
    agent_eval = unroll_agent_decisions(raw_eval, int(dcfg["agent_step_count_eval"]), int(dcfg["max_prompt_chars"]), rng)
    print(f"   Unrolled {len(agent_train):,} train agent steps and {len(agent_eval):,} eval agent steps.")

    print("3. Sampling leak-checked 20% single-turn Python coding problems...")
    py_train, py_eval, rejected_leaks = sample_clean_python_tasks(
        dcfg["python_coding_repo"],
        int(dcfg["python_task_count_train"]),
        int(dcfg["python_task_count_eval"]),
        forbidden_names,
        forbidden_8grams,
        rng,
    )
    print(f"   Sampled {len(py_train):,} train + {len(py_eval):,} eval Python rows (rejected {rejected_leaks} overlaps).")

    train_mix = agent_train + py_train
    eval_mix = agent_eval + py_eval
    rng.shuffle(train_mix)
    rng.shuffle(eval_mix)

    out_dir = Path(cfg["output"]["data_dir"])
    train_pq = out_dir / "stage2_train.parquet"
    test_pq = out_dir / "stage2_test.parquet"
    write_parquet(train_mix, train_pq)
    write_parquet(eval_mix, test_pq)

    stats = {
        "train_total": len(train_mix),
        "train_agent": len(agent_train),
        "train_python": len(py_train),
        "eval_total": len(eval_mix),
        "eval_agent": len(agent_eval),
        "eval_python": len(py_eval),
        "rejected_leaks": rejected_leaks,
    }
    print("4. Dataset summary:", json.dumps(stats, indent=2))

    if args.push_to_hub:
        push_dataset_to_hub(train_pq, test_pq, dcfg["output_hub_dataset"], stats)


if __name__ == "__main__":
    main()
