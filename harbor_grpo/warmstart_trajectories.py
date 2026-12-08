#!/usr/bin/env python3
"""Verified Train-Split-Only Multi-Turn Trajectory Warmstart Builder for Stage 4.5 AsyncGRPO.

Addresses the `UltraTerminal` `0/8` cold-start RL cliff empirically observed in Round 1:
- Pure cold-start `AsyncGRPO` unlocked `bmesh_geometry` (`0/6 -> 6/6` on `BlenderBench-30` once Step 29 hit `1/8`),
  lifting `BlenderBench-30` from `8/30` (`26.7%`) to `13/30` (`43.3%`), while unseen Blender 4.2 APIs (`ShaderNodeValToRGB`,
  headless `CYCLES` camera setup) stayed at `0/8` across every probe.
- This module executes real `bash(pytest -q)`, `read(...)`, and `write`/`edit` tool calls inside temporary sandboxes
  on **training-split tasks only** (`practice_repo_tasks.json` and `blender_train_tasks.json`), verifies `100%` test
  passage via `run_authoritative_pytest`, and enforces strict zero-leakage decontamination against `repo_tasks.json`
  and `blender_bench_30.json`.
- Also includes textbook standalone Python algorithm completions so single-turn synthesis (`HumanEval`) experiences
  zero format drift during multi-turn tool RL.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
from typing import Any

from scripts.run_repo_benchmark import (
    PI_SYSTEM_PROMPT,
    execute_tool,
    list_workdir_files,
    materialize_repo,
    run_authoritative_pytest,
)

TEXTBOOK_PYTHON_RETENTION_PAIRS: list[tuple[str, str]] = [
    (
        "def binary_search_left(arr: list[int], target: int) -> int:\n"
        '    """Return the leftmost index where target appears in sorted arr, or -1 if absent."""\n',
        "def binary_search_left(arr: list[int], target: int) -> int:\n"
        '    """Return the leftmost index where target appears in sorted arr, or -1 if absent."""\n'
        "    lo, hi = 0, len(arr) - 1\n"
        "    ans = -1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] >= target:\n"
        "            if arr[mid] == target:\n"
        "                ans = mid\n"
        "            hi = mid - 1\n"
        "        else:\n"
        "            lo = mid + 1\n"
        "    return ans\n",
    ),
    (
        "def merge_intervals_sorted(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        '    """Merge overlapping closed integer intervals."""\n',
        "def merge_intervals_sorted(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        '    """Merge overlapping closed integer intervals."""\n'
        "    if not intervals:\n"
        "        return []\n"
        "    ordered = sorted(intervals)\n"
        "    merged = [ordered[0]]\n"
        "    for start, end in ordered[1:]:\n"
        "        prev_s, prev_e = merged[-1]\n"
        "        if start <= prev_e:\n"
        "            merged[-1] = (prev_s, max(prev_e, end))\n"
        "        else:\n"
        "            merged.append((start, end))\n"
        "    return merged\n",
    ),
    (
        "def topological_order_dag(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n"
        '    """Return a valid topological ordering of 0..num_nodes-1, or [] if a cycle exists."""\n',
        "def topological_order_dag(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n"
        '    """Return a valid topological ordering of 0..num_nodes-1, or [] if a cycle exists."""\n'
        "    from collections import deque\n"
        "    adj = [[] for _ in range(num_nodes)]\n"
        "    indeg = [0] * num_nodes\n"
        "    for u, v in edges:\n"
        "        adj[u].append(v)\n"
        "        indeg[v] += 1\n"
        "    q = deque(i for i in range(num_nodes) if indeg[i] == 0)\n"
        "    order = []\n"
        "    while q:\n"
        "        u = q.popleft()\n"
        "        order.append(u)\n"
        "        for nxt in adj[u]:\n"
        "            indeg[nxt] -= 1\n"
        "            if indeg[nxt] == 0:\n"
        "                q.append(nxt)\n"
        "    return order if len(order) == num_nodes else []\n",
    ),
    (
        "def edit_distance_dp(a: str, b: str) -> int:\n"
        '    """Compute the Levenshtein edit distance between strings a and b."""\n',
        "def edit_distance_dp(a: str, b: str) -> int:\n"
        '    """Compute the Levenshtein edit distance between strings a and b."""\n'
        "    prev = list(range(len(b) + 1))\n"
        "    for i, ca in enumerate(a, 1):\n"
        "        cur = [i] + [0] * len(b)\n"
        "        for j, cb in enumerate(b, 1):\n"
        "            cost = 0 if ca == cb else 1\n"
        "            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)\n"
        "        prev = cur\n"
        "    return prev[-1]\n",
    ),
]


def build_textbook_retention_conversations(repeat: int = 3) -> list[list[dict[str, str]]]:
    """Create standalone single-turn Python completion conversations to anchor single-turn coding fluency."""
    convs: list[list[dict[str, str]]] = []
    for _ in range(repeat):
        for sig, body in TEXTBOOK_PYTHON_RETENTION_PAIRS:
            convs.append(
                [
                    {
                        "role": "user",
                        "content": "Complete this Python function. Return the full function in one python code block.\n\n"
                        + sig,
                    },
                    {"role": "assistant", "content": f"```python\n{body}```"},
                ]
            )
    return convs


def synthesize_verified_train_trajectory(task: dict[str, Any]) -> list[dict[str, str]]:
    """Execute a genuine multi-turn sandbox repair on a training task and return its verified conversation."""
    is_blender = task.get("domain") == "blender_bpy"
    cmd_to = 25 if is_blender else 10
    auth_to = 30 if is_blender else 15

    with tempfile.TemporaryDirectory(prefix=f"warm_{task['task_id']}_") as tmp:
        wd = Path(tmp)
        materialize_repo(task, wd)
        repo_files = list_workdir_files(wd)
        files_listing = "\n".join(f"- {p}" for p in repo_files)

        messages: list[dict[str, str]] = [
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

        # Turn 1: Run pytest and read source + test files (never editing tests/)
        read_targets = [p for p in repo_files if not p.endswith("__init__.py")][:3]
        t1_calls = [{"name": "bash", "arguments": {"command": "pytest -q"}}] + [
            {"name": "read", "arguments": {"path": p}} for p in read_targets
        ]
        t1_reply = (
            "<think>I will run pytest to see the exact failure and read the implementation and test files listed in the working directory. "
            "Files under tests/ are read only, so I will inspect them and patch only the source files.</think>\n"
            f"<tool_call>\n{json.dumps(t1_calls)}\n</tool_call>"
        )
        t1_outs = [execute_tool(c, wd, cmd_timeout=cmd_to)[0] for c in t1_calls]
        messages.append({"role": "assistant", "content": t1_reply})
        messages.append({"role": "tool", "content": "\n---\n".join(t1_outs)})

        # Turn 2: Apply clean surgical edit (or write when replacing multi-block scene builders) on gold_patch targets
        t2_calls = []
        for rel_path, new_src in task["gold_patch"].items():
            old_src = task["files"].get(rel_path, "")
            use_compact_write = is_blender and len(new_src) > 850
            if old_src and len(old_src) < 1400 and old_src != new_src and not use_compact_write:
                t2_calls.append(
                    {"name": "edit", "arguments": {"path": rel_path, "oldText": old_src, "newText": new_src}}
                )
            else:
                t2_calls.append({"name": "write", "arguments": {"path": rel_path, "content": new_src}})

        t2_reply = (
            "<think>I found the root cause by comparing the failing test expectations against the source implementation. "
            "I will update the source implementation cleanly while leaving tests/ untouched.</think>\n"
            f"<tool_call>\n{json.dumps(t2_calls)}\n</tool_call>"
        )
        t2_outs = []
        for c in t2_calls:
            out_txt, had_err = execute_tool(c, wd, cmd_timeout=cmd_to)
            if had_err:
                raise RuntimeError(f"Warmstart patch execution failed on {task['task_id']}: {out_txt}")
            t2_outs.append(out_txt)
        messages.append({"role": "assistant", "content": t2_reply})
        messages.append({"role": "tool", "content": "\n---\n".join(t2_outs)})

        # Turn 3: Verify via pytest
        t3_calls = [{"name": "bash", "arguments": {"command": "pytest -q"}}]
        t3_reply = (
            "<think>Now I will run pytest to verify that all tests pass with no syntax or edge case errors.</think>\n"
            f"<tool_call>\n{json.dumps(t3_calls)}\n</tool_call>"
        )
        t3_out, t3_err = execute_tool(t3_calls[0], wd, cmd_timeout=cmd_to)
        if t3_err:
            raise RuntimeError(f"Warmstart pytest failed on {task['task_id']}: {t3_out}")
        passed, auth_out = run_authoritative_pytest(task, wd, timeout=auth_to)
        if not passed:
            raise RuntimeError(f"Authoritative verification failed on {task['task_id']}: {auth_out}")
        messages.append({"role": "assistant", "content": t3_reply})
        messages.append({"role": "tool", "content": t3_out})

        # Turn 4: Concise final confirmation
        t4_reply = (
            "<think>The pytest suite passed completely after updating the source code.</think>\n"
            "I fixed the implementation bug in the source files and verified that the full pytest suite passes."
        )
        messages.append({"role": "assistant", "content": t4_reply})
        return messages


def assert_warmstart_zero_leakage(
    conversations: list[list[dict[str, str]]],
    eval_repo_tasks: list[dict[str, Any]],
    eval_blender_tasks: list[dict[str, Any]],
) -> None:
    """Raise AssertionError if any held-out benchmark task ID enters warmstart training conversations."""
    forbidden_ids = {t["task_id"] for t in eval_repo_tasks} | {t["task_id"] for t in eval_blender_tasks}
    joined = "\n".join(m.get("content", "") for conv in conversations for m in conv)
    for fid in forbidden_ids:
        if fid in joined:
            raise AssertionError(f"Held-out task ID {fid} leaked into warmstart conversations!")
    if "bbench_" in joined:
        raise AssertionError("Held-out BlenderBench identifier prefix bbench_ leaked into warmstart conversations!")


def select_stratified_tasks(tasks: list[dict[str, Any]], per_group: int = 4) -> list[dict[str, Any]]:
    """Select an evenly stratified subset across task families or task prefix buckets."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        key = t.get("family") or "_".join(t["task_id"].split("_")[:2])
        buckets.setdefault(key, []).append(t)
    picked: list[dict[str, Any]] = []
    for round_i in range(per_group):
        for key in sorted(buckets.keys()):
            if round_i < len(buckets[key]):
                picked.append(buckets[key][round_i])
    return picked


def build_stage5_curriculum_plan(
    blender_train_tasks: list[dict[str, Any]],
    swe_train_tasks: list[dict[str, Any]],
    seed: int = 3407,
) -> tuple[list[dict[str, Any]], list[tuple[str, list[dict[str, Any]]]]]:
    """Build (1) targeted train-only warmstart task list and (2) dedicated per-family AsyncGRPO curriculum blocks."""
    rng = random.Random(seed)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in blender_train_tasks:
        by_fam.setdefault(t["family"], []).append(t)
    for fam_tasks in by_fam.values():
        rng.shuffle(fam_tasks)

    swe_shuffled = list(swe_train_tasks)
    rng.shuffle(swe_shuffled)

    warm_tasks: list[dict[str, Any]] = (
        by_fam["shader_nodes"][:10]
        + by_fam["camera_render"][:10]
        + by_fam["hierarchy_constraints"][:8]
        + by_fam["bmesh_geometry"][:6]
        + by_fam["asset_export"][:6]
        + swe_shuffled[:12]
    )

    shader_q = by_fam["shader_nodes"][10:] + by_fam["shader_nodes"][:10]
    camera_q = by_fam["camera_render"][10:] + by_fam["camera_render"][:10]
    hier_q = by_fam["hierarchy_constraints"][8:] + by_fam["hierarchy_constraints"][:8]
    consolidation_q: list[dict[str, Any]] = []
    bmesh_q = by_fam["bmesh_geometry"][6:] + by_fam["bmesh_geometry"][:6]
    export_q = by_fam["asset_export"][6:] + by_fam["asset_export"][:6]
    swe_q = swe_shuffled[12:] + swe_shuffled[:12]
    for i in range(15):
        consolidation_q.extend(
            [
                bmesh_q[i % len(bmesh_q)],
                swe_q[(2 * i) % len(swe_q)],
                export_q[i % len(export_q)],
                shader_q[i % len(shader_q)],
                camera_q[i % len(camera_q)],
                swe_q[(2 * i + 1) % len(swe_q)],
            ]
        )

    curriculum_schedule: list[tuple[str, list[dict[str, Any]]]] = (
        [("shader_nodes", shader_q)] * 7
        + [("camera_render", camera_q)] * 7
        + [("hierarchy_constraints", hier_q)] * 5
        + [("consolidation_5fam_swe", consolidation_q)] * 5
    )
    return warm_tasks, curriculum_schedule
