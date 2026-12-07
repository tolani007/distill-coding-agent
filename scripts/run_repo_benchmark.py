#!/usr/bin/env python3
"""Sandboxed Multi-Turn Python Repository Bug-Fix Benchmark Runner.

Evaluates coding agents across 25 multi-file Python repositories with failing pytest suites.
Supports:
- `--verify-suite`: CPU self-test confirming 0/25 pass initially and 25/25 pass with gold_patch.
- Multi-turn agent loop (`run_agent_on_suite`) imported by notebooks/eval_stage2.ipynb.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

PI_SYSTEM_PROMPT = """You are eigentiki, an expert coding agent. You solve software tasks by reading files, running commands, editing code, and writing files.

Available tools:
- bash: Execute shell commands. Arguments: {"command": "<shell command>"}
- read: Read file contents. Arguments: {"path": "<file path>"}
- write: Create or overwrite a file. Arguments: {"path": "<file path>", "content": "<file content>"}
- edit: Replace exact text in a file. Arguments: {"path": "<file path>", "oldText": "<exact text>", "newText": "<replacement>"}

Before acting, reason step by step inside <think>...</think> tags. To call one or more tools, output a JSON list inside <tool_call>...</tool_call> tags. Wait for each <tool_response> before continuing."""


def safe_resolve(root: Path, rel_path: str) -> Path:
    # Models trained on agent traces often write paths like /workspace/src/app.py; treat /workspace/ as the repo root
    rel_path = str(rel_path).strip()
    for prefix in ("/workspace/", "./"):
        if rel_path.startswith(prefix):
            rel_path = rel_path[len(prefix):]
    candidate = (root / rel_path).resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"Path escapes workspace sandbox: {rel_path}")
    return candidate


def materialize_repo(task: dict, workdir: Path) -> None:
    for rel, content in task["files"].items():
        target = safe_resolve(workdir, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    for rel, content in task["test_files"].items():
        target = safe_resolve(workdir, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


_SHIM_DIR: Path | None = None


def ensure_python_shims() -> str:
    """Ensure bash tool calls invoking python, python3, or pytest always use sys.executable."""
    global _SHIM_DIR
    if _SHIM_DIR is not None and _SHIM_DIR.exists():
        return str(_SHIM_DIR)
    shim_dir = Path(tempfile.gettempdir()) / f"_stage2_py_shims_{os.getpid()}"
    shim_dir.mkdir(parents=True, exist_ok=True)
    for name in ("python", "python3"):
        p = shim_dir / name
        if not p.exists():
            p.write_text(f'#!/bin/sh\nexec "{sys.executable}" -B "$@"\n', encoding="utf-8")
            p.chmod(0o755)
    pt = shim_dir / "pytest"
    if not pt.exists():
        pt.write_text(f'#!/bin/sh\nexec "{sys.executable}" -B -m pytest -p no:cacheprovider "$@"\n', encoding="utf-8")
        pt.chmod(0o755)
    _SHIM_DIR = shim_dir
    return str(shim_dir)


def run_authoritative_pytest(task: dict, workdir: Path, timeout: int = 15) -> tuple[bool, str]:
    """Restore authoritative test files first (preventing test tampering), then run pytest."""
    for rel, content in task["test_files"].items():
        target = safe_resolve(workdir, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    env = {
        **os.environ,
        "PYTHONPATH": str(workdir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out[-2000:]
    except subprocess.TimeoutExpired:
        return False, f"Error: pytest timed out after {timeout} seconds."


def parse_tool_calls(reply: str) -> tuple[bool, list[dict]]:
    """Extract tool calls from <tool_call>...</tool_call> tags (or fenced json). Returns (valid_json, calls)."""
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", reply, flags=re.DOTALL)
    if not blocks:
        if "<tool_call>" in reply:
            # Truncated before closing </tool_call>
            return False, []
        return True, []

    calls: list[dict] = []
    for raw in blocks:
        try:
            parsed = json.loads(raw, strict=False)
        except json.JSONDecodeError:
            return False, []
        if isinstance(parsed, dict):
            calls.append(parsed)
        elif isinstance(parsed, list):
            for item in parsed:
                if not isinstance(item, dict):
                    return False, []
                calls.append(item)
        else:
            return False, []
    return True, calls


TOOL_ALIASES = {
    "run_command": "bash",
    "shell": "bash",
    "view_file": "read",
    "read_file": "read",
    "write_to_file": "write",
    "write_file": "write",
    "replace_file_content": "edit",
    "edit_file": "edit",
}

ARG_ALIASES = {
    "cmd": "command",
    "CommandLine": "command",
    "file_path": "path",
    "filepath": "path",
    "file": "path",
    "filename": "path",
    "AbsolutePath": "path",
    "TargetFile": "path",
    "CodeContent": "content",
    "old_text": "oldText",
    "old_str": "oldText",
    "search": "oldText",
    "TargetContent": "oldText",
    "new_text": "newText",
    "new_str": "newText",
    "replace": "newText",
    "ReplacementContent": "newText",
}


def unwrap_tool_call(call: dict) -> tuple[str, dict | None, str | None]:
    """Accept both tool-call formats and return (name, arguments, error).

    Flat format:   {"name": "bash", "arguments": {"command": "ls"}}
    Nested format: {"id": "call_...", "type": "function",
                    "function": {"name": "bash", "arguments": "{\\"command\\": \\"ls\\"}"}}
    eigentiki learned the nested (OpenAI) format from its Stage 1 traces; base Gemma usually writes flat.
    """
    if isinstance(call.get("function"), dict):
        call = call["function"]
    raw_name = str(call.get("name", "") or "")
    name = TOOL_ALIASES.get(raw_name, raw_name)
    args = call.get("arguments", call.get("parameters"))
    if args is None:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args, strict=False) if args.strip() else {}
        except json.JSONDecodeError:
            return name, None, "Error: tool arguments string is not valid JSON."
    if not isinstance(args, dict):
        return name, None, "Error: tool arguments must be a JSON object."
    return name, {ARG_ALIASES.get(k, k): v for k, v in args.items()}, None


def _line_indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _dedent_lines(lines: list[str]) -> tuple[list[str], int]:
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return lines, 0
    min_ind = min(_line_indent(ln) for ln in non_empty)
    return [ln[min_ind:] if ln.strip() else "" for ln in lines], min_ind


def apply_smart_edit(file_text: str, old_text: str, new_text: str) -> tuple[str | None, str | None]:
    """Apply oldText -> newText with indentation-aware fallback (matching Aider/SWE-agent behavior).

    Handles three common LLM formatting habits safely:
    1. Exact substring match (preventing double-indentation when line 1 of oldText omitted leading spaces).
    2. Dedented multi-line block match (re-indenting newText to match the file's block indentation).
    3. Trailing whitespace differences on matched lines.
    """
    if not old_text:
        return None, "oldText is empty"

    if old_text in file_text:
        idx = file_text.index(old_text)
        line_start = file_text.rfind("\n", 0, idx) + 1
        leading_prefix = file_text[line_start:idx]
        adj_new = new_text
        # Guard against double-indentation when LLM omitted leading spaces on line 1 of oldText only
        if leading_prefix and leading_prefix.strip() == "" and not old_text.startswith(" ") and new_text.startswith(leading_prefix):
            adj_new = new_text[len(leading_prefix) :]
        return file_text[:idx] + adj_new + file_text[idx + len(old_text) :], None

    file_lines = file_text.splitlines()
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    if not old_lines:
        return None, "oldText has no lines"

    ded_old, _ = _dedent_lines(old_lines)
    ded_old_rstripped = [ln.rstrip() for ln in ded_old]
    ded_new, _ = _dedent_lines(new_lines)

    matches: list[tuple[int, int]] = []
    n_old = len(old_lines)
    for i in range(len(file_lines) - n_old + 1):
        window = file_lines[i : i + n_old]
        ded_win, win_min_indent = _dedent_lines(window)
        if [ln.rstrip() for ln in ded_win] == ded_old_rstripped:
            matches.append((i, win_min_indent))

    if len(matches) == 1:
        start_idx, base_indent = matches[0]
        pad = " " * base_indent
        reindented_new = [(pad + ln) if ln.strip() else "" for ln in ded_new]
        updated_lines = file_lines[:start_idx] + reindented_new + file_lines[start_idx + n_old :]
        trailing_nl = "\n" if file_text.endswith("\n") else ""
        return "\n".join(updated_lines) + trailing_nl, None

    return None, "oldText not found"


def execute_tool(call: dict, workdir: Path, cmd_timeout: int = 10) -> tuple[str, bool]:
    """Execute one sandboxed tool call. Returns (output_text, had_error)."""
    name, args, err = unwrap_tool_call(call)
    if err:
        return err, True

    try:
        if name == "read":
            target = safe_resolve(workdir, str(args.get("path", "")))
            if not target.is_file():
                return f"Error: file not found: {args.get('path')}", True
            return target.read_text(encoding="utf-8")[:4000], False

        if name == "write":
            target = safe_resolve(workdir, str(args.get("path", "")))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(args.get("content", "")), encoding="utf-8")
            return f"Wrote {args.get('path')} successfully.", False

        if name == "edit":
            target = safe_resolve(workdir, str(args.get("path", "")))
            if not target.is_file():
                return f"Error: file not found: {args.get('path')}", True
            text = target.read_text(encoding="utf-8")
            # Accept both {"oldText", "newText"} and the Stage 1 trace style {"edits": [{"oldText", "newText"}, ...]}
            if isinstance(args.get("edits"), list):
                edit_list = args["edits"]
            else:
                edit_list = [{"oldText": args.get("oldText", ""), "newText": args.get("newText", "")}]
            for e in edit_list:
                if not isinstance(e, dict):
                    return "Error: each entry in edits must be an object with oldText and newText.", True
                old_text = str(e.get("oldText", e.get("old_str", "")) or "")
                new_text = str(e.get("newText", e.get("new_str", "")) or "")
                updated, edit_err = apply_smart_edit(text, old_text, new_text)
                if updated is None:
                    return f"Error: {edit_err} in {args.get('path')}. Read the file first to get exact lines.", True
                text = updated
            target.write_text(text, encoding="utf-8")
            return f"Edited {args.get('path')} successfully.", False

        if name == "bash":
            cmd = str(args.get("command", ""))
            shim_path = ensure_python_shims()
            env = {
                **os.environ,
                "PYTHONPATH": str(workdir),
                "PATH": f"{shim_path}:{os.environ.get('PATH', '')}",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=cmd_timeout,
            )
            combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
            if not combined:
                combined = f"(exit code {proc.returncode})"
            return combined[:3500], proc.returncode != 0

        return f"Error: unknown tool '{name}'. Use bash, read, write, or edit.", True
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {cmd_timeout}s.", True
    except Exception as exc:
        return f"Error: {exc}", True


def compact_messages_for_window(messages: list[dict], max_chars: int = 18000) -> list[dict]:
    """Pin [system, task_prompt] at the top and compact older middle tool outputs before dropping turns."""
    total = sum(len(m.get("content", "")) for m in messages)
    if total <= max_chars or len(messages) <= 4:
        return messages

    head = [dict(messages[0]), dict(messages[1])]
    middle = [dict(m) for m in messages[2:-6]] if len(messages) > 8 else []
    recent = [dict(m) for m in messages[-6:]] if len(messages) > 8 else [dict(m) for m in messages[2:]]

    for m in middle:
        txt = m.get("content", "")
        if m.get("role") in ("tool", "user") and len(txt) > 360:
            m["content"] = txt[:200] + "\n...[compacted earlier output]...\n" + txt[-120:]

    combined = head + middle + recent
    while len(middle) > 0 and sum(len(m.get("content", "")) for m in head + middle + recent) > max_chars:
        middle.pop(0)
    combined = head + middle + recent
    while len(recent) > 2 and sum(len(m.get("content", "")) for m in head + recent) > max_chars:
        recent.pop(0)
    return head + middle + recent


def run_agent_on_suite(
    tasks: list[dict],
    generate_fn: Callable[[list[dict]], str],
    max_turns: int = 15,
    verbose: bool = True,
) -> dict:
    """Run a multi-turn coding agent across all repository tasks and compute aggregate metrics."""
    task_reports = []
    resolved_count = 0
    turns_on_resolved = []
    total_tool_attempts = 0
    valid_tool_attempts = 0
    error_states_seen = 0
    error_recoveries = 0

    for idx, task in enumerate(tasks, 1):
        with tempfile.TemporaryDirectory(prefix=f"repo_{task['task_id']}_") as tmp:
            workdir = Path(tmp)
            materialize_repo(task, workdir)

            messages = [
                {"role": "system", "content": PI_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        task["prompt"]
                        + "\n\nThe repository is in your current working directory. Use relative paths such as src/app.py. "
                        "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off."
                    ),
                },
            ]

            turns_used = 0
            prev_had_error = False
            dirty_since_pytest = False
            ran_pytest_once = False
            sent_verify_reminder = False

            for turn in range(1, max_turns + 1):
                turns_used = turn
                reply = generate_fn(messages)
                messages.append({"role": "assistant", "content": reply})

                has_tag = "<tool_call>" in reply
                valid_json, calls = parse_tool_calls(reply)

                if has_tag:
                    total_tool_attempts += 1
                    if valid_json and calls:
                        valid_tool_attempts += 1

                if prev_had_error:
                    if valid_json and calls:
                        error_recoveries += 1
                    prev_had_error = False

                if not has_tag:
                    if not sent_verify_reminder and turn < max_turns and (dirty_since_pytest or not ran_pytest_once):
                        sent_verify_reminder = True
                        reminder = (
                            "Note: you modified files without running pytest afterward. Run pytest via bash to verify your fix before finishing."
                            if dirty_since_pytest
                            else "Note: run pytest via bash and apply an edit if any test fails before finishing."
                        )
                        if verbose:
                            print(f"    turn {turn}: [VERIFY_REMINDER]")
                        messages.append({"role": "tool", "content": reminder})
                        continue
                    # Model finished and gave final answer
                    break

                if not valid_json or not calls:
                    error_states_seen += 1
                    prev_had_error = True
                    was_cut = "<tool_call>" in reply and "</tool_call>" not in reply
                    err_hint = (
                        "Error: your <tool_call> was cut off before </tool_call>. Keep <think> under 3 short sentences and use edit instead of rewriting whole files."
                        if was_cut
                        else "Error: malformed <tool_call> JSON. Output a valid JSON list of tool objects inside <tool_call>...</tool_call>."
                    )
                    if verbose:
                        print(f"    turn {turn}: [{'TRUNCATED' if was_cut else 'BAD_JSON'}]")
                    messages.append({"role": "tool", "content": err_hint})
                    continue

                outputs = []
                call_summaries = []
                step_error = False
                for call in calls:
                    cname, cargs, _ = unwrap_tool_call(call)
                    arg_preview = (cargs or {}).get("command") or (cargs or {}).get("path") or ""
                    call_summaries.append(f"{cname}({str(arg_preview)[:40]})")
                    out_txt, had_err = execute_tool(call, workdir)
                    outputs.append(out_txt)
                    if had_err:
                        step_error = True
                    else:
                        if cname in ("edit", "write"):
                            dirty_since_pytest = True
                        elif cname == "bash" and "pytest" in str((cargs or {}).get("command", "")):
                            ran_pytest_once = True
                            dirty_since_pytest = False
                    if cname == "bash" and "pytest" in str((cargs or {}).get("command", "")):
                        ran_pytest_once = True

                if verbose:
                    print(f"    turn {turn}: {', '.join(call_summaries)} -> {'ERR' if step_error else 'OK'}")

                if step_error:
                    error_states_seen += 1
                    prev_had_error = True

                messages.append({"role": "tool", "content": "\n---\n".join(outputs)})

            passed, pytest_out = run_authoritative_pytest(task, workdir)
            if passed:
                resolved_count += 1
                turns_on_resolved.append(turns_used)

            task_reports.append(
                {
                    "task_id": task["task_id"],
                    "passed": passed,
                    "turns_used": turns_used,
                    "pytest_summary": pytest_out.splitlines()[-1] if pytest_out else "",
                }
            )
            if verbose:
                status = "PASS" if passed else "FAIL"
                print(f"[{idx:02d}/{len(tasks):02d}] {task['task_id']}: {status} (turns={turns_used}) | Resolved so far: {resolved_count}/{idx}")

    n = len(tasks)
    return {
        "repo_resolve_rate": resolved_count / n if n else 0.0,
        "repo_resolved": resolved_count,
        "repo_total": n,
        "avg_turns_resolved": (sum(turns_on_resolved) / len(turns_on_resolved)) if turns_on_resolved else 0.0,
        "tool_json_valid_rate": (valid_tool_attempts / total_tool_attempts) if total_tool_attempts else 0.0,
        "error_recovery_rate": (error_recoveries / error_states_seen) if error_states_seen else 1.0,
        "tasks": task_reports,
    }


def verify_suite(tasks_path: Path) -> None:
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    print(f"Verifying {len(tasks)} multi-file repository tasks in {tasks_path}...")
    initial_passes = 0
    patched_passes = 0

    for t in tasks:
        with tempfile.TemporaryDirectory(prefix=f"verify_{t['task_id']}_") as tmp:
            workdir = Path(tmp)
            materialize_repo(t, workdir)
            ok_before, out_before = run_authoritative_pytest(t, workdir)
            if ok_before:
                print(f"ERROR: {t['task_id']} passed BEFORE applying fix!")
                initial_passes += 1

            for rel, fixed_content in t["gold_patch"].items():
                target = safe_resolve(workdir, rel)
                target.write_text(fixed_content, encoding="utf-8")

            ok_after, out_after = run_authoritative_pytest(t, workdir)
            if not ok_after:
                print(f"ERROR: {t['task_id']} FAILED after applying gold_patch:\n{out_after}")
            else:
                patched_passes += 1

    print(f"Initial buggy pass count : {initial_passes} / {len(tasks)} (expected 0)")
    print(f"Gold-patched pass count  : {patched_passes} / {len(tasks)} (expected {len(tasks)})")
    if initial_passes != 0 or patched_passes != len(tasks):
        sys.exit(1)
    print(f"SUCCESS: All {len(tasks)} multi-file repository benchmark tasks verified cleanly.")


def main():
    parser = argparse.ArgumentParser(description="Verify or inspect the Stage 2 Multi-Turn Repo Benchmark.")
    parser.add_argument("--tasks", default="benchmarks/repo_tasks.json")
    parser.add_argument("--verify-suite", action="store_true")
    args = parser.parse_args()

    if args.verify_suite:
        verify_suite(Path(args.tasks))
    else:
        tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
        print(f"Loaded {len(tasks)} repository benchmark tasks. Pass --verify-suite to run pytest checks.")


if __name__ == "__main__":
    main()
