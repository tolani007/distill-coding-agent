#!/usr/bin/env python3
"""Sandboxed Multi-Turn Python Repository Bug-Fix Benchmark Runner.

Evaluates coding agents across 25 multi-file Python repositories with failing pytest suites.
Supports:
- `--verify-suite`: CPU self-test confirming 0/25 pass initially and 25/25 pass with gold_patch.
- Multi-turn agent loop (`run_agent_on_suite`) imported by notebooks/eval_stage2.ipynb.
"""

import argparse
import inspect
import json
import os
import posixpath
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterator

PI_SYSTEM_PROMPT = """You are eigentiki, an expert coding agent. You solve software tasks by reading files, running commands, editing code, and writing files.

Available tools:
- bash: Execute shell commands. Arguments: {"command": "<shell command>"}
- read: Read file contents. Arguments: {"path": "<file path>"}
- write: Create or overwrite a file. Arguments: {"path": "<file path>", "content": "<file content>"}
- edit: Replace exact text in a file. Arguments: {"path": "<file path>", "oldText": "<exact text>", "newText": "<replacement>"}

Before acting, reason step by step inside <think>...</think> tags. To call one or more tools, output a JSON list inside <tool_call>...</tool_call> tags. Wait for each <tool_response> before continuing."""


def _strip_workspace_prefixes(raw_path: str) -> str:
    # Models trained on agent traces often write paths like /workspace/src/app.py; treat /workspace/ as the repo root
    cleaned = str(raw_path).strip().replace("\\", "/")
    changed = True
    while changed:
        changed = False
        if cleaned == "/workspace":
            cleaned = ""
            break
        for prefix in ("/workspace/", "./"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
                changed = True
    return cleaned


def safe_resolve(root: Path, rel_path: str) -> Path:
    rel_path = _strip_workspace_prefixes(rel_path)
    candidate = (root / rel_path).resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"Path escapes workspace sandbox: {rel_path}")
    return candidate


def _is_protected_tests_path(workdir: Path, raw_path: str, target: Path) -> bool:
    try:
        rel_resolved = target.relative_to(workdir.resolve())
        if rel_resolved.parts and rel_resolved.parts[0].lower() == "tests":
            return True
    except ValueError:
        pass
    cleaned = _strip_workspace_prefixes(raw_path)
    if cleaned:
        norm = posixpath.normpath(cleaned)
        if norm not in ("", "."):
            parts = [p for p in norm.split("/") if p]
            if parts and parts[0].lower() == "tests":
                return True
    return False


_IGNORED_WORKDIR_DIRS = {"__pycache__", ".pytest_cache", ".git"}


def list_workdir_files(workdir: Path) -> list[str]:
    files: list[str] = []
    for p in workdir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(workdir)
        if _IGNORED_WORKDIR_DIRS.intersection(rel.parts):
            continue
        if p.name.endswith((".pyc", ".pyo")):
            continue
        files.append(rel.as_posix())
    return sorted(files)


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
    """Ensure bash tool calls invoking python, python3, pytest, or blender always use safe headless shims."""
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
    real_blender = "/opt/blender/blender" if Path("/opt/blender/blender").exists() else shutil.which("blender")
    if real_blender and Path(real_blender).resolve() != (shim_dir / "blender").resolve():
        bl = shim_dir / "blender"
        if not bl.exists():
            bl.write_text(
                f'#!/bin/sh\nCUDA_VISIBLE_DEVICES="" exec "{real_blender}" --background -noaudio -t 2 "$@"\n',
                encoding="utf-8",
            )
            bl.chmod(0o755)
        os.environ["BLENDER_BIN"] = str(bl)
    _SHIM_DIR = shim_dir
    return str(shim_dir)


def _run_bounded_process_group(
    cmd_or_args: str | list[str],
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    shell: bool = False,
) -> tuple[int, str]:
    """Run a command in its own process group with file-backed output so timed-out grandchildren never hang pipes."""
    with tempfile.TemporaryFile(mode="w+b") as out_fp:
        proc = subprocess.Popen(
            cmd_or_args,
            shell=shell,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.kill()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            raise
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        out_fp.seek(0)
        raw_bytes = out_fp.read(65536)
        return rc, raw_bytes.decode("utf-8", errors="replace").strip()


def run_authoritative_pytest(task: dict, workdir: Path, timeout: int = 15) -> tuple[bool, str]:
    """Restore authoritative test files first (preventing test tampering), then run pytest."""
    for rel, content in task["test_files"].items():
        target = safe_resolve(workdir, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    shim_path = ensure_python_shims()
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": str(workdir),
        "PATH": f"{shim_path}:{os.environ.get('PATH', '')}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    try:
        rc, out = _run_bounded_process_group(
            [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=workdir,
            env=env,
            timeout=timeout,
            shell=False,
        )
        return rc == 0, out[-2000:]
    except subprocess.TimeoutExpired:
        return False, f"Error: pytest timed out after {timeout} seconds."


_VALID_JSON_SIMPLE_ESCAPES = {'"', "\\", "/", "b", "f", "n", "r", "t"}
_HEX_CHARS = set("0123456789abcdefABCDEF")
_WS_CHARS = set(" \t\n\r")
_NUMBER_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _consume_json_escape(s: str, i: int) -> tuple[str, int]:
    """Consume one backslash escape inside a JSON string, repairing invalid escapes."""
    n = len(s)
    if i + 1 >= n:
        return "\\\\", i + 1
    nxt = s[i + 1]
    if nxt in _VALID_JSON_SIMPLE_ESCAPES:
        return "\\" + nxt, i + 2
    if nxt == "u":
        if i + 5 < n and all(c in _HEX_CHARS for c in s[i + 2 : i + 6]):
            return s[i : i + 6], i + 6
        return "\\\\", i + 1
    return "\\\\", i + 1


def _repair_invalid_backslashes(raw: str) -> str:
    """Pass 1: Escape invalid backslashes inside JSON string literals without touching valid escapes."""
    out: list[str] = []
    in_string = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
            i += 1
        else:
            if ch == '"':
                in_string = False
                out.append(ch)
                i += 1
            elif ch == "\\":
                tok, i = _consume_json_escape(raw, i)
                out.append(tok)
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _skip_ws(s: str, i: int) -> tuple[str, int]:
    start = i
    n = len(s)
    while i < n and s[i] in _WS_CHARS:
        i += 1
    return s[start:i], i


def _parse_json_key_token(s: str, i: int) -> tuple[str, str, int] | None:
    if i >= len(s) or s[i] != '"':
        return None
    buf = ['"']
    pos = i + 1
    n = len(s)
    while pos < n:
        ch = s[pos]
        if ch == '"':
            buf.append('"')
            tok = "".join(buf)
            try:
                key_name = json.loads(tok, strict=False)
            except json.JSONDecodeError:
                return None
            if not isinstance(key_name, str):
                return None
            return tok, key_name, pos + 1
        if ch == "\\":
            esc, pos = _consume_json_escape(s, pos)
            buf.append(esc)
        else:
            buf.append(ch)
            pos += 1
    return None


def _looks_like_known_member(s: str, i: int, allowed_keys: set[str]) -> bool:
    _, j = _skip_ws(s, i)
    key_res = _parse_json_key_token(s, j)
    if key_res is None:
        return False
    _, key_name, k = key_res
    if key_name not in allowed_keys:
        return False
    _, k = _skip_ws(s, k)
    return k < len(s) and s[k] == ":"


def _looks_like_array_next(s: str, i: int) -> bool:
    _, j = _skip_ws(s, i)
    if j >= len(s):
        return False
    ch = s[j]
    if ch in ('"', "{", "[", "]", "-"):
        return True
    if "0" <= ch <= "9":
        return True
    return s.startswith(("true", "false", "null"), j)


def _parse_string_value_repair(
    s: str,
    i: int,
    allowed_follow: str,
    current_key: str | None,
    allowed_keys: set[str],
    depth: int,
    budget: list[int],
) -> Iterator[tuple[str, int, int]]:
    buf = ['"']
    pos = i + 1
    n = len(s)
    skipped_member = 0
    while pos < n and budget[0] > 0:
        ch = s[pos]
        if ch == '"':
            _, after = _skip_ws(s, pos + 1)
            is_cand = False
            cand_kind = ""
            if allowed_follow == "top":
                is_cand = after == n
                cand_kind = "top"
            elif allowed_follow == "array":
                if after < n and s[after] == "]":
                    is_cand = True
                    cand_kind = "close"
                elif after < n and s[after] == "," and _looks_like_array_next(s, after + 1):
                    is_cand = True
                    cand_kind = "member"
            elif allowed_follow == "object":
                if after < n and s[after] == "}":
                    is_cand = True
                    cand_kind = "close"
                elif after < n and s[after] == "," and _looks_like_known_member(s, after + 1, allowed_keys):
                    is_cand = True
                    cand_kind = "member"

            if is_cand:
                cand_tok = "".join(buf) + '"'
                valid_cand = True
                if current_key in ("arguments", "parameters"):
                    try:
                        inner_val = json.loads(cand_tok, strict=False)
                    except json.JSONDecodeError:
                        valid_cand = False
                        inner_val = None
                    if valid_cand and isinstance(inner_val, str) and inner_val.lstrip().startswith("{"):
                        if not inner_val.rstrip().endswith("}"):
                            valid_cand = False
                        elif depth < 2:
                            try:
                                parsed_inner = _loads_json_with_repair(
                                    inner_val, _depth=depth + 1, _key_scope="arg"
                                )
                                if not isinstance(parsed_inner, dict):
                                    valid_cand = False
                            except json.JSONDecodeError:
                                valid_cand = False
                if valid_cand:
                    budget[0] -= 1
                    yield cand_tok, pos + 1, skipped_member
                    if budget[0] <= 0:
                        return
                    if cand_kind == "member":
                        skipped_member += 1

            buf.append('\\"')
            pos += 1
        elif ch == "\\":
            esc, pos = _consume_json_escape(s, pos)
            buf.append(esc)
        else:
            buf.append(ch)
            pos += 1


def _parse_object_members_repair(
    s: str,
    i: int,
    allowed_keys: set[str],
    seen_keys: frozenset[str],
    depth: int,
    budget: list[int],
) -> Iterator[tuple[str, int, int]]:
    if budget[0] <= 0:
        return
    ws1, k = _skip_ws(s, i)
    key_res = _parse_json_key_token(s, k)
    if key_res is None:
        return
    key_tok, key_name, k = key_res
    if key_name in seen_keys:
        return
    ws2, k = _skip_ws(s, k)
    if k >= len(s) or s[k] != ":":
        return
    k += 1
    next_seen = seen_keys | {key_name}
    if key_name in ("arguments", "parameters", "edits"):
        child_keys = ARGUMENT_JSON_KEYS
    elif key_name == "function":
        child_keys = FUNCTION_JSON_KEYS
    else:
        child_keys = KNOWN_JSON_KEYS
    for val_tok, k2, sm1 in _parse_value_repair(
        s, k, "object", key_name, allowed_keys, child_keys, depth, budget
    ):
        ws3, k3 = _skip_ws(s, k2)
        if k3 >= len(s):
            continue
        if s[k3] == "}":
            yield ws1 + key_tok + ws2 + ":" + val_tok + ws3 + "}", k3 + 1, sm1
        elif s[k3] == ",":
            for rest_tok, k4, sm2 in _parse_object_members_repair(
                s, k3 + 1, allowed_keys, next_seen, depth, budget
            ):
                yield ws1 + key_tok + ws2 + ":" + val_tok + ws3 + "," + rest_tok, k4, sm1 + sm2
                if budget[0] <= 0:
                    return


def _parse_object_repair(
    s: str,
    i: int,
    allowed_keys: set[str],
    depth: int,
    budget: list[int],
) -> Iterator[tuple[str, int, int]]:
    ws, j = _skip_ws(s, i + 1)
    if j < len(s) and s[j] == "}":
        yield "{" + ws + "}", j + 1, 0
        return
    for members_tok, end_idx, sm in _parse_object_members_repair(
        s, i + 1, allowed_keys, frozenset(), depth, budget
    ):
        yield "{" + members_tok, end_idx, sm
        if budget[0] <= 0:
            return


def _parse_array_items_repair(
    s: str,
    i: int,
    child_keys: set[str],
    depth: int,
    budget: list[int],
) -> Iterator[tuple[str, int, int]]:
    if budget[0] <= 0:
        return
    for val_tok, k2, sm1 in _parse_value_repair(
        s, i, "array", None, KNOWN_JSON_KEYS, child_keys, depth, budget
    ):
        ws3, k3 = _skip_ws(s, k2)
        if k3 >= len(s):
            continue
        if s[k3] == "]":
            yield val_tok + ws3 + "]", k3 + 1, sm1
        elif s[k3] == ",":
            for rest_tok, k4, sm2 in _parse_array_items_repair(
                s, k3 + 1, child_keys, depth, budget
            ):
                yield val_tok + ws3 + "," + rest_tok, k4, sm1 + sm2
                if budget[0] <= 0:
                    return


def _parse_array_repair(
    s: str,
    i: int,
    child_keys: set[str],
    depth: int,
    budget: list[int],
) -> Iterator[tuple[str, int, int]]:
    ws, j = _skip_ws(s, i + 1)
    if j < len(s) and s[j] == "]":
        yield "[" + ws + "]", j + 1, 0
        return
    for items_tok, end_idx, sm in _parse_array_items_repair(s, i + 1, child_keys, depth, budget):
        yield "[" + items_tok, end_idx, sm
        if budget[0] <= 0:
            return


def _parse_value_repair(
    s: str,
    i: int,
    allowed_follow: str,
    current_key: str | None,
    parent_keys: set[str],
    child_keys: set[str],
    depth: int,
    budget: list[int],
) -> Iterator[tuple[str, int, int]]:
    if budget[0] <= 0:
        return
    ws, j = _skip_ws(s, i)
    if j >= len(s):
        return
    ch = s[j]
    if ch == "{":
        for tok, end_idx, sm in _parse_object_repair(s, j, child_keys, depth, budget):
            yield ws + tok, end_idx, sm
            if budget[0] <= 0:
                return
    elif ch == "[":
        for tok, end_idx, sm in _parse_array_repair(s, j, child_keys, depth, budget):
            yield ws + tok, end_idx, sm
            if budget[0] <= 0:
                return
    elif ch == '"':
        for tok, end_idx, sm in _parse_string_value_repair(
            s, j, allowed_follow, current_key, parent_keys, depth, budget
        ):
            yield ws + tok, end_idx, sm
            if budget[0] <= 0:
                return
    else:
        for lit in ("true", "false", "null"):
            if s.startswith(lit, j):
                yield ws + lit, j + len(lit), 0
                return
        m = _NUMBER_RE.match(s, j)
        if m:
            yield ws + m.group(0), m.end(), 0


def _count_unbalanced_brace_strings(obj: Any) -> int:
    if isinstance(obj, str):
        return 1 if obj.count("{") != obj.count("}") else 0
    if isinstance(obj, list):
        return sum(_count_unbalanced_brace_strings(item) for item in obj)
    if isinstance(obj, dict):
        return sum(_count_unbalanced_brace_strings(v) for v in obj.values())
    return 0


def _count_odd_quote_unbalanced_strings(obj: Any) -> int:
    if isinstance(obj, str):
        return 1 if (obj.count('"') % 2 == 1 and obj.count("{") != obj.count("}")) else 0
    if isinstance(obj, list):
        return sum(_count_odd_quote_unbalanced_strings(item) for item in obj)
    if isinstance(obj, dict):
        return sum(_count_odd_quote_unbalanced_strings(v) for v in obj.values())
    return 0


def _count_dict_keys(obj: Any) -> int:
    if isinstance(obj, list):
        return sum(_count_dict_keys(item) for item in obj)
    if isinstance(obj, dict):
        return len(obj) + sum(_count_dict_keys(v) for v in obj.values())
    return 0


def _loads_json_with_repair(raw: str, _depth: int = 0, _key_scope: str = "all") -> Any:
    """Load JSON with deterministic two-pass repair for invalid backslashes and unescaped inner quotes."""
    try:
        return json.loads(raw, strict=False)
    except json.JSONDecodeError as first_err:
        pass1 = _repair_invalid_backslashes(raw)
        try:
            return json.loads(pass1, strict=False)
        except json.JSONDecodeError:
            pass

        root_keys = ARGUMENT_JSON_KEYS if _key_scope == "arg" else KNOWN_JSON_KEYS
        budget = [256]
        best_obj: Any = None
        best_score: tuple[int, int, int, int] | None = None
        for repaired, end_idx, skipped_member in _parse_value_repair(
            raw, 0, "top", None, root_keys, root_keys, _depth, budget
        ):
            _, end_idx = _skip_ws(raw, end_idx)
            if end_idx == len(raw):
                try:
                    parsed = json.loads(repaired, strict=False)
                except json.JSONDecodeError:
                    continue
                unbalanced = _count_unbalanced_brace_strings(parsed)
                odd_unbal = _count_odd_quote_unbalanced_strings(parsed)
                if odd_unbal == 0 and skipped_member == 0 and unbalanced == 0:
                    return parsed
                score = (
                    odd_unbal,
                    1 if skipped_member > 0 else 0,
                    -_count_dict_keys(parsed),
                    unbalanced,
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best_obj = parsed
        if best_score is not None:
            return best_obj
        raise first_err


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
            parsed = _loads_json_with_repair(raw)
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
    "StartLine": "start_line",
    "EndLine": "end_line",
    "offset": "start_line",
}

ARGUMENT_JSON_KEYS = {
    "edits",
    "path",
    "command",
    "content",
    "oldText",
    "newText",
    "old_str",
    "new_str",
    "start_line",
    "end_line",
    "limit",
} | set(ARG_ALIASES.keys())

FUNCTION_JSON_KEYS = {
    "name",
    "arguments",
    "parameters",
}

KNOWN_JSON_KEYS = {
    "id",
    "type",
    "function",
    "name",
    "arguments",
    "parameters",
} | ARGUMENT_JSON_KEYS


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
            args = _loads_json_with_repair(args, _key_scope="arg") if args.strip() else {}
        except json.JSONDecodeError:
            return name, None, "Error: tool arguments string is not valid JSON."
    if not isinstance(args, dict):
        return name, None, "Error: tool arguments must be a JSON object."
    return name, {ARG_ALIASES.get(k, k): v for k, v in args.items()}, None


def execute_tool(call: dict, workdir: Path, cmd_timeout: int = 10) -> tuple[str, bool]:
    """Execute one sandboxed tool call. Returns (output_text, had_error)."""
    name, args, err = unwrap_tool_call(call)
    if err:
        return err, True

    try:
        if name == "read":
            raw_path = str(args.get("path", ""))
            target = safe_resolve(workdir, raw_path)
            if not target.is_file():
                available = list_workdir_files(workdir)
                if len(available) > 40:
                    avail_str = ", ".join(available[:40]) + f" ... ({len(available)} files total; use bash find/grep)"
                else:
                    avail_str = ", ".join(available) if available else "(none)"
                return f"Error: file not found: {args.get('path')}. Available files: {avail_str}", True
            full_txt = target.read_text(encoding="utf-8", errors="replace")
            s_line = args.get("start_line")
            e_line = args.get("end_line")
            lim = args.get("limit")
            if s_line is not None or e_line is not None or lim is not None:
                lines = full_txt.splitlines()
                start_idx = max(0, int(s_line) - 1) if s_line is not None else 0
                if e_line is not None:
                    end_idx = min(len(lines), int(e_line))
                elif lim is not None:
                    end_idx = min(len(lines), start_idx + int(lim))
                else:
                    end_idx = min(len(lines), start_idx + 140)
                numbered = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(start_idx + 1, end_idx + 1))
                return numbered[:6000], False
            if len(full_txt) <= 4000:
                return full_txt, False
            total_lines = full_txt.count("\n") + 1
            shown_lines = full_txt[:4000].count("\n") + 1
            return (
                full_txt[:4000]
                + f"\n...[truncated at 4000/{len(full_txt)} chars (~line {shown_lines}/{total_lines}); use start_line/end_line or bash grep/sed]...",
                False,
            )

        if name == "write":
            raw_path = str(args.get("path", ""))
            target = safe_resolve(workdir, raw_path)
            if _is_protected_tests_path(workdir, raw_path, target):
                return "Error: files under tests/ are read only. Fix the source code instead.", True
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(args.get("content", "")), encoding="utf-8")
            return f"Wrote {args.get('path')} successfully.", False

        if name == "edit":
            raw_path = str(args.get("path", ""))
            target = safe_resolve(workdir, raw_path)
            if _is_protected_tests_path(workdir, raw_path, target):
                return "Error: files under tests/ are read only. Fix the source code instead.", True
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
                old_text = e.get("oldText", e.get("old_str", ""))
                new_text = e.get("newText", e.get("new_str", ""))
                if not old_text or old_text not in text:
                    return f"Error: oldText not found in {args.get('path')}. Read the file first to get exact lines.", True
                text = text.replace(old_text, new_text, 1)
            target.write_text(text, encoding="utf-8")
            return f"Edited {args.get('path')} successfully.", False

        if name == "bash":
            cmd = str(args.get("command", ""))
            shim_path = ensure_python_shims()
            py_path = f"{workdir}:{workdir / 'src'}" if (workdir / "src").is_dir() else str(workdir)
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": py_path,
                "PATH": f"{shim_path}:{os.environ.get('PATH', '')}",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            rc, combined = _run_bounded_process_group(
                cmd,
                cwd=workdir,
                env=env,
                timeout=cmd_timeout,
                shell=True,
            )
            if not combined:
                combined = f"(exit code {rc})"
            return combined[:3500], rc != 0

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
    generate_fn: Callable[..., str],
    max_turns: int = 15,
    verbose: bool = True,
) -> dict:
    """Run a multi-turn coding agent across all repository tasks and compute aggregate metrics."""
    _accepts_temp = False
    try:
        _params = inspect.signature(generate_fn).parameters
        _accepts_temp = "temperature" in _params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in _params.values()
        )
    except (ValueError, TypeError):
        _accepts_temp = False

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
            repo_files = list_workdir_files(workdir)
            files_listing = "\n".join(f"- {p}" for p in repo_files) if repo_files else "(none)"

            messages = [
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

            turns_used = 0
            prev_had_error = False
            dirty_since_pytest = False
            ran_pytest_once = False
            sent_verify_reminder = False
            next_temperature: float = 0.0
            prev_greedy_fail_sig: tuple | None = None

            for turn in range(1, max_turns + 1):
                turns_used = turn
                turn_temperature = next_temperature
                next_temperature = 0.0
                reply = (
                    generate_fn(messages, temperature=turn_temperature)
                    if _accepts_temp
                    else generate_fn(messages)
                )
                messages.append({"role": "assistant", "content": reply})
                temp_tag = f" (temp={turn_temperature:.1f})" if turn_temperature > 0.0 else ""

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
                    prev_greedy_fail_sig = None
                    if not sent_verify_reminder and turn < max_turns and (dirty_since_pytest or not ran_pytest_once):
                        sent_verify_reminder = True
                        reminder = (
                            "Note: you modified files without running pytest afterward. Run pytest via bash to verify your fix before finishing."
                            if dirty_since_pytest
                            else "Note: run pytest via bash and apply an edit if any test fails before finishing."
                        )
                        if verbose:
                            print(f"    turn {turn}: [VERIFY_REMINDER]{temp_tag}")
                        messages.append({"role": "tool", "content": reminder})
                        continue
                    # Model finished and gave final answer
                    break

                if not valid_json or not calls:
                    error_states_seen += 1
                    prev_had_error = True
                    was_cut = "<tool_call>" in reply and "</tool_call>" not in reply
                    cur_fail_sig = None if was_cut else ("BAD_JSON",)
                    if cur_fail_sig is not None and turn_temperature == 0.0:
                        if cur_fail_sig == prev_greedy_fail_sig:
                            next_temperature = 0.4
                            prev_greedy_fail_sig = None
                        else:
                            prev_greedy_fail_sig = cur_fail_sig
                    else:
                        prev_greedy_fail_sig = None
                    err_hint = (
                        "Error: your <tool_call> was cut off before </tool_call>. Keep <think> under 3 short sentences and use edit instead of rewriting whole files."
                        if was_cut
                        else "Error: malformed <tool_call> JSON. Output a valid JSON list of tool objects inside <tool_call>...</tool_call>."
                    )
                    if verbose:
                        print(f"    turn {turn}: [{'TRUNCATED' if was_cut else 'BAD_JSON'}]{temp_tag}")
                    messages.append({"role": "tool", "content": err_hint})
                    continue

                outputs = []
                call_summaries = []
                step_error = False
                for call in calls:
                    cname, cargs, _ = unwrap_tool_call(call)
                    arg_preview = (cargs or {}).get("command") or (cargs or {}).get("path") or ""
                    call_summaries.append(f"{cname}({str(arg_preview)[:40]})")
                    step_timeout = 45 if task.get("domain") == "blender_bpy" else 10
                    out_txt, had_err = execute_tool(call, workdir, cmd_timeout=step_timeout)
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
                    print(f"    turn {turn}: {', '.join(call_summaries)} -> {'ERR' if step_error else 'OK'}{temp_tag}")

                if step_error:
                    error_states_seen += 1
                    prev_had_error = True
                    canon_calls = []
                    for call in calls:
                        cname, cargs, cerr = unwrap_tool_call(call)
                        canon_args = (
                            json.dumps(cargs, sort_keys=True, default=str)
                            if cargs is not None
                            else f"ERR:{cerr}"
                        )
                        canon_calls.append((cname, canon_args))
                    cur_fail_sig = ("TOOL_ERR", tuple(canon_calls))
                else:
                    cur_fail_sig = None

                if cur_fail_sig is not None and turn_temperature == 0.0:
                    if cur_fail_sig == prev_greedy_fail_sig:
                        next_temperature = 0.4
                        prev_greedy_fail_sig = None
                    else:
                        prev_greedy_fail_sig = cur_fail_sig
                else:
                    prev_greedy_fail_sig = None

                messages.append({"role": "tool", "content": "\n---\n".join(outputs)})

            auth_timeout = 60 if task.get("domain") == "blender_bpy" else 15
            passed, pytest_out = run_authoritative_pytest(task, workdir, timeout=auth_timeout)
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
        ver_timeout = 60 if t.get("domain") == "blender_bpy" else 15
        with tempfile.TemporaryDirectory(prefix=f"verify_{t['task_id']}_") as tmp:
            workdir = Path(tmp)
            materialize_repo(t, workdir)
            ok_before, out_before = run_authoritative_pytest(t, workdir, timeout=ver_timeout)
            if ok_before:
                print(f"ERROR: {t['task_id']} passed BEFORE applying fix!")
                initial_passes += 1

            for rel, fixed_content in t["gold_patch"].items():
                target = safe_resolve(workdir, rel)
                target.write_text(fixed_content, encoding="utf-8")

            ok_after, out_after = run_authoritative_pytest(t, workdir, timeout=ver_timeout)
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
