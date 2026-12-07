import ast
import json
import tempfile
from pathlib import Path

import pytest

from scripts.build_distill_dataset import extract_8grams, is_contaminated, normalize_message_list
from scripts.build_practice_repos import check_zero_leakage
from scripts.run_repo_benchmark import (
    compact_messages_for_window,
    execute_tool,
    parse_tool_calls,
    run_agent_on_suite,
    safe_resolve,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_parse_tool_calls_list_and_dict():
    reply = '<think>Check files.</think>\n<tool_call>\n[{"name": "bash", "arguments": {"command": "ls"}}]\n</tool_call>'
    ok, calls = parse_tool_calls(reply)
    assert ok is True
    assert len(calls) == 1
    assert calls[0]["name"] == "bash"


def test_parse_tool_calls_rejects_bad_json():
    ok, calls = parse_tool_calls("<tool_call>{bad json</tool_call>")
    assert ok is False
    assert calls == []


def test_sandbox_blocks_path_traversal():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with pytest.raises(ValueError):
            safe_resolve(root, "../../etc/passwd")
        out, err = execute_tool({"name": "read", "arguments": {"path": "../secret.txt"}}, root)
        assert err is True
        assert "escapes workspace sandbox" in out


def test_decontamination_catches_signature_and_8grams():
    names = {"def has_close_elements("}
    grams = extract_8grams("Check if in given list of numbers, are any two numbers closer to each other")
    assert is_contaminated("Please implement def has_close_elements(nums, tol):", "pass", names, grams) is True
    assert is_contaminated("Check if in given list of numbers, are any two numbers closer", "def foo(): pass", names, grams) is True
    assert is_contaminated("Compute factorial of n iteratively.", "def fact(n): return 1", names, grams) is False


def test_normalize_message_list_wraps_tool_turns():
    raw = [
        {"role": "user", "content": "Fix bug"},
        {"role": "assistant", "content": "<think>Read</think>", "tool_calls": [{"name": "read", "arguments": {"path": "a.py"}}]},
        {"role": "tool", "content": "x = 1"},
    ]
    clean = normalize_message_list(raw)
    assert clean[0]["role"] == "system"
    assert "<tool_call>" in clean[2]["content"]
    assert clean[3]["role"] == "user"
    assert clean[3]["content"].startswith("<tool_response>")


def test_execute_tool_accepts_nested_openai_format():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "src").mkdir()
        (root / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
        nested_read = {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "read", "arguments": json.dumps({"path": "src/app.py"})},
        }
        out, err = execute_tool(nested_read, root)
        assert err is False and "x = 1" in out

        nested_edit = {
            "id": "call_def",
            "type": "function",
            "function": {
                "name": "edit",
                "arguments": json.dumps({"path": "/workspace/src/app.py", "edits": [{"oldText": "x = 1", "newText": "x = 2"}]}),
            },
        }
        out, err = execute_tool(nested_edit, root)
        assert err is False, out
        assert (root / "src" / "app.py").read_text(encoding="utf-8") == "x = 2\n"


def test_execute_tool_still_accepts_flat_format_and_aliases():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a.py").write_text("y = 1\n", encoding="utf-8")
        out, err = execute_tool({"name": "edit", "arguments": {"file_path": "a.py", "old_str": "y = 1", "new_str": "y = 3"}}, root)
        assert err is False, out
        assert (root / "a.py").read_text(encoding="utf-8") == "y = 3\n"


def test_practice_and_dev_repos_zero_leakage():
    eval_tasks = json.loads((REPO_ROOT / "benchmarks" / "repo_tasks.json").read_text(encoding="utf-8"))
    prac_tasks = json.loads((REPO_ROOT / "benchmarks" / "practice_repo_tasks.json").read_text(encoding="utf-8"))
    dev_tasks = json.loads((REPO_ROOT / "benchmarks" / "dev_repo_tasks.json").read_text(encoding="utf-8"))
    assert len(eval_tasks) == 25
    assert len(prac_tasks) == 120
    assert len(dev_tasks) == 10
    all_ids = [t["task_id"] for t in eval_tasks + prac_tasks + dev_tasks]
    assert len(all_ids) == len(set(all_ids))
    check_zero_leakage(prac_tasks + dev_tasks, eval_tasks)


def test_compact_messages_preserves_task_header():
    msgs = [
        {"role": "system", "content": "SYS_PROMPT"},
        {"role": "user", "content": "ORIGINAL_TASK"},
    ]
    for i in range(10):
        msgs.append({"role": "assistant", "content": f"step {i}"})
        msgs.append({"role": "tool", "content": ("X" * 900) + f" tail_{i}"})
    compacted = compact_messages_for_window(msgs, max_chars=4500)
    assert compacted[0]["content"] == "SYS_PROMPT"
    assert compacted[1]["content"] == "ORIGINAL_TASK"
    assert sum(len(m["content"]) for m in compacted) <= 4500


def test_verify_reminder_blocks_unverified_stop_then_passes():
    dev_tasks = json.loads((REPO_ROOT / "benchmarks" / "dev_repo_tasks.json").read_text(encoding="utf-8"))
    sample = dev_tasks[0]
    patch_path, patch_content = next(iter(sample["gold_patch"].items()))
    replies = iter([
        f"<think>Apply fix.</think>\n<tool_call>\n[{json.dumps({'name': 'write', 'arguments': {'path': patch_path, 'content': patch_content}})}]\n</tool_call>",
        "<think>Done without testing.</think>\nAll fixed.",
        '<think>Run pytest now.</think>\n<tool_call>\n[{"name": "bash", "arguments": {"command": "pytest -q"}}]\n</tool_call>',
        "<think>Tests passed.</think>\nVerified green.",
    ])
    res = run_agent_on_suite([sample], generate_fn=lambda _m: next(replies), max_turns=6, verbose=False)
    assert res["repo_resolved"] == 1
    assert res["tasks"][0]["turns_used"] == 4


def test_all_three_notebooks_valid_json_and_python_ast():
    for nb_name in ("eval_stage2.ipynb", "stage2_distillation.ipynb", "stage3_grpo_rl.ipynb"):
        nb_path = REPO_ROOT / "notebooks" / nb_name
        assert nb_path.exists(), f"Missing {nb_name}"
        raw = nb_path.read_text(encoding="utf-8")
        assert "\u2014" not in raw and "\u2013" not in raw
        nb = json.loads(raw)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 4
        for cell in code_cells:
            src = "".join(ln for ln in cell["source"] if not ln.lstrip().startswith("!"))
            ast.parse(src)


def test_smart_edit_handles_dedented_class_methods_and_line1_indent():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = (
            "class Calc:\n"
            "    def compute(self, x: int) -> int:\n"
            "        if x < 0:\n"
            "            return -1\n"
            "        return x * 2\n"
        )
        (root / "calc.py").write_text(src, encoding="utf-8")
        # Dedented multi-line oldText and newText (common LLM habit)
        dedented_call = {
            "name": "edit",
            "arguments": {
                "path": "calc.py",
                "oldText": "if x < 0:\n    return -1",
                "newText": "if x <= 0:\n    return 0",
            },
        }
        out, err = execute_tool(dedented_call, root)
        assert err is False, out
        updated = (root / "calc.py").read_text(encoding="utf-8")
        assert "        if x <= 0:\n            return 0\n" in updated
        ast.parse(updated)
