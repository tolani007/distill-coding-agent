import json
import tempfile
from pathlib import Path

import pytest

from scripts.build_distill_dataset import extract_8grams, is_contaminated, normalize_message_list
from scripts.run_repo_benchmark import execute_tool, parse_tool_calls, safe_resolve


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
