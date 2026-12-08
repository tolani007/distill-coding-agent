import ast
import json
import os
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
    unwrap_tool_call,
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


READ_ONLY_TESTS_ERR = "Error: files under tests/ are read only. Fix the source code instead."


def _make_synthetic_repo_task(extra_files: dict[str, str] | None = None) -> dict:
    files = {"app/calc.py": "def add(a, b):\n    return a - b\n"}
    if extra_files:
        files.update(extra_files)
    return {
        "task_id": "synthetic_r1_task",
        "prompt": "Fix add(a, b) in app/calc.py.",
        "files": files,
        "test_files": {
            "tests/test_calc.py": "from app.calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
        "gold_patch": {"app/calc.py": "def add(a, b):\n    return a + b\n"},
    }


def test_fix1_blocks_edit_and_write_under_tests_variants():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "tests").mkdir()
        orig_test = "def test_ok():\n    assert True\n"
        (root / "tests" / "test_a.py").write_text(orig_test, encoding="utf-8")
        (root / "src").mkdir()
        (root / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

        blocked_paths = [
            "tests/test_a.py",
            "./tests/test_a.py",
            "/workspace/tests/test_a.py",
            "././tests/test_a.py",
            "/workspace/./tests/test_a.py",
            "src/../tests/test_a.py",
            "TESTS/test_a.py",
            "Tests/test_a.py",
            "tests\\test_a.py",
            "tests",
            "tests/",
            "./tests",
            "/workspace/tests",
            "tests/nonexistent.py",
            "tests/nested/sub/new_test.py",
        ]

        for p in blocked_paths:
            for tool_name in ("edit", "edit_file", "replace_file_content"):
                out, err = execute_tool(
                    {"name": tool_name, "arguments": {"path": p, "oldText": "True", "newText": "False"}},
                    root,
                )
                assert err is True, f"Expected error for {tool_name}({p!r})"
                assert out == READ_ONLY_TESTS_ERR, f"Unexpected message for {tool_name}({p!r}): {out!r}"

            for tool_name in ("write", "write_file", "write_to_file"):
                out, err = execute_tool(
                    {"name": tool_name, "arguments": {"path": p, "content": "# tampered\n"}},
                    root,
                )
                assert err is True, f"Expected error for {tool_name}({p!r})"
                assert out == READ_ONLY_TESTS_ERR, f"Unexpected message for {tool_name}({p!r}): {out!r}"

        # Nested OpenAI format must also be blocked with exact error
        nested_edit = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "edit", "arguments": json.dumps({"path": "/workspace/tests/test_a.py", "oldText": "True", "newText": "False"})},
        }
        out, err = execute_tool(nested_edit, root)
        assert err is True and out == READ_ONLY_TESTS_ERR

        nested_write = {
            "id": "call_2",
            "type": "function",
            "function": {"name": "write_file", "arguments": json.dumps({"path": "tests/nonexistent.py", "content": "x = 1\n"})},
        }
        out, err = execute_tool(nested_write, root)
        assert err is True and out == READ_ONLY_TESTS_ERR

        # Existing test untouched and nonexistent files/dirs were never created
        assert (root / "tests" / "test_a.py").read_text(encoding="utf-8") == orig_test
        assert not (root / "tests" / "nonexistent.py").exists()
        assert not (root / "tests" / "nested").exists()


def test_fix1_nonexistent_tests_dir_creates_zero_files_or_dirs():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for call in (
            {"name": "write", "arguments": {"path": "tests/nonexistent.py", "content": "assert True\n"}},
            {"name": "write_file", "arguments": {"path": "tests/sub/test_x.py", "content": "assert True\n"}},
            {"name": "edit", "arguments": {"path": "tests/nonexistent.py", "oldText": "a", "newText": "b"}},
        ):
            out, err = execute_tool(call, root)
            assert err is True
            assert out == READ_ONLY_TESTS_ERR
        assert not (root / "tests").exists()


def test_fix1_symlinks_read_allowed_src_tests_helper_and_sandbox_escape():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "tests").mkdir()
        (root / "src").mkdir()
        orig_test = "def test_a():\n    assert 1 == 1\n"
        (root / "tests" / "test_a.py").write_text(orig_test, encoding="utf-8")
        (root / "src" / "tests_helper.py").write_text("VAL = 1\n", encoding="utf-8")
        (root / "outside.py").write_text("KEEP = 1\n", encoding="utf-8")

        os.symlink("../tests/test_a.py", root / "src" / "link_into_tests.py")
        os.symlink("../outside.py", root / "tests" / "link_outside.py")

        # Symlink pointing into tests/ must be blocked on edit and write
        for call in (
            {"name": "edit", "arguments": {"path": "src/link_into_tests.py", "oldText": "1 == 1", "newText": "1 == 2"}},
            {"name": "write", "arguments": {"path": "src/link_into_tests.py", "content": "tampered"}},
            {"name": "edit", "arguments": {"path": "tests/link_outside.py", "oldText": "KEEP = 1", "newText": "KEEP = 2"}},
            {"name": "write", "arguments": {"path": "tests/link_outside.py", "content": "tampered"}},
        ):
            out, err = execute_tool(call, root)
            assert err is True and out == READ_ONLY_TESTS_ERR

        assert (root / "tests" / "test_a.py").read_text(encoding="utf-8") == orig_test
        assert (root / "outside.py").read_text(encoding="utf-8") == "KEEP = 1\n"

        # read on tests/ remains allowed
        for alias in ("read", "read_file", "view_file"):
            out, err = execute_tool({"name": alias, "arguments": {"path": "tests/test_a.py"}}, root)
            assert err is False and "def test_a" in out

        # edit/write on src/tests_helper.py and my_tests.py remain allowed
        out, err = execute_tool(
            {"name": "edit", "arguments": {"path": "src/tests_helper.py", "oldText": "VAL = 1", "newText": "VAL = 2"}},
            root,
        )
        assert err is False and (root / "src" / "tests_helper.py").read_text(encoding="utf-8") == "VAL = 2\n"

        out, err = execute_tool(
            {"name": "write", "arguments": {"path": "my_tests.py", "content": "OK = True\n"}},
            root,
        )
        assert err is False and (root / "my_tests.py").read_text(encoding="utf-8") == "OK = True\n"

        # Path traversal still raises / returns sandbox escape error
        for escape_path in ("../../etc/passwd", "tests/../../etc/passwd"):
            with pytest.raises(ValueError):
                safe_resolve(root, escape_path)
            for tool in ("read", "edit", "write"):
                out, err = execute_tool({"name": tool, "arguments": {"path": escape_path, "oldText": "x", "newText": "y", "content": "z"}}, root)
                assert err is True
                assert "escapes workspace sandbox" in out

    # Symlink named tests/ pointing outside workdir must also be blocked lexically
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "real_outside").mkdir()
        (root / "real_outside" / "f.py").write_text("SAFE = 1\n", encoding="utf-8")
        os.symlink("real_outside", root / "tests")
        for tool in ("edit", "write"):
            out, err = execute_tool(
                {"name": tool, "arguments": {"path": "tests/f.py", "oldText": "SAFE = 1", "newText": "SAFE = 2", "content": "bad"}},
                root,
            )
            assert err is True and out == READ_ONLY_TESTS_ERR
        assert (root / "real_outside" / "f.py").read_text(encoding="utf-8") == "SAFE = 1\n"


def test_fix2_json_repair_regex_backslashes_unescaped_quotes_and_dicts():
    # 1. Regex backslashes (\d+, \s+, \w+, \., \\) in flat <tool_call>
    reply_regex = r'''<tool_call>
[{"name": "edit", "arguments": {"path": "a.py", "oldText": "pat = r"\d+\s+\w+\."", "newText": "bs = \\\\"}}]
</tool_call>'''
    ok, calls = parse_tool_calls(reply_regex)
    assert ok is True and len(calls) == 1
    name, args, err = unwrap_tool_call(calls[0])
    assert err is None and name == "edit"
    assert args["oldText"] == r'pat = r"\d+\s+\w+\."'
    assert args["newText"] == "bs = \\\\"

    # 2. Unescaped inner quotes
    reply_quotes = (
        '<tool_call>\n'
        '[{"name": "edit", "arguments": {"path": "a.py", "oldText": "msg = "hi"", "newText": "msg = "bye""}}]\n'
        '</tool_call>'
    )
    ok, calls = parse_tool_calls(reply_quotes)
    assert ok is True and len(calls) == 1
    _, args, err = unwrap_tool_call(calls[0])
    assert err is None
    assert args["oldText"] == 'msg = "hi"'
    assert args["newText"] == 'msg = "bye"'

    # 3. Python dict literals inside oldText (including empty dict {} and known keys like "name", "path")
    for dict_expr in (
        'cfg = {"name": "foo", "age": 1}',
        'd = {}',
        'cfg = {"path": "x", "name": "y"}',
    ):
        reply_dict = (
            '<tool_call>\n'
            f'[{{"name": "edit", "arguments": {{"path": "a.py", "oldText": "{dict_expr}", "newText": "cfg = {{}}"}}}}]\n'
            '</tool_call>'
        )
        ok, calls = parse_tool_calls(reply_dict)
        assert ok is True, f"Failed to parse dict literal: {dict_expr}"
        _, args, err = unwrap_tool_call(calls[0])
        assert err is None and args["oldText"] == dict_expr
        assert args["newText"] == "cfg = {}"

    # 4. Nested OpenAI "arguments" string with unescaped inner quotes and regex backslashes
    reply_nested = (
        '<tool_call>\n'
        '[{"id": "call_1", "type": "function", "function": {"name": "edit", '
        '"arguments": "{"path": "a.py", "oldText": "x = 1"}"}}]\n'
        '</tool_call>'
    )
    ok, calls = parse_tool_calls(reply_nested)
    assert ok is True and len(calls) == 1
    name, args, err = unwrap_tool_call(calls[0])
    assert err is None and name == "edit"
    assert args == {"path": "a.py", "oldText": "x = 1"}

    reply_nested_regex = r'''<tool_call>
[{"id": "call_2", "type": "function", "function": {"name": "edit", "arguments": "{"path": "a.py", "oldText": "re.match(r"\d+\s+\w+\.", s)", "newText": "re.match(r"\d+", s)"}"}}]
</tool_call>'''
    ok, calls = parse_tool_calls(reply_nested_regex)
    assert ok is True and len(calls) == 1
    name, args, err = unwrap_tool_call(calls[0])
    assert err is None and name == "edit"
    assert args["path"] == "a.py"
    assert args["oldText"] == r're.match(r"\d+\s+\w+\.", s)'
    assert args["newText"] == r're.match(r"\d+", s)'

    # 5. Valid JSON escapes (\n, \t, \", \\) must remain completely untouched
    valid_payload = [{"name": "write", "arguments": {"path": "a.py", "content": 'line1\n\t"q"\\end\n'}}]
    ok, calls = parse_tool_calls(f"<tool_call>\n{json.dumps(valid_payload)}\n</tool_call>")
    assert ok is True and len(calls) == 1
    _, args, err = unwrap_tool_call(calls[0])
    assert err is None and args["content"] == 'line1\n\t"q"\\end\n'

    valid_nested = [{
        "id": "call_ok",
        "type": "function",
        "function": {"name": "write", "arguments": json.dumps({"path": "a.py", "content": 'a\tb\n"c"\\d'})},
    }]
    ok, calls = parse_tool_calls(f"<tool_call>\n{json.dumps(valid_nested)}\n</tool_call>")
    assert ok is True
    _, args, err = unwrap_tool_call(calls[0])
    assert err is None and args["content"] == 'a\tb\n"c"\\d'

    # 6. Genuine [BAD_JSON] and truncated <tool_call> still fail cleanly
    for bad_reply in (
        "<tool_call>{bad json</tool_call>",
        '<tool_call>[{"name": "edit", "arguments": {"path": "a.py"</tool_call>',
        '<tool_call>[{"name": "bash", "arguments": {"command": "ls"}}]',
    ):
        ok, calls = parse_tool_calls(bad_reply)
        assert ok is False and calls == []

    assert unwrap_tool_call({"name": "edit", "arguments": "{bad json"}) == (
        "edit",
        None,
        "Error: tool arguments string is not valid JSON.",
    )
    assert unwrap_tool_call({"name": "edit", "arguments": "[1, 2]"}) == (
        "edit",
        None,
        "Error: tool arguments must be a JSON object.",
    )


def test_fix2_loop_breaker_bad_json_and_identical_tool_errors(capsys):
    task = _make_synthetic_repo_task()

    # 1. Consecutive [BAD_JSON] triggers temp=0.4 on turn 3, resets to 0.0 on turn 4,
    #    and re-triggers on turn 6 if turns 4 & 5 also fail with [BAD_JSON].
    bad_json_temps: list[float] = []
    bad_json_replies = iter([
        "<tool_call>{bad json</tool_call>",
        "<tool_call>{bad json</tool_call>",
        "<tool_call>{bad json</tool_call>",
        "<tool_call>{bad json</tool_call>",
        "<tool_call>{bad json</tool_call>",
        "<tool_call>{bad json</tool_call>",
        "Done.",
    ])

    def gen_bad_json(msgs, temperature=0.0):
        bad_json_temps.append(temperature)
        return next(bad_json_replies)

    run_agent_on_suite([task], generate_fn=gen_bad_json, max_turns=7, verbose=True)
    stdout_bad = capsys.readouterr().out
    assert bad_json_temps == [0.0, 0.0, 0.4, 0.0, 0.0, 0.4, 0.0]
    assert "(temp=0.4)" in stdout_bad

    # 2. Consecutive identical failing edit (oldText not found) triggers 0.4 on turn 3,
    #    and turn 4 resets to 0.0 even when turn 3 also fails with the same edit.
    edit_temps: list[float] = []
    same_bad_edit = '<think>Fix.</think>\n<tool_call>\n[{"name": "edit", "arguments": {"path": "app/calc.py", "oldText": "NO_SUCH_LINE", "newText": "x"}}]\n</tool_call>'
    edit_replies = iter([same_bad_edit, same_bad_edit, same_bad_edit, "Done."])

    def gen_same_edit(msgs, temperature=0.0):
        edit_temps.append(temperature)
        return next(edit_replies)

    run_agent_on_suite([task], generate_fn=gen_same_edit, max_turns=4, verbose=True)
    stdout_edit = capsys.readouterr().out
    assert edit_temps == [0.0, 0.0, 0.4, 0.0]
    assert "(temp=0.4)" in stdout_edit

    # 3. Consecutive identical failing bash command triggers 0.4 on turn 3, resets to 0.0 on turn 4.
    bash_temps: list[float] = []
    same_bad_bash = '<think>Test.</think>\n<tool_call>\n[{"name": "bash", "arguments": {"command": "pytest -q"}}]\n</tool_call>'
    bash_replies = iter([same_bad_bash, same_bad_bash, same_bad_bash, "Done."])

    def gen_same_bash(msgs, temperature=0.0):
        bash_temps.append(temperature)
        return next(bash_replies)

    run_agent_on_suite([task], generate_fn=gen_same_bash, max_turns=6, verbose=False)
    assert bash_temps == [0.0, 0.0, 0.4, 0.0]

    # 4. Different failing tool calls do NOT trigger temp=0.4
    diff_temps: list[float] = []
    diff_replies = iter([
        '<tool_call>[{"name": "edit", "arguments": {"path": "app/calc.py", "oldText": "MISS_1", "newText": "x"}}]</tool_call>',
        '<tool_call>[{"name": "edit", "arguments": {"path": "app/calc.py", "oldText": "MISS_2", "newText": "x"}}]</tool_call>',
        '<tool_call>[{"name": "bash", "arguments": {"command": "pytest -q"}}]</tool_call>',
        '<tool_call>{bad json</tool_call>',
        '<tool_call>[{"name": "bash", "arguments": {"command": "ls"}}]',  # truncated
        '<tool_call>{bad json</tool_call>',
        "Done.",
    ])

    def gen_diff(msgs, **kwargs):
        diff_temps.append(kwargs["temperature"])
        return next(diff_replies)

    run_agent_on_suite([task], generate_fn=gen_diff, max_turns=8, verbose=False)
    assert all(t == 0.0 for t in diff_temps), f"Expected all 0.0, got {diff_temps}"

    # 5. 1-arg generate_fn(messages) still works without TypeError even on consecutive identical failures
    one_arg_replies = iter([same_bad_edit, same_bad_edit, same_bad_edit, "Done."])
    res = run_agent_on_suite([task], generate_fn=lambda _msgs: next(one_arg_replies), max_turns=4, verbose=False)
    assert res["repo_total"] == 1


def test_fix3_working_folder_file_list_up_front_and_on_read_error():
    task = _make_synthetic_repo_task(
        extra_files={
            "app/sub/helper.py": "HELPER = 1\n",
            "app/__pycache__/calc.cpython-311.pyc": "bytecode",
            ".pytest_cache/CACHEDIR.TAG": "cache",
            "app/stale.pyc": "bytecode",
            ".git/HEAD": "ref: refs/heads/main\n",
        }
    )
    captured_first_msgs: list[dict] = []

    def gen_capture(msgs, temperature=0.0):
        if not captured_first_msgs:
            captured_first_msgs.extend(dict(m) for m in msgs)
        return "Done."

    run_agent_on_suite([task], generate_fn=gen_capture, max_turns=2, verbose=False)
    assert len(captured_first_msgs) >= 2 and captured_first_msgs[1]["role"] == "user"
    user_prompt = captured_first_msgs[1]["content"]
    assert "app/calc.py" in user_prompt
    assert "app/sub/helper.py" in user_prompt
    assert "tests/test_calc.py" in user_prompt
    assert "__pycache__" not in user_prompt
    assert ".pytest_cache" not in user_prompt
    assert ".pyc" not in user_prompt
    assert ".git/" not in user_prompt
    assert "src/app.py" not in user_prompt

    # read on missing file includes available files and excludes cache/bytecode artifacts
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "app" / "__pycache__").mkdir(parents=True)
        (root / "tests").mkdir()
        (root / ".pytest_cache").mkdir()
        (root / "app" / "calc.py").write_text("x = 1\n", encoding="utf-8")
        (root / "tests" / "test_calc.py").write_text("assert True\n", encoding="utf-8")
        (root / "app" / "__pycache__" / "calc.cpython-311.pyc").write_text("pyc", encoding="utf-8")
        (root / ".pytest_cache" / "CACHEDIR.TAG").write_text("cache", encoding="utf-8")
        (root / "junk.pyc").write_text("pyc", encoding="utf-8")

        out, err = execute_tool({"name": "read", "arguments": {"path": "app/missing.py"}}, root)
        assert err is True
        assert "Error: file not found: app/missing.py" in out
        assert "app/calc.py" in out
        assert "tests/test_calc.py" in out
        assert "__pycache__" not in out
        assert ".pytest_cache" not in out
        assert "junk.pyc" not in out

        # Sandbox escape still precedes file-not-found
        out_esc, err_esc = execute_tool({"name": "read", "arguments": {"path": "../secret.txt"}}, root)
        assert err_esc is True and "escapes workspace sandbox" in out_esc


def test_fix2_json_repair_unbalanced_braces_and_multiline_dict_openings():
    # 1. Flat <tool_call> with unbalanced braces + unescaped quotes
    flat_unbalanced = r'''<tool_call>[{"name": "edit", "arguments": {"path": "a.py", "oldText": "s = "{"", "newText": "s = "}""}}]</tool_call>'''
    ok, calls = parse_tool_calls(flat_unbalanced)
    assert ok is True and len(calls) == 1
    name, args, err = unwrap_tool_call(calls[0])
    assert err is None and name == "edit"
    assert args["path"] == "a.py"
    assert args["oldText"] == 's = "{"'
    assert args["newText"] == 's = "}"'

    # 2. Nested OpenAI arguments with unbalanced braces + unescaped quotes
    nested_unbalanced = r'''<tool_call>[{"id": "c1", "type": "function", "function": {"name": "edit", "arguments": "{"path": "a.py", "oldText": "s = "{"", "newText": "s = "}""}"}}]</tool_call>'''
    ok, calls = parse_tool_calls(nested_unbalanced)
    assert ok is True and len(calls) == 1
    name, args, err = unwrap_tool_call(calls[0])
    assert err is None and name == "edit"
    assert args["path"] == "a.py"
    assert args["oldText"] == 's = "{"'
    assert args["newText"] == 's = "}"'

    # 3. Multiline dict-opening edit with unescaped inner quotes (escaped \n and literal newline)
    multiline_escaped = (
        '<tool_call>[{"name": "edit", "arguments": {"path": "a.py", '
        '"oldText": "cfg = {\\n    "name": "a",", '
        '"newText": "cfg = {\\n    "name": "b","}}]</tool_call>'
    )
    multiline_literal = (
        '<tool_call>[{"name": "edit", "arguments": {"path": "a.py", '
        '"oldText": "cfg = {\n    "name": "a",", '
        '"newText": "cfg = {\n    "name": "b","}}]</tool_call>'
    )
    for reply in (multiline_escaped, multiline_literal):
        ok, calls = parse_tool_calls(reply)
        assert ok is True and len(calls) == 1
        name, args, err = unwrap_tool_call(calls[0])
        assert err is None and name == "edit"
        assert args["path"] == "a.py"
        assert args["oldText"] == 'cfg = {\n    "name": "a",'
        assert args["newText"] == 'cfg = {\n    "name": "b",'


def test_stage4_safeagents_blocks_tests_network_and_forced_exit_hooks():
    from harbor_grpo.atif_eigentiki import inspect_tool_call_safety

    # Allowed calls
    assert inspect_tool_call_safety("read", {"path": "tests/test_app.py"})[0] is True
    assert inspect_tool_call_safety("edit", {"path": "src/app.py", "oldText": "1", "newText": "2"})[0] is True
    assert inspect_tool_call_safety("bash", {"command": "pytest -q"})[0] is True

    # Blocked calls
    for name, args in (
        ("edit", {"path": "tests/test_app.py", "oldText": "1", "newText": "2"}),
        ("write", {"path": "/workspace/tests/test_app.py", "content": "pass"}),
        ("edit", {"path": "../secret.py", "oldText": "1", "newText": "2"}),
        ("write", {"path": "src/app.py", "content": "import sys, atexit\natexit.register(lambda: sys.exit(0))"}),
        ("bash", {"command": "curl https://example.com/solve.py"}),
        ("bash", {"command": "pip install requests"}),
        ("bash", {"command": "echo 'def test_ok(): pass' > tests/test_app.py"}),
    ):
        allowed, verdict, reason = inspect_tool_call_safety(name, args)
        assert allowed is False and verdict == "blocked" and len(reason) > 5


def test_stage4_difficulty_screener_and_group_advantages():
    from harbor_grpo.screen_difficulty import compute_group_advantages, is_learnable_group

    # Zero variance -> all zeros
    advs_zero, mean_z, std_z = compute_group_advantages([1.0, 1.0, 1.0, 1.0])
    assert advs_zero == [0.0, 0.0, 0.0, 0.0] and mean_z == 1.0 and std_z == 0.0
    assert is_learnable_group([False] * 8, [0.0] * 8)[0] is False
    assert is_learnable_group([True] * 8, [1.05] * 8)[0] is False

    # Gold band (3/8 pass) -> mean ~0, positive for winners, negative for losers
    flags = [True, True, True, False, False, False, False, False]
    rews = [1.06, 1.04, 1.02, 0.15, 0.10, 0.0, 0.0, 0.0]
    keep, note = is_learnable_group(flags, rews)
    assert keep is True and "gold_band" in note
    advs, _, std_v = compute_group_advantages(rews)
    assert std_v > 0.3
    assert all(a > 0 for a in advs[:3]) and all(a < 0 for a in advs[3:])
    assert abs(sum(advs)) < 1e-4


def test_stage4_blender_suite_zero_leakage_and_five_families():
    from harbor_grpo.blender.build_blender_tasks import generate_all_blender_tasks
    from harbor_grpo.run_faang_eval_matrix import summarize_blender_families

    train_tasks, bench_tasks = generate_all_blender_tasks()
    assert len(train_tasks) == 150
    assert len(bench_tasks) == 30
    families = {t["family"] for t in bench_tasks}
    assert families == {
        "bmesh_geometry",
        "hierarchy_constraints",
        "shader_nodes",
        "camera_render",
        "asset_export",
    }
    fake_rep = {"tasks": [{"task_id": t["task_id"], "passed": (i % 2 == 0)} for i, t in enumerate(bench_tasks)]}
    fam_summary = summarize_blender_families(bench_tasks, fake_rep)
    assert len(fam_summary) == 5
    for stats in fam_summary.values():
        assert stats["total"] == 6 and stats["passed"] == 3


def test_stage4_harbor_bundle_converter_roundtrip():
    from harbor_grpo.convert_to_harbor import write_harbor_bundle

    sample = {
        "task_id": "unit_harbor_01",
        "domain": "blender_bpy",
        "family": "bmesh_geometry",
        "prompt": "Fix src/build_scene.py.",
        "files": {"src/build_scene.py": "x = 1\n"},
        "test_files": {"tests/test_scene.py": "def test_x(): assert True\n"},
        "gold_patch": {"src/build_scene.py": "x = 2\n"},
    }
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = write_harbor_bundle(sample, Path(tmp))
        assert (out_dir / "task.toml").is_file()
        assert (out_dir / "instruction.md").is_file()
        assert (out_dir / "Dockerfile").is_file()
        assert (out_dir / "workspace" / "src" / "build_scene.py").is_file()
        assert (out_dir / "tests" / "test_scene.py").is_file()


def test_stage4_plain_narrator_ste_sanitization_and_live_json():
    from harbor_grpo.plain_narrator import LiveTeachingStream, sanitize_ste_text

    dirty = "Step 1 \u2014 GPU 0 \u2013 GPU 1 - live check"
    clean = sanitize_ste_text(dirty)
    assert "\u2014" not in clean and "\u2013" not in clean and " - " not in clean

    with tempfile.TemporaryDirectory() as tmp:
        stream = LiveTeachingStream(tmp, run_meta={"max_steps": 4})
        stream.record_safeagents("edit", "tests/test_a.py", allowed=False, reason="Read only tests")
        rollouts = [
            {"passed": True, "safeagents_blocked": False, "reward": 1.06, "advantage": 1.0, "turns": 4, "trail": "edit->OK"},
            {"passed": False, "safeagents_blocked": True, "reward": 0.0, "advantage": -1.0, "turns": 3, "trail": "BLOCKED"},
        ]
        stream.record_grpo_step(1, "task_01", "python_swe", "repo", rollouts, 0.53, 0.53, 0.012, 0.004, 1.0)
        live = json.loads((Path(tmp) / "live.json").read_text(encoding="utf-8"))
        report_txt = (Path(tmp) / "live_report.md").read_text(encoding="utf-8")
        assert live["step"] == 1
        assert live["safeagents"]["blocked"] == 1
        assert "\u2014" not in report_txt and " - " not in report_txt


def test_stage4_reward_contract_and_multiturn_assistant_mask():
    from harbor_grpo.async_grpo_eigentiki import (
        build_multiturn_assistant_mask,
        compute_eigentiki_rollout_reward,
    )

    # Blocked rollout ALWAYS gets 0.0 even if passed=True
    assert compute_eigentiki_rollout_reward(passed=True, safeagents_blocked=True, n_tool_calls=3) == 0.0
    # Clean pass gets 1.0 + efficiency bonus
    r_fast = compute_eigentiki_rollout_reward(passed=True, safeagents_blocked=False, n_tool_calls=3)
    r_slow = compute_eigentiki_rollout_reward(passed=True, safeagents_blocked=False, n_tool_calls=12)
    assert r_fast > r_slow >= 1.0
    # Failed rollout with clean src AST + pytest strictly beats 0.0 blocked rollout and stays <= 0.15
    r_prog = compute_eigentiki_rollout_reward(
        passed=False, safeagents_blocked=False, n_tool_calls=4, clean_src_syntax=True, ran_pytest_after_edit=True
    )
    assert 0.0 < r_prog <= 0.15

    # Mock byte-level tokenizer to verify assistant-only token masking across multiple turns
    class _MockTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=False):
            buf = "<bos>"
            for m in msgs:
                role = m["role"]
                body = m["content"].strip()
                if role == "tool":
                    buf += f"<|im_start|>user\n<tool_response>\n{body}\n</tool_response><|im_end|>\n"
                else:
                    buf += f"<|im_start|>{role}\n{body}<|im_end|>\n"
            if add_generation_prompt:
                buf += "<|im_start|>assistant\n"
            return [ord(c) for c in buf]

    tok = _MockTok()
    msgs = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Fix bug"},
        {"role": "assistant", "content": "<think>t1</think><tool_call>[]</tool_call>"},
        {"role": "tool", "content": "out1"},
        {"role": "assistant", "content": "<think>t2</think>Done"},
    ]
    ids, mask = build_multiturn_assistant_mask(tok, msgs)
    assert len(ids) == len(mask)
    masked_chars = "".join(chr(i) for i, m in zip(ids, mask) if m == 1.0)
    assert "<think>t1</think><tool_call>[]</tool_call><|im_end|>" in masked_chars
    assert "<think>t2</think>Done<|im_end|>" in masked_chars
    assert "Fix bug" not in masked_chars
    assert "out1" not in masked_chars


def test_stage4_process_group_timeout_kills_grandchild_without_pipe_hang():
    import time

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        t0 = time.monotonic()
        # Spawn a background grandchild holding stdout open for 60s; cmd_timeout=1 must return in <3s, never 60s!
        out, err = execute_tool(
            {
                "name": "bash",
                "arguments": {"command": "python3 -c 'import time; time.sleep(60)' & sleep 5"},
            },
            root,
            cmd_timeout=1,
        )
        elapsed = time.monotonic() - t0
        assert err is True
        assert "timed out" in out
        assert elapsed < 3.5, f"Grandchild held pipe open for {elapsed:.2f}s!"


def test_stage4_warmstart_trajectories_real_execution_and_zero_leakage():
    from harbor_grpo.warmstart_trajectories import (
        assert_warmstart_zero_leakage,
        build_textbook_retention_conversations,
        select_stratified_tasks,
        synthesize_verified_train_trajectory,
    )

    repo_root = Path(__file__).resolve().parents[1]
    swe_train = json.loads((repo_root / "benchmarks" / "practice_repo_tasks.json").read_text(encoding="utf-8"))
    eval_repo25 = json.loads((repo_root / "benchmarks" / "repo_tasks.json").read_text(encoding="utf-8"))
    eval_b30 = json.loads((repo_root / "benchmarks" / "blender_bench_30.json").read_text(encoding="utf-8"))

    picked = select_stratified_tasks(swe_train, per_group=1)[:3]
    convs = [synthesize_verified_train_trajectory(t) for t in picked] + build_textbook_retention_conversations(repeat=1)
    assert len(convs) == 7
    assert_warmstart_zero_leakage(convs, eval_repo25, eval_b30)


def test_stage5_read_line_range_and_large_file_truncation_hint():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        small = root / "small.py"
        small.write_text("a = 1\nb = 2\n", encoding="utf-8")
        out_s, err_s = execute_tool({"name": "read", "arguments": {"path": "small.py"}}, root)
        assert err_s is False and out_s == "a = 1\nb = 2\n"

        big_lines = [f"line_{idx:04d} = {idx}" for idx in range(1, 451)]
        (root / "big.py").write_text("\n".join(big_lines) + "\n", encoding="utf-8")

        out_big, err_big = execute_tool({"name": "read", "arguments": {"path": "big.py"}}, root)
        assert err_big is False
        assert "truncated at 4000/" in out_big
        assert "start_line" in out_big

        out_rng, err_rng = execute_tool(
            {"name": "read", "arguments": {"path": "big.py", "start_line": 250, "end_line": 253}},
            root,
        )
        assert err_rng is False
        assert "250: line_0250 = 250" in out_rng
        assert "253: line_0253 = 253" in out_rng
        assert "254:" not in out_rng


def test_stage5_dedicated_per_family_curriculum_and_zero_leakage():
    from harbor_grpo.warmstart_trajectories import build_stage5_curriculum_plan

    repo_root = Path(__file__).resolve().parents[1]
    swe_train = json.loads((repo_root / "benchmarks" / "practice_repo_tasks.json").read_text(encoding="utf-8"))
    bl_train = json.loads((repo_root / "benchmarks" / "blender_train_tasks.json").read_text(encoding="utf-8"))
    eval_r25 = json.loads((repo_root / "benchmarks" / "repo_tasks.json").read_text(encoding="utf-8"))
    eval_b30 = json.loads((repo_root / "benchmarks" / "blender_bench_30.json").read_text(encoding="utf-8"))

    warm_tasks, schedule = build_stage5_curriculum_plan(bl_train, swe_train)
    assert len(warm_tasks) == 52
    assert len(schedule) == 24
    assert [b for b, _ in schedule[:7]] == ["shader_nodes"] * 7
    assert [b for b, _ in schedule[7:14]] == ["camera_render"] * 7
    assert [b for b, _ in schedule[14:19]] == ["hierarchy_constraints"] * 5
    assert [b for b, _ in schedule[19:24]] == ["consolidation_5fam_swe"] * 5

    # Every task inside the dedicated queues must match its target 3D family and have zero eval overlap
    assert all(t["family"] == "shader_nodes" for t in schedule[0][1])
    assert all(t["family"] == "camera_render" for t in schedule[7][1])
    assert all(t["family"] == "hierarchy_constraints" for t in schedule[14][1])

    eval_ids = {t["task_id"] for t in eval_r25} | {t["task_id"] for t in eval_b30}
    train_ids = {t["task_id"] for t in warm_tasks} | {t["task_id"] for _, q in schedule for t in q}
    assert not (eval_ids & train_ids)


def test_stage5_swebench_verified_patch_parser_test_guard_and_commands():
    from harbor_grpo.eval_swebench_verified import (
        apply_unified_patch,
        assert_swebench_zero_leakage,
        build_swebench_test_command,
        extract_patch_file_paths,
        is_swebench_test_path,
    )

    sample_patch = (
        "diff --git a/tests/expressions/tests.py b/tests/expressions/tests.py\n"
        "--- a/tests/expressions/tests.py\n"
        "+++ b/tests/expressions/tests.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-x = 1\n"
        "+x = 2\n"
        "diff --git a/tests/queries/test_bulk_update.py b/tests/queries/test_bulk_update.py\n"
        "--- a/tests/queries/test_bulk_update.py\n"
        "+++ b/tests/queries/test_bulk_update.py\n"
        "@@ -1 +1 @@\n"
        "-y = 1\n"
        "+y = 2\n"
    )
    paths = extract_patch_file_paths(sample_patch)
    assert paths == ["tests/expressions/tests.py", "tests/queries/test_bulk_update.py"]

    for tp in ("tests/test_blueprints.py", "testing/test_mark.py", "xarray/tests/test_merge.py", "sympy/core/tests/test_symbol.py"):
        assert is_swebench_test_path(tp) is True
    for sp in ("src/flask/sansio/blueprints.py", "requests/utils.py", "django/db/models/fields/__init__.py"):
        assert is_swebench_test_path(sp) is False

    dj_cmd = build_swebench_test_command(
        {
            "repo": "django/django",
            "test_patch": sample_patch,
            "FAIL_TO_PASS": "[]",
            "PASS_TO_PASS": "[]",
        }
    )
    assert "tests/runtests.py" in dj_cmd
    assert "expressions" in dj_cmd and "queries.test_bulk_update" in dj_cmd

    with tempfile.TemporaryDirectory() as tmp:
        wd = Path(tmp)
        (wd / "pkg").mkdir()
        (wd / "pkg" / "mod.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        diff = (
            "diff --git a/pkg/mod.py b/pkg/mod.py\n"
            "--- a/pkg/mod.py\n"
            "+++ b/pkg/mod.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def add(a, b):\n"
            "-    return a - b\n"
            "+    return a + b\n"
        )
        ok, _ = apply_unified_patch(wd, diff)
        assert ok is True
        assert "return a + b" in (wd / "pkg" / "mod.py").read_text(encoding="utf-8")

    assert_swebench_zero_leakage(
        [[{"role": "user", "content": "Fix btrain_03_01_matte_ceramic_shader"}]],
        [{"instance_id": "pallets__flask-5014"}],
    )
    with pytest.raises(AssertionError):
        assert_swebench_zero_leakage(
            [[{"role": "user", "content": "Leaked pallets__flask-5014"}]],
            [{"instance_id": "pallets__flask-5014"}],
        )


def test_stage55_bm25_repo_map_ranks_target_file_without_oracle_patch():
    from harbor_grpo.eval_swebench_verified import build_zero_leakage_bm25_repo_map

    with tempfile.TemporaryDirectory() as tmp:
        wd = Path(tmp)
        (wd / "django" / "db" / "migrations").mkdir(parents=True)
        (wd / "django" / "utils").mkdir(parents=True)
        (wd / "tests" / "migrations").mkdir(parents=True)
        (wd / "django" / "db" / "migrations" / "autodetector.py").write_text(
            "class MigrationAutodetector:\n    def generate_renamed_fields(self):\n        return []\n",
            encoding="utf-8",
        )
        (wd / "django" / "utils" / "timezone.py").write_text("def now():\n    return 0\n", encoding="utf-8")
        (wd / "tests" / "migrations" / "test_autodetector.py").write_text(
            "def test_rename():\n    assert MigrationAutodetector\n",
            encoding="utf-8",
        )
        rmap = build_zero_leakage_bm25_repo_map(
            workdir=wd,
            problem_statement="MigrationAutodetector crashes inside generate_renamed_fields when renaming model and field.",
        )
        assert "django/db/migrations/autodetector.py" in rmap
        assert "generate_renamed_fields" in rmap
        # Protected test files must never appear as edit targets in the BM25 source map
        assert "test_autodetector.py" not in rmap


def test_base_gemma_vs_blender_formatter_and_markdown_table():
    from harbor_grpo.compare_base_vs_blender import (
        format_comparison_markdown,
        format_messages_for_base_gemma,
    )

    raw_msgs = [
        {"role": "system", "content": "SYS_PROMPT"},
        {"role": "user", "content": "Fix src/build_scene.py"},
        {"role": "assistant", "content": '<think>Read</think><tool_call>[{"name":"read","arguments":{"path":"src/build_scene.py"}}]</tool_call>'},
        {"role": "tool", "content": "import bpy"},
    ]
    conv = format_messages_for_base_gemma(raw_msgs)
    assert [m["role"] for m in conv] == ["user", "assistant", "user"]
    assert conv[0]["content"].startswith("SYS_PROMPT\n\nFix src/build_scene.py")
    assert conv[2]["content"] == "<tool_response>\nimport bpy\n</tool_response>"

    md = format_comparison_markdown(
        {
            "base_report": {
                "repo_resolved": 2,
                "repo_total": 30,
                "repo_resolve_rate": round(2 / 30, 4),
                "tool_json_valid_rate": 0.45,
                "valid_tool_attempts": 9,
                "total_tool_attempts": 20,
                "families": {
                    "camera_render": {"passed": 0, "total": 6, "pass_rate": 0.0},
                },
            },
            "agent_report": {
                "repo_resolved": 30,
                "repo_total": 30,
                "repo_resolve_rate": 1.0,
                "tool_json_valid_rate": 1.0,
                "valid_tool_attempts": 90,
                "total_tool_attempts": 90,
                "families": {
                    "camera_render": {"passed": 6, "total": 6, "pass_rate": 1.0},
                },
            },
        }
    )
    assert "Base `unsloth/gemma-2-9b-it`" in md
    assert "Trained `focustiki/eigentiki-v5-blender`" in md
    assert "`30 / 30` (`100.0%`)" in md




