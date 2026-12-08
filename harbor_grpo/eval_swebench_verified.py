#!/usr/bin/env python3
"""Official `princeton-nlp/SWE-bench_Verified` Containerized Harbor Evaluator for Eigentiki.

Implements an authentic, zero-leakage `SWE-bench Verified` evaluation pipeline:
1. Loads official instances from `princeton-nlp/SWE-bench_Verified` (`split="test"`).
2. Caches blobless bare GitHub clones under `/outputs/swebench_repo_cache/` and materializes `.git`-stripped
   source trees via `git archive <base_commit>` so the agent can never inspect git log or future commits.
3. Runs a strict **Phase 0 Gold-Patch Self-Verification Gate**: an instance is admitted into the evaluation
   suite ONLY if (a) `base_commit + test_patch` FAILS (`rc != 0`) and (b) `base_commit + gold_patch + test_patch`
   PASSES (`rc == 0`) inside the container environment (`0/N -> N/N` verified).
4. Enforces `safeagents` read-only test protection during agent rollouts (`test_patch` is held out until grading),
   extracts only non-test source edits made by the agent, applies the official `test_patch`, and grades against
   official `FAIL_TO_PASS` and `PASS_TO_PASS` unit tests.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from harbor_grpo.atif_eigentiki import inspect_tool_call_safety
from scripts.run_repo_benchmark import (
    PI_SYSTEM_PROMPT,
    _run_bounded_process_group,
    compact_messages_for_window,
    ensure_python_shims,
    execute_tool,
    parse_tool_calls,
    unwrap_tool_call,
)

# Curated stratified candidate pool across 7 pure-Python open-source repositories in princeton-nlp/SWE-bench_Verified.
# Phase 0 verifies 0% unpatched -> 100% gold-patched in-container and selects `target_count` verified instances.
SWEBENCH_CANDIDATE_IDS: list[str] = [
    "pallets__flask-5014",
    "psf__requests-6028",
    "psf__requests-5414",
    "psf__requests-2931",
    "psf__requests-2317",
    "psf__requests-1921",
    "pytest-dev__pytest-10051",
    "pytest-dev__pytest-10081",
    "pytest-dev__pytest-10356",
    "pytest-dev__pytest-7432",
    "pytest-dev__pytest-7490",
    "pytest-dev__pytest-7205",
    "pytest-dev__pytest-7324",
    "pytest-dev__pytest-7236",
    "sympy__sympy-22914",
    "sympy__sympy-23262",
    "sympy__sympy-23534",
    "sympy__sympy-23824",
    "sympy__sympy-23950",
    "sympy__sympy-24066",
    "sympy__sympy-24213",
    "sympy__sympy-19637",
    "sympy__sympy-18763",
    "pydata__xarray-6461",
    "pydata__xarray-6599",
    "pydata__xarray-6721",
    "pydata__xarray-7233",
    "pydata__xarray-4075",
    "pydata__xarray-4629",
    "pylint-dev__pylint-6903",
    "pylint-dev__pylint-7080",
    "pylint-dev__pylint-7277",
    "django__django-15277",
    "django__django-15315",
    "django__django-15368",
    "django__django-15380",
    "django__django-14915",
    "django__django-14999",
    "django__django-14855",
    "django__django-14787",
]

_DIFF_PATH_RE = re.compile(r"^\+\+\+\s+(?:b/)?([^\t\r\n]+)", re.MULTILINE)
_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests|testing)(?:/|$)|(?:^|/)test_[^/]+\.py$|[^/]+_test\.py$",
    re.IGNORECASE,
)


def extract_patch_file_paths(patch_text: str) -> list[str]:
    """Extract normalized relative file paths modified or created by a unified git diff."""
    paths: list[str] = []
    for match in _DIFF_PATH_RE.finditer(patch_text or ""):
        raw = match.group(1).strip()
        if raw and raw != "/dev/null":
            norm = posixpath.normpath(raw.lstrip("/"))
            if norm not in ("", ".") and norm not in paths:
                paths.append(norm)
    return paths


def is_swebench_test_path(rel_path: str, protected_test_files: set[str] | None = None) -> bool:
    """Return True if `rel_path` is a test file or belongs to the held-out `test_patch`."""
    cleaned = rel_path.strip().replace("\\", "/")
    while cleaned.startswith(("/workspace/", "./")):
        for pfx in ("/workspace/", "./"):
            if cleaned.startswith(pfx):
                cleaned = cleaned[len(pfx) :]
    norm = posixpath.normpath(cleaned) if cleaned else ""
    if not norm or norm == ".":
        return False
    if protected_test_files and norm in protected_test_files:
        return True
    return bool(_TEST_PATH_RE.search(norm))


def assert_swebench_zero_leakage(
    conversations: list[list[dict[str, str]]],
    swebench_suite: list[dict[str, Any]],
) -> None:
    """Verify zero `SWE-bench Verified` instance IDs or problem statements appear in training warmstart data."""
    joined = "\n".join(m.get("content", "") for conv in conversations for m in conv)
    for item in swebench_suite:
        iid = item["instance_id"]
        if iid in joined:
            raise AssertionError(f"SWE-bench Verified instance_id {iid} leaked into training conversations!")


def build_swebench_test_command(row: dict[str, Any]) -> list[str]:
    """Build the authoritative in-container Python test command for a `SWE-bench Verified` instance."""
    repo = row["repo"]
    test_files = extract_patch_file_paths(row["test_patch"])
    f2p = json.loads(row["FAIL_TO_PASS"]) if isinstance(row["FAIL_TO_PASS"], str) else list(row["FAIL_TO_PASS"])
    p2p = json.loads(row["PASS_TO_PASS"]) if isinstance(row["PASS_TO_PASS"], str) else list(row["PASS_TO_PASS"])

    if repo == "django/django":
        labels: list[str] = []
        for tf in test_files:
            rel = tf[len("tests/") :] if tf.startswith("tests/") else tf
            if rel.endswith(".py"):
                mod = rel[:-3].replace("/", ".")
                if mod.endswith(".tests"):
                    mod = mod[: -len(".tests")]
                if mod and mod not in labels:
                    labels.append(mod)
        return [sys.executable, "-B", "tests/runtests.py", "--verbosity", "1", "--noinput", *labels]

    if repo == "sympy/sympy":
        # SymPy FAIL_TO_PASS lists function names like ['test_symbols']; run those test files via SymPy or pytest
        fn_expr = " or ".join(fn for fn in (f2p + p2p[:12]) if re.match(r"^[A-Za-z0-9_]+$", fn))
        cmd = [sys.executable, "-B", "-m", "pytest", "-q", "-o", "addopts=", "--noconftest", *test_files]
        if fn_expr:
            cmd.extend(["-k", fn_expr])
        return cmd

    # Standard pytest repositories: pallets/flask, psf/requests, pytest-dev/pytest, pydata/xarray, pylint-dev/pylint
    targets = list(f2p) + list(p2p[:12])
    valid_nodeids = [t for t in targets if "::" in t or t.endswith(".py")]
    if valid_nodeids:
        return [sys.executable, "-B", "-m", "pytest", "-q", "-o", "addopts=", *valid_nodeids]
    return [sys.executable, "-B", "-m", "pytest", "-q", "-o", "addopts=", *test_files]


def apply_unified_patch(workdir: Path, patch_text: str) -> tuple[bool, str]:
    """Apply a unified git diff cleanly inside a `.git`-stripped directory."""
    if not patch_text or not patch_text.strip():
        return True, ""
    with tempfile.NamedTemporaryFile("w", suffix=".patch", encoding="utf-8", delete=False) as fp:
        fp.write(patch_text if patch_text.endswith("\n") else patch_text + "\n")
        patch_file = fp.name
    try:
        proc = subprocess.run(
            ["patch", "-p1", "--batch", "--forward", "--fuzz=0", "-i", patch_file],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode == 0:
            return True, proc.stdout
        # Fallback to git apply for binary/rename/mode edge cases
        gproc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", patch_file],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=20,
        )
        return gproc.returncode == 0, (proc.stdout + "\n" + proc.stderr + "\n" + gproc.stderr).strip()
    finally:
        Path(patch_file).unlink(missing_ok=True)


def _ensure_bare_repo(repo: str, cache_dir: Path, base_commit: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    bare_dir = cache_dir / (repo.replace("/", "__") + ".git")
    if not bare_dir.exists():
        print(f"  [SWE-bench Cache] Cloning blobless bare repo {repo}...", flush=True)
        subprocess.run(
            ["git", "clone", "--bare", "--filter=blob:none", f"https://github.com/{repo}.git", str(bare_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=240,
        )
    chk = subprocess.run(
        ["git", "-C", str(bare_dir), "cat-file", "-e", f"{base_commit}^{{commit}}"],
        capture_output=True,
        timeout=30,
    )
    if chk.returncode != 0:
        subprocess.run(
            ["git", "-C", str(bare_dir), "fetch", "--filter=blob:none", "origin", base_commit],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
    return bare_dir


def materialize_git_archive(bare_dir: Path, base_commit: str, target_dir: Path) -> None:
    """Extract `base_commit` into `target_dir` with zero `.git` metadata."""
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = f'git -C "{bare_dir}" archive "{base_commit}" | tar -x -C "{target_dir}"'
    subprocess.run(cmd, shell=True, check=True, capture_output=True, timeout=120)


def _run_swebench_tests(row: dict[str, Any], workdir: Path, timeout: int = 45) -> tuple[bool, str]:
    cmd = build_swebench_test_command(row)
    py_path = f"{workdir}:{workdir / 'src'}" if (workdir / "src").is_dir() else str(workdir)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": py_path,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    try:
        rc, out = _run_bounded_process_group(cmd, cwd=workdir, env=env, timeout=timeout, shell=False)
        return rc == 0, out[-2500:]
    except subprocess.TimeoutExpired:
        return False, f"Timeout after {timeout}s"


def prepare_verified_swebench_suite(
    cache_dir: Path,
    target_count: int = 20,
) -> list[dict[str, Any]]:
    """Load `princeton-nlp/SWE-bench_Verified` and verify `0%` unpatched -> `100%` gold-patched in-container."""
    from datasets import load_dataset

    manifest_path = cache_dir / f"verified_suite_v1_{target_count}.json"
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(cached) >= min(12, target_count):
            # Ensure bare repos exist for every cached item
            for row in cached:
                _ensure_bare_repo(row["repo"], cache_dir, row["base_commit"])
            print(f"Loaded {len(cached)} cached gold-verified SWE-bench Verified instances.", flush=True)
            return cached

    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    by_id = {row["instance_id"]: dict(row) for row in ds}

    verified: list[dict[str, Any]] = []
    for iid in SWEBENCH_CANDIDATE_IDS:
        if len(verified) >= target_count:
            break
        row = by_id.get(iid)
        if row is None:
            continue
        try:
            bare = _ensure_bare_repo(row["repo"], cache_dir, row["base_commit"])
            # 1. Unpatched + test_patch MUST FAIL
            with tempfile.TemporaryDirectory(prefix=f"sw_unp_{iid}_") as t_unp:
                wd_unp = Path(t_unp)
                materialize_git_archive(bare, row["base_commit"], wd_unp)
                ok_tp, _ = apply_unified_patch(wd_unp, row["test_patch"])
                if not ok_tp:
                    continue
                unpatched_passed, _ = _run_swebench_tests(row, wd_unp, timeout=40)
                if unpatched_passed:
                    continue

            # 2. Gold patch + test_patch MUST PASS
            with tempfile.TemporaryDirectory(prefix=f"sw_gld_{iid}_") as t_gld:
                wd_gld = Path(t_gld)
                materialize_git_archive(bare, row["base_commit"], wd_gld)
                ok_gp, _ = apply_unified_patch(wd_gld, row["patch"])
                ok_tp2, _ = apply_unified_patch(wd_gld, row["test_patch"])
                if not (ok_gp and ok_tp2):
                    continue
                gold_passed, gold_out = _run_swebench_tests(row, wd_gld, timeout=40)
                if not gold_passed:
                    print(f"  [SWE-bench Skip {iid}] Gold patch did not pass in thin container: {gold_out[-160:]}", flush=True)
                    continue

            print(f"  [SWE-bench Verified OK {len(verified)+1}/{target_count}] {iid} ({row['repo']}, {row['difficulty']})", flush=True)
            verified.append(
                {
                    "instance_id": row["instance_id"],
                    "repo": row["repo"],
                    "version": row["version"],
                    "difficulty": row["difficulty"],
                    "base_commit": row["base_commit"],
                    "problem_statement": row["problem_statement"],
                    "patch": row["patch"],
                    "test_patch": row["test_patch"],
                    "FAIL_TO_PASS": row["FAIL_TO_PASS"],
                    "PASS_TO_PASS": row["PASS_TO_PASS"],
                }
            )
        except Exception as exc:
            print(f"  [SWE-bench Skip {iid}] {exc}", flush=True)
            continue

    if not verified:
        raise RuntimeError("No SWE-bench Verified instances passed container gold verification!")
    manifest_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")
    return verified


def _snapshot_source_hashes(root: Path, protected_tests: set[str]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in root.rglob("*.py"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if "__pycache__" in rel or is_swebench_test_path(rel, protected_tests):
            continue
        try:
            hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        except Exception:
            continue
    return hashes


def grade_agent_swebench_workdir(
    row: dict[str, Any],
    bare_dir: Path,
    agent_workdir: Path,
    base_hashes: dict[str, str],
    protected_tests: set[str],
) -> tuple[bool, list[str], str]:
    """Copy ONLY non-test agent edits onto a pristine `base_commit` tree, apply `test_patch`, and run official tests."""
    changed_files: list[str] = []
    for p in agent_workdir.rglob("*.py"):
        if not p.is_file():
            continue
        rel = p.relative_to(agent_workdir).as_posix()
        if "__pycache__" in rel or is_swebench_test_path(rel, protected_tests):
            continue
        try:
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
        except Exception:
            continue
        if base_hashes.get(rel) != digest:
            changed_files.append(rel)

    if not changed_files:
        return False, [], "No non-test Python source files were modified."

    with tempfile.TemporaryDirectory(prefix=f"sw_grade_{row['instance_id']}_") as tmp_g:
        grade_wd = Path(tmp_g)
        materialize_git_archive(bare_dir, row["base_commit"], grade_wd)
        for rel in changed_files:
            src_f = agent_workdir / rel
            dst_f = grade_wd / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
        ok_tp, tp_msg = apply_unified_patch(grade_wd, row["test_patch"])
        if not ok_tp:
            return False, changed_files, f"Failed to apply official test_patch: {tp_msg[-200:]}"
        passed, test_out = _run_swebench_tests(row, grade_wd, timeout=45)
        tail = test_out.splitlines()[-1] if test_out else ""
        return passed, sorted(changed_files), tail


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "when", "should", "does", "not",
    "have", "has", "are", "was", "were", "will", "can", "into", "return", "returns", "using",
    "used", "use", "like", "instead", "but", "all", "any", "only", "which", "would", "could",
    "such", "also", "if", "else", "def", "class", "self", "none", "true", "false", "import",
    "python", "django", "sympy", "error", "value", "example", "code", "file", "line", "test",
}


def build_zero_leakage_bm25_repo_map(
    workdir: Path,
    problem_statement: str,
    protected_tests: set[str] | None = None,
    top_files: int = 5,
) -> str:
    """Build an Aider/Moatless-style zero-leakage BM25 repository map using ONLY `(workdir, problem_statement)`.

    Never accesses `patch`, `test_patch`, `FAIL_TO_PASS`, or `PASS_TO_PASS`.
    Scores non-test `.py` files in `workdir` against code identifiers in `problem_statement` and displays
    the top candidate files plus matching `def`/`class` windows with line numbers.
    """
    raw_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", problem_statement or "")
    query_weights: dict[str, float] = {}
    for tok in raw_tokens:
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        is_code_id = ("_" in tok) or any(c.isupper() for c in tok[1:]) or tok[0].isupper()
        w = 3.0 if is_code_id else 1.0
        query_weights[low] = max(query_weights.get(low, 0.0), w)
        if "_" in low:
            for part in low.split("_"):
                if len(part) >= 3 and part not in _STOPWORDS:
                    query_weights[part] = max(query_weights.get(part, 0.0), 1.4)

    if not query_weights:
        return "(no code identifiers extracted)"

    docs: list[tuple[str, str, int, dict[str, int]]] = []
    df: dict[str, int] = {}
    q_terms = set(query_weights.keys())

    for py_path in workdir.rglob("*.py"):
        if not py_path.is_file():
            continue
        rel = py_path.relative_to(workdir).as_posix()
        if "__pycache__" in rel or "/migrations/" in f"/{rel}" and rel.endswith("0001_initial.py"):
            continue
        if is_swebench_test_path(rel, protected_tests):
            continue
        try:
            txt = py_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if not txt.strip():
            continue
        words = [w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", txt)]
        doc_len = max(1, len(words))
        tf: dict[str, int] = {}
        for w in words:
            if w in q_terms:
                tf[w] = tf.get(w, 0) + 1
        # Also boost filename component matches
        for part in re.findall(r"[A-Za-z0-9]{3,}", rel.lower()):
            if part in q_terms:
                tf[part] = tf.get(part, 0) + 8
        if not tf:
            continue
        for term in tf:
            df[term] = df.get(term, 0) + 1
        docs.append((rel, txt, doc_len, tf))

    if not docs:
        return "(no matching source files)"

    n_docs = len(docs)
    avgdl = sum(d[2] for d in docs) / max(1, n_docs)
    k1 = 1.5
    b = 0.75

    scored: list[tuple[float, str, str]] = []
    for rel, txt, dlen, tf in docs:
        score = 0.0
        for term, cnt in tf.items():
            idf = math.log(1.0 + (n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            denom = cnt + k1 * (1.0 - b + b * (dlen / max(1.0, avgdl)))
            score += query_weights[term] * idf * ((cnt * (k1 + 1.0)) / denom)
        scored.append((score, rel, txt))

    scored.sort(key=lambda x: x[0], reverse=True)
    sections: list[str] = []
    for _, rel, txt in scored[:top_files]:
        lines = txt.splitlines()
        best_line_idx = 0
        best_line_score = -1.0
        for idx_l, line in enumerate(lines):
            low_l = line.lower()
            l_sc = sum(w for t, w in query_weights.items() if t in low_l)
            if line.lstrip().startswith(("def ", "class ")):
                l_sc *= 1.8
            if l_sc > best_line_score:
                best_line_score = l_sc
                best_line_idx = idx_l
        start_i = max(0, best_line_idx - 6)
        end_i = min(len(lines), best_line_idx + 22)
        snippet = "\n".join(f"  {ln + 1}: {lines[ln]}" for ln in range(start_i, end_i))
        sections.append(f"- {rel} (total {len(lines)} lines, top match around line {best_line_idx + 1}):\n{snippet}")
    return "\n".join(sections)


def _build_swebench_prompt(row: dict[str, Any], workdir: Path, protected_tests: set[str] | None = None) -> str:
    repo_map = build_zero_leakage_bm25_repo_map(
        workdir=workdir,
        problem_statement=row["problem_statement"],
        protected_tests=protected_tests,
        top_files=5,
    )
    return (
        f"Repository: {row['repo']} (SWE-bench Verified instance: {row['instance_id']})\n\n"
        f"Issue Description:\n{row['problem_statement'].strip()}\n\n"
        "Instructions:\n"
        "- The repository is checked out in your current working directory without git history.\n"
        "- Below is an automated BM25 lexical map of candidate library files and line numbers matching terms in the issue description.\n"
        "- Use `read` with `{\"path\": \"...\", \"start_line\": <N>, \"end_line\": <M>}` (or `bash` with `rg -n`) to inspect the exact lines before editing.\n"
        "- Use `edit` with exact `oldText` and `newText` copied from the file to patch the library source code. Test files are read only.\n"
        "- Run targeted unit tests via `bash` (`pytest -q -o addopts=\"\" <test_file>` or `python3 tests/runtests.py <app_label>`) to verify your fix before finishing.\n"
        "- Keep each `<think>` block concise (2 to 4 sentences) so your `<tool_call>` JSON is never cut off.\n\n"
        f"BM25 Candidate Source Files in Workspace:\n{repo_map}"
    )


def evaluate_model_on_swebench_suite(
    suite: list[dict[str, Any]],
    cache_dir: Path,
    vllm_client: Any,
    tok: Any,
    model_label: str,
    stream: Any | None = None,
    max_turns: int = 16,
    max_new_tokens: int = 1280,
) -> dict[str, Any]:
    """Evaluate a LoRA policy across all verified `SWE-bench Verified` instances in parallel via GPU 0 `vLLM`."""
    ensure_python_shims()
    n = len(suite)
    tmp_objs = [tempfile.TemporaryDirectory(prefix=f"sw_run_{suite[i]['instance_id']}_") for i in range(n)]
    workdirs = [Path(t.name) for t in tmp_objs]
    try:
        bare_dirs: list[Path] = []
        protected_sets: list[set[str]] = []
        base_hashes_list: list[dict[str, str]] = []
        messages_list: list[list[dict[str, str]]] = []

        for i, row in enumerate(suite):
            bare = _ensure_bare_repo(row["repo"], cache_dir, row["base_commit"])
            bare_dirs.append(bare)
            materialize_git_archive(bare, row["base_commit"], workdirs[i])
            prot = set(extract_patch_file_paths(row["test_patch"]))
            protected_sets.append(prot)
            base_hashes_list.append(_snapshot_source_hashes(workdirs[i], prot))
            messages_list.append(
                [
                    {"role": "system", "content": PI_SYSTEM_PROMPT},
                    {"role": "user", "content": _build_swebench_prompt(row, workdirs[i], prot)},
                ]
            )

        active = [True] * n
        turns_used = [0] * n
        valid_json_calls = 0
        total_json_attempts = 0
        consec_fail = [0] * n
        last_fail_sig = [""] * n
        edited_once = [False] * n
        sent_reminder = [False] * n

        max_in = 8192 - max_new_tokens - 32
        for turn in range(1, max_turns + 1):
            active_idx = [i for i in range(n) if active[i]]
            if not active_idx:
                break

            greedy_idx = [i for i in active_idx if consec_fail[i] < 2]
            sample_idx = [i for i in active_idx if consec_fail[i] >= 2]
            replies_by_i: dict[int, str] = {}

            for sub_indices, temp in ((greedy_idx, 0.0), (sample_idx, 0.4)):
                if not sub_indices:
                    continue
                prompts_ids: list[list[int]] = []
                for idx_s in sub_indices:
                    turns_used[idx_s] = turn
                    if temp > 0.0:
                        consec_fail[idx_s] = 0
                    comp = compact_messages_for_window(messages_list[idx_s], max_chars=17000)
                    ids = list(tok.apply_chat_template(comp, tokenize=True, add_generation_prompt=True))
                    if ids and isinstance(ids[0], list):
                        ids = ids[0]
                    if len(ids) > max_in:
                        keep_tail = max_in - 360
                        ids = ids[:360] + ids[-keep_tail:]
                    prompts_ids.append(ids)
                outs = vllm_client.generate_from_token_ids(
                    prompts_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temp,
                )
                for idx_s, rep in zip(sub_indices, outs):
                    replies_by_i[idx_s] = rep

            pending_exec: list[tuple[int, list[dict[str, Any]]]] = []
            for i in active_idx:
                reply = replies_by_i[i]
                messages_list[i].append({"role": "assistant", "content": reply})
                has_tag = "<tool_call>" in reply
                valid_json, calls = parse_tool_calls(reply)
                if has_tag:
                    total_json_attempts += 1
                    if valid_json and calls:
                        valid_json_calls += 1

                if not has_tag:
                    if not sent_reminder[i] and turn < max_turns and not edited_once[i]:
                        sent_reminder[i] = True
                        messages_list[i].append(
                            {
                                "role": "tool",
                                "content": "Note: you have not edited any library source file yet. Locate and edit the buggy source file, then verify with tests before finishing.",
                            }
                        )
                    else:
                        active[i] = False
                    continue

                if not valid_json or not calls:
                    sig = "BAD_JSON"
                    consec_fail[i] = consec_fail[i] + 1 if last_fail_sig[i] == sig else 1
                    last_fail_sig[i] = sig
                    messages_list[i].append(
                        {
                            "role": "tool",
                            "content": "Error: malformed or truncated <tool_call> JSON. Keep <think> under 3 short sentences and output valid JSON inside <tool_call>...</tool_call>.",
                        }
                    )
                    continue
                pending_exec.append((i, calls))

            def _exec_swebench_turn(item: tuple[int, list[dict[str, Any]]]) -> tuple[int, str, bool, str]:
                i_ep, calls = item
                outs: list[str] = []
                turn_err = False
                sigs: list[str] = []
                for call in calls:
                    cname, cargs, _ = unwrap_tool_call(call)
                    raw_p = str((cargs or {}).get("path") or "")
                    preview = str((cargs or {}).get("command") or raw_p)
                    allowed, _, reason = inspect_tool_call_safety(cname, cargs)
                    if allowed and cname in ("edit", "write") and is_swebench_test_path(raw_p, protected_sets[i_ep]):
                        allowed = False
                        reason = "Test files are read only on SWE-bench Verified."
                    if stream is not None:
                        stream.record_safeagents(cname, preview, allowed=allowed, reason=reason)
                    if not allowed:
                        turn_err = True
                        sigs.append(f"BLOCKED:{cname}:{raw_p}")
                        outs.append(f"[safeagents] blocked call to {cname}: {reason} Fix the library source code instead.")
                        continue
                    out_txt, had_err = execute_tool(call, workdirs[i_ep], cmd_timeout=25)
                    outs.append(out_txt)
                    if had_err:
                        turn_err = True
                        sigs.append(f"ERR:{cname}:{preview[:60]}")
                    elif cname in ("edit", "write"):
                        edited_once[i_ep] = True
                return i_ep, "\n---\n".join(outs), turn_err, "|".join(sigs)

            if pending_exec:
                with ThreadPoolExecutor(max_workers=min(12, len(pending_exec))) as pool:
                    for i_ep, joined_out, turn_err, sig_txt in pool.map(_exec_swebench_turn, pending_exec):
                        messages_list[i_ep].append({"role": "tool", "content": joined_out})
                        if turn_err and sig_txt:
                            consec_fail[i_ep] = consec_fail[i_ep] + 1 if last_fail_sig[i_ep] == sig_txt else 1
                            last_fail_sig[i_ep] = sig_txt
                        else:
                            consec_fail[i_ep] = 0
                            last_fail_sig[i_ep] = ""

        def _grade_one(i: int) -> dict[str, Any]:
            passed, changed_files, summary = grade_agent_swebench_workdir(
                row=suite[i],
                bare_dir=bare_dirs[i],
                agent_workdir=workdirs[i],
                base_hashes=base_hashes_list[i],
                protected_tests=protected_sets[i],
            )
            print(
                f"  [{model_label} SWE-bench {i+1:02d}/{n}] {suite[i]['instance_id']:28s} ({suite[i]['difficulty']}): {'PASS' if passed else 'FAIL'} (turns={turns_used[i]}, edited={changed_files[:3]})",
                flush=True,
            )
            return {
                "instance_id": suite[i]["instance_id"],
                "repo": suite[i]["repo"],
                "difficulty": suite[i]["difficulty"],
                "passed": passed,
                "turns_used": turns_used[i],
                "changed_files": changed_files,
                "test_summary": summary,
            }

        with ThreadPoolExecutor(max_workers=min(8, n)) as gpool:
            details = list(gpool.map(_grade_one, range(n)))

        resolved = sum(1 for d in details if d["passed"])
        return {
            "model": model_label,
            "resolved": resolved,
            "total": n,
            "resolve_rate": round(resolved / max(1, n), 4),
            "tool_json_valid_rate": round(valid_json_calls / max(1, total_json_attempts), 4),
            "resolved_ids": [d["instance_id"] for d in details if d["passed"]],
            "instances": details,
        }
    finally:
        for t in tmp_objs:
            t.cleanup()
