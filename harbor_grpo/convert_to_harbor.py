#!/usr/bin/env python3
"""Convert SWE and Headless Blender 4.2 LTS tasks into OpenEnv / Harbor task bundles.

Each Harbor bundle under `harbor_grpo/bundles/<split>/<task_id>/` contains:
- `task.toml`: Harbor metadata (timeout, image tier, domain, verifier entrypoint).
- `instruction.md`: Task prompt + explicit up-front workspace file tree (matching R1 Fix 3).
- `Dockerfile`: Reproducible sandbox image definition (Python SWE or Headless Blender 4.2 LTS).
- `workspace/`: Initial buggy repository files.
- `tests/`: Read-only authoritative verifier (`pytest` / headless Blender `bpy` checks).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def format_harbor_instruction(task: dict) -> str:
    all_paths = sorted(list(task.get("files", {}).keys()) + list(task.get("test_files", {}).keys()))
    listing = "\n".join(f"- {p}" for p in all_paths) if all_paths else "(none)"
    return (
        task["prompt"].strip()
        + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
        "Files under tests/ are read only; fix the implementation code in src/ and run pytest to verify.\n\n"
        f"Files in working directory:\n{listing}\n"
    )


def write_harbor_bundle(task: dict, out_dir: Path) -> Path:
    bundle = out_dir / task["task_id"]
    bundle.mkdir(parents=True, exist_ok=True)
    domain = task.get("domain", "python_swe")
    is_blender = domain == "blender_bpy"

    base_image = "eigentiki/blender-harbor:4.2-lts" if is_blender else "python:3.11-slim"
    timeout_sec = 180 if is_blender else 90

    toml_body = (
        f'id = "{task["task_id"]}"\n'
        f'domain = "{domain}"\n'
        f'family = "{task.get("family", "swe_bugfix")}"\n'
        f'timeout_seconds = {timeout_sec}\n'
        'verifier_command = "pytest -q -p no:cacheprovider /tests"\n'
    )
    (bundle / "task.toml").write_text(toml_body, encoding="utf-8")
    (bundle / "instruction.md").write_text(format_harbor_instruction(task), encoding="utf-8")

    dockerfile_lines = [
        f"FROM {base_image}",
        "WORKDIR /workspace",
    ]
    if not is_blender:
        dockerfile_lines.append("RUN pip install --no-cache-dir pytest")
    dockerfile_lines.append("COPY workspace/ /workspace/")
    (bundle / "Dockerfile").write_text("\n".join(dockerfile_lines) + "\n", encoding="utf-8")

    ws_dir = bundle / "workspace"
    for rel, content in task["files"].items():
        fp = ws_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")

    tst_dir = bundle / "tests"
    for rel, content in task["test_files"].items():
        clean_rel = rel[len("tests/"):] if rel.startswith("tests/") else rel
        fp = tst_dir / clean_rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")

    return bundle


def convert_task_file(json_path: Path, out_dir: Path, limit: int | None = None) -> int:
    tasks = json.loads(json_path.read_text(encoding="utf-8"))
    if limit is not None:
        tasks = tasks[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        write_harbor_bundle(t, out_dir)
    return len(tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SWE and Blender JSON tasks as Harbor bundles.")
    parser.add_argument("--out-root", default="harbor_grpo/bundles")
    parser.add_argument("--limit-per-split", type=int, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_root = repo_root / args.out_root

    counts = {}
    for split_name, fname in [
        ("swe_train", "practice_repo_tasks.json"),
        ("swe_dev", "dev_repo_tasks.json"),
        ("blender_train", "blender_train_tasks.json"),
        ("blender_bench_30", "blender_bench_30.json"),
    ]:
        src = repo_root / "benchmarks" / fname
        if src.exists():
            counts[split_name] = convert_task_file(src, out_root / split_name, limit=args.limit_per_split)

    manifest = out_root / "manifest.json"
    manifest.write_text(json.dumps({"bundle_counts": counts}, indent=2), encoding="utf-8")
    print("Exported Harbor bundles:", json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
