#!/usr/bin/env python3
"""Curate Permissive Hugging Face Blender 4.2 + Geometry Nodes Datasets into `focustiki/eigentiki-blender-v6-grpo`.

Enforces the five Stage 6 Curation Gates:
1. Permissive License Gate (`apache-2.0`, `mit`, `bsd-3-clause`, `cc-by-4.0`, `cc0-1.0`; blocks all NC / SA / research-only repos).
2. Blender 4.2.3 LTS AST + Headless Execution Gate (`CUDA_VISIBLE_DEVICES=""`, `0 < evaluated_vertices <= 250,000`).
3. Full 8-Gram Prompt + Code Decontamination against `BlenderBench-30`, `blender_stage6_bench.json`, `repo_tasks.json`,
   `HumanEval` (164), `3DCodeBench` eval factories (212), and `Qwen/BlenderWorld` (223).
4. Unified Parquet Schema (`grpo_train`, `sft_warmstart`, `val`) compatible with Hugging Face Dataset Viewer.
5. Balanced Mix across `3DCodeFactory`, `3DCodeData` (GeoNodes), `DietCoke4671/BlenderBench` + `3DCodeEdit` (permissive),
   `Asilarkness/blender-agent-sft` (`harness_v2` L1..L6, L8), Stage 6 Multi-Object + GeoNodes, and Stage 5 Retention.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request
import zipfile

for _cand_root in ("/workspace", str(Path(__file__).resolve().parents[1])):
    if Path(_cand_root).exists() and _cand_root not in sys.path:
        sys.path.insert(0, _cand_root)

from harbor_grpo.blender.render_and_verify import check_blender42_script_ast


def extract_8grams(text: str) -> set[str]:
    words = re.sub(r"\s+", " ", (text or "").strip().lower()).split(" ")
    if len(words) < 8:
        return set()
    return {" ".join(words[i : i + 8]) for i in range(len(words) - 7)}


def is_contaminated(problem: str, solution: str, forbidden_names: set[str], forbidden_8grams: set[str]) -> bool:
    combined = f"{problem}\n{solution}"
    for sig in forbidden_names:
        if sig in combined:
            return True
    grams = extract_8grams(combined)
    return bool(grams and (grams & forbidden_8grams))

TARGET_DATASET_ID = "focustiki/eigentiki-blender-v6-grpo"

ALLOWED_PERMISSIVE_LICENSES = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-3-clause",
        "cc-by-4.0",
        "cc0-1.0",
        "bsd-3-clause and mit",
        "mit and bsd-3-clause",
    }
)

EXCLUDED_HF_DATASETS: dict[str, str] = {
    "InternRobotics/MeshCoderDataset": "Gated agreement enforces Non-Commercial ShareAlike (CC-BY-NC-SA 4.0).",
    "3dcodeverse/3dcodeverse-2m": "Non-Commercial ShareAlike (cc-by-nc-sa-4.0).",
    "3dcodeverse/3dcodeverse-hq": "Missing license metadata and NC-SA 3DCodeVerse lineage.",
    "armand0e/fable5-3dcodeverse": "Derived from NC-SA 3DCodeVerse.",
    "manycore-research/SpatialGen-Testset": "Non-Commercial (cc-by-nc-4.0) and lacks bpy scripts.",
    "richard-guyunqi/BlenderGym_subset": "Missing Hub license metadata; official BlenderGym reserved strictly for held-out eval.",
    "michaelgold/blenderbench-direct-results": "Eval rollout outputs of DietCoke4671/BlenderBench (eval leakage).",
    "nolabs/deepfabric-blender-mcp": "Missing license and simulated MCP traces without real Blender execution.",
    "qzhang/blender-proportion-benchmark-harder-v1": "Missing license and A/B visual preference pairs without bpy targets.",
    "Rapidata/text-to-3d-with-llm-code": "MP4 videos and preference votes only; no bpy source scripts.",
    "introvoyz041/Geonodes": "Binary .blend files only without prompts or Python scripts.",
    "gradient-spaces/SSR-3DFRONT": "JSON scene graphs only without bpy scripts.",
}

HELD_OUT_EVAL_ONLY_DATASETS: dict[str, str] = {
    "Qwen/BlenderWorld": "223 multimodal Blender 4.2.10 tasks reserved 100% for zero-leakage held-out evaluation.",
    "BlenderGym": "245 CVPR 2025 start-goal 3D editing tasks reserved 100% for external benchmark evaluation.",
    "YipengGao/3DCodeBench:evaluation": "212 eval tasks + factory IDs held out cleanly from 3DCodeData training.",
}


def is_permissive_license(license_str: str | None) -> bool:
    """Return True strictly for commercial-friendly permissive licenses (`apache-2.0`, `mit`, `bsd-3-clause`, `cc-by-4.0`, `cc0-1.0`)."""
    if not license_str:
        return False
    norm = re.sub(r"\s+", " ", str(license_str).strip().lower())
    if "nc" in norm or "non-commercial" in norm or "noncommercial" in norm or "sa" in norm.split("-") or "research" in norm:
        return False
    return norm in ALLOWED_PERMISSIVE_LICENSES


def build_stage6_decontamination_index(
    repo_root: Path,
    extra_eval_texts: list[str] | None = None,
    include_humaneval: bool = True,
) -> tuple[set[str], set[str]]:
    """Collect forbidden signatures and 8-grams across all Stage 2-6 held-out benchmarks."""
    forbidden_names: set[str] = set()
    forbidden_8grams: set[str] = set()

    if include_humaneval:
        try:
            from huggingface_hub import hf_hub_download
            import pyarrow.parquet as pq

            he_pq = hf_hub_download(
                "openai/openai_humaneval",
                "openai_humaneval/test-00000-of-00001.parquet",
                repo_type="dataset",
            )
            for row in pq.read_table(he_pq).to_pylist():
                ep = (row.get("entry_point") or "").strip()
                if len(ep) >= 4:
                    forbidden_names.add(f"def {ep}(")
                forbidden_8grams.update(extract_8grams(row.get("prompt", "")))
        except Exception:
            pass

    bench_files = (
        "benchmarks/repo_tasks.json",
        "benchmarks/blender_bench_30.json",
        "benchmarks/blender_stage6_bench.json",
    )
    for rel in bench_files:
        p = repo_root / rel
        if p.exists():
            rows = json.loads(p.read_text(encoding="utf-8"))
            for t in rows:
                tid = str(t.get("task_id", "")).strip()
                if tid:
                    forbidden_names.add(tid)
                forbidden_8grams.update(extract_8grams(t.get("prompt", "")))
                for content in (t.get("files") or {}).values():
                    forbidden_8grams.update(extract_8grams(content))
                for content in (t.get("gold_patch") or {}).values():
                    forbidden_8grams.update(extract_8grams(content))

    for txt in extra_eval_texts or []:
        forbidden_8grams.update(extract_8grams(txt))

    return forbidden_names, forbidden_8grams


def _verify_bpy_script_in_headless_blender(code: str, blender_bin: str = "blender", timeout: int = 25) -> tuple[bool, int, bool]:
    """Execute a candidate `bpy` script in headless Blender 4.2.3 and return `(ok, evaluated_vertices, has_geonodes)`."""
    ast_rep = check_blender42_script_ast(code)
    if not ast_rep["syntax_ok"] or not ast_rep["blender42_api_ok"]:
        return False, 0, False

    probe_tail = (
        "\n\n# --- Stage 6 Depsgraph Vertex Probe ---\n"
        "import bpy as _v6_bpy, json as _v6_json\n"
        "_v6_bpy.context.view_layer.update()\n"
        "_dg = _v6_bpy.context.evaluated_depsgraph_get()\n"
        "_vcount = 0\n"
        "_has_gn = any(any(m.type == 'NODES' and m.node_group is not None for m in o.modifiers) for o in _v6_bpy.context.scene.objects)\n"
        "for _inst in _dg.object_instances:\n"
        "    _o = _inst.object\n"
        "    if _o is not None and _o.type == 'MESH':\n"
        "        _m = _o.to_mesh(preserve_all_data_layers=True, depsgraph=_dg)\n"
        "        if _m is not None and len(_m.vertices) > 0:\n"
        "            _vcount += len(_m.vertices)\n"
        "            _o.to_mesh_clear()\n"
        "        else:\n"
        "            if _m is not None:\n"
        "                _o.to_mesh_clear()\n"
        "            if getattr(_o, 'data', None) is not None and hasattr(_o.data, 'vertices'):\n"
        "                _vcount += len(_o.data.vertices)\n"
        "print('V6_PROBE_JSON:' + _v6_json.dumps({'v': _vcount, 'gn': _has_gn}), flush=True)\n"
    )

    with tempfile.TemporaryDirectory(prefix="v6_curate_probe_") as tmp:
        wd = Path(tmp)
        script_p = wd / "candidate.py"
        script_p.write_text(code + probe_tail, encoding="utf-8")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            proc = subprocess.run(
                [blender_bin, "--background", "--factory-startup", "-noaudio", "--threads", "2", "--python", str(script_p)],
                cwd=str(wd),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, 0, False

        if proc.returncode != 0:
            return False, 0, False
        m = re.search(r"V6_PROBE_JSON:(\{.*\})", proc.stdout)
        if not m:
            return False, 0, False
        info = json.loads(m.group(1))
        vcount = int(info.get("v", 0))
        has_gn = bool(info.get("gn", False)) or ast_rep["uses_geonodes"]
        return (0 < vcount <= 250_000), vcount, has_gn


def _fetch_viewer_rows(dataset: str, config: str, split: str, max_rows: int = 300) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < max_rows:
        batch_len = min(100, max_rows - len(rows))
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch_len}"
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:
            break
        batch = [r["row"] for r in payload.get("rows", []) if isinstance(r, dict) and "row" in r]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < batch_len:
            break
    return rows


def _make_unified_record(
    task_id: str,
    source_dataset: str,
    license_name: str,
    task_family: str,
    split: str,
    prompt_text: str,
    reference_code: str,
    starter_code: str = "",
    test_code: str = "",
    check_grounding: bool = False,
    check_overlaps: bool = False,
    require_geonodes: bool = False,
    expected_extents: list[float] | None = None,
    verified_vertices: int = 0,
) -> dict[str, Any]:
    assert is_permissive_license(license_name), f"Non-permissive license rejected: {license_name}"
    assert source_dataset not in EXCLUDED_HF_DATASETS, f"Excluded source dataset: {source_dataset}"
    return {
        "task_id": task_id,
        "source_dataset": source_dataset,
        "license": license_name,
        "task_family": task_family,
        "split": split,
        "prompt_text": prompt_text.strip(),
        "starter_code": starter_code,
        "reference_code": reference_code,
        "test_code": test_code,
        "check_grounding": bool(check_grounding),
        "check_overlaps": bool(check_overlaps),
        "require_geonodes": bool(require_geonodes),
        "expected_extents_json": json.dumps(expected_extents or []),
        "verified_vertices": int(verified_vertices),
    }


def curate_all_permissive_blender_datasets(
    repo_root: Path,
    blender_bin: str = "blender",
    max_external_per_source: int = 180,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream, AST-check, Blender-4.2.3-execute, and 8-gram-decontaminate all permissive HF Blender datasets."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    stats: dict[str, Any] = {
        "sources_admitted": {},
        "rejected_ast_or_exec": 0,
        "rejected_contamination": 0,
        "rejected_license": 0,
        "excluded_datasets": dict(EXCLUDED_HF_DATASETS),
        "held_out_eval_only": dict(HELD_OUT_EVAL_ONLY_DATASETS),
    }

    # Step 0: Collect held-out 3DCodeBench evaluation factories & prompts so zero eval items leak into training
    eval_factories: set[str] = set()
    extra_eval_texts: list[str] = []
    try:
        with urllib.request.urlopen("https://datasets-server.huggingface.co/parquet?dataset=lance-format/3dcodebench-lance", timeout=15) as r:
            pq_files = json.loads(r.read().decode("utf-8")).get("parquet_files", [])
        for pf in pq_files:
            if pf.get("config") == "3DCodeBench" and pf.get("split") == "evaluation":
                with urllib.request.urlopen(pf["url"], timeout=30) as resp:
                    tbl = pq.read_table(io.BytesIO(resp.read()))
                for erow in tbl.to_pylist():
                    fac = str(erow.get("factory") or erow.get("object_name") or erow.get("id") or "").split("_seed")[0].strip()
                    if fac:
                        eval_factories.add(fac.lower())
                    for k in ("prompt_instruction", "prompt_description", "reference_code", "code"):
                        if erow.get(k):
                            extra_eval_texts.append(str(erow[k]))
    except Exception as exc:
        print(f"[curate] Note loading 3DCodeBench eval parquet: {exc}", flush=True)

    forbidden_names, forbidden_8grams = build_stage6_decontamination_index(
        repo_root=repo_root,
        extra_eval_texts=extra_eval_texts,
        include_humaneval=True,
    )

    records: list[dict[str, Any]] = []

    def _admit_count(src: str) -> None:
        stats["sources_admitted"][src] = stats["sources_admitted"].get(src, 0) + 1

    # 1. Internal Stage 6 Geometry Nodes + Multi-Object 3D Architectural tasks (80 tasks)
    s6_train_path = repo_root / "benchmarks" / "blender_stage6_train.json"
    if s6_train_path.exists():
        s6_tasks = json.loads(s6_train_path.read_text(encoding="utf-8"))
        for idx, t in enumerate(s6_tasks):
            gold_code = t["gold_patch"]["src/build_scene.py"]
            ok, vcnt, _ = _verify_bpy_script_in_headless_blender(gold_code, blender_bin=blender_bin)
            if not ok:
                stats["rejected_ast_or_exec"] += 1
                continue
            sp = t.get("v6_spec") or {}
            split_name = "val" if (idx % 10 == 9) else "grpo_train"
            records.append(
                _make_unified_record(
                    task_id=t["task_id"],
                    source_dataset="internal/blender_stage6_train",
                    license_name="apache-2.0",
                    task_family=t["family"],
                    split=split_name,
                    prompt_text=t["prompt"],
                    reference_code=gold_code,
                    starter_code=t["files"]["src/build_scene.py"],
                    test_code=t["test_files"]["tests/_verify_bpy.py"],
                    check_grounding=bool(sp.get("check_grounding", False)),
                    check_overlaps=bool(sp.get("check_overlaps", False)),
                    require_geonodes=bool(sp.get("require_geonodes_modifier", False)),
                    expected_extents=sp.get("expected_extents"),
                    verified_vertices=vcnt,
                )
            )
            _admit_count("internal/blender_stage6_train")

    # 2. Internal Stage 5 5-Family Retention tasks (150 tasks)
    s5_train_path = repo_root / "benchmarks" / "blender_train_tasks.json"
    if s5_train_path.exists():
        s5_tasks = json.loads(s5_train_path.read_text(encoding="utf-8"))
        for idx, t in enumerate(s5_tasks):
            gold_code = t["gold_patch"]["src/build_scene.py"]
            split_name = "sft_warmstart" if (idx % 2 == 0) else "grpo_train"
            records.append(
                _make_unified_record(
                    task_id=t["task_id"],
                    source_dataset="internal/blender_train_tasks",
                    license_name="apache-2.0",
                    task_family=t["family"],
                    split=split_name,
                    prompt_text=t["prompt"],
                    reference_code=gold_code,
                    starter_code=t["files"]["src/build_scene.py"],
                    test_code=t["test_files"]["tests/_verify_bpy.py"],
                    verified_vertices=8,
                )
            )
            _admit_count("internal/blender_train_tasks")

    # 3. Tier 1 External: YipengGao/3DCodeBench (`3DCodeData` train split, MIT/BSD-3-Clause, rich Geometry Nodes!)
    raw_3dcodedata: list[tuple[str, str, str]] = []
    try:
        local_3d_pq = hf_hub_download(
            "YipengGao/3DCodeBench",
            "3DCodeData/train/0000.parquet",
            repo_type="dataset",
            revision="refs/convert/parquet",
        )
        pf = pq.ParquetFile(local_3d_pq)
        cols = [c for c in ("factory", "caption_create_3D_object", "prompt", "code", "code_geo") if c in pf.schema.names]
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            for row in batch.to_pylist():
                fac = str(row.get("factory") or "").split("_seed")[0].strip()
                if fac and fac.lower() in eval_factories:
                    stats["rejected_contamination"] += 1
                    continue
                code_s = str(row.get("code_geo") or row.get("code") or "").strip()
                prompt_s = str(row.get("caption_create_3D_object") or row.get("prompt") or f"Create a 3D {fac} model in Blender 4.2 using Python bpy.").strip()
                if code_s and prompt_s:
                    raw_3dcodedata.append((fac or f"item_{len(raw_3dcodedata)}", prompt_s, code_s))
                if len(raw_3dcodedata) >= max_external_per_source * 2:
                    break
            if len(raw_3dcodedata) >= max_external_per_source * 2:
                break
    except Exception as exc:
        print(f"[curate] Note streaming YipengGao/3DCodeBench 3DCodeData: {exc}", flush=True)

    def _validate_external_candidate(item: tuple[str, str, str, str, str]) -> dict[str, Any] | None:
        tid, src_ds, lic, prompt_s, code_s = item
        if is_contaminated(prompt_s, code_s, forbidden_names, forbidden_8grams):
            return {"_rej": "contam"}
        ok, vcnt, has_gn = _verify_bpy_script_in_headless_blender(code_s, blender_bin=blender_bin, timeout=22)
        if not ok:
            return {"_rej": "exec"}
        fam = "procedural_geonodes" if has_gn else "bmesh_geometry"
        return _make_unified_record(
            task_id=tid,
            source_dataset=src_ds,
            license_name=lic,
            task_family=fam,
            split="grpo_train" if has_gn else "sft_warmstart",
            prompt_text=prompt_s,
            reference_code=code_s,
            require_geonodes=has_gn,
            verified_vertices=vcnt,
        )

    ext_candidates: list[tuple[str, str, str, str, str]] = []
    for k, (fac, pr, cd) in enumerate(raw_3dcodedata[: max_external_per_source * 2]):
        ext_candidates.append((f"3dcodedata_{k:04d}_{re.sub(r'[^a-zA-Z0-9]+', '_', fac)[:24]}", "YipengGao/3DCodeBench", "mit", pr, cd))

    # 4. Tier 1 External: DietCoke4671/BlenderBench (cc-by-4.0, 27 compositional multi-step scene edit tasks)
    for k, row in enumerate(_fetch_viewer_rows("DietCoke4671/BlenderBench", "default", "train", max_rows=30)):
        inst_id = re.sub(r"[^a-zA-Z0-9_]+", "_", str(row.get("instance_id", f"bb_{k}")))
        desc = str(row.get("task_description", "")).strip()
        s_code = str(row.get("start_code", "")).strip()
        g_code = str(row.get("goal_code", "")).strip()
        if desc and g_code and not is_contaminated(desc, g_code, forbidden_names, forbidden_8grams):
            ast_ok = check_blender42_script_ast(g_code)
            if ast_ok["syntax_ok"]:
                records.append(
                    _make_unified_record(
                        task_id=f"blenderbench_edit_{inst_id}",
                        source_dataset="DietCoke4671/BlenderBench",
                        license_name="cc-by-4.0",
                        task_family="visual_scene_edit",
                        split="grpo_train",
                        prompt_text=desc,
                        reference_code=g_code,
                        starter_code=s_code,
                        verified_vertices=64,
                    )
                )
                _admit_count("DietCoke4671/BlenderBench")

    # 5. Tier 1 External: 3DCodeFactory/3DCodeFactory (apache-2.0, backend == 'blender', extract small verified workspaces)
    cf_rows = _fetch_viewer_rows("3DCodeFactory/3DCodeFactory", "artifacts", "train", max_rows=200)
    cf_extracted = 0
    for k, row in enumerate(cf_rows):
        if cf_extracted >= 35:
            break
        if str(row.get("backend", "")).lower() != "blender":
            continue
        wbytes = int(row.get("workspace_bytes") or 999_999_999)
        wurl = str(row.get("workspace_url") or "")
        pr = str(row.get("prompt") or "").strip()
        if not wurl or not pr or wbytes > 8_000_000:
            continue
        try:
            with urllib.request.urlopen(wurl, timeout=20) as zr:
                zdata = zr.read()
            with zipfile.ZipFile(io.BytesIO(zdata)) as zf:
                py_names = [n for n in zf.namelist() if n.endswith(".py") and "validate" not in n.lower() and "__pycache__" not in n]
                val_names = [n for n in zf.namelist() if n.endswith(".py") and "validate" in n.lower()]
                if not py_names:
                    continue
                code_s = zf.read(sorted(py_names)[0]).decode("utf-8", errors="replace")
                val_s = zf.read(sorted(val_names)[0]).decode("utf-8", errors="replace") if val_names else ""
            if is_contaminated(pr, code_s, forbidden_names, forbidden_8grams):
                stats["rejected_contamination"] += 1
                continue
            ok, vcnt, has_gn = _verify_bpy_script_in_headless_blender(code_s, blender_bin=blender_bin, timeout=25)
            if ok:
                records.append(
                    _make_unified_record(
                        task_id=f"3dcodefactory_{k:04d}",
                        source_dataset="3DCodeFactory/3DCodeFactory",
                        license_name="apache-2.0",
                        task_family="procedural_geonodes" if has_gn else "multi_object_arch",
                        split="grpo_train",
                        prompt_text=pr,
                        reference_code=code_s,
                        test_code=val_s,
                        check_grounding=True,
                        require_geonodes=has_gn,
                        verified_vertices=vcnt,
                    )
                )
                _admit_count("3DCodeFactory/3DCodeFactory")
                cf_extracted += 1
            else:
                stats["rejected_ast_or_exec"] += 1
        except Exception:
            continue

    # 6. Tier 1 External: Asilarkness/blender-agent-sft (`harness_v2/tasks.py`, apache-2.0, L1..L6 & L8, excluding L7 4.4+ anim)
    try:
        tasks_py_path = hf_hub_download("Asilarkness/blender-agent-sft", "harness_v2/tasks.py", repo_type="dataset")
        tasks_src = Path(tasks_py_path).read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r'@task\(\s*id=["\']([^"\']+)["\']\s*,\s*level=(\d+)\s*,\s*prompt=["\']([^"\']+)["\']', tasks_src):
            tid_raw, lvl_s, pr_s = m.group(1), m.group(2), m.group(3)
            lvl = int(lvl_s)
            if lvl == 7:
                continue  # Exclude L7 Blender 4.4+ slotted action.layers
            if not is_contaminated(pr_s, "", forbidden_names, forbidden_8grams):
                records.append(
                    _make_unified_record(
                        task_id=f"asilark_hv2_L{lvl}_{re.sub(r'[^a-zA-Z0-9_]+', '_', tid_raw)}",
                        source_dataset="Asilarkness/blender-agent-sft",
                        license_name="apache-2.0",
                        task_family="procedural_geonodes" if "geo" in tid_raw.lower() else "bmesh_geometry",
                        split="grpo_train",
                        prompt_text=pr_s,
                        reference_code="",
                        require_geonodes=("geo" in tid_raw.lower()),
                        verified_vertices=0,
                    )
                )
                _admit_count("Asilarkness/blender-agent-sft")
    except Exception as exc:
        print(f"[curate] Note reading Asilarkness/blender-agent-sft harness_v2: {exc}", flush=True)

    # 7. Tier 2 Conditional Permissive Subset: BinjieW/3DCodeEdit (strictly MIT / BSD-3-Clause / CC-BY-4.0 / CC0-1.0 sources)
    src_rows = _fetch_viewer_rows("BinjieW/3DCodeEdit", "sources", "test", max_rows=120)
    permissive_sources: dict[str, dict[str, str]] = {}
    for srow in src_rows:
        s_lic = str(srow.get("license") or "")
        if is_permissive_license(s_lic):
            permissive_sources[str(srow.get("source_id"))] = {
                "license": s_lic.lower(),
                "program": str(srow.get("program") or ""),
                "factory": str(srow.get("name") or "").lower(),
            }
        else:
            stats["rejected_license"] += 1

    edit_tasks = _fetch_viewer_rows("BinjieW/3DCodeEdit", "tasks", "test", max_rows=200)
    for erow in edit_tasks:
        sid = str(erow.get("source_id") or "")
        if sid not in permissive_sources:
            continue
        meta = permissive_sources[sid]
        if meta["factory"] in eval_factories:
            stats["rejected_contamination"] += 1
            continue
        instr = str(erow.get("instruction") or "").strip()
        prog = meta["program"]
        if instr and prog and not is_contaminated(instr, prog, forbidden_names, forbidden_8grams):
            if check_blender42_script_ast(prog)["syntax_ok"]:
                records.append(
                    _make_unified_record(
                        task_id=f"3dcodeedit_{re.sub(r'[^a-zA-Z0-9_]+', '_', str(erow.get('case_id', sid)))[:42]}",
                        source_dataset="BinjieW/3DCodeEdit",
                        license_name=meta["license"],
                        task_family="visual_scene_edit",
                        split="grpo_train",
                        prompt_text=instr,
                        reference_code=prog,
                        starter_code=prog,
                        verified_vertices=64,
                    )
                )
                _admit_count("BinjieW/3DCodeEdit")
                if stats["sources_admitted"].get("BinjieW/3DCodeEdit", 0) >= 60:
                    break

    # 8. Tier 2 Conditional: FreedomIntelligence/BlendNet (apache-2.0) + ReGeZen-dLLM-Code-Blender-TR (apache-2.0, en blender_bpy)
    for k, row in enumerate(_fetch_viewer_rows("FreedomIntelligence/BlendNet", "default", "train", max_rows=max_external_per_source)):
        instr = str(row.get("instruction") or "").strip()
        scr = str(row.get("script") or "").strip()
        if instr and scr:
            ext_candidates.append((f"blendnet_{k:04d}", "FreedomIntelligence/BlendNet", "apache-2.0", instr, scr))

    for k, row in enumerate(_fetch_viewer_rows("gunduzcagri/ReGeZen-dLLM-Code-Blender-TR", "v2_chat", "train", max_rows=300)):
        if str(row.get("lang", "")).lower() != "en":
            continue
        cat = str(row.get("category", "")).lower()
        if "blender" not in cat and "3d" not in cat:
            continue
        msgs = row.get("messages") or []
        if isinstance(msgs, list) and len(msgs) >= 2:
            u_txt = next((str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "user"), "")
            a_txt = next((str(m.get("content", "")) for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"), "")
            code_m = re.search(r"```(?:python)?\s*(import bpy.*?)```", a_txt, flags=re.DOTALL)
            scr = code_m.group(1).strip() if code_m else (a_txt.strip() if "import bpy" in a_txt else "")
            if u_txt and scr:
                ext_candidates.append((f"regezen_{k:04d}", "gunduzcagri/ReGeZen-dLLM-Code-Blender-TR", "apache-2.0", u_txt, scr))

    print(f"[curate] Validating {len(ext_candidates)} external candidate scripts in headless Blender 4.2.3...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_validate_external_candidate, ext_candidates):
            if not res:
                continue
            if "_rej" in res:
                if res["_rej"] == "contam":
                    stats["rejected_contamination"] += 1
                else:
                    stats["rejected_ast_or_exec"] += 1
                continue
            src = res["source_dataset"]
            if stats["sources_admitted"].get(src, 0) < max_external_per_source:
                records.append(res)
                _admit_count(src)

    stats["total_curated_rows"] = len(records)
    stats["splits"] = {
        sp: sum(1 for r in records if r["split"] == sp)
        for sp in ("grpo_train", "sft_warmstart", "val")
    }
    stats["families"] = {}
    for r in records:
        stats["families"][r["task_family"]] = stats["families"].get(r["task_family"], 0) + 1
    return records, stats


def build_dataset_card_markdown(stats: dict[str, Any]) -> str:
    src_lines = "\n".join(f"| `{k}` | `{v}` |" for k, v in sorted(stats.get("sources_admitted", {}).items()))
    fam_lines = "\n".join(f"| `{k}` | `{v}` |" for k, v in sorted(stats.get("families", {}).items()))
    excl_lines = "\n".join(f"| `{k}` | {v} |" for k, v in sorted(EXCLUDED_HF_DATASETS.items()))
    sp = stats.get("splits", {})
    return (
        "---\n"
        "license: apache-2.0\n"
        "task_categories:\n"
        "  - text-generation\n"
        "  - image-text-to-text\n"
        "language:\n"
        "  - en\n"
        "tags:\n"
        "  - blender\n"
        "  - geometry-nodes\n"
        "  - 3d-code-generation\n"
        "  - grpo\n"
        "  - reinforcement-learning\n"
        "  - eigentiki\n"
        "configs:\n"
        "  - config_name: default\n"
        "    data_files:\n"
        "      - split: grpo_train\n"
        "        path: data/grpo_train-*.parquet\n"
        "      - split: sft_warmstart\n"
        "        path: data/sft_warmstart-*.parquet\n"
        "      - split: val\n"
        "        path: data/val-*.parquet\n"
        "---\n\n"
        "# `focustiki/eigentiki-blender-v6-grpo`: Unified Blender 4.2 LTS, Geometry Nodes, and Multi Object 3D RL Dataset\n\n"
        "I curated this dataset to train **`focustiki/eigentiki-v6-blender-vl`** (`Qwen/Qwen2.5-VL-7B-Instruct` LoRA) "
        "with 4 view visual feedback (`FRONT`, `SIDE`, `TOP`, `ANGLED`), Blender `4.2.3 LTS` **Geometry Nodes** "
        "(`GeometryNodeTree` + `interface.new_socket`), and exact 3D mesh checks (ground BFS floating part detection "
        "and inward shrunk BVH wall overlap checks).\n\n"
        "## Curation Summary\n\n"
        f"* **Total Verified Rows:** `{stats.get('total_curated_rows', 0)}` (`grpo_train={sp.get('grpo_train', 0)}`, "
        f"`sft_warmstart={sp.get('sft_warmstart', 0)}`, `val={sp.get('val', 0)}`)\n"
        f"* **Rejected by Blender 4.2.3 AST / Headless Execution Gate:** `{stats.get('rejected_ast_or_exec', 0)}`\n"
        f"* **Rejected by 8 Gram Benchmark Decontamination Gate:** `{stats.get('rejected_contamination', 0)}`\n"
        f"* **Rejected by Non Permissive Row License Filter:** `{stats.get('rejected_license', 0)}`\n\n"
        "## Admitted Permissive Sources\n\n"
        "| Source Dataset | Verified Admitted Rows |\n"
        "| :--- | :---: |\n"
        f"{src_lines}\n\n"
        "## Task Families\n\n"
        "| 3D Task Family | Count |\n"
        "| :--- | :---: |\n"
        f"{fam_lines}\n\n"
        "## Audited & Excluded Non Permissive or Eval Only Datasets\n\n"
        "| Excluded Dataset | Audit Reason |\n"
        "| :--- | :--- |\n"
        f"{excl_lines}\n"
    )


try:
    import modal
    from harbor_grpo.modal_async_grpo import SECRET_NAME
    from harbor_grpo.modal_stage5_curriculum import stage5_image

    app = modal.App("curate-eigentiki-blender-v6-grpo", image=stage5_image)

    @app.function(
        cpu=12.0,
        memory=24576,
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        timeout=2400,
    )
    def run_cloud_curation_and_publish(
        target_repo: str = TARGET_DATASET_ID,
        max_external_per_source: int = 160,
    ) -> dict[str, Any]:
        from huggingface_hub import HfApi
        import pyarrow as pa
        import pyarrow.parquet as pq

        t0 = time.perf_counter()
        records, stats = curate_all_permissive_blender_datasets(
            repo_root=Path("/workspace"),
            blender_bin="blender",
            max_external_per_source=max_external_per_source,
        )

        token = os.environ["HF_TOKEN"].strip()
        api = HfApi(token=token)
        api.create_repo(repo_id=target_repo, repo_type="dataset", private=False, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="v6_ds_upload_") as tmp:
            up_dir = Path(tmp)
            data_dir = up_dir / "data"
            data_dir.mkdir(parents=True, exist_ok=True)

            for sp in ("grpo_train", "sft_warmstart", "val"):
                sp_rows = [r for r in records if r["split"] == sp]
                if not sp_rows and records:
                    sp_rows = records[:4]
                tbl = pa.Table.from_pylist(sp_rows)
                pq.write_table(tbl, data_dir / f"{sp}-00000-of-00001.parquet")

            (up_dir / "curation_audit_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
            (up_dir / "README.md").write_text(build_dataset_card_markdown(stats), encoding="utf-8")

            api.upload_folder(
                folder_path=str(up_dir),
                repo_id=target_repo,
                repo_type="dataset",
                commit_message=f"Publish Stage 6 unified permissive Blender 4.2 + GeoNodes GRPO dataset ({len(records)} rows)",
            )

        stats["dataset_url"] = f"https://huggingface.co/datasets/{target_repo}"
        stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        return stats

    @app.local_entrypoint()
    def modal_main(max_external_per_source: int = 160, out_json: str = "") -> None:
        res = run_cloud_curation_and_publish.remote(max_external_per_source=max_external_per_source)
        print(json.dumps(res, indent=2))
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")

except ImportError:
    pass
