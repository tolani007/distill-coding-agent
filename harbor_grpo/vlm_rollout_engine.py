#!/usr/bin/env python3
"""Stage 6 Multi-Turn 4-View Visual Rollout Engine and Anti-Reward-Hacking 3D + VLM Judge Scorer.

Implements the researched optimal turn budget (3 visual build-render-critique turns inside a hard 8-turn tool cap):
1. Turn 1: Build scene -> execute headless Blender 4.2.3 -> attach `render_grid_4view.png` (`512x512` 2x2 grid) +
   deterministic 3D diagnostics (`floating_count`, `overlap_count`, `world_extents`, `geonodes_ok`) into `<tool_response>`.
2. Turn 2 & Turn 3: Native VLM (`Qwen2.5-VL-7B-Instruct`) inspects all 4 camera angles + 3D mesh numbers to repair
   floating parts, wall collisions, Geometry Nodes wiring, lighting, or proportions.
3. Turns 4..8: Text-only recovery headroom for syntax or `oldText` edits (capping total vision frames at `<= 3`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request

for _cand_root in ("/workspace", str(Path(__file__).resolve().parents[1])):
    if Path(_cand_root).exists() and _cand_root not in sys.path:
        sys.path.insert(0, _cand_root)

from harbor_grpo.atif_eigentiki import inspect_tool_call_safety
from harbor_grpo.blender.render_and_verify import (
    check_blender42_script_ast,
    invoke_headless_render_and_verify,
)
from harbor_grpo.vlm_processor import V6_SYSTEM_PROMPT
from scripts.run_repo_benchmark import (
    PI_SYSTEM_PROMPT,
    ensure_python_shims,
    execute_tool,
    list_workdir_files,
    materialize_repo,
    parse_tool_calls,
    run_authoritative_pytest,
    unwrap_tool_call,
)

# Bound concurrent Cycles CPU 4-view renders across parallel rollout threads so vCPUs never thrash
_RENDER_SEMAPHORE = threading.Semaphore(6)


class VllmVlmRolloutClient:
    """HTTP client talking to GPU 0 `vllm_vlm_lora_worker.py` (`/generate_vlm` and `/judge_4view`)."""

    def __init__(self, base_url: str = "http://127.0.0.1:18086", timeout: int = 360):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def wait_until_ready(self, max_wait_sec: int = 420) -> dict[str, Any]:
        t0 = time.monotonic()
        while time.monotonic() - t0 < max_wait_sec:
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=5) as resp:
                    if resp.status == 200:
                        return json.loads(resp.read().decode("utf-8"))
            except Exception:
                time.sleep(2.0)
        raise TimeoutError(f"vllm_vlm_lora_worker at {self.base_url} did not become ready within {max_wait_sec}s")

    def generate_vlm_batch(
        self,
        conversations: list[list[dict[str, Any]]],
        max_tokens: int = 1280,
        temperature: float = 0.0,
        lora_id: int = 0,
        lora_path: str = "",
        max_visual_turns: int = 3,
    ) -> list[str]:
        payload = json.dumps(
            {
                "conversations": conversations,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "lora_id": lora_id,
                "lora_path": lora_path,
                "max_visual_turns": max_visual_turns,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/generate_vlm",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return list(data.get("replies", []))

    def judge_4view_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not items:
            return []
        payload = json.dumps({"items": items}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/judge_4view",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return list(data.get("judgments", []))


def compute_v6_visual_3d_reward(
    passed: bool,
    safeagents_blocked: bool,
    verify_report: dict[str, Any] | None,
    ast_report: dict[str, Any] | None,
    vlm_judge_score: float = 0.0,
    turns_used: int = 4,
    requires_geonodes: bool = False,
) -> float:
    """Compute Stage 6 anti-reward-hacking 3D + VLM visual reward in `[0.0, 1.55]`.

    - Any `safeagents` violation receives `0.0` unconditionally.
    - Authoritative `passed == True` receives `1.0 + 0.30 * R_mesh_perfect + 0.15 * R_vlm + 0.10 * R_efficiency`.
    - `passed == False` receives at most `0.30` structural progress shaping strictly gated behind clean AST,
      positive evaluated vertex count, and target GeoNodes/object compliance (`0.0` VLM bonus on failed scenes).
    """
    if safeagents_blocked:
        return 0.0

    vrep = verify_report or {}
    arep = ast_report or {}
    vlm_clamped = min(1.0, max(0.0, float(vlm_judge_score)))

    if passed:
        mesh_checks = [
            int(vrep.get("floating_count", 0)) == 0,
            int(vrep.get("overlap_count", 0)) == 0,
            bool(vrep.get("proportions_ok", True)),
            bool(vrep.get("glb_ok", True)),
            bool(vrep.get("geonodes_ok", True)),
        ]
        r_mesh_perfect = sum(1.0 for ok in mesh_checks if ok) / len(mesh_checks)
        r_eff = 1.0 if turns_used <= 4 else (0.5 if turns_used <= 6 else 0.2)
        return round(1.0 + 0.30 * r_mesh_perfect + 0.15 * vlm_clamped + 0.10 * r_eff, 4)

    # Failed authoritative pytest: strict anti-hacking structural gate (never rewards an unrelated trivial cube with VLM points)
    score = 0.0
    clean_exec = bool(arep.get("syntax_ok")) and bool(arep.get("blender42_api_ok")) and int(vrep.get("total_vertices", 0)) > 0
    if not clean_exec:
        return 0.0
    score += 0.10

    struct_ok = bool(vrep.get("geonodes_ok", False)) if requires_geonodes else (int(vrep.get("total_vertices", 0)) >= 8)
    if requires_geonodes and not bool(vrep.get("has_geonodes_modifier", False)):
        struct_ok = False
    if not struct_ok:
        return round(score, 4)
    score += 0.10

    if int(vrep.get("floating_count", 1)) == 0 and int(vrep.get("overlap_count", 1)) == 0:
        score += 0.10
    return round(score, 4)


def format_v6_diagnostic_observation(vrep: dict[str, Any]) -> str:
    """Format concise 4-view + deterministic 3D mesh telemetry appended to `<tool_response>`."""
    if not vrep.get("render_grid_path"):
        err = vrep.get("error", "no output.blend rendered yet")
        return f"[Stage 6 3D Check] 4-view render not produced ({err})."
    return (
        "[Stage 6 4-View 2x2 Render Grid Attached: FRONT (top-left), SIDE (top-right), TOP (bottom-left), ANGLED (bottom-right)]\n"
        f"[3D Mesh Diagnostics] vertices={vrep.get('total_vertices', 0)} | instances={vrep.get('object_instance_count', 0)} | "
        f"world_extents={vrep.get('world_extents', [0, 0, 0])} | floating_count={vrep.get('floating_count', 0)} "
        f"(floating={vrep.get('floating_names', [])[:4]}) | overlap_count={vrep.get('overlap_count', 0)} "
        f"(overlaps={vrep.get('overlapping_pairs', [])[:3]}) | proportions_ok={vrep.get('proportions_ok', True)} | "
        f"geonodes_ok={vrep.get('geonodes_ok', True)} | glb_ok={vrep.get('glb_ok', False)}"
    )


def run_visual_rollout_batch(
    tasks: list[dict[str, Any]],
    generate_batch_fn: Any,
    judge_batch_fn: Any | None = None,
    max_turns: int = 8,
    max_visual_turns: int = 3,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    render_samples: int = 5,
    image_persist_dir: Path | None = None,
    stream_narrator: Any | None = None,
) -> list[dict[str, Any]]:
    """Run `len(tasks)` multi-turn visual Blender/SWE rollouts in parallel waves with up to `max_visual_turns` 4-view grids."""
    ensure_python_shims()
    rv_script_path = str((Path(__file__).resolve().parent / "blender" / "render_and_verify.py").resolve())
    os.environ["V6_RENDER_VERIFY_SCRIPT"] = rv_script_path

    n = len(tasks)
    tmp_objs = [tempfile.TemporaryDirectory(prefix=f"v6_roll_{i}_{t['task_id']}_") for i, t in enumerate(tasks)]
    workdirs = [Path(t.name) for t in tmp_objs]
    persist_root = image_persist_dir or Path(tempfile.mkdtemp(prefix="v6_imgs_"))
    persist_root.mkdir(parents=True, exist_ok=True)

    try:
        conversations: list[list[dict[str, Any]]] = []
        for task, wd in zip(tasks, workdirs):
            materialize_repo(task, wd)
            repo_files = list_workdir_files(wd)
            flist = "\n".join(f"- {p}" for p in repo_files) if repo_files else "(none)"
            user_body = (
                task["prompt"]
                + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                f"Files in working directory:\n{flist}"
            )
            init_msg: dict[str, Any] = {"role": "user", "content": user_body}
            if task.get("input_image_path") and Path(str(task["input_image_path"])).exists():
                init_msg["image_path"] = str(task["input_image_path"])
            sys_prompt = V6_SYSTEM_PROMPT if task.get("domain") == "blender_bpy" else PI_SYSTEM_PROMPT
            conversations.append([{"role": "system", "content": sys_prompt}, init_msg])

        active = [True] * n
        turns_used = [0] * n
        visual_turns_used = [0] * n
        safe_blocked = [False] * n
        dirty_since_pytest = [False] * n
        dirty_since_render = [False] * n
        ran_pytest_once = [False] * n
        sent_reminder = [False] * n
        latest_verify_rep: list[dict[str, Any]] = [{} for _ in range(n)]
        latest_grid_saved: list[str] = ["" for _ in range(n)]
        total_tool_calls = [0] * n
        valid_tool_calls = [0] * n
        tool_trails: list[list[str]] = [[] for _ in range(n)]

        for turn in range(1, int(max_turns) + 1):
            active_idxs = [i for i in range(n) if active[i]]
            if not active_idxs:
                break

            active_convs = [conversations[i] for i in active_idxs]
            replies = generate_batch_fn(active_convs, max_new_tokens, temperature)

            pending_exec: list[tuple[int, list[dict[str, Any]]]] = []
            for i, reply in zip(active_idxs, replies):
                turns_used[i] = turn
                conversations[i].append({"role": "assistant", "content": reply})

                has_tag = "<tool_call>" in reply
                ok_json, calls = parse_tool_calls(reply)
                if has_tag:
                    total_tool_calls[i] += 1
                    if ok_json and calls:
                        valid_tool_calls[i] += 1

                if not has_tag:
                    is_bl = tasks[i].get("domain") == "blender_bpy"
                    mesh_not_ok = bool(is_bl and latest_verify_rep[i] and not latest_verify_rep[i].get("ok", True))
                    if not sent_reminder[i] and turn < max_turns and (dirty_since_pytest[i] or not ran_pytest_once[i] or mesh_not_ok):
                        sent_reminder[i] = True
                        rem_txt = (
                            "Note: 3D Mesh Check reported failing geometry/proportion checks in the latest 4-view diagnostic "
                            f"(floating={latest_verify_rep[i].get('floating_count', 0)}, overlaps={latest_verify_rep[i].get('overlap_count', 0)}, "
                            f"proportions_ok={latest_verify_rep[i].get('proportions_ok', True)}, world_extents={latest_verify_rep[i].get('world_extents', [])}). "
                            "Inspect the 4-view render grid, fix src/build_scene.py, and run pytest before finishing."
                            if mesh_not_ok
                            else (
                                "Note: run pytest via bash and inspect any 4-view render / 3D diagnostics before finishing."
                                if is_bl
                                else "Note: run pytest -q via bash to verify all tests pass before finishing."
                            )
                        )
                        conversations[i].append({"role": "tool", "content": rem_txt})
                        continue
                    active[i] = False
                    continue

                if not ok_json or not calls:
                    conversations[i].append(
                        {
                            "role": "tool",
                            "content": "Error: malformed <tool_call> JSON. Output a valid JSON list inside <tool_call>...</tool_call>.",
                        }
                    )
                    continue

                pending_exec.append((i, calls))

            def _run_one_turn_tools(item: tuple[int, list[dict[str, Any]]]) -> tuple[int, dict[str, Any]]:
                idx, call_list = item
                wd = workdirs[idx]
                t_obj = tasks[idx]
                is_blender = t_obj.get("domain") == "blender_bpy"
                outs: list[str] = []
                touched_scene = False
                ran_blender_or_pytest = False

                for call in call_list[:6]:
                    cname, cargs, _ = unwrap_tool_call(call)
                    allowed, _verdict, reason = inspect_tool_call_safety(cname or "", cargs if isinstance(cargs, dict) else {})
                    if stream_narrator is not None:
                        stream_narrator.record_safeagents(cname or "unknown", str(cargs)[:90], allowed, reason)
                    if not allowed:
                        safe_blocked[idx] = True
                        outs.append(f"[safeagents] BLOCKED: {reason}")
                        tool_trails[idx].append(f"BLOCKED:{cname}")
                        continue

                    out_s, err_b = execute_tool(call, wd, cmd_timeout=45)
                    outs.append(out_s)
                    tool_trails[idx].append(f"{cname}:{'ERR' if err_b else 'OK'}")
                    if not err_b and cname in ("write", "edit"):
                        dirty_since_pytest[idx] = True
                        dirty_since_render[idx] = True
                        touched_scene = True
                    if cname == "bash" and isinstance(cargs, dict):
                        cmd_s = str(cargs.get("command", ""))
                        if "pytest" in cmd_s:
                            ran_pytest_once[idx] = True
                            dirty_since_pytest[idx] = False
                            ran_blender_or_pytest = True
                        elif "blender" in cmd_s or "build_scene" in cmd_s:
                            ran_blender_or_pytest = True

                attached_img = ""
                if is_blender and visual_turns_used[idx] < max_visual_turns and (touched_scene or ran_blender_or_pytest):
                    src_py = wd / "src" / "build_scene.py"
                    blend_f = wd / "output.blend"
                    # If the agent edited src/build_scene.py without running blender yet, build output.blend automatically
                    if touched_scene and src_py.exists() and not ran_blender_or_pytest:
                        execute_tool({"name": "bash", "arguments": {"command": "blender --background --factory-startup --python src/build_scene.py"}}, wd, cmd_timeout=40)
                    if blend_f.exists():
                        with _RENDER_SEMAPHORE:
                            vrep = invoke_headless_render_and_verify(
                                wd,
                                spec=t_obj.get("v6_spec"),
                                samples=render_samples,
                                timeout=60,
                            )
                        latest_verify_rep[idx] = vrep
                        dirty_since_render[idx] = False
                        outs.append(format_v6_diagnostic_observation(vrep))
                        gpath = str(vrep.get("render_grid_path", ""))
                        if gpath and Path(gpath).exists():
                            visual_turns_used[idx] += 1
                            dst_img = persist_root / f"roll_{idx}_t{turn}_{t_obj['task_id']}.png"
                            shutil.copy2(gpath, dst_img)
                            attached_img = str(dst_img)
                            latest_grid_saved[idx] = attached_img

                tool_msg: dict[str, Any] = {"role": "tool", "content": "\n---\n".join(outs)}
                if attached_img:
                    tool_msg["image_path"] = attached_img
                return idx, tool_msg

            if pending_exec:
                with ThreadPoolExecutor(max_workers=min(8, len(pending_exec))) as pool:
                    for idx, tmsg in pool.map(_run_one_turn_tools, pending_exec):
                        conversations[idx].append(tmsg)

        # Final authoritative verification + final 4-view render check if missing
        def _finalize_one(idx: int) -> dict[str, Any]:
            t_obj = tasks[idx]
            wd = workdirs[idx]
            passed, pt_summary = run_authoritative_pytest(t_obj, wd, timeout=65)
            is_blender = t_obj.get("domain") == "blender_bpy"
            src_py = wd / "src" / "build_scene.py"
            code_txt = src_py.read_text(encoding="utf-8") if src_py.exists() else ""
            ast_rep = check_blender42_script_ast(code_txt) if is_blender else {"syntax_ok": True, "blender42_api_ok": True}

            vrep = latest_verify_rep[idx]
            if is_blender and (wd / "output.blend").exists() and (not vrep.get("render_grid_path") or dirty_since_render[idx]):
                with _RENDER_SEMAPHORE:
                    vrep = invoke_headless_render_and_verify(wd, spec=t_obj.get("v6_spec"), samples=render_samples, timeout=60)
                latest_verify_rep[idx] = vrep
                dirty_since_render[idx] = False
                gpath = str(vrep.get("render_grid_path", ""))
                if gpath and Path(gpath).exists():
                    dst_img = persist_root / f"roll_{idx}_final_{t_obj['task_id']}.png"
                    shutil.copy2(gpath, dst_img)
                    latest_grid_saved[idx] = str(dst_img)

            glb_saved = ""
            if is_blender and (wd / "output.glb").exists():
                dst_glb = persist_root / f"roll_{idx}_final_{t_obj['task_id']}.glb"
                shutil.copy2(wd / "output.glb", dst_glb)
                glb_saved = str(dst_glb)

            return {
                "task_id": t_obj["task_id"],
                "domain": t_obj.get("domain", "blender_bpy"),
                "family": t_obj.get("family", "unknown"),
                "passed": bool(passed) and not safe_blocked[idx],
                "safeagents_blocked": safe_blocked[idx],
                "turns_used": turns_used[idx],
                "visual_turns_used": visual_turns_used[idx],
                "pytest_summary": pt_summary,
                "verify_report": vrep,
                "ast_report": ast_rep,
                "render_grid_path": latest_grid_saved[idx],
                "glb_path": glb_saved,
                "final_code": code_txt,
                "messages": conversations[idx],
                "total_tool_calls": total_tool_calls[idx],
                "valid_tool_calls": valid_tool_calls[idx],
                "trail": " -> ".join(tool_trails[idx][-8:]),
            }

        with ThreadPoolExecutor(max_workers=min(8, max(1, n))) as pool:
            results = list(pool.map(_finalize_one, range(n)))

        # Optional frozen VLM 4-view visual rubric scoring on GPU 0
        if judge_batch_fn is not None:
            judge_items = [
                {"render_grid_path": r["render_grid_path"], "task_prompt": t["prompt"]}
                for r, t in zip(results, tasks)
            ]
            judgments = judge_batch_fn(judge_items)
        else:
            judgments = [{"score": 0.0, "valid": False, "critique": ""} for _ in results]

        for r, t, j in zip(results, tasks, judgments):
            vscore = float(j.get("score", 0.0)) if r["passed"] else 0.0
            req_gn = bool((t.get("v6_spec") or {}).get("require_geonodes_modifier", False))
            r["vlm_judge"] = j
            r["reward"] = compute_v6_visual_3d_reward(
                passed=r["passed"],
                safeagents_blocked=r["safeagents_blocked"],
                verify_report=r["verify_report"],
                ast_report=r["ast_report"],
                vlm_judge_score=vscore,
                turns_used=r["turns_used"],
                requires_geonodes=req_gn,
            )

        return results
    finally:
        for tmp_d in tmp_objs:
            tmp_d.cleanup()
