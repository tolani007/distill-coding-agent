#!/usr/bin/env python3
"""Stage 7 (`eigentiki-v7-atlas-blender`) Unified `0 / 1 / 4` View Rollout Engine & Metric Scale Scorer.

Applies World Labs `Atlas` (`arXiv:2612.12474`) directly to multi-turn headless Blender 4.2.3 LTS code generation:
1. Unified `0 / 1 / 4` Input View Conditioning (`format_atlas_spectrum_conditioning`):
   - `0` views: Text prompt + `RICE` null reflection `S = diag(1, 1, 1, -1)` (`det = -1`).
   - `1` view: `single_view_angled.png` + `16` FPS ray-cast metric `Scale Anchors` `(u, v, z_m, log2_z)` (with `drop_anchors=True`
     ablation mode reproducing `Atlas` Table 7 depth-scale ambiguity).
   - `4` views: `render_grid_4view.png` (`FRONT`, `SIDE`, `TOP`, `ANGLED`) + `RICE` SE(3)-invariant relative camera poses
     + pixel-carved orthographic visual hull `[hull_x_m, hull_y_m, hull_z_m]` + `16` FPS metric `Scale Anchors`.
2. Coarse-to-Fine Keyframe Editing (`format_v7_keyframe_observation`):
   - Turn 1 locks coarse grounded 3D geometry (`0` floating parts, `0` wall overlaps).
   - Turns 2..3 apply surgical `edit` patches for `GeometryNodeJoinGeometry` portals, `bmesh` vertex tapers, and shaders.
3. Anti-Reward-Hacking Metric Scale + 3D + Visual Reward (`compute_v7_atlas_reward`) and `AtlasBench-36` Spectrum Evaluator.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any

for _cand_root in ("/workspace", str(Path(__file__).resolve().parents[1])):
    if Path(_cand_root).exists() and _cand_root not in sys.path:
        sys.path.insert(0, _cand_root)

from harbor_grpo.atif_eigentiki import inspect_tool_call_safety
from harbor_grpo.blender.atlas_v7_render import (
    compute_atlas_scale_error_log2,
    estimate_1view_scale_from_anchors,
    invoke_headless_atlas_v7_render,
)
from harbor_grpo.blender.render_and_verify import (
    check_blender42_script_ast,
    check_proportions,
    invoke_headless_render_and_verify,
)
from harbor_grpo.eval_blendergym import (
    compute_chamfer_distance_glb,
    compute_photometric_and_visual_distance,
)
from harbor_grpo.vlm_processor import V6_SYSTEM_PROMPT
from harbor_grpo.vlm_rollout_engine import compute_v6_visual_3d_reward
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

_V7_RENDER_SEMAPHORE = threading.Semaphore(6)

V7_SYSTEM_PROMPT = (
    V6_SYSTEM_PROMPT
    + "\n\nAtlas Unified 0/1/4-View Spectrum & Metric Scale Anchor Rules:\n"
    "- When conditioned on 1 view + 16 FPS Metric Scale Anchors (u, v, z_m, log2_z), use the back-projected metric depth "
    "estimate (`est_scene_diag_m`, `median_z_m`) and the attached perspective view to scale all 3D parts in true meters.\n"
    "- When conditioned on 4 calibrated views (`FRONT`, `SIDE`, `TOP`, `ANGLED`) + `RICE` SE(3) relative poses + orthographic "
    "`visual_hull_4view_extents_m = [X, Y, Z]`, match all three orthogonal world extents `[X, Y, Z]` and part counts accurately.\n"
    "- Work coarse-to-fine: first establish grounded, non-overlapping coarse structure on Turn 1 (`floating_count=0`, `overlap_count=0`), "
    "then use surgical `edit` calls on Turn 2/3 to refine `GeometryNodeJoinGeometry` branches, `bmesh` tapers, materials, or metric scale."
)


def format_atlas_spectrum_conditioning(
    n_input_views: int,
    scale_anchors: list[dict[str, float]] | None = None,
    anchor_1view_scale_est: dict[str, Any] | None = None,
    visual_hull_4view_extents_m: list[float] | None = None,
    ortho_scale_m: float | None = None,
    rice_relative: dict[str, Any] | None = None,
    drop_anchors: bool = False,
) -> str:
    """Format the World Labs Atlas (`arXiv:2612.12474`) unified `0 / 1 / 4` view + `Scale Anchor` + `RICE` prefix."""
    n_v = int(n_input_views)
    if n_v <= 0:
        return (
            "[Atlas Unified Conditioning: 0 Input Views | Pure Text-to-3D Generation]\n"
            "[RICE Camera Descriptor: Null Orthogonal Reflection S = diag(1, 1, 1, -1) (det = -1, unposed)]\n"
            "[Metric Scale Anchors: None (0 anchors; choose clean canonical architectural proportions grounded on z=0.0)]"
        )

    anchors = [] if drop_anchors else list(scale_anchors or [])
    if n_v == 1:
        if drop_anchors or not anchors:
            return (
                "[Atlas Unified Conditioning: 1 Input View Attached (ANGLED Perspective Render)]\n"
                "[RICE Camera Descriptor: Single Unposed View S = diag(1, 1, 1, -1) (det = -1)]\n"
                "[Metric Scale Anchors: DROPPED (0 anchors; uncalibrated single-view projective depth-scale ambiguity)]"
            )
        est = anchor_1view_scale_est or estimate_1view_scale_from_anchors(anchors)
        preview = ", ".join(
            f"({a['u']:+.2f},{a['v']:+.2f},z={a['z_m']:.2f}m,log2={a['log2_z']:+.2f})"
            for a in anchors[:8]
        )
        return (
            f"[Atlas Unified Conditioning: 1 Input View Attached (ANGLED Perspective, f=42mm, sensor=36mm) + {len(anchors)} FPS Metric Scale Anchors]\n"
            f"[RICE Camera Descriptor: Single Reference Frame T_ANGLED in SE(3) (det = +1)]\n"
            f"[Scale Anchor Metric Back-Projection: median_z={est.get('median_z_m', 0.0)}m, z_range={est.get('z_range_m', [0.0, 0.0])}m, "
            f"anchor_3d_span_m={est.get('anchor_3d_span_m', [0.0, 0.0, 0.0])}m, est_scene_3d_diagonal={est.get('est_scene_diag_m', 0.0)}m]\n"
            f"[FPS Scale Anchors (first 8 of {len(anchors)})]: {preview}"
        )

    # 4-view calibrated multi-view conditioning
    rel = rice_relative or {}
    rel_parts = []
    for k in ("ANGLED_to_FRONT", "ANGLED_to_SIDE", "ANGLED_to_TOP"):
        if k in rel:
            tr = rel[k].get("relative_translation_m", [0.0, 0.0, 0.0])
            ang = rel[k].get("relative_rotation_deg", 0.0)
            rel_parts.append(f"{k}: dt=({tr[0]:+.2f},{tr[1]:+.2f},{tr[2]:+.2f})m, drot={ang:.1f}deg")
    rel_summary = " | ".join(rel_parts) if rel_parts else "SE(3)-invariant 4-camera rig (FRONT, SIDE, TOP, ANGLED)"
    hull = visual_hull_4view_extents_m or [0.0, 0.0, 0.0]
    os_m = float(ortho_scale_m or 0.0)

    if drop_anchors or not anchors:
        anchor_line = "[Metric Scale Anchors: DROPPED]"
    else:
        est = anchor_1view_scale_est or estimate_1view_scale_from_anchors(anchors)
        preview = ", ".join(
            f"({a['u']:+.2f},{a['v']:+.2f},z={a['z_m']:.2f}m,log2={a['log2_z']:+.2f})"
            for a in anchors[:6]
        )
        anchor_line = (
            f"[FPS Metric Scale Anchors ({len(anchors)} points, median_z={est.get('median_z_m', 0.0)}m, "
            f"est_diag={est.get('est_scene_diag_m', 0.0)}m)]: {preview}"
        )

    return (
        "[Atlas Unified Conditioning: 4 Input Views Attached (2x2 Grid: FRONT Ortho, SIDE Ortho, TOP Ortho, ANGLED Persp)]\n"
        f"[RICE SE(3)-Invariant Relative Camera Poses]: {rel_summary}\n"
        f"[Calibrated 4-View Orthographic Visual Hull (ortho_scale={os_m:.3f}m)]: "
        f"visual_hull_4view_extents_m=[{hull[0]:.3f}, {hull[1]:.3f}, {hull[2]:.3f}] (target [span_X, span_Y, span_Z] in meters)\n"
        f"{anchor_line}"
    )


def format_v7_keyframe_observation(vrep: dict[str, Any], turn_idx: int = 1) -> str:
    """Format coarse-to-fine keyframe 4-view + 3D mesh feedback appended to `<tool_response>`."""
    if not vrep.get("render_grid_path"):
        err = vrep.get("error", "no output.blend rendered yet")
        return f"[Stage 7 Keyframe Check (Turn {turn_idx})] 4-view render not produced ({err})."

    fl = int(vrep.get("floating_count", 0))
    ov = int(vrep.get("overlap_count", 0))
    gn_ok = bool(vrep.get("geonodes_ok", True))
    pr_ok = bool(vrep.get("proportions_ok", True))
    stage_lbl = "Coarse Keyframe Locked" if (fl == 0 and ov == 0 and gn_ok) else "Coarse Keyframe Needs Repair"
    hint = ""
    if fl > 0 or ov > 0 or not gn_ok or not pr_ok:
        hint = (
            "\n[Coarse-to-Fine Guidance] Apply a surgical `edit` to `src/build_scene.py` to eliminate floating/colliding "
            "components or proportion mismatches, then run `pytest` via `bash`."
        )
    return (
        f"[Stage 7 4-View 2x2 Keyframe Grid (Turn {turn_idx}: {stage_lbl}) | FRONT (top-left), SIDE (top-right), TOP (bottom-left), ANGLED (bottom-right)]\n"
        f"[3D Mesh Diagnostics] vertices={vrep.get('total_vertices', 0)} | instances={vrep.get('object_instance_count', 0)} | "
        f"world_extents={vrep.get('world_extents', [0, 0, 0])} | floating_count={fl} "
        f"(floating={vrep.get('floating_names', [])[:4]}) | overlap_count={ov} "
        f"(overlaps={vrep.get('overlapping_pairs', [])[:3]}) | proportions_ok={pr_ok} | "
        f"geonodes_ok={gn_ok} | glb_ok={vrep.get('glb_ok', False)}{hint}"
    )


def compute_v7_atlas_reward(
    passed: bool,
    safeagents_blocked: bool,
    verify_report: dict[str, Any] | None,
    ast_report: dict[str, Any] | None,
    vlm_judge_score: float = 0.0,
    turns_used: int = 4,
    requires_geonodes: bool = False,
    n_input_views: int = 0,
    goal_extents: list[float] | None = None,
) -> float:
    """Compute Stage 7 anti-reward-hacking 3D + VLM + Metric Scale Anchor reward in `[0.0, 1.90]`.

    - Any `safeagents` violation receives `0.0` unconditionally.
    - Extends Stage 6 reward `[0.0, 1.55]` with continuous metric scale accuracy `0.25 * exp(-2.2 * |log2(s_hat)|)`
      on `1`-view and `4`-view reconstruction tasks plus `+0.10` exact 3-axis visual-hull alignment bonus when `passed`.
    """
    if safeagents_blocked:
        return 0.0

    base_r = compute_v6_visual_3d_reward(
        passed=passed,
        safeagents_blocked=safeagents_blocked,
        verify_report=verify_report,
        ast_report=ast_report,
        vlm_judge_score=vlm_judge_score,
        turns_used=turns_used,
        requires_geonodes=requires_geonodes,
    )
    if not passed or int(n_input_views) <= 0 or not goal_extents or len(goal_extents) != 3:
        return base_r

    vrep = verify_report or {}
    cand_ext = vrep.get("world_extents") or [0.0, 0.0, 0.0]
    s_metrics = compute_atlas_scale_error_log2(cand_ext, goal_extents)
    abs_log2_err = float(s_metrics["abs_log2_scale_error"])
    r_scale = math.exp(-2.2 * abs_log2_err)
    prop_check = check_proportions(tuple(float(x) for x in cand_ext), goal_extents, tolerance=0.14)
    r_hull = 0.10 if prop_check.get("proportions_ok", False) else 0.0
    return round(base_r + 0.25 * r_scale + r_hull, 4)


def materialize_atlas_scene_references(
    tasks: list[dict[str, Any]],
    cache_dir: Path,
    blender_bin: str | None = None,
    samples: int = 5,
) -> dict[str, dict[str, Any]]:
    """Render each unique hidden `scene_id` once in headless Blender 4.2.3 to extract 1-view, 4-view, GLB, and 16 FPS Scale Anchors."""
    bin_path = blender_bin or os.environ.get("BLENDER_BIN") or shutil.which("blender") or "blender"
    cache_dir.mkdir(parents=True, exist_ok=True)

    unique_scenes: dict[str, dict[str, Any]] = {}
    for t in tasks:
        sid = str(t.get("scene_id") or t["task_id"])
        gold_code = str((t.get("gold_patch") or {}).get("src/build_scene.py", ""))
        if sid not in unique_scenes and gold_code:
            unique_scenes[sid] = t

    def _build_one(sid_task: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        sid, t_obj = sid_task
        s_dir = cache_dir / sid
        rep_p = s_dir / "v7_atlas_report.json"
        if rep_p.exists() and (s_dir / "render_grid_4view.png").exists() and (s_dir / "single_view_angled.png").exists():
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
        else:
            s_dir.mkdir(parents=True, exist_ok=True)
            gold_code = (t_obj.get("gold_patch") or {})["src/build_scene.py"]
            (s_dir / "goal_scene.py").write_text(gold_code, encoding="utf-8")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
            subprocess.run(
                [bin_path, "--background", "--factory-startup", "-noaudio", "--threads", "2", "--python", "goal_scene.py"],
                cwd=str(s_dir),
                env=env,
                capture_output=True,
                timeout=50,
                check=True,
            )
            with _V7_RENDER_SEMAPHORE:
                rep = invoke_headless_atlas_v7_render(
                    s_dir,
                    spec=t_obj.get("atlas_spec") or t_obj.get("v6_spec"),
                    blender_bin=bin_path,
                    samples=samples,
                    num_anchors=16,
                )
        rep["goal_dir"] = str(s_dir)
        rep["goal_grid_path"] = str(s_dir / "render_grid_4view.png")
        rep["goal_single_path"] = str(s_dir / "single_view_angled.png")
        rep["goal_glb_path"] = str(s_dir / "output.glb")
        return sid, rep

    refs: dict[str, dict[str, Any]] = {}
    if unique_scenes:
        with ThreadPoolExecutor(max_workers=min(6, len(unique_scenes))) as pool:
            for sid, rep in pool.map(_build_one, list(unique_scenes.items())):
                refs[sid] = rep
    return refs


def prepare_atlas_conditioned_tasks(
    tasks: list[dict[str, Any]],
    scene_refs: dict[str, dict[str, Any]],
    drop_anchors: bool = False,
) -> list[dict[str, Any]]:
    """Attach the exact `0`, `1`, or `4`-view image + `Scale Anchors` + `RICE` prefix to each task copy."""
    prepared: list[dict[str, Any]] = []
    for t in tasks:
        tc = json.loads(json.dumps(t))
        n_v = int(tc.get("n_input_views", 0))
        sid = str(tc.get("scene_id") or tc["task_id"])
        ref = scene_refs.get(sid, {})

        prefix = format_atlas_spectrum_conditioning(
            n_input_views=n_v,
            scale_anchors=ref.get("scale_anchors"),
            anchor_1view_scale_est=ref.get("anchor_1view_scale_est"),
            visual_hull_4view_extents_m=ref.get("visual_hull_4view_extents_m"),
            ortho_scale_m=ref.get("ortho_scale_m"),
            rice_relative=ref.get("rice_relative"),
            drop_anchors=drop_anchors,
        )
        tc["prompt"] = f"{prefix}\n\n{tc['prompt']}"
        if n_v == 1 and ref.get("goal_single_path") and Path(ref["goal_single_path"]).exists():
            tc["input_image_path"] = ref["goal_single_path"]
        elif n_v >= 4 and ref.get("goal_grid_path") and Path(ref["goal_grid_path"]).exists():
            tc["input_image_path"] = ref["goal_grid_path"]
        else:
            tc.pop("input_image_path", None)
        prepared.append(tc)
    return prepared


def run_atlas_spectrum_rollout_batch(
    tasks: list[dict[str, Any]],
    generate_batch_fn: Any,
    judge_batch_fn: Any | None = None,
    scene_refs: dict[str, dict[str, Any]] | None = None,
    drop_anchors: bool = False,
    max_turns: int = 8,
    max_visual_turns: int = 3,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    render_samples: int = 5,
    image_persist_dir: Path | None = None,
    stream_narrator: Any | None = None,
    use_v7_system_prompt: bool = True,
) -> list[dict[str, Any]]:
    """Run multi-turn coarse-to-fine visual rollouts across `0 / 1 / 4`-view Atlas, Stage 6, Stage 5, or SWE tasks."""
    ensure_python_shims()
    rv_script_path = str((Path(__file__).resolve().parent / "blender" / "render_and_verify.py").resolve())
    os.environ["V6_RENDER_VERIFY_SCRIPT"] = rv_script_path

    conditioned_tasks = (
        prepare_atlas_conditioned_tasks(tasks, scene_refs, drop_anchors=drop_anchors)
        if scene_refs is not None
        else [json.loads(json.dumps(t)) for t in tasks]
    )

    n = len(conditioned_tasks)
    tmp_objs = [tempfile.TemporaryDirectory(prefix=f"v7_roll_{i}_{t['task_id']}_") for i, t in enumerate(conditioned_tasks)]
    workdirs = [Path(t.name) for t in tmp_objs]
    persist_root = image_persist_dir or Path(tempfile.mkdtemp(prefix="v7_imgs_"))
    persist_root.mkdir(parents=True, exist_ok=True)

    try:
        conversations: list[list[dict[str, Any]]] = []
        for task, wd in zip(conditioned_tasks, workdirs):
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
            if task.get("domain") != "blender_bpy":
                sys_prompt = PI_SYSTEM_PROMPT
            elif use_v7_system_prompt and "[Atlas Unified Conditioning:" in task["prompt"]:
                sys_prompt = V7_SYSTEM_PROMPT
            else:
                sys_prompt = V6_SYSTEM_PROMPT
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
                    is_bl = conditioned_tasks[i].get("domain") == "blender_bpy"
                    mesh_not_ok = bool(is_bl and latest_verify_rep[i] and not latest_verify_rep[i].get("ok", True))
                    if not sent_reminder[i] and turn < max_turns and (dirty_since_pytest[i] or not ran_pytest_once[i] or mesh_not_ok):
                        sent_reminder[i] = True
                        rem_txt = (
                            "Note: 3D Keyframe Check reported failing geometry/proportion checks in the latest 4-view diagnostic "
                            f"(floating={latest_verify_rep[i].get('floating_count', 0)}, overlaps={latest_verify_rep[i].get('overlap_count', 0)}, "
                            f"proportions_ok={latest_verify_rep[i].get('proportions_ok', True)}, world_extents={latest_verify_rep[i].get('world_extents', [])}). "
                            "Apply a surgical edit to src/build_scene.py and run pytest before finishing."
                            if mesh_not_ok
                            else (
                                "Note: run pytest via bash and inspect any 4-view keyframe diagnostics before finishing."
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
                t_obj = conditioned_tasks[idx]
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

                # Reserve 1 multimodal slot if an input reference image was attached on Turn 0 so total images <= 3
                has_ref_img = 1 if t_obj.get("input_image_path") else 0
                eff_vis_cap = max(1, int(max_visual_turns) - has_ref_img)
                attached_img = ""
                if is_blender and visual_turns_used[idx] < eff_vis_cap and (touched_scene or ran_blender_or_pytest):
                    src_py = wd / "src" / "build_scene.py"
                    blend_f = wd / "output.blend"
                    if touched_scene and src_py.exists() and not ran_blender_or_pytest:
                        execute_tool(
                            {"name": "bash", "arguments": {"command": "blender --background --factory-startup --python src/build_scene.py"}},
                            wd,
                            cmd_timeout=40,
                        )
                    if blend_f.exists():
                        with _V7_RENDER_SEMAPHORE:
                            # Pass ONLY public `v6_spec` during rollout so hidden `atlas_spec` dimensions never leak!
                            vrep = invoke_headless_render_and_verify(
                                wd,
                                spec=t_obj.get("v6_spec"),
                                samples=render_samples,
                                timeout=60,
                            )
                        latest_verify_rep[idx] = vrep
                        dirty_since_render[idx] = False
                        outs.append(format_v7_keyframe_observation(vrep, turn_idx=turn))
                        gpath = str(vrep.get("render_grid_path", ""))
                        if gpath and Path(gpath).exists():
                            visual_turns_used[idx] += 1
                            dst_img = persist_root / f"v7roll_{idx}_t{turn}_{t_obj['task_id']}.png"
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

        def _finalize_one(idx: int) -> dict[str, Any]:
            t_obj = conditioned_tasks[idx]
            wd = workdirs[idx]
            passed, pt_summary = run_authoritative_pytest(t_obj, wd, timeout=65)
            is_blender = t_obj.get("domain") == "blender_bpy"
            src_py = wd / "src" / "build_scene.py"
            code_txt = src_py.read_text(encoding="utf-8") if src_py.exists() else ""
            ast_rep = check_blender42_script_ast(code_txt) if is_blender else {"syntax_ok": True, "blender42_api_ok": True}

            sid = str(t_obj.get("scene_id") or t_obj["task_id"])
            ref = (scene_refs or {}).get(sid, {})
            vrep = latest_verify_rep[idx]
            fixed_cam_grid_saved = ""

            if is_blender and (wd / "output.blend").exists():
                if ref.get("world_center") and ref.get("camera_radius"):
                    eval_spec = dict(t_obj.get("v6_spec") or {})
                    eval_spec["fixed_camera_center"] = ref["world_center"]
                    eval_spec["fixed_camera_radius"] = ref["camera_radius"]
                    with _V7_RENDER_SEMAPHORE:
                        vrep = invoke_headless_atlas_v7_render(
                            wd,
                            spec=eval_spec,
                            samples=render_samples,
                            num_anchors=8,
                            timeout=65,
                        )
                    latest_verify_rep[idx] = vrep
                    dirty_since_render[idx] = False
                    fg_p = str(vrep.get("fixed_cam_grid_path", ""))
                    if fg_p and Path(fg_p).exists():
                        dst_fg = persist_root / f"v7roll_{idx}_fixcam_{t_obj['task_id']}.png"
                        shutil.copy2(fg_p, dst_fg)
                        fixed_cam_grid_saved = str(dst_fg)
                elif not vrep.get("render_grid_path") or dirty_since_render[idx]:
                    with _V7_RENDER_SEMAPHORE:
                        vrep = invoke_headless_render_and_verify(wd, spec=t_obj.get("v6_spec"), samples=render_samples, timeout=60)
                    latest_verify_rep[idx] = vrep
                    dirty_since_render[idx] = False

                gpath = str(vrep.get("render_grid_path", ""))
                if gpath and Path(gpath).exists():
                    dst_img = persist_root / f"v7roll_{idx}_final_{t_obj['task_id']}.png"
                    shutil.copy2(gpath, dst_img)
                    latest_grid_saved[idx] = str(dst_img)

            glb_saved = ""
            if is_blender and (wd / "output.glb").exists():
                dst_glb = persist_root / f"v7roll_{idx}_final_{t_obj['task_id']}.glb"
                shutil.copy2(wd / "output.glb", dst_glb)
                glb_saved = str(dst_glb)

            goal_ext = (t_obj.get("atlas_spec") or {}).get("expected_extents") or (t_obj.get("v6_spec") or {}).get("expected_extents")
            cand_ext = vrep.get("world_extents") or [0.0, 0.0, 0.0]
            scale_info = (
                compute_atlas_scale_error_log2(cand_ext, goal_ext)
                if (goal_ext and len(goal_ext) == 3 and int(vrep.get("total_vertices", 0)) > 0)
                else {"scale_ratio": 0.0, "abs_log2_scale_error": 4.0}
            )
            strict_prop = (
                check_proportions(tuple(float(x) for x in cand_ext), goal_ext, tolerance=0.14)
                if (goal_ext and len(goal_ext) == 3 and int(vrep.get("total_vertices", 0)) > 0)
                else {"proportions_ok": bool(passed), "max_rel_error": 0.0}
            )

            return {
                "task_id": t_obj["task_id"],
                "scene_id": sid,
                "n_input_views": int(t_obj.get("n_input_views", 0)),
                "domain": t_obj.get("domain", "blender_bpy"),
                "family": t_obj.get("family", "unknown"),
                "passed": bool(passed) and not safe_blocked[idx],
                "strict_target_pass": bool(passed) and not safe_blocked[idx] and bool(strict_prop.get("proportions_ok", False)),
                "safeagents_blocked": safe_blocked[idx],
                "turns_used": turns_used[idx],
                "visual_turns_used": visual_turns_used[idx],
                "pytest_summary": pt_summary,
                "verify_report": vrep,
                "ast_report": ast_rep,
                "render_grid_path": latest_grid_saved[idx],
                "fixed_cam_grid_path": fixed_cam_grid_saved,
                "glb_path": glb_saved,
                "scale_ratio": scale_info["scale_ratio"],
                "abs_log2_scale_error": scale_info["abs_log2_scale_error"],
                "extent_max_rel_error": strict_prop.get("max_rel_error", 0.0),
                "final_code": code_txt,
                "messages": conversations[idx],
                "total_tool_calls": total_tool_calls[idx],
                "valid_tool_calls": valid_tool_calls[idx],
                "trail": " -> ".join(tool_trails[idx][-8:]),
            }

        with ThreadPoolExecutor(max_workers=min(8, max(1, n))) as pool:
            results = list(pool.map(_finalize_one, range(n)))

        if judge_batch_fn is not None:
            judge_items = [
                {"render_grid_path": r["render_grid_path"], "task_prompt": t["prompt"]}
                for r, t in zip(results, conditioned_tasks)
            ]
            judgments = judge_batch_fn(judge_items)
        else:
            judgments = [{"score": 0.0, "valid": False, "critique": ""} for _ in results]

        for r, t, j in zip(results, conditioned_tasks, judgments):
            vscore = float(j.get("score", 0.0)) if r["passed"] else 0.0
            req_gn = bool((t.get("v6_spec") or {}).get("require_geonodes_modifier", False))
            goal_ext = (t.get("atlas_spec") or {}).get("expected_extents")
            r["vlm_judge"] = j
            r["reward"] = compute_v7_atlas_reward(
                passed=r["passed"],
                safeagents_blocked=r["safeagents_blocked"],
                verify_report=r["verify_report"],
                ast_report=r["ast_report"],
                vlm_judge_score=vscore,
                turns_used=r["turns_used"],
                requires_geonodes=req_gn,
                n_input_views=int(t.get("n_input_views", 0)),
                goal_extents=goal_ext,
            )

        return results
    finally:
        for tmp_d in tmp_objs:
            tmp_d.cleanup()


def evaluate_atlas_bench_spectrum(
    bench_tasks: list[dict[str, Any]],
    generate_batch_fn: Any,
    judge_batch_fn: Any | None = None,
    cache_dir: Path | None = None,
    run_1view_drop_anchor_ablation: bool = True,
    max_turns: int = 6,
) -> dict[str, Any]:
    """Evaluate `AtlasBench-36` across `0` views, `1` view (with & without `Scale Anchors`), and `4` views (Gate 2)."""
    owns_cache = cache_dir is None
    ref_dir = cache_dir if cache_dir is not None else Path(tempfile.mkdtemp(prefix="v7_atlas_refs_"))
    roll_dir = Path(tempfile.mkdtemp(prefix="v7_atlas_eval_rolls_"))
    try:
        refs = materialize_atlas_scene_references(bench_tasks, ref_dir, samples=5)
        main_rolls = run_atlas_spectrum_rollout_batch(
            tasks=bench_tasks,
            generate_batch_fn=generate_batch_fn,
            judge_batch_fn=judge_batch_fn,
            scene_refs=refs,
            drop_anchors=False,
            max_turns=max_turns,
            max_visual_turns=3,
            temperature=0.0,
            render_samples=5,
            image_persist_dir=roll_dir,
        )

        def _score_mode_slice(rolls: list[dict[str, Any]]) -> dict[str, Any]:
            pls: list[float] = []
            cds: list[float] = []
            scale_errs: list[float] = []
            struct_ok = 0
            strict_ok = 0
            rows = []
            for r in rolls:
                sid = r["scene_id"]
                ref = refs.get(sid, {})
                vrep = r.get("verify_report") or {}
                has_mesh = int(vrep.get("total_vertices", 0)) > 0
                if r["passed"]:
                    struct_ok += 1
                if r["strict_target_pass"]:
                    strict_ok += 1

                cand_img = r.get("fixed_cam_grid_path") or r.get("render_grid_path") or ""
                goal_img = ref.get("goal_grid_path", "")
                if has_mesh and cand_img and Path(cand_img).exists() and goal_img and Path(goal_img).exists():
                    pm = compute_photometric_and_visual_distance(cand_img, goal_img)
                    pl = pm["photometric_loss"]
                else:
                    pl = 0.2500

                cand_glb = r.get("glb_path", "")
                goal_glb = ref.get("goal_glb_path", "")
                cd = (
                    compute_chamfer_distance_glb(cand_glb, goal_glb)
                    if (has_mesh and cand_glb and Path(cand_glb).exists() and goal_glb and Path(goal_glb).exists())
                    else 2.5000
                )
                if cd is None:
                    cd = 2.5000

                s_err = float(r.get("abs_log2_scale_error", 4.0)) if has_mesh else 4.0
                pls.append(pl)
                cds.append(cd)
                scale_errs.append(s_err)
                rows.append(
                    {
                        "task_id": r["task_id"],
                        "scene_id": sid,
                        "n_input_views": r["n_input_views"],
                        "structural_pass": r["passed"],
                        "strict_target_pass": r["strict_target_pass"],
                        "photometric_loss": pl,
                        "chamfer_distance": cd,
                        "abs_log2_scale_error": s_err,
                        "scale_ratio": r.get("scale_ratio", 0.0),
                        "turns_used": r["turns_used"],
                    }
                )
            cnt = max(1, len(rows))
            return {
                "num_tasks": len(rows),
                "structural_pass_count": struct_ok,
                "structural_pass_rate": round(struct_ok / cnt, 4),
                "strict_target_pass_count": strict_ok,
                "strict_target_pass_rate": round(strict_ok / cnt, 4),
                "mean_photometric_loss": round(sum(pls) / cnt, 5),
                "mean_chamfer_distance": round(sum(cds) / cnt, 5),
                "mean_abs_log2_scale_error": round(sum(scale_errs) / cnt, 5),
                "tasks": rows,
            }

        by_views: dict[str, Any] = {}
        for nv, key in ((0, "0_views"), (1, "1_view_with_anchors"), (4, "4_views_rice_and_anchors")):
            by_views[key] = _score_mode_slice([r for r in main_rolls if int(r["n_input_views"]) == nv])

        if run_1view_drop_anchor_ablation:
            tasks_1v = [t for t in bench_tasks if int(t.get("n_input_views", 0)) == 1]
            no_anchor_rolls = run_atlas_spectrum_rollout_batch(
                tasks=tasks_1v,
                generate_batch_fn=generate_batch_fn,
                judge_batch_fn=None,
                scene_refs=refs,
                drop_anchors=True,
                max_turns=max_turns,
                max_visual_turns=3,
                temperature=0.0,
                render_samples=5,
                image_persist_dir=roll_dir,
            )
            by_views["1_view_without_anchors"] = _score_mode_slice(no_anchor_rolls)

        cd_0 = by_views["0_views"]["mean_chamfer_distance"]
        cd_1 = by_views["1_view_with_anchors"]["mean_chamfer_distance"]
        cd_4 = by_views["4_views_rice_and_anchors"]["mean_chamfer_distance"]
        pl_0 = by_views["0_views"]["mean_photometric_loss"]
        pl_1 = by_views["1_view_with_anchors"]["mean_photometric_loss"]
        pl_4 = by_views["4_views_rice_and_anchors"]["mean_photometric_loss"]

        se_with = by_views["1_view_with_anchors"]["mean_abs_log2_scale_error"]
        se_without = by_views.get("1_view_without_anchors", {}).get("mean_abs_log2_scale_error", 4.0)

        return {
            "spectrum": by_views,
            "monotonic_chamfer_0_1_4": bool(cd_0 > cd_1 > cd_4),
            "monotonic_photometric_0_1_4": bool(pl_0 > pl_1 > pl_4),
            "scale_anchors_reduce_1view_error": bool(se_with < se_without),
        }
    finally:
        if owns_cache:
            shutil.rmtree(ref_dir, ignore_errors=True)
        shutil.rmtree(roll_dir, ignore_errors=True)
