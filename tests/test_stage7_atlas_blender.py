#!/usr/bin/env python3
"""Stage 7 (`eigentiki-v7-atlas-blender`) World Labs Atlas (`arXiv:2612.12474`) Math, Zero-Leakage & Reward Tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

import numpy as np

from harbor_grpo.blender.atlas_v7_render import (
    build_rice_ray_frame_se3,
    build_standard_4view_rice_frames,
    compute_atlas_scale_error_log2,
    compute_rice_relative_operator,
    estimate_1view_scale_from_anchors,
    frobenius_distance_to_null_s,
    invert_se3,
    rescale_anchors_and_cameras,
    rice_null_operator_matrix,
    sample_fps_scale_anchors,
)
from harbor_grpo.blender.build_stage7_atlas_tasks import build_all_stage7_atlas_tasks
from harbor_grpo.blender.render_and_verify import check_blender42_script_ast
from harbor_grpo.v7_atlas_rollout import (
    compute_v7_atlas_reward,
    format_atlas_spectrum_conditioning,
    format_v7_keyframe_observation,
)


def _random_se3(rng: np.random.Generator) -> np.ndarray:
    """Sample a random right-handed `4x4` rigid transform `G in SE(3)` (`det(R) = +1`)."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    t = rng.uniform(-50.0, 50.0, size=3)
    G = np.eye(4, dtype=np.float64)
    G[:3, :3] = q
    G[:3, 3] = t
    return G


def test_stage7_rice_ray_frame_right_handed_se3():
    for origin, ray, up in (
        ((3.5, -4.2, 2.8), (-3.5, 4.2, -1.6), (0.0, 0.0, 1.0)),
        ((0.0, -6.0, 1.2), (0.0, 6.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, 8.0), (0.0, 0.0, -8.0), (0.0, 0.0, 1.0)),  # Vertical TOP view degeneracy check
    ):
        T = build_rice_ray_frame_se3(origin, ray, up_world=up)
        assert T.shape == (4, 4)
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-10
        assert np.allclose(invert_se3(T) @ T, np.eye(4), atol=1e-10)


def test_stage7_rice_theorem_a1_global_se3_invariance():
    rng = np.random.default_rng(7)
    pack = build_standard_4view_rice_frames((0.4, -0.3, 1.2), radius=2.5)
    T_ang = np.asarray(pack["cameras"]["ANGLED"]["T_se3"], dtype=np.float64)
    T_front = np.asarray(pack["cameras"]["FRONT"]["T_se3"], dtype=np.float64)
    T_top = np.asarray(pack["cameras"]["TOP"]["T_se3"], dtype=np.float64)

    M_af = compute_rice_relative_operator(T_ang, T_front)
    M_at = compute_rice_relative_operator(T_ang, T_top)

    for _ in range(25):
        G = _random_se3(rng)
        M_af_rot = compute_rice_relative_operator(G @ T_ang, G @ T_front)
        M_at_rot = compute_rice_relative_operator(G @ T_ang, G @ T_top)
        assert np.allclose(M_af, M_af_rot, atol=1e-10)
        assert np.allclose(M_at, M_at_rot, atol=1e-10)


def test_stage7_rice_theorem_a3_null_reflection_margin():
    S = rice_null_operator_matrix()
    assert S.shape == (4, 4)
    assert np.allclose(S.T @ S, np.eye(4), atol=1e-12)
    assert abs(float(np.linalg.det(S)) - (-1.0)) < 1e-12

    rng = np.random.default_rng(2026)
    for _ in range(50):
        T_i = _random_se3(rng)
        T_j = _random_se3(rng)
        M_ij = compute_rice_relative_operator(T_i, T_j)
        dist = frobenius_distance_to_null_s(M_ij)
        assert dist >= 2.0 - 1e-9, f"Expected ||M - S||_F >= 2.0 (Theorem A3), got {dist}"


def test_stage7_fps_16_scale_anchors_spread_and_determinism():
    depth = np.zeros((48, 48), dtype=np.float64)
    for r in range(8, 40):
        for c in range(6, 42):
            depth[r, c] = 4.2 + 0.03 * r + 0.02 * c
    depth[10, 10] = float("nan")
    depth[11, 11] = float("inf")

    a1 = sample_fps_scale_anchors(depth, max_anchors=16, seed=42)
    a2 = sample_fps_scale_anchors(depth, max_anchors=16, seed=42)
    assert len(a1) == 16
    assert a1 == a2

    coords = []
    for a in a1:
        assert -0.5 <= a["u"] <= 0.5
        assert -0.5 <= a["v"] <= 0.5
        assert a["z_m"] > 4.0
        assert abs(a["log2_z"] - math.log2(a["z_m"])) < 1e-3
        coords.append((a["u"], a["v"]))

    # Verify wide spatial spread across foreground silhouette
    us = [p[0] for p in coords]
    vs = [p[1] for p in coords]
    assert (max(us) - min(us)) > 0.60
    assert (max(vs) - min(vs)) > 0.55


def test_stage7_scale_anchors_log2_equivariance_eq_a5():
    depth = np.full((32, 32), 5.0, dtype=np.float64)
    anchors = sample_fps_scale_anchors(depth, max_anchors=16)
    pack = build_standard_4view_rice_frames((0.0, 0.0, 1.0), radius=1.8)
    cams = {k: v["T_se3"] for k, v in pack["cameras"].items()}
    base_est = estimate_1view_scale_from_anchors(anchors)

    for lam in (0.5, 1.75, 4.0):
        scaled_a, scaled_cams = rescale_anchors_and_cameras(anchors, cams, scale_factor=lam)
        shift = math.log2(lam)
        for orig, sc in zip(anchors, scaled_a):
            assert abs(sc["z_m"] - orig["z_m"] * lam) < 1e-3
            assert abs((sc["log2_z"] - orig["log2_z"]) - shift) < 1e-3
        for k in cams:
            orig_t = np.asarray(cams[k], dtype=np.float64)[:3, 3]
            sc_t = np.asarray(scaled_cams[k], dtype=np.float64)[:3, 3]
            assert np.allclose(sc_t, orig_t * lam, atol=1e-4)
        sc_est = estimate_1view_scale_from_anchors(scaled_a)
        assert abs(sc_est["est_scene_diag_m"] - base_est["est_scene_diag_m"] * lam) < 1e-2


def test_stage7_atlas_scale_error_log2_metric():
    exact = compute_atlas_scale_error_log2((3.0, 2.0, 2.5), (3.0, 2.0, 2.5))
    assert exact["abs_log2_scale_error"] == 0.0 and exact["scale_ratio"] == 1.0

    double_s = compute_atlas_scale_error_log2((6.0, 4.0, 5.0), (3.0, 2.0, 2.5))
    half_s = compute_atlas_scale_error_log2((1.5, 1.0, 1.25), (3.0, 2.0, 2.5))
    assert abs(double_s["abs_log2_scale_error"] - 1.0) < 1e-4
    assert abs(half_s["abs_log2_scale_error"] - 1.0) < 1e-4

    empty_s = compute_atlas_scale_error_log2((0.0, 0.0, 0.0), (3.0, 2.0, 2.5))
    assert empty_s["abs_log2_scale_error"] == 4.0


def test_stage7_unified_0_1_4_view_formatter_and_drop_anchors_ablation():
    anchors = sample_fps_scale_anchors(np.full((24, 24), 6.4, dtype=np.float64), max_anchors=16)
    pack = build_standard_4view_rice_frames((0.0, 0.0, 1.2), radius=2.0)

    c0 = format_atlas_spectrum_conditioning(0, scale_anchors=anchors)
    assert "0 Input Views" in c0 and "diag(1, 1, 1, -1)" in c0 and "6.40m" not in c0

    c1_with = format_atlas_spectrum_conditioning(1, scale_anchors=anchors, drop_anchors=False)
    assert "1 Input View Attached" in c1_with and "16 FPS Metric Scale Anchors" in c1_with and "6.40m" in c1_with

    c1_drop = format_atlas_spectrum_conditioning(1, scale_anchors=anchors, drop_anchors=True)
    assert "DROPPED" in c1_drop and "6.40m" not in c1_drop

    c4 = format_atlas_spectrum_conditioning(
        4,
        scale_anchors=anchors,
        visual_hull_4view_extents_m=[4.2, 2.8, 3.1],
        ortho_scale_m=5.2,
        rice_relative=pack["rice_relative"],
    )
    assert "4 Input Views Attached" in c4 and "visual_hull_4view_extents_m=[4.200, 2.800, 3.100]" in c4

    obs = format_v7_keyframe_observation(
        {"render_grid_path": "/tmp/g.png", "total_vertices": 24, "floating_count": 1, "overlap_count": 0, "geonodes_ok": True},
        turn_idx=1,
    )
    assert "Needs Repair" in obs and "surgical `edit`" in obs


def test_stage7_anti_hacking_metric_scale_reward():
    v_ok_exact = {
        "total_vertices": 24,
        "floating_count": 0,
        "overlap_count": 0,
        "proportions_ok": True,
        "glb_ok": True,
        "geonodes_ok": True,
        "world_extents": [4.0, 2.0, 3.0],
    }
    v_ok_wrong_scale = {**v_ok_exact, "world_extents": [9.2, 4.6, 6.9]}
    ast_ok = {"syntax_ok": True, "blender42_api_ok": True}

    # safeagents block -> 0.0 unconditionally
    assert compute_v7_atlas_reward(True, True, v_ok_exact, ast_ok, 0.9, 3, True, 4, [4.0, 2.0, 3.0]) == 0.0

    # Failed pytest cannot harvest scale or VLM bonus
    r_fail = compute_v7_atlas_reward(False, False, v_ok_exact, ast_ok, 0.99, 2, True, 4, [4.0, 2.0, 3.0])
    assert r_fail <= 0.30

    # Exact metric scale match on 1-view/4-view strictly beats 2.3x scale mismatch
    r_exact = compute_v7_atlas_reward(True, False, v_ok_exact, ast_ok, 0.85, 3, True, 1, [4.0, 2.0, 3.0])
    r_wrong = compute_v7_atlas_reward(True, False, v_ok_wrong_scale, ast_ok, 0.85, 3, True, 1, [4.0, 2.0, 3.0])
    assert r_exact > r_wrong + 0.25


def test_stage7_tasks_zero_workspace_scale_leakage_and_ast_clean():
    train_tasks, bench_tasks = build_all_stage7_atlas_tasks()
    assert len(train_tasks) == 72 and len(bench_tasks) == 36

    train_scenes = {t["scene_id"] for t in train_tasks}
    bench_scenes = {t["scene_id"] for t in bench_tasks}
    assert len(train_scenes) == 24 and len(bench_scenes) == 12
    assert not (train_scenes & bench_scenes)

    train_blob = json.dumps(train_tasks)
    for b_sid in bench_scenes:
        assert b_sid not in train_blob

    for t in train_tasks + bench_tasks:
        gold_code = t["gold_patch"]["src/build_scene.py"]
        ast_rep = check_blender42_script_ast(gold_code)
        assert ast_rep["syntax_ok"] is True and ast_rep["blender42_api_ok"] is True

        # Ensure hidden target metric dimensions never leak inside workspace prompt, files, or test_files!
        hidden_ext = t["atlas_spec"]["expected_extents"]
        workspace_blob = t["prompt"] + "\n" + json.dumps(t["files"]) + "\n" + json.dumps(t["test_files"])
        assert "expected_extents" not in workspace_blob
        assert str(hidden_ext) not in workspace_blob


def test_stage7_hf_jobs_v7_launcher_dry_run():
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        ["bash", str(repo_root / "harbor_grpo" / "launcher_hf_jobs_v7.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert "focustiki/eigentiki-v6-blender-vl" in proc.stdout
    assert "focustiki/eigentiki-blender-v7-atlas" in proc.stdout
    assert "focustiki/eigentiki-v7-atlas-blender" in proc.stdout


def test_stage7_decontamination_index_and_space_studio_v7_syntax():
    import ast
    from harbor_grpo.curate_hf_blender_v6 import is_contaminated
    from harbor_grpo.curate_hf_blender_v7_atlas import build_stage7_decontamination_index

    repo_root = Path(__file__).resolve().parents[1]
    f_names, f_grams = build_stage7_decontamination_index(repo_root, include_humaneval=False)
    assert "s7bench_7a_30_colonnade" in f_names
    assert "s7bench_7b_30_portal_1view_anchored" in f_names

    s7_bench = json.loads((repo_root / "benchmarks" / "blender_stage7_atlas_bench.json").read_text(encoding="utf-8"))
    assert is_contaminated(s7_bench[0]["prompt"], "import bpy", f_names, f_grams) is True
    assert is_contaminated("Build a small octagonal lighthouse tower with lantern dome.", "import bpy", f_names, f_grams) is False

    app_py = repo_root / "space_studio_v7" / "app.py"
    ast.parse(app_py.read_text(encoding="utf-8"), filename=str(app_py))

