#!/usr/bin/env python3
"""Stage 6 (`eigentiki-v6-blender-vl`) Unit, 3D Geometry, VLM Processor, and Anti-Hacking Tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import tempfile

from PIL import Image
import pytest

from harbor_grpo.blender.build_stage6_tasks import build_all_stage6_tasks
from harbor_grpo.blender.render_and_verify import (
    check_blender42_script_ast,
    check_proportions,
    composite_4view_grid,
    composite_4view_grid_numpy,
    find_floating_components_bfs,
    find_overlapping_structural_pairs,
    split_mesh_into_connected_components,
)
from harbor_grpo.vllm_vlm_lora_worker import parse_vlm_judge_json
from harbor_grpo.vlm_processor import (
    QWEN25_VL_ENDOFTEXT_ID,
    QWEN25_VL_IMAGE_PAD_ID,
    QWEN25_VL_IM_END_ID,
    QWEN25_VL_IM_START_ID,
    QWEN25_VL_STOP_TOKEN_IDS,
    V6_LLM_ONLY_LORA_REGEX,
    build_assistant_action_mask,
    compact_multimodal_messages,
    to_qwen_vl_chat_messages,
    verify_image_pad_parity,
)
from harbor_grpo.vlm_rollout_engine import compute_v6_visual_3d_reward


def _make_box_component(name: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> dict:
    verts = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 4, 7, 3),
        (1, 2, 6, 5),
    ]
    return {"name": name, "vertices": verts, "faces": faces}


def test_stage6_blender42_ast_and_geonodes_checks():
    bad_code = (
        "import bpy\n"
        "ng = bpy.data.node_groups.new('G', 'GeometryNodeTree')\n"
        "ng.inputs.new('NodeSocketGeometry', 'Geometry')\n"
        "n = mat.node_tree.nodes.new('ShaderNodeTexMusgrave')\n"
        "bsdf.inputs['Specular'].default_value = 0.5\n"
        "bpy.ops.export_scene.obj(filepath='x.obj')\n"
    )
    bad_rep = check_blender42_script_ast(bad_code)
    assert bad_rep["syntax_ok"] is True
    assert bad_rep["blender42_api_ok"] is False
    assert len(bad_rep["issues"]) >= 3

    good_code = (
        "import bpy\n"
        "ng = bpy.data.node_groups.new('G', 'GeometryNodeTree')\n"
        "ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "bsdf.inputs['Specular IOR Level'].default_value = 0.5\n"
        "bpy.ops.wm.obj_export(filepath='x.obj')\n"
    )
    good_rep = check_blender42_script_ast(good_code)
    assert good_rep["syntax_ok"] is True
    assert good_rep["blender42_api_ok"] is True
    assert good_rep["uses_geonodes"] is True
    assert good_rep["uses_interface_new_socket"] is True


def test_stage6_ground_bfs_catches_floating_and_cup_on_floating_table():
    # Case 1: Grounded 4-legged table + tabletop + cup on tabletop -> 0 floating
    grounded_scene = [
        _make_box_component("Leg0", -0.9, -0.75, -0.5, -0.35, 0.0, 0.8),
        _make_box_component("Leg1", 0.75, 0.9, -0.5, -0.35, 0.0, 0.8),
        _make_box_component("Leg2", -0.9, -0.75, 0.35, 0.5, 0.0, 0.8),
        _make_box_component("Leg3", 0.75, 0.9, 0.35, 0.5, 0.0, 0.8),
        _make_box_component("TableTop", -1.0, 1.0, -0.6, 0.6, 0.8, 0.92),
        _make_box_component("CupOnTop", -0.1, 0.1, -0.1, 0.1, 0.92, 1.15),
    ]
    res_ok = find_floating_components_bfs(grounded_scene, ground_z=0.0, contact_eps=0.025)
    assert res_ok["floating_count"] == 0

    # Case 2: Cup resting on a FLOATING table (legs start at z=0.40 instead of z=0.0) -> ALL 6 float!
    floating_table_scene = [
        _make_box_component("Leg0", -0.9, -0.75, -0.5, -0.35, 0.40, 1.20),
        _make_box_component("Leg1", 0.75, 0.9, -0.5, -0.35, 0.40, 1.20),
        _make_box_component("Leg2", -0.9, -0.75, 0.35, 0.5, 0.40, 1.20),
        _make_box_component("Leg3", 0.75, 0.9, 0.35, 0.5, 0.40, 1.20),
        _make_box_component("TableTop", -1.0, 1.0, -0.6, 0.6, 1.20, 1.32),
        _make_box_component("CupOnFloatingTable", -0.1, 0.1, -0.1, 0.1, 1.32, 1.55),
    ]
    res_float_all = find_floating_components_bfs(floating_table_scene, ground_z=0.0, contact_eps=0.025)
    assert res_float_all["floating_count"] == 6
    assert "CupOnFloatingTable" in res_float_all["floating_names"]

    # Case 3: Small cube floating in the empty air UNDERNEATH the grounded hollow table -> caught as floating!
    under_table_scene = grounded_scene + [
        _make_box_component("FloatingOrbUnderTable", -0.1, 0.1, -0.1, 0.1, 0.30, 0.50),
    ]
    res_under = find_floating_components_bfs(under_table_scene, ground_z=0.0, contact_eps=0.025)
    assert res_under["floating_count"] == 1
    assert res_under["floating_names"] == ["FloatingOrbUnderTable"]


def test_stage6_inward_shrunk_overlap_allows_flush_walls_blocks_collisions():
    # Flush L-corner walls resting flush on a floor slab (0.0m shared boundary faces) -> 0 overlaps
    floor = _make_box_component("Floor", -2.0, 2.0, -1.6, 1.6, 0.0, 0.20)
    north_wall = _make_box_component("NorthWall", -2.0, 2.0, 1.4, 1.6, 0.20, 2.40)
    west_wall_flush = _make_box_component("WestWallFlush", -2.0, -1.8, -1.6, 1.4, 0.20, 2.40)
    pedestal_inside_room = _make_box_component("CenterPedestal", -0.3, 0.3, -0.3, 0.3, 0.20, 1.10)

    ok_res = find_overlapping_structural_pairs([floor, north_wall, west_wall_flush, pedestal_inside_room], shrink_eps=0.006)
    assert ok_res["overlap_count"] == 0

    # Colliding WestWall cutting straight through NorthWall and Floor -> >= 2 overlaps!
    west_wall_colliding = _make_box_component("WestWallColliding", -2.0, -1.8, -1.6, 1.9, 0.05, 2.40)
    bad_res = find_overlapping_structural_pairs([floor, north_wall, west_wall_colliding], shrink_eps=0.006)
    assert bad_res["overlap_count"] >= 2

    # Disconnected sub-components inside one joined mesh split cleanly
    joined_verts = floor["vertices"] + [(x, y, z + 2.0) for (x, y, z) in pedestal_inside_room["vertices"]]
    joined_faces = floor["faces"] + [tuple(i + 8 for i in f) for f in pedestal_inside_room["faces"]]
    comps = split_mesh_into_connected_components("JoinedObj", joined_verts, joined_faces)
    assert len(comps) == 2


def test_stage6_composite_4view_grid_and_proportions():
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        views = {}
        colors = {"FRONT": (180, 40, 40), "SIDE": (40, 180, 60), "TOP": (40, 80, 200), "ANGLED": (200, 160, 40)}
        for k, col in colors.items():
            p = td / f"{k.lower()}.png"
            Image.new("RGB", (256, 256), col).save(p, format="PNG")
            views[k] = p
        out_grid = composite_4view_grid(views, td / "render_grid_4view.png", grid_size=512)
        assert out_grid.exists()
        assert out_grid.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        im = Image.open(out_grid)
        assert im.size == (512, 512)

        # Also verify the Pillow-free pure-numpy + stdlib zlib compositor used inside Blender 4.2.3's bundled Python
        import numpy as np

        np_tiles = {k: np.full((256, 256, 3), col, dtype=np.uint8) for k, col in colors.items()}
        out_np_grid = composite_4view_grid_numpy(np_tiles, td / "render_grid_4view_numpy.png", grid_size=512)
        assert out_np_grid.exists()
        assert out_np_grid.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        im_np = Image.open(out_np_grid)
        assert im_np.size == (512, 512)
        assert im_np.getpixel((120, 120)) == (180, 40, 40)   # FRONT (top-left)
        assert im_np.getpixel((380, 120)) == (40, 180, 60)   # SIDE (top-right)
        assert im_np.getpixel((120, 380)) == (40, 80, 200)   # TOP (bottom-left)
        assert im_np.getpixel((380, 380)) == (200, 160, 40)  # ANGLED (bottom-right)
        assert im_np.getpixel((256, 100)) == (56, 189, 248)  # Cyan crosshair divider

    assert check_proportions((4.0, 3.2, 2.4), [4.0, 3.2, 2.4], tolerance=0.05)["proportions_ok"] is True
    assert check_proportions((4.0, 3.2, 1.1), [4.0, 3.2, 2.4], tolerance=0.05)["proportions_ok"] is False


def test_stage6_vlm_lora_regex_and_multimodal_mask_invariants():
    # 1. Stop token IDs must NEVER include token ID 1 ('"' in Qwen2.5-VL)
    assert 1 not in QWEN25_VL_STOP_TOKEN_IDS
    assert set(QWEN25_VL_STOP_TOKEN_IDS) == {QWEN25_VL_IM_END_ID, QWEN25_VL_ENDOFTEXT_ID}

    # 2. V6_LLM_ONLY_LORA_REGEX matches all 7 LLM projections and rejects all ViT `visual.*` modules
    pat = re.compile(V6_LLM_ONLY_LORA_REGEX)
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        assert pat.fullmatch(f"base_model.model.model.layers.0.self_attn.{proj}") is not None
    for v_name in (
        "base_model.model.visual.blocks.0.mlp.gate_proj",
        "base_model.model.visual.blocks.12.mlp.up_proj",
        "base_model.model.visual.blocks.31.mlp.down_proj",
        "model.visual.merger.mlp.0",
    ):
        assert pat.fullmatch(v_name) is None

    # 3. Multimodal compaction & assistant action mask never trains on vision pad tokens (151655)
    with tempfile.TemporaryDirectory() as tmp:
        imgs = []
        for k in range(4):
            ip = Path(tmp) / f"g{k}.png"
            Image.new("RGB", (64, 64), (20 * k, 40, 80)).save(ip)
            imgs.append(str(ip))

        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Build portal"},
            {"role": "assistant", "content": "<think>t1</think><tool_call>[]</tool_call>"},
            {"role": "tool", "content": "out1 " + ("x" * 5000), "image_path": imgs[0]},
            {"role": "assistant", "content": "<think>t2</think><tool_call>[]</tool_call>"},
            {"role": "tool", "content": "out2", "image_path": imgs[1]},
            {"role": "assistant", "content": "<think>t3</think><tool_call>[]</tool_call>"},
            {"role": "tool", "content": "out3", "image_path": imgs[2]},
            {"role": "assistant", "content": "<think>t4</think><tool_call>[]</tool_call>"},
            {"role": "tool", "content": "out4", "image_path": imgs[3]},
        ]
        comp = compact_multimodal_messages(msgs, max_text_chars=3000, max_visual_turns=3)
        kept_imgs = [m["image_path"] for m in comp if m.get("image_path")]
        assert kept_imgs == imgs[1:]  # Sliding window kept latest 3 visual turns
        q_msgs, pil_list = to_qwen_vl_chat_messages(comp, include_pil_images=True)
        assert len(pil_list) == 3 and q_msgs[0]["role"] == "system"

    # Synthetic Qwen2.5-VL token sequence with 4 merged vision tokens (grid [1, 4, 4] -> 16 // 4 = 4 pads)
    seq = [
        QWEN25_VL_IM_START_ID, 8948, 198, 500, QWEN25_VL_IM_END_ID,
        QWEN25_VL_IM_START_ID, 872, 198, 151652,
        QWEN25_VL_IMAGE_PAD_ID, QWEN25_VL_IMAGE_PAD_ID, QWEN25_VL_IMAGE_PAD_ID, QWEN25_VL_IMAGE_PAD_ID,
        151653, 601, QWEN25_VL_IM_END_ID,
        QWEN25_VL_IM_START_ID, 77091, 198, 901, 902, 903, QWEN25_VL_IM_END_ID,
    ]
    assert verify_image_pad_parity(seq, [[1, 4, 4]]) is True
    assert verify_image_pad_parity(seq[:11], [[1, 4, 4]]) is False
    amask = build_assistant_action_mask(seq)
    assert sum(amask) == 4  # strictly [901, 902, 903, <|im_end|>]
    for idx, tid in enumerate(seq):
        if tid == QWEN25_VL_IMAGE_PAD_ID:
            assert amask[idx] == 0


def test_stage6_anti_hacking_reward_and_judge_parser():
    # Blocked rollout -> 0.0 unconditionally
    assert compute_v6_visual_3d_reward(True, True, {"floating_count": 0}, {"syntax_ok": True}, 1.0, 3) == 0.0

    # Trivial cube on a GeoNodes task (passed=False, has_geonodes_modifier=False) cannot harvest VLM bonus or full shaping
    trivial_r = compute_v6_visual_3d_reward(
        passed=False,
        safeagents_blocked=False,
        verify_report={"total_vertices": 8, "has_geonodes_modifier": False, "geonodes_ok": False, "floating_count": 0, "overlap_count": 0},
        ast_report={"syntax_ok": True, "blender42_api_ok": True},
        vlm_judge_score=0.99,
        turns_used=2,
        requires_geonodes=True,
    )
    assert trivial_r == 0.10

    # Full pass with clean 3D mesh + strong VLM rubric -> [1.0, 1.55]
    pass_r = compute_v6_visual_3d_reward(
        passed=True,
        safeagents_blocked=False,
        verify_report={"floating_count": 0, "overlap_count": 0, "proportions_ok": True, "glb_ok": True, "geonodes_ok": True},
        ast_report={"syntax_ok": True, "blender42_api_ok": True},
        vlm_judge_score=0.80,
        turns_used=3,
        requires_geonodes=True,
    )
    assert 1.45 <= pass_r <= 1.55

    parsed = parse_vlm_judge_json('Result: {"shape_match": 0.9, "grounding_and_spacing": 1.0, "lighting_and_contrast": 0.8, "artifact_free": 0.9, "critique": "Clean"}')
    assert parsed["valid"] is True and abs(parsed["score"] - 0.9) < 1e-4


def test_stage6_tasks_zero_leakage_and_hf_jobs_launcher_dry_run():
    train_tasks, bench_tasks = build_all_stage6_tasks()
    assert len(train_tasks) == 80 and len(bench_tasks) == 32
    train_ids = {t["task_id"] for t in train_tasks}
    bench_ids = {t["task_id"] for t in bench_tasks}
    assert not (train_ids & bench_ids)
    train_blob = json.dumps(train_tasks)
    for bid in bench_ids:
        assert bid not in train_blob

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        ["bash", str(repo_root / "harbor_grpo" / "launcher_hf_jobs_v6.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert "Qwen/Qwen2.5-VL-7B-Instruct" in proc.stdout
    assert "focustiki/eigentiki-v6-blender-vl" in proc.stdout


def test_stage6_curation_license_and_8gram_decontamination():
    from harbor_grpo.curate_hf_blender_v6 import (
        EXCLUDED_HF_DATASETS,
        build_stage6_decontamination_index,
        is_permissive_license,
    )
    from scripts.build_distill_dataset import is_contaminated

    for ok_lic in ("apache-2.0", "MIT", "BSD-3-Clause", "CC-BY-4.0", "CC0-1.0", "BSD-3-Clause AND MIT"):
        assert is_permissive_license(ok_lic) is True
    for bad_lic in ("cc-by-nc-sa-4.0", "CC-BY-NC-4.0", "cc-by-sa-4.0", "qwen-research", "other", None, ""):
        assert is_permissive_license(bad_lic) is False

    assert "InternRobotics/MeshCoderDataset" in EXCLUDED_HF_DATASETS
    assert "3dcodeverse/3dcodeverse-2m" in EXCLUDED_HF_DATASETS

    repo_root = Path(__file__).resolve().parents[1]
    f_names, f_grams = build_stage6_decontamination_index(repo_root, include_humaneval=False)
    assert "s6bench_6a_30_geonodes_array" in f_names
    assert "bbench_04_30_torus_studio_render" in f_names

    s6_bench = json.loads((repo_root / "benchmarks" / "blender_stage6_bench.json").read_text(encoding="utf-8"))
    leaked_prompt = s6_bench[0]["prompt"]
    assert is_contaminated(leaked_prompt, "import bpy", f_names, f_grams) is True
    assert is_contaminated("Create a brand new stone watchtower with wooden roof.", "import bpy", f_names, f_grams) is False

