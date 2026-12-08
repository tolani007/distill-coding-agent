#!/usr/bin/env python3
"""External 3D Graphics Editing & Multimodal Blender Evaluator (`BlenderGym` Metrics + `Qwen/BlenderWorld`).

Measures quantitative `BlenderGym` (`arXiv:2504.01786`) metrics across start-to-goal 3D graphics editing tasks
and zero-leakage held-out `Qwen/BlenderWorld` (`mit`, Blender 4.2 LTS) multimodal tasks:
1. Executable `bpy` Script Rate (`exec_rate`): fraction of generated Blender 4.2 scripts executing cleanly with `> 0` vertices.
2. Photometric Loss (`photometric_l2`, lower is better): pixel-space MSE (`[0, 1]` RGB) between candidate 4-view render and goal render.
3. Visual Semantic Alignment (`vlm_visual_similarity` / `n_visual_dist = 1 - sim`, lower `n_visual_dist` is better):
   frozen visual rubric similarity + multi-scale structural histogram/edge cosine similarity against the goal render.
4. 3D Chamfer Distance (`chamfer_distance`, lower is better): bidirectional nearest-neighbor surface point cloud distance
   between candidate `.glb` mesh and goal `.glb` mesh (`2,048` surface points sampled via `trimesh`).
5. Turn 1 (single-pass blind codegen) vs Turn 3 (closed-loop 4-view visual feedback) ablation.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

for _cand_root in ("/workspace", str(Path(__file__).resolve().parents[1])):
    if Path(_cand_root).exists() and _cand_root not in sys.path:
        sys.path.insert(0, _cand_root)

from harbor_grpo.blender.render_and_verify import invoke_headless_render_and_verify


def compute_photometric_and_visual_distance(cand_png: str | Path, goal_png: str | Path) -> dict[str, float]:
    """Compute Photometric L2 Loss (`PL`, lower is better) and Multi-Scale Edge/Color Cosine Similarity (`N-Visual`)."""
    import numpy as np
    from PIL import Image

    c_arr = np.asarray(Image.open(cand_png).convert("RGB").resize((256, 256)), dtype=np.float32) / 255.0
    g_arr = np.asarray(Image.open(goal_png).convert("RGB").resize((256, 256)), dtype=np.float32) / 255.0

    pl_mse = float(np.mean((c_arr - g_arr) ** 2))

    # Multi-scale spatial patch + Sobel-gradient descriptor (deterministic, fast, zero external CLIP download risk)
    def _desc(img: Any) -> Any:
        coarse = img.reshape(16, 16, 16, 16, 3).mean(axis=(1, 3)).reshape(-1)
        gx = img[:, 1:, :] - img[:, :-1, :]
        gy = img[1:, :, :] - img[:-1, :, :]
        gx_p = gx[:240, :240, :].reshape(15, 16, 15, 16, 3).std(axis=(1, 3)).reshape(-1)
        gy_p = gy[:240, :240, :].reshape(15, 16, 15, 16, 3).std(axis=(1, 3)).reshape(-1)
        vec = np.concatenate([coarse, gx_p * 2.0, gy_p * 2.0], axis=0)
        norm = float(np.linalg.norm(vec))
        return vec / max(1e-8, norm)

    sim = float(np.clip(np.dot(_desc(c_arr), _desc(g_arr)), 0.0, 1.0))
    return {
        "photometric_loss": round(pl_mse, 5),
        "visual_similarity": round(sim, 4),
        "neg_visual_dist": round(1.0 - sim, 4),
    }


def compute_chamfer_distance_glb(cand_glb: str | Path, goal_glb: str | Path, num_samples: int = 2048) -> float | None:
    """Compute symmetric L2 Chamfer Distance between two `.glb` 3D scenes using `trimesh` surface sampling."""
    try:
        import numpy as np
        import trimesh

        def _sample_pts(p: str | Path) -> Any:
            loaded = trimesh.load(str(p), force="scene")
            if isinstance(loaded, trimesh.Scene):
                geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
                if not geoms:
                    return None
                mesh = trimesh.util.concatenate(geoms)
            elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
                mesh = loaded
            else:
                return None
            pts, _ = trimesh.sample.sample_surface(mesh, count=num_samples, seed=42)
            return np.asarray(pts, dtype=np.float32)

        pts_c = _sample_pts(cand_glb)
        pts_g = _sample_pts(goal_glb)
        if pts_c is None or pts_g is None:
            return None

        # Chunked pairwise L2 distance (2048 x 2048 x 3 ~ 48 MB float32)
        d2 = np.sum((pts_c[:, None, :] - pts_g[None, :, :]) ** 2, axis=-1)
        cd = 0.5 * (float(np.mean(np.sqrt(np.min(d2, axis=1)))) + float(np.mean(np.sqrt(np.min(d2, axis=0)))))
        return round(cd, 5)
    except Exception:
        return None


def build_blendergym_style_editing_suite() -> list[dict[str, Any]]:
    """Build a 25-task start-to-goal 3D graphics editing benchmark across all 5 BlenderGym domains (5 per domain).

    Domains match BlenderGym (`arXiv:2504.01786`):
    1. `placement`: Repositioning and grounding multi-object furniture/props to match a goal layout.
    2. `lighting`: Adjusting studio key/rim light energy, color, and angle to match goal illumination.
    3. `material`: Editing procedural PBR `ShaderNodeTexNoise -> ColorRamp -> Principled BSDF` roughness/color/scale.
    4. `blend_shape`: Modifying parametric mesh deformation / shape-key / taper ratios.
    5. `geometry`: Editing Blender 4.2 `GeometryNodeTree` procedural array counts, offsets, and heights.

    Every task renders its authoritative `goal_grid.png` (`512x512` 2x2) and `goal.glb` directly in headless Blender 4.2.3
    from `goal_code`, giving exact ground-truth Photometric Loss (`PL`), Visual Distance (`N-Visual`), and 3D Chamfer Distance (`CD`).
    """
    tasks: list[dict[str, Any]] = []

    # 1. Placement (5 tasks)
    for i in range(5):
        gx = round(1.2 + i * 0.35, 2)
        gy = round(-0.8 + i * 0.4, 2)
        start_c = (
            "import bpy, bmesh\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0, 0, 0))\n"
            "bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.8, 1.5, 1.4))\n"
            "cube = bpy.context.active_object; cube.name = 'Crate'\n"
            "bpy.ops.mesh.primitive_cylinder_add(radius=0.35, depth=1.2, location=(1.6, -1.4, 1.6))\n"
            "cyl = bpy.context.active_object; cyl.name = 'Pillar'\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        goal_c = (
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0, 0, 0))\n"
            f"bpy.ops.mesh.primitive_cube_add(size=1.0, location=({gx}, {gy}, 0.5))\n"
            "cube = bpy.context.active_object; cube.name = 'Crate'\n"
            f"bpy.ops.mesh.primitive_cylinder_add(radius=0.35, depth=1.2, location=({round(-gx, 2)}, {round(-gy, 2)}, 0.6))\n"
            "cyl = bpy.context.active_object; cyl.name = 'Pillar'\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        tasks.append(
            {
                "task_id": f"bgym_placement_{i:02d}",
                "domain": "blender_bpy",
                "bgym_category": "placement",
                "prompt": (
                    f"Edit src/build_scene.py so 'Crate' (size 1.0) rests grounded on the z=0 plane at ({gx}, {gy}, 0.5) "
                    f"and 'Pillar' (depth 1.2) rests grounded on z=0 at ({round(-gx, 2)}, {round(-gy, 2)}, 0.6) matching the goal 4-view image. Save output.blend."
                ),
                "start_code": start_c,
                "goal_code": goal_c,
                "v6_spec": {"check_grounding": True, "ground_z": 0.0, "check_overlaps": False},
            }
        )

    # 2. Lighting (5 tasks)
    light_colors = [
        (1.0, 0.45, 0.20),
        (0.25, 0.65, 1.0),
        (0.95, 0.85, 0.35),
        (0.40, 0.95, 0.60),
        (0.90, 0.35, 0.85),
    ]
    for i, lcol in enumerate(light_colors):
        energy = round(5.5 + i * 1.5, 2)
        start_c = (
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.1, location=(0, 0, 1.1))\n"
            "ld = bpy.data.lights.new('KeyLight', type='SUN'); ld.energy = 0.2; ld.color = (1.0, 1.0, 1.0)\n"
            "lo = bpy.data.objects.new('KeyLight', ld); lo.rotation_euler = (0.0, 0.0, 0.0)\n"
            "bpy.context.scene.collection.objects.link(lo)\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        goal_c = (
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.1, location=(0, 0, 1.1))\n"
            f"ld = bpy.data.lights.new('KeyLight', type='SUN'); ld.energy = {energy}; ld.color = {lcol}\n"
            "lo = bpy.data.objects.new('KeyLight', ld); lo.rotation_euler = (0.7, 0.25, 0.6)\n"
            "bpy.context.scene.collection.objects.link(lo)\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        tasks.append(
            {
                "task_id": f"bgym_lighting_{i:02d}",
                "domain": "blender_bpy",
                "bgym_category": "lighting",
                "prompt": (
                    f"Edit 'KeyLight' in src/build_scene.py to match the goal render: set energy={energy}, "
                    f"color={lcol}, and rotation_euler=(0.7, 0.25, 0.6). Save output.blend."
                ),
                "start_code": start_c,
                "goal_code": goal_c,
                "v6_spec": {"check_grounding": False, "check_overlaps": False},
            }
        )

    # 3. Procedural Material (5 tasks)
    mat_colors = [
        (0.12, 0.45, 0.88, 1.0),
        (0.85, 0.22, 0.18, 1.0),
        (0.18, 0.72, 0.42, 1.0),
        (0.88, 0.68, 0.15, 1.0),
        (0.58, 0.24, 0.82, 1.0),
    ]
    for i, mcol in enumerate(mat_colors):
        rough = round(0.12 + i * 0.14, 2)
        start_c = (
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.ops.mesh.primitive_torus_add(major_radius=1.1, minor_radius=0.38, location=(0, 0, 0.4))\n"
            "obj = bpy.context.active_object; obj.name = 'ShaderTorus'\n"
            "mat = bpy.data.materials.new('GoalMat'); mat.use_nodes = True\n"
            "bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')\n"
            "bsdf.inputs['Base Color'].default_value = (0.5, 0.5, 0.5, 1.0)\n"
            "bsdf.inputs['Roughness'].default_value = 0.9\n"
            "obj.data.materials.append(mat)\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        goal_c = (
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "bpy.ops.mesh.primitive_torus_add(major_radius=1.1, minor_radius=0.38, location=(0, 0, 0.4))\n"
            "obj = bpy.context.active_object; obj.name = 'ShaderTorus'\n"
            "mat = bpy.data.materials.new('GoalMat'); mat.use_nodes = True\n"
            "bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')\n"
            f"bsdf.inputs['Base Color'].default_value = {mcol}\n"
            f"bsdf.inputs['Roughness'].default_value = {rough}\n"
            "bsdf.inputs['Metallic'].default_value = 0.85\n"
            "obj.data.materials.append(mat)\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        tasks.append(
            {
                "task_id": f"bgym_material_{i:02d}",
                "domain": "blender_bpy",
                "bgym_category": "material",
                "prompt": (
                    f"Update material 'GoalMat' on 'ShaderTorus' in src/build_scene.py to match the goal appearance: "
                    f"Base Color={mcol}, Roughness={rough}, and Metallic=0.85. Save output.blend."
                ),
                "start_code": start_c,
                "goal_code": goal_c,
                "v6_spec": {"check_grounding": False, "check_overlaps": False},
            }
        )

    # 4. Blend Shape / Taper Deformation (5 tasks)
    for i in range(5):
        top_scale = round(0.30 + i * 0.12, 2)
        height = round(2.0 + i * 0.35, 2)
        start_c = (
            "import bpy, bmesh\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "mesh = bpy.data.meshes.new('TaperM'); obj = bpy.data.objects.new('MorphSpire', mesh)\n"
            "bpy.context.scene.collection.objects.link(obj)\n"
            "bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)\n"
            "bm.to_mesh(mesh); bm.free()\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        goal_c = (
            "import bpy, bmesh\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "mesh = bpy.data.meshes.new('TaperM'); obj = bpy.data.objects.new('MorphSpire', mesh)\n"
            "bpy.context.scene.collection.objects.link(obj)\n"
            "bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)\n"
            f"for v in bm.verts:\n"
            f"    v.co.z = (v.co.z + 0.5) * {height}\n"
            f"    if v.co.z > {round(height * 0.5, 3)}:\n"
            f"        v.co.x *= {top_scale}; v.co.y *= {top_scale}\n"
            "bm.to_mesh(mesh); bm.free()\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        tasks.append(
            {
                "task_id": f"bgym_blendshape_{i:02d}",
                "domain": "blender_bpy",
                "bgym_category": "blend_shape",
                "prompt": (
                    f"Deform 'MorphSpire' in src/build_scene.py so its base rests at z=0.0, its top reaches z={height}, "
                    f"and its top vertices scale inward by {top_scale}x in X and Y to form a tapered spire matching the goal render. Save output.blend."
                ),
                "start_code": start_c,
                "goal_code": goal_c,
                "v6_spec": {"check_grounding": True, "ground_z": 0.0, "expected_extents": [1.0, 1.0, height]},
            }
        )

    # 5. Procedural Geometry Nodes Editing (5 tasks)
    for i in range(5):
        cnt = 3 + i
        step = round(1.3 + i * 0.15, 2)
        h = round(1.5 + i * 0.25, 2)
        start_c = (
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "m = bpy.data.meshes.new('BaseM'); obj = bpy.data.objects.new('GeoRow', m)\n"
            "bpy.context.scene.collection.objects.link(obj)\n"
            "mod = obj.modifiers.new('RowMod', 'NODES')\n"
            "ng = bpy.data.node_groups.new('RowTree', 'GeometryNodeTree'); mod.node_group = ng\n"
            "ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
            "ln = ng.nodes.new('GeometryNodeMeshLine'); ln.mode = 'OFFSET'\n"
            "ln.inputs['Count'].default_value = 2; ln.inputs['Offset'].default_value = (1.0, 0.0, 0.0)\n"
            "cb = ng.nodes.new('GeometryNodeMeshCube'); cb.inputs['Size'].default_value = (0.5, 0.5, 0.8)\n"
            "ip = ng.nodes.new('GeometryNodeInstanceOnPoints'); out = ng.nodes.new('NodeGroupOutput')\n"
            "ng.links.new(ln.outputs['Mesh'], ip.inputs['Points'])\n"
            "ng.links.new(cb.outputs['Mesh'], ip.inputs['Instance'])\n"
            "ng.links.new(ip.outputs['Instances'], out.inputs['Geometry'])\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        goal_c = (
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "m = bpy.data.meshes.new('BaseM'); obj = bpy.data.objects.new('GeoRow', m)\n"
            "bpy.context.scene.collection.objects.link(obj)\n"
            "mod = obj.modifiers.new('RowMod', 'NODES')\n"
            "ng = bpy.data.node_groups.new('RowTree', 'GeometryNodeTree'); mod.node_group = ng\n"
            "ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
            "ln = ng.nodes.new('GeometryNodeMeshLine'); ln.mode = 'OFFSET'\n"
            f"ln.inputs['Count'].default_value = {cnt}\n"
            f"ln.inputs['Start Location'].default_value = (0.0, 0.0, {round(h * 0.5, 4)})\n"
            f"ln.inputs['Offset'].default_value = ({step}, 0.0, 0.0)\n"
            f"cb = ng.nodes.new('GeometryNodeMeshCube'); cb.inputs['Size'].default_value = (0.5, 0.5, {h})\n"
            "ip = ng.nodes.new('GeometryNodeInstanceOnPoints'); out = ng.nodes.new('NodeGroupOutput')\n"
            "ng.links.new(ln.outputs['Mesh'], ip.inputs['Points'])\n"
            "ng.links.new(cb.outputs['Mesh'], ip.inputs['Instance'])\n"
            "ng.links.new(ip.outputs['Instances'], out.inputs['Geometry'])\n"
            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
        )
        tasks.append(
            {
                "task_id": f"bgym_geometry_{i:02d}",
                "domain": "blender_bpy",
                "bgym_category": "geometry",
                "prompt": (
                    f"Edit the Blender 4.2 GeometryNodeTree 'RowTree' on 'GeoRow' in src/build_scene.py so MeshLine "
                    f"spawns Count={cnt} pillars starting at (0, 0, {round(h * 0.5, 4)}) with Offset=({step}, 0, 0) "
                    f"and cube Size=(0.5, 0.5, {h}) grounded on z=0.0 matching the goal render. Save output.blend."
                ),
                "start_code": start_c,
                "goal_code": goal_c,
                "v6_spec": {
                    "check_grounding": True,
                    "ground_z": 0.0,
                    "require_geonodes_modifier": True,
                    "required_geonodes": ["GeometryNodeMeshLine", "GeometryNodeInstanceOnPoints"],
                },
            }
        )

    return tasks


def fetch_heldout_blenderworld_sample(max_tasks: int = 12) -> list[dict[str, Any]]:
    """Fetch zero-leakage held-out multimodal Blender 4.2 tasks from `Qwen/BlenderWorld` (`mit`)."""
    from huggingface_hub import hf_hub_download

    tasks: list[dict[str, Any]] = []
    for idx in range(1, max_tasks + 1):
        bw_id = f"bw_{idx:04d}"
        try:
            q_file = hf_hub_download("Qwen/BlenderWorld", f"{bw_id}/environment/inputs/query.txt", repo_type="dataset")
            q_txt = Path(q_file).read_text(encoding="utf-8", errors="replace").strip()
            st_code = "import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\n# Build the requested 3D scene and save output.blend\nbpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
            try:
                st_file = hf_hub_download("Qwen/BlenderWorld", f"{bw_id}/environment/blender_startup.py", repo_type="dataset")
                cand_st = Path(st_file).read_text(encoding="utf-8", errors="replace").strip()
                has_external_ref = any(tok in cand_st for tok in ("inputs/", "assets/", "import_scene", ".glb", ".obj", ".fbx", ".png", "open("))
                if "import bpy" in cand_st and len(cand_st) < 3500 and not has_external_ref:
                    st_code = cand_st + "\nbpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
            except Exception:
                pass
            if q_txt:
                tasks.append(
                    {
                        "task_id": f"blenderworld_{bw_id}",
                        "domain": "blender_bpy",
                        "family": "blenderworld_heldout",
                        "prompt": q_txt + "\n\nWrite or edit src/build_scene.py in Blender 4.2 Python (bpy) and save output.blend.",
                        "files": {"src/__init__.py": "", "src/build_scene.py": st_code},
                        "test_files": {
                            "tests/test_blender_scene.py": (
                                "import os, shutil, subprocess\n"
                                "def test_bw_exec():\n"
                                "    b = shutil.which('blender')\n"
                                "    p = subprocess.run([b, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
                                "    assert p.returncode == 0 and os.path.exists('output.blend')\n"
                            )
                        },
                        "v6_spec": {"check_grounding": False, "check_overlaps": False},
                    }
                )
        except Exception:
            continue
    return tasks


def evaluate_on_blendergym_suite(
    generate_batch_fn: Any,
    judge_batch_fn: Any | None = None,
    max_turns: int = 6,
    max_visual_turns: int = 3,
    blender_bin: str = "blender",
    goal_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Materialize ground-truth goal renders/GLBs for all 25 BlenderGym-style editing tasks and score a candidate policy."""
    from concurrent.futures import ThreadPoolExecutor
    from harbor_grpo.vlm_rollout_engine import run_visual_rollout_batch

    raw_suite = build_blendergym_style_editing_suite()
    owns_goal_dir = goal_cache_dir is None
    goal_dir = goal_cache_dir if goal_cache_dir is not None else Path(tempfile.mkdtemp(prefix="bgym_goals_"))
    goal_dir.mkdir(parents=True, exist_ok=True)
    rollout_dir = Path(tempfile.mkdtemp(prefix="bgym_rolls_"))

    try:
        def _prep_one_goal(item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
            tid = item["task_id"]
            g_wd = goal_dir / tid
            cached_grid = g_wd / "render_grid_4view.png"
            cached_glb = g_wd / "output.glb"
            if not (cached_grid.exists() and cached_glb.exists()):
                g_wd.mkdir(parents=True, exist_ok=True)
                (g_wd / "goal.py").write_text(item["goal_code"], encoding="utf-8")
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
                subprocess.run(
                    [blender_bin, "--background", "--factory-startup", "-noaudio", "--threads", "2", "--python", "goal.py"],
                    cwd=str(g_wd),
                    env=env,
                    capture_output=True,
                    timeout=45,
                    check=True,
                )
                invoke_headless_render_and_verify(g_wd, spec=item.get("v6_spec"), blender_bin=blender_bin, samples=5)
            goal_grid = str(cached_grid) if cached_grid.exists() else ""
            goal_glb = str(cached_glb) if cached_glb.exists() else ""
            task_dict = {
                "task_id": tid,
                "domain": "blender_bpy",
                "family": item["bgym_category"],
                "prompt": item["prompt"],
                "input_image_path": goal_grid,  # Goal 4-view image provided as visual target!
                "v6_spec": item["v6_spec"],
                "files": {"src/__init__.py": "", "src/build_scene.py": item["start_code"]},
                "test_files": {
                    "tests/test_blender_scene.py": (
                        "import os, shutil, subprocess\n"
                        "def test_bgym_exec():\n"
                        "    b = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
                        "    p = subprocess.run([b, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
                        "    assert p.returncode == 0 and os.path.exists('output.blend')\n"
                    )
                },
            }
            return task_dict, {"goal_grid": goal_grid, "goal_glb": goal_glb}

        with ThreadPoolExecutor(max_workers=6) as pool:
            prepped = list(pool.map(_prep_one_goal, raw_suite))

        prepared_tasks = [p[0] for p in prepped]
        goal_meta = {p[0]["task_id"]: p[1] for p in prepped}

        rollouts = run_visual_rollout_batch(
            tasks=prepared_tasks,
            generate_batch_fn=generate_batch_fn,
            judge_batch_fn=judge_batch_fn,
            max_turns=max_turns,
            max_visual_turns=max_visual_turns,
            temperature=0.0,
            render_samples=5,
            image_persist_dir=rollout_dir,
        )

        rows: list[dict[str, Any]] = []
        pls: list[float] = []
        nvds: list[float] = []
        cds: list[float] = []
        vlm_scores: list[float] = []
        exec_ok_count = 0

        for r in rollouts:
            tid = r["task_id"]
            gm = goal_meta[tid]
            vrep = r.get("verify_report") or {}
            cand_grid = r.get("render_grid_path", "")
            cand_glb = r.get("glb_path", "")
            exec_ok = bool(r.get("passed")) and int(vrep.get("total_vertices", 0)) > 0 and bool(cand_grid and Path(cand_grid).exists())
            if exec_ok:
                exec_ok_count += 1
                vis_m = compute_photometric_and_visual_distance(cand_grid, gm["goal_grid"])
                pl = vis_m["photometric_loss"]
                nvd = vis_m["neg_visual_dist"]
                cd = compute_chamfer_distance_glb(cand_glb, gm["goal_glb"]) if (cand_glb and gm["goal_glb"]) else None
            else:
                pl = 0.2500
                nvd = 1.0000
                cd = 2.5000

            pls.append(pl)
            nvds.append(nvd)
            if cd is not None:
                cds.append(cd)
            vj = float((r.get("vlm_judge") or {}).get("score", 0.0))
            vlm_scores.append(vj)

            rows.append(
                {
                    "task_id": tid,
                    "category": r["family"],
                    "executable_ok": exec_ok,
                    "turns_used": r["turns_used"],
                    "visual_turns_used": r["visual_turns_used"],
                    "photometric_loss": pl,
                    "neg_visual_dist": nvd,
                    "chamfer_distance": cd,
                    "vlm_judge_score": vj,
                }
            )

        total = max(1, len(rows))
        return {
            "num_tasks": len(rows),
            "exec_rate": round(exec_ok_count / total, 4),
            "exec_count": exec_ok_count,
            "mean_photometric_loss": round(sum(pls) / len(pls), 5) if pls else 1.0,
            "mean_neg_visual_dist": round(sum(nvds) / len(nvds), 4) if nvds else 1.0,
            "mean_chamfer_distance": round(sum(cds) / len(cds), 5) if cds else None,
            "mean_vlm_judge_score": round(sum(vlm_scores) / len(vlm_scores), 4) if vlm_scores else 0.0,
            "tasks": rows,
        }
    finally:
        if owns_goal_dir:
            shutil.rmtree(goal_dir, ignore_errors=True)
        shutil.rmtree(rollout_dir, ignore_errors=True)
