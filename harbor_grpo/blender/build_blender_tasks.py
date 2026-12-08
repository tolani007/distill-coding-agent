#!/usr/bin/env python3
"""Generate 180 deterministic Headless Blender 4.2 LTS (`bpy`) tasks (150 train + 30 BlenderBench-30).

Task Families (36 tasks per family: 30 train + 6 held-out BlenderBench-30):
1. Parametric `bmesh` & Mesh Geometry (`bmesh` / `ops.mesh`, exact dimensions, vertex/face checks, applied scale).
2. Scene Hierarchy, Collections, & Constraints (`collections`, parent/child world transforms, `TRACK_TO`).
3. Procedural PBR Shader Node Graphs (`Principled BSDF`, `ShaderNodeTexNoise`, `ColorRamp`, socket links).
4. Camera Framing, Sun/Area Lighting, & Offscreen `256x256` Render Verification (`render.png` exposure & silhouette).
5. Asset Export Round-Trip (`.obj` export verified via `trimesh` geometry & bounding extents).

Each task uses the exact same schema as `repo_tasks.json` (`task_id`, `domain`, `family`, `prompt`, `files`,
`test_files`, `gold_patch`) so the same multi-turn Harbor & `run_repo_benchmark.py` harness runs both Python SWE
and headless Blender `4.2 LTS` tasks seamlessly!
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _blender_pytest_runner(verify_script_rel: str = "tests/_verify_bpy.py", blend_file: str = "output.blend") -> str:
    return (
        "import os\n"
        "import shutil\n"
        "import subprocess\n\n"
        "def test_headless_blender_scene():\n"
        "    blender_bin = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
        "    assert blender_bin, 'blender binary not found on PATH'\n"
        "    build_proc = subprocess.run(\n"
        "        [blender_bin, '--background', '--factory-startup', '--python', 'src/build_scene.py'],\n"
        "        capture_output=True, text=True, timeout=45,\n"
        "    )\n"
        "    assert build_proc.returncode == 0, f'build_scene.py failed:\\n{build_proc.stdout}\\n{build_proc.stderr}'\n"
        f"    assert os.path.exists('{blend_file}'), 'Expected {blend_file} to be saved by src/build_scene.py'\n"
        "    ver_proc = subprocess.run(\n"
        f"        [blender_bin, '--background', '{blend_file}', '--factory-startup', '--python', '{verify_script_rel}'],\n"
        "        capture_output=True, text=True, timeout=45,\n"
        "    )\n"
        "    assert ver_proc.returncode == 0 and 'BLENDER_VERIFY_OK' in ver_proc.stdout, (\n"
        "        f'Scene verification failed:\\n{ver_proc.stdout}\\n{ver_proc.stderr}'\n"
        "    )\n"
    )


def _family_1_bmesh_geometry(idx: int, is_bench: bool) -> dict:
    prefix = "bbench" if is_bench else "btrain"
    nouns = [
        "pedestal", "monolith", "plinth", "beam", "pillar", "slab",
        "obelisk", "block", "capstone", "girder", "pylon", "spar",
    ]
    obj_base = nouns[idx % len(nouns)]
    obj_name = f"{obj_base}_{prefix}_{idx:02d}"
    sx = round(1.5 + (idx % 5) * 0.5, 2)
    sy = round(1.0 + (idx % 4) * 0.5, 2)
    sz = round(2.0 + (idx % 6) * 0.5, 2)

    buggy_script = (
        "import bpy\n"
        "import bmesh\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('MeshData')\n"
        f"    obj = bpy.data.objects.new('{obj_name}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_cube(bm, size=1.0)\n"
        "    bm.to_mesh(mesh)\n"
        "    bm.free()\n"
        "    # Bug: object scale is left unapplied instead of baking dimensions (sx, sy, sz) with unit scale\n"
        f"    obj.scale = ({sx}, {sy}, {sz})\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold_script = (
        "import bpy\n"
        "import bmesh\n"
        "from mathutils import Matrix\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('MeshData')\n"
        f"    obj = bpy.data.objects.new('{obj_name}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_cube(bm, size=1.0)\n"
        f"    bmesh.ops.scale(bm, vec=({sx}, {sy}, {sz}), verts=bm.verts)\n"
        "    bm.to_mesh(mesh)\n"
        "    bm.free()\n"
        "    obj.scale = (1.0, 1.0, 1.0)\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import sys\n"
        "import bpy\n\n"
        f"obj = bpy.data.objects.get('{obj_name}')\n"
        f"assert obj is not None, 'Missing object {obj_name}'\n"
        "assert obj.type == 'MESH'\n"
        "assert len(obj.data.vertices) == 8 and len(obj.data.polygons) == 6\n"
        "for s in obj.scale:\n"
        "    assert abs(s - 1.0) < 1e-4, f'Scale not applied: {tuple(obj.scale)}'\n"
        "xs = [v.co.x for v in obj.data.vertices]\n"
        "ys = [v.co.y for v in obj.data.vertices]\n"
        "zs = [v.co.z for v in obj.data.vertices]\n"
        f"assert abs((max(xs) - min(xs)) - {sx}) < 1e-3, f'Wrong X span: {{max(xs)-min(xs)}}'\n"
        f"assert abs((max(ys) - min(ys)) - {sy}) < 1e-3, f'Wrong Y span: {{max(ys)-min(ys)}}'\n"
        f"assert abs((max(zs) - min(zs)) - {sz}) < 1e-3, f'Wrong Z span: {{max(zs)-min(zs)}}'\n"
        "print('BLENDER_VERIFY_OK')\n"
    )

    return {
        "task_id": f"{prefix}_01_{idx:02d}_{obj_base}_bmesh",
        "domain": "blender_bpy",
        "family": "bmesh_geometry",
        "prompt": (
            f"Headless Blender 4.2 verification fails on src/build_scene.py. Object '{obj_name}' must be a MESH "
            f"saved to output.blend with exact baked vertex extents ({sx}, {sy}, {sz}) and applied unit object scale "
            "(1.0, 1.0, 1.0). Inspect the workspace, fix src/build_scene.py, and run pytest to verify."
        ),
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy_script},
        "test_files": {"tests/_verify_bpy.py": verify_py, "tests/test_blender_scene.py": _blender_pytest_runner()},
        "gold_patch": {"src/build_scene.py": gold_script},
    }


def _family_2_hierarchy_constraints(idx: int, is_bench: bool) -> dict:
    prefix = "bbench" if is_bench else "btrain"
    rigs = ["turret", "gimbal", "beacon", "antenna", "boom", "crane", "scanner", "mast", "dish", "tracker"]
    rig = rigs[idx % len(rigs)]
    col_name = f"RigCol_{prefix}_{idx:02d}"
    parent_name = f"{rig}_base_{idx:02d}"
    child_name = f"{rig}_head_{idx:02d}"
    target_name = f"{rig}_aim_{idx:02d}"
    pz = round(1.0 + (idx % 5) * 0.5, 2)
    cz = round(0.5 + (idx % 3) * 0.5, 2)

    buggy_script = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"    col = bpy.data.collections.new('{col_name}')\n"
        "    # Bug 1: collection is never linked to scene.collection\n"
        f"    base = bpy.data.objects.new('{parent_name}', None)\n"
        f"    base.location = (0.0, 0.0, {pz})\n"
        f"    head = bpy.data.objects.new('{child_name}', None)\n"
        f"    head.location = (0.0, 0.0, {cz})\n"
        "    # Bug 2: head.parent is missing and TRACK_TO target is unset\n"
        f"    aim = bpy.data.objects.new('{target_name}', None)\n"
        "    aim.location = (4.0, 0.0, 2.0)\n"
        "    col.objects.link(base)\n"
        "    col.objects.link(head)\n"
        "    col.objects.link(aim)\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold_script = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"    col = bpy.data.collections.new('{col_name}')\n"
        "    bpy.context.scene.collection.children.link(col)\n"
        f"    base = bpy.data.objects.new('{parent_name}', None)\n"
        f"    base.location = (0.0, 0.0, {pz})\n"
        f"    head = bpy.data.objects.new('{child_name}', None)\n"
        "    head.parent = base\n"
        f"    head.location = (0.0, 0.0, {cz})\n"
        f"    aim = bpy.data.objects.new('{target_name}', None)\n"
        "    aim.location = (4.0, 0.0, 2.0)\n"
        "    con = head.constraints.new(type='TRACK_TO')\n"
        "    con.target = aim\n"
        "    con.track_axis = 'TRACK_NEGATIVE_Z'\n"
        "    con.up_axis = 'UP_Y'\n"
        "    col.objects.link(base)\n"
        "    col.objects.link(head)\n"
        "    col.objects.link(aim)\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    expected_world_z = round(pz + cz, 4)
    verify_py = (
        "import bpy\n\n"
        "bpy.context.view_layer.update()\n"
        f"col = bpy.data.collections.get('{col_name}')\n"
        "assert col is not None and col.name in bpy.context.scene.collection.children\n"
        f"base = bpy.data.objects.get('{parent_name}')\n"
        f"head = bpy.data.objects.get('{child_name}')\n"
        f"aim = bpy.data.objects.get('{target_name}')\n"
        "assert base and head and aim\n"
        "assert head.parent == base, 'head must be parented to base'\n"
        f"wz = head.matrix_world.translation.z\n"
        f"assert abs(wz - {expected_world_z}) < 1e-3, f'Expected world Z {expected_world_z}, got {{wz}}'\n"
        "tracks = [c for c in head.constraints if c.type == 'TRACK_TO' and c.target == aim]\n"
        "assert len(tracks) == 1, 'Missing TRACK_TO constraint targeting aim'\n"
        "print('BLENDER_VERIFY_OK')\n"
    )

    return {
        "task_id": f"{prefix}_02_{idx:02d}_{rig}_hierarchy",
        "domain": "blender_bpy",
        "family": "hierarchy_constraints",
        "prompt": (
            f"In src/build_scene.py, link collection '{col_name}' to the active scene, parent '{child_name}' to "
            f"'{parent_name}' so its world Z translation equals {expected_world_z}, and attach a TRACK_TO constraint "
            f"on '{child_name}' targeting '{target_name}'. Run pytest to verify in headless Blender 4.2."
        ),
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy_script},
        "test_files": {"tests/_verify_bpy.py": verify_py, "tests/test_blender_scene.py": _blender_pytest_runner()},
        "gold_patch": {"src/build_scene.py": gold_script},
    }


def _family_3_shader_nodes(idx: int, is_bench: bool) -> dict:
    prefix = "bbench" if is_bench else "btrain"
    mats = ["brushed_steel", "matte_ceramic", "anodized_alloy", "cobalt_glass", "copper_patina", "basalt_rock",
            "titanium_shell", "jade_ glaze", "obsidian_tile", "amber_resin"]
    mat_slug = mats[idx % len(mats)].replace(" ", "")
    mat_name = f"Mat_{mat_slug}_{prefix}_{idx:02d}"
    rough = round(0.15 + (idx % 6) * 0.1, 2)
    metal = 1.0 if (idx % 2 == 0) else 0.0
    scale = round(4.0 + (idx % 5) * 2.0, 1)

    buggy_script = (
        "import bpy\n"
        "import bmesh\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('OrbMesh')\n"
        "    obj = bpy.data.objects.new('ShaderSample', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)\n"
        "    bm.to_mesh(mesh)\n"
        "    bm.free()\n"
        f"    mat = bpy.data.materials.new(name='{mat_name}')\n"
        "    mat.use_nodes = True\n"
        "    # Bug: Noise Texture -> ColorRamp -> Principled BSDF Base Color link is missing, roughness/metallic wrong, material unassigned\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold_script = (
        "import bpy\n"
        "import bmesh\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('OrbMesh')\n"
        "    obj = bpy.data.objects.new('ShaderSample', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)\n"
        "    bm.to_mesh(mesh)\n"
        "    bm.free()\n"
        f"    mat = bpy.data.materials.new(name='{mat_name}')\n"
        "    mat.use_nodes = True\n"
        "    nt = mat.node_tree\n"
        "    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')\n"
        f"    bsdf.inputs['Roughness'].default_value = {rough}\n"
        f"    bsdf.inputs['Metallic'].default_value = {metal}\n"
        "    noise = nt.nodes.new(type='ShaderNodeTexNoise')\n"
        f"    noise.inputs['Scale'].default_value = {scale}\n"
        "    ramp = nt.nodes.new(type='ShaderNodeValToRGB')\n"
        "    nt.links.new(noise.outputs['Fac'], ramp.inputs['Fac'])\n"
        "    nt.links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])\n"
        "    obj.data.materials.append(mat)\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import bpy\n\n"
        "obj = bpy.data.objects.get('ShaderSample')\n"
        f"mat = bpy.data.materials.get('{mat_name}')\n"
        "assert obj is not None and mat is not None\n"
        "assert len(obj.data.materials) >= 1 and obj.data.materials[0] == mat\n"
        "nt = mat.node_tree\n"
        "bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)\n"
        "noise = next((n for n in nt.nodes if n.type == 'TEX_NOISE'), None)\n"
        "ramp = next((n for n in nt.nodes if n.type == 'VALTORGB'), None)\n"
        "assert bsdf and noise and ramp, 'Missing required shader nodes'\n"
        f"assert abs(bsdf.inputs['Roughness'].default_value - {rough}) < 1e-3\n"
        f"assert abs(bsdf.inputs['Metallic'].default_value - {metal}) < 1e-3\n"
        f"assert abs(noise.inputs['Scale'].default_value - {scale}) < 1e-3\n"
        "has_noise_to_ramp = any(l.from_node == noise and l.to_node == ramp for l in nt.links)\n"
        "has_ramp_to_bsdf = any(l.from_node == ramp and l.to_node == bsdf and l.to_socket.name == 'Base Color' for l in nt.links)\n"
        "assert has_noise_to_ramp and has_ramp_to_bsdf, 'Missing Noise -> ColorRamp -> Base Color node links'\n"
        "print('BLENDER_VERIFY_OK')\n"
    )

    return {
        "task_id": f"{prefix}_03_{idx:02d}_{mat_slug}_shader",
        "domain": "blender_bpy",
        "family": "shader_nodes",
        "prompt": (
            f"Complete the procedural Blender 4.2 PBR shader '{mat_name}' in src/build_scene.py: wire a Noise Texture "
            f"(Scale={scale}) into a ColorRamp and connect ColorRamp Color into Principled BSDF Base Color, set "
            f"Roughness={rough} and Metallic={metal}, assign '{mat_name}' to 'ShaderSample', and save output.blend."
        ),
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy_script},
        "test_files": {"tests/_verify_bpy.py": verify_py, "tests/test_blender_scene.py": _blender_pytest_runner()},
        "gold_patch": {"src/build_scene.py": gold_script},
    }


def _family_4_camera_render(idx: int, is_bench: bool) -> dict:
    prefix = "bbench" if is_bench else "btrain"
    subjects = ["torus", "monkey", "cylinder", "cone", "icosphere", "prism"]
    subj = subjects[idx % len(subjects)]
    ops_map = {
        "torus": "bpy.ops.mesh.primitive_torus_add(major_radius=1.1, minor_radius=0.35, location=(0, 0, 0))",
        "monkey": "bpy.ops.mesh.primitive_monkey_add(size=1.8, location=(0, 0, 0))",
        "cylinder": "bpy.ops.mesh.primitive_cylinder_add(radius=0.9, depth=1.8, location=(0, 0, 0))",
        "cone": "bpy.ops.mesh.primitive_cone_add(radius1=1.1, depth=2.0, location=(0, 0, 0))",
        "icosphere": "bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.1, location=(0, 0, 0))",
        "prism": "bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=1.0, depth=1.6, location=(0, 0, 0))",
    }
    create_call = ops_map[subj]
    rgb_palette = [
        (0.90, 0.30, 0.20),
        (0.20, 0.70, 0.90),
        (0.95, 0.75, 0.20),
        (0.35, 0.85, 0.45),
        (0.80, 0.35, 0.90),
        (0.95, 0.50, 0.25),
    ]
    r_c, g_c, b_c = rgb_palette[idx % len(rgb_palette)]

    buggy_script = (
        "import os\n"
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"    {create_call}\n"
        "    target = bpy.context.active_object\n"
        "    target.name = 'HeroSubject'\n"
        "    # Bug: camera points away from origin (0,0,0), scene.camera is unset, no light exists, and render.png is not written\n"
        "    cam_data = bpy.data.cameras.new('Cam')\n"
        "    cam = bpy.data.objects.new('StudioCam', cam_data)\n"
        "    cam.location = (0.0, -5.0, 2.5)\n"
        "    cam.rotation_euler = (0.0, 0.0, 0.0)\n"
        "    bpy.context.scene.collection.objects.link(cam)\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold_script = (
        "import os\n"
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"    {create_call}\n"
        "    target = bpy.context.active_object\n"
        "    target.name = 'HeroSubject'\n"
        "    target.color = (" + f"{r_c}, {g_c}, {b_c}, 1.0)\n"
        "    mat = bpy.data.materials.new('HeroMat')\n"
        f"    mat.diffuse_color = ({r_c}, {g_c}, {b_c}, 1.0)\n"
        "    target.data.materials.append(mat)\n"
        "    cam_data = bpy.data.cameras.new('Cam')\n"
        "    cam = bpy.data.objects.new('StudioCam', cam_data)\n"
        "    cam.location = (3.8, -3.8, 2.6)\n"
        "    bpy.context.scene.collection.objects.link(cam)\n"
        "    track = cam.constraints.new(type='TRACK_TO')\n"
        "    track.target = target\n"
        "    track.track_axis = 'TRACK_NEGATIVE_Z'\n"
        "    track.up_axis = 'UP_Y'\n"
        "    light_data = bpy.data.lights.new(name='KeySun', type='SUN')\n"
        "    light_data.energy = 4.0\n"
        "    light_obj = bpy.data.objects.new(name='KeySun', object_data=light_data)\n"
        "    light_obj.rotation_euler = (0.6, 0.2, 0.5)\n"
        "    bpy.context.scene.collection.objects.link(light_obj)\n"
        "    scn = bpy.context.scene\n"
        "    scn.camera = cam\n"
        "    scn.render.engine = 'CYCLES'\n"
        "    scn.cycles.device = 'CPU'\n"
        "    scn.cycles.samples = 8\n"
        "    scn.cycles.use_denoising = False\n"
        "    world = bpy.data.worlds.new('StudioWorld')\n"
        "    world.use_nodes = True\n"
        "    bg = world.node_tree.nodes.get('Background')\n"
        "    if bg:\n"
        "        bg.inputs[0].default_value = (0.04, 0.05, 0.08, 1.0)\n"
        "    scn.world = world\n"
        "    scn.render.resolution_x = 256\n"
        "    scn.render.resolution_y = 256\n"
        "    scn.render.image_settings.file_format = 'PNG'\n"
        "    scn.render.filepath = os.path.abspath('render.png')\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.render.render(write_still=True)\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import os\n"
        "import bpy\n"
        "import numpy as np\n\n"
        "scn = bpy.context.scene\n"
        "assert scn.camera is not None and scn.camera.name == 'StudioCam'\n"
        "assert any(o.type == 'LIGHT' for o in scn.objects), 'Scene requires at least one LIGHT object'\n"
        "assert os.path.exists('render.png'), 'render.png was not generated'\n"
        "img = bpy.data.images.load(os.path.abspath('render.png'))\n"
        "w, h = int(img.size[0]), int(img.size[1])\n"
        "assert (w, h) == (256, 256), f'Expected (256, 256), got {(w, h)}'\n"
        "arr = np.asarray(img.pixels[:], dtype=np.float32).reshape((h, w, 4))[..., :3] * 255.0\n"
        "center = arr[72:184, 72:184]\n"
        "corners = np.concatenate([arr[:24, :24].reshape(-1, 3), arr[-24:, -24:].reshape(-1, 3)], axis=0)\n"
        "diff = float(np.abs(center.mean(axis=(0, 1)) - corners.mean(axis=0)).max())\n"
        "assert float(arr.max() - arr.min()) > 25.0 and diff > 10.0, f'HeroSubject not framed/lit (diff={diff:.2f})'\n"
        "print('BLENDER_VERIFY_OK')\n"
    )

    return {
        "task_id": f"{prefix}_04_{idx:02d}_{subj}_studio_render",
        "domain": "blender_bpy",
        "family": "camera_render",
        "prompt": (
            f"Fix src/build_scene.py so 'StudioCam' frames 'HeroSubject' ({subj}) at the origin, add a LIGHT object, "
            "assign 'StudioCam' to scene.camera, render a 256x256 PNG to render.png using CYCLES "
            "with visible contrast between the centered mesh and background corners, and save output.blend."
        ),
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy_script},
        "test_files": {"tests/_verify_bpy.py": verify_py, "tests/test_blender_scene.py": _blender_pytest_runner()},
        "gold_patch": {"src/build_scene.py": gold_script},
    }


def _family_5_export_roundtrip(idx: int, is_bench: bool) -> dict:
    prefix = "bbench" if is_bench else "btrain"
    assets = ["crate", "bollard", "TOTEM", "wedge", "bushing", "flange", "spacer", "ingot", "die", "block_part"]
    asset = assets[idx % len(assets)].lower()
    export_file = f"export_{asset}_{idx:02d}.obj"
    rad = round(0.8 + (idx % 5) * 0.3, 2)
    depth = round(1.6 + (idx % 4) * 0.4, 2)
    verts_n = 8 + (idx % 5) * 4

    buggy_script = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"    bpy.ops.mesh.primitive_cylinder_add(vertices={verts_n}, radius={rad}, depth={depth}, location=(0, 0, 0))\n"
        "    # Bug: uses removed Blender 3.x operator export_scene.obj instead of Blender 4.2 bpy.ops.wm.obj_export\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold_script = (
        "import os\n"
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"    bpy.ops.mesh.primitive_cylinder_add(vertices={verts_n}, radius={rad}, depth={depth}, location=(0, 0, 0))\n"
        f"    bpy.ops.wm.obj_export(filepath=os.path.abspath('{export_file}'), forward_axis='NEGATIVE_Z', up_axis='Y')\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import os\n"
        "import bpy\n\n"
        f"assert os.path.exists('{export_file}'), 'Missing exported {export_file}'\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"bpy.ops.wm.obj_import(filepath=os.path.abspath('{export_file}'))\n"
        "meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']\n"
        "assert len(meshes) == 1, f'Expected 1 imported mesh, got {len(meshes)}'\n"
        "imp = meshes[0]\n"
        f"assert len(imp.data.vertices) == {verts_n * 2}, f'Expected {verts_n * 2} vertices, got {{len(imp.data.vertices)}}'\n"
        "dims = tuple(imp.dimensions)\n"
        f"assert abs(max(dims) - max({rad * 2.0}, {depth})) < 0.05, f'Unexpected mesh dimensions: {{dims}}'\n"
        "print('BLENDER_VERIFY_OK')\n"
    )

    return {
        "task_id": f"{prefix}_05_{idx:02d}_{asset}_obj_export",
        "domain": "blender_bpy",
        "family": "asset_export",
        "prompt": (
            f"Update src/build_scene.py for Blender 4.2 LTS so the {verts_n}-sided cylinder (radius={rad}, depth={depth}) "
            f"is exported to '{export_file}' using Blender 4.2's `bpy.ops.wm.obj_export` API and saved to output.blend."
        ),
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy_script},
        "test_files": {"tests/_verify_bpy.py": verify_py, "tests/test_blender_scene.py": _blender_pytest_runner()},
        "gold_patch": {"src/build_scene.py": gold_script},
    }


FAMILIES = [
    _family_1_bmesh_geometry,
    _family_2_hierarchy_constraints,
    _family_3_shader_nodes,
    _family_4_camera_render,
    _family_5_export_roundtrip,
]


def check_blender_zero_leakage(train_tasks: list[dict], bench_tasks: list[dict]) -> None:
    train_ids = {t["task_id"] for t in train_tasks}
    bench_ids = {t["task_id"] for t in bench_tasks}
    if train_ids & bench_ids:
        raise AssertionError(f"Overlapping Blender task IDs: {train_ids & bench_ids}")

    bench_8grams: set[str] = set()
    for b in bench_tasks:
        words = b["prompt"].lower().split()
        for i in range(max(0, len(words) - 7)):
            gram = " ".join(words[i : i + 8])
            if "bbench" in gram:
                bench_8grams.add(gram)
    for t in train_tasks:
        if "bbench_" in (t["prompt"] + "\n" + "\n".join(t["files"].values())):
            raise AssertionError(f"Bench identifier leaked into {t['task_id']}")


def generate_all_blender_tasks() -> tuple[list[dict], list[dict]]:
    train_tasks: list[dict] = []
    bench_tasks: list[dict] = []
    for fam_fn in FAMILIES:
        for i in range(30):
            train_tasks.append(fam_fn(i, is_bench=False))
        for j in range(30, 36):
            bench_tasks.append(fam_fn(j, is_bench=True))
    check_blender_zero_leakage(train_tasks, bench_tasks)
    return train_tasks, bench_tasks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-headless", action="store_true", help="Run headless Blender 4.2 pytest check if blender is installed")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    train_tasks, bench_tasks = generate_all_blender_tasks()

    train_out = root / "benchmarks" / "blender_train_tasks.json"
    bench_out = root / "benchmarks" / "blender_bench_30.json"
    train_out.write_text(json.dumps(train_tasks, indent=2), encoding="utf-8")
    bench_out.write_text(json.dumps(bench_tasks, indent=2), encoding="utf-8")
    print(f"Wrote {len(train_tasks)} Blender 4.2 train tasks to {train_out}")
    print(f"Wrote {len(bench_tasks)} held-out BlenderBench-30 tasks to {bench_out}")

    if args.verify_headless:
        from scripts.run_repo_benchmark import verify_suite

        verify_suite(bench_out)


if __name__ == "__main__":
    main()
