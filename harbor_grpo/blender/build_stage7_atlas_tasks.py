#!/usr/bin/env python3
"""Generate Stage 7 World Labs Atlas (`arXiv:2612.12474`) Unified `0 / 1 / 4` View Spectrum Tasks.

Produces:
- `benchmarks/blender_stage7_atlas_train.json`: `72` zero-leakage tasks (`24` 3D scenes x `3` spectrum modes `0`, `1`, `4` views).
- `benchmarks/blender_stage7_atlas_bench.json` (`AtlasBench-36`): `36` held-out benchmark tasks (`12` unseen 3D scenes x `0`, `1`, `4` views).

Key Anti-Leakage Design (`Atlas` Sec. 3.1 & Sec. 3.2):
- Workspace `src/build_scene.py`, `prompt`, and `tests/` contain ZERO hidden target metric dimensions (`expected_extents`).
- Hidden target metric scale (`scale_mult` from `0.56x` dollhouse/maquette scale to `2.35x` monumental scale), part counts,
  and X/Y/Z aspect ratios live ONLY in external `gold_patch` and `atlas_spec` (`expected_extents`), so metric scale and
  unseen-axis geometry can ONLY be recovered from the `1`-view `16` FPS `Scale Anchors` or `4`-view `RICE` camera grid.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SPECTRUM_MODES: tuple[tuple[int, str], ...] = (
    (0, "0view_text"),
    (1, "1view_ anchored".replace(" ", "")),
    (4, "4view_multiview"),
)


def _stage7_structural_pytest_runner(public_spec: dict[str, Any], extra_verify_rel: str = "tests/_verify_bpy.py") -> str:
    """Workspace pytest verifies structural physics (grounding, zero overlaps, GeoNodes) WITHOUT leaking hidden target scale."""
    spec_json_literal = repr(json.dumps(public_spec))
    return (
        "import json\n"
        "import os\n"
        "import shutil\n"
        "import subprocess\n\n"
        "def test_stage7_atlas_structural_scene():\n"
        "    blender_bin = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
        "    assert blender_bin, 'blender binary not found on PATH'\n"
        "    b = subprocess.run(\n"
        "        [blender_bin, '--background', '--factory-startup', '-noaudio', '--threads', '2', '--python', 'src/build_scene.py'],\n"
        "        capture_output=True, text=True, timeout=50,\n"
        "    )\n"
        "    assert b.returncode == 0, f'build_scene.py failed:\\n{b.stdout}\\n{b.stderr}'\n"
        "    assert os.path.exists('output.blend'), 'Expected output.blend to be saved by src/build_scene.py'\n"
        "    v = subprocess.run(\n"
        f"        [blender_bin, '--background', 'output.blend', '--factory-startup', '-noaudio', '--threads', '2', '--python', '{extra_verify_rel}'],\n"
        "        capture_output=True, text=True, timeout=55,\n"
        "    )\n"
        "    assert v.returncode == 0 and 'BLENDER_V7_STRUCT_OK' in v.stdout, (\n"
        "        f'Stage 7 structural verification failed:\\n{v.stdout}\\n{v.stderr}'\n"
        "    )\n"
        f"    with open('_v7_public_spec.json', 'w', encoding='utf-8') as fp:\n"
        f"        fp.write({spec_json_literal})\n"
        "    rv_script = os.environ.get('V6_RENDER_VERIFY_SCRIPT', '')\n"
        "    if rv_script and os.path.exists(rv_script):\n"
        "        rv = subprocess.run(\n"
        "            [blender_bin, '--background', 'output.blend', '--factory-startup', '-noaudio', '--threads', '2',\n"
        "             '--python', rv_script, '--', '--spec-json', '_v7_public_spec.json', '--out-dir', '.', '--samples', '4'],\n"
        "            capture_output=True, text=True, timeout=75,\n"
        "        )\n"
        "        assert rv.returncode == 0 and 'BLENDER_V6_VERIFY_OK' in rv.stdout, (\n"
        "            f'3D grounding / overlap verifier failed:\\n{rv.stdout}\\n{rv.stderr}'\n"
        "        )\n"
    )


def _expand_spectrum_variants(scene_base: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand one hidden 3D ground-truth scene into its `0`-view, `1`-view, and `4`-view unified Atlas tasks."""
    out: list[dict[str, Any]] = []
    mode_instructions = {
        0: (
            "Mode: 0-View Pure Text-to-3D Generation (no reference images; RICE null camera S = diag(1,1,1,-1)). "
            "Synthesize a clean, physically grounded, non-overlapping architectural 3D scene matching the structural specification."
        ),
        1: (
            "Mode: 1-View Sparse Single-Image 3D Reconstruction + 16 FPS Metric Scale Anchors. "
            "Inspect the attached ANGLED perspective reference render and use the 16 metric depth Scale Anchors (u, v, z_m, log2_z) "
            "to match BOTH the visible 3D part layout and the true metric physical scale in meters."
        ),
        4: (
            "Mode: 4-View Calibrated Multi-View 3D Reconstruction + RICE SE(3) Relative Poses + 16 FPS Scale Anchors. "
            "Inspect all four views (FRONT, SIDE, TOP, ANGLED) and use the calibrated orthographic visual hull + RICE poses "
            "to reconstruct exact X, Y, Z metric dimensions, occluded proportions, and part counts."
        ),
    }
    for n_views, suffix in SPECTRUM_MODES:
        item = json.loads(json.dumps(scene_base))
        item["scene_id"] = scene_base["scene_id"]
        item["task_id"] = f"{scene_base['scene_id']}_{suffix}"
        item["n_input_views"] = n_views
        item["atlas_mode"] = suffix
        item["prompt"] = f"{scene_base['base_prompt']}\n\n{mode_instructions[n_views]}"
        item.pop("base_prompt", None)
        out.append(item)
    return out


def _scene_7a_geonodes_colonnade(idx: int, is_bench: bool) -> dict[str, Any]:
    prefix = "s7bench" if is_bench else "s7train"
    train_scales = (0.58, 0.74, 1.44, 1.74, 2.04, 2.34)
    bench_scales = (0.62, 1.62, 2.18)
    s_mult = bench_scales[idx % len(bench_scales)] if is_bench else train_scales[idx % len(train_scales)]

    train_counts = (3, 4, 5, 6, 4, 5)
    bench_counts = (5, 3, 6)
    count = bench_counts[idx % len(bench_counts)] if is_bench else train_counts[idx % len(train_counts)]

    label = f"AtlasColonnade_{prefix}_{idx:02d}"
    col_w = round(0.56 * s_mult, 3)
    col_d = round((0.56 if idx % 2 == 0 else 0.84) * s_mult, 3)
    col_h = round(2.10 * s_mult, 3)
    step_x = round(1.55 * s_mult, 3)
    total_span_x = round((count - 1) * step_x + col_w, 4)

    public_spec = {
        "check_grounding": True,
        "ground_z": 0.0,
        "check_overlaps": True,
        "require_geonodes_modifier": True,
        "required_geonodes": ["GeometryNodeMeshLine", "GeometryNodeInstanceOnPoints"],
    }
    hidden_atlas_spec = {
        **public_spec,
        "expected_extents": [total_span_x, col_d, col_h],
        "proportion_tolerance": 0.14,
        "target_scale_mult": s_mult,
        "target_count": count,
    }

    base_prompt = (
        f"Reconstruct the Blender 4.2 Geometry Nodes architectural colonnade on object '{label}' in src/build_scene.py. "
        "Use a GeometryNodeTree with ng.interface.new_socket('Geometry', in_out='INPUT'/'OUTPUT', socket_type='NodeSocketGeometry'), "
        "a GeometryNodeMeshLine along +X starting at x=0, and GeometryNodeInstanceOnPoints instancing a GeometryNodeMeshCube "
        "so every pillar rests grounded on z=0.0 with zero floating parts and zero overlaps. Save output.blend and verify with pytest."
    )

    buggy = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('ColonnadeCarrier')\n"
        f"    obj = bpy.data.objects.new('{label}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    mod = obj.modifiers.new(name='AtlasColonnadeNodes', type='NODES')\n"
        "    ng = bpy.data.node_groups.new('AtlasColonnadeTree', 'GeometryNodeTree')\n"
        "    mod.node_group = ng\n"
        "    ng.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')\n"
        "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "    # Incomplete draft: wire MeshLine -> InstanceOnPoints -> GroupOutput at target metric scale and count\n"
        "    ng.nodes.new('NodeGroupOutput')\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('ColonnadeCarrier')\n"
        f"    obj = bpy.data.objects.new('{label}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    mod = obj.modifiers.new(name='AtlasColonnadeNodes', type='NODES')\n"
        "    ng = bpy.data.node_groups.new('AtlasColonnadeTree', 'GeometryNodeTree')\n"
        "    mod.node_group = ng\n"
        "    ng.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')\n"
        "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "    line_n = ng.nodes.new('GeometryNodeMeshLine')\n"
        "    line_n.mode = 'OFFSET'\n"
        f"    line_n.inputs['Count'].default_value = {count}\n"
        f"    line_n.inputs['Start Location'].default_value = (0.0, 0.0, {round(col_h * 0.5, 4)})\n"
        f"    line_n.inputs['Offset'].default_value = ({step_x}, 0.0, 0.0)\n"
        "    cube_n = ng.nodes.new('GeometryNodeMeshCube')\n"
        f"    cube_n.inputs['Size'].default_value = ({col_w}, {col_d}, {col_h})\n"
        "    inst_n = ng.nodes.new('GeometryNodeInstanceOnPoints')\n"
        "    out_n = ng.nodes.new('NodeGroupOutput')\n"
        "    ng.links.new(line_n.outputs['Mesh'], inst_n.inputs['Points'])\n"
        "    ng.links.new(cube_n.outputs['Mesh'], inst_n.inputs['Instance'])\n"
        "    ng.links.new(inst_n.outputs['Instances'], out_n.inputs['Geometry'])\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import bpy\n"
        f"obj = bpy.data.objects.get('{label}')\n"
        f"assert obj is not None, 'Missing {label}'\n"
        "mods = [m for m in obj.modifiers if m.type == 'NODES' and m.node_group is not None]\n"
        "assert len(mods) >= 1, 'Missing Geometry Nodes modifier'\n"
        "ntypes = {n.bl_idname for n in mods[0].node_group.nodes}\n"
        "assert 'GeometryNodeMeshLine' in ntypes and 'GeometryNodeInstanceOnPoints' in ntypes\n"
        "dg = bpy.context.evaluated_depsgraph_get()\n"
        "zs = []\n"
        "inst_meshes = 0\n"
        "for inst in dg.object_instances:\n"
        "    o = inst.object\n"
        "    if o is None or o.type != 'MESH':\n"
        "        continue\n"
        "    m = o.to_mesh(preserve_all_data_layers=True, depsgraph=dg)\n"
        "    owner = o\n"
        "    if (m is None or len(m.vertices) == 0) and getattr(o, 'data', None) is not None and len(getattr(o.data, 'vertices', [])) > 0:\n"
        "        if m is not None:\n"
        "            o.to_mesh_clear()\n"
        "        m = o.data\n"
        "        owner = None\n"
        "    if m and len(m.vertices) > 0:\n"
        "        inst_meshes += 1\n"
        "        mw = inst.matrix_world\n"
        "        for v in m.vertices:\n"
        "            zs.append((mw @ v.co).z)\n"
        "    if owner is not None:\n"
        "        owner.to_mesh_clear()\n"
        "assert inst_meshes >= 2, f'Expected at least 2 colonnade pillars, got {inst_meshes}'\n"
        "assert abs(min(zs) - 0.0) < 0.04, f'Pillars not grounded on z=0.0: min_z={min(zs)}'\n"
        "print('BLENDER_V7_STRUCT_OK')\n"
    )

    return {
        "scene_id": f"{prefix}_7a_{idx:02d}_colonnade",
        "domain": "blender_bpy",
        "family": "atlas_geonodes_colonnade",
        "v6_spec": public_spec,
        "atlas_spec": hidden_atlas_spec,
        "base_prompt": base_prompt,
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy},
        "test_files": {
            "tests/_verify_bpy.py": verify_py,
            "tests/test_blender_scene.py": _stage7_structural_pytest_runner(public_spec),
        },
        "gold_patch": {"src/build_scene.py": gold},
    }


def _scene_7b_geonodes_portal(idx: int, is_bench: bool) -> dict[str, Any]:
    prefix = "s7bench" if is_bench else "s7train"
    train_scales = (0.56, 0.76, 1.48, 1.78, 2.08, 2.32)
    bench_scales = (0.64, 1.58, 2.24)
    s_mult = bench_scales[idx % len(bench_scales)] if is_bench else train_scales[idx % len(train_scales)]

    # Vary depth ratio along Y (deep vaulted archway vs slim portal) so SIDE + TOP ortho views in 4-view add true Y precision
    depth_ratios = (0.22, 0.55, 0.36) if is_bench else (0.20, 0.48, 0.32, 0.58, 0.26, 0.44)
    d_ratio = depth_ratios[idx % len(depth_ratios)]

    label = f"AtlasPortal_{prefix}_{idx:02d}"
    span_w = round(3.10 * s_mult, 3)
    post_w = round(0.48 * s_mult, 3)
    depth_y = round(span_w * d_ratio, 3)
    post_h = round(2.35 * s_mult, 3)
    lintel_h = round(0.44 * s_mult, 3)
    half_x = round((span_w - post_w) * 0.5, 4)
    total_h = round(post_h + lintel_h, 4)

    public_spec = {
        "check_grounding": True,
        "ground_z": 0.0,
        "check_overlaps": False,
        "require_geonodes_modifier": True,
        "required_geonodes": ["GeometryNodeTransform", "GeometryNodeJoinGeometry"],
    }
    hidden_atlas_spec = {
        **public_spec,
        "expected_extents": [span_w, depth_y, total_h],
        "proportion_tolerance": 0.14,
        "target_scale_mult": s_mult,
    }

    base_prompt = (
        f"Reconstruct the Blender 4.2 Geometry Nodes architectural portal '{label}' in src/build_scene.py. "
        "Inside one GeometryNodeTree using GeometryNodeMeshCube, GeometryNodeTransform, and GeometryNodeJoinGeometry, "
        "build two symmetric side posts grounded on z=0.0 at -X and +X and a flush top lintel spanning across both posts "
        "with zero floating components (24 vertices total across the 3 joined boxes). Save output.blend and run pytest."
    )

    buggy = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('PortalCarrier')\n"
        f"    obj = bpy.data.objects.new('{label}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    mod = obj.modifiers.new(name='AtlasPortalNodes', type='NODES')\n"
        "    ng = bpy.data.node_groups.new('AtlasPortalTree', 'GeometryNodeTree')\n"
        "    mod.node_group = ng\n"
        "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "    post_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        "    post_c.inputs['Size'].default_value = (0.5, 0.5, 2.2)\n"
        "    t_left = ng.nodes.new('GeometryNodeTransform')\n"
        "    t_left.inputs['Translation'].default_value = (-1.2, 0.0, 1.1)\n"
        "    lintel_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        "    lintel_c.inputs['Size'].default_value = (2.9, 0.5, 0.45)\n"
        "    t_top = ng.nodes.new('GeometryNodeTransform')\n"
        "    # Draft bug: missing right post, uncalibrated 1.0x default scale, and floating top lintel!\n"
        "    t_top.inputs['Translation'].default_value = (0.0, 0.0, 3.3)\n"
        "    join_n = ng.nodes.new('GeometryNodeJoinGeometry')\n"
        "    out_n = ng.nodes.new('NodeGroupOutput')\n"
        "    ng.links.new(post_c.outputs['Mesh'], t_left.inputs['Geometry'])\n"
        "    ng.links.new(lintel_c.outputs['Mesh'], t_top.inputs['Geometry'])\n"
        "    ng.links.new(t_left.outputs['Geometry'], join_n.inputs['Geometry'])\n"
        "    ng.links.new(t_top.outputs['Geometry'], join_n.inputs['Geometry'])\n"
        "    ng.links.new(join_n.outputs['Geometry'], out_n.inputs['Geometry'])\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('PortalCarrier')\n"
        f"    obj = bpy.data.objects.new('{label}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    mod = obj.modifiers.new(name='AtlasPortalNodes', type='NODES')\n"
        "    ng = bpy.data.node_groups.new('AtlasPortalTree', 'GeometryNodeTree')\n"
        "    mod.node_group = ng\n"
        "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "    post_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        f"    post_c.inputs['Size'].default_value = ({post_w}, {depth_y}, {post_h})\n"
        "    t_left = ng.nodes.new('GeometryNodeTransform')\n"
        f"    t_left.inputs['Translation'].default_value = (-{half_x}, 0.0, {round(post_h * 0.5, 4)})\n"
        "    t_right = ng.nodes.new('GeometryNodeTransform')\n"
        f"    t_right.inputs['Translation'].default_value = ({half_x}, 0.0, {round(post_h * 0.5, 4)})\n"
        "    lintel_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        f"    lintel_c.inputs['Size'].default_value = ({span_w}, {depth_y}, {lintel_h})\n"
        "    t_top = ng.nodes.new('GeometryNodeTransform')\n"
        f"    t_top.inputs['Translation'].default_value = (0.0, 0.0, {round(post_h + lintel_h * 0.5, 4)})\n"
        "    join_n = ng.nodes.new('GeometryNodeJoinGeometry')\n"
        "    out_n = ng.nodes.new('NodeGroupOutput')\n"
        "    ng.links.new(post_c.outputs['Mesh'], t_left.inputs['Geometry'])\n"
        "    ng.links.new(post_c.outputs['Mesh'], t_right.inputs['Geometry'])\n"
        "    ng.links.new(lintel_c.outputs['Mesh'], t_top.inputs['Geometry'])\n"
        "    ng.links.new(t_right.outputs['Geometry'], join_n.inputs['Geometry'])\n"
        "    ng.links.new(t_left.outputs['Geometry'], join_n.inputs['Geometry'])\n"
        "    ng.links.new(t_top.outputs['Geometry'], join_n.inputs['Geometry'])\n"
        "    ng.links.new(join_n.outputs['Geometry'], out_n.inputs['Geometry'])\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import bpy\n"
        f"obj = bpy.data.objects.get('{label}')\n"
        "assert obj is not None\n"
        "dg = bpy.context.evaluated_depsgraph_get()\n"
        "eo = obj.evaluated_get(dg)\n"
        "m = eo.to_mesh(preserve_all_data_layers=True, depsgraph=dg)\n"
        "assert m is not None and len(m.vertices) == 24, f'Expected 24 portal vertices (3 boxes), got {0 if not m else len(m.vertices)}'\n"
        "zs = [v.co.z for v in m.vertices]\n"
        "eo.to_mesh_clear()\n"
        "assert abs(min(zs) - 0.0) < 0.03, f'Portal posts not grounded on z=0.0: {min(zs)}'\n"
        "print('BLENDER_V7_STRUCT_OK')\n"
    )

    return {
        "scene_id": f"{prefix}_7b_{idx:02d}_portal",
        "domain": "blender_bpy",
        "family": "atlas_geonodes_portal",
        "v6_spec": public_spec,
        "atlas_spec": hidden_atlas_spec,
        "base_prompt": base_prompt,
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy},
        "test_files": {
            "tests/_verify_bpy.py": verify_py,
            "tests/test_blender_scene.py": _stage7_structural_pytest_runner(public_spec),
        },
        "gold_patch": {"src/build_scene.py": gold},
    }


def _scene_7c_grounded_furniture(idx: int, is_bench: bool) -> dict[str, Any]:
    prefix = "s7bench" if is_bench else "s7train"
    train_scales = (0.55, 0.75, 1.46, 1.76, 2.02, 2.28)
    bench_scales = (0.60, 1.66, 2.14)
    s_mult = bench_scales[idx % len(bench_scales)] if is_bench else train_scales[idx % len(train_scales)]

    aspect_y = (0.48, 0.85, 0.62) if is_bench else (0.50, 0.82, 0.60, 0.90, 0.54, 0.74)
    ay = aspect_y[idx % len(aspect_y)]

    tag = f"{prefix}_{idx:02d}"
    tw = round(2.30 * s_mult, 3)
    td = round(tw * ay, 3)
    leg_h = round(0.92 * s_mult, 3)
    leg_w = round(0.16 * s_mult, 3)
    top_t = round(0.14 * s_mult, 3)
    spire_w = round(0.32 * s_mult, 3)
    spire_h = round(0.54 * s_mult, 3)
    lx = round(tw * 0.5 - leg_w * 0.5, 4)
    ly = round(td * 0.5 - leg_w * 0.5, 4)
    total_h = round(leg_h + top_t + spire_h, 4)

    public_spec = {
        "check_grounding": True,
        "ground_z": 0.0,
        "check_overlaps": True,
    }
    hidden_atlas_spec = {
        **public_spec,
        "expected_extents": [tw, td, total_h],
        "proportion_tolerance": 0.14,
        "target_scale_mult": s_mult,
    }

    base_prompt = (
        f"Reconstruct the grounded multi-object table assembly in src/build_scene.py ('AtlasTop_{tag}', four corner legs "
        f"'AtlasLeg_0..3_{tag}', and centerpiece 'AtlasObelisk_{tag}'). Ground all four legs on z=0.0 at the four tabletop "
        f"corners, rest 'AtlasTop_{tag}' flush on top of the legs, and rest 'AtlasObelisk_{tag}' centered flush on top of "
        f"'AtlasTop_{tag}' with zero floating parts and zero overlaps. Save output.blend and run pytest."
    )

    buggy = (
        "import bpy\nimport bmesh\n\n"
        "def add_box(name, sx, sy, sz, loc):\n"
        "    mesh = bpy.data.meshes.new(name + '_m')\n"
        "    obj = bpy.data.objects.new(name, mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_cube(bm, size=1.0)\n"
        "    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)\n"
        "    bm.to_mesh(mesh); bm.free()\n"
        "    obj.location = loc\n"
        "    return obj\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    # Draft bug: uncalibrated 1.0x default dimensions and floating legs + centerpiece!\n"
        "    for i, (cx, cy) in enumerate([(-0.9, -0.5), (0.9, -0.5), (-0.9, 0.5), (0.9, 0.5)]):\n"
        f"        add_box(f'AtlasLeg_{{i}}_{tag}', 0.14, 0.14, 0.85, (cx, cy, 0.90))\n"
        f"    add_box('AtlasTop_{tag}', 2.0, 1.2, 0.12, (0.0, 0.0, 1.40))\n"
        f"    add_box('AtlasObelisk_{tag}', 0.28, 0.28, 0.45, (0.0, 0.0, 2.20))\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold = (
        "import bpy\nimport bmesh\n\n"
        "def add_box(name, sx, sy, sz, loc):\n"
        "    mesh = bpy.data.meshes.new(name + '_m')\n"
        "    obj = bpy.data.objects.new(name, mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_cube(bm, size=1.0)\n"
        "    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)\n"
        "    bm.to_mesh(mesh); bm.free()\n"
        "    obj.location = loc\n"
        "    return obj\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"    corners = [(-{lx}, -{ly}), ({lx}, -{ly}), (-{lx}, {ly}), ({lx}, {ly})]\n"
        "    for i, (cx, cy) in enumerate(corners):\n"
        f"        add_box(f'AtlasLeg_{{i}}_{tag}', {leg_w}, {leg_w}, {leg_h}, (cx, cy, {round(leg_h * 0.5, 4)}))\n"
        f"    add_box('AtlasTop_{tag}', {tw}, {td}, {top_t}, (0.0, 0.0, {round(leg_h + top_t * 0.5, 4)}))\n"
        f"    add_box('AtlasObelisk_{tag}', {spire_w}, {spire_w}, {spire_h}, (0.0, 0.0, {round(leg_h + top_t + spire_h * 0.5, 4)}))\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import bpy\n"
        f"top = bpy.data.objects.get('AtlasTop_{tag}')\n"
        f"ob = bpy.data.objects.get('AtlasObelisk_{tag}')\n"
        "assert top is not None and ob is not None\n"
        "tzs = [(top.matrix_world @ v.co).z for v in top.data.vertices]\n"
        "ozs = [(ob.matrix_world @ v.co).z for v in ob.data.vertices]\n"
        "for i in range(4):\n"
        f"    leg = bpy.data.objects.get(f'AtlasLeg_{{i}}_{tag}')\n"
        "    assert leg is not None\n"
        "    lzs = [(leg.matrix_world @ v.co).z for v in leg.data.vertices]\n"
        "    assert abs(min(lzs) - 0.0) < 0.03, f'Leg {i} not grounded on z=0.0'\n"
        "    assert abs(max(lzs) - min(tzs)) < 0.03, 'Tabletop not resting flush on legs'\n"
        "assert abs(min(ozs) - max(tzs)) < 0.03, 'Obelisk not resting flush on tabletop'\n"
        "print('BLENDER_V7_STRUCT_OK')\n"
    )

    return {
        "scene_id": f"{prefix}_7c_{idx:02d}_furniture",
        "domain": "blender_bpy",
        "family": "atlas_grounded_furniture",
        "v6_spec": public_spec,
        "atlas_spec": hidden_atlas_spec,
        "base_prompt": base_prompt,
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy},
        "test_files": {
            "tests/_verify_bpy.py": verify_py,
            "tests/test_blender_scene.py": _stage7_structural_pytest_runner(public_spec),
        },
        "gold_patch": {"src/build_scene.py": gold},
    }


def _scene_7d_courtyard_arch(idx: int, is_bench: bool) -> dict[str, Any]:
    prefix = "s7bench" if is_bench else "s7train"
    train_scales = (0.60, 0.78, 1.42, 1.72, 1.98, 2.26)
    bench_scales = (0.65, 1.54, 2.22)
    s_mult = bench_scales[idx % len(bench_scales)] if is_bench else train_scales[idx % len(train_scales)]

    depth_ratios = (0.68, 0.92, 0.78) if is_bench else (0.70, 0.90, 0.76, 0.95, 0.66, 0.84)
    dr = depth_ratios[idx % len(depth_ratios)]

    tag = f"{prefix}_{idx:02d}"
    room_w = round(4.20 * s_mult, 3)
    room_d = round(room_w * dr, 3)
    floor_t = round(0.20 * s_mult, 3)
    wall_t = round(0.22 * s_mult, 3)
    wall_h = round(2.25 * s_mult, 3)
    plinth_w = round(0.68 * s_mult, 3)
    plinth_h = round(0.96 * s_mult, 3)
    total_h = round(floor_t + wall_h, 4)

    north_y = round(room_d * 0.5 - wall_t * 0.5, 4)
    west_x = round(-room_w * 0.5 + wall_t * 0.5, 4)
    west_len_y = round(room_d - wall_t, 4)
    west_y = round(-wall_t * 0.5, 4)
    wall_z = round(floor_t + wall_h * 0.5, 4)
    plinth_z = round(floor_t + plinth_h * 0.5, 4)

    public_spec = {
        "check_grounding": True,
        "ground_z": 0.0,
        "check_overlaps": True,
    }
    hidden_atlas_spec = {
        **public_spec,
        "expected_extents": [room_w, room_d, total_h],
        "proportion_tolerance": 0.14,
        "target_scale_mult": s_mult,
    }

    base_prompt = (
        f"Reconstruct the architectural L-corner courtyard in src/build_scene.py ('AtlasFloor_{tag}', 'AtlasNorthWall_{tag}', "
        f"'AtlasWestWall_{tag}', and 'AtlasPlinth_{tag}'). Ground 'AtlasFloor_{tag}' on z=0.0, rest 'AtlasNorthWall_{tag}' along "
        f"the +Y edge on top of the floor, trim 'AtlasWestWall_{tag}' along the -X edge on top of the floor so the northwest "
        f"L-corner meets flush with zero wall collision, and center 'AtlasPlinth_{tag}' flush on top of the floor. Save output.blend and run pytest."
    )

    buggy = (
        "import bpy\nimport bmesh\n\n"
        "def add_slab(name, sx, sy, sz, loc):\n"
        "    mesh = bpy.data.meshes.new(name + '_m')\n"
        "    obj = bpy.data.objects.new(name, mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_cube(bm, size=1.0)\n"
        "    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)\n"
        "    bm.to_mesh(mesh); bm.free()\n"
        "    obj.location = loc\n"
        "    return obj\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    # Draft bug: uncalibrated 1.0x default courtyard with WestWall colliding through NorthWall and Floor!\n"
        f"    add_slab('AtlasFloor_{tag}', 4.0, 3.2, 0.20, (0.0, 0.0, 0.10))\n"
        f"    add_slab('AtlasNorthWall_{tag}', 4.0, 0.20, 2.20, (0.0, 1.50, 1.30))\n"
        f"    add_slab('AtlasWestWall_{tag}', 0.20, 3.80, 2.20, (-1.90, 0.0, 1.10))\n"
        f"    add_slab('AtlasPlinth_{tag}', 0.65, 0.65, 0.90, (0.0, 0.0, 0.65))\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold = (
        "import bpy\nimport bmesh\n\n"
        "def add_slab(name, sx, sy, sz, loc):\n"
        "    mesh = bpy.data.meshes.new(name + '_m')\n"
        "    obj = bpy.data.objects.new(name, mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    bm = bmesh.new()\n"
        "    bmesh.ops.create_cube(bm, size=1.0)\n"
        "    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)\n"
        "    bm.to_mesh(mesh); bm.free()\n"
        "    obj.location = loc\n"
        "    return obj\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"    add_slab('AtlasFloor_{tag}', {room_w}, {room_d}, {floor_t}, (0.0, 0.0, {round(floor_t * 0.5, 4)}))\n"
        f"    add_slab('AtlasNorthWall_{tag}', {room_w}, {wall_t}, {wall_h}, (0.0, {north_y}, {wall_z}))\n"
        f"    add_slab('AtlasWestWall_{tag}', {wall_t}, {west_len_y}, {wall_h}, ({west_x}, {west_y}, {wall_z}))\n"
        f"    add_slab('AtlasPlinth_{tag}', {plinth_w}, {plinth_w}, {plinth_h}, (0.0, 0.0, {plinth_z}))\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import bpy\n"
        f"fl = bpy.data.objects.get('AtlasFloor_{tag}')\n"
        f"nw = bpy.data.objects.get('AtlasNorthWall_{tag}')\n"
        f"ww = bpy.data.objects.get('AtlasWestWall_{tag}')\n"
        f"pl = bpy.data.objects.get('AtlasPlinth_{tag}')\n"
        "assert fl and nw and ww and pl\n"
        "fl_zs = [(fl.matrix_world @ v.co).z for v in fl.data.vertices]\n"
        "ww_ys = [(ww.matrix_world @ v.co).y for v in ww.data.vertices]\n"
        "ww_zs = [(ww.matrix_world @ v.co).z for v in ww.data.vertices]\n"
        "nw_ys = [(nw.matrix_world @ v.co).y for v in nw.data.vertices]\n"
        "assert abs(min(fl_zs) - 0.0) < 0.03, 'Floor not grounded on z=0.0'\n"
        "assert abs(min(ww_zs) - max(fl_zs)) < 0.03, 'WestWall sinks into or floats above Floor'\n"
        "assert max(ww_ys) <= min(nw_ys) + 0.03, 'WestWall collides through NorthWall at L-corner'\n"
        "print('BLENDER_V7_STRUCT_OK')\n"
    )

    return {
        "scene_id": f"{prefix}_7d_{idx:02d}_courtyard",
        "domain": "blender_bpy",
        "family": "atlas_courtyard_arch",
        "v6_spec": public_spec,
        "atlas_spec": hidden_atlas_spec,
        "base_prompt": base_prompt,
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy},
        "test_files": {
            "tests/_verify_bpy.py": verify_py,
            "tests/test_blender_scene.py": _stage7_structural_pytest_runner(public_spec),
        },
        "gold_patch": {"src/build_scene.py": gold},
    }


def build_all_stage7_atlas_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate `72` train tasks (`24` scenes x `0/1/4` views) and `36` held-out `AtlasBench-36` tasks (`12` scenes x `0/1/4` views)."""
    builders = (
        _scene_7a_geonodes_colonnade,
        _scene_7b_geonodes_portal,
        _scene_7c_grounded_furniture,
        _scene_7d_courtyard_arch,
    )
    train_tasks: list[dict[str, Any]] = []
    bench_tasks: list[dict[str, Any]] = []
    for fn in builders:
        for i in range(6):
            train_tasks.extend(_expand_spectrum_variants(fn(i, is_bench=False)))
        for j in range(30, 33):
            bench_tasks.extend(_expand_spectrum_variants(fn(j, is_bench=True)))
    return train_tasks, bench_tasks


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    bench_dir = repo_root / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    train_tasks, bench_tasks = build_all_stage7_atlas_tasks()
    (bench_dir / "blender_stage7_atlas_train.json").write_text(json.dumps(train_tasks, indent=2), encoding="utf-8")
    (bench_dir / "blender_stage7_atlas_bench.json").write_text(json.dumps(bench_tasks, indent=2), encoding="utf-8")
    print(f"Wrote {len(train_tasks)} Stage 7 Atlas train tasks and {len(bench_tasks)} AtlasBench-36 held-out tasks.")


if __name__ == "__main__":
    main()
