#!/usr/bin/env python3
"""Generate Stage 6 Headless Blender 4.2.3 LTS Tasks: Geometry Nodes + Multi-Object 3D Architecture (80 train + 32 bench).

Families (20 train + 8 held-out bench per family):
1. `procedural_geonodes`: Blender 4.2 `GeometryNodeTree` + `interface.new_socket` + `GeometryNodeMeshLine` +
   `GeometryNodeInstanceOnPoints` colonnade/array scenes verified via `depsgraph.object_instances`.
2. `geonodes_arch_join`: Blender 4.2 `GeometryNodeTree` + `GeometryNodeTransform` + `GeometryNodeJoinGeometry`
   parametric portal/archway assemblies with grounded columns and flush top lintel.
3. `multi_object_grounding`: Multi-object 3D table/pedestal + legs + tabletop + prop scenes requiring `0` floating
   components under Ground-BFS reachability (`check_grounding=True`) and `0` volumetric overlaps.
4. `multi_object_arch`: Multi-object floor + flush L-corner architectural walls + central monument requiring
   `0` wall interpenetrations under inward-shrunk BVH overlap checks (`check_overlaps=True`), `0` floating parts,
   and exact room bounding extents (`+-8%`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _stage6_pytest_runner(spec_dict: dict[str, Any], extra_verify_rel: str = "tests/_verify_bpy.py") -> str:
    spec_json_literal = repr(json.dumps(spec_dict))
    return (
        "import json\n"
        "import os\n"
        "import shutil\n"
        "import subprocess\n\n"
        "def test_stage6_headless_blender_scene():\n"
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
        "    assert v.returncode == 0 and 'BLENDER_V6_TASK_OK' in v.stdout, (\n"
        "        f'Stage 6 scene verification failed:\\n{v.stdout}\\n{v.stderr}'\n"
        "    )\n"
        f"    with open('_v6_pytest_spec.json', 'w', encoding='utf-8') as fp:\n"
        f"        fp.write({spec_json_literal})\n"
        "    rv_script = os.environ.get('V6_RENDER_VERIFY_SCRIPT', '')\n"
        "    if rv_script and os.path.exists(rv_script):\n"
        "        rv = subprocess.run(\n"
        "            [blender_bin, '--background', 'output.blend', '--factory-startup', '-noaudio', '--threads', '2',\n"
        "             '--python', rv_script, '--', '--spec-json', '_v6_pytest_spec.json', '--out-dir', '.', '--samples', '4'],\n"
        "            capture_output=True, text=True, timeout=75,\n"
        "        )\n"
        "        assert rv.returncode == 0 and 'BLENDER_V6_VERIFY_OK' in rv.stdout, (\n"
        "            f'4-view / 3D mesh verifier failed:\\n{rv.stdout}\\n{rv.stderr}'\n"
        "        )\n"
    )


def _family_6a_geonodes_line_array(idx: int, is_bench: bool) -> dict[str, Any]:
    prefix = "s6bench" if is_bench else "s6train"
    nouns = ["colonnade", "bollard_row", "pylon_array", "totem_line", "obelisk_row", "lantern_posts", "pillar_walk", "beacon_line"]
    label = f"{nouns[idx % len(nouns)]}_{prefix}_{idx:02d}"
    count = 3 + (idx % 4)  # 3..6 instances
    step_x = round(1.6 + (idx % 3) * 0.4, 2)  # >= 1.6m spacing, pillar width 0.6m -> zero overlap
    col_w = 0.6
    col_h = round(1.8 + (idx % 4) * 0.4, 2)
    total_span_x = round((count - 1) * step_x + col_w, 4)

    spec = {
        "check_grounding": True,
        "ground_z": 0.0,
        "check_overlaps": True,
        "require_geonodes_modifier": True,
        "required_geonodes": ["GeometryNodeMeshLine", "GeometryNodeInstanceOnPoints"],
        "expected_extents": [total_span_x, col_w, col_h],
        "proportion_tolerance": 0.08,
    }

    prompt = (
        f"Fix the Blender 4.2 Geometry Nodes modifier on object '{label}' in src/build_scene.py. "
        f"Use GeometryNodeTree with ng.interface.new_socket('Geometry', in_out='INPUT'/'OUTPUT', socket_type='NodeSocketGeometry'), "
        f"create a GeometryNodeMeshLine with Count={count} starting at (0, 0, {round(col_h * 0.5, 3)}) with Offset=({step_x}, 0, 0), "
        f"and wire GeometryNodeInstanceOnPoints using a GeometryNodeMeshCube of Size=({col_w}, {col_w}, {col_h}) so all {count} "
        f"pillars touch ground z=0.0 without overlapping and span ({total_span_x}, {col_w}, {col_h}). Save output.blend and verify with pytest."
    )

    buggy = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('CarrierMesh')\n"
        f"    obj = bpy.data.objects.new('{label}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    mod = obj.modifiers.new(name='GeoColonnade', type='NODES')\n"
        "    ng = bpy.data.node_groups.new('ColonnadeTree', 'GeometryNodeTree')\n"
        "    mod.node_group = ng\n"
        "    ng.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')\n"
        "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "    out_node = ng.nodes.new('NodeGroupOutput')\n"
        "    # Bug: MeshLine and InstanceOnPoints nodes are missing, so 0 instances are generated\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    gold = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('CarrierMesh')\n"
        f"    obj = bpy.data.objects.new('{label}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    mod = obj.modifiers.new(name='GeoColonnade', type='NODES')\n"
        "    ng = bpy.data.node_groups.new('ColonnadeTree', 'GeometryNodeTree')\n"
        "    mod.node_group = ng\n"
        "    ng.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')\n"
        "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "    line_n = ng.nodes.new('GeometryNodeMeshLine')\n"
        "    line_n.mode = 'OFFSET'\n"
        f"    line_n.inputs['Count'].default_value = {count}\n"
        f"    line_n.inputs['Start Location'].default_value = (0.0, 0.0, {round(col_h * 0.5, 4)})\n"
        f"    line_n.inputs['Offset'].default_value = ({step_x}, 0.0, 0.0)\n"
        "    cube_n = ng.nodes.new('GeometryNodeMeshCube')\n"
        f"    cube_n.inputs['Size'].default_value = ({col_w}, {col_w}, {col_h})\n"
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
        "xs, ys, zs = [], [], []\n"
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
        "            wv = mw @ v.co\n"
        "            xs.append(wv.x); ys.append(wv.y); zs.append(wv.z)\n"
        "    if owner is not None:\n"
        "        owner.to_mesh_clear()\n"
        f"assert inst_meshes == {count}, f'Expected {count} instances, got {{inst_meshes}}'\n"
        "assert abs(min(zs) - 0.0) < 0.03, f'Pillars not grounded at z=0: min_z={min(zs)}'\n"
        f"assert abs((max(xs) - min(xs)) - {total_span_x}) < 0.08\n"
        f"assert abs((max(zs) - min(zs)) - {col_h}) < 0.08\n"
        "print('BLENDER_V6_TASK_OK')\n"
    )

    return {
        "task_id": f"{prefix}_6a_{idx:02d}_geonodes_array",
        "domain": "blender_bpy",
        "family": "procedural_geonodes",
        "v6_spec": spec,
        "prompt": prompt,
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy},
        "test_files": {"tests/_verify_bpy.py": verify_py, "tests/test_blender_scene.py": _stage6_pytest_runner(spec)},
        "gold_patch": {"src/build_scene.py": gold},
    }


def _family_6b_geonodes_portal_arch(idx: int, is_bench: bool) -> dict[str, Any]:
    prefix = "s6bench" if is_bench else "s6train"
    label = f"portal_arch_{prefix}_{idx:02d}"
    span_w = round(2.8 + (idx % 4) * 0.4, 2)
    post_t = 0.5
    post_h = round(2.2 + (idx % 3) * 0.4, 2)
    lintel_h = 0.45
    half_x = round((span_w - post_t) * 0.5, 4)
    total_h = round(post_h + lintel_h, 4)

    spec = {
        "check_grounding": True,
        "ground_z": 0.0,
        "check_overlaps": False,
        "require_geonodes_modifier": True,
        "required_geonodes": ["GeometryNodeTransform", "GeometryNodeJoinGeometry"],
        "expected_extents": [span_w, post_t, total_h],
        "proportion_tolerance": 0.08,
    }

    prompt = (
        f"In src/build_scene.py, complete the Blender 4.2 Geometry Nodes portal '{label}'. "
        f"Inside one GeometryNodeTree (using GeometryNodeMeshCube, GeometryNodeTransform, and GeometryNodeJoinGeometry), "
        f"place left and right posts of Size=({post_t}, {post_t}, {post_h}) at x=-{half_x} and x=+{half_x} resting on z=0.0, "
        f"and place the top lintel of Size=({span_w}, {post_t}, {lintel_h}) flush on top of the posts (not floating!) "
        f"so total world extents equal ({span_w}, {post_t}, {total_h}) with zero floating parts. Save output.blend and run pytest."
    )

    buggy = (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "    mesh = bpy.data.meshes.new('PortalCarrier')\n"
        f"    obj = bpy.data.objects.new('{label}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    mod = obj.modifiers.new(name='PortalNodes', type='NODES')\n"
        "    ng = bpy.data.node_groups.new('PortalTree', 'GeometryNodeTree')\n"
        "    mod.node_group = ng\n"
        "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "    post_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        f"    post_c.inputs['Size'].default_value = ({post_t}, {post_t}, {post_h})\n"
        "    t_left = ng.nodes.new('GeometryNodeTransform')\n"
        f"    t_left.inputs['Translation'].default_value = (-{half_x}, 0.0, {round(post_h * 0.5, 4)})\n"
        "    lintel_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        f"    lintel_c.inputs['Size'].default_value = ({span_w}, {post_t}, {lintel_h})\n"
        "    t_top = ng.nodes.new('GeometryNodeTransform')\n"
        "    # Bug: right post is missing and top lintel floats 0.9m too high in the air!\n"
        f"    t_top.inputs['Translation'].default_value = (0.0, 0.0, {round(post_h + lintel_h * 0.5 + 0.9, 4)})\n"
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
        "    mod = obj.modifiers.new(name='PortalNodes', type='NODES')\n"
        "    ng = bpy.data.node_groups.new('PortalTree', 'GeometryNodeTree')\n"
        "    mod.node_group = ng\n"
        "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "    post_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        f"    post_c.inputs['Size'].default_value = ({post_t}, {post_t}, {post_h})\n"
        "    t_left = ng.nodes.new('GeometryNodeTransform')\n"
        f"    t_left.inputs['Translation'].default_value = (-{half_x}, 0.0, {round(post_h * 0.5, 4)})\n"
        "    t_right = ng.nodes.new('GeometryNodeTransform')\n"
        f"    t_right.inputs['Translation'].default_value = ({half_x}, 0.0, {round(post_h * 0.5, 4)})\n"
        "    lintel_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        f"    lintel_c.inputs['Size'].default_value = ({span_w}, {post_t}, {lintel_h})\n"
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
        "xs = [v.co.x for v in m.vertices]; ys = [v.co.y for v in m.vertices]; zs = [v.co.z for v in m.vertices]\n"
        "eo.to_mesh_clear()\n"
        "assert abs(min(zs) - 0.0) < 0.02\n"
        f"assert abs(max(zs) - {total_h}) < 0.05, f'Wrong portal height {{max(zs)}} vs {total_h}'\n"
        f"assert abs((max(xs) - min(xs)) - {span_w}) < 0.05\n"
        "print('BLENDER_V6_TASK_OK')\n"
    )

    return {
        "task_id": f"{prefix}_6b_{idx:02d}_geonodes_portal",
        "domain": "blender_bpy",
        "family": "geonodes_arch_join",
        "v6_spec": spec,
        "prompt": prompt,
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy},
        "test_files": {"tests/_verify_bpy.py": verify_py, "tests/test_blender_scene.py": _stage6_pytest_runner(spec)},
        "gold_patch": {"src/build_scene.py": gold},
    }


def _family_6c_multi_object_table_grounding(idx: int, is_bench: bool) -> dict[str, Any]:
    prefix = "s6bench" if is_bench else "s6train"
    tag = f"{prefix}_{idx:02d}"
    tw = round(2.0 + (idx % 3) * 0.4, 2)
    td = round(1.2 + (idx % 2) * 0.4, 2)
    leg_h = round(0.8 + (idx % 3) * 0.15, 2)
    top_t = 0.12
    vase_h = 0.40
    leg_w = 0.14
    lx = round(tw * 0.5 - leg_w * 0.5, 4)
    ly = round(td * 0.5 - leg_w * 0.5, 4)
    total_h = round(leg_h + top_t + vase_h, 4)

    spec = {
        "check_grounding": True,
        "ground_z": 0.0,
        "check_overlaps": True,
        "expected_extents": [tw, td, total_h],
        "proportion_tolerance": 0.08,
    }

    prompt = (
        f"Fix the multi-object table assembly in src/build_scene.py ('TableTop_{tag}', four legs 'Leg_0..3_{tag}', "
        f"and centerpiece 'CenterVase_{tag}'). Right now the legs float above z=0.0 and 'CenterVase_{tag}' floats "
        f"above the tabletop. Ground all four legs of height {leg_h} on z=0.0 at corners (+-{lx}, +-{ly}), place "
        f"'TableTop_{tag}' ({tw} x {td} x {top_t}) flush on top of the legs, and rest 'CenterVase_{tag}' (height {vase_h}) "
        f"flush on top of 'TableTop_{tag}' with zero floating parts and zero overlaps (total height {total_h}). Save output.blend and run pytest."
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
        "    # Bug: legs float 0.45m above z=0.0, and CenterVase floats 0.60m above the tabletop!\n"
        f"    corners = [(-{lx}, -{ly}), ({lx}, -{ly}), (-{lx}, {ly}), ({lx}, {ly})]\n"
        "    for i, (cx, cy) in enumerate(corners):\n"
        f"        add_box(f'Leg_{{i}}_{tag}', {leg_w}, {leg_w}, {leg_h}, (cx, cy, {round(leg_h * 0.5 + 0.45, 4)}))\n"
        f"    add_box('TableTop_{tag}', {tw}, {td}, {top_t}, (0.0, 0.0, {round(leg_h + top_t * 0.5 + 0.45, 4)}))\n"
        f"    add_box('CenterVase_{tag}', 0.28, 0.28, {vase_h}, (0.0, 0.0, {round(leg_h + top_t + vase_h * 0.5 + 1.05, 4)}))\n"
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
        f"        add_box(f'Leg_{{i}}_{tag}', {leg_w}, {leg_w}, {leg_h}, (cx, cy, {round(leg_h * 0.5, 4)}))\n"
        f"    add_box('TableTop_{tag}', {tw}, {td}, {top_t}, (0.0, 0.0, {round(leg_h + top_t * 0.5, 4)}))\n"
        f"    add_box('CenterVase_{tag}', 0.28, 0.28, {vase_h}, (0.0, 0.0, {round(leg_h + top_t + vase_h * 0.5, 4)}))\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import bpy\n"
        f"top = bpy.data.objects.get('TableTop_{tag}')\n"
        f"vase = bpy.data.objects.get('CenterVase_{tag}')\n"
        "assert top is not None and vase is not None\n"
        "for i in range(4):\n"
        f"    leg = bpy.data.objects.get(f'Leg_{{i}}_{tag}')\n"
        "    assert leg is not None\n"
        "    zs = [(leg.matrix_world @ v.co).z for v in leg.data.vertices]\n"
        f"    assert abs(min(zs) - 0.0) < 0.02 and abs(max(zs) - {leg_h}) < 0.02\n"
        "tzs = [(top.matrix_world @ v.co).z for v in top.data.vertices]\n"
        f"assert abs(min(tzs) - {leg_h}) < 0.02 and abs(max(tzs) - {round(leg_h + top_t, 4)}) < 0.02\n"
        "vzs = [(vase.matrix_world @ v.co).z for v in vase.data.vertices]\n"
        f"assert abs(min(vzs) - {round(leg_h + top_t, 4)}) < 0.02 and abs(max(vzs) - {total_h}) < 0.02\n"
        "print('BLENDER_V6_TASK_OK')\n"
    )

    return {
        "task_id": f"{prefix}_6c_{idx:02d}_table_grounding",
        "domain": "blender_bpy",
        "family": "multi_object_grounding",
        "v6_spec": spec,
        "prompt": prompt,
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy},
        "test_files": {"tests/_verify_bpy.py": verify_py, "tests/test_blender_scene.py": _stage6_pytest_runner(spec)},
        "gold_patch": {"src/build_scene.py": gold},
    }


def _family_6d_arch_room_walls(idx: int, is_bench: bool) -> dict[str, Any]:
    prefix = "s6bench" if is_bench else "s6train"
    tag = f"{prefix}_{idx:02d}"
    room_w = round(4.0 + (idx % 3) * 0.8, 2)
    room_d = round(3.2 + (idx % 3) * 0.6, 2)
    floor_t = 0.20
    wall_t = 0.20
    wall_h = round(2.2 + (idx % 2) * 0.4, 2)
    total_h = round(floor_t + wall_h, 4)
    north_y = round(room_d * 0.5 - wall_t * 0.5, 4)
    west_x = round(-room_w * 0.5 + wall_t * 0.5, 4)
    west_len_y = round(room_d - wall_t, 4)
    west_y = round(-wall_t * 0.5, 4)
    wall_z = round(floor_t + wall_h * 0.5, 4)

    spec = {
        "check_grounding": True,
        "ground_z": 0.0,
        "check_overlaps": True,
        "expected_extents": [room_w, room_d, total_h],
        "proportion_tolerance": 0.08,
    }

    prompt = (
        f"Fix the architectural L-corner courtyard in src/build_scene.py ('Floor_{tag}', 'NorthWall_{tag}', "
        f"'WestWall_{tag}', and 'Pedestal_{tag}'). Currently 'WestWall_{tag}' collides through 'NorthWall_{tag}' "
        f"at the northwest corner and sinks into 'Floor_{tag}'. Keep 'Floor_{tag}' ({room_w} x {room_d} x {floor_t}) "
        f"grounded on z=0.0 (top at z={floor_t}), place 'NorthWall_{tag}' ({room_w} x {wall_t} x {wall_h}) at "
        f"(0.0, {north_y}, {wall_z}), trim and position 'WestWall_{tag}' ({wall_t} x {west_len_y} x {wall_h}) at "
        f"({west_x}, {west_y}, {wall_z}) so the L-corner meets flush with zero wall overlap, and rest 'Pedestal_{tag}' "
        f"(0.6 x 0.6 x 0.9) centered on top of the floor at z={round(floor_t + 0.45, 4)}. Save output.blend and run pytest."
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
        f"    add_slab('Floor_{tag}', {room_w}, {room_d}, {floor_t}, (0.0, 0.0, {round(floor_t * 0.5, 4)}))\n"
        f"    add_slab('NorthWall_{tag}', {room_w}, {wall_t}, {wall_h}, (0.0, {north_y}, {wall_z}))\n"
        "    # Bug: WestWall uses full room_d+0.6 length and sinks into Floor, colliding right through NorthWall and Floor!\n"
        f"    add_slab('WestWall_{tag}', {wall_t}, {round(room_d + 0.6, 2)}, {wall_h}, ({west_x}, 0.0, {round(wall_h * 0.5, 4)}))\n"
        f"    add_slab('Pedestal_{tag}', 0.6, 0.6, 0.9, (0.0, 0.0, {round(floor_t + 0.45, 4)}))\n"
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
        f"    add_slab('Floor_{tag}', {room_w}, {room_d}, {floor_t}, (0.0, 0.0, {round(floor_t * 0.5, 4)}))\n"
        f"    add_slab('NorthWall_{tag}', {room_w}, {wall_t}, {wall_h}, (0.0, {north_y}, {wall_z}))\n"
        f"    add_slab('WestWall_{tag}', {wall_t}, {west_len_y}, {wall_h}, ({west_x}, {west_y}, {wall_z}))\n"
        f"    add_slab('Pedestal_{tag}', 0.6, 0.6, 0.9, (0.0, 0.0, {round(floor_t + 0.45, 4)}))\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )

    verify_py = (
        "import bpy\n"
        f"fl = bpy.data.objects.get('Floor_{tag}')\n"
        f"nw = bpy.data.objects.get('NorthWall_{tag}')\n"
        f"ww = bpy.data.objects.get('WestWall_{tag}')\n"
        f"pd = bpy.data.objects.get('Pedestal_{tag}')\n"
        "assert fl and nw and ww and pd\n"
        "ww_ys = [(ww.matrix_world @ v.co).y for v in ww.data.vertices]\n"
        "ww_zs = [(ww.matrix_world @ v.co).z for v in ww.data.vertices]\n"
        "nw_ys = [(nw.matrix_world @ v.co).y for v in nw.data.vertices]\n"
        f"assert abs(min(ww_zs) - {floor_t}) < 0.02, f'WestWall sinks below floor top: {{min(ww_zs)}}'\n"
        "assert max(ww_ys) <= min(nw_ys) + 0.02, f'WestWall collides into NorthWall: max_y={max(ww_ys)} vs {min(nw_ys)}'\n"
        "print('BLENDER_V6_TASK_OK')\n"
    )

    return {
        "task_id": f"{prefix}_6d_{idx:02d}_arch_walls",
        "domain": "blender_bpy",
        "family": "multi_object_arch",
        "v6_spec": spec,
        "prompt": prompt,
        "files": {"src/__init__.py": "", "src/build_scene.py": buggy},
        "test_files": {"tests/_verify_bpy.py": verify_py, "tests/test_blender_scene.py": _stage6_pytest_runner(spec)},
        "gold_patch": {"src/build_scene.py": gold},
    }


def build_all_stage6_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate 80 train tasks (`s6train_*`) and 32 held-out benchmark tasks (`s6bench_*`) with zero overlap."""
    builders = (
        _family_6a_geonodes_line_array,
        _family_6b_geonodes_portal_arch,
        _family_6c_multi_object_table_grounding,
        _family_6d_arch_room_walls,
    )
    train_tasks: list[dict[str, Any]] = []
    bench_tasks: list[dict[str, Any]] = []
    for fn in builders:
        for i in range(20):
            train_tasks.append(fn(i, is_bench=False))
        for j in range(30, 38):
            bench_tasks.append(fn(j, is_bench=True))
    return train_tasks, bench_tasks


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    bench_dir = repo_root / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    train_tasks, bench_tasks = build_all_stage6_tasks()
    (bench_dir / "blender_stage6_train.json").write_text(json.dumps(train_tasks, indent=2), encoding="utf-8")
    (bench_dir / "blender_stage6_bench.json").write_text(json.dumps(bench_tasks, indent=2), encoding="utf-8")
    print(f"Wrote {len(train_tasks)} Stage 6 train tasks and {len(bench_tasks)} Stage 6 bench tasks.")


if __name__ == "__main__":
    main()
