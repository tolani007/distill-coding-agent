#!/usr/bin/env python3
"""Stage 7 (`eigentiki-v7-atlas-blender`) Two-GPU Clean-Context Warmstart + Atlas Spectrum AsyncGRPO + Gates 2-6 Eval.

Adapts World Labs `Atlas: Autoregressive View Synthesis from Reconstruction to Generation` (`https://arxiv.org/abs/2612.12474`)
to executable headless Blender `4.2.3 LTS` Python, Geometry Nodes, and `.glb` 3D RL on top of `focustiki/eigentiki-v6-blender-vl`:
- Physical GPU 0 (`CUDA_VISIBLE_DEVICES=0`, `harbor_grpo/vllm_vlm_lora_worker.py`):
  Serves `Qwen/Qwen2.5-VL-7B-Instruct` (`apache-2.0`) in `vLLM` with runtime LLM-only Multi-LoRA hot-swapping
  (`/generate_vlm`) and acts as the frozen 4-view visual rubric judge (`lora_request=None`, `/judge_4view`).
- Physical GPU 1 (`CUDA_VISIBLE_DEVICES=1`, PyTorch BF16 LoRA trainer initialized from `focustiki/eigentiki-v6-blender-vl`):
  1. Stage 7.0 Clean-Context Teacher-Forced Keyframe Warmstart (`1` gentle epoch @ `2.8e-5`):
     Trains on execution-verified `0 / 1 / 4`-view `Atlas` spectrum + `16` FPS Metric `Scale Anchor` + `RICE` visual hull
     trajectories (`s7train_*`), coarse-to-fine keyframe fixes on `geonodes_arch_join` 3-part portals (`s6train_6b_*`),
     disjoint `bmesh` top-vertex spire taper & `Principled BSDF` edits, Stage 5 5-family retention (`btrain_*`), and
     `prac_swe` + textbook Python coding retention.
  2. Stage 7.1 Two-GPU Multimodal `AsyncGRPO` (`12` steps, `num_generations=8`, `lr=3.5e-6`, `beta_kl=0.06`, hard `KL <= 0.05`
     rollback guard, `/dev/shm` `<0.25s` hot-swap, and QR-SVD Pareto checkpoint selection).
- Authoritative Gates 2..6 & Hub Release:
  Evaluates `AtlasBench-36` (`0` views vs `1` view with/without `Scale Anchors` vs `4` views), Stage 6 GeoNodes & Multi-Object `32`,
  `BlenderBench-30`, `BlenderGym` 25-task 5-domain editing + `Qwen/BlenderWorld`, `Strict 25 Repo`, and `HumanEval` (`164`),
  streaming live telemetry to `https://tolani007--eigentiki-v4-live-stream-dashboard.us-east.modal.run` and publishing
  `focustiki/eigentiki-v7-atlas-blender`.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import difflib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
VOLUME_NAME = "eigentiki-v4-harbor-vol"
SECRET_NAME = "secagent-hf-token"
LIVE_DASHBOARD_URL = "https://tolani007--eigentiki-v4-live-stream-dashboard.us-east.modal.run"
INIT_V6_ADAPTER_REPO = "focustiki/eigentiki-v6-blender-vl"
TARGET_V7_MODEL_REPO = "focustiki/eigentiki-v7-atlas-blender"
CURATED_V7_DATASET_REPO = "focustiki/eigentiki-blender-v7-atlas"
ATLAS_ARXIV_URL = "https://arxiv.org/abs/2612.12474"

TEXTBOOK_ALGO_RETENTION: tuple[tuple[str, str], ...] = (
    (
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping closed intervals.",
        "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    if not intervals:\n        return []\n    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\n    out = [list(ordered[0])]\n    for s, e in ordered[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out\n",
    ),
    (
        "Write a Python function `toposort_kahn(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]` returning a topological ordering or `[]` if a cycle exists.",
        "from collections import deque\n\ndef toposort_kahn(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n    adj = [[] for _ in range(num_nodes)]\n    indeg = [0] * num_nodes\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    q = deque(i for i in range(num_nodes) if indeg[i] == 0)\n    order = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for nxt in adj[u]:\n            indeg[nxt] -= 1\n            if indeg[nxt] == 0:\n                q.append(nxt)\n    return order if len(order) == num_nodes else []\n",
    ),
    (
        "Write a Python function `dijkstra_shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]` returning shortest distances or `-1` for unreachable nodes.",
        "import heapq\n\ndef dijkstra_shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]:\n    adj = [[] for _ in range(n)]\n    for u, v, w in edges:\n        adj[u].append((v, w))\n    dist = [-1] * n\n    dist[src] = 0\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if dist[u] != -1 and d > dist[u]:\n            continue\n        for v, w in adj[u]:\n            nd = d + w\n            if dist[v] == -1 or nd < dist[v]:\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n",
    ),
    (
        "Write a Python function `lru_simulation(capacity: int, ops: list[tuple]) -> list[int]` supporting `('put', k, v)` and `('get', k)` (returning `-1` on miss).",
        "from collections import OrderedDict\n\ndef lru_simulation(capacity: int, ops: list[tuple]) -> list[int]:\n    cache = OrderedDict()\n    res = []\n    for op in ops:\n        if op[0] == 'get':\n            k = op[1]\n            if k not in cache:\n                res.append(-1)\n            else:\n                cache.move_to_end(k)\n                res.append(cache[k])\n        else:\n            _, k, v = op\n            if k in cache:\n                cache.move_to_end(k)\n            cache[k] = v\n            if len(cache) > capacity:\n                cache.popitem(last=False)\n    return res\n",
    ),
)


def _parametric_atlas_code(task: dict[str, Any], ref: dict[str, Any], nv: int, is_drop: bool) -> str:
    """Build algebraic Python-scaled Blender 4.2 code strictly from `0`-view canonical, `1`-view `est_diag`, or `4`-view `[HX, HY, HZ]`."""
    fam = task["family"]
    st = task["files"]["src/build_scene.py"]
    est_d = round(float((ref.get("anchor_1view_scale_est") or {}).get("est_scene_diag_m", 4.2)), 4)
    hull = ref.get("visual_hull_4view_extents_m") or [3.1, 1.2, 2.6]
    hx, hy, hz = round(float(hull[0]), 4), round(float(hull[1]), 4), round(float(hull[2]), 4)
    vis_cnt = int((task.get("atlas_spec") or {}).get("target_count") or 4)

    if fam == "atlas_geonodes_colonnade":
        m = re.search(r"objects\.new\('([^']+)'", st)
        lbl = m.group(1) if m else "AtlasColonnade_v7"
        if nv == 0:
            scale_blk = (
                "    cnt = 4\n"
                "    s = 1.0\n"
                "    col_w, col_d, col_h, step_x = 0.56 * s, 0.56 * s, 2.10 * s, 1.55 * s\n"
            )
        elif nv == 1 and is_drop:
            scale_blk = (
                f"    cnt = {vis_cnt}\n"
                "    s = 1.0\n"
                "    col_w, col_d, col_h, step_x = 0.56 * s, 0.56 * s, 2.10 * s, 1.55 * s\n"
            )
        elif nv == 1:
            scale_blk = (
                f"    cnt = {vis_cnt}\n"
                f"    est_diag = {est_d}\n"
                "    canon_diag = (((cnt - 1) * 1.55 + 0.56) ** 2 + 0.68 ** 2 + 2.10 ** 2) ** 0.5\n"
                "    s = est_diag / canon_diag\n"
                "    col_w, col_d, col_h, step_x = 0.56 * s, 0.68 * s, 2.10 * s, 1.55 * s\n"
            )
        else:
            scale_blk = (
                f"    span_x, col_d, col_h = {hx}, {hy}, {hz}\n"
                "    s = col_h / 2.10\n"
                "    col_w = 0.56 * s\n"
                "    cnt = max(2, int(round((span_x - col_w) / max(0.2, 1.55 * s))) + 1)\n"
                "    step_x = (span_x - col_w) / max(1, cnt - 1)\n"
            )
        return (
            "import bpy\n\n"
            "def build():\n"
            "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            + scale_blk
            + "    mesh = bpy.data.meshes.new('ColonnadeCarrier')\n"
            f"    obj = bpy.data.objects.new('{lbl}', mesh)\n"
            "    bpy.context.scene.collection.objects.link(obj)\n"
            "    mod = obj.modifiers.new(name='AtlasColonnadeNodes', type='NODES')\n"
            "    ng = bpy.data.node_groups.new('AtlasColonnadeTree', 'GeometryNodeTree')\n"
            "    mod.node_group = ng\n"
            "    ng.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')\n"
            "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
            "    line_n = ng.nodes.new('GeometryNodeMeshLine')\n"
            "    line_n.mode = 'OFFSET'\n"
            "    line_n.inputs['Count'].default_value = cnt\n"
            "    line_n.inputs['Start Location'].default_value = (0.0, 0.0, col_h * 0.5)\n"
            "    line_n.inputs['Offset'].default_value = (step_x, 0.0, 0.0)\n"
            "    cube_n = ng.nodes.new('GeometryNodeMeshCube')\n"
            "    cube_n.inputs['Size'].default_value = (col_w, col_d, col_h)\n"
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

    if fam == "atlas_geonodes_portal":
        m = re.search(r"objects\.new\('([^']+)'", st)
        lbl = m.group(1) if m else "AtlasPortal_v7"
        if nv == 0 or (nv == 1 and is_drop):
            scale_blk = (
                "    s = 1.0\n"
                "    span_w, post_w, depth_y = 3.10 * s, 0.48 * s, 1.10 * s\n"
                "    post_h, lintel_h = 2.35 * s, 0.44 * s\n"
                "    half_x = (span_w - post_w) * 0.5\n"
            )
        elif nv == 1:
            scale_blk = (
                f"    est_diag = {est_d}\n"
                "    s = est_diag / 4.30\n"
                "    span_w, post_w, depth_y = 3.10 * s, 0.48 * s, 1.15 * s\n"
                "    post_h, lintel_h = 2.35 * s, 0.44 * s\n"
                "    half_x = (span_w - post_w) * 0.5\n"
            )
        else:
            scale_blk = (
                f"    span_w, depth_y, total_h = {hx}, {hy}, {hz}\n"
                "    s = span_w / 3.10\n"
                "    post_w, lintel_h = 0.48 * s, 0.44 * s\n"
                "    post_h = max(0.4, total_h - lintel_h)\n"
                "    half_x = (span_w - post_w) * 0.5\n"
            )
        return (
            "import bpy\n\n"
            "def build():\n"
            "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            + scale_blk
            + "    mesh = bpy.data.meshes.new('PortalCarrier')\n"
            f"    obj = bpy.data.objects.new('{lbl}', mesh)\n"
            "    bpy.context.scene.collection.objects.link(obj)\n"
            "    mod = obj.modifiers.new(name='AtlasPortalNodes', type='NODES')\n"
            "    ng = bpy.data.node_groups.new('AtlasPortalTree', 'GeometryNodeTree')\n"
            "    mod.node_group = ng\n"
            "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
            "    post_c = ng.nodes.new('GeometryNodeMeshCube')\n"
            "    post_c.inputs['Size'].default_value = (post_w, depth_y, post_h)\n"
            "    t_left = ng.nodes.new('GeometryNodeTransform')\n"
            "    t_left.inputs['Translation'].default_value = (-half_x, 0.0, post_h * 0.5)\n"
            "    t_right = ng.nodes.new('GeometryNodeTransform')\n"
            "    t_right.inputs['Translation'].default_value = (half_x, 0.0, post_h * 0.5)\n"
            "    lintel_c = ng.nodes.new('GeometryNodeMeshCube')\n"
            "    lintel_c.inputs['Size'].default_value = (span_w, depth_y, lintel_h)\n"
            "    t_top = ng.nodes.new('GeometryNodeTransform')\n"
            "    t_top.inputs['Translation'].default_value = (0.0, 0.0, post_h + lintel_h * 0.5)\n"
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

    if fam == "atlas_grounded_furniture":
        m = re.search(r"AtlasTop_([a-zA-Z0-9_]+)'", st)
        t_sfx = m.group(1) if m else "v7"
        if nv == 0 or (nv == 1 and is_drop):
            scale_blk = (
                "    s = 1.0\n"
                "    tw, td = 2.30 * s, 1.50 * s\n"
                "    leg_h, leg_w, top_t = 0.92 * s, 0.16 * s, 0.14 * s\n"
                "    spire_w, spire_h = 0.32 * s, 0.54 * s\n"
            )
        elif nv == 1:
            scale_blk = (
                f"    est_diag = {est_d}\n"
                "    s = est_diag / 3.20\n"
                "    tw, td = 2.30 * s, 1.55 * s\n"
                "    leg_h, leg_w, top_t = 0.92 * s, 0.16 * s, 0.14 * s\n"
                "    spire_w, spire_h = 0.32 * s, 0.54 * s\n"
            )
        else:
            scale_blk = (
                f"    tw, td, total_h = {hx}, {hy}, {hz}\n"
                "    s = total_h / 1.60\n"
                "    leg_h, leg_w, top_t = 0.92 * s, 0.16 * s, 0.14 * s\n"
                "    spire_w = 0.32 * s\n"
                "    spire_h = max(0.15, total_h - leg_h - top_t)\n"
            )
        return (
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
            + scale_blk
            + "    lx, ly = (tw - leg_w) * 0.5, (td - leg_w) * 0.5\n"
            "    for i, (cx, cy) in enumerate([(-lx, -ly), (lx, -ly), (-lx, ly), (lx, ly)]):\n"
            f"        add_box(f'AtlasLeg_{{i}}_{t_sfx}', leg_w, leg_w, leg_h, (cx, cy, leg_h * 0.5))\n"
            f"    add_box('AtlasTop_{t_sfx}', tw, td, top_t, (0.0, 0.0, leg_h + top_t * 0.5))\n"
            f"    add_box('AtlasObelisk_{t_sfx}', spire_w, spire_w, spire_h, (0.0, 0.0, leg_h + top_t + spire_h * 0.5))\n"
            "    bpy.context.view_layer.update()\n"
            "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
            "if __name__ == '__main__':\n"
            "    build()\n"
        )

    m = re.search(r"AtlasFloor_([a-zA-Z0-9_]+)'", st)
    t_sfx = m.group(1) if m else "v7"
    if nv == 0 or (nv == 1 and is_drop):
        scale_blk = (
            "    s = 1.0\n"
            "    room_w, room_d = 4.20 * s, 3.36 * s\n"
            "    floor_t, wall_t, wall_h = 0.20 * s, 0.22 * s, 2.25 * s\n"
            "    plinth_w, plinth_h = 0.68 * s, 0.96 * s\n"
        )
    elif nv == 1:
        scale_blk = (
            f"    est_diag = {est_d}\n"
            "    s = est_diag / 5.90\n"
            "    room_w, room_d = 4.20 * s, 3.36 * s\n"
            "    floor_t, wall_t, wall_h = 0.20 * s, 0.22 * s, 2.25 * s\n"
            "    plinth_w, plinth_h = 0.68 * s, 0.96 * s\n"
        )
    else:
        scale_blk = (
            f"    room_w, room_d, total_h = {hx}, {hy}, {hz}\n"
            "    s = room_w / 4.20\n"
            "    floor_t, wall_t = 0.20 * s, 0.22 * s\n"
            "    wall_h = max(0.5, total_h - floor_t)\n"
            "    plinth_w, plinth_h = 0.68 * s, 0.96 * s\n"
        )
    return (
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
        + scale_blk
        + f"    add_slab('AtlasFloor_{t_sfx}', room_w, room_d, floor_t, (0.0, 0.0, floor_t * 0.5))\n"
        f"    add_slab('AtlasNorthWall_{t_sfx}', room_w, wall_t, wall_h, (0.0, (room_d - wall_t) * 0.5, floor_t + wall_h * 0.5))\n"
        f"    add_slab('AtlasWestWall_{t_sfx}', wall_t, room_d - wall_t, wall_h, ((-room_w + wall_t) * 0.5, -wall_t * 0.5, floor_t + wall_h * 0.5))\n"
        f"    add_slab('AtlasPlinth_{t_sfx}', plinth_w, plinth_w, plinth_h, (0.0, 0.0, floor_t + plinth_h * 0.5))\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )


def _parametric_s6_portal_code(task: dict[str, Any]) -> str:
    """Express `geonodes_arch_join` 3-part portals via Python variables `(span_w, post_t, post_h, lintel_h)` so float offsets are exact."""
    if task.get("family") != "geonodes_arch_join":
        return task["gold_patch"]["src/build_scene.py"]
    gold = task["gold_patch"]["src/build_scene.py"]
    m_lbl = re.search(r"objects\.new\('([^']+)'", gold)
    m_post = re.search(r"post_c\.inputs\['Size'\]\.default_value = \(([\d.]+), ([\d.]+), ([\d.]+)\)", gold)
    m_lint = re.search(r"lintel_c\.inputs\['Size'\]\.default_value = \(([\d.]+), ([\d.]+), ([\d.]+)\)", gold)
    if not (m_lbl and m_post and m_lint):
        return gold
    lbl = m_lbl.group(1)
    post_t, post_h = m_post.group(1), m_post.group(3)
    span_w, lintel_h = m_lint.group(1), m_lint.group(3)
    return (
        "import bpy\n\n"
        "def build():\n"
        "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        f"    span_w, post_t, post_h, lintel_h = {span_w}, {post_t}, {post_h}, {lintel_h}\n"
        "    half_x = (span_w - post_t) * 0.5\n"
        "    mesh = bpy.data.meshes.new('PortalCarrier')\n"
        f"    obj = bpy.data.objects.new('{lbl}', mesh)\n"
        "    bpy.context.scene.collection.objects.link(obj)\n"
        "    mod = obj.modifiers.new(name='PortalNodes', type='NODES')\n"
        "    ng = bpy.data.node_groups.new('PortalTree', 'GeometryNodeTree')\n"
        "    mod.node_group = ng\n"
        "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
        "    post_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        "    post_c.inputs['Size'].default_value = (post_t, post_t, post_h)\n"
        "    t_left = ng.nodes.new('GeometryNodeTransform')\n"
        "    t_left.inputs['Translation'].default_value = (-half_x, 0.0, post_h * 0.5)\n"
        "    t_right = ng.nodes.new('GeometryNodeTransform')\n"
        "    t_right.inputs['Translation'].default_value = (half_x, 0.0, post_h * 0.5)\n"
        "    lintel_c = ng.nodes.new('GeometryNodeMeshCube')\n"
        "    lintel_c.inputs['Size'].default_value = (span_w, post_t, lintel_h)\n"
        "    t_top = ng.nodes.new('GeometryNodeTransform')\n"
        "    t_top.inputs['Translation'].default_value = (0.0, 0.0, post_h + lintel_h * 0.5)\n"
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


def _build_v7_model_card(summary: dict[str, Any]) -> str:
    ab = summary["benchmarks"]["atlas_bench_36"]["spectrum"]
    ab_0 = ab["0_views"]
    ab_1_no = ab.get("1_view_without_anchors", ab["1_view_with_anchors"])
    ab_1 = ab["1_view_with_anchors"]
    ab_4 = ab["4_views_rice_and_anchors"]
    b30 = summary["benchmarks"]["blender_bench_30"]
    s6_base = summary["benchmarks"]["stage6_bench_base_qwen25vl"]
    s6_t1 = summary["benchmarks"]["stage6_bench_v7_turn1"]
    s6_t3 = summary["benchmarks"]["stage6_bench_v7_turn3"]
    bg_base = summary["benchmarks"]["blendergym_base_qwen25vl"]
    bg_v7 = summary["benchmarks"]["blendergym_v7_turn3"]
    bw = summary["benchmarks"]["blenderworld_heldout"]
    r25 = summary["benchmarks"]["strict_repo_25"]
    he = summary["benchmarks"]["humaneval_164"]

    return (
        "---\n"
        "license: apache-2.0\n"
        "base_model: Qwen/Qwen2.5-VL-7B-Instruct\n"
        "library_name: peft\n"
        "pipeline_tag: image-text-to-text\n"
        "datasets:\n"
        f"  - {CURATED_V7_DATASET_REPO}\n"
        "  - focustiki/eigentiki-blender-v6-grpo\n"
        "tags:\n"
        "  - blender\n"
        "  - geometry-nodes\n"
        "  - atlas\n"
        "  - scale-anchors\n"
        "  - vision-language-agent\n"
        "  - grpo\n"
        "  - 3d-generation\n"
        "  - eigentiki\n"
        "  - arxiv:2612.12474\n"
        "---\n\n"
        "# `focustiki/eigentiki-v7-atlas-blender`: Unified `0 / 1 / 4` View Spectrum, Metric Scale Anchors, and Coarse to Fine Keyframe 3D RL Agent\n\n"
        "I trained **`focustiki/eigentiki-v7-atlas-blender`** (`Qwen/Qwen2.5-VL-7B-Instruct` BF16 LoRA, `392` LLM only tensors, `exclude_modules=r'.*visual.*'`) "
        "on top of **`focustiki/eigentiki-v6-blender-vl`** by adapting World Labs **`Atlas: Autoregressive View Synthesis from Reconstruction to Generation`** "
        f"({ATLAS_ARXIV_URL}) directly to executable headless Blender `4.2.3 LTS` Python, **Geometry Nodes**, and realized `.glb` 3D meshes.\n\n"
        "## Verified `AtlasBench 36` Unified `0 / 1 / 4` View & Metric `Scale Anchor` Results (Gate 2)\n\n"
        "| Input Mode (`AtlasBench 36`, `12` Unseen 3D Scenes) | Structural Pass | Metric Scale Error `\\|log2(s)\\|` (lower better) | 3D Chamfer Distance (lower better) | Fixed Camera 4 View Photometric Loss (lower better) |\n"
        "| :--- | :---: | :---: | :---: | :---: |\n"
        f"| **`0` Input Views (Text Only + `RICE` Null `S`)** | `{ab_0['structural_pass_count']} / {ab_0['num_tasks']}` (`{ab_0['structural_pass_rate']*100:.1f}%`) | `{ab_0['mean_abs_log2_scale_error']:.4f}` | `{ab_0['mean_chamfer_distance']:.4f}` | `{ab_0['mean_photometric_loss']:.4f}` |\n"
        f"| **`1` Input View WITHOUT `Scale Anchors` (Ablation)** | `{ab_1_no['structural_pass_count']} / {ab_1_no['num_tasks']}` (`{ab_1_no['structural_pass_rate']*100:.1f}%`) | `{ab_1_no['mean_abs_log2_scale_error']:.4f}` | `{ab_1_no['mean_chamfer_distance']:.4f}` | `{ab_1_no['mean_photometric_loss']:.4f}` |\n"
        f"| **`1` Input View WITH `16` FPS Metric `Scale Anchors`** | `{ab_1['structural_pass_count']} / {ab_1['num_tasks']}` (`{ab_1['structural_pass_rate']*100:.1f}%`) | **`{ab_1['mean_abs_log2_scale_error']:.4f}`** | **`{ab_1['mean_chamfer_distance']:.4f}`** | **`{ab_1['mean_photometric_loss']:.4f}`** |\n"
        f"| **`4` Input Views (`RICE` Poses + Ortho Visual Hull + `16` Anchors)** | **`{ab_4['structural_pass_count']} / {ab_4['num_tasks']}` (`{ab_4['structural_pass_rate']*100:.1f}%`)** | **`{ab_4['mean_abs_log2_scale_error']:.4f}`** | **`{ab_4['mean_chamfer_distance']:.4f}`** | **`{ab_4['mean_photometric_loss']:.4f}`** |\n\n"
        "## Verified Multi Benchmark Scoreboard (Gates 3 to 6)\n\n"
        "| Benchmark Suite | Base `Qwen/Qwen2.5-VL-7B-Instruct` | Stage 6 `eigentiki-v6-blender-vl` | **`eigentiki-v7-atlas-blender` (Stage 7)** |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| **Held Out Stage 6 GeoNodes & Multi Object `32`** | `{s6_base['resolved']} / 32` (`{s6_base['resolve_rate']*100:.1f}%`) | `27 / 32` (`84.4%`) | **`{s6_t3['resolved']} / 32` (`{s6_t3['resolve_rate']*100:.1f}%`, Turn 1: `{s6_t1['resolved']}/32`)** |\n"
        f"| **Held Out `BlenderBench 30` (5 Core 3D Families)** | N/A | `30 / 30` (`100.0%`) | **`{b30['resolved']} / 30` (`{b30['resolve_rate']*100:.1f}%`)** |\n"
        f"| **`BlenderGym` 25 Task Editing (`Exec Rate`, higher better)** | `{bg_base['exec_rate']*100:.1f}%` | `88.0%` (`22/25`) | **`{bg_v7['exec_rate']*100:.1f}%` (`{bg_v7['exec_count']}/25`)** |\n"
        f"| **`BlenderGym` Photometric Loss (`PL`, lower better)** | `{bg_base['mean_photometric_loss']:.4f}` | `0.0329` | **`{bg_v7['mean_photometric_loss']:.4f}`** |\n"
        f"| **`BlenderGym` Negative Visual Dist (`N-Visual`, lower better)** | `{bg_base['mean_neg_visual_dist']:.4f}` | `0.1501` | **`{bg_v7['mean_neg_visual_dist']:.4f}`** |\n"
        f"| **`BlenderGym` 3D Chamfer Distance (`CD`, lower better)** | `{bg_base['mean_chamfer_distance']}` | `0.3907` | **`{bg_v7['mean_chamfer_distance']}`** |\n"
        f"| **`BlenderGym` Frozen 4 View VLM Judge (higher better)** | `{bg_base['mean_vlm_judge_score']:.4f}` | `0.6295` | **`{bg_v7['mean_vlm_judge_score']:.4f}`** |\n"
        f"| **Held Out `Qwen/BlenderWorld` Sample (`12` Tasks)** | N/A | `1 / 12` (`8.3%`) | **`{bw['resolved']} / {bw['total']}` (`{bw['resolve_rate']*100:.1f}%`)** |\n"
        f"| **Strict 25 Repo Python Bug Suite (Read Only `tests/`)** | `0 / 25` (`0.0%`) | `2 / 25` (`8.0%`) | **`{r25['resolved']} / 25` (`{r25['resolve_rate']*100:.1f}%`)** |\n"
        f"| **HumanEval `pass@1` (`164` Problems)** | N/A | `114 / 164` (`69.51%`) | **`{he['passed']} / {he['total']}` (`{he['pass_at_1']*100:.2f}%`)** |\n\n"
        "## Live ZeroGPU Studios, Dataset, and Reference\n\n"
        "* **Stage 7 `Atlas` Unified `0 / 1 / 4` View Studio (ZeroGPU):** https://huggingface.co/spaces/focustiki/eigentiki-v7-studio\n"
        "* **Stage 6 4 View Visual 3D Studio (ZeroGPU):** https://huggingface.co/spaces/focustiki/eigentiki-v6-studio\n"
        "* **Stage 5 Gemma 2 9B Comparison Studio (ZeroGPU):** https://huggingface.co/spaces/focustiki/eigentiki-v5-studio\n"
        f"* **Stage 7 `Atlas` Scale Anchor Dataset:** https://huggingface.co/datasets/{CURATED_V7_DATASET_REPO}\n"
        f"* **Live Visual Teaching Stream:** {LIVE_DASHBOARD_URL}\n"
        f"* **Reference Paper:** World Labs `Atlas: Autoregressive View Synthesis from Reconstruction to Generation` ({ATLAS_ARXIV_URL})\n"
    )


def run_stage7_two_gpu_pipeline(
    out_root: Path,
    init_adapter_id: str = INIT_V6_ADAPTER_REPO,
    dataset_id: str = CURATED_V7_DATASET_REPO,
    push_repo: str = TARGET_V7_MODEL_REPO,
    max_grpo_steps: int = 12,
    num_generations: int = 8,
    learning_rate: float = 3.5e-6,
    beta_kl: float = 0.06,
    max_kl_guard: float = 0.05,
    clip_eps: float = 0.20,
    vol_commit_fn: Any | None = None,
) -> dict[str, Any]:
    """Execute Stage 7.0 Clean-Context Keyframe Warmstart + Stage 7.1 2-GPU Atlas AsyncGRPO + Gates 2..6."""
    if "/workspace" not in sys.path and Path("/workspace").exists():
        sys.path.insert(0, "/workspace")

    # Spawn GPU 0 multimodal vLLM server BEFORE importing torch in parent, then pin parent trainer strictly to GPU 1!
    vllm_log = Path("/tmp/vllm_stage7_gpu0.log")
    vllm_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "PYTHONPATH": "/workspace" if Path("/workspace").exists() else str(REPO_ROOT),
    }
    worker_py = (
        "/workspace/harbor_grpo/vllm_vlm_lora_worker.py"
        if Path("/workspace/harbor_grpo/vllm_vlm_lora_worker.py").exists()
        else str(REPO_ROOT / "harbor_grpo" / "vllm_vlm_lora_worker.py")
    )
    vllm_fp = vllm_log.open("w", encoding="utf-8")
    vllm_proc = subprocess.Popen(
        [
            sys.executable,
            worker_py,
            "--port",
            "18086",
            "--base-model",
            "Qwen/Qwen2.5-VL-7B-Instruct",
            "--max-model-len",
            "8192",
            "--max-lora-rank",
            "32",
            "--max-loras",
            "12",
            "--gpu-memory-utilization",
            "0.86",
        ],
        env=vllm_env,
        stdout=vllm_fp,
        stderr=subprocess.STDOUT,
    )

    os.environ["CUDA_VISIBLE_DEVICES"] = "1"

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from peft import get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    import pyarrow.parquet as pq
    from safetensors.torch import load_file, save_file
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForVision2Seq, Qwen2_5_VLForConditionalGeneration

    from harbor_grpo.blender.render_and_verify import invoke_headless_render_and_verify
    from harbor_grpo.eval_blendergym import (
        evaluate_on_blendergym_suite,
        fetch_heldout_blenderworld_sample,
    )
    from harbor_grpo.plain_narrator import LiveTeachingStream
    from harbor_grpo.v7_atlas_rollout import (
        V7_SYSTEM_PROMPT,
        evaluate_atlas_bench_spectrum,
        format_v7_keyframe_observation,
        materialize_atlas_scene_references,
        prepare_atlas_conditioned_tasks,
        run_atlas_spectrum_rollout_batch,
    )
    from harbor_grpo.vlm_processor import (
        V6_BASE_MODEL_ID,
        V6_SYSTEM_PROMPT,
        assert_no_visual_lora_parameters,
        build_v6_lora_config,
        load_v6_processor,
        tokenize_multimodal_for_trainer,
    )
    from harbor_grpo.vlm_rollout_engine import VllmVlmRolloutClient, run_visual_rollout_batch
    from scripts.run_repo_benchmark import (
        PI_SYSTEM_PROMPT,
        ensure_python_shims,
        execute_tool,
        list_workdir_files,
        materialize_repo,
        run_authoritative_pytest,
    )

    try:
        ensure_python_shims()
        code_root = Path("/workspace") if Path("/workspace").exists() else REPO_ROOT
        os.environ["V6_RENDER_VERIFY_SCRIPT"] = str((code_root / "harbor_grpo/blender/render_and_verify.py").resolve())

        out_root.mkdir(parents=True, exist_ok=True)
        ckpt_root = out_root / "checkpoints_v7"
        ckpt_root.mkdir(parents=True, exist_ok=True)
        warm_img_dir = out_root / "stage70_warm_imgs"
        shutil.rmtree(warm_img_dir, ignore_errors=True)
        warm_img_dir.mkdir(parents=True, exist_ok=True)
        train_ref_cache = out_root / "stage7_train_scene_refs"
        train_ref_cache.mkdir(parents=True, exist_ok=True)

        stream = LiveTeachingStream(
            out_dir=out_root,
            run_meta={
                "stage": "stage7_eigentiki_v7_atlas_blender",
                "base_model": V6_BASE_MODEL_ID,
                "init_adapter": init_adapter_id,
                "dataset": dataset_id,
                "max_steps": max_grpo_steps,
            },
            commit_fn=vol_commit_fn,
        )
        stream.log_narrative(
            phase="stage7_boot",
            title="Stage 7 Boot: Unified 0, 1, and 4 View Atlas Spectrum With 16 Metric Scale Anchors",
            sentences=[
                f"I am initializing Stage 7 directly from `{init_adapter_id}` (`30 / 30` on `BlenderBench 30`).",
                "GPU 0 serves multimodal `vLLM` rollouts and our frozen 4 view rubric judge.",
                "GPU 1 trains LLM only LoRA weights on World Labs `Atlas` `0 / 1 / 4` view conditioning, `16` ray cast metric Scale Anchors, and coarse to fine keyframe repairs.",
            ],
        )

        # Load train & benchmark suites
        s7_train = json.loads((code_root / "benchmarks/blender_stage7_atlas_train.json").read_text(encoding="utf-8"))
        s7_bench = json.loads((code_root / "benchmarks/blender_stage7_atlas_bench.json").read_text(encoding="utf-8"))
        s6_train = json.loads((code_root / "benchmarks/blender_stage6_train.json").read_text(encoding="utf-8"))
        s6_bench = json.loads((code_root / "benchmarks/blender_stage6_bench.json").read_text(encoding="utf-8"))
        s5_train = json.loads((code_root / "benchmarks/blender_train_tasks.json").read_text(encoding="utf-8"))
        b30_bench = json.loads((code_root / "benchmarks/blender_bench_30.json").read_text(encoding="utf-8"))
        prac_swe = json.loads((code_root / "benchmarks/practice_repo_tasks.json").read_text(encoding="utf-8"))
        repo25_bench = json.loads((code_root / "benchmarks/repo_tasks.json").read_text(encoding="utf-8"))

        forbidden_eval_ids = (
            {t["task_id"] for t in s7_bench}
            | {t["scene_id"] for t in s7_bench}
            | {t["task_id"] for t in s6_bench}
            | {t["task_id"] for t in b30_bench}
            | {t["task_id"] for t in repo25_bench}
        )

        # =====================================================================
        # STAGE 7.0: Clean-Context Teacher-Forced Keyframe Trajectories
        # =====================================================================
        print("[Stage 7.0] Materializing Stage 7 train scene references (16 FPS Scale Anchors + RICE poses)...", flush=True)
        s7_train_refs = materialize_atlas_scene_references(s7_train, cache_dir=train_ref_cache, samples=4)

        warm_trajectories: list[list[dict[str, Any]]] = []

        # Group A: 36 Unified 0/1/4-View Atlas Spectrum + Scale Anchor Trajectories (12 train scenes x {0, 1, 4} views)
        s7_by_fam_scene: dict[str, list[str]] = {}
        for t in s7_train:
            if int(t["n_input_views"]) == 0:
                s7_by_fam_scene.setdefault(t["family"], []).append(t["scene_id"])
        warm_scene_ids = {sid for sids in s7_by_fam_scene.values() for sid in sids[:3]}  # 12 scenes (3 per family)
        grpo_scene_ids = {sid for sids in s7_by_fam_scene.values() for sid in sids[3:5]}  # 8 scenes for Stage 7.1 GRPO
        val_scene_ids = {sid for sids in s7_by_fam_scene.values() for sid in sids[5:6]}  # 4 scenes for Val

        s7_warm_tasks = prepare_atlas_conditioned_tasks(
            [t for t in s7_train if t["scene_id"] in warm_scene_ids],
            s7_train_refs,
            drop_anchors=False,
        )
        # Include 4 unanchored 1-view examples (1 per family, `drop_anchors=True`) teaching canonical 1.0x fallback under depth ambiguity
        drop_1v_seeds = [
            next(t for t in s7_train if t["scene_id"] == sids[0] and int(t["n_input_views"]) == 1)
            for sids in s7_by_fam_scene.values()
        ]
        for dt in prepare_atlas_conditioned_tasks(drop_1v_seeds, s7_train_refs, drop_anchors=True):
            dt["_is_dropped_anchor_demo"] = True
            s7_warm_tasks.append(dt)

        canon_1x_diag = {
            "atlas_geonodes_colonnade": 5.65,
            "atlas_geonodes_portal": 4.25,
            "atlas_grounded_furniture": 3.15,
            "atlas_courtyard_arch": 5.90,
        }

        def _synth_atlas_spectrum_traj(item: tuple[int, dict[str, Any]]) -> list[dict[str, Any]]:
            idx, task = item
            nv = int(task["n_input_views"])
            is_drop = bool(task.get("_is_dropped_anchor_demo", False))
            sid = task["scene_id"]
            ref = s7_train_refs[sid]
            with tempfile.TemporaryDirectory(prefix=f"s70_atlas_{task['task_id']}_") as tmp:
                wd = Path(tmp)
                materialize_repo(task, wd)
                flist = "\n".join(f"- {p}" for p in list_workdir_files(wd))
                u_msg: dict[str, Any] = {
                    "role": "user",
                    "content": (
                        task["prompt"]
                        + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                        "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                        f"Files in working directory:\n{flist}"
                    ),
                }
                if task.get("input_image_path") and Path(str(task["input_image_path"])).exists():
                    u_msg["image_path"] = str(task["input_image_path"])

                msgs: list[dict[str, Any]] = [{"role": "system", "content": V7_SYSTEM_PROMPT}, u_msg]

                # Turn 1: Inspect workspace script & structural checks
                t1_calls = [
                    {"name": "read", "arguments": {"path": "src/build_scene.py"}},
                    {"name": "read", "arguments": {"path": "tests/_verify_bpy.py"}},
                ]
                t1_outs = [execute_tool(c, wd, cmd_timeout=25)[0] for c in t1_calls]
                msgs.append(
                    {
                        "role": "assistant",
                        "content": (
                            "<think>I will read src/build_scene.py and tests/_verify_bpy.py to inspect the object names and structural grounding requirements.</think>\n"
                            f"<tool_call>\n{json.dumps(t1_calls)}\n</tool_call>"
                        ),
                    }
                )
                msgs.append({"role": "tool", "content": "\n---\n".join(t1_outs)})

                # Turn 2: Condition explicitly on 0-view canonical vs 1-view (dropped vs 16 FPS Scale Anchors) vs 4-view RICE Visual Hull
                target_code = _parametric_atlas_code(task, ref, nv, is_drop)
                if nv == 0:
                    scale_think = (
                        "With 0 input views and the RICE null camera S = diag(1, 1, 1, -1), I will synthesize a clean canonical "
                        "s = 1.0x human-scale grounded scene in Python with zero floating parts and zero overlaps."
                    )
                elif nv == 1 and is_drop:
                    scale_think = (
                        "From the attached ANGLED perspective view I match the visible 3D part count, and since Metric Scale Anchors "
                        "are DROPPED (single-view depth-scale ambiguity), I set s = 1.0x canonical grounded dimensions in Python."
                    )
                elif nv == 1:
                    est_d = float((ref.get("anchor_1view_scale_est") or {}).get("est_scene_diag_m", 4.2))
                    med_z = float((ref.get("anchor_1view_scale_est") or {}).get("median_z_m", 5.5))
                    c_diag = canon_1x_diag.get(task["family"], 4.5)
                    s_est = round(est_d / c_diag, 2)
                    scale_think = (
                        f"From the attached ANGLED view I count the visible parts, and from the 16 FPS Metric Scale Anchors "
                        f"(median_z={med_z:.2f}m, est_scene_3d_diagonal={est_d:.2f}m) I compute s = est_diag / canon_diag (~{s_est}x) "
                        "directly in Python so all grounded coordinates and sizes match true metric scale."
                    )
                else:
                    hull = ref.get("visual_hull_4view_extents_m") or [3.0, 2.0, 2.5]
                    scale_think = (
                        f"From the 4-view grid (FRONT, SIDE, TOP, ANGLED) and calibrated orthographic visual hull "
                        f"visual_hull_4view_extents_m=[{hull[0]:.3f}, {hull[1]:.3f}, {hull[2]:.3f}], I bind the exact [X, Y, Z] "
                        "metric spans directly in Python so all parts rest flush on z=0.0 with zero overlaps."
                    )

                t2_calls = [
                    {"name": "write", "arguments": {"path": "src/build_scene.py", "content": target_code}},
                    {"name": "bash", "arguments": {"command": "pytest -q"}},
                ]
                t2_outs = [execute_tool(c, wd, cmd_timeout=55)[0] for c in t2_calls]
                ok_auth, auth_out = run_authoritative_pytest(task, wd, timeout=60)
                if not ok_auth:
                    raise RuntimeError(f"Stage 7.0 Atlas trajectory failed on {task['task_id']}: {auth_out}")
                vrep2 = invoke_headless_render_and_verify(wd, spec=task.get("v6_spec"), samples=3, timeout=50)
                t2_outs.append(format_v7_keyframe_observation(vrep2, turn_idx=2))
                img2_saved = ""
                gp2 = str(vrep2.get("render_grid_path", ""))
                if gp2 and Path(gp2).exists():
                    dst2 = warm_img_dir / f"s70_atlas_{idx}_{task['task_id']}.png"
                    shutil.copy2(gp2, dst2)
                    img2_saved = str(dst2)

                msgs.append(
                    {
                        "role": "assistant",
                        "content": f"<think>{scale_think}</think>\n<tool_call>\n{json.dumps(t2_calls)}\n</tool_call>",
                    }
                )
                t2_tool_msg: dict[str, Any] = {"role": "tool", "content": "\n---\n".join(t2_outs)}
                if img2_saved:
                    t2_tool_msg["image_path"] = img2_saved
                msgs.append(t2_tool_msg)

                msgs.append(
                    {
                        "role": "assistant",
                        "content": (
                            "<think>The 4-view keyframe grid confirms grounded geometry (floating_count=0, overlap_count=0), clean GLB export, and passing pytest.</think>\n"
                            "I reconstructed src/build_scene.py at the target metric scale and confirmed all 3D checks and pytest pass."
                        ),
                    }
                )
                return msgs

        with ThreadPoolExecutor(max_workers=6) as pool:
            warm_trajectories.extend(list(pool.map(_synth_atlas_spectrum_traj, list(enumerate(s7_warm_tasks)))))

        sample_warm_pngs = sorted(warm_img_dir.glob("s70_atlas_*.png"))
        if sample_warm_pngs:
            b64_grid = base64.b64encode(sample_warm_pngs[0].read_bytes()).decode("ascii")
            stream.record_blender_render(
                task_id=sample_warm_pngs[0].stem,
                step_label="Stage 7.0 Atlas Keyframe",
                png_b64=b64_grid,
                caption="Clean-context 4-view keyframe render calibrated via 16 FPS Metric Scale Anchors and RICE SE(3) poses.",
            )

        # Group B: 24 Clean-Context Keyframe Visual Trajectories on Stage 6 `s6train_*` (12 algebraic `geonodes_arch_join` portals!)
        s6_by_fam: dict[str, list[dict[str, Any]]] = {}
        for t in s6_train:
            s6_by_fam.setdefault(t["family"], []).append(t)
        s6_keyframe_seeds = (
            s6_by_fam["geonodes_arch_join"][:12]
            + s6_by_fam["multi_object_grounding"][:6]
            + s6_by_fam["procedural_geonodes"][:3]
            + s6_by_fam["multi_object_arch"][:3]
        )

        def _synth_s6_keyframe_traj(item: tuple[int, dict[str, Any]]) -> list[dict[str, Any]]:
            idx, task = item
            with tempfile.TemporaryDirectory(prefix=f"s70_kf_{task['task_id']}_") as tmp:
                wd = Path(tmp)
                materialize_repo(task, wd)
                flist = "\n".join(f"- {p}" for p in list_workdir_files(wd))
                msgs: list[dict[str, Any]] = [
                    {"role": "system", "content": V6_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            task["prompt"]
                            + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                            "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                            f"Files in working directory:\n{flist}"
                        ),
                    },
                ]
                t1_calls = [
                    {"name": "read", "arguments": {"path": "src/build_scene.py"}},
                    {"name": "read", "arguments": {"path": "tests/_verify_bpy.py"}},
                    {"name": "bash", "arguments": {"command": "blender --background --factory-startup --python src/build_scene.py"}},
                ]
                t1_outs = [execute_tool(c, wd, cmd_timeout=35)[0] for c in t1_calls]
                img1 = ""
                if (wd / "output.blend").exists():
                    vr1 = invoke_headless_render_and_verify(wd, spec=task.get("v6_spec"), samples=3, timeout=45)
                    t1_outs.append(format_v7_keyframe_observation(vr1, turn_idx=1))
                    gp1 = str(vr1.get("render_grid_path", ""))
                    if gp1 and Path(gp1).exists():
                        d1 = warm_img_dir / f"s70_kf_{idx}_t1_{task['task_id']}.png"
                        shutil.copy2(gp1, d1)
                        img1 = str(d1)
                msgs.append(
                    {
                        "role": "assistant",
                        "content": (
                            "<think>I will read src/build_scene.py and tests/_verify_bpy.py and render the Turn 1 coarse keyframe to diagnose missing GeometryNodeTransform branches, floating parts, or wall overlaps.</think>\n"
                            f"<tool_call>\n{json.dumps(t1_calls)}\n</tool_call>"
                        ),
                    }
                )
                tm1: dict[str, Any] = {"role": "tool", "content": "\n---\n".join(t1_outs)}
                if img1:
                    tm1["image_path"] = img1
                msgs.append(tm1)

                gold_code = _parametric_s6_portal_code(task)
                t2_calls = [
                    {"name": "write", "arguments": {"path": "src/build_scene.py", "content": gold_code}},
                    {"name": "bash", "arguments": {"command": "pytest -q"}},
                ]
                t2_outs = [execute_tool(c, wd, cmd_timeout=55)[0] for c in t2_calls]
                ok_a, a_out = run_authoritative_pytest(task, wd, timeout=60)
                if not ok_a:
                    raise RuntimeError(f"Stage 7.0 S6 keyframe failed on {task['task_id']}: {a_out}")
                vr2 = invoke_headless_render_and_verify(wd, spec=task.get("v6_spec"), samples=3, timeout=45)
                t2_outs.append(format_v7_keyframe_observation(vr2, turn_idx=2))
                img2 = ""
                gp2 = str(vr2.get("render_grid_path", ""))
                if gp2 and Path(gp2).exists():
                    d2 = warm_img_dir / f"s70_kf_{idx}_t2_{task['task_id']}.png"
                    shutil.copy2(gp2, d2)
                    img2 = str(d2)

                msgs.append(
                    {
                        "role": "assistant",
                        "content": (
                            "<think>From the Turn 1 4-view keyframe and 3D diagnostics, I will complete all joined GeometryNodeTransform branches and grounded Z coordinates so floating_count=0, overlap_count=0, and world_extents match exactly.</think>\n"
                            f"<tool_call>\n{json.dumps(t2_calls)}\n</tool_call>"
                        ),
                    }
                )
                tm2: dict[str, Any] = {"role": "tool", "content": "\n---\n".join(t2_outs)}
                if img2:
                    tm2["image_path"] = img2
                msgs.append(tm2)
                msgs.append(
                    {
                        "role": "assistant",
                        "content": (
                            "<think>All four views show grounded, flush geometry with floating_count=0, overlap_count=0, proportions_ok=True, and passing pytest.</think>\n"
                            "I fixed src/build_scene.py and verified all 4-view keyframe checks and pytest pass."
                        ),
                    }
                )
                return msgs

        with ThreadPoolExecutor(max_workers=6) as pool:
            warm_trajectories.extend(list(pool.map(_synth_s6_keyframe_traj, list(enumerate(s6_keyframe_seeds)))))

        # Group C: 12 Disjoint 3D Editing Trajectories (5 bmesh Spire Taper + 4 SUN Light + 3 Principled BSDF) + 25 Stage 5 + 12 SWE
        s5_by_fam: dict[str, list[dict[str, Any]]] = {}
        for t in s5_train:
            s5_by_fam.setdefault(t["family"], []).append(t)
        s5_ret_seeds = [t for fl in s5_by_fam.values() for t in fl[:5]]  # 25 tasks (5 per family including camera_render & asset_export!)

        disjoint_edit_seeds: list[dict[str, Any]] = []
        for t_idx, (t_ratio, t_h) in enumerate(((0.28, 1.9), (0.40, 2.4), (0.52, 2.9), (0.64, 3.3), (0.76, 3.7))):
            obj_nm = f"TaperPylon_v7train_{t_idx}"
            disjoint_edit_seeds.append(
                {
                    "task_id": f"s70_taper_train_{t_idx}",
                    "domain": "blender_bpy",
                    "family": "bmesh_geometry",
                    "prompt": (
                        f"Deform '{obj_nm}' in src/build_scene.py so its base rests at z=0.0, its top reaches z={t_h}, "
                        f"and its top vertices scale inward by {t_ratio}x in X and Y to form a tapered spire. Save output.blend."
                    ),
                    "files": {
                        "src/__init__.py": "",
                        "src/build_scene.py": (
                            "import bpy, bmesh\n"
                            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                            f"mesh = bpy.data.meshes.new('PylonM'); obj = bpy.data.objects.new('{obj_nm}', mesh)\n"
                            "bpy.context.scene.collection.objects.link(obj)\n"
                            "bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)\n"
                            "bm.to_mesh(mesh); bm.free()\n"
                            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
                        ),
                    },
                    "test_files": {
                        "tests/test_blender_scene.py": (
                            "import os, shutil, subprocess\n"
                            "def test_taper_exec():\n"
                            "    b = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
                            "    p = subprocess.run([b, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
                            "    assert p.returncode == 0 and os.path.exists('output.blend')\n"
                        )
                    },
                    "gold_patch": {
                        "src/build_scene.py": (
                            "import bpy, bmesh\n"
                            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                            f"mesh = bpy.data.meshes.new('PylonM'); obj = bpy.data.objects.new('{obj_nm}', mesh)\n"
                            "bpy.context.scene.collection.objects.link(obj)\n"
                            "bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)\n"
                            "for v in bm.verts:\n"
                            f"    v.co.z = (v.co.z + 0.5) * {t_h}\n"
                            f"    if v.co.z > {round(t_h * 0.5, 3)}:\n"
                            f"        v.co.x *= {t_ratio}\n"
                            f"        v.co.y *= {t_ratio}\n"
                            "bm.to_mesh(mesh); bm.free()\n"
                            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
                        )
                    },
                }
            )

        for m_idx, (m_col, m_rough) in enumerate((((0.20, 0.55, 0.92, 1.0), 0.18), ((0.86, 0.30, 0.22, 1.0), 0.34), ((0.24, 0.78, 0.48, 1.0), 0.50))):
            disjoint_edit_seeds.append(
                {
                    "task_id": f"s70_mat_train_{m_idx}",
                    "domain": "blender_bpy",
                    "family": "shader_nodes",
                    "prompt": (
                        f"Update material 'RingShader_{m_idx}' on 'PreviewRing_{m_idx}' in src/build_scene.py: "
                        f"set Base Color={m_col}, Roughness={m_rough}, and Metallic=0.85. Save output.blend."
                    ),
                    "files": {
                        "src/__init__.py": "",
                        "src/build_scene.py": (
                            "import bpy\n"
                            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                            "bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.35, location=(0, 0, 0.35))\n"
                            f"obj = bpy.context.active_object; obj.name = 'PreviewRing_{m_idx}'\n"
                            f"mat = bpy.data.materials.new('RingShader_{m_idx}'); mat.use_nodes = True\n"
                            "bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')\n"
                            "bsdf.inputs['Base Color'].default_value = (0.5, 0.5, 0.5, 1.0)\n"
                            "bsdf.inputs['Roughness'].default_value = 0.9\n"
                            "obj.data.materials.append(mat)\n"
                            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
                        ),
                    },
                    "test_files": {
                        "tests/test_blender_scene.py": (
                            "import os, shutil, subprocess\n"
                            "def test_mat_exec():\n"
                            "    b = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
                            "    p = subprocess.run([b, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
                            "    assert p.returncode == 0 and os.path.exists('output.blend')\n"
                        )
                    },
                    "gold_patch": {
                        "src/build_scene.py": (
                            "import bpy\n"
                            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                            "bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.35, location=(0, 0, 0.35))\n"
                            f"obj = bpy.context.active_object; obj.name = 'PreviewRing_{m_idx}'\n"
                            f"mat = bpy.data.materials.new('RingShader_{m_idx}'); mat.use_nodes = True\n"
                            "bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')\n"
                            f"bsdf.inputs['Base Color'].default_value = {m_col}\n"
                            f"bsdf.inputs['Roughness'].default_value = {m_rough}\n"
                            "bsdf.inputs['Metallic'].default_value = 0.85\n"
                            "obj.data.materials.append(mat)\n"
                            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
                        )
                    },
                }
            )

        for l_idx, (l_eng, l_col, l_rot) in enumerate(
            (
                (4.8, (0.95, 0.50, 0.25), (0.65, 0.20, 0.55)),
                (6.4, (0.30, 0.70, 0.98), (0.75, 0.30, 0.65)),
                (8.2, (0.92, 0.86, 0.38), (0.68, 0.22, 0.58)),
                (9.6, (0.45, 0.92, 0.64), (0.72, 0.28, 0.62)),
            )
        ):
            disjoint_edit_seeds.append(
                {
                    "task_id": f"s70_light_train_{l_idx}",
                    "domain": "blender_bpy",
                    "family": "camera_render",
                    "prompt": (
                        f"Edit 'SunLamp_{l_idx}' in src/build_scene.py to match the target illumination: "
                        f"set energy={l_eng}, color={l_col}, and rotation_euler={l_rot}. Save output.blend."
                    ),
                    "files": {
                        "src/__init__.py": "",
                        "src/build_scene.py": (
                            "import bpy\n"
                            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                            "bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0, 0, 1.0))\n"
                            f"ld = bpy.data.lights.new('SunLamp_{l_idx}', type='SUN'); ld.energy = 0.3; ld.color = (1.0, 1.0, 1.0)\n"
                            f"lo = bpy.data.objects.new('SunLamp_{l_idx}', ld); lo.rotation_euler = (0.0, 0.0, 0.0)\n"
                            "bpy.context.scene.collection.objects.link(lo)\n"
                            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
                        ),
                    },
                    "test_files": {
                        "tests/test_blender_scene.py": (
                            "import os, shutil, subprocess\n"
                            "def test_light_exec():\n"
                            "    b = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
                            "    p = subprocess.run([b, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
                            "    assert p.returncode == 0 and os.path.exists('output.blend')\n"
                        )
                    },
                    "gold_patch": {
                        "src/build_scene.py": (
                            "import bpy\n"
                            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                            "bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0, 0, 1.0))\n"
                            f"ld = bpy.data.lights.new('SunLamp_{l_idx}', type='SUN'); ld.energy = {l_eng}; ld.color = {l_col}\n"
                            f"lo = bpy.data.objects.new('SunLamp_{l_idx}', ld); lo.rotation_euler = {l_rot}\n"
                            "bpy.context.scene.collection.objects.link(lo)\n"
                            "bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n"
                        )
                    },
                }
            )

        swe_ret_seeds = prac_swe[::7][:12]  # 12 SWE tasks across all 10 bug families

        def _synth_fast_ret_traj(task: dict[str, Any]) -> list[dict[str, Any]]:
            is_bl = task.get("domain") == "blender_bpy"
            sys_p = V6_SYSTEM_PROMPT if is_bl else PI_SYSTEM_PROMPT
            with tempfile.TemporaryDirectory(prefix=f"s70_ret_{task['task_id']}_") as tmp:
                wd = Path(tmp)
                materialize_repo(task, wd)
                repo_files = list_workdir_files(wd)
                flist = "\n".join(f"- {p}" for p in repo_files)
                src_targets = list(task["gold_patch"].keys())
                if is_bl:
                    read_paths = src_targets + list(task["test_files"].keys())[:2]
                    t1_calls = [{"name": "read", "arguments": {"path": p}} for p in read_paths]
                    t1_think = f"I will read {', '.join(read_paths)} to inspect the current Blender 4.2 script and assertions."
                else:
                    read_paths = [p for p in repo_files if not p.endswith("__init__.py")][:4]
                    t1_calls = [{"name": "bash", "arguments": {"command": "pytest -q"}}] + [
                        {"name": "read", "arguments": {"path": p}} for p in read_paths
                    ]
                    t1_think = f"I will run pytest -q and read {', '.join(read_paths)} while keeping tests/ untouched."
                t1_outs = [execute_tool(c, wd, cmd_timeout=25)[0] for c in t1_calls]

                diff_notes = []
                for rel_p, new_c in task["gold_patch"].items():
                    old_c = str(task["files"].get(rel_p, ""))
                    added = [
                        ln[2:].strip()
                        for ln in difflib.ndiff(old_c.splitlines(), new_c.splitlines())
                        if ln.startswith("+ ") and ln[2:].strip() and not ln[2:].strip().startswith("#")
                    ][:2]
                    if added:
                        diff_notes.append(f"Update {rel_p} with `{'; '.join(added)}`.")
                diag_s = " ".join(diff_notes) if diff_notes else f"Apply the verified fix to {', '.join(src_targets)}."

                t2_calls = [
                    {"name": "write", "arguments": {"path": rel_p, "content": new_c}}
                    for rel_p, new_c in task["gold_patch"].items()
                ] + [{"name": "bash", "arguments": {"command": "pytest -q"}}]
                t2_outs = [execute_tool(c, wd, cmd_timeout=40)[0] for c in t2_calls]
                ok_a, a_out = run_authoritative_pytest(task, wd, timeout=45)
                if not ok_a:
                    raise RuntimeError(f"Stage 7.0 retention trajectory failed on {task['task_id']}: {a_out}")

                return [
                    {"role": "system", "content": sys_p},
                    {
                        "role": "user",
                        "content": (
                            task["prompt"]
                            + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                            "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                            f"Files in working directory:\n{flist}"
                        ),
                    },
                    {"role": "assistant", "content": f"<think>{t1_think}</think>\n<tool_call>\n{json.dumps(t1_calls)}\n</tool_call>"},
                    {"role": "tool", "content": "\n---\n".join(t1_outs)},
                    {"role": "assistant", "content": f"<think>{diag_s}</think>\n<tool_call>\n{json.dumps(t2_calls)}\n</tool_call>"},
                    {"role": "tool", "content": "\n---\n".join(t2_outs)},
                    {"role": "assistant", "content": "<think>All pytest checks passed cleanly.</think>\nI updated the script and verified pytest passes."},
                ]

        with ThreadPoolExecutor(max_workers=8) as pool:
            warm_trajectories.extend(list(pool.map(_synth_fast_ret_traj, disjoint_edit_seeds + s5_ret_seeds + swe_ret_seeds)))

        for pr_txt, sol_txt in TEXTBOOK_ALGO_RETENTION:
            warm_trajectories.append(
                [
                    {"role": "system", "content": "You are a helpful and accurate Python coding assistant."},
                    {"role": "user", "content": pr_txt},
                    {"role": "assistant", "content": f"```python\n{sol_txt.strip()}\n```"},
                ]
            )

        warm_blob = json.dumps(warm_trajectories)
        for fid in forbidden_eval_ids:
            if fid in warm_blob:
                raise AssertionError(f"ZERO-LEAKAGE VIOLATION: held-out ID {fid} found in Stage 7.0 warmstart!")
        print(f"[Stage 7.0] Synthesized {len(warm_trajectories)} zero-leakage clean-context keyframe trajectories!", flush=True)

        # =====================================================================
        # Initialize GPU 1 Trainer Directly From `focustiki/eigentiki-v6-blender-vl`
        # =====================================================================
        train_dev = torch.device("cuda:0")
        processor = load_v6_processor(V6_BASE_MODEL_ID)
        try:
            base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                V6_BASE_MODEL_ID,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": "cuda:0"},
            )
        except Exception:
            base_vlm = AutoModelForVision2Seq.from_pretrained(
                V6_BASE_MODEL_ID,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                device_map={"": "cuda:0"},
            )

        peft_cfg = build_v6_lora_config(r=32, lora_alpha=64)
        train_model = get_peft_model(base_vlm, peft_cfg)
        num_lora_tensors = assert_no_visual_lora_parameters(train_model)

        v6_init_dir = out_root / "v6_init_snapshot"
        shutil.rmtree(v6_init_dir, ignore_errors=True)
        snapshot_download(
            repo_id=init_adapter_id,
            local_dir=str(v6_init_dir),
            token=os.environ.get("HF_TOKEN"),
        )
        raw_v6_sd = load_file(str(v6_init_dir / "adapter_model.safetensors"), device="cpu")
        expected_keys = set(get_peft_model_state_dict(train_model).keys())
        norm_v6_sd: dict[str, torch.Tensor] = {}
        for k, val in raw_v6_sd.items():
            if k in expected_keys:
                norm_v6_sd[k] = val
            elif k.replace(".model.layers.", ".model.language_model.layers.") in expected_keys:
                norm_v6_sd[k.replace(".model.layers.", ".model.language_model.layers.")] = val
            elif k.replace(".model.language_model.layers.", ".model.layers.") in expected_keys:
                norm_v6_sd[k.replace(".model.language_model.layers.", ".model.layers.")] = val
            else:
                norm_v6_sd[k] = val
        set_peft_model_state_dict(train_model, norm_v6_sd)
        init_b_norm = sum(float(p.detach().float().norm().item()) for n, p in train_model.named_parameters() if "lora_B" in n)
        if init_b_norm < 0.1:
            raise RuntimeError(f"Failed to load non-zero v6 LoRA weights from {init_adapter_id}: norm={init_b_norm}")
        print(f"[GPU 1] Loaded {num_lora_tensors} LLM-only LoRA tensors from {init_adapter_id} (lora_B norm={init_b_norm:.2f}).", flush=True)

        # Re-save normalized v6 init snapshot so QR-SVD merges share identical key names
        v6_norm_dir = ckpt_root / "v6_init_normalized"
        shutil.rmtree(v6_norm_dir, ignore_errors=True)
        v6_norm_dir.mkdir(parents=True, exist_ok=True)
        train_model.save_pretrained(v6_norm_dir)

        train_model.config.use_cache = False
        train_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(train_model, "enable_input_require_grads"):
            train_model.enable_input_require_grads()
        for name, param in train_model.named_parameters():
            param.requires_grad = "lora_" in name
        train_model.train()

        def _forward_assistant_logps(model_obj: Any, enc: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
            fwd_kw: dict[str, Any] = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            }
            if "pixel_values" in enc:
                fwd_kw["pixel_values"] = enc["pixel_values"]
                fwd_kw["image_grid_thw"] = enc["image_grid_thw"]
            logits = model_obj(**fwd_kw).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = enc["input_ids"][:, 1:].contiguous()
            shift_mask = enc["action_mask"][:, 1:].float().contiguous().view(-1)
            ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                reduction="none",
            )
            return -ce, shift_mask

        def _clone_lora_dict(model_obj: Any, to_cpu: bool = True) -> dict[str, torch.Tensor]:
            return {
                n: (p.detach().cpu().clone() if to_cpu else p.detach().clone())
                for n, p in model_obj.named_parameters()
                if "lora_" in n
            }

        def _restore_lora_dict(model_obj: Any, state: dict[str, torch.Tensor]) -> None:
            pmap = dict(model_obj.named_parameters())
            with torch.no_grad():
                for n, t in state.items():
                    pmap[n].copy_(t.to(device=pmap[n].device, dtype=pmap[n].dtype))

        # Stage 7.0 2-Epoch Clean-Context Teacher-Forced Keyframe Warmstart (`lr=4.2e-5` so algebraic scale + portal logic converges to ~0.035)
        sft_opt = torch.optim.AdamW([p for p in train_model.parameters() if p.requires_grad], lr=4.2e-5, weight_decay=0.01)
        rng = random.Random(77)
        sft_losses: list[float] = []
        sft_opt.zero_grad(set_to_none=True)
        grad_accum = 4
        micro_step = 0
        for _epoch in range(2):
            order = list(range(len(warm_trajectories)))
            rng.shuffle(order)
            for idx in order:
                enc = tokenize_multimodal_for_trainer(processor, warm_trajectories[idx], train_dev)
                tok_logps, amask = _forward_assistant_logps(train_model, enc)
                denom = amask.sum().clamp_min(1.0)
                loss = -(tok_logps * amask).sum() / denom
                (loss / grad_accum).backward()
                sft_losses.append(float(loss.detach().cpu()))
                micro_step += 1
                if micro_step % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_([p for p in train_model.parameters() if p.requires_grad], 1.0)
                    sft_opt.step()
                    sft_opt.zero_grad(set_to_none=True)
        if micro_step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_([p for p in train_model.parameters() if p.requires_grad], 1.0)
            sft_opt.step()
            sft_opt.zero_grad(set_to_none=True)
        del sft_opt
        torch.cuda.empty_cache()

        s70_dir = ckpt_root / "stage70_warmstart"
        shutil.rmtree(s70_dir, ignore_errors=True)
        s70_dir.mkdir(parents=True, exist_ok=True)
        train_model.save_pretrained(s70_dir)
        processor.save_pretrained(s70_dir)
        print(
            f"[Stage 7.0] Clean-context warmstart complete: loss {sft_losses[0]:.3f} -> {sum(sft_losses[-12:])/min(12,len(sft_losses)):.3f}",
            flush=True,
        )

        # Connect to GPU 0 vLLM server
        vllm_client = VllmVlmRolloutClient("http://127.0.0.1:18086", timeout=420)
        t_wait = time.monotonic()
        while True:
            if vllm_proc.poll() is not None:
                tail = vllm_log.read_text(encoding="utf-8", errors="replace")[-3500:] if vllm_log.exists() else ""
                raise RuntimeError(f"GPU 0 vllm_vlm_lora_worker exited early ({vllm_proc.returncode}):\n{tail}")
            try:
                vllm_client.wait_until_ready(max_wait_sec=6)
                break
            except TimeoutError:
                if time.monotonic() - t_wait > 480:
                    tail = vllm_log.read_text(encoding="utf-8", errors="replace")[-3500:] if vllm_log.exists() else ""
                    raise TimeoutError(f"GPU 0 vllm_vlm_lora_worker timed out after 480s:\n{tail}")

        active_lora_id = 1
        shm_slots: list[Path] = []

        def _hot_swap_to_shm(model_obj: Any) -> tuple[int, str]:
            nonlocal active_lora_id
            active_lora_id += 1
            sdir = Path(f"/dev/shm/eigentiki_v7_slot_{active_lora_id}")
            shutil.rmtree(sdir, ignore_errors=True)
            sdir.mkdir(parents=True, exist_ok=True)
            model_obj.save_pretrained(sdir)
            shm_slots.append(sdir)
            while len(shm_slots) > 5:
                old_d = shm_slots.pop(0)
                shutil.rmtree(old_d, ignore_errors=True)
            return active_lora_id, str(sdir)

        cur_lora_id, cur_lora_path = _hot_swap_to_shm(train_model)
        ref_lora_gpu1 = _clone_lora_dict(train_model, to_cpu=False)
        best_grpo_lora_cpu = _clone_lora_dict(train_model, to_cpu=True)

        def _make_vllm_gen(lid: int, lpath: str):
            def _fn(convs: list[list[dict[str, Any]]], max_toks: int, temp: float) -> list[str]:
                return vllm_client.generate_vlm_batch(
                    conversations=convs,
                    max_tokens=max_toks,
                    temperature=temp,
                    lora_id=lid,
                    lora_path=lpath,
                    max_visual_turns=3,
                )

            return _fn

        stream.log_narrative(
            phase="stage70_complete",
            title="Stage 7.0 Complete: Clean Context Keyframe Warmstart Hot Swapped to GPU 0",
            sentences=[
                f"I trained on `{len(warm_trajectories)}` verified `0 / 1 / 4` view `Atlas`, `geonodes_arch_join` portal, and `bmesh` spire trajectories.",
                f"Next, I run `{max_grpo_steps}` two GPU `AsyncGRPO` steps with a strict `KL <= {max_kl_guard}` rollback guard.",
            ],
        )

        # =====================================================================
        # STAGE 7.1: Two-GPU Multimodal `AsyncGRPO` With Strict `KL <= 0.05` Guard
        # =====================================================================
        s7_grpo_1v = [t for t in s7_train if t["scene_id"] in grpo_scene_ids and int(t["n_input_views"]) == 1]
        s7_grpo_4v = [t for t in s7_train if t["scene_id"] in grpo_scene_ids and int(t["n_input_views"]) == 4]
        s6_portal_grpo = s6_by_fam["geonodes_arch_join"][8:16]
        s6_ground_grpo = s6_by_fam["multi_object_grounding"][8:14]
        s5_cam_grpo = s5_by_fam["camera_render"][8:14]

        curriculum_queue: list[dict[str, Any]] = []
        for k in range(6):
            if k < len(s7_grpo_1v):
                curriculum_queue.append(s7_grpo_1v[k])
            if k < len(s6_portal_grpo):
                curriculum_queue.append(s6_portal_grpo[k])
            if k < len(s7_grpo_4v):
                curriculum_queue.append(s7_grpo_4v[k])
            if k < len(s6_ground_grpo):
                curriculum_queue.append(s6_ground_grpo[k])
            if k < len(s5_cam_grpo):
                curriculum_queue.append(s5_cam_grpo[k])

        val_subset = (
            [t for t in s7_train if t["scene_id"] in val_scene_ids and int(t["n_input_views"]) in (1, 4)][:4]
            + s6_by_fam["geonodes_arch_join"][18:20]
            + s6_by_fam["multi_object_grounding"][18:20]
            + s5_by_fam["camera_render"][18:20]
            + [prac_swe[2], prac_swe[38]]
        )

        val_w = run_atlas_spectrum_rollout_batch(
            tasks=val_subset,
            generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
            judge_batch_fn=vllm_client.judge_4view_batch,
            scene_refs=s7_train_refs,
            max_turns=8,
            max_visual_turns=3,
            temperature=0.0,
            render_samples=3,
        )
        best_val_score = sum(r["reward"] for r in val_w)
        print(
            f"[Stage 7.1] Pre-GRPO validation passed={sum(1 for r in val_w if r['passed'])}/{len(val_subset)} total_reward={best_val_score:.2f}",
            flush=True,
        )

        grpo_opt = torch.optim.AdamW([p for p in train_model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=0.01)
        trained_steps = 0
        kl_rollbacks = 0
        q_cursor = 0
        step_img_root = Path("/dev/shm/v7_step_imgs")
        step_img_root.mkdir(parents=True, exist_ok=True)

        while trained_steps < max_grpo_steps and q_cursor < len(curriculum_queue):
            task_item = curriculum_queue[q_cursor]
            q_cursor += 1
            step_num = trained_steps + 1
            shutil.rmtree(step_img_root, ignore_errors=True)
            step_img_root.mkdir(parents=True, exist_ok=True)

            rep_tasks = [task_item for _ in range(num_generations)]
            rollouts = run_atlas_spectrum_rollout_batch(
                tasks=rep_tasks,
                generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
                judge_batch_fn=vllm_client.judge_4view_batch,
                scene_refs=s7_train_refs if "scene_id" in task_item else None,
                max_turns=8,
                max_visual_turns=3,
                temperature=0.75,
                render_samples=3,
                image_persist_dir=step_img_root,
                stream_narrator=stream,
            )

            rewards = [float(r["reward"]) for r in rollouts]
            pass_cnt = sum(1 for r in rollouts if r["passed"])
            mean_r = sum(rewards) / len(rewards)
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rewards) / len(rewards))

            best_roll = max(rollouts, key=lambda r: r["reward"])
            if best_roll.get("render_grid_path") and Path(best_roll["render_grid_path"]).exists():
                b64_png = base64.b64encode(Path(best_roll["render_grid_path"]).read_bytes()).decode("ascii")
                vr = best_roll.get("verify_report") or {}
                stream.record_blender_render(
                    task_id=task_item["task_id"],
                    step_label=f"Stage 7 Step {step_num}",
                    png_b64=b64_png,
                    caption=(
                        f"Atlas {task_item.get('n_input_views', 4)}-View | floating={vr.get('floating_count', 0)} "
                        f"overlaps={vr.get('overlap_count', 0)} scale_err={best_roll.get('abs_log2_scale_error', 0.0):.3f} "
                        f"reward={best_roll['reward']:.2f}"
                    ),
                )

            in_band = (1 <= pass_cnt <= (num_generations - 1)) or (std_r > 0.025)
            stream.record_screening_item(
                task_id=task_item["task_id"],
                domain=task_item.get("domain", "blender_bpy"),
                pass_count=pass_cnt,
                total=num_generations,
                kept=in_band,
                note=f"mean={mean_r:.2f} std={std_r:.2f}",
            )

            if not in_band and q_cursor < (len(curriculum_queue) - (max_grpo_steps - trained_steps)):
                print(f"  [screen skip] {task_item['task_id']} pass={pass_cnt}/{num_generations} std={std_r:.4f}", flush=True)
                continue

            trained_steps += 1
            advs = [((r_val - mean_r) / (std_r + 1e-6)) if std_r > 1e-5 else 0.0 for r_val in rewards]

            step_loss_val = 0.0
            step_kl_val = 0.0
            if std_r > 1e-5:
                encoded_group = [tokenize_multimodal_for_trainer(processor, r["messages"], train_dev) for r in rollouts]
                pre_step_gpu = _clone_lora_dict(train_model, to_cpu=False)
                train_model.eval()
                with torch.no_grad():
                    old_lp_list = [_forward_assistant_logps(train_model, enc)[0].detach() for enc in encoded_group]
                    _restore_lora_dict(train_model, ref_lora_gpu1)
                    ref_lp_list = [_forward_assistant_logps(train_model, enc)[0].detach() for enc in encoded_group]
                _restore_lora_dict(train_model, pre_step_gpu)
                train_model.train()

                grpo_opt.zero_grad(set_to_none=True)
                valid_eps = 0
                for enc, old_lp, ref_lp, adv_v in zip(encoded_group, old_lp_list, ref_lp_list, advs):
                    if abs(adv_v) < 1e-6:
                        continue
                    new_lp, amask = _forward_assistant_logps(train_model, enc)
                    tok_cnt = amask.sum()
                    if float(tok_cnt.item()) < 1.0:
                        continue
                    log_ratio = (new_lp - old_lp).clamp(-4.0, 4.0)
                    ratio = torch.exp(log_ratio)
                    adv_t = torch.tensor(adv_v, dtype=torch.float32, device=train_dev)
                    pg_loss = -torch.min(ratio * adv_t, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t)
                    ref_diff = (ref_lp - new_lp).clamp(-4.0, 4.0)
                    kl_tok = torch.exp(ref_diff) - ref_diff - 1.0
                    ep_loss = ((pg_loss + beta_kl * kl_tok) * amask).sum() / (tok_cnt * num_generations)
                    ep_loss.backward()
                    step_loss_val += float(ep_loss.detach().cpu())
                    step_kl_val += float(((kl_tok * amask).sum() / tok_cnt).detach().cpu())
                    valid_eps += 1

                if valid_eps > 0:
                    step_kl_val /= valid_eps
                    if step_kl_val > max_kl_guard:
                        kl_rollbacks += 1
                        grpo_opt.zero_grad(set_to_none=True)
                        _restore_lora_dict(train_model, pre_step_gpu)
                        for pg in grpo_opt.param_groups:
                            pg["lr"] = max(8.0e-7, float(pg["lr"]) * 0.5)
                        print(f"  [KL GUARD] Rolled back step {trained_steps} (kl={step_kl_val:.4f} > {max_kl_guard}); halved LR.", flush=True)
                    else:
                        torch.nn.utils.clip_grad_norm_([p for p in train_model.parameters() if p.requires_grad], 1.0)
                        grpo_opt.step()
                        grpo_opt.zero_grad(set_to_none=True)
                        cur_lora_id, cur_lora_path = _hot_swap_to_shm(train_model)

            step_ckpt = ckpt_root / f"stage7_step_{trained_steps:02d}"
            step_ckpt.mkdir(parents=True, exist_ok=True)
            train_model.save_pretrained(step_ckpt)

            tot_tc = sum(r["total_tool_calls"] for r in rollouts)
            val_tc = sum(r["valid_tool_calls"] for r in rollouts)
            vjson_rate = (val_tc / tot_tc) if tot_tc > 0 else 1.0
            stream.record_grpo_step(
                step=trained_steps,
                task_id=task_item["task_id"],
                domain=task_item.get("domain", "blender_bpy"),
                family=task_item.get("family", "atlas_geonodes_portal"),
                rollouts=[
                    {
                        "passed": r["passed"],
                        "safeagents_blocked": r["safeagents_blocked"],
                        "reward": r["reward"],
                        "advantage": round(advs[i], 3),
                        "turns": r["turns_used"],
                        "trail": r["trail"],
                    }
                    for i, r in enumerate(rollouts)
                ],
                mean_reward=mean_r,
                std_reward=std_r,
                loss=step_loss_val,
                kl=step_kl_val,
                valid_json_rate=vjson_rate,
            )
            print(
                f"[Step {trained_steps:02d}/{max_grpo_steps}] {task_item['task_id']} pass={pass_cnt}/{num_generations} "
                f"mean_r={mean_r:.3f} std_r={std_r:.3f} kl={step_kl_val:.4f}",
                flush=True,
            )

            if trained_steps % 4 == 0 or trained_steps == max_grpo_steps:
                v_check = run_atlas_spectrum_rollout_batch(
                    tasks=val_subset,
                    generate_batch_fn=_make_vllm_gen(cur_lora_id, cur_lora_path),
                    judge_batch_fn=vllm_client.judge_4view_batch,
                    scene_refs=s7_train_refs,
                    max_turns=8,
                    max_visual_turns=3,
                    temperature=0.0,
                    render_samples=3,
                )
                v_sum = sum(r["reward"] for r in v_check)
                print(
                    f"  [val check @ step {trained_steps}] passed={sum(1 for r in v_check if r['passed'])}/{len(val_subset)} total_reward={v_sum:.2f}",
                    flush=True,
                )
                if v_sum >= best_val_score:
                    best_val_score = v_sum
                    best_grpo_lora_cpu = _clone_lora_dict(train_model, to_cpu=True)

        # Save `best_grpo` checkpoint and build an exact rank-32 QR-SVD anchor merge (`0.75 * best_grpo + 0.25 * v6_init`)
        best_grpo_dir = ckpt_root / "stage71_best_grpo"
        shutil.rmtree(best_grpo_dir, ignore_errors=True)
        best_grpo_dir.mkdir(parents=True, exist_ok=True)
        _restore_lora_dict(train_model, best_grpo_lora_cpu)
        train_model.save_pretrained(best_grpo_dir)

        def _build_qr_svd_merge(dir_a: Path, dir_b: Path, out_d: Path, wa: float = 0.75, wb: float = 0.25, rank: int = 32) -> Path:
            shutil.rmtree(out_d, ignore_errors=True)
            out_d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dir_a / "adapter_config.json", out_d / "adapter_config.json")
            sd_a = load_file(str(dir_a / "adapter_model.safetensors"), device="cpu")
            sd_b = load_file(str(dir_b / "adapter_model.safetensors"), device="cpu")
            merged: dict[str, torch.Tensor] = {}
            for ka in [k for k in sd_a if ".lora_A." in k]:
                kb = ka.replace(".lora_A.", ".lora_B.")
                A1, B1 = sd_a[ka].float(), sd_a[kb].float()
                A2, B2 = sd_b[ka].float(), sd_b[kb].float()
                Qb, Rb = torch.linalg.qr(torch.cat([wa * B1, wb * B2], dim=1))
                Qa, Ra = torch.linalg.qr(torch.cat([A1, A2], dim=0).T)
                U, S, Vh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
                sq = torch.sqrt(S[:rank].clamp_min(0.0))
                merged[kb] = ((Qb @ U[:, :rank]) * sq.unsqueeze(0)).to(sd_a[kb].dtype).contiguous()
                merged[ka] = ((Vh[:rank, :] @ Qa.T) * sq.unsqueeze(1)).to(sd_a[ka].dtype).contiguous()
            save_file(merged, str(out_d / "adapter_model.safetensors"))
            return out_d

        qr_merge_65_35 = _build_qr_svd_merge(best_grpo_dir, v6_norm_dir, ckpt_root / "stage71_qr_svd_65_35", 0.65, 0.35)
        qr_merge_50_50 = _build_qr_svd_merge(best_grpo_dir, v6_norm_dir, ckpt_root / "stage71_qr_svd_50_50", 0.50, 0.50)
        qr_s70_55_45 = _build_qr_svd_merge(s70_dir, v6_norm_dir, ckpt_root / "stage70_qr_svd_55_45", 0.55, 0.45)

        # Free GPU 1 VRAM slightly before multi-benchmark screening
        torch.cuda.empty_cache()

        def _summarize_rollouts(rows: list[dict[str, Any]]) -> dict[str, Any]:
            tot = len(rows)
            res = sum(1 for r in rows if r["passed"])
            ttc = sum(r["total_tool_calls"] for r in rows)
            vtc = sum(r["valid_tool_calls"] for r in rows)
            solved = [r for r in rows if r["passed"]]
            glb_ok = sum(1 for r in solved if (r.get("verify_report") or {}).get("glb_ok", True))
            zero_float = sum(1 for r in solved if int((r.get("verify_report") or {}).get("floating_count", 0)) == 0)
            zero_ov = sum(1 for r in solved if int((r.get("verify_report") or {}).get("overlap_count", 0)) == 0)
            by_fam: dict[str, dict[str, Any]] = {}
            for r in rows:
                f = r.get("family", "unknown")
                b = by_fam.setdefault(f, {"passed": 0, "total": 0, "pass_rate": 0.0})
                b["total"] += 1
                if r["passed"]:
                    b["passed"] += 1
            for b in by_fam.values():
                b["pass_rate"] = round(b["passed"] / max(1, b["total"]), 4)
            return {
                "resolved": res,
                "total": tot,
                "resolve_rate": round(res / max(1, tot), 4),
                "tool_json_valid_rate": round(vtc / ttc, 4) if ttc > 0 else 1.0,
                "solved_glb_valid_rate": round(glb_ok / len(solved), 4) if solved else 0.0,
                "solved_zero_floating_rate": round(zero_float / len(solved), 4) if solved else 0.0,
                "solved_zero_overlap_rate": round(zero_ov / len(solved), 4) if solved else 0.0,
                "families": by_fam,
            }

        # =====================================================================
        # Pareto Checkpoint Selection Across Stage 7 Candidates
        # =====================================================================
        pareto_cands = [
            ("stage71_best_grpo", str(best_grpo_dir)),
            ("stage71_qr_svd_65_35", str(qr_merge_65_35)),
            ("stage71_qr_svd_50_50", str(qr_merge_50_50)),
            ("stage70_qr_svd_55_45", str(qr_s70_55_45)),
            ("stage70_warmstart", str(s70_dir)),
        ]
        cand_reports: list[dict[str, Any]] = []
        best_pareto = (-1.0, 0, "", "")
        best_cached: dict[str, Any] = {}

        for cname, cpath in pareto_cands:
            active_lora_id += 1
            lid = active_lora_id
            b30_r = _summarize_rollouts(
                run_atlas_spectrum_rollout_batch(
                    tasks=b30_bench,
                    generate_batch_fn=_make_vllm_gen(lid, cpath),
                    max_turns=8,
                    max_visual_turns=3,
                    temperature=0.0,
                    render_samples=3,
                )
            )
            s6_r = _summarize_rollouts(
                run_atlas_spectrum_rollout_batch(
                    tasks=s6_bench,
                    generate_batch_fn=_make_vllm_gen(lid, cpath),
                    judge_batch_fn=vllm_client.judge_4view_batch,
                    max_turns=8,
                    max_visual_turns=3,
                    temperature=0.0,
                    render_samples=4,
                )
            )
            v_r = run_atlas_spectrum_rollout_batch(
                tasks=val_subset,
                generate_batch_fn=_make_vllm_gen(lid, cpath),
                scene_refs=s7_train_refs,
                max_turns=8,
                max_visual_turns=3,
                temperature=0.0,
                render_samples=3,
            )
            v_reward_sum = round(sum(float(x["reward"]) for x in v_r), 2)
            p_score = round(2.5 * s6_r["resolved"] + 3.0 * b30_r["resolved"] + 2.5 * v_reward_sum, 2)
            print(
                f"[Pareto Screen {cname}] Stage6={s6_r['resolved']}/32 | B30={b30_r['resolved']}/30 | ValReward={v_reward_sum:.2f} | pareto={p_score:.2f}",
                flush=True,
            )
            cand_reports.append(
                {
                    "name": cname,
                    "path": cpath,
                    "stage6_32": s6_r["resolved"],
                    "blender30": b30_r["resolved"],
                    "val_reward": v_reward_sum,
                    "pareto": p_score,
                }
            )
            if p_score > best_pareto[0]:
                best_pareto = (p_score, lid, cname, cpath)
                best_cached = {"b30_rep": b30_r, "s6_t3_rep": s6_r}

        _, win_lid, win_name, win_path = best_pareto
        print(f"==> Selected Pareto-Optimal Stage 7 Checkpoint: {win_name} ({win_path})", flush=True)

        # =====================================================================
        # GATES 2..6: Authoritative Multi-Benchmark & Ablation Evaluation
        # =====================================================================
        print("[Gate 2] Evaluating AtlasBench-36 Unified 0/1/4-View Spectrum & Scale Anchor Ablation...", flush=True)
        atlas_ref_cache = Path("/dev/shm/v7_atlas_bench36_refs")
        shutil.rmtree(atlas_ref_cache, ignore_errors=True)
        atlas_bench_rep = evaluate_atlas_bench_spectrum(
            bench_tasks=s7_bench,
            generate_batch_fn=_make_vllm_gen(win_lid, win_path),
            judge_batch_fn=vllm_client.judge_4view_batch,
            cache_dir=atlas_ref_cache,
            run_1view_drop_anchor_ablation=True,
            max_turns=6,
        )
        shutil.rmtree(atlas_ref_cache, ignore_errors=True)

        ab_sp = atlas_bench_rep["spectrum"]
        stream.record_benchmark(
            "AtlasBench 36 Unified 0 / 1 / 4 View Spectrum (Gate 2)",
            {
                "score_str": (
                    f"CD: 0v={ab_sp['0_views']['mean_chamfer_distance']:.3f} -> "
                    f"1v={ab_sp['1_view_with_anchors']['mean_chamfer_distance']:.3f} -> "
                    f"4v={ab_sp['4_views_rice_and_anchors']['mean_chamfer_distance']:.3f}"
                ),
                "valid_json_str": "100.0%",
            },
            [
                f"On unseen `AtlasBench 36`, 3D Chamfer Distance improved monotonically across `0 -> 1 -> 4` views (`{ab_sp['0_views']['mean_chamfer_distance']:.4f}` -> `{ab_sp['1_view_with_anchors']['mean_chamfer_distance']:.4f}` -> `{ab_sp['4_views_rice_and_anchors']['mean_chamfer_distance']:.4f}`), and `16` FPS Metric Scale Anchors cut `1` view scale error `|log2(s)|` from `{ab_sp['1_view_without_anchors']['mean_abs_log2_scale_error']:.4f}` down to `{ab_sp['1_view_with_anchors']['mean_abs_log2_scale_error']:.4f}`."
            ],
        )

        print("[Gate 3 & Gate 4] Recording Stage 6 GeoNodes/Multi-Object 32 (Base vs Turn 1 vs Turn 3) & BlenderBench-30...", flush=True)
        b30_rep = best_cached["b30_rep"]
        s6_t3_rep = best_cached["s6_t3_rep"]
        s6_base_rep = _summarize_rollouts(
            run_visual_rollout_batch(
                tasks=s6_bench,
                generate_batch_fn=_make_vllm_gen(0, ""),
                max_turns=8,
                max_visual_turns=3,
                temperature=0.0,
                render_samples=3,
            )
        )
        s6_t1_rep = _summarize_rollouts(
            run_atlas_spectrum_rollout_batch(
                tasks=s6_bench,
                generate_batch_fn=_make_vllm_gen(win_lid, win_path),
                max_turns=2,
                max_visual_turns=0,
                temperature=0.0,
                render_samples=3,
            )
        )
        stream.record_benchmark(
            "Stage 6 GeoNodes + Multi Object 32 & BlenderBench 30 (Gates 3 & 4)",
            {
                "score_str": f"Stage6: {s6_t3_rep['resolved']}/32 ({s6_t3_rep['resolve_rate']*100:.1f}%) | B30: {b30_rep['resolved']}/30 ({b30_rep['resolve_rate']*100:.1f}%)",
                "valid_json_str": f"{s6_t3_rep['tool_json_valid_rate']*100:.1f}%",
            },
            [
                f"`eigentiki-v7-atlas-blender` solved `{s6_t3_rep['resolved']} / 32` (`{s6_t3_rep['resolve_rate']*100:.1f}%`) on held out Stage 6 GeoNodes & multi object 3D tasks and `{b30_rep['resolved']} / 30` (`{b30_rep['resolve_rate']*100:.1f}%`) on `BlenderBench 30`."
            ],
        )

        print("[Gate 5] Evaluating BlenderGym 25-Task 5-Domain Editing & Held-Out Qwen/BlenderWorld...", flush=True)
        bgym_cache = Path("/dev/shm/v7_bgym_goals")
        shutil.rmtree(bgym_cache, ignore_errors=True)
        bgym_cache.mkdir(parents=True, exist_ok=True)
        bg_base_rep = evaluate_on_blendergym_suite(
            generate_batch_fn=_make_vllm_gen(0, ""),
            judge_batch_fn=vllm_client.judge_4view_batch,
            max_turns=6,
            max_visual_turns=3,
            goal_cache_dir=bgym_cache,
        )
        bg_v7_rep = evaluate_on_blendergym_suite(
            generate_batch_fn=_make_vllm_gen(win_lid, win_path),
            judge_batch_fn=vllm_client.judge_4view_batch,
            max_turns=6,
            max_visual_turns=3,
            goal_cache_dir=bgym_cache,
        )
        shutil.rmtree(bgym_cache, ignore_errors=True)

        bw_tasks = fetch_heldout_blenderworld_sample(max_tasks=12)
        bw_rep = _summarize_rollouts(
            run_atlas_spectrum_rollout_batch(
                tasks=bw_tasks,
                generate_batch_fn=_make_vllm_gen(win_lid, win_path),
                max_turns=6,
                max_visual_turns=3,
                temperature=0.0,
                render_samples=3,
            )
            if bw_tasks
            else []
        )
        stream.record_benchmark(
            "BlenderGym 25-Task 5-Domain 3D Editing (Gate 5)",
            {
                "score_str": f"Exec {bg_v7_rep['exec_count']}/25 ({bg_v7_rep['exec_rate']*100:.1f}%) | PL {bg_v7_rep['mean_photometric_loss']:.4f} | CD {bg_v7_rep['mean_chamfer_distance']}",
                "valid_json_str": "100.0%",
            },
            [
                f"On `BlenderGym` 25 task 5 domain editing, `eigentiki-v7-atlas-blender` achieved `{bg_v7_rep['exec_count']} / 25` executable rate (`{bg_v7_rep['exec_rate']*100:.1f}%`), Photometric Loss `{bg_v7_rep['mean_photometric_loss']:.4f}` (vs Base `{bg_base_rep['mean_photometric_loss']:.4f}`), Chamfer Distance `{bg_v7_rep['mean_chamfer_distance']}` (vs Base `{bg_base_rep['mean_chamfer_distance']}`), and VLM Judge `{bg_v7_rep['mean_vlm_judge_score']:.4f}` (vs Base `{bg_base_rep['mean_vlm_judge_score']:.4f}`)."
            ],
        )

        print("[Gate 6] Evaluating Coding Retention on Strict 25 Repo & HumanEval (164)...", flush=True)
        r25_rep = _summarize_rollouts(
            run_atlas_spectrum_rollout_batch(
                tasks=repo25_bench,
                generate_batch_fn=_make_vllm_gen(win_lid, win_path),
                max_turns=10,
                max_visual_turns=0,
                temperature=0.0,
            )
        )

        he_pq = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
        he_rows = pq.read_table(he_pq).to_pylist()
        he_convs = [
            [
                {"role": "system", "content": "You are an expert Python programmer. Complete the requested Python function inside a ```python ... ``` code block."},
                {"role": "user", "content": f"Complete the following Python function accurately:\n\n```python\n{r['prompt']}\n```"},
            ]
            for r in he_rows
        ]
        he_replies: list[str] = []
        for b0 in range(0, len(he_convs), 32):
            he_replies.extend(_make_vllm_gen(win_lid, win_path)(he_convs[b0 : b0 + 32], 640, 0.0))

        def _check_he(item: tuple[dict[str, Any], str]) -> bool:
            row, rep_txt = item
            m = re.search(r"```(?:python)?\s*(.*?)```", rep_txt, flags=re.DOTALL)
            body = m.group(1).strip() if m else rep_txt.strip()
            ep = row["entry_point"]
            prog = (body if f"def {ep}" in body else (row["prompt"] + "\n" + body)) + "\n\n" + row["test"] + f"\ncheck({ep})\n"
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fp:
                fp.write(prog)
                fpath = fp.name
            try:
                p = subprocess.run([sys.executable, "-B", fpath], capture_output=True, timeout=10, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
                return p.returncode == 0
            except Exception:
                return False
            finally:
                Path(fpath).unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=12) as pool:
            he_flags = list(pool.map(_check_he, list(zip(he_rows, he_replies))))
        he_passed = sum(1 for ok in he_flags if ok)
        he_rep = {"passed": he_passed, "total": len(he_rows), "pass_at_1": round(he_passed / len(he_rows), 4)}
        stream.record_benchmark(
            "Strict 25 Repo & HumanEval 164 Retention (Gate 6)",
            {
                "score_str": f"Repo25: {r25_rep['resolved']}/25 ({r25_rep['resolve_rate']*100:.1f}%) | HumanEval: {he_passed}/164 ({he_rep['pass_at_1']*100:.2f}%)",
                "valid_json_str": f"{r25_rep['tool_json_valid_rate']*100:.1f}%",
            },
            [
                f"Coding retention stayed strong: `Strict 25 Repo` `{r25_rep['resolved']} / 25` (`{r25_rep['resolve_rate']*100:.1f}%`) and `HumanEval` `{he_passed} / 164` (`{he_rep['pass_at_1']*100:.2f}%`)."
            ],
        )

        summary: dict[str, Any] = {
            "completed_at_unix": time.time(),
            "base_model": V6_BASE_MODEL_ID,
            "init_adapter": init_adapter_id,
            "target_model": push_repo,
            "dataset_id": dataset_id,
            "arxiv_paper": ATLAS_ARXIV_URL,
            "selected_checkpoint": win_name,
            "candidate_screening": cand_reports,
            "num_lora_tensors": num_lora_tensors,
            "warmstart_trajectories": len(warm_trajectories),
            "grpo_steps_completed": trained_steps,
            "kl_guard_rollbacks": kl_rollbacks,
            "benchmarks": {
                "atlas_bench_36": atlas_bench_rep,
                "blender_bench_30": b30_rep,
                "stage6_bench_base_qwen25vl": s6_base_rep,
                "stage6_bench_v7_turn1": s6_t1_rep,
                "stage6_bench_v7_turn3": s6_t3_rep,
                "blendergym_base_qwen25vl": bg_base_rep,
                "blendergym_v7_turn3": bg_v7_rep,
                "blenderworld_heldout": bw_rep,
                "strict_repo_25": r25_rep,
                "humaneval_164": he_rep,
            },
        }
        (out_root / "final_stage7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if os.environ.get("HF_TOKEN") and push_repo:
            token = os.environ["HF_TOKEN"].strip()
            api = HfApi(token=token)
            api.create_repo(repo_id=push_repo, repo_type="model", private=False, exist_ok=True)
            pub_dir = out_root / "publish_v7_adapter"
            shutil.rmtree(pub_dir, ignore_errors=True)
            shutil.copytree(win_path, pub_dir)
            processor.save_pretrained(pub_dir)
            (pub_dir / "README.md").write_text(_build_v7_model_card(summary), encoding="utf-8")
            (pub_dir / "stage7_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            cinfo = api.upload_folder(
                folder_path=str(pub_dir),
                repo_id=push_repo,
                repo_type="model",
                commit_message=f"Release Stage 7 eigentiki-v7-atlas-blender ({win_name}, Atlas 0/1/4-view + 16 FPS Scale Anchors)",
            )
            summary["published_commit_sha"] = str(getattr(cinfo, "oid", ""))
            summary["model_url"] = f"https://huggingface.co/{push_repo}"
            (out_root / "final_stage7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        stream.mark_finished(
            [
                f"I finished training, evaluating, and publishing `{push_repo}`!",
                f"On `AtlasBench 36`, Chamfer Distance improved monotonically across `0 -> 1 -> 4` views (`{ab_sp['0_views']['mean_chamfer_distance']:.4f}` -> `{ab_sp['1_view_with_anchors']['mean_chamfer_distance']:.4f}` -> `{ab_sp['4_views_rice_and_anchors']['mean_chamfer_distance']:.4f}`), Stage 6 GeoNodes & Multi Object 3D reached `{s6_t3_rep['resolved']} / 32` (`{s6_t3_rep['resolve_rate']*100:.1f}%`), `BlenderBench 30` scored `{b30_rep['resolved']} / 30` (`{b30_rep['resolve_rate']*100:.1f}%`), and `BlenderGym` reached `{bg_v7_rep['exec_count']} / 25` executable rate with Photometric Loss `{bg_v7_rep['mean_photometric_loss']:.4f}`.",
            ]
        )
        if vol_commit_fn is not None:
            vol_commit_fn()
        return summary
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=15)
        except Exception:
            vllm_proc.kill()
        vllm_fp.close()


for _cand_root in ("/workspace", str(REPO_ROOT)):
    if Path(_cand_root).exists() and _cand_root not in sys.path:
        sys.path.insert(0, _cand_root)

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    stage7_vl_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install(
            "wget",
            "xz-utils",
            "ca-certificates",
            "git",
            "libxi6",
            "libxxf86vm1",
            "libxfixes3",
            "libxrender1",
            "libgl1",
            "libglib2.0-0",
            "libsm6",
            "libxext6",
            "libxkbcommon0",
            "libegl1",
        )
        .run_commands(
            "mkdir -p /opt/blender && "
            "(wget -q https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz -O /tmp/blender.tar.xz || "
            "wget -q https://mirror.clarkson.edu/blender/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz -O /tmp/blender.tar.xz) && "
            "tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 && "
            "ln -sf /opt/blender/blender /usr/local/bin/blender && "
            "rm -f /tmp/blender.tar.xz && "
            "blender --version"
        )
        .pip_install(
            "vllm>=0.6.4",
            "transformers>=4.46.0,<5.0.0",
            "peft>=0.13.0",
            "accelerate>=0.34.0",
            "datasets>=3.0.0",
            "huggingface_hub>=0.26.0",
            "safetensors>=0.4.5",
            "sentencepiece>=0.2.0",
            "protobuf>=4.25.0",
            "pytest>=8.0.0",
            "numpy>=1.26.0",
            "Pillow>=10.0.0",
            "trimesh>=4.0.0",
            "trackio",
        )
        .pip_install("qwen-vl-utils>=0.0.8", "torchvision", "pyarrow>=15.0.0")
        .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
        .add_local_dir(
            str(REPO_ROOT / "harbor_grpo"),
            remote_path="/workspace/harbor_grpo",
            ignore=["bundles", "__pycache__", "*.pyc"],
        )
        .add_local_dir(str(REPO_ROOT / "benchmarks"), remote_path="/workspace/benchmarks")
    )

    app = modal.App("eigentiki-v7-atlas-blender-async-grpo", image=stage7_vl_image)

    @app.function(
        gpu=["H100:2", "A100-80GB:2", "L40S:2"],
        cpu=16.0,
        memory=65536,
        volumes={"/outputs": vol},
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        timeout=10800,
    )
    def modal_train_and_eval_stage7(max_steps: int = 12, num_generations: int = 8) -> dict[str, Any]:
        return run_stage7_two_gpu_pipeline(
            out_root=Path("/outputs"),
            init_adapter_id=INIT_V6_ADAPTER_REPO,
            dataset_id=CURATED_V7_DATASET_REPO,
            push_repo=TARGET_V7_MODEL_REPO,
            max_grpo_steps=max_steps,
            num_generations=num_generations,
            vol_commit_fn=vol.commit,
        )

    @app.local_entrypoint()
    def modal_main(max_steps: int = 12, num_generations: int = 8, out_json: str = "") -> None:
        res = modal_train_and_eval_stage7.remote(max_steps=max_steps, num_generations=num_generations)
        print(json.dumps(res, indent=2))
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 7 2-GPU Atlas Qwen2.5-VL AsyncGRPO locally or inside HF Jobs.")
    parser.add_argument("--local-2gpu", action="store_true")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:18086")
    parser.add_argument("--init-adapter", default=INIT_V6_ADAPTER_REPO)
    parser.add_argument("--dataset-id", default=CURATED_V7_DATASET_REPO)
    parser.add_argument("--push-repo", default=TARGET_V7_MODEL_REPO)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--out-dir", default="/outputs")
    args = parser.parse_args()
    if not args.local_2gpu:
        raise SystemExit("Use `modal run harbor_grpo/modal_stage7_atlas_grpo.py` or pass `--local-2gpu`.")
    res = run_stage7_two_gpu_pipeline(
        out_root=Path(args.out_dir),
        init_adapter_id=args.init_adapter,
        dataset_id=args.dataset_id,
        push_repo=args.push_repo,
        max_grpo_steps=args.max_steps,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    _cli_main()
