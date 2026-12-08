#!/usr/bin/env python3
"""Stage 6 Headless Blender 4.2.3 LTS 4-View 2x2 Cycles Renderer + Exact 3D Geometry & GeoNodes Verifier.

Can be imported on the host (for AST checks, pure-Python 3D ground-BFS / shrunk-triangle overlap unit tests,
Pillow 2x2 grid compositing, and subprocess invocation) AND executed directly inside headless Blender:
  CUDA_VISIBLE_DEVICES="" blender --background output.blend --factory-startup -noaudio --threads 2 \
      --python harbor_grpo/blender/render_and_verify.py -- --spec-json spec.json --out-dir /path/to/wd
"""

from __future__ import annotations

import ast
from collections import deque
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any


REMOVED_BLENDER3_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ShaderNodeTexMusgrave", "ShaderNodeTexMusgrave was removed in Blender 4.1+; use ShaderNodeTexNoise."),
    ("ops.export_scene.obj", "bpy.ops.export_scene.obj was removed in Blender 4.0+; use bpy.ops.wm.obj_export."),
    ("ops.import_scene.obj", "bpy.ops.import_scene.obj was removed in Blender 4.0+; use bpy.ops.wm.obj_import."),
    ("BLENDER_EEVEE\"", "BLENDER_EEVEE legacy identifier changed in Blender 4.2; use CYCLES in headless mode."),
    ("BLENDER_EEVEE'", "BLENDER_EEVEE legacy identifier changed in Blender 4.2; use CYCLES in headless mode."),
    (".action.layers", "Slotted action.layers requires Blender 4.4+; target Blender 4.2 LTS."),
)

LEGACY_BSDF_SOCKETS = frozenset({"Subsurface", "Specular", "Transmission", "Emission", "Clearcoat", "Sheen"})


def check_blender42_script_ast(code: str) -> dict[str, Any]:
    """Audit a Python `bpy` script for valid AST syntax and Blender 4.2 LTS API compatibility."""
    issues: list[str] = []
    try:
        tree = ast.parse(code or "")
    except SyntaxError as exc:
        return {
            "syntax_ok": False,
            "blender42_api_ok": False,
            "uses_geonodes": False,
            "uses_interface_new_socket": False,
            "issues": [f"SyntaxError: {exc.msg} (line {exc.lineno})"],
        }

    for marker, msg in REMOVED_BLENDER3_PATTERNS:
        if marker in code:
            issues.append(msg)

    uses_geonodes = ("GeometryNodeTree" in code) or ("'NODES'" in code) or ('"NODES"' in code)
    uses_new_socket = "interface.new_socket" in code
    if uses_geonodes and (".inputs.new(" in code or ".outputs.new(" in code):
        if "node_tree.nodes" not in code and not uses_new_socket:
            issues.append("Blender 4.0+ GeometryNodeTree sockets require node_group.interface.new_socket(...).")

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            val_s = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
            slc = node.slice
            if "inputs" in val_s and isinstance(slc, ast.Constant) and isinstance(slc.value, str):
                if slc.value in LEGACY_BSDF_SOCKETS and ("bsdf" in val_s.lower() or "principled" in val_s.lower()):
                    issues.append(
                        f"Legacy Principled BSDF socket '{slc.value}' removed in Blender 4.0+; use Blender 4.2 socket names."
                    )

    return {
        "syntax_ok": True,
        "blender42_api_ok": len(issues) == 0,
        "uses_geonodes": uses_geonodes,
        "uses_interface_new_socket": uses_new_socket,
        "issues": issues,
    }


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vec_scale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vec_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(max(0.0, _vec_dot(a, a)))


def _triangulate_faces(faces: list[tuple[int, ...]] | list[list[int]]) -> list[tuple[int, int, int]]:
    tris: list[tuple[int, int, int]] = []
    for f in faces:
        if len(f) >= 3:
            v0 = int(f[0])
            for k in range(1, len(f) - 1):
                tris.append((v0, int(f[k]), int(f[k + 1])))
    return tris


def _point_to_triangle_dist_sq(
    p: tuple[float, float, float],
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    """Exact squared Euclidean distance from 3D point `p` to triangle `(a, b, c)` (Ericson, Real-Time Collision Detection)."""
    ab = _vec_sub(b, a)
    ac = _vec_sub(c, a)
    ap = _vec_sub(p, a)
    d1 = _vec_dot(ab, ap)
    d2 = _vec_dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return _vec_dot(ap, ap)

    bp = _vec_sub(p, b)
    d3 = _vec_dot(ab, bp)
    d4 = _vec_dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return _vec_dot(bp, bp)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        v = d1 / denom if abs(denom) > 1e-12 else 0.0
        proj = _vec_add(a, _vec_scale(ab, v))
        diff = _vec_sub(p, proj)
        return _vec_dot(diff, diff)

    cp = _vec_sub(p, c)
    d5 = _vec_dot(ab, cp)
    d6 = _vec_dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return _vec_dot(cp, cp)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        w = d2 / denom if abs(denom) > 1e-12 else 0.0
        proj = _vec_add(a, _vec_scale(ac, w))
        diff = _vec_sub(p, proj)
        return _vec_dot(diff, diff)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if abs(denom) > 1e-12 else 0.0
        proj = _vec_add(b, _vec_scale(_vec_sub(c, b), w))
        diff = _vec_sub(p, proj)
        return _vec_dot(diff, diff)

    n = _vec_cross(ab, ac)
    nn = _vec_dot(n, n)
    if nn <= 1e-16:
        return min(_vec_dot(ap, ap), _vec_dot(bp, bp), _vec_dot(cp, cp))
    dist_plane = _vec_dot(ap, n)
    return (dist_plane * dist_plane) / nn


def _aabb_of_verts(verts: list[tuple[float, float, float]]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _aabb_gap(
    b1: tuple[tuple[float, float, float], tuple[float, float, float]],
    b2: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> float:
    dx = max(0.0, b1[0][0] - b2[1][0], b2[0][0] - b1[1][0])
    dy = max(0.0, b1[0][1] - b2[1][1], b2[0][1] - b1[1][1])
    dz = max(0.0, b1[0][2] - b2[1][2], b2[0][2] - b1[1][2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _sample_triangle_points(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    max_samples: int = 256,
) -> list[tuple[float, float, float]]:
    """Include all vertices plus triangle centroids and edge midpoints so cross-edge contacts are always detected."""
    pts = list(verts)
    step = max(1, len(tris) // max(1, max_samples))
    for i in range(0, len(tris), step):
        i0, i1, i2 = tris[i]
        a, b, c = verts[i0], verts[i1], verts[i2]
        pts.append(((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0))
        pts.append(((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5))
        pts.append(((b[0] + c[0]) * 0.5, (b[1] + c[1]) * 0.5, (b[2] + c[2]) * 0.5))
        pts.append(((c[0] + a[0]) * 0.5, (c[1] + a[1]) * 0.5, (c[2] + a[2]) * 0.5))
    if len(pts) > max_samples * 3:
        stride = max(1, len(pts) // (max_samples * 3))
        pts = pts[::stride]
    return pts


def _components_within_surface_eps(
    comp_a: dict[str, Any],
    comp_b: dict[str, Any],
    eps: float,
) -> bool:
    va: list[tuple[float, float, float]] = comp_a["vertices"]
    vb: list[tuple[float, float, float]] = comp_b["vertices"]
    if not va or not vb:
        return False
    box_a = _aabb_of_verts(va)
    box_b = _aabb_of_verts(vb)
    if _aabb_gap(box_a, box_b) > eps:
        return False

    ta = _triangulate_faces(comp_a.get("faces", []))
    tb = _triangulate_faces(comp_b.get("faces", []))
    eps_sq = eps * eps
    pts_a = _sample_triangle_points(va, ta)
    pts_b = _sample_triangle_points(vb, tb)

    for p in pts_a:
        for i0, i1, i2 in tb:
            if _point_to_triangle_dist_sq(p, vb[i0], vb[i1], vb[i2]) <= eps_sq:
                return True
    for p in pts_b:
        for i0, i1, i2 in ta:
            if _point_to_triangle_dist_sq(p, va[i0], va[i1], va[i2]) <= eps_sq:
                return True
    return False


def split_mesh_into_connected_components(
    name: str,
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, ...]] | list[list[int]],
) -> list[dict[str, Any]]:
    """Split a single mesh object into topologically connected vertex/face sub-components."""
    if not vertices:
        return []
    if not faces:
        return [{"name": f"{name}#0", "parent_object": name, "vertices": list(vertices), "faces": []}]

    adj: list[list[int]] = [[] for _ in range(len(vertices))]
    for f in faces:
        for k in range(len(f)):
            u = int(f[k])
            v = int(f[(k + 1) % len(f)])
            adj[u].append(v)
            adj[v].append(u)

    comp_of_vert = [-1] * len(vertices)
    num_comps = 0
    for start_v in range(len(vertices)):
        if comp_of_vert[start_v] != -1:
            continue
        if not adj[start_v] and len(faces) > 0:
            continue
        q = deque([start_v])
        comp_of_vert[start_v] = num_comps
        while q:
            u = q.popleft()
            for nxt in adj[u]:
                if comp_of_vert[nxt] == -1:
                    comp_of_vert[nxt] = num_comps
                    q.append(nxt)
        num_comps += 1

    if num_comps <= 1:
        return [{"name": f"{name}#0", "parent_object": name, "vertices": list(vertices), "faces": [tuple(int(x) for x in f) for f in faces]}]

    comp_verts: list[list[tuple[float, float, float]]] = [[] for _ in range(num_comps)]
    local_idx = [-1] * len(vertices)
    for vi, ci in enumerate(comp_of_vert):
        if ci >= 0:
            local_idx[vi] = len(comp_verts[ci])
            comp_verts[ci].append(vertices[vi])

    comp_faces: list[list[tuple[int, ...]]] = [[] for _ in range(num_comps)]
    for f in faces:
        ci = comp_of_vert[int(f[0])]
        if ci >= 0:
            comp_faces[ci].append(tuple(local_idx[int(v)] for v in f))

    return [
        {
            "name": f"{name}#{ci}",
            "parent_object": name,
            "vertices": comp_verts[ci],
            "faces": comp_faces[ci],
        }
        for ci in range(num_comps)
        if comp_verts[ci]
    ]


def find_floating_components_bfs(
    components: list[dict[str, Any]],
    ground_z: float | None = None,
    contact_eps: float = 0.025,
) -> dict[str, Any]:
    """Detect unsupported floating 3D components via Ground-Seeded Surface-Proximity BFS.

    Catches both isolated floating objects AND multi-part floating sub-assemblies (e.g., a cup resting
    on a table whose legs float above the floor), without false-passing objects floating inside hollow frames.
    """
    if not components:
        return {"ground_z": 0.0, "floating_count": 0, "floating_names": [], "grounded_count": 0}

    min_zs = [min(v[2] for v in c["vertices"]) for c in components if c.get("vertices")]
    eff_ground_z = float(ground_z) if ground_z is not None else (min(min_zs) if min_zs else 0.0)

    n = len(components)
    visited = [False] * n
    q: deque[int] = deque()
    for idx, comp in enumerate(components):
        verts = comp.get("vertices", [])
        if not verts:
            visited[idx] = True
            continue
        c_min_z = min(v[2] for v in verts)
        if c_min_z <= eff_ground_z + contact_eps:
            visited[idx] = True
            q.append(idx)

    while q:
        cur = q.popleft()
        for nxt in range(n):
            if not visited[nxt]:
                if _components_within_surface_eps(components[cur], components[nxt], contact_eps):
                    visited[nxt] = True
                    q.append(nxt)

    floating_names = [components[i]["name"] for i in range(n) if not visited[i]]
    return {
        "ground_z": round(eff_ground_z, 4),
        "floating_count": len(floating_names),
        "floating_names": floating_names,
        "grounded_count": n - len(floating_names),
    }


def _inward_shrink_vertices(
    vertices: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    shrink_eps: float = 0.006,
) -> list[tuple[float, float, float]]:
    """Shrink mesh vertices inward by `shrink_eps` so flush-touching corner/floor faces (`0.0m`) do not false-overlap."""
    if not vertices or not tris or shrink_eps <= 0.0:
        return list(vertices)

    bmin, bmax = _aabb_of_verts(vertices)
    spans = (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
    min_positive_span = min([s for s in spans if s > 1e-5] or [0.0])
    if min_positive_span <= 0.0:
        return list(vertices)
    eff_eps = min(shrink_eps, min_positive_span * 0.22)

    cx = sum(v[0] for v in vertices) / len(vertices)
    cy = sum(v[1] for v in vertices) / len(vertices)
    cz = sum(v[2] for v in vertices) / len(vertices)
    centroid = (cx, cy, cz)

    acc_normals = [(0.0, 0.0, 0.0) for _ in range(len(vertices))]
    for i0, i1, i2 in tris:
        a, b, c = vertices[i0], vertices[i1], vertices[i2]
        fn = _vec_cross(_vec_sub(b, a), _vec_sub(c, a))
        flen = _vec_norm(fn)
        if flen <= 1e-12:
            continue
        unit_n = _vec_scale(fn, 1.0 / flen)
        f_mid = ((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0)
        if _vec_dot(unit_n, _vec_sub(f_mid, centroid)) < 0.0:
            unit_n = _vec_scale(unit_n, -1.0)
        for vi in (i0, i1, i2):
            acc_normals[vi] = _vec_add(acc_normals[vi], unit_n)

    shrunk: list[tuple[float, float, float]] = []
    for vi, v in enumerate(vertices):
        nvec = acc_normals[vi]
        nlen = _vec_norm(nvec)
        if nlen > 1e-9:
            out_dir = _vec_scale(nvec, 1.0 / nlen)
            if _vec_dot(out_dir, _vec_sub(v, centroid)) < 0.0:
                out_dir = _vec_scale(out_dir, -1.0)
            shrunk.append(_vec_sub(v, _vec_scale(out_dir, eff_eps)))
        else:
            shrunk.append(v)
    return shrunk


def _segment_intersects_triangle(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    v0: tuple[float, float, float],
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
) -> bool:
    """Moller-Trumbore segment `[p0, p1]` vs triangle `(v0, v1, v2)` intersection check."""
    d = _vec_sub(p1, p0)
    e1 = _vec_sub(v1, v0)
    e2 = _vec_sub(v2, v0)
    h = _vec_cross(d, e2)
    a = _vec_dot(e1, h)
    if -1e-9 < a < 1e-9:
        return False
    f = 1.0 / a
    s = _vec_sub(p0, v0)
    u = f * _vec_dot(s, h)
    if u < 0.0 or u > 1.0:
        return False
    q = _vec_cross(s, e1)
    v = f * _vec_dot(d, q)
    if v < 0.0 or (u + v) > 1.0:
        return False
    t = f * _vec_dot(e2, q)
    return 1e-6 <= t <= (1.0 - 1e-6)


def _ray_intersects_triangle_pos_x(
    orig: tuple[float, float, float],
    v0: tuple[float, float, float],
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
) -> bool:
    """Perturbed `+X` ray vs triangle test for closed-mesh interior containment check."""
    d = (1.0, 0.13719, 0.07311)
    e1 = _vec_sub(v1, v0)
    e2 = _vec_sub(v2, v0)
    h = _vec_cross(d, e2)
    a = _vec_dot(e1, h)
    if -1e-10 < a < 1e-10:
        return False
    f = 1.0 / a
    s = _vec_sub(orig, v0)
    u = f * _vec_dot(s, h)
    if u < 0.0 or u > 1.0:
        return False
    q = _vec_cross(s, e1)
    v = f * _vec_dot(d, q)
    if v < 0.0 or (u + v) > 1.0:
        return False
    t = f * _vec_dot(e2, q)
    return t > 1e-6


def _point_inside_watertight_mesh(
    pt: tuple[float, float, float],
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> bool:
    if not (bmin[0] < pt[0] < bmax[0] and bmin[1] < pt[1] < bmax[1] and bmin[2] < pt[2] < bmax[2]):
        return False
    hits = 0
    for i0, i1, i2 in tris:
        if _ray_intersects_triangle_pos_x(pt, verts[i0], verts[i1], verts[i2]):
            hits += 1
    return (hits % 2) == 1


def _meshes_intersect_pure_python(
    va: list[tuple[float, float, float]],
    ta: list[tuple[int, int, int]],
    vb: list[tuple[float, float, float]],
    tb: list[tuple[int, int, int]],
) -> bool:
    if not va or not vb or not ta or not tb:
        return False
    box_a = _aabb_of_verts(va)
    box_b = _aabb_of_verts(vb)
    if _aabb_gap(box_a, box_b) > 0.0:
        return False

    edges_a: set[tuple[int, int]] = set()
    for i0, i1, i2 in ta:
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            edges_a.add((min(u, v), max(u, v)))
    for u, v in edges_a:
        p0, p1 = va[u], va[v]
        for j0, j1, j2 in tb:
            if _segment_intersects_triangle(p0, p1, vb[j0], vb[j1], vb[j2]):
                return True

    edges_b: set[tuple[int, int]] = set()
    for j0, j1, j2 in tb:
        for u, v in ((j0, j1), (j1, j2), (j2, j0)):
            edges_b.add((min(u, v), max(u, v)))
    for u, v in edges_b:
        p0, p1 = vb[u], vb[v]
        for i0, i1, i2 in ta:
            if _segment_intersects_triangle(p0, p1, va[i0], va[i1], va[i2]):
                return True

    if _point_inside_watertight_mesh(va[0], vb, tb, box_b[0], box_b[1]):
        return True
    if _point_inside_watertight_mesh(vb[0], va, ta, box_a[0], box_a[1]):
        return True
    return False


def find_overlapping_structural_pairs(
    objects: list[dict[str, Any]],
    shrink_eps: float = 0.006,
) -> dict[str, Any]:
    """Check distinct structural 3D objects for volumetric interpenetration while allowing flush 0.0m corner contact."""
    n = len(objects)
    if n <= 1:
        return {"overlap_count": 0, "overlapping_pairs": []}

    shrunk_data: list[tuple[str, list[tuple[float, float, float]], list[tuple[int, int, int]]]] = []
    for obj in objects:
        verts = obj.get("vertices", [])
        tris = _triangulate_faces(obj.get("faces", []))
        sv = _inward_shrink_vertices(verts, tris, shrink_eps=shrink_eps)
        shrunk_data.append((str(obj.get("name", "obj")), sv, tris))

    bvh_list: list[Any] = []
    use_bvh = False
    try:
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree

        for _, sv, tris in shrunk_data:
            bvh_list.append(BVHTree.FromPolygons([Vector(v) for v in sv], tris) if (sv and tris) else None)
        use_bvh = True
    except Exception:
        use_bvh = False

    overlapping_pairs: list[tuple[str, str]] = []
    for i in range(n):
        name_i, sv_i, tr_i = shrunk_data[i]
        if not sv_i or not tr_i:
            continue
        box_i = _aabb_of_verts(sv_i)
        for j in range(i + 1, n):
            name_j, sv_j, tr_j = shrunk_data[j]
            if not sv_j or not tr_j:
                continue
            box_j = _aabb_of_verts(sv_j)
            if _aabb_gap(box_i, box_j) > 0.0:
                continue
            hit = False
            if use_bvh and bvh_list[i] is not None and bvh_list[j] is not None:
                if bvh_list[i].overlap(bvh_list[j]):
                    hit = True
                elif _point_inside_watertight_mesh(sv_i[0], sv_j, tr_j, box_j[0], box_j[1]) or _point_inside_watertight_mesh(
                    sv_j[0], sv_i, tr_i, box_i[0], box_i[1]
                ):
                    hit = True
            else:
                hit = _meshes_intersect_pure_python(sv_i, tr_i, sv_j, tr_j)
            if hit:
                overlapping_pairs.append((name_i, name_j))

    return {
        "overlap_count": len(overlapping_pairs),
        "overlapping_pairs": [f"{a} <-> {b}" for a, b in overlapping_pairs],
    }


def check_proportions(
    world_extents: tuple[float, float, float],
    expected_extents: list[float] | tuple[float, float, float] | None,
    tolerance: float = 0.08,
) -> dict[str, Any]:
    """Compare measured `(dx, dy, dz)` world extents against expected dimensions within relative `tolerance`."""
    if not expected_extents or len(expected_extents) != 3:
        return {"checked": False, "proportions_ok": True, "max_rel_error": 0.0}
    errs: list[float] = []
    for got, exp in zip(world_extents, expected_extents):
        denom = max(1e-4, abs(float(exp)))
        errs.append(abs(float(got) - float(exp)) / denom)
    max_err = max(errs)
    return {
        "checked": True,
        "proportions_ok": max_err <= float(tolerance),
        "max_rel_error": round(max_err, 4),
        "expected_extents": [round(float(x), 4) for x in expected_extents],
    }


_GLYPH_5X5: dict[str, tuple[str, str, str, str, str]] = {
    "A": ("01110", "10001", "11111", "10001", "10001"),
    "D": ("11110", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "11110", "10000", "11111"),
    "F": ("11111", "10000", "11110", "10000", "10000"),
    "G": ("01111", "10000", "10111", "10001", "01111"),
    "I": ("11111", "00100", "00100", "00100", "11111"),
    "L": ("10000", "10000", "10000", "10000", "11111"),
    "N": ("10001", "11001", "10101", "10011", "10001"),
    "O": ("01110", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "11110", "10000", "10000"),
    "R": ("11110", "10001", "11110", "10010", "10001"),
    "S": ("01111", "10000", "01110", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100"),
}


def _write_rgb_png_stdlib(dst: Path, rgb_top_down: Any) -> Path:
    """Encode a top-down `(H, W, 3)` uint8 numpy array to a standard RGB PNG using only Python stdlib `zlib` + `struct`."""
    import struct
    import zlib
    import numpy as np

    arr = np.asarray(rgb_top_down, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr.reshape(h, w * 3)], axis=1).tobytes()

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(png_bytes)
    return dst


def _draw_bitmap_badge_numpy(canvas: Any, x0: int, y0: int, label: str) -> None:
    """Draw a dark corner badge and crisp 2x-scaled 5x5 pixel-font label (`FRONT`, `SIDE`, `TOP`, `ANGLED`) on top-down RGB."""
    h, w, _ = canvas.shape
    bx0, by0 = min(w, x0 + 6), min(h, y0 + 6)
    bx1, by1 = min(w, x0 + 14 + 12 * len(label)), min(h, y0 + 24)
    canvas[by0:by1, bx0:bx1] = (11, 17, 32)
    cx = x0 + 11
    cy = y0 + 10
    for ch in label.upper():
        rows = _GLYPH_5X5.get(ch)
        if rows is not None:
            for r_idx, r_str in enumerate(rows):
                for c_idx, bit in enumerate(r_str):
                    if bit == "1":
                        py = cy + r_idx * 2
                        px = cx + c_idx * 2
                        canvas[py : min(h, py + 2), px : min(w, px + 2)] = (241, 245, 249)
        cx += 12


def composite_4view_grid_numpy(
    tiles_rgb: dict[str, Any],
    out_path: str | Path,
    grid_size: int = 512,
) -> Path:
    """Pure numpy + stdlib `zlib` 2x2 4-view PNG compositor (requires zero Pillow inside Blender's bundled Python)."""
    import numpy as np

    half = grid_size // 2
    canvas = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)
    canvas[:, :] = (12, 16, 26)
    quadrants = (
        ("FRONT", 0, 0),
        ("SIDE", half, 0),
        ("TOP", 0, half),
        ("ANGLED", half, half),
    )
    for label, x0, y0 in quadrants:
        tile = np.asarray(tiles_rgb[label], dtype=np.uint8)
        th, tw = tile.shape[0], tile.shape[1]
        if (th, tw) != (half, half):
            yi = np.linspace(0, th - 1, half).astype(np.int32)
            xi = np.linspace(0, tw - 1, half).astype(np.int32)
            tile = tile[yi][:, xi]
        canvas[y0 : y0 + half, x0 : x0 + half] = tile[:, :, :3]

    canvas[:, max(0, half - 1) : min(grid_size, half + 1)] = (56, 189, 248)
    canvas[max(0, half - 1) : min(grid_size, half + 1), :] = (56, 189, 248)
    for label, x0, y0 in quadrants:
        _draw_bitmap_badge_numpy(canvas, x0, y0, label)

    return _write_rgb_png_stdlib(Path(out_path), canvas)


def composite_4view_grid(
    view_paths: dict[str, str | Path],
    out_path: str | Path,
    grid_size: int = 512,
) -> Path:
    """Stitch FRONT (TL), SIDE (TR), TOP (BL), and ANGLED (BR) renders into one labeled 512x512 2x2 PNG.

    Uses Pillow on the host when available, and falls back seamlessly to `bpy.data.images` + `numpy` + stdlib `zlib`
    inside headless Blender 4.2.3's bundled Python interpreter (where Pillow is not installed).
    """
    try:
        from PIL import Image, ImageDraw

        half = grid_size // 2
        canvas = Image.new("RGB", (grid_size, grid_size), (12, 16, 26))
        quadrants = (
            ("FRONT", 0, 0),
            ("SIDE", half, 0),
            ("TOP", 0, half),
            ("ANGLED", half, half),
        )
        for label, x0, y0 in quadrants:
            p = Path(view_paths[label])
            tile = Image.open(p).convert("RGB").resize((half, half), Image.Resampling.BILINEAR)
            canvas.paste(tile, (x0, y0))

        draw = ImageDraw.Draw(canvas)
        draw.line([(half, 0), (half, grid_size)], fill=(56, 189, 248), width=2)
        draw.line([(0, half), (grid_size, half)], fill=(56, 189, 248), width=2)
        for label, x0, y0 in quadrants:
            draw.rectangle([x0 + 6, y0 + 6, x0 + 68, y0 + 24], fill=(11, 17, 32))
            draw.text((x0 + 11, y0 + 9), label, fill=(241, 245, 249))

        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(dst, format="PNG")
        return dst
    except ImportError:
        import bpy
        import numpy as np

        tiles_rgb: dict[str, Any] = {}
        for label in ("FRONT", "SIDE", "TOP", "ANGLED"):
            p = Path(view_paths[label]).resolve()
            img = bpy.data.images.load(str(p), check_existing=False)
            try:
                img.colorspace_settings.name = "Non-Color"
                w, h = int(img.size[0]), int(img.size[1])
                buf = np.empty(w * h * 4, dtype=np.float32)
                img.pixels.foreach_get(buf)
                # bpy.data.images stores rows bottom-to-top; flip vertically once to standard top-down RGB uint8
                top_down = np.clip(buf.reshape((h, w, 4))[::-1, :, :3] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                tiles_rgb[label] = top_down
            finally:
                bpy.data.images.remove(img)
        return composite_4view_grid_numpy(tiles_rgb, out_path, grid_size=grid_size)


def run_blender_render_and_verify_in_bpy(
    out_dir: Path,
    spec: dict[str, Any] | None = None,
    samples: int = 6,
    max_vertices: int = 250_000,
) -> dict[str, Any]:
    """Execute inside headless Blender 4.2.3 LTS: evaluate depsgraph instances, check 3D mesh, export GLB, render 4 views."""
    import bpy
    from mathutils import Vector

    cfg = spec or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    eval_objects: list[dict[str, Any]] = []
    all_components: list[dict[str, Any]] = []
    total_vertices = 0
    total_faces = 0
    has_nan = False
    has_geonodes_modifier = False
    geonode_types_found: set[str] = set()

    for raw_obj in bpy.context.scene.objects:
        for mod in getattr(raw_obj, "modifiers", []):
            if mod.type == "NODES" and getattr(mod, "node_group", None) is not None:
                has_geonodes_modifier = True
                for nd in mod.node_group.nodes:
                    geonode_types_found.add(str(nd.bl_idname))

    inst_counter = 0
    for inst in depsgraph.object_instances:
        cand_obj = inst.object
        if cand_obj is None or cand_obj.type != "MESH":
            continue
        mesh = cand_obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        clear_owner: Any = cand_obj
        if (mesh is None or len(mesh.vertices) == 0) and getattr(cand_obj, "data", None) is not None and len(getattr(cand_obj.data, "vertices", [])) > 0:
            if mesh is not None:
                cand_obj.to_mesh_clear()
            mesh = cand_obj.data
            clear_owner = None
        elif (mesh is None or len(mesh.vertices) == 0) and inst.is_instance and inst.instance_object is not None and inst.instance_object.type == "MESH":
            if mesh is not None:
                cand_obj.to_mesh_clear()
            mesh = inst.instance_object.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            clear_owner = inst.instance_object
        if mesh is None:
            continue
        try:
            if len(mesh.vertices) == 0:
                continue
            mat = inst.matrix_world.copy()
            verts: list[tuple[float, float, float]] = []
            for v in mesh.vertices:
                wv = mat @ v.co
                coords = (float(wv.x), float(wv.y), float(wv.z))
                if any(math.isnan(c) or math.isinf(c) for c in coords):
                    has_nan = True
                verts.append(coords)
            faces = [tuple(int(vi) for vi in poly.vertices) for poly in mesh.polygons if len(poly.vertices) >= 3]
            total_vertices += len(verts)
            total_faces += len(faces)
            if total_vertices <= max_vertices:
                inst_name = f"{cand_obj.name}_inst{inst_counter}" if inst.is_instance else cand_obj.name
                inst_counter += 1
                eval_objects.append({"name": inst_name, "vertices": verts, "faces": faces})
                all_components.extend(split_mesh_into_connected_components(inst_name, verts, faces))
        finally:
            if clear_owner is not None:
                clear_owner.to_mesh_clear()

    if total_vertices == 0 or total_vertices > max_vertices or has_nan:
        reason = (
            "zero evaluated mesh vertices"
            if total_vertices == 0
            else (f"vertex budget exceeded ({total_vertices} > {max_vertices})" if total_vertices > max_vertices else "NaN/Inf vertex coordinates")
        )
        rep = {
            "ok": False,
            "error": reason,
            "total_vertices": total_vertices,
            "total_faces": total_faces,
            "has_geonodes_modifier": has_geonodes_modifier,
            "geonode_types": sorted(geonode_types_found),
            "floating_count": 0,
            "overlap_count": 0,
            "proportions_ok": False,
            "world_extents": [0.0, 0.0, 0.0],
            "render_grid_path": "",
            "glb_path": "",
        }
        (out_dir / "v6_verify_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    all_verts = [v for eo in eval_objects for v in eo["vertices"]]
    bmin, bmax = _aabb_of_verts(all_verts)
    extents = (round(bmax[0] - bmin[0], 4), round(bmax[1] - bmin[1], 4), round(bmax[2] - bmin[2], 4))
    center = ((bmin[0] + bmax[0]) * 0.5, (bmin[1] + bmax[1]) * 0.5, (bmin[2] + bmax[2]) * 0.5)
    half_diag = 0.5 * math.sqrt(extents[0] ** 2 + extents[1] ** 2 + extents[2] ** 2)
    radius = max(0.35, half_diag)

    check_ground = bool(cfg.get("check_grounding", False))
    ground_z_cfg = cfg.get("ground_z", None)
    float_res = (
        find_floating_components_bfs(
            all_components,
            ground_z=float(ground_z_cfg) if ground_z_cfg is not None else 0.0,
            contact_eps=float(cfg.get("contact_eps", 0.03)),
        )
        if check_ground
        else {"ground_z": 0.0, "floating_count": 0, "floating_names": [], "grounded_count": len(all_components)}
    )

    check_ov = bool(cfg.get("check_overlaps", False))
    overlap_res = (
        find_overlapping_structural_pairs(eval_objects, shrink_eps=float(cfg.get("shrink_eps", 0.006)))
        if check_ov
        else {"overlap_count": 0, "overlapping_pairs": []}
    )

    prop_res = check_proportions(
        extents,
        cfg.get("expected_extents"),
        tolerance=float(cfg.get("proportion_tolerance", 0.08)),
    )

    req_gn = list(cfg.get("required_geonodes", []) or [])
    missing_gn = [g for g in req_gn if g not in geonode_types_found]
    geonodes_ok = (not bool(cfg.get("require_geonodes_modifier", False)) or has_geonodes_modifier) and len(missing_gn) == 0

    glb_path = out_dir / "output.glb"
    glb_ok = False
    temp_glb_obj = None
    temp_glb_mesh = None
    prev_selected = [o for o in bpy.context.scene.objects if o.select_get()]
    prev_active = bpy.context.view_layer.objects.active
    try:
        raw_poly_count = sum(
            len(getattr(o.data, "polygons", []))
            for o in bpy.context.scene.objects
            if o.type == "MESH" and getattr(o, "data", None) is not None
        )
        # Materialize one clean world-space mesh from `eval_objects` whenever Geometry Nodes or procedural instances are active,
        # and export ONLY that object (`use_selection=True`) so realized/unrealized GeoNodes trees never double-export triangles.
        use_sel = False
        if total_faces > 0 and (has_geonodes_modifier or raw_poly_count == 0):
            merged_v: list[tuple[float, float, float]] = []
            merged_f: list[tuple[int, ...]] = []
            v_off = 0
            for eo in eval_objects:
                evs = eo["vertices"]
                efs = eo["faces"]
                merged_v.extend(evs)
                for f in efs:
                    merged_f.append(tuple(v_off + idx for idx in f))
                v_off += len(evs)
            if merged_v and merged_f:
                temp_glb_mesh = bpy.data.meshes.new("_V6EvaluatedGLBMesh")
                temp_glb_mesh.from_pydata(merged_v, [], merged_f)
                temp_glb_mesh.update()
                temp_glb_obj = bpy.data.objects.new("_V6EvaluatedGLBObj", temp_glb_mesh)
                bpy.context.scene.collection.objects.link(temp_glb_obj)
                for o in bpy.context.scene.objects:
                    o.select_set(False)
                temp_glb_obj.select_set(True)
                bpy.context.view_layer.objects.active = temp_glb_obj
                use_sel = True

        bpy.ops.export_scene.gltf(
            filepath=str(glb_path.resolve()),
            export_format="GLB",
            export_apply=True,
            use_selection=use_sel,
        )
        glb_ok = glb_path.exists() and glb_path.stat().st_size > 128
    except Exception:
        glb_ok = False
    finally:
        if temp_glb_obj is not None:
            bpy.data.objects.remove(temp_glb_obj, do_unlink=True)
        if temp_glb_mesh is not None:
            bpy.data.meshes.remove(temp_glb_mesh)
        for o in bpy.context.scene.objects:
            o.select_set(o in prev_selected)
        bpy.context.view_layer.objects.active = prev_active

    # Studio lighting & pure CYCLES CPU 4-view 2x2 render
    scn = bpy.context.scene
    if not any(o.type == "LIGHT" for o in scn.objects):
        key_d = bpy.data.lights.new("V6KeySun", type="SUN")
        key_d.energy = 4.2
        key_o = bpy.data.objects.new("V6KeySun", key_d)
        key_o.rotation_euler = (0.65, 0.20, 0.55)
        scn.collection.objects.link(key_o)

        fill_d = bpy.data.lights.new("V6FillSun", type="SUN")
        fill_d.energy = 1.8
        fill_o = bpy.data.objects.new("V6FillSun", fill_d)
        fill_o.rotation_euler = (0.85, -0.35, -2.15)
        scn.collection.objects.link(fill_o)

    if scn.world is None:
        world = bpy.data.worlds.new("V6StudioWorld")
        world.use_nodes = True
        bg_node = world.node_tree.nodes.get("Background")
        if bg_node is not None:
            bg_node.inputs[0].default_value = (0.05, 0.06, 0.09, 1.0)
        scn.world = world

    # Assign a warm clay fallback material ONLY to completely untextured objects so shapes show clear contrast
    has_any_mat = any(len(getattr(o.data, "materials", [])) > 0 for o in scn.objects if o.type == "MESH" and o.data is not None)
    if not has_any_mat:
        clay = bpy.data.materials.new("V6ClayPreview")
        clay.use_nodes = True
        bsdf = next((n for n in clay.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.82, 0.56, 0.34, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.45
        for o in scn.objects:
            if o.type == "MESH" and o.data is not None and len(o.data.materials) == 0:
                o.data.materials.append(clay)

    prev_cam = scn.camera
    scn.render.engine = "CYCLES"
    scn.cycles.device = "CPU"
    scn.cycles.samples = max(2, int(samples))
    scn.cycles.max_bounces = 2
    scn.cycles.use_denoising = False
    scn.render.resolution_x = 256
    scn.render.resolution_y = 256

    d = max(3.0, radius * 2.8)
    cx, cy, cz = center
    ctr_vec = Vector((cx, cy, cz))

    cam_specs = (
        ("FRONT", "ORTHO", (cx, cy - d, cz), (0.0, 0.0, 1.0)),
        ("SIDE", "ORTHO", (cx + d, cy, cz), (0.0, 0.0, 1.0)),
        ("TOP", "ORTHO", (cx, cy, cz + d), (0.0, 1.0, 0.0)),
        ("ANGLED", "PERSP", (cx + 0.72 * d, cy - 0.72 * d, cz + 0.54 * d), (0.0, 0.0, 1.0)),
    )

    view_files: dict[str, Path] = {}
    temp_cam_objs = []
    for label, ctype, loc, up_hint in cam_specs:
        cdata = bpy.data.cameras.new(f"_V6Cam_{label}")
        cdata.type = ctype
        if ctype == "ORTHO":
            cdata.ortho_scale = max(1.0, radius * 2.6)
        else:
            cdata.lens = 42.0
        cdata.clip_start = max(1e-3, d * 0.01)
        cdata.clip_end = max(1000.0, d * 12.0)

        cobj = bpy.data.objects.new(f"_V6CamObj_{label}", cdata)
        cobj.location = loc
        direction = ctr_vec - Vector(loc)
        up_axis = "Y"
        if label == "TOP":
            cobj.rotation_euler = (0.0, 0.0, 0.0)
        else:
            rot_quat = direction.to_track_quat("-Z", up_axis)
            cobj.rotation_euler = rot_quat.to_euler()
        scn.collection.objects.link(cobj)
        temp_cam_objs.append((cobj, cdata))

        out_v = out_dir / f"_v6_view_{label.lower()}.png"
        scn.camera = cobj
        scn.render.filepath = str(out_v.resolve())
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)
        view_files[label] = out_v

    for cobj, cdata in temp_cam_objs:
        bpy.data.objects.remove(cobj, do_unlink=True)
        bpy.data.cameras.remove(cdata)
    scn.camera = prev_cam

    grid_path = composite_4view_grid(view_files, out_dir / "render_grid_4view.png", grid_size=512)
    legacy_render = out_dir / "render.png"
    if not legacy_render.exists() and view_files["ANGLED"].exists():
        shutil.copy2(view_files["ANGLED"], legacy_render)

    all_checks_ok = (
        float_res["floating_count"] == 0
        and overlap_res["overlap_count"] == 0
        and prop_res["proportions_ok"]
        and geonodes_ok
        and glb_ok
        and grid_path.exists()
    )

    report = {
        "ok": bool(all_checks_ok),
        "total_vertices": total_vertices,
        "total_faces": total_faces,
        "object_instance_count": len(eval_objects),
        "component_count": len(all_components),
        "world_extents": list(extents),
        "world_center": [round(c, 4) for c in center],
        "has_geonodes_modifier": has_geonodes_modifier,
        "geonode_types": sorted(geonode_types_found),
        "missing_geonodes": missing_gn,
        "geonodes_ok": geonodes_ok,
        "floating_count": float_res["floating_count"],
        "floating_names": float_res["floating_names"],
        "overlap_count": overlap_res["overlap_count"],
        "overlapping_pairs": overlap_res["overlapping_pairs"],
        "proportions_ok": prop_res["proportions_ok"],
        "proportion_max_rel_error": prop_res["max_rel_error"],
        "glb_ok": glb_ok,
        "glb_path": str(glb_path),
        "render_grid_path": str(grid_path),
    }
    (out_dir / "v6_verify_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def invoke_headless_render_and_verify(
    workdir: Path,
    blend_rel: str = "output.blend",
    spec: dict[str, Any] | None = None,
    blender_bin: str | None = None,
    samples: int = 6,
    timeout: int = 60,
) -> dict[str, Any]:
    """Run `render_and_verify.py` on `workdir/output.blend` inside an isolated CUDA_VISIBLE_DEVICES='' Blender process."""
    bin_path = blender_bin or os.environ.get("BLENDER_BIN") or shutil.which("blender")
    if not bin_path:
        return {"ok": False, "error": "blender binary not found"}
    blend_p = workdir / blend_rel
    if not blend_p.exists():
        return {"ok": False, "error": f"{blend_rel} not found"}

    spec_file = workdir / "_v6_spec.json"
    spec_file.write_text(json.dumps(spec or {}), encoding="utf-8")
    report_file = workdir / "v6_verify_report.json"
    report_file.unlink(missing_ok=True)

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [
        bin_path,
        "--background",
        str(blend_p),
        "--factory-startup",
        "-noaudio",
        "--threads",
        "2",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--spec-json",
        str(spec_file),
        "--out-dir",
        str(workdir),
        "--samples",
        str(int(samples)),
    ]
    with tempfile.TemporaryFile(mode="w+b") as fp:
        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return {"ok": False, "error": f"render_and_verify timed out after {timeout}s"}
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        fp.seek(0)
        out_txt = fp.read(16384).decode("utf-8", errors="replace")

    if report_file.exists():
        try:
            return json.loads(report_file.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"ok": False, "error": f"corrupt v6_verify_report.json: {exc}", "stdout": out_txt[-800:]}
    return {"ok": False, "error": f"blender exited {rc} without report", "stdout": out_txt[-800:]}


def _cli_in_blender() -> None:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--spec-json", default="")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--samples", type=int, default=6)
    args = p.parse_args(extra)

    spec_obj = json.loads(Path(args.spec_json).read_text(encoding="utf-8")) if args.spec_json and Path(args.spec_json).exists() else {}
    rep = run_blender_render_and_verify_in_bpy(Path(args.out_dir), spec=spec_obj, samples=args.samples)
    if rep.get("ok"):
        print("BLENDER_V6_VERIFY_OK", flush=True)


if __name__ == "__main__" and "bpy" in sys.modules:
    _cli_in_blender()
elif __name__ == "__main__":
    # When invoked via `blender --python render_and_verify.py`, bpy is importable even before import
    try:
        import bpy as _bpy_probe  # noqa: F401

        _cli_in_blender()
    except ImportError:
        pass
