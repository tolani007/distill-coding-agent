#!/usr/bin/env python3
"""Stage 7 (`eigentiki-v7-atlas-blender`) World Labs Atlas (`arXiv:2612.12474`) Camera, Depth & Scale-Anchor Engine.

Implements three mathematical mechanisms from World Labs `Atlas` (`arXiv:2612.12474`) for executable Blender 4.2 3D RL:
1. `RICE` (Rigid Invariant Camera Encoding, App. A.3):
   - Per-ray / per-camera right-handed `SE(3)` coordinate frames `T_i` (`det = +1`) and pairwise relative operators
     `M_{ij} = T_i^{-1} T_j`, provably invariant under global rigid motions `G in SE(3)` (`(G T_i)^{-1}(G T_j) = T_i^{-1} T_j`).
   - Missing-camera orthogonal reflection operator `S = diag(1, 1, 1, -1)` (`det S = -1`, `||M - S||_F >= 2`).
2. Farthest-Point Sampled (`FPS`) Metric `Scale Anchors` (Sec. 3.2 & App. A.4):
   - Extracts up to `16` well-spread foreground `(u, v, z_m, log2_z)` metric depth anchors in center-origin image coordinates
     `u, v in [-0.5, +0.5]` from headless Blender `4.2.3 LTS` ray-cast Z-buffers (or monocular depth maps on external 2D photos).
3. Unified `0 / 1 / 4` Input View Asset Extractor + Metric Scale Error `|log2(s_hat)|` (Table 7):
   - Emits `0`-view (text), `1`-view (`single_view_angled.png` + `16` FPS scale anchors), and `4`-view (`render_grid_4view.png`
     + `RICE` relative poses + `16` FPS scale anchors) conditioning packets alongside Ground-BFS and Shrunk-BVH 3D checks.
"""

from __future__ import annotations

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

try:
    import numpy as np
except ImportError:  # Local Modal CLI wrapper environment before remote container boot
    np = None  # type: ignore[assignment]

_THIS_FILE = Path(__file__).resolve()
_CAND_ROOTS = ["/workspace", str(_THIS_FILE.parent)]
if len(_THIS_FILE.parents) > 2:
    _CAND_ROOTS.append(str(_THIS_FILE.parents[2]))
for _cand_root in _CAND_ROOTS:
    if Path(_cand_root).exists() and _cand_root not in sys.path:
        sys.path.insert(0, _cand_root)

try:
    from harbor_grpo.blender.render_and_verify import (
        _aabb_of_verts,
        composite_4view_grid,
        run_blender_render_and_verify_in_bpy,
        split_mesh_into_connected_components,
    )
except ImportError:
    from render_and_verify import (  # type: ignore[no-redef]
        _aabb_of_verts,
        composite_4view_grid,
        run_blender_render_and_verify_in_bpy,
        split_mesh_into_connected_components,
    )

# Orthogonal reflection operator S = diag(1, 1, 1, -1) for missing cameras (Atlas App. A.3.4, Theorem A3)
RICE_NULL_OPERATOR_S: tuple[tuple[float, float, float, float], ...] = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, -1.0),
)


def build_rice_ray_frame_se3(
    cam_origin: tuple[float, float, float] | list[float],
    ray_dir: tuple[float, float, float] | list[float],
    up_world: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Construct a right-handed `4x4` `SE(3)` ray frame `T_i` (`det(R_i) = +1`) aligned with viewing ray `ray_dir`.

    Follows Atlas Sec. 3.2 & App. A.3.1:
    - `+z` axis of the frame points strictly along unit viewing ray `d_i`.
    - `+x` axis points along `normalize(y_down x d_i)` (camera right), where `y_down = -up_world`.
    - `+y` axis points along `d_i x x_i` (camera down), guaranteeing `R_i in SO(3)` with `det(R_i) = +1`.
    """
    c = np.asarray(cam_origin, dtype=np.float64).reshape(3)
    d = np.asarray(ray_dir, dtype=np.float64).reshape(3)
    d_norm = float(np.linalg.norm(d))
    if d_norm <= 1e-12:
        d = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        d = d / d_norm

    y_down = -np.asarray(up_world, dtype=np.float64).reshape(3)
    x_axis = np.cross(y_down, d)
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm <= 1e-8:
        # Viewing straight along vertical axis (e.g. TOP view looking down -Z): use world -Y as camera down
        y_down = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        x_axis = np.cross(y_down, d)
        x_norm = float(np.linalg.norm(x_axis))
    x_axis = x_axis / max(1e-12, x_norm)
    y_axis = np.cross(d, x_axis)
    y_axis = y_axis / max(1e-12, float(np.linalg.norm(y_axis)))

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = d
    T[:3, 3] = c
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Exact closed-form inverse of `T = [[R, c], [0, 1]] in SE(3)`."""
    R = T[:3, :3]
    c = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -(R.T @ c)
    return T_inv


def compute_rice_relative_operator(T_i: np.ndarray, T_j: np.ndarray) -> np.ndarray:
    """Compute RICE relative operator `M_{ij} = T_i^{-1} T_j in SE(3)` (Theorem A1 global SE(3) invariant)."""
    return invert_se3(T_i) @ T_j


def rice_null_operator_matrix() -> np.ndarray:
    """Return `S = diag(1, 1, 1, -1)` (`det = -1`) for unposed / camera-dropped views (Atlas App. A.3.4)."""
    return np.asarray(RICE_NULL_OPERATOR_S, dtype=np.float64)


def frobenius_distance_to_null_s(M: np.ndarray) -> float:
    """Compute `||M - S||_F` (Theorem A3 proves `||M - S||_F >= 2.0` for all `M in SE(3)`)."""
    S = rice_null_operator_matrix()
    return float(np.linalg.norm(np.asarray(M, dtype=np.float64) - S, ord="fro"))


def sample_fps_scale_anchors(
    depth_map_m: np.ndarray,
    max_anchors: int = 16,
    min_depth: float = 1e-3,
    max_depth: float = 1e3,
    max_candidates: int = 2048,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Select up to `max_anchors` image-space Farthest-Point Sampled (`FPS`) metric depth anchors (Atlas App. A.4).

    Pixel coordinates `(u, v)` are normalized relative to the image center in `[-0.5, +0.5]` (Atlas App. A.3.5),
    and depths are encoded in both metric meters `z_m` and `log2_z` (which shifts additively by `log2(lambda)` under
    scene rescaling `lambda`, Eq. A5).
    """
    arr = np.asarray(depth_map_m, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0 or max_anchors <= 0:
        return []
    h, w = arr.shape
    valid_mask = np.isfinite(arr) & (arr > float(min_depth)) & (arr < float(max_depth))
    rs, cs = np.nonzero(valid_mask)
    if len(rs) == 0:
        return []

    rng = np.random.default_rng(seed)
    if len(rs) > max_candidates:
        pick = np.sort(rng.choice(len(rs), size=max_candidates, replace=False))
        rs = rs[pick]
        cs = cs[pick]

    us = (cs.astype(np.float64) + 0.5) / float(w) - 0.5
    vs = (rs.astype(np.float64) + 0.5) / float(h) - 0.5
    zs = arr[rs, cs]

    k_target = min(int(max_anchors), len(us))
    # Deterministic start: pixel closest to foreground 2D centroid, followed by greedy image-space FPS
    cu, cv = float(np.mean(us)), float(np.mean(vs))
    first_idx = int(np.argmin((us - cu) ** 2 + (vs - cv) ** 2))
    chosen_indices = [first_idx]
    min_dist_sq = (us - us[first_idx]) ** 2 + (vs - vs[first_idx]) ** 2
    min_dist_sq[first_idx] = -1.0

    for _ in range(1, k_target):
        nxt = int(np.argmax(min_dist_sq))
        if min_dist_sq[nxt] <= 0.0:
            break
        chosen_indices.append(nxt)
        d2 = (us - us[nxt]) ** 2 + (vs - vs[nxt]) ** 2
        min_dist_sq = np.minimum(min_dist_sq, d2)
        min_dist_sq[nxt] = -1.0

    anchors: list[dict[str, float]] = []
    for idx in chosen_indices:
        z_val = float(zs[idx])
        anchors.append(
            {
                "u": round(float(us[idx]), 4),
                "v": round(float(vs[idx]), 4),
                "z_m": round(z_val, 4),
                "log2_z": round(math.log2(z_val), 4),
            }
        )
    return anchors


def rescale_anchors_and_cameras(
    anchors: list[dict[str, float]],
    camera_frames: dict[str, list[list[float]]] | None,
    scale_factor: float,
) -> tuple[list[dict[str, float]], dict[str, list[list[float]]]]:
    """Apply metric scene rescaling `c_i <- lambda * c_i, z <- lambda * z` (Atlas Eq. A5)."""
    lam = float(scale_factor)
    if lam <= 0.0:
        raise ValueError(f"scale_factor must be positive, got {scale_factor}")
    shift_log2 = math.log2(lam)
    new_anchors = [
        {
            "u": float(a["u"]),
            "v": float(a["v"]),
            "z_m": round(float(a["z_m"]) * lam, 6),
            "log2_z": round(float(a["log2_z"]) + shift_log2, 6),
        }
        for a in anchors
    ]
    new_cams: dict[str, list[list[float]]] = {}
    for k, mat in (camera_frames or {}).items():
        T = np.asarray(mat, dtype=np.float64).copy()
        T[:3, 3] *= lam
        new_cams[k] = np.round(T, 6).tolist()
    return new_anchors, new_cams


def compute_atlas_scale_error_log2(
    cand_extents: tuple[float, float, float] | list[float],
    goal_extents: tuple[float, float, float] | list[float],
) -> dict[str, float]:
    """Compute metric scale error `|log2(s_hat)|` (Atlas Sec. 5 & Table 7: 0.0 = exact metric scale, 1.0 = 2x/0.5x)."""
    c = [float(x) for x in cand_extents]
    g = [float(x) for x in goal_extents]
    c_diag = math.sqrt(max(0.0, c[0] ** 2 + c[1] ** 2 + c[2] ** 2))
    g_diag = math.sqrt(max(1e-8, g[0] ** 2 + g[1] ** 2 + g[2] ** 2))
    if c_diag <= 1e-6:
        return {"scale_ratio": 0.0, "abs_log2_scale_error": 4.0}
    ratio = c_diag / g_diag
    err = abs(math.log2(max(1e-4, ratio)))
    return {
        "scale_ratio": round(ratio, 4),
        "abs_log2_scale_error": round(min(4.0, err), 5),
    }


def estimate_1view_scale_from_anchors(
    anchors: list[dict[str, float]],
    fov_tan: float = 36.0 / 42.0,
) -> dict[str, Any]:
    """Back-project 1-view FPS metric Scale Anchors `(u, v, z_m)` into 3D pinhole camera space (zero ground-truth access)."""
    if not anchors:
        return {"num_anchors": 0, "median_z_m": 0.0, "z_range_m": [0.0, 0.0], "anchor_3d_span_m": [0.0, 0.0, 0.0], "est_scene_diag_m": 0.0}
    pts = []
    zs = []
    for a in anchors:
        u = float(a["u"])
        v = float(a["v"])
        z = float(a["z_m"])
        if z <= 1e-4:
            continue
        zs.append(z)
        pts.append([u * fov_tan * z, v * fov_tan * z, z])
    if not pts:
        return {"num_anchors": 0, "median_z_m": 0.0, "z_range_m": [0.0, 0.0], "anchor_3d_span_m": [0.0, 0.0, 0.0], "est_scene_diag_m": 0.0}
    arr = np.asarray(pts, dtype=np.float64)
    spans = (np.max(arr, axis=0) - np.min(arr, axis=0)).tolist()
    # Empirical pinhole conversion: camera auto-frames at d ~= 2.8 * radius => median_z ~= 2.75 * radius = 1.375 * scene_3d_diag
    med_z = float(np.median(zs))
    cloud_diag = float(np.linalg.norm(spans))
    est_diag = max(cloud_diag, med_z / 1.38)
    return {
        "num_anchors": len(pts),
        "median_z_m": round(med_z, 4),
        "z_range_m": [round(float(min(zs)), 4), round(float(max(zs)), 4)],
        "anchor_3d_span_m": [round(float(s), 4) for s in spans],
        "est_scene_diag_m": round(est_diag, 4),
    }


def build_standard_4view_rice_frames(
    center: tuple[float, float, float] | list[float],
    radius: float,
) -> dict[str, Any]:
    """Build all 4 standard camera `SE(3)` frames (`FRONT`, `SIDE`, `TOP`, `ANGLED`) and RICE relative transforms."""
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    d = max(3.0, float(radius) * 2.8)
    ctr = np.array([cx, cy, cz], dtype=np.float64)

    specs = {
        "FRONT": (np.array([cx, cy - d, cz], dtype=np.float64), (0.0, 0.0, 1.0), "ORTHO"),
        "SIDE": (np.array([cx + d, cy, cz], dtype=np.float64), (0.0, 0.0, 1.0), "ORTHO"),
        "TOP": (np.array([cx, cy, cz + d], dtype=np.float64), (0.0, 1.0, 0.0), "ORTHO"),
        "ANGLED": (np.array([cx + 0.72 * d, cy - 0.72 * d, cz + 0.54 * d], dtype=np.float64), (0.0, 0.0, 1.0), "PERSP"),
    }
    frames: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    for name, (loc, up_h, ctype) in specs.items():
        ray = ctr - loc
        T = build_rice_ray_frame_se3(loc.tolist(), ray.tolist(), up_world=up_h)
        frames[name] = T
        meta[name] = {
            "type": ctype,
            "camera_distance_m": round(float(np.linalg.norm(ray)), 4),
            "ortho_scale_or_focal_mm": round(max(1.0, float(radius) * 2.6), 4) if ctype == "ORTHO" else 42.0,
            "T_se3": np.round(T, 5).tolist(),
        }

    # Pairwise SE(3)-invariant relative operators M_{ANGLED -> j} = T_ANGLED^{-1} T_j
    t_ref = frames["ANGLED"]
    rel_from_angled: dict[str, Any] = {}
    for name, T_j in frames.items():
        M = compute_rice_relative_operator(t_ref, T_j)
        rel_vec = M[:3, 3]
        trace_rot = float(np.clip((np.trace(M[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
        angle_deg = math.degrees(math.acos(trace_rot))
        rel_from_angled[f"ANGLED_to_{name}"] = {
            "relative_translation_m": [round(float(v), 4) for v in rel_vec],
            "relative_rotation_deg": round(angle_deg, 2),
            "M_se3": np.round(M, 5).tolist(),
        }
    return {"cameras": meta, "rice_relative": rel_from_angled}


def run_atlas_v7_render_in_bpy(
    out_dir: Path,
    spec: dict[str, Any] | None = None,
    samples: int = 5,
    depth_grid_res: int = 48,
    num_anchors: int = 16,
) -> dict[str, Any]:
    """Run inside headless Blender 4.2.3 LTS: render 4 views + single ANGLED view + ray-cast FPS metric Scale Anchors."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    base_rep = run_blender_render_and_verify_in_bpy(out_dir=out_dir, spec=spec, samples=samples)
    if not base_rep.get("ok") and int(base_rep.get("total_vertices", 0)) == 0:
        base_rep["scale_anchors"] = []
        base_rep["single_view_path"] = ""
        base_rep["rice_cameras"] = {}
        (out_dir / "v7_atlas_report.json").write_text(json.dumps(base_rep, indent=2), encoding="utf-8")
        return base_rep

    # Copy single ANGLED perspective view (`1`-view sparse reconstruction input!) to a stable filename
    angled_src = out_dir / "_v6_view_angled.png"
    single_dst = out_dir / "single_view_angled.png"
    if angled_src.exists():
        shutil.copy2(angled_src, single_dst)

    # Build one BVHTree over all evaluated world-space triangles (including GeometryNodeInstanceOnPoints!)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    merged_verts: list[Vector] = []
    merged_tris: list[tuple[int, int, int]] = []
    v_off = 0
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
            for v in mesh.vertices:
                merged_verts.append(mat @ v.co)
            for poly in mesh.polygons:
                pvs = list(poly.vertices)
                if len(pvs) >= 3:
                    v0 = v_off + int(pvs[0])
                    for k in range(1, len(pvs) - 1):
                        merged_tris.append((v0, v_off + int(pvs[k]), v_off + int(pvs[k + 1])))
            v_off = len(merged_verts)
        finally:
            if clear_owner is not None:
                clear_owner.to_mesh_clear()

    ext = base_rep.get("world_extents", [1.0, 1.0, 1.0])
    ctr = base_rep.get("world_center", [0.0, 0.0, 0.0])
    half_diag = 0.5 * math.sqrt(float(ext[0]) ** 2 + float(ext[1]) ** 2 + float(ext[2]) ** 2)
    radius = max(0.35, half_diag)
    rice_pack = build_standard_4view_rice_frames(ctr, radius)

    # Ray-cast `depth_grid_res x depth_grid_res` camera-space Z-depths from the `ANGLED` perspective camera (42mm lens, 36mm sensor)
    depth_map = np.zeros((depth_grid_res, depth_grid_res), dtype=np.float64)
    if merged_verts and merged_tris:
        bvh = BVHTree.FromPolygons(merged_verts, merged_tris)
        T_ang = np.asarray(rice_pack["cameras"]["ANGLED"]["T_se3"], dtype=np.float64)
        cam_orig_np = T_ang[:3, 3]
        x_ax = T_ang[:3, 0]
        y_ax = T_ang[:3, 1]
        z_ax = T_ang[:3, 2]
        cam_orig_v = Vector(cam_orig_np.tolist())
        fov_tan = 36.0 / 42.0  # sensor_width / focal_length_mm for 1:1 square sensor

        for r in range(depth_grid_res):
            v_coord = (r + 0.5) / float(depth_grid_res) - 0.5
            for c in range(depth_grid_res):
                u_coord = (c + 0.5) / float(depth_grid_res) - 0.5
                ray_world = z_ax + (u_coord * fov_tan) * x_ax + (v_coord * fov_tan) * y_ax
                rn = float(np.linalg.norm(ray_world))
                ray_unit = ray_world / max(1e-12, rn)
                hit_loc, _hit_norm, _hit_idx, _hit_dist = bvh.ray_cast(cam_orig_v, Vector(ray_unit.tolist()), 500.0)
                if hit_loc is not None:
                    diff = np.array([hit_loc.x, hit_loc.y, hit_loc.z], dtype=np.float64) - cam_orig_np
                    # Project along camera optical +z axis (`z_ax`) for true pinhole camera z-depth (Atlas App. A.4)
                    z_depth = float(np.dot(diff, z_ax))
                    if z_depth > 1e-3:
                        depth_map[r, c] = z_depth

    anchors = sample_fps_scale_anchors(depth_map, max_anchors=num_anchors)
    anchor_scale_est = estimate_1view_scale_from_anchors(anchors)

    # Carve 4-view orthographic visual hull strictly from rendered FRONT/SIDE/TOP pixel silhouettes + ortho_scale_m
    ortho_scale_m = max(1.0, radius * 2.6)
    hull_spans: dict[str, tuple[float, float]] = {}
    for vname in ("front", "side", "top"):
        vp = out_dir / f"_v6_view_{vname}.png"
        if vp.exists():
            img = bpy.data.images.load(str(vp.resolve()), check_existing=False)
            try:
                img.colorspace_settings.name = "Non-Color"
                iw, ih = int(img.size[0]), int(img.size[1])
                buf = np.empty(iw * ih * 4, dtype=np.float32)
                img.pixels.foreach_get(buf)
                rgb = buf.reshape((ih, iw, 4))[:, :, :3]
                bg = rgb[0, 0, :]
                fg = np.max(np.abs(rgb - bg), axis=-1) > 0.035
                ys_fg, xs_fg = np.nonzero(fg)
                if len(xs_fg) > 0:
                    w_m = ((int(xs_fg.max()) - int(xs_fg.min()) + 1) / float(iw)) * ortho_scale_m
                    h_m = ((int(ys_fg.max()) - int(ys_fg.min()) + 1) / float(ih)) * ortho_scale_m
                    hull_spans[vname] = (w_m, h_m)
            finally:
                bpy.data.images.remove(img)

    hx_vals = [v[0] for k, v in hull_spans.items() if k in ("front", "top")]
    hy_vals = ([hull_spans["side"][0]] if "side" in hull_spans else []) + ([hull_spans["top"][1]] if "top" in hull_spans else [])
    hz_vals = [v[1] for k, v in hull_spans.items() if k in ("front", "side")]
    visual_hull_extents = [
        round(float(np.mean(hx_vals)) if hx_vals else 0.0, 3),
        round(float(np.mean(hy_vals)) if hy_vals else 0.0, 3),
        round(float(np.mean(hz_vals)) if hz_vals else 0.0, 3),
    ]

    expected_ext = (spec or {}).get("expected_extents")
    scale_metrics = (
        compute_atlas_scale_error_log2(ext, expected_ext)
        if (expected_ext and len(expected_ext) == 3)
        else {"scale_ratio": 1.0, "abs_log2_scale_error": 0.0}
    )

    # Optional fixed-camera 4-view render (locked to ground-truth target camera frame so Photometric Loss never auto-zooms)
    fixed_ctr = (spec or {}).get("fixed_camera_center")
    fixed_rad = (spec or {}).get("fixed_camera_radius")
    fixed_grid_path = ""
    if fixed_ctr and len(fixed_ctr) == 3 and fixed_rad is not None and float(fixed_rad) > 0.0:
        scn = bpy.context.scene
        prev_cam = scn.camera
        fcx, fcy, fcz = float(fixed_ctr[0]), float(fixed_ctr[1]), float(fixed_ctr[2])
        frad = float(fixed_rad)
        fd = max(3.0, frad * 2.8)
        fctr_v = Vector((fcx, fcy, fcz))
        f_specs = (
            ("FRONT", "ORTHO", (fcx, fcy - fd, fcz)),
            ("SIDE", "ORTHO", (fcx + fd, fcy, fcz)),
            ("TOP", "ORTHO", (fcx, fcy, fcz + fd)),
            ("ANGLED", "PERSP", (fcx + 0.72 * fd, fcy - 0.72 * fd, fcz + 0.54 * fd)),
        )
        f_views: dict[str, Path] = {}
        f_cams = []
        for label, ctype, loc in f_specs:
            cd = bpy.data.cameras.new(f"_V7FixCam_{label}")
            cd.type = ctype
            if ctype == "ORTHO":
                cd.ortho_scale = max(1.0, frad * 2.6)
            else:
                cd.lens = 42.0
            cd.clip_start = max(1e-3, fd * 0.01)
            cd.clip_end = max(1000.0, fd * 12.0)
            co = bpy.data.objects.new(f"_V7FixCamObj_{label}", cd)
            co.location = loc
            if label == "TOP":
                co.rotation_euler = (0.0, 0.0, 0.0)
            else:
                co.rotation_euler = (fctr_v - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
            scn.collection.objects.link(co)
            f_cams.append((co, cd))
            ov = out_dir / f"_v7_fix_{label.lower()}.png"
            scn.camera = co
            scn.render.filepath = str(ov.resolve())
            bpy.context.view_layer.update()
            bpy.ops.render.render(write_still=True)
            f_views[label] = ov
        for co, cd in f_cams:
            bpy.data.objects.remove(co, do_unlink=True)
            bpy.data.cameras.remove(cd)
        scn.camera = prev_cam
        fg_dst = composite_4view_grid(f_views, out_dir / "fixed_cam_grid_4view.png", grid_size=512)
        if fg_dst.exists():
            fixed_grid_path = str(fg_dst)

    base_rep["single_view_path"] = str(single_dst) if single_dst.exists() else ""
    base_rep["fixed_cam_grid_path"] = fixed_grid_path
    base_rep["camera_radius"] = round(radius, 5)
    base_rep["scale_anchors"] = anchors
    base_rep["num_scale_anchors"] = len(anchors)
    base_rep["anchor_1view_scale_est"] = anchor_scale_est
    base_rep["visual_hull_4view_extents_m"] = visual_hull_extents
    base_rep["ortho_scale_m"] = round(ortho_scale_m, 4)
    base_rep["rice_cameras"] = rice_pack["cameras"]
    base_rep["rice_relative"] = rice_pack["rice_relative"]
    base_rep["scale_ratio"] = scale_metrics["scale_ratio"]
    base_rep["abs_log2_scale_error"] = scale_metrics["abs_log2_scale_error"]
    (out_dir / "v7_atlas_report.json").write_text(json.dumps(base_rep, indent=2), encoding="utf-8")
    return base_rep


def invoke_headless_atlas_v7_render(
    workdir: Path,
    blend_rel: str = "output.blend",
    spec: dict[str, Any] | None = None,
    blender_bin: str | None = None,
    samples: int = 5,
    num_anchors: int = 16,
    timeout: int = 65,
) -> dict[str, Any]:
    """Execute `atlas_v7_render.py` on `workdir/output.blend` inside an isolated `CUDA_VISIBLE_DEVICES=''` Blender process."""
    bin_path = blender_bin or os.environ.get("BLENDER_BIN") or shutil.which("blender")
    if not bin_path:
        return {"ok": False, "error": "blender binary not found"}
    blend_p = workdir / blend_rel
    if not blend_p.exists():
        return {"ok": False, "error": f"{blend_rel} not found"}

    spec_file = workdir / "_v7_spec.json"
    spec_file.write_text(json.dumps(spec or {}), encoding="utf-8")
    report_file = workdir / "v7_atlas_report.json"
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
        "--num-anchors",
        str(int(num_anchors)),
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
            return {"ok": False, "error": f"atlas_v7_render timed out after {timeout}s"}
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
            return {"ok": False, "error": f"corrupt v7_atlas_report.json: {exc}", "stdout": out_txt[-800:]}
    return {"ok": False, "error": f"blender exited {rc} without v7_atlas_report.json", "stdout": out_txt[-800:]}


def _cli_in_blender() -> None:
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--spec-json", default="")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--num-anchors", type=int, default=16)
    args = p.parse_args(extra)

    spec_obj = json.loads(Path(args.spec_json).read_text(encoding="utf-8")) if args.spec_json and Path(args.spec_json).exists() else {}
    rep = run_atlas_v7_render_in_bpy(Path(args.out_dir), spec=spec_obj, samples=args.samples, num_anchors=args.num_anchors)
    if rep.get("ok"):
        print("BLENDER_V7_ATLAS_OK", flush=True)


if __name__ == "__main__" and "bpy" in sys.modules:
    _cli_in_blender()
elif __name__ == "__main__":
    try:
        import bpy as _bpy_probe  # noqa: F401

        _cli_in_blender()
    except ImportError:
        pass
