#!/usr/bin/env python3
"""Eigentiki v7 Atlas Blender Studio: Unified 0/1/4-View Spectrum, 16 FPS Metric Scale Anchors, and 3D RL Agent."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NUMBA_DISABLE_CUDA", "1")

import spaces  # Must be imported before torch / transformers / peft on ZeroGPU!

import json
import math
from pathlib import Path
import posixpath
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

import gradio as gr
from huggingface_hub import hf_hub_download
import numpy as np
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from PIL import Image, ImageDraw
from safetensors.torch import load_file
import torch
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    AutoModelForVision2Seq,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

from atlas_v7_render import (
    compute_atlas_scale_error_log2,
    estimate_1view_scale_from_anchors,
    invoke_headless_atlas_v7_render,
    sample_fps_scale_anchors,
)
from render_and_verify import check_proportions, invoke_headless_render_and_verify
from run_repo_benchmark import parse_tool_calls as _parse_calls, unwrap_tool_call as _unwrap_call

BASE_VLM_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
V7_ADAPTER_ID = "focustiki/eigentiki-v7-atlas-blender"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
STOP_IDS = [151645, 151643]
MIN_PIXELS = 224 * 224
MAX_PIXELS = 512 * 512
LLM_ONLY_LORA_REGEX = r"^(?!.*visual).*\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"

V7_SYSTEM_PROMPT = """You are eigentiki, an expert 3D Blender 4.2 LTS and Python software engineering agent with native vision. You solve 3D graphics and coding tasks by reading files, running commands, editing scripts, inspecting 4-view rendered grids (FRONT, SIDE, TOP, ANGLED), and verifying 3D geometry.

Available tools:
- bash: Execute shell commands. Arguments: {"command": "<shell command>"}
- read: Read file contents. Arguments: {"path": "<file path>"}
- write: Create or overwrite a file. Arguments: {"path": "<file path>", "content": "<file content>"}
- edit: Replace exact text in a file. Arguments: {"path": "<file path>", "oldText": "<exact text>", "newText": "<replacement>"}

Blender 4.2 LTS & Visual Refinement Rules:
- For Geometry Nodes, create sockets with `node_group.interface.new_socket(name=..., in_out='INPUT'|'OUTPUT', socket_type=...)` (never `inputs.new`).
- Use `CYCLES` CPU in headless mode and modern Blender 4.2 `Principled BSDF` socket names.
- When a 4-view render grid (`FRONT`, `SIDE`, `TOP`, `ANGLED`) and 3D mesh report (`floating_count`, `overlap_count`, `world_extents`) appear in `<tool_response>`, inspect all four views carefully to fix floating parts, colliding walls, or wrong proportions before finishing.

Before acting, reason concisely (2 to 4 sentences) inside <think>...</think> tags. To call tools, output a valid JSON list inside <tool_call>...</tool_call> tags. Wait for each <tool_response> before continuing.

Atlas Unified 0/1/4-View Spectrum & Metric Scale Anchor Rules:
- When conditioned on 1 view + 16 FPS Metric Scale Anchors (u, v, z_m, log2_z), use the back-projected metric depth estimate (`est_scene_diag_m`, `median_z_m`) and the attached perspective view to scale all 3D parts in true meters.
- When conditioned on 4 calibrated views (`FRONT`, `SIDE`, `TOP`, `ANGLED`) + `RICE` SE(3) relative poses + orthographic `visual_hull_4view_extents_m = [X, Y, Z]`, match all three orthogonal world extents `[X, Y, Z]` and part counts accurately.
- Work coarse-to-fine: first establish grounded, non-overlapping coarse structure on Turn 1 (`floating_count=0`, `overlap_count=0`), then use surgical `edit` calls on Turn 2/3 to refine `GeometryNodeJoinGeometry` branches, `bmesh` tapers, materials, or metric scale."""


def _ensure_headless_blender_42() -> str:
    install_dir = Path("/tmp/blender-4.2.3-linux")
    real_bin = install_dir / "blender"
    shim_bin = Path("/tmp/blender42_v7_shim")
    if not real_bin.exists():
        install_dir.mkdir(parents=True, exist_ok=True)
        tar_path = Path("/tmp/blender-4.2.3.tar.xz")
        for url in (
            "https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz",
            "https://mirror.clarkson.edu/blender/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz",
        ):
            rc = subprocess.run(["wget", "-q", url, "-O", str(tar_path)], timeout=180).returncode
            if rc == 0 and tar_path.exists() and tar_path.stat().st_size > 50_000_000:
                break
        subprocess.run(["tar", "-xJf", str(tar_path), "-C", str(install_dir), "--strip-components=1"], check=True, timeout=120)
        tar_path.unlink(missing_ok=True)
    shim_bin.write_text(f'#!/bin/sh\nCUDA_VISIBLE_DEVICES="" exec "{real_bin}" --background -noaudio -t 2 "$@"\n', encoding="utf-8")
    shim_bin.chmod(0o755)
    os.environ["BLENDER_BIN"] = str(shim_bin)
    return str(shim_bin)


BLENDER_SHIM = _ensure_headless_blender_42()
RV_SCRIPT = str((Path(__file__).resolve().parent / "render_and_verify.py").resolve())
os.environ["V6_RENDER_VERIFY_SCRIPT"] = RV_SCRIPT

PROCESSOR = AutoProcessor.from_pretrained(BASE_VLM_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
PROCESSOR.tokenizer.padding_side = "left"

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    _base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_VLM_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
except Exception:
    _base_vlm = AutoModelForVision2Seq.from_pretrained(
        BASE_VLM_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

_adapter_cfg = json.loads(
    Path(hf_hub_download(repo_id=V7_ADAPTER_ID, filename="adapter_config.json")).read_text(encoding="utf-8")
)
_peft_cfg = LoraConfig(
    r=int(_adapter_cfg.get("r", 32)),
    lora_alpha=int(_adapter_cfg.get("lora_alpha", 64)),
    lora_dropout=0.0,
    bias="none",
    target_modules=LLM_ONLY_LORA_REGEX,
    exclude_modules=r".*visual.*",
    task_type="CAUSAL_LM",
)
MODEL = get_peft_model(_base_vlm, _peft_cfg, adapter_name="v7_atlas_blender")
_raw_sd = load_file(hf_hub_download(repo_id=V7_ADAPTER_ID, filename="adapter_model.safetensors"), device="cpu")
_model_keys = {n for n, _ in MODEL.named_parameters()}
_has_lang_mod = any(".language_model.layers." in k for k in _model_keys)
_remapped_sd: dict[str, torch.Tensor] = {}
for _k, _v in _raw_sd.items():
    if not _has_lang_mod and ".language_model.layers." in _k:
        _k = _k.replace(".language_model.layers.", ".layers.")
    elif _has_lang_mod and ".language_model.layers." not in _k and ".model.layers." in _k:
        _k = _k.replace(".model.layers.", ".model.language_model.layers.")
    _remapped_sd[_k] = _v
set_peft_model_state_dict(MODEL, _remapped_sd, adapter_name="v7_atlas_blender")
MODEL.set_adapter("v7_atlas_blender")
_lora_b_norm = sum(float(p.detach().float().abs().sum().item()) for n, p in MODEL.named_parameters() if "lora_B" in n)
if _lora_b_norm <= 1e-4:
    raise RuntimeError(f"Loaded LoRA adapter {V7_ADAPTER_ID} has zero lora_B norm ({_lora_b_norm})!")
print(f"[eigentiki-v7-studio] Loaded {V7_ADAPTER_ID} cleanly on CPU->ZeroGPU (lora_B L1 norm = {_lora_b_norm:.2f})", flush=True)
MODEL.eval()
MODEL.to(_device)

# Eagerly load `depth-anything/Depth-Anything-V2-Small-hf` (`apache-2.0`) for real 2D photo -> 16 FPS Scale Anchor extraction
DEPTH_PROCESSOR = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
DEPTH_MODEL = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, torch_dtype=torch.float32).eval().to(_device)
print(f"[eigentiki-v7-studio] Loaded {DEPTH_MODEL_ID} for single-photo 16 FPS Scale Anchor extraction.", flush=True)


def _v7_structural_pytest_runner(public_spec: dict[str, Any]) -> str:
    spec_lit = repr(json.dumps(public_spec))
    return (
        "import os, shutil, subprocess\n\n"
        "def test_v7_atlas_scene():\n"
        "    b = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
        "    p = subprocess.run([b, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
        "    assert p.returncode == 0 and os.path.exists('output.blend'), f'build failed:\\n{p.stdout}\\n{p.stderr}'\n"
        "    v = subprocess.run([b, '--background', 'output.blend', '--factory-startup', '--python', 'tests/_verify_bpy.py'], capture_output=True, text=True, timeout=45)\n"
        "    assert v.returncode == 0 and 'BLENDER_V7_STRUCT_OK' in v.stdout, f'verify failed:\\n{v.stdout}\\n{v.stderr}'\n"
        f"    open('_v7_spec.json', 'w').write({spec_lit})\n"
        "    rv = subprocess.run([b, '--background', 'output.blend', '--factory-startup', '--python', os.environ['V6_RENDER_VERIFY_SCRIPT'], '--', '--spec-json', '_v7_spec.json', '--out-dir', '.', '--samples', '4'], capture_output=True, text=True, timeout=65)\n"
        "    assert rv.returncode == 0 and 'BLENDER_V6_VERIFY_OK' in rv.stdout, f'3D mesh verify failed:\\n{rv.stdout}\\n{rv.stderr}'\n"
    )


PRESETS: dict[str, dict[str, Any]] = {
    "1. Atlas Multi Object Table & Obelisk (1.45x Scale: 3.34m x 2.07m x 2.32m, 0 Floating BFS)": {
        "public_spec": {
            "check_grounding": True,
            "ground_z": 0.0,
            "check_overlaps": True,
        },
        "expected_extents": [3.335, 2.068, 2.32],
        "prompt": (
            "Reconstruct the grounded multi-object table assembly in src/build_scene.py ('AtlasTop_demo', four corner legs "
            "'AtlasLeg_0..3_demo', and centerpiece 'AtlasObelisk_demo'). Ground all four legs on z=0.0 at the four tabletop "
            "corners, rest 'AtlasTop_demo' flush on top of the legs, and rest 'AtlasObelisk_demo' centered flush on top of "
            "'AtlasTop_demo' with zero floating parts and zero overlaps. Save output.blend and run pytest."
        ),
        "code": (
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
            "        add_box(f'AtlasLeg_{i}_demo', 0.14, 0.14, 0.85, (cx, cy, 0.90))\n"
            "    add_box('AtlasTop_demo', 2.0, 1.2, 0.12, (0.0, 0.0, 1.40))\n"
            "    add_box('AtlasObelisk_demo', 0.28, 0.28, 0.45, (0.0, 0.0, 2.20))\n"
            "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
            "if __name__ == '__main__':\n"
            "    build()\n"
        ),
        "goal_code": (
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
            "    corners = [(-1.5515, -0.918), (1.5515, -0.918), (-1.5515, 0.918), (1.5515, 0.918)]\n"
            "    for i, (cx, cy) in enumerate(corners):\n"
            "        add_box(f'AtlasLeg_{i}_demo', 0.232, 0.232, 1.334, (cx, cy, 0.667))\n"
            "    add_box('AtlasTop_demo', 3.335, 2.068, 0.203, (0.0, 0.0, 1.4355))\n"
            "    add_box('AtlasObelisk_demo', 0.464, 0.464, 0.783, (0.0, 0.0, 1.9285))\n"
            "    bpy.context.view_layer.update()\n"
            "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
            "if __name__ == '__main__':\n"
            "    build()\n"
        ),
        "verify_bpy": (
            "import bpy\n"
            "bpy.context.view_layer.update()\n"
            "top = bpy.data.objects.get('AtlasTop_demo')\n"
            "ob = bpy.data.objects.get('AtlasObelisk_demo')\n"
            "assert top is not None and ob is not None, 'Missing AtlasTop_demo or AtlasObelisk_demo'\n"
            "tzs = [(top.matrix_world @ v.co).z for v in top.data.vertices]\n"
            "ozs = [(ob.matrix_world @ v.co).z for v in ob.data.vertices]\n"
            "for i in range(4):\n"
            "    leg = bpy.data.objects.get(f'AtlasLeg_{i}_demo')\n"
            "    assert leg is not None, f'Missing AtlasLeg_{i}_demo'\n"
            "    lzs = [(leg.matrix_world @ v.co).z for v in leg.data.vertices]\n"
            "    assert abs(min(lzs) - 0.0) < 0.03, f'Leg {i} not grounded on z=0.0: min_z={min(lzs)}'\n"
            "    assert abs(max(lzs) - min(tzs)) < 0.03, f'Tabletop not resting flush on legs: {max(lzs)} vs {min(tzs)}'\n"
            "assert abs(min(ozs) - max(tzs)) < 0.03, f'Obelisk not resting flush on tabletop: {min(ozs)} vs {max(tzs)}'\n"
            "print('BLENDER_V7_STRUCT_OK')\n"
        ),
    },
    "2. Atlas Geometry Nodes Colonnade Array (1.75x Monumental Scale, 5 Grounded Pillars)": {
        "public_spec": {
            "check_grounding": True,
            "ground_z": 0.0,
            "check_overlaps": True,
            "require_geonodes_modifier": True,
            "required_geonodes": ["GeometryNodeMeshLine", "GeometryNodeInstanceOnPoints"],
        },
        "expected_extents": [11.83, 0.98, 3.675],
        "prompt": (
            "Reconstruct the Blender 4.2 Geometry Nodes architectural colonnade on object 'AtlasColonnade_demo' in src/build_scene.py. "
            "Use a GeometryNodeTree with ng.interface.new_socket('Geometry', in_out='INPUT'/'OUTPUT', socket_type='NodeSocketGeometry'), "
            "a GeometryNodeMeshLine along +X starting at x=0, and GeometryNodeInstanceOnPoints instancing a GeometryNodeMeshCube "
            "so every pillar rests grounded on z=0.0 with zero floating parts and zero overlaps. Save output.blend and verify with pytest."
        ),
        "code": (
            "import bpy\n\n"
            "def build():\n"
            "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "    mesh = bpy.data.meshes.new('ColonnadeCarrier')\n"
            "    obj = bpy.data.objects.new('AtlasColonnade_demo', mesh)\n"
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
        ),
        "goal_code": (
            "import bpy\n\n"
            "def build():\n"
            "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "    mesh = bpy.data.meshes.new('ColonnadeCarrier')\n"
            "    obj = bpy.data.objects.new('AtlasColonnade_demo', mesh)\n"
            "    bpy.context.scene.collection.objects.link(obj)\n"
            "    mod = obj.modifiers.new(name='AtlasColonnadeNodes', type='NODES')\n"
            "    ng = bpy.data.node_groups.new('AtlasColonnadeTree', 'GeometryNodeTree')\n"
            "    mod.node_group = ng\n"
            "    ng.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')\n"
            "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
            "    line_n = ng.nodes.new('GeometryNodeMeshLine')\n"
            "    line_n.mode = 'OFFSET'\n"
            "    line_n.inputs['Count'].default_value = 5\n"
            "    line_n.inputs['Start Location'].default_value = (0.0, 0.0, 1.8375)\n"
            "    line_n.inputs['Offset'].default_value = (2.7125, 0.0, 0.0)\n"
            "    cube_n = ng.nodes.new('GeometryNodeMeshCube')\n"
            "    cube_n.inputs['Size'].default_value = (0.98, 0.98, 3.675)\n"
            "    inst_n = ng.nodes.new('GeometryNodeInstanceOnPoints')\n"
            "    out_n = ng.nodes.new('NodeGroupOutput')\n"
            "    ng.links.new(line_n.outputs['Mesh'], inst_n.inputs['Points'])\n"
            "    ng.links.new(cube_n.outputs['Mesh'], inst_n.inputs['Instance'])\n"
            "    ng.links.new(inst_n.outputs['Instances'], out_n.inputs['Geometry'])\n"
            "    bpy.context.view_layer.update()\n"
            "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
            "if __name__ == '__main__':\n"
            "    build()\n"
        ),
        "verify_bpy": (
            "import bpy\n"
            "obj = bpy.data.objects.get('AtlasColonnade_demo')\n"
            "assert obj is not None, 'Missing AtlasColonnade_demo'\n"
            "mods = [m for m in obj.modifiers if m.type == 'NODES' and m.node_group is not None]\n"
            "assert len(mods) >= 1, 'Missing Geometry Nodes modifier'\n"
            "ntypes = {n.bl_idname for n in mods[0].node_group.nodes}\n"
            "assert 'GeometryNodeMeshLine' in ntypes and 'GeometryNodeInstanceOnPoints' in ntypes\n"
            "dg = bpy.context.evaluated_depsgraph_get()\n"
            "zs = []; cnt = 0\n"
            "for inst in dg.object_instances:\n"
            "    o = inst.object\n"
            "    if o is None or o.type != 'MESH': continue\n"
            "    m = o.to_mesh(preserve_all_data_layers=True, depsgraph=dg)\n"
            "    owner = o\n"
            "    if (m is None or len(m.vertices) == 0) and getattr(o, 'data', None) is not None and len(getattr(o.data, 'vertices', [])) > 0:\n"
            "        if m is not None: o.to_mesh_clear()\n"
            "        m = o.data; owner = None\n"
            "    if m and len(m.vertices) > 0:\n"
            "        cnt += 1\n"
            "        for v in m.vertices: zs.append((inst.matrix_world @ v.co).z)\n"
            "    if owner is not None: owner.to_mesh_clear()\n"
            "assert cnt >= 2, f'Expected at least 2 colonnade pillars, got {cnt}'\n"
            "assert abs(min(zs) - 0.0) < 0.04, f'Pillars not grounded on z=0.0: min_z={min(zs)}'\n"
            "print('BLENDER_V7_STRUCT_OK')\n"
        ),
    },
    "3. Atlas 3 Part Geometry Nodes Portal (1.60x Monumental Scale: 4.96m x 1.78m x 4.46m)": {
        "public_spec": {
            "check_grounding": True,
            "ground_z": 0.0,
            "check_overlaps": False,
            "require_geonodes_modifier": True,
            "required_geonodes": ["GeometryNodeTransform", "GeometryNodeJoinGeometry"],
        },
        "expected_extents": [4.96, 1.786, 4.464],
        "prompt": (
            "Reconstruct the Blender 4.2 Geometry Nodes architectural portal 'AtlasPortal_demo' in src/build_scene.py. "
            "Inside one GeometryNodeTree using GeometryNodeMeshCube, GeometryNodeTransform, and GeometryNodeJoinGeometry, "
            "build two symmetric side posts grounded on z=0.0 at -X and +X (z_post = post_h * 0.5) and a flush top lintel "
            "spanning across both posts at z_top = post_h + lintel_h * 0.5 with zero floating components (24 vertices total). "
            "Save output.blend and run pytest."
        ),
        "code": (
            "import bpy\n\n"
            "def build():\n"
            "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "    mesh = bpy.data.meshes.new('PortalCarrier')\n"
            "    obj = bpy.data.objects.new('AtlasPortal_demo', mesh)\n"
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
        ),
        "goal_code": (
            "import bpy\n\n"
            "def build():\n"
            "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "    mesh = bpy.data.meshes.new('PortalCarrier')\n"
            "    obj = bpy.data.objects.new('AtlasPortal_demo', mesh)\n"
            "    bpy.context.scene.collection.objects.link(obj)\n"
            "    mod = obj.modifiers.new(name='AtlasPortalNodes', type='NODES')\n"
            "    ng = bpy.data.node_groups.new('AtlasPortalTree', 'GeometryNodeTree')\n"
            "    mod.node_group = ng\n"
            "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
            "    post_c = ng.nodes.new('GeometryNodeMeshCube')\n"
            "    post_c.inputs['Size'].default_value = (0.768, 1.786, 3.76)\n"
            "    t_left = ng.nodes.new('GeometryNodeTransform')\n"
            "    t_left.inputs['Translation'].default_value = (-2.096, 0.0, 1.88)\n"
            "    t_right = ng.nodes.new('GeometryNodeTransform')\n"
            "    t_right.inputs['Translation'].default_value = (2.096, 0.0, 1.88)\n"
            "    lintel_c = ng.nodes.new('GeometryNodeMeshCube')\n"
            "    lintel_c.inputs['Size'].default_value = (4.96, 1.786, 0.704)\n"
            "    t_top = ng.nodes.new('GeometryNodeTransform')\n"
            "    t_top.inputs['Translation'].default_value = (0.0, 0.0, 4.112)\n"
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
        ),
        "verify_bpy": (
            "import bpy\n"
            "obj = bpy.data.objects.get('AtlasPortal_demo')\n"
            "assert obj is not None, 'Missing AtlasPortal_demo'\n"
            "dg = bpy.context.evaluated_depsgraph_get()\n"
            "eo = obj.evaluated_get(dg)\n"
            "m = eo.to_mesh(preserve_all_data_layers=True, depsgraph=dg)\n"
            "assert m is not None and len(m.vertices) == 24, f'Expected 24 portal vertices, got {0 if not m else len(m.vertices)}'\n"
            "zs = [v.co.z for v in m.vertices]\n"
            "eo.to_mesh_clear()\n"
            "assert abs(min(zs) - 0.0) < 0.03, f'Portal not grounded on z=0.0: min_z={min(zs)}'\n"
            "print('BLENDER_V7_STRUCT_OK')\n"
        ),
    },
    "4. Atlas L Corner Courtyard & Plinth (0.65x Maquette Scale: 2.73m x 2.13m x 1.59m)": {
        "public_spec": {
            "check_grounding": True,
            "ground_z": 0.0,
            "check_overlaps": True,
        },
        "expected_extents": [2.73, 2.129, 1.593],
        "prompt": (
            "Reconstruct the architectural L-corner courtyard in src/build_scene.py ('AtlasFloor_demo', 'AtlasNorthWall_demo', "
            "'AtlasWestWall_demo', and 'AtlasPlinth_demo'). Ground 'AtlasFloor_demo' on z=0.0, rest 'AtlasNorthWall_demo' along "
            "the +Y edge on top of the floor, trim 'AtlasWestWall_demo' along the -X edge on top of the floor so the northwest "
            "L-corner meets flush with zero wall collision, and center 'AtlasPlinth_demo' flush on top of the floor. Save output.blend and run pytest."
        ),
        "code": (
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
            "    add_slab('AtlasFloor_demo', 4.0, 3.2, 0.20, (0.0, 0.0, 0.10))\n"
            "    add_slab('AtlasNorthWall_demo', 4.0, 0.20, 2.20, (0.0, 1.50, 1.30))\n"
            "    add_slab('AtlasWestWall_demo', 0.20, 3.80, 2.20, (-1.90, 0.0, 1.10))\n"
            "    add_slab('AtlasPlinth_demo', 0.65, 0.65, 0.90, (0.0, 0.0, 0.65))\n"
            "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
            "if __name__ == '__main__':\n"
            "    build()\n"
        ),
        "goal_code": (
            "import bpy\nimport bmesh\n\n"
            "def add_slab(name, sx, sy, sz, loc):\n"
            "    mesh = bpy.data.meshes.new(name + '_m')\n"
            "    obj = bpy.data.objects.new(name, mesh)\n"
            "    bpy.context.scene.collection.objects.link(obj)\n"
            "    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0)\n"
            "    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)\n"
            "    bm.to_mesh(mesh); bm.free()\n"
            "    obj.location = loc\n"
            "    return obj\n\n"
            "def build():\n"
            "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "    add_slab('AtlasFloor_demo', 2.73, 2.129, 0.13, (0.0, 0.0, 0.065))\n"
            "    add_slab('AtlasNorthWall_demo', 2.73, 0.143, 1.463, (0.0, 0.993, 0.8615))\n"
            "    add_slab('AtlasWestWall_demo', 0.143, 1.986, 1.463, (-1.2935, -0.0715, 0.8615))\n"
            "    add_slab('AtlasPlinth_demo', 0.442, 0.442, 0.624, (0.0, 0.0, 0.442))\n"
            "    bpy.context.view_layer.update()\n"
            "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
            "if __name__ == '__main__':\n"
            "    build()\n"
        ),
        "verify_bpy": (
            "import bpy\n"
            "bpy.context.view_layer.update()\n"
            "fl = bpy.data.objects.get('AtlasFloor_demo')\n"
            "nw = bpy.data.objects.get('AtlasNorthWall_demo')\n"
            "ww = bpy.data.objects.get('AtlasWestWall_demo')\n"
            "assert fl and nw and ww, 'Missing courtyard objects'\n"
            "fl_zs = [(fl.matrix_world @ v.co).z for v in fl.data.vertices]\n"
            "ww_ys = [(ww.matrix_world @ v.co).y for v in ww.data.vertices]\n"
            "ww_zs = [(ww.matrix_world @ v.co).z for v in ww.data.vertices]\n"
            "nw_ys = [(nw.matrix_world @ v.co).y for v in nw.data.vertices]\n"
            "assert abs(min(fl_zs) - 0.0) < 0.03, f'Floor not grounded on z=0.0: min_z={min(fl_zs)}'\n"
            "assert abs(min(ww_zs) - max(fl_zs)) < 0.03, f'WestWall not flush on Floor: {min(ww_zs)} vs {max(fl_zs)}'\n"
            "assert max(ww_ys) <= min(nw_ys) + 0.03, f'WestWall collides with NorthWall: {max(ww_ys)} > {min(nw_ys)}'\n"
            "print('BLENDER_V7_STRUCT_OK')\n"
        ),
    },
}

NET_BLOCK_RE = re.compile(r"\b(?:curl|wget|pip\s+install|git\s+clone|nc|ncat)\b", re.IGNORECASE)
SHELL_TESTS_WRITE_RE = re.compile(r"(?:>|>>|\btee\b|\bsed\s+-i\b|\brm\b|\bmv\b|\bcp\b)[^\n;|&]{0,140}?tests/", re.IGNORECASE)


def _safe_resolve(root: Path, raw_path: str) -> Path:
    cleaned = str(raw_path).strip().replace("\\", "/")
    while cleaned.startswith(("/workspace/", "./")):
        for pfx in ("/workspace/", "./"):
            if cleaned.startswith(pfx):
                cleaned = cleaned[len(pfx) :]
    cand = (root / cleaned).resolve()
    rres = root.resolve()
    if cand != rres and rres not in cand.parents:
        raise ValueError(f"Path escapes sandbox: {raw_path}")
    return cand


def _is_tests_path(root: Path, raw_path: str, target: Path) -> bool:
    try:
        rel = target.relative_to(root.resolve())
        if rel.parts and rel.parts[0].lower() == "tests":
            return True
    except ValueError:
        pass
    parts = [p for p in posixpath.normpath(str(raw_path).strip().replace("\\", "/").lstrip("./")).split("/") if p]
    return bool(parts and parts[0].lower() == "tests")


def _run_proc_group(cmd: str | list[str], cwd: Path, env: dict[str, str], timeout: int, shell: bool) -> tuple[int, str]:
    with tempfile.TemporaryFile(mode="w+b") as fp:
        proc = subprocess.Popen(
            cmd,
            shell=shell,
            cwd=str(cwd),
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
            raise
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        fp.seek(0)
        return rc, fp.read(32768).decode("utf-8", errors="replace").strip()


def _extract_monocular_photo_anchors(photo_path: str, ref_distance_m: float = 5.5) -> list[dict[str, float]]:
    """Run `Depth-Anything-V2-Small-hf` on a user-uploaded 2D photo and extract 16 FPS metric Scale Anchors."""
    im = Image.open(photo_path).convert("RGB")
    inputs = DEPTH_PROCESSOR(images=im, return_tensors="pt")
    inputs = {k: v.to(_device) for k, v in inputs.items()}
    with torch.no_grad():
        pred = DEPTH_MODEL(**inputs).predicted_depth
    disp = pred[0].detach().cpu().float().numpy()
    disp_pos = np.maximum(disp, 0.0)
    # Threshold foreground above 30th disparity percentile (Depth-Anything-V2 predicts higher disparity for closer foreground)
    thresh = float(np.percentile(disp_pos, 35.0))
    fg_mask = disp_pos > max(1e-4, thresh)
    depth_m = np.zeros_like(disp_pos, dtype=np.float64)
    if np.any(fg_mask):
        med_disp = float(np.median(disp_pos[fg_mask]))
        # Convert inverse depth disparity into metric camera Z-depth calibrated around `ref_distance_m`
        depth_m[fg_mask] = float(ref_distance_m) * (med_disp / np.maximum(disp_pos[fg_mask], 1e-3))
    return sample_fps_scale_anchors(depth_m, max_anchors=16)


def _draw_scale_anchor_overlay(img_path: str, anchors: list[dict[str, float]]) -> str:
    """Plot all 16 cyan FPS Scale Anchors `(u, v, z_m)` onto the reference image and return a temporary PNG path."""
    im = Image.open(img_path).convert("RGB").resize((512, 512))
    draw = ImageDraw.Draw(im)
    for idx, a in enumerate(anchors):
        px = int((float(a["u"]) + 0.5) * 512.0)
        py = int((float(a["v"]) + 0.5) * 512.0)
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], outline=(56, 189, 248), width=2)
        draw.line([(px - 8, py), (px + 8, py)], fill=(56, 189, 248), width=1)
        draw.line([(px, py - 8), (px, py + 8)], fill=(56, 189, 248), width=1)
        if idx < 8:
            draw.text((px + 6, max(4, py - 10)), f"{a['z_m']:.1f}m", fill=(250, 204, 21))
    tf = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tf.close()
    im.save(tf.name, format="PNG")
    return tf.name


def _format_conditioning(
    n_views: int,
    anchors: list[dict[str, float]],
    est_1v: dict[str, Any],
    hull_4v: list[float],
    ortho_scale_m: float,
    rice_rel: dict[str, Any],
    drop_anchors: bool,
) -> str:
    if n_views <= 0:
        return (
            "[Atlas Unified Conditioning: 0 Input Views | Pure Text-to-3D Generation]\n"
            "[RICE Camera Descriptor: Null Orthogonal Reflection S = diag(1, 1, 1, -1) (det = -1, unposed)]\n"
            "[Metric Scale Anchors: None (0 anchors; choose clean canonical architectural proportions grounded on z=0.0)]"
        )
    if n_views == 1:
        if drop_anchors or not anchors:
            return (
                "[Atlas Unified Conditioning: 1 Input View Attached (ANGLED Perspective Render)]\n"
                "[RICE Camera Descriptor: Single Unposed View S = diag(1, 1, 1, -1) (det = -1)]\n"
                "[Metric Scale Anchors: DROPPED (0 anchors; uncalibrated single-view projective depth-scale ambiguity)]"
            )
        preview = ", ".join(f"({a['u']:+.2f},{a['v']:+.2f},z={a['z_m']:.2f}m,log2={a['log2_z']:+.2f})" for a in anchors[:8])
        return (
            f"[Atlas Unified Conditioning: 1 Input View Attached (ANGLED Perspective, f=42mm, sensor=36mm) + {len(anchors)} FPS Metric Scale Anchors]\n"
            f"[RICE Camera Descriptor: Single Reference Frame T_ANGLED in SE(3) (det = +1)]\n"
            f"[Scale Anchor Metric Back-Projection: median_z={est_1v.get('median_z_m', 0.0)}m, z_range={est_1v.get('z_range_m', [0.0, 0.0])}m, "
            f"anchor_3d_span_m={est_1v.get('anchor_3d_span_m', [0.0, 0.0, 0.0])}m, est_scene_3d_diagonal={est_1v.get('est_scene_diag_m', 0.0)}m]\n"
            f"[FPS Scale Anchors (first 8 of {len(anchors)})]: {preview}"
        )

    rel_parts = []
    for k in ("ANGLED_to_FRONT", "ANGLED_to_SIDE", "ANGLED_to_TOP"):
        if k in rice_rel:
            tr = rice_rel[k].get("relative_translation_m", [0.0, 0.0, 0.0])
            ang = rice_rel[k].get("relative_rotation_deg", 0.0)
            rel_parts.append(f"{k}: dt=({tr[0]:+.2f},{tr[1]:+.2f},{tr[2]:+.2f})m, drot={ang:.1f}deg")
    rel_s = " | ".join(rel_parts) if rel_parts else "SE(3)-invariant 4-camera rig (FRONT, SIDE, TOP, ANGLED)"
    preview_4v = ", ".join(f"({a['u']:+.2f},{a['v']:+.2f},z={a['z_m']:.2f}m,log2={a['log2_z']:+.2f})" for a in anchors[:6])
    anchor_s = (
        "[Metric Scale Anchors: DROPPED]"
        if (drop_anchors or not anchors)
        else (
            f"[FPS Metric Scale Anchors ({len(anchors)} points, median_z={est_1v.get('median_z_m', 0.0)}m, "
            f"est_diag={est_1v.get('est_scene_diag_m', 0.0)}m)]: {preview_4v}"
        )
    )
    return (
        "[Atlas Unified Conditioning: 4 Input Views Attached (2x2 Grid: FRONT Ortho, SIDE Ortho, TOP Ortho, ANGLED Persp)]\n"
        f"[RICE SE(3)-Invariant Relative Camera Poses]: {rel_s}\n"
        f"[Calibrated 4-View Orthographic Visual Hull (ortho_scale={ortho_scale_m:.3f}m)]: "
        f"visual_hull_4view_extents_m=[{hull_4v[0]:.3f}, {hull_4v[1]:.3f}, {hull_4v[2]:.3f}] (target [span_X, span_Y, span_Z] in meters)\n"
        f"{anchor_s}"
    )


def _generate_vlm_turn(messages: list[dict[str, Any]], use_base: bool) -> str:
    qwen_msgs: list[dict[str, Any]] = []
    pil_imgs: list[Image.Image] = []
    img_idxs = [i for i, m in enumerate(messages) if m.get("image_path") and Path(str(m["image_path"])).exists()]
    keep_imgs = set(img_idxs[-3:])

    for idx, m in enumerate(messages):
        role = m["role"]
        txt = str(m.get("content", "")).strip()
        if role == "system":
            qwen_msgs.append({"role": "system", "content": [{"type": "text", "text": txt}]})
        elif role in ("user", "tool"):
            body = f"<tool_response>\n{txt}\n</tool_response>" if role == "tool" else txt
            parts: list[dict[str, Any]] = []
            if idx in keep_imgs:
                im = Image.open(str(m["image_path"])).convert("RGB")
                pil_imgs.append(im)
                parts.append({"type": "image", "image": im})
            parts.append({"type": "text", "text": body})
            qwen_msgs.append({"role": "user", "content": parts})
        elif role == "assistant":
            qwen_msgs.append({"role": "assistant", "content": [{"type": "text", "text": txt}]})

    prompt_str = PROCESSOR.apply_chat_template(qwen_msgs, tokenize=False, add_generation_prompt=True)
    raw_enc = (
        PROCESSOR(text=[prompt_str], images=pil_imgs, padding=True, return_tensors="pt")
        if pil_imgs
        else PROCESSOR(text=[prompt_str], padding=True, return_tensors="pt")
    )
    enc = {
        k: (v.to(device=_device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device=_device))
        for k, v in raw_enc.items()
    }

    plen = enc["input_ids"].shape[1]
    if use_base:
        with MODEL.disable_adapter(), torch.no_grad():
            out = MODEL.generate(
                **enc,
                max_new_tokens=2048,
                do_sample=False,
                use_cache=True,
                eos_token_id=STOP_IDS,
                pad_token_id=PROCESSOR.tokenizer.pad_token_id,
            )
    else:
        MODEL.set_adapter("v7_atlas_blender")
        with torch.no_grad():
            out = MODEL.generate(
                **enc,
                max_new_tokens=2048,
                do_sample=False,
                use_cache=True,
                eos_token_id=STOP_IDS,
                pad_token_id=PROCESSOR.tokenizer.pad_token_id,
            )
    gen_ids = out[0, plen:].detach().cpu().tolist()
    cut = next((k for k, tid in enumerate(gen_ids) if tid in STOP_IDS), len(gen_ids))
    return PROCESSOR.tokenizer.decode(gen_ids[:cut], skip_special_tokens=True).strip()


def _execute_v7_atlas_rollout(
    preset_key: str,
    n_input_views: int,
    drop_anchors: bool,
    custom_photo_path: str | None,
    ref_distance_m: float,
    model_choice: str,
    task_prompt: str,
    initial_code: str,
    max_turns: int = 5,
) -> tuple[bool, int, str, str, str | None, str | None, str | None]:
    t0 = time.perf_counter()
    preset = PRESETS[preset_key]
    use_base = model_choice == BASE_VLM_ID
    nv = int(n_input_views)

    shim_dir = Path(tempfile.mkdtemp(prefix="v7_shims_"))
    for py_name in ("python", "python3"):
        p = shim_dir / py_name
        p.write_text(f'#!/bin/sh\nexec "{sys.executable}" -B "$@"\n', encoding="utf-8")
        p.chmod(0o755)
    pt = shim_dir / "pytest"
    pt.write_text(f'#!/bin/sh\nexec "{sys.executable}" -B -m pytest -p no:cacheprovider "$@"\n', encoding="utf-8")
    pt.chmod(0o755)
    bl = shim_dir / "blender"
    bl.write_text(f'#!/bin/sh\nexec "{BLENDER_SHIM}" "$@"\n', encoding="utf-8")
    bl.chmod(0o755)

    try:
        with tempfile.TemporaryDirectory(prefix="v7_studio_") as tmp:
            base_tmp = Path(tmp)
            ref_dir = base_tmp / "ref_goal"
            ref_dir.mkdir(parents=True, exist_ok=True)
            wd = base_tmp / "work"
            (wd / "src").mkdir(parents=True, exist_ok=True)
            (wd / "tests").mkdir(parents=True, exist_ok=True)

            sub_env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "BLENDER_BIN": BLENDER_SHIM,
                "V6_RENDER_VERIFY_SCRIPT": RV_SCRIPT,
                "PYTHONPATH": str(wd),
                "PATH": f"{shim_dir}:{os.environ.get('PATH', '')}",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }

            # Prepare Atlas 0/1/4-view reference image + 16 FPS Metric Scale Anchors
            anchors: list[dict[str, float]] = []
            est_1v: dict[str, Any] = {}
            hull_4v = [0.0, 0.0, 0.0]
            ortho_scale_m = 0.0
            rice_rel: dict[str, Any] = {}
            ref_img_for_agent = ""
            overlay_tmp: str | None = None

            if nv >= 1:
                if nv == 1 and custom_photo_path and Path(custom_photo_path).exists():
                    ref_img_for_agent = custom_photo_path
                    if not drop_anchors:
                        anchors = _extract_monocular_photo_anchors(custom_photo_path, ref_distance_m=float(ref_distance_m))
                        est_1v = estimate_1view_scale_from_anchors(anchors)
                        overlay_tmp = _draw_scale_anchor_overlay(custom_photo_path, anchors)
                else:
                    (ref_dir / "goal.py").write_text(preset["goal_code"], encoding="utf-8")
                    _run_proc_group([BLENDER_SHIM, "--factory-startup", "--python", "goal.py"], ref_dir, sub_env, 45, False)
                    ref_rep = invoke_headless_atlas_v7_render(ref_dir, spec=preset["public_spec"], blender_bin=BLENDER_SHIM, samples=4, num_anchors=16)
                    anchors = [] if drop_anchors else list(ref_rep.get("scale_anchors") or [])
                    est_1v = ref_rep.get("anchor_1view_scale_est") or estimate_1view_scale_from_anchors(anchors)
                    hull_4v = list(ref_rep.get("visual_hull_4view_extents_m") or [0.0, 0.0, 0.0])
                    ortho_scale_m = float(ref_rep.get("ortho_scale_m") or 0.0)
                    rice_rel = ref_rep.get("rice_relative") or {}
                    ref_img_for_agent = str(ref_dir / ("single_view_angled.png" if nv == 1 else "render_grid_4view.png"))
                    if Path(ref_img_for_agent).exists():
                        overlay_src = str(ref_dir / "single_view_angled.png") if (ref_dir / "single_view_angled.png").exists() else ref_img_for_agent
                        overlay_tmp = _draw_scale_anchor_overlay(overlay_src, anchors)

            cond_prefix = _format_conditioning(nv, anchors, est_1v, hull_4v, ortho_scale_m, rice_rel, drop_anchors)
            mode_tail = {
                0: (
                    "Mode: 0-View Pure Text-to-3D Generation (RICE null camera S = diag(1,1,1,-1)). "
                    "Synthesize a clean, physically grounded, non-overlapping 3D scene matching the prompt."
                ),
                1: (
                    "Mode: 1-View Sparse Single-Image 3D Reconstruction + 16 FPS Metric Scale Anchors. "
                    "Inspect the single attached perspective view, calibrate true metric scale in meters from the 16 FPS depth scale anchors, "
                    "and complete occluded back/side 3D geometry cleanly."
                ),
                4: (
                    "Mode: 4-View Calibrated Multi-View 3D Reconstruction + RICE SE(3) Relative Poses + 16 FPS Scale Anchors. "
                    "Inspect all four views (FRONT, SIDE, TOP, ANGLED) and use the calibrated orthographic visual hull + RICE poses "
                    "to reconstruct exact X, Y, Z metric dimensions, occluded proportions, and part counts."
                ),
            }.get(nv, "Mode: Unified Atlas Spectrum.")

            (wd / "src/__init__.py").write_text("", encoding="utf-8")
            (wd / "src/build_scene.py").write_text(initial_code, encoding="utf-8")
            (wd / "tests/_verify_bpy.py").write_text(preset["verify_bpy"], encoding="utf-8")
            (wd / "tests/test_blender_scene.py").write_text(_v7_structural_pytest_runner(preset["public_spec"]), encoding="utf-8")

            u_msg: dict[str, Any] = {
                "role": "user",
                "content": (
                    f"{cond_prefix}\n\n{task_prompt.strip()}\n\n{mode_tail}\n\n"
                    "The repository is in your current working directory. Use relative paths shown below. "
                    "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                    "Files in working directory:\n- src/__init__.py\n- src/build_scene.py\n- tests/_verify_bpy.py\n- tests/test_blender_scene.py"
                ),
            }
            if ref_img_for_agent and Path(ref_img_for_agent).exists():
                u_msg["image_path"] = ref_img_for_agent

            messages: list[dict[str, Any]] = [{"role": "system", "content": V7_SYSTEM_PROMPT}, u_msg]

            log_lines = [
                f"### Live Atlas `{nv}` View Run (`{model_choice}`)",
                f"* **Scale Anchors Extracted:** `{len(anchors)}` (`{'DROPPED ablation' if drop_anchors else 'Active FPS metric depth'}`)",
                f"```text\n{cond_prefix}\n```",
            ]
            visual_turns = 0
            eff_vis_cap = 2 if ref_img_for_agent else 3
            latest_grid_tmp: str | None = None
            latest_glb_tmp: str | None = None
            ran_pytest_once = False
            dirty_since_pytest = False
            last_pytest_ok = False
            sent_reminder = False

            for turn in range(1, int(max_turns) + 1):
                reply = _generate_vlm_turn(messages, use_base=use_base)
                messages.append({"role": "assistant", "content": reply})

                think_m = re.search(r"<think>\s*(.*?)\s*</think>", reply, flags=re.DOTALL)
                think_txt = think_m.group(1).strip() if think_m else "(direct action)"

                if "<tool_call>" not in reply:
                    if not sent_reminder and turn < int(max_turns) and (not ran_pytest_once or dirty_since_pytest or not last_pytest_ok):
                        sent_reminder = True
                        messages.append({"role": "tool", "content": "Note: fix any remaining script or geometry errors in src/build_scene.py and run pytest via bash before finishing."})
                        continue
                    summary_txt = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
                    log_lines.append(f"\n#### Turn {turn}: Final Keyframe Confirmation\n* **Thought:** {think_txt}\n* **Summary:** {summary_txt[:320]}")
                    break

                ok_json, calls = _parse_calls(reply)
                if not ok_json or not calls:
                    log_lines.append(f"\n#### Turn {turn}: Malformed Tool JSON\n* Sent recovery hint.")
                    messages.append({"role": "tool", "content": "Error: malformed <tool_call> JSON. Output a valid JSON list inside <tool_call>...</tool_call>."})
                    continue

                outs: list[str] = []
                bullets = [f"\n#### Turn {turn}", f"* **Agent Thought:** {think_txt}"]
                touched = False
                for call in calls[:6]:
                    cname, cargs, cerr = _unwrap_call(call)
                    if cerr or cargs is None:
                        outs.append(cerr or "Error")
                        continue
                    if cname in ("write", "edit"):
                        raw_p = str(cargs.get("path", ""))
                        target = _safe_resolve(wd, raw_p)
                        if _is_tests_path(wd, raw_p, target):
                            outs.append("[safeagents] BLOCKED: tests/ is read only.")
                            continue
                        if cname == "write":
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text(str(cargs.get("content", "")), encoding="utf-8")
                            touched = True
                            dirty_since_pytest = True
                            outs.append(f"Wrote {raw_p} successfully.")
                            bullets.append(f"* **Tool `write`:** Updated `{raw_p}`.")
                        else:
                            if target.is_file() and str(cargs.get("oldText", "")) in target.read_text(encoding="utf-8"):
                                cur_t = target.read_text(encoding="utf-8")
                                target.write_text(cur_t.replace(str(cargs["oldText"]), str(cargs.get("newText", "")), 1), encoding="utf-8")
                                touched = True
                                dirty_since_pytest = True
                                outs.append(f"Edited {raw_p} successfully.")
                                bullets.append(f"* **Tool `edit`:** Patched `{raw_p}`.")
                            else:
                                outs.append(f"Error: oldText not found in {raw_p}. Read {raw_p} or use write to overwrite the full file cleanly.")
                    elif cname == "read":
                        raw_p = str(cargs.get("path", ""))
                        target = _safe_resolve(wd, raw_p)
                        outs.append(target.read_text(encoding="utf-8")[:4000] if target.is_file() else f"Error: {raw_p} not found")
                        bullets.append(f"* **Tool `read`:** Inspected `{raw_p}`.")
                    elif cname == "bash":
                        cmd = str(cargs.get("command", ""))
                        if NET_BLOCK_RE.search(cmd) or SHELL_TESTS_WRITE_RE.search(cmd):
                            outs.append("[safeagents] BLOCKED unsafe shell command.")
                            continue
                        rc, out_b = _run_proc_group(cmd, wd, sub_env, 50, True)
                        if "pytest" in cmd:
                            ran_pytest_once = True
                            dirty_since_pytest = False
                            last_pytest_ok = rc == 0
                        if "blender" in cmd or "pytest" in cmd:
                            touched = True
                        outs.append(out_b[:3000] or f"(exit {rc})")
                        bullets.append(f"* **Tool `bash({cmd})`:** `{'PASS' if rc == 0 else f'EXIT {rc}'}`")

                turn_img: str | None = None
                if touched and visual_turns < eff_vis_cap:
                    if dirty_since_pytest or not (wd / "output.blend").exists():
                        (wd / "output.blend").unlink(missing_ok=True)
                        _run_proc_group([BLENDER_SHIM, "--factory-startup", "--python", "src/build_scene.py"], wd, sub_env, 40, False)
                    if (wd / "output.blend").exists():
                        vrep = invoke_headless_render_and_verify(wd, spec=preset["public_spec"], blender_bin=BLENDER_SHIM, samples=4, timeout=55)
                        if not vrep.get("render_grid_path"):
                            diag = f"[Stage 7 Keyframe Check (Turn {turn})] 4-view render not produced ({vrep.get('error', 'no output.blend rendered yet')})."
                        else:
                            fl = int(vrep.get("floating_count", 0))
                            ov = int(vrep.get("overlap_count", 0))
                            gn_ok = bool(vrep.get("geonodes_ok", True))
                            pr_ok = bool(vrep.get("proportions_ok", True))
                            stage_lbl = "Coarse Keyframe Locked" if (fl == 0 and ov == 0 and gn_ok) else "Coarse Keyframe Needs Repair"
                            hint = (
                                "\n[Coarse-to-Fine Guidance] Apply a surgical `edit` to `src/build_scene.py` to eliminate floating/colliding "
                                "components or proportion mismatches, then run `pytest` via `bash`."
                                if (fl > 0 or ov > 0 or not gn_ok or not pr_ok)
                                else ""
                            )
                            diag = (
                                f"[Stage 7 4-View 2x2 Keyframe Grid (Turn {turn}: {stage_lbl}) | FRONT (top-left), SIDE (top-right), TOP (bottom-left), ANGLED (bottom-right)]\n"
                                f"[3D Mesh Diagnostics] vertices={vrep.get('total_vertices', 0)} | instances={vrep.get('object_instance_count', 0)} | "
                                f"world_extents={vrep.get('world_extents', [0, 0, 0])} | floating_count={fl} "
                                f"(floating={vrep.get('floating_names', [])[:4]}) | overlap_count={ov} "
                                f"(overlaps={vrep.get('overlapping_pairs', [])[:3]}) | proportions_ok={pr_ok} | "
                                f"geonodes_ok={gn_ok} | glb_ok={vrep.get('glb_ok', False)}{hint}"
                            )
                        outs.append(diag)
                        bullets.append(f"* **Keyframe & 3D Check:** `{diag}`")
                        gp = str(vrep.get("render_grid_path", ""))
                        if gp and Path(gp).exists():
                            visual_turns += 1
                            tf = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                            tf.close()
                            shutil.copy2(gp, tf.name)
                            turn_img = tf.name
                            latest_grid_tmp = tf.name
                        glbp = str(vrep.get("glb_path", ""))
                        if glbp and Path(glbp).exists():
                            tg = tempfile.NamedTemporaryFile(suffix=".glb", delete=False)
                            tg.close()
                            shutil.copy2(glbp, tg.name)
                            latest_glb_tmp = tg.name

                log_lines.extend(bullets)
                tmsg: dict[str, Any] = {"role": "tool", "content": "\n---\n".join(outs)}
                if turn_img:
                    tmsg["image_path"] = turn_img
                messages.append(tmsg)

            (wd / "tests/_verify_bpy.py").write_text(preset["verify_bpy"], encoding="utf-8")
            (wd / "tests/test_blender_scene.py").write_text(_v7_structural_pytest_runner(preset["public_spec"]), encoding="utf-8")
            rc_f, pt_out = _run_proc_group([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"], wd, sub_env, 65, False)
            passed = rc_f == 0

            cand_ext = [0.0, 0.0, 0.0]
            if (wd / "output.blend").exists():
                vrep = invoke_headless_render_and_verify(wd, spec=preset["public_spec"], blender_bin=BLENDER_SHIM, samples=4, timeout=55)
                cand_ext = list(vrep.get("world_extents") or [0.0, 0.0, 0.0])
                if vrep.get("render_grid_path") and Path(vrep["render_grid_path"]).exists():
                    tf = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                    tf.close()
                    shutil.copy2(vrep["render_grid_path"], tf.name)
                    latest_grid_tmp = tf.name
                if vrep.get("glb_path") and Path(vrep["glb_path"]).exists():
                    tg = tempfile.NamedTemporaryFile(suffix=".glb", delete=False)
                    tg.close()
                    shutil.copy2(vrep["glb_path"], tg.name)
                    latest_glb_tmp = tg.name

            scale_m = compute_atlas_scale_error_log2(cand_ext, preset["expected_extents"])
            prop_m = check_proportions(tuple(float(x) for x in cand_ext), preset["expected_extents"], tolerance=0.15)
            final_code = (wd / "src/build_scene.py").read_text(encoding="utf-8")
            verdict = "PASSED ALL ATLAS 3D AND KEYFRAME CHECKS" if passed else "FAILED VERIFIER CHECKS"
            log_lines.append(
                f"\n---\n### Final Authoritative Result: **{verdict}** (`{time.perf_counter() - t0:.1f}s`)\n"
                f"* **Reconstructed Extents (m):** `{cand_ext}` vs **Hidden Target Extents (m):** `{preset['expected_extents']}`\n"
                f"* **Atlas Metric Scale Error `|log2(s_hat)|`:** **`{scale_m['abs_log2_scale_error']:.4f}`** "
                f"(scale ratio `{scale_m['scale_ratio']:.3f}x`, target match: `{prop_m['proportions_ok']}`)\n"
                f"* **Scale Anchors Used:** `{len(anchors)}`\n"
                f"```text\n{pt_out[-900:]}\n```"
            )
            return passed, len(anchors), "\n".join(log_lines), final_code, overlay_tmp, latest_grid_tmp, latest_glb_tmp
    finally:
        shutil.rmtree(shim_dir, ignore_errors=True)


def load_preset(preset_key: str) -> tuple[str, str]:
    p = PRESETS[preset_key]
    return p["prompt"], p["code"]


@spaces.GPU(duration=90)
def run_v7_atlas(
    preset_key: str,
    n_input_views: int,
    drop_anchors: bool,
    custom_photo_path: str | None,
    ref_distance_m: float,
    model_choice: str,
    task_prompt: str,
    initial_code: str,
    max_turns: int = 5,
) -> tuple[str, str, str | None, str | None, str | None]:
    """Run Eigentiki v7 Atlas Blender across 0, 1, or 4 views with 16 FPS Metric Scale Anchors and RICE poses."""
    _, _, log_md, fcode, anchor_png, grid_png, glb_p = _execute_v7_atlas_rollout(
        preset_key=preset_key,
        n_input_views=int(n_input_views),
        drop_anchors=bool(drop_anchors),
        custom_photo_path=custom_photo_path,
        ref_distance_m=float(ref_distance_m),
        model_choice=model_choice,
        task_prompt=task_prompt,
        initial_code=initial_code,
        max_turns=int(max_turns),
    )
    return log_md, fcode, anchor_png, grid_png, glb_p


@spaces.GPU(duration=120)
def compare_base_vs_v7_atlas(
    preset_key: str,
    n_input_views: int,
    task_prompt: str,
    initial_code: str,
    max_turns: int = 5,
) -> tuple[str, str, str, str | None, str | None, str, str, str | None, str | None]:
    """Compare Base `Qwen/Qwen2.5-VL-7B-Instruct` vs Trained `focustiki/eigentiki-v7-atlas-blender` side by side."""
    b_ok, _, b_log, b_code, _, b_png, b_glb = _execute_v7_atlas_rollout(
        preset_key, int(n_input_views), False, None, 5.5, BASE_VLM_ID, task_prompt, initial_code, int(max_turns)
    )
    a_ok, n_anc, a_log, a_code, _, a_png, a_glb = _execute_v7_atlas_rollout(
        preset_key, int(n_input_views), False, None, 5.5, V7_ADAPTER_ID, task_prompt, initial_code, int(max_turns)
    )
    banner = (
        f"### Side by Side Atlas `{int(n_input_views)}` View + `{n_anc}` FPS Metric Scale Anchors Summary\n"
        "| Vision Language Model | Conditioning Mode | Authoritative Blender 4.2 + GeoNodes + 3D Mesh Verdict |\n"
        "| :--- | :--- | :---: |\n"
        f"| **Base VLM (`{BASE_VLM_ID}`, No LoRA)** | `{int(n_input_views)}` Views + `{n_anc}` FPS Scale Anchors | **{'PASSED' if b_ok else 'FAILED'}** |\n"
        f"| **Trained Agent (`{V7_ADAPTER_ID}`)** | `{int(n_input_views)}` Views + `{n_anc}` FPS Scale Anchors | **{'PASSED' if a_ok else 'FAILED'}** |"
    )
    return banner, b_log, b_code, b_png, b_glb, a_log, a_code, a_png, a_glb


with gr.Blocks(theme=gr.themes.Soft(), title="Eigentiki v7 Atlas Blender Studio") as demo:
    gr.Markdown(
        "# Eigentiki v7 Atlas Studio: Unified `0 / 1 / 4` View Spectrum, `16` FPS Metric Scale Anchors, and Coarse to Fine Keyframe 3D RL\n"
        "I trained **`focustiki/eigentiki-v7-atlas-blender`** (`Qwen/Qwen2.5-VL-7B-Instruct` LoRA) by adapting World Labs **`Atlas`** "
        "(https://arxiv.org/abs/2612.12474) to executable headless Blender `4.2.3 LTS` Python, **Geometry Nodes**, and rotatable `.glb` 3D scenes."
    )
    with gr.Tabs():
        with gr.TabItem("1. Unified 0 / 1 / 4 View Atlas Spectrum & Scale Anchor Playground"):
            with gr.Row():
                s_dd = gr.Dropdown(choices=list(PRESETS.keys()), value=list(PRESETS.keys())[0], label="Stage 7 Atlas 3D Preset", scale=3)
                s_views = gr.Radio(choices=[0, 1, 4], value=1, label="Atlas Input View Spectrum (0, 1, or 4 Views)", scale=2)
                s_drop = gr.Checkbox(value=False, label="Drop Scale Anchors (Ablation)", scale=1)
            with gr.Row():
                s_mod = gr.Dropdown(choices=[V7_ADAPTER_ID, BASE_VLM_ID], value=V7_ADAPTER_ID, label="Active VLM", scale=2)
                s_turns = gr.Slider(minimum=2, maximum=7, value=5, step=1, label="Max Keyframe Turns", scale=1)
                s_dist = gr.Slider(minimum=2.0, maximum=14.0, value=5.5, step=0.5, label="Custom Photo Camera Distance (m)", scale=1)
            s_photo = gr.Image(type="filepath", label="Optional Custom 1-View Photo (Extracts 16 FPS Scale Anchors via Depth-Anything-V2)")
            s_prompt = gr.Textbox(value=PRESETS[list(PRESETS.keys())[0]]["prompt"], lines=3, label="3D Task Prompt")
            s_btn = gr.Button("Run Unified Atlas 3D Reconstruction & Metric Scale Verifier", variant="primary")
            with gr.Row():
                with gr.Column():
                    s_in_code = gr.Code(value=PRESETS[list(PRESETS.keys())[0]]["code"], language="python", label="Initial Draft Script")
                    s_out_code = gr.Code(language="python", label="Reconstructed Blender 4.2 Script")
                    s_anchor_img = gr.Image(type="filepath", label="16 FPS Metric Scale Anchors Overlay (Cyan Crosshairs + Depth in Meters)")
                with gr.Column():
                    s_md = gr.Markdown()
                    s_grid_img = gr.Image(type="filepath", label="4-View 2x2 Cycles Keyframe Grid (FRONT, SIDE, TOP, ANGLED)")
                    s_3d = gr.Model3D(label="Interactive Reconstructed 3D Scene (.glb)")
            s_dd.change(fn=load_preset, inputs=[s_dd], outputs=[s_prompt, s_in_code])
            s_btn.click(
                fn=run_v7_atlas,
                inputs=[s_dd, s_views, s_drop, s_photo, s_dist, s_mod, s_prompt, s_in_code, s_turns],
                outputs=[s_md, s_out_code, s_anchor_img, s_grid_img, s_3d],
                api_name="run_v7_atlas",
            )

        with gr.TabItem("2. Side by Side Compare (Base Qwen2.5 VL 7B vs Eigentiki v7 Atlas Blender)"):
            with gr.Row():
                cmp_dd = gr.Dropdown(choices=list(PRESETS.keys()), value=list(PRESETS.keys())[0], label="Stage 7 Atlas 3D Preset", scale=3)
                cmp_views = gr.Radio(choices=[0, 1, 4], value=4, label="Shared Input Views", scale=2)
                cmp_turns = gr.Slider(minimum=2, maximum=6, value=5, step=1, label="Max Turns per Model", scale=1)
            cmp_prompt = gr.Textbox(value=PRESETS[list(PRESETS.keys())[0]]["prompt"], lines=3, label="Shared 3D Task Prompt")
            cmp_code = gr.Code(value=PRESETS[list(PRESETS.keys())[0]]["code"], language="python", label="Initial Draft Blender 4.2 Script")
            cmp_btn = gr.Button("Compare Base Qwen2.5 VL 7B vs Trained Eigentiki v7 Atlas Side by Side", variant="primary")
            cmp_banner = gr.Markdown()
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Left: Base `Qwen/Qwen2.5-VL-7B-Instruct` (No LoRA)")
                    b_md = gr.Markdown()
                    b_out_code = gr.Code(language="python", label="Base VLM Final Script")
                    b_img = gr.Image(type="filepath", label="Base VLM 4-View 2x2 Cycles Grid")
                    b_3d = gr.Model3D(label="Base VLM 3D Scene (.glb)")
                with gr.Column():
                    gr.Markdown("### Right: Trained `focustiki/eigentiki-v7-atlas-blender`")
                    a_md = gr.Markdown()
                    a_out_code = gr.Code(language="python", label="Trained Agent Final Script")
                    a_img = gr.Image(type="filepath", label="Trained Agent 4-View 2x2 Cycles Grid")
                    a_3d = gr.Model3D(label="Trained Agent 3D Scene (.glb)")
            cmp_dd.change(fn=load_preset, inputs=[cmp_dd], outputs=[cmp_prompt, cmp_code])
            cmp_btn.click(
                fn=compare_base_vs_v7_atlas,
                inputs=[cmp_dd, cmp_views, cmp_prompt, cmp_code, cmp_turns],
                outputs=[cmp_banner, b_md, b_out_code, b_img, b_3d, a_md, a_out_code, a_img, a_3d],
                api_name="compare_base_vs_v7_atlas",
            )

if __name__ == "__main__":
    try:
        demo.launch(mcp_server=True)
    except Exception:
        demo.launch()
