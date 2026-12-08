#!/usr/bin/env python3
"""Eigentiki v6 Blender VL Studio: ZeroGPU 4-View Visual Feedback, Geometry Nodes, and Multi-Object 3D Agent."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NUMBA_DISABLE_CUDA", "1")

import spaces  # Must be imported before torch / transformers / peft on ZeroGPU!

import json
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
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor, Qwen2_5_VLForConditionalGeneration

from render_and_verify import invoke_headless_render_and_verify
from run_repo_benchmark import parse_tool_calls as _parse_calls, unwrap_tool_call as _unwrap_call

BASE_VLM_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
V6_ADAPTER_ID = "focustiki/eigentiki-v6-blender-vl"
STOP_IDS = [151645, 151643]
MIN_PIXELS = 224 * 224
MAX_PIXELS = 512 * 512
LLM_ONLY_LORA_REGEX = r"^(?!.*visual).*\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"

V6_SYSTEM_PROMPT = """You are eigentiki, an expert 3D Blender 4.2 LTS and Python software engineering agent with native vision. You solve 3D graphics and coding tasks by reading files, running commands, editing scripts, inspecting 4-view rendered grids (FRONT, SIDE, TOP, ANGLED), and verifying 3D geometry.

Available tools:
- bash: Execute shell commands. Arguments: {"command": "<shell command>"}
- read: Read file contents. Arguments: {"path": "<file path>"}
- write: Create or overwrite a file. Arguments: {"path": "<file path>", "content": "<file content>"}
- edit: Replace exact text in a file. Arguments: {"path": "<file path>", "oldText": "<exact text>", "newText": "<replacement>"}

Blender 4.2 LTS & Visual Refinement Rules:
- For Geometry Nodes, create sockets with `node_group.interface.new_socket(name=..., in_out='INPUT'|'OUTPUT', socket_type=...)` (never `inputs.new`).
- Use `CYCLES` CPU in headless mode and modern Blender 4.2 `Principled BSDF` socket names.
- When a 4-view render grid (`FRONT`, `SIDE`, `TOP`, `ANGLED`) and 3D mesh report (`floating_count`, `overlap_count`, `world_extents`) appear in `<tool_response>`, inspect all four views carefully to fix floating parts, colliding walls, or wrong proportions before finishing.

Before acting, reason concisely (2 to 4 sentences) inside <think>...</think> tags. To call tools, output a valid JSON list inside <tool_call>...</tool_call> tags. Wait for each <tool_response> before continuing."""


def _ensure_headless_blender_42() -> str:
    install_dir = Path("/tmp/blender-4.2.3-linux")
    real_bin = install_dir / "blender"
    shim_bin = Path("/tmp/blender42_v6_shim")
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

_peft_cfg = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.0,
    bias="none",
    target_modules=LLM_ONLY_LORA_REGEX,
    exclude_modules=r".*visual.*",
    task_type="CAUSAL_LM",
)
MODEL = get_peft_model(_base_vlm, _peft_cfg, adapter_name="v6_blender_vl")
_raw_sd = load_file(hf_hub_download(repo_id=V6_ADAPTER_ID, filename="adapter_model.safetensors"), device="cpu")
_model_keys = {n for n, _ in MODEL.named_parameters()}
_has_lang_mod = any(".language_model.layers." in k for k in _model_keys)
_remapped_sd: dict[str, torch.Tensor] = {}
for _k, _v in _raw_sd.items():
    if not _has_lang_mod and ".language_model.layers." in _k:
        _k = _k.replace(".language_model.layers.", ".layers.")
    elif _has_lang_mod and ".language_model.layers." not in _k and ".model.layers." in _k:
        _k = _k.replace(".model.layers.", ".model.language_model.layers.")
    _remapped_sd[_k] = _v
set_peft_model_state_dict(MODEL, _remapped_sd, adapter_name="v6_blender_vl")
MODEL.set_adapter("v6_blender_vl")
_lora_b_norm = sum(float(p.detach().float().abs().sum().item()) for n, p in MODEL.named_parameters() if "lora_B" in n)
if _lora_b_norm <= 1e-4:
    raise RuntimeError(f"Loaded LoRA adapter {V6_ADAPTER_ID} has zero lora_B norm ({_lora_b_norm})!")
print(f"[eigentiki-v6-studio] Loaded {V6_ADAPTER_ID} cleanly on CPU->ZeroGPU (lora_B L1 norm = {_lora_b_norm:.2f})", flush=True)
MODEL.eval()
MODEL.to(_device)


def _v6_pytest_runner(spec: dict[str, Any]) -> str:
    spec_lit = repr(json.dumps(spec))
    return (
        "import os, shutil, subprocess\n\n"
        "def test_v6_scene():\n"
        "    b = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
        "    p = subprocess.run([b, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
        "    assert p.returncode == 0 and os.path.exists('output.blend'), f'build failed:\\n{p.stdout}\\n{p.stderr}'\n"
        "    v = subprocess.run([b, '--background', 'output.blend', '--factory-startup', '--python', 'tests/_verify_bpy.py'], capture_output=True, text=True, timeout=45)\n"
        "    assert v.returncode == 0 and 'BLENDER_V6_TASK_OK' in v.stdout, f'verify failed:\\n{v.stdout}\\n{v.stderr}'\n"
        f"    open('_v6_spec.json', 'w').write({spec_lit})\n"
        "    rv = subprocess.run([b, '--background', 'output.blend', '--factory-startup', '--python', os.environ['V6_RENDER_VERIFY_SCRIPT'], '--', '--spec-json', '_v6_spec.json', '--out-dir', '.', '--samples', '4'], capture_output=True, text=True, timeout=65)\n"
        "    assert rv.returncode == 0 and 'BLENDER_V6_VERIFY_OK' in rv.stdout, f'3D mesh verify failed:\\n{rv.stdout}\\n{rv.stderr}'\n"
    )


PRESETS: dict[str, dict[str, Any]] = {
    "1. Blender 4.2 Geometry Nodes Colonnade Array (InstanceOnPoints)": {
        "v6_spec": {
            "check_grounding": True,
            "ground_z": 0.0,
            "check_overlaps": True,
            "require_geonodes_modifier": True,
            "required_geonodes": ["GeometryNodeMeshLine", "GeometryNodeInstanceOnPoints"],
            "expected_extents": [5.4, 0.6, 2.2],
            "proportion_tolerance": 0.08,
        },
        "prompt": (
            "Fix the Blender 4.2 Geometry Nodes modifier on object 'colonnade_demo' in src/build_scene.py. "
            "Use GeometryNodeTree with ng.interface.new_socket('Geometry', in_out='INPUT'/'OUTPUT', socket_type='NodeSocketGeometry'), "
            "create a GeometryNodeMeshLine with Count=4 starting at (0, 0, 1.1) with Offset=(1.6, 0, 0), and wire "
            "GeometryNodeInstanceOnPoints using a GeometryNodeMeshCube of Size=(0.6, 0.6, 2.2) so all 4 pillars touch z=0.0 "
            "without overlapping and span (5.4, 0.6, 2.2). Save output.blend and verify with pytest."
        ),
        "code": (
            "import bpy\n\n"
            "def build():\n"
            "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            "    mesh = bpy.data.meshes.new('CarrierMesh')\n"
            "    obj = bpy.data.objects.new('colonnade_demo', mesh)\n"
            "    bpy.context.scene.collection.objects.link(obj)\n"
            "    mod = obj.modifiers.new(name='GeoColonnade', type='NODES')\n"
            "    ng = bpy.data.node_groups.new('ColonnadeTree', 'GeometryNodeTree')\n"
            "    mod.node_group = ng\n"
            "    ng.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')\n"
            "    ng.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')\n"
            "    out_node = ng.nodes.new('NodeGroupOutput')\n"
            "    # Bug: MeshLine and InstanceOnPoints nodes are missing, so 0 pillar instances are generated\n"
            "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
            "if __name__ == '__main__':\n"
            "    build()\n"
        ),
        "verify_bpy": (
            "import bpy\n"
            "obj = bpy.data.objects.get('colonnade_demo')\n"
            "assert obj is not None, 'Missing colonnade_demo'\n"
            "mods = [m for m in obj.modifiers if m.type == 'NODES' and m.node_group is not None]\n"
            "assert len(mods) >= 1, 'Missing Geometry Nodes modifier'\n"
            "ntypes = {n.bl_idname for n in mods[0].node_group.nodes}\n"
            "assert 'GeometryNodeMeshLine' in ntypes and 'GeometryNodeInstanceOnPoints' in ntypes\n"
            "dg = bpy.context.evaluated_depsgraph_get()\n"
            "xs, ys, zs = [], [], []\n"
            "inst_cnt = 0\n"
            "for inst in dg.object_instances:\n"
            "    o = inst.object\n"
            "    if o is None or o.type != 'MESH':\n"
            "        continue\n"
            "    m = o.to_mesh(preserve_all_data_layers=True, depsgraph=dg)\n"
            "    owner = o\n"
            "    if (m is None or len(m.vertices) == 0) and getattr(o, 'data', None) is not None and len(o.data.vertices) > 0:\n"
            "        if m is not None:\n"
            "            o.to_mesh_clear()\n"
            "        m = o.data\n"
            "        owner = None\n"
            "    if m and len(m.vertices) > 0:\n"
            "        inst_cnt += 1\n"
            "        mw = inst.matrix_world\n"
            "        for v in m.vertices:\n"
            "            wv = mw @ v.co\n"
            "            xs.append(wv.x); ys.append(wv.y); zs.append(wv.z)\n"
            "    if owner is not None:\n"
            "        owner.to_mesh_clear()\n"
            "assert inst_cnt == 4, f'Expected 4 instances, got {inst_cnt}'\n"
            "assert abs(min(zs) - 0.0) < 0.03, f'Pillars not grounded at z=0: min_z={min(zs)}'\n"
            "assert abs((max(xs) - min(xs)) - 5.4) < 0.08\n"
            "assert abs((max(zs) - min(zs)) - 2.2) < 0.08\n"
            "print('BLENDER_V6_TASK_OK')\n"
        ),
    },
    "2. Multi Object Table & Vase Grounding (Ground BFS 0 Floating Check)": {
        "v6_spec": {
            "check_grounding": True,
            "ground_z": 0.0,
            "check_overlaps": True,
            "expected_extents": [2.0, 1.2, 1.32],
            "proportion_tolerance": 0.08,
        },
        "prompt": (
            "Fix the multi-object table assembly in src/build_scene.py ('TableTop_demo', four legs 'Leg_0..3_demo', "
            "and centerpiece 'CenterVase_demo'). Currently the legs float above z=0.0 and 'CenterVase_demo' floats "
            "above the tabletop. Ground all four legs of height 0.8 on z=0.0 at corners (+-0.93, +-0.53), place "
            "'TableTop_demo' (2.0 x 1.2 x 0.12) flush on top of the legs, and rest 'CenterVase_demo' (height 0.40) "
            "flush on top of 'TableTop_demo' with zero floating parts and zero overlaps (total height 1.32). Save output.blend and run pytest."
        ),
        "code": (
            "import bpy\nimport bmesh\n\n"
            "def add_box(name, sx, sy, sz, loc):\n"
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
            "    # Bug: legs float 0.45m above z=0.0, and CenterVase floats above the tabletop!\n"
            "    for i, (cx, cy) in enumerate([(-0.93, -0.53), (0.93, -0.53), (-0.93, 0.53), (0.93, 0.53)]):\n"
            "        add_box(f'Leg_{i}_demo', 0.14, 0.14, 0.80, (cx, cy, 0.85))\n"
            "    add_box('TableTop_demo', 2.0, 1.2, 0.12, (0.0, 0.0, 1.31))\n"
            "    add_box('CenterVase_demo', 0.28, 0.28, 0.40, (0.0, 0.0, 2.17))\n"
            "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
            "if __name__ == '__main__':\n"
            "    build()\n"
        ),
        "verify_bpy": (
            "import bpy\n"
            "top = bpy.data.objects.get('TableTop_demo'); vase = bpy.data.objects.get('CenterVase_demo')\n"
            "assert top is not None and vase is not None\n"
            "for i in range(4):\n"
            "    leg = bpy.data.objects.get(f'Leg_{i}_demo')\n"
            "    zs = [(leg.matrix_world @ v.co).z for v in leg.data.vertices]\n"
            "    assert abs(min(zs) - 0.0) < 0.02 and abs(max(zs) - 0.80) < 0.02\n"
            "vzs = [(vase.matrix_world @ v.co).z for v in vase.data.vertices]\n"
            "assert abs(min(vzs) - 0.92) < 0.02 and abs(max(vzs) - 1.32) < 0.02\n"
            "print('BLENDER_V6_TASK_OK')\n"
        ),
    },
    "3. Architectural L Corner Courtyard Walls (Inward Shrunk BVH 0 Overlap Check)": {
        "v6_spec": {
            "check_grounding": True,
            "ground_z": 0.0,
            "check_overlaps": True,
            "expected_extents": [4.0, 3.2, 2.4],
            "proportion_tolerance": 0.08,
        },
        "prompt": (
            "Fix the architectural L-corner courtyard in src/build_scene.py ('Floor_demo', 'NorthWall_demo', "
            "'WestWall_demo', and 'Pedestal_demo'). Currently 'WestWall_demo' collides through 'NorthWall_demo' at "
            "the northwest corner and sinks into 'Floor_demo'. Keep 'Floor_demo' (4.0 x 3.2 x 0.20) grounded on z=0.0, "
            "place 'NorthWall_demo' (4.0 x 0.20 x 2.2) at (0.0, 1.5, 1.3), trim and position 'WestWall_demo' "
            "(0.20 x 3.0 x 2.2) at (-1.9, -0.1, 1.3) so the L-corner meets flush with zero wall overlap, and rest "
            "'Pedestal_demo' (0.6 x 0.6 x 0.9) on top of the floor at z=0.65. Save output.blend and run pytest."
        ),
        "code": (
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
            "    add_slab('Floor_demo', 4.0, 3.2, 0.20, (0.0, 0.0, 0.10))\n"
            "    add_slab('NorthWall_demo', 4.0, 0.20, 2.2, (0.0, 1.5, 1.3))\n"
            "    # Bug: WestWall uses 3.8m length and z=1.1, colliding right through NorthWall and Floor!\n"
            "    add_slab('WestWall_demo', 0.20, 3.8, 2.2, (-1.9, 0.0, 1.1))\n"
            "    add_slab('Pedestal_demo', 0.6, 0.6, 0.9, (0.0, 0.0, 0.65))\n"
            "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
            "if __name__ == '__main__':\n"
            "    build()\n"
        ),
        "verify_bpy": (
            "import bpy\n"
            "nw = bpy.data.objects.get('NorthWall_demo'); ww = bpy.data.objects.get('WestWall_demo')\n"
            "assert nw and ww\n"
            "ww_ys = [(ww.matrix_world @ v.co).y for v in ww.data.vertices]\n"
            "ww_zs = [(ww.matrix_world @ v.co).z for v in ww.data.vertices]\n"
            "nw_ys = [(nw.matrix_world @ v.co).y for v in nw.data.vertices]\n"
            "assert abs(min(ww_zs) - 0.20) < 0.02 and max(ww_ys) <= min(nw_ys) + 0.02\n"
            "print('BLENDER_V6_TASK_OK')\n"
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
        MODEL.set_adapter("v6_blender_vl")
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


def _execute_v6_rollout(
    preset_key: str,
    model_choice: str,
    task_prompt: str,
    initial_code: str,
    max_turns: int = 6,
) -> tuple[bool, str, str, str | None, str | None]:
    t0 = time.perf_counter()
    preset = PRESETS[preset_key]
    use_base = model_choice == BASE_VLM_ID
    shim_dir = Path(tempfile.mkdtemp(prefix="v6_shims_"))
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
        with tempfile.TemporaryDirectory(prefix="v6_studio_") as tmp:
            wd = Path(tmp)
            (wd / "src").mkdir(parents=True, exist_ok=True)
            (wd / "tests").mkdir(parents=True, exist_ok=True)
            (wd / "src/__init__.py").write_text("", encoding="utf-8")
            (wd / "src/build_scene.py").write_text(initial_code, encoding="utf-8")
            (wd / "tests/_verify_bpy.py").write_text(preset["verify_bpy"], encoding="utf-8")
            (wd / "tests/test_blender_scene.py").write_text(_v6_pytest_runner(preset["v6_spec"]), encoding="utf-8")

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

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": V6_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        task_prompt.strip()
                        + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                        "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                        "Files in working directory:\n- src/__init__.py\n- src/build_scene.py\n- tests/_verify_bpy.py\n- tests/test_blender_scene.py"
                    ),
                },
            ]

            log_lines = [
                f"### Live 4 View Visual Run (`{model_choice}`)",
                "* **Capabilities:** `512x512` `2x2` Cycles 4 view inspection (`FRONT`, `SIDE`, `TOP`, `ANGLED`) + Ground BFS + Shrunk BVH 3D checks.",
            ]
            visual_turns = 0
            latest_grid_tmp: str | None = None
            latest_glb_tmp: str | None = None
            ran_pytest_once = False
            sent_reminder = False

            for turn in range(1, int(max_turns) + 1):
                reply = _generate_vlm_turn(messages, use_base=use_base)
                messages.append({"role": "assistant", "content": reply})

                think_m = re.search(r"<think>\s*(.*?)\s*</think>", reply, flags=re.DOTALL)
                think_txt = think_m.group(1).strip() if think_m else "(direct action)"

                if "<tool_call>" not in reply:
                    if not sent_reminder and turn < int(max_turns) and not ran_pytest_once:
                        sent_reminder = True
                        messages.append({"role": "tool", "content": "Note: output valid JSON inside <tool_call>...</tool_call> to edit src/build_scene.py and run pytest."})
                        continue
                    summary_txt = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
                    log_lines.append(f"\n#### Turn {turn}: Final Visual Confirmation\n* **Thought:** {think_txt}\n* **Summary:** {summary_txt[:320]}")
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
                            bullets.append(f"* **Safety Guard:** Blocked `{cname}({raw_p})`.")
                            continue
                        if cname == "write":
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text(str(cargs.get("content", "")), encoding="utf-8")
                            touched = True
                            outs.append(f"Wrote {raw_p} successfully.")
                            bullets.append(f"* **Tool `write`:** Updated `{raw_p}`.")
                        else:
                            if target.is_file() and str(cargs.get("oldText", "")) in target.read_text(encoding="utf-8"):
                                cur_t = target.read_text(encoding="utf-8")
                                target.write_text(cur_t.replace(str(cargs["oldText"]), str(cargs.get("newText", "")), 1), encoding="utf-8")
                                touched = True
                                outs.append(f"Edited {raw_p} successfully.")
                                bullets.append(f"* **Tool `edit`:** Patched `{raw_p}`.")
                            else:
                                outs.append(f"Error: oldText not found in {raw_p}.")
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
                        if "blender" in cmd or "pytest" in cmd:
                            touched = True
                        outs.append(out_b[:3000] or f"(exit {rc})")
                        bullets.append(f"* **Tool `bash({cmd})`:** `{'PASS' if rc == 0 else f'EXIT {rc}'}`")

                turn_img: str | None = None
                if touched and visual_turns < 3:
                    if not (wd / "output.blend").exists():
                        _run_proc_group([BLENDER_SHIM, "--factory-startup", "--python", "src/build_scene.py"], wd, sub_env, 40, False)
                    if (wd / "output.blend").exists():
                        vrep = invoke_headless_render_and_verify(wd, spec=preset["v6_spec"], blender_bin=BLENDER_SHIM, samples=4, timeout=55)
                        if not vrep.get("render_grid_path"):
                            diag = f"[Stage 6 3D Check] 4-view render not produced ({vrep.get('error', 'zero vertices')})."
                        else:
                            diag = (
                                "[Stage 6 4-View 2x2 Render Grid Attached: FRONT (top-left), SIDE (top-right), TOP (bottom-left), ANGLED (bottom-right)]\n"
                                f"[3D Mesh Diagnostics] vertices={vrep.get('total_vertices', 0)} | instances={vrep.get('object_instance_count', 0)} | "
                                f"world_extents={vrep.get('world_extents', [])} | floating_count={vrep.get('floating_count', 0)} | "
                                f"overlap_count={vrep.get('overlap_count', 0)} | proportions_ok={vrep.get('proportions_ok', True)} | "
                                f"geonodes_ok={vrep.get('geonodes_ok', True)} | glb_ok={vrep.get('glb_ok', False)}"
                            )
                        outs.append(diag)
                        bullets.append(f"* **4 View Visual & 3D Check:** `{diag}`")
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
            (wd / "tests/test_blender_scene.py").write_text(_v6_pytest_runner(preset["v6_spec"]), encoding="utf-8")
            rc_f, pt_out = _run_proc_group([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"], wd, sub_env, 65, False)
            passed = rc_f == 0
            if (wd / "output.blend").exists():
                vrep = invoke_headless_render_and_verify(wd, spec=preset["v6_spec"], blender_bin=BLENDER_SHIM, samples=4, timeout=55)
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

            final_code = (wd / "src/build_scene.py").read_text(encoding="utf-8")
            verdict = "PASSED ALL 4 VIEW AND 3D MESH CHECKS" if passed else "FAILED VERIFIER CHECKS"
            log_lines.append(f"\n---\n### Final Authoritative Result: **{verdict}** (`{time.perf_counter() - t0:.1f}s`)\n```text\n{pt_out[-900:]}\n```")
            return passed, "\n".join(log_lines), final_code, latest_grid_tmp, latest_glb_tmp
    finally:
        shutil.rmtree(shim_dir, ignore_errors=True)


def load_preset(preset_key: str) -> tuple[str, str]:
    p = PRESETS[preset_key]
    return p["prompt"], p["code"]


@spaces.GPU(duration=90)
def run_v6_single(
    preset_key: str,
    model_choice: str,
    task_prompt: str,
    initial_code: str,
    max_turns: int = 6,
) -> tuple[str, str, str | None, str | None]:
    """Run Eigentiki v6 Blender VL or Base Qwen2.5-VL-7B with 4-view visual feedback and 3D mesh verification."""
    _, log_md, fcode, grid_png, glb_p = _execute_v6_rollout(preset_key, model_choice, task_prompt, initial_code, max_turns)
    return log_md, fcode, grid_png, glb_p


@spaces.GPU(duration=120)
def compare_base_vs_v6_vl(
    preset_key: str,
    task_prompt: str,
    initial_code: str,
    max_turns: int = 5,
) -> tuple[str, str, str, str | None, str | None, str, str, str | None, str | None]:
    """Compare Base `Qwen/Qwen2.5-VL-7B-Instruct` vs Trained `focustiki/eigentiki-v6-blender-vl` side by side."""
    b_ok, b_log, b_code, b_png, b_glb = _execute_v6_rollout(preset_key, BASE_VLM_ID, task_prompt, initial_code, max_turns)
    a_ok, a_log, a_code, a_png, a_glb = _execute_v6_rollout(preset_key, V6_ADAPTER_ID, task_prompt, initial_code, max_turns)
    banner = (
        "### Side by Side 4 View Visual + 3D Geometry Verifier Summary\n"
        "| Vision Language Model | 4 View Feedback | Authoritative Blender 4.2 + GeoNodes + 3D Mesh Verdict |\n"
        "| :--- | :--- | :---: |\n"
        f"| **Base VLM (`{BASE_VLM_ID}`, No LoRA)** | `512x512` 2x2 Cycles Grid | **{'PASSED' if b_ok else 'FAILED'}** |\n"
        f"| **Trained Agent (`{V6_ADAPTER_ID}`)** | `512x512` 2x2 Cycles Grid | **{'PASSED' if a_ok else 'FAILED'}** |"
    )
    return banner, b_log, b_code, b_png, b_glb, a_log, a_code, a_png, a_glb


with gr.Blocks(theme=gr.themes.Soft(), title="Eigentiki v6 Blender VL Studio") as demo:
    gr.Markdown(
        "# Eigentiki v6 Studio: 4 View Visual Feedback, Geometry Nodes, and Multi Object 3D RL Agent\n"
        "I trained **`focustiki/eigentiki-v6-blender-vl`** on **`Qwen/Qwen2.5-VL-7B-Instruct`** so my agent inspects "
        "four camera angles (`FRONT`, `SIDE`, `TOP`, `ANGLED`), checks 3D mesh grounding (`0` floating parts) and wall collisions "
        "(`0` overlaps), builds Blender `4.2` **Geometry Nodes**, and exports rotatable `.glb` 3D scenes."
    )
    with gr.Tabs():
        with gr.TabItem("1. Side by Side Compare (Base Qwen2.5 VL 7B vs Eigentiki v6 Blender VL)"):
            with gr.Row():
                cmp_dd = gr.Dropdown(choices=list(PRESETS.keys()), value=list(PRESETS.keys())[0], label="Stage 6 3D Preset", scale=4)
                cmp_turns = gr.Slider(minimum=2, maximum=6, value=5, step=1, label="Max Turns per Model", scale=1)
            cmp_prompt = gr.Textbox(value=PRESETS[list(PRESETS.keys())[0]]["prompt"], lines=3, label="Shared 3D Task Prompt")
            cmp_code = gr.Code(value=PRESETS[list(PRESETS.keys())[0]]["code"], language="python", label="Initial Buggy Blender 4.2 Script")
            cmp_btn = gr.Button("Compare Base Qwen2.5 VL 7B vs Trained Eigentiki v6 Side by Side", variant="primary")
            cmp_banner = gr.Markdown()
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Left: Base `Qwen/Qwen2.5-VL-7B-Instruct` (No LoRA)")
                    b_md = gr.Markdown()
                    b_out_code = gr.Code(language="python", label="Base VLM Final Script")
                    b_img = gr.Image(type="filepath", label="Base VLM 4-View 2x2 Cycles Grid (512x512)")
                    b_3d = gr.Model3D(label="Base VLM 3D Scene (.glb)")
                with gr.Column():
                    gr.Markdown("### Right: Trained `focustiki/eigentiki-v6-blender-vl`")
                    a_md = gr.Markdown()
                    a_out_code = gr.Code(language="python", label="Trained Agent Final Script")
                    a_img = gr.Image(type="filepath", label="Trained Agent 4-View 2x2 Cycles Grid (512x512)")
                    a_3d = gr.Model3D(label="Trained Agent 3D Scene (.glb)")
            cmp_dd.change(fn=load_preset, inputs=[cmp_dd], outputs=[cmp_prompt, cmp_code])
            cmp_btn.click(
                fn=compare_base_vs_v6_vl,
                inputs=[cmp_dd, cmp_prompt, cmp_code, cmp_turns],
                outputs=[cmp_banner, b_md, b_out_code, b_img, b_3d, a_md, a_out_code, a_img, a_3d],
                api_name="compare_base_vs_v6_vl",
            )

        with gr.TabItem("2. Single Model 4 View Visual Playground"):
            with gr.Row():
                s_dd = gr.Dropdown(choices=list(PRESETS.keys()), value=list(PRESETS.keys())[0], label="Stage 6 3D Preset", scale=3)
                s_mod = gr.Dropdown(choices=[V6_ADAPTER_ID, BASE_VLM_ID], value=V6_ADAPTER_ID, label="Active VLM", scale=2)
                s_turns = gr.Slider(minimum=2, maximum=8, value=6, step=1, label="Max Tool Turns", scale=1)
            s_prompt = gr.Textbox(value=PRESETS[list(PRESETS.keys())[0]]["prompt"], lines=3, label="3D Task Prompt")
            s_btn = gr.Button("Run 4 View Visual Build and 3D Verifier", variant="primary")
            with gr.Row():
                with gr.Column():
                    s_in_code = gr.Code(value=PRESETS[list(PRESETS.keys())[0]]["code"], language="python", label="Initial Script")
                    s_out_code = gr.Code(language="python", label="Repaired Script")
                with gr.Column():
                    s_md = gr.Markdown()
                    s_img = gr.Image(type="filepath", label="4-View 2x2 Cycles Grid (FRONT, SIDE, TOP, ANGLED)")
                    s_3d = gr.Model3D(label="Interactive 3D Scene (.glb)")
            s_dd.change(fn=load_preset, inputs=[s_dd], outputs=[s_prompt, s_in_code])
            s_btn.click(
                fn=run_v6_single,
                inputs=[s_dd, s_mod, s_prompt, s_in_code, s_turns],
                outputs=[s_md, s_out_code, s_img, s_3d],
                api_name="run_v6_single",
            )

if __name__ == "__main__":
    try:
        demo.launch(mcp_server=True)
    except Exception:
        demo.launch()
