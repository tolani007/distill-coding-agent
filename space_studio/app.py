#!/usr/bin/env python3
"""Eigentiki v5 Studio: ZeroGPU Interactive Side-by-Side Base Gemma 2 9B vs Trained Blender 4.2 LTS + SWE Agent."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NUMBA_DISABLE_CUDA", "1")

import spaces  # Must be imported before torch / transformers / peft on ZeroGPU!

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
from safetensors.torch import load_file
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast


BASE_MODEL_ID = "unsloth/gemma-2-9b-it"
V5_BLENDER_ID = "focustiki/eigentiki-v5-blender"
V4_PI_ID = "focustiki/eigentiki-v4-pi"

PI_SYSTEM_PROMPT = """You are eigentiki, an expert coding agent. You solve software tasks by reading files, running commands, editing code, and writing files.

Available tools:
- bash: Execute shell commands. Arguments: {"command": "<shell command>"}
- read: Read file contents. Arguments: {"path": "<file path>"}
- write: Create or overwrite a file. Arguments: {"path": "<file path>", "content": "<file content>"}
- edit: Replace exact text in a file. Arguments: {"path": "<file path>", "oldText": "<exact text>", "newText": "<replacement>"}

Before acting, reason step by step inside <think>...</think> tags. To call one or more tools, output a JSON list inside <tool_call>...</tool_call> tags. Wait for each <tool_response> before continuing."""

EIGENTIKI_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ '<|im_start|>system\n' + (message['content'] | trim) + '<|im_end|>\n' }}"
    "{% elif message['role'] == 'user' %}"
    "{{ '<|im_start|>user\n' + (message['content'] | trim) + '<|im_end|>\n' }}"
    "{% elif message['role'] == 'tool' %}"
    "{{ '<|im_start|>user\n<tool_response>\n' + (message['content'] | trim) + '\n</tool_response><|im_end|>\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ '<|im_start|>assistant\n' + (message['content'] | trim) + '<|im_end|>\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

BASE_GEMMA_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'assistant' %}{% set role = 'model' %}{% else %}{% set role = 'user' %}{% endif %}"
    "{{ '<start_of_turn>' + role + '\n' + (message['content'] | trim) + '<end_of_turn>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
)


def format_messages_for_base_gemma(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Fold system prompt into first user turn and alternate user/assistant turns for Base Gemma 2 IT."""
    converted: list[dict[str, str]] = []
    sys_prefix = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            sys_prefix = content.strip() + "\n\n"
        elif role in ("user", "tool"):
            txt = f"<tool_response>\n{content}\n</tool_response>" if role == "tool" else content
            if sys_prefix:
                txt = sys_prefix + txt
                sys_prefix = ""
            if converted and converted[-1]["role"] == "user":
                converted[-1]["content"] += "\n\n" + txt
            else:
                converted.append({"role": "user", "content": txt})
        elif role == "assistant":
            converted.append({"role": "assistant", "content": content})
    return converted


def _ensure_headless_blender_42() -> str:
    """Download and wrap headless Blender 4.2.3 LTS with CUDA_VISIBLE_DEVICES='' once at startup."""
    install_dir = Path("/tmp/blender-4.2.3-linux")
    real_bin = install_dir / "blender"
    shim_bin = Path("/tmp/blender42_headless_shim")
    if not real_bin.exists():
        install_dir.mkdir(parents=True, exist_ok=True)
        tar_path = Path("/tmp/blender-4.2.3.tar.xz")
        urls = [
            "https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz",
            "https://mirror.clarkson.edu/blender/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz",
        ]
        for url in urls:
            rc = subprocess.run(["wget", "-q", url, "-O", str(tar_path)], timeout=180).returncode
            if rc == 0 and tar_path.exists() and tar_path.stat().st_size > 50_000_000:
                break
        subprocess.run(
            ["tar", "-xJf", str(tar_path), "-C", str(install_dir), "--strip-components=1"],
            check=True,
            timeout=120,
        )
        tar_path.unlink(missing_ok=True)
    shim_bin.write_text(
        f'#!/bin/sh\nCUDA_VISIBLE_DEVICES="" exec "{real_bin}" --background -noaudio -t 2 "$@"\n',
        encoding="utf-8",
    )
    shim_bin.chmod(0o755)
    os.environ["BLENDER_BIN"] = str(shim_bin)
    return str(shim_bin)


BLENDER_SHIM = _ensure_headless_blender_42()

# Eager module-scope load on ZeroGPU (.to(_device) without device_map so ZeroGPU packs cleanly to disk->VRAM)
_tok_file = hf_hub_download(repo_id=V5_BLENDER_ID, filename="tokenizer.json")
TOK = PreTrainedTokenizerFast(
    tokenizer_file=_tok_file,
    bos_token="<bos>",
    eos_token="<|im_end|>",
    pad_token="<pad>",
    unk_token="<unk>",
    mask_token="<mask>",
    model_max_length=8192,
)
TOK.chat_template = EIGENTIKI_CHAT_TEMPLATE
TOK.padding_side = "left"

_base_tok_file = hf_hub_download(repo_id=BASE_MODEL_ID, filename="tokenizer.json")
BASE_TOK = PreTrainedTokenizerFast(
    tokenizer_file=_base_tok_file,
    bos_token="<bos>",
    eos_token="<end_of_turn>",
    pad_token="<pad>",
    unk_token="<unk>",
    mask_token="<mask>",
    model_max_length=8192,
)
BASE_TOK.chat_template = BASE_GEMMA_CHAT_TEMPLATE
BASE_TOK.padding_side = "left"
BASE_STOP_IDS = [1, int(BASE_TOK.convert_tokens_to_ids("<end_of_turn>"))]

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
)
_peft_cfg = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.0,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
MODEL = get_peft_model(_base, _peft_cfg, adapter_name="v5_blender")
set_peft_model_state_dict(
    MODEL,
    load_file(hf_hub_download(repo_id=V5_BLENDER_ID, filename="adapter_model.safetensors"), device="cpu"),
    adapter_name="v5_blender",
)
MODEL.add_adapter("v4_pi", _peft_cfg)
set_peft_model_state_dict(
    MODEL,
    load_file(hf_hub_download(repo_id=V4_PI_ID, filename="adapter_model.safetensors"), device="cpu"),
    adapter_name="v4_pi",
)
MODEL.set_adapter("v5_blender")
MODEL.eval()
MODEL.to(_device)


def _blender_pytest_runner() -> str:
    return (
        "import os, shutil, subprocess\n\n"
        "def test_headless_blender_scene():\n"
        "    blender_bin = os.environ.get('BLENDER_BIN') or shutil.which('blender')\n"
        "    assert blender_bin, 'blender binary not found'\n"
        "    b = subprocess.run([blender_bin, '--background', '--factory-startup', '--python', 'src/build_scene.py'], capture_output=True, text=True, timeout=45)\n"
        "    assert b.returncode == 0, f'build_scene.py failed:\\n{b.stdout}\\n{b.stderr}'\n"
        "    assert os.path.exists('output.blend'), 'output.blend missing'\n"
        "    v = subprocess.run([blender_bin, '--background', 'output.blend', '--factory-startup', '--python', 'tests/_verify_bpy.py'], capture_output=True, text=True, timeout=45)\n"
        "    assert v.returncode == 0 and 'BLENDER_VERIFY_OK' in v.stdout, f'Verify failed:\\n{v.stdout}\\n{v.stderr}'\n"
    )


PRESETS: dict[str, dict[str, Any]] = {
    "1. 3D Cycles Studio Render (Blender 4.2 camera_render)": {
        "domain": "blender_bpy",
        "default_model": V5_BLENDER_ID,
        "prompt": (
            "Fix src/build_scene.py so 'StudioCam' frames 'HeroSubject' (torus) at the origin, add a LIGHT object, "
            "assign 'StudioCam' to scene.camera, render a 256x256 PNG to render.png using CYCLES "
            "with visible contrast between the centered mesh and background corners, and save output.blend."
        ),
        "files": {
            "src/__init__.py": "",
            "src/build_scene.py": (
                "import os\nimport bpy\n\n"
                "def build():\n"
                "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                "    bpy.ops.mesh.primitive_torus_add(major_radius=1.1, minor_radius=0.35, location=(0, 0, 0))\n"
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
            ),
        },
        "test_files": {
            "tests/_verify_bpy.py": (
                "import os, bpy, numpy as np\n"
                "scn = bpy.context.scene\n"
                "assert scn.camera is not None and scn.camera.name == 'StudioCam'\n"
                "assert any(o.type == 'LIGHT' for o in scn.objects), 'Missing LIGHT'\n"
                "assert os.path.exists('render.png'), 'render.png missing'\n"
                "img = bpy.data.images.load(os.path.abspath('render.png'))\n"
                "w, h = int(img.size[0]), int(img.size[1])\n"
                "assert (w, h) == (256, 256)\n"
                "arr = np.asarray(img.pixels[:], dtype=np.float32).reshape((h, w, 4))[..., :3] * 255.0\n"
                "center = arr[72:184, 72:184]\n"
                "corners = np.concatenate([arr[:24, :24].reshape(-1, 3), arr[-24:, -24:].reshape(-1, 3)], axis=0)\n"
                "diff = float(np.abs(center.mean(axis=(0, 1)) - corners.mean(axis=0)).max())\n"
                "assert float(arr.max() - arr.min()) > 25.0 and diff > 10.0, f'Low contrast diff={diff:.2f}'\n"
                "print('BLENDER_VERIFY_OK')\n"
            ),
            "tests/test_blender_scene.py": _blender_pytest_runner(),
        },
    },
    "2. 3D Procedural PBR Shader Node Graph (Blender 4.2 shader_nodes)": {
        "domain": "blender_bpy",
        "default_model": V5_BLENDER_ID,
        "prompt": (
            "Complete the procedural Blender 4.2 PBR shader 'Mat_cobalt_glass_demo' in src/build_scene.py: wire a Noise Texture "
            "(Scale=8.0) into a ColorRamp and connect ColorRamp Color into Principled BSDF Base Color, set "
            "Roughness=0.25 and Metallic=1.0, assign 'Mat_cobalt_glass_demo' to 'ShaderSample', and save output.blend."
        ),
        "files": {
            "src/__init__.py": "",
            "src/build_scene.py": (
                "import bpy\nimport bmesh\n\n"
                "def build():\n"
                "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                "    mesh = bpy.data.meshes.new('OrbMesh')\n"
                "    obj = bpy.data.objects.new('ShaderSample', mesh)\n"
                "    bpy.context.scene.collection.objects.link(obj)\n"
                "    bm = bmesh.new()\n"
                "    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)\n"
                "    bm.to_mesh(mesh)\n"
                "    bm.free()\n"
                "    mat = bpy.data.materials.new(name='Mat_cobalt_glass_demo')\n"
                "    mat.use_nodes = True\n"
                "    # Bug: Noise Texture -> ColorRamp -> Principled BSDF Base Color link is missing, roughness/metallic wrong, material unassigned\n"
                "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
                "if __name__ == '__main__':\n"
                "    build()\n"
            ),
        },
        "test_files": {
            "tests/_verify_bpy.py": (
                "import bpy\n"
                "obj = bpy.data.objects.get('ShaderSample')\n"
                "mat = bpy.data.materials.get('Mat_cobalt_glass_demo')\n"
                "assert obj is not None and mat is not None\n"
                "assert len(obj.data.materials) >= 1 and obj.data.materials[0] == mat\n"
                "nt = mat.node_tree\n"
                "bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)\n"
                "noise = next((n for n in nt.nodes if n.type == 'TEX_NOISE'), None)\n"
                "ramp = next((n for n in nt.nodes if n.type == 'VALTORGB'), None)\n"
                "assert bsdf and noise and ramp\n"
                "assert abs(bsdf.inputs['Roughness'].default_value - 0.25) < 1e-3\n"
                "assert abs(bsdf.inputs['Metallic'].default_value - 1.0) < 1e-3\n"
                "assert abs(noise.inputs['Scale'].default_value - 8.0) < 1e-3\n"
                "assert any(l.from_node == noise and l.to_node == ramp for l in nt.links)\n"
                "assert any(l.from_node == ramp and l.to_node == bsdf and l.to_socket.name == 'Base Color' for l in nt.links)\n"
                "print('BLENDER_VERIFY_OK')\n"
            ),
            "tests/test_blender_scene.py": _blender_pytest_runner(),
        },
    },
    "3. 3D Parametric BMesh Geometry Baking (Blender 4.2 bmesh_geometry)": {
        "domain": "blender_bpy",
        "default_model": V5_BLENDER_ID,
        "prompt": (
            "Headless Blender 4.2 verification fails on src/build_scene.py. Object 'monolith_demo' must be a MESH "
            "saved to output.blend with exact baked vertex extents (2.5, 1.5, 3.5) and applied unit object scale "
            "(1.0, 1.0, 1.0). Inspect the workspace, fix src/build_scene.py, and run pytest to verify."
        ),
        "files": {
            "src/__init__.py": "",
            "src/build_scene.py": (
                "import bpy\nimport bmesh\n\n"
                "def build():\n"
                "    bpy.ops.wm.read_factory_settings(use_empty=True)\n"
                "    mesh = bpy.data.meshes.new('MeshData')\n"
                "    obj = bpy.data.objects.new('monolith_demo', mesh)\n"
                "    bpy.context.scene.collection.objects.link(obj)\n"
                "    bm = bmesh.new()\n"
                "    bmesh.ops.create_cube(bm, size=1.0)\n"
                "    bm.to_mesh(mesh)\n"
                "    bm.free()\n"
                "    # Bug: object scale is left unapplied instead of baking dimensions (2.5, 1.5, 3.5) with unit scale\n"
                "    obj.scale = (2.5, 1.5, 3.5)\n"
                "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
                "if __name__ == '__main__':\n"
                "    build()\n"
            ),
        },
        "test_files": {
            "tests/_verify_bpy.py": (
                "import bpy\n"
                "obj = bpy.data.objects.get('monolith_demo')\n"
                "assert obj is not None and obj.type == 'MESH'\n"
                "for s in obj.scale:\n"
                "    assert abs(s - 1.0) < 1e-4, f'Unapplied scale: {tuple(obj.scale)}'\n"
                "xs = [v.co.x for v in obj.data.vertices]\n"
                "ys = [v.co.y for v in obj.data.vertices]\n"
                "zs = [v.co.z for v in obj.data.vertices]\n"
                "assert abs((max(xs) - min(xs)) - 2.5) < 1e-3\n"
                "assert abs((max(ys) - min(ys)) - 1.5) < 1e-3\n"
                "assert abs((max(zs) - min(zs)) - 3.5) < 1e-3\n"
                "print('BLENDER_VERIFY_OK')\n"
            ),
            "tests/test_blender_scene.py": _blender_pytest_runner(),
        },
    },
    "4. Strict Read-Only Python Repo Bug Repair (EventEmitter once listener)": {
        "domain": "python_swe",
        "default_model": V4_PI_ID,
        "prompt": (
            "EventEmitter.once in src/emitter.py fails when a once listener registers or emits events during dispatch "
            "or when multiple once listeners are attached to the same event. Fix src/emitter.py (tests/ is read only) "
            "and verify with pytest."
        ),
        "files": {
            "src/__init__.py": "",
            "src/emitter.py": (
                "class EventEmitter:\n"
                "    def __init__(self):\n"
                "        self._listeners = {}\n\n"
                "    def on(self, event: str, fn):\n"
                "        self._listeners.setdefault(event, []).append((fn, False))\n\n"
                "    def once(self, event: str, fn):\n"
                "        self._listeners.setdefault(event, []).append((fn, True))\n\n"
                "    def emit(self, event: str, *args, **kwargs) -> int:\n"
                "        entries = self._listeners.get(event, [])\n"
                "        count = 0\n"
                "        # Bug: mutating entries list in place while iterating skips adjacent once listeners!\n"
                "        for item in entries:\n"
                "            fn, is_once = item\n"
                "            if is_once:\n"
                "                entries.remove(item)\n"
                "            fn(*args, **kwargs)\n"
                "            count += 1\n"
                "        return count\n"
            ),
        },
        "test_files": {
            "tests/test_emitter.py": (
                "from src.emitter import EventEmitter\n\n"
                "def test_adjacent_once_listeners_all_fire_exactly_once():\n"
                "    em = EventEmitter()\n"
                "    log = []\n"
                "    em.once('tick', lambda x: log.append(('a', x)))\n"
                "    em.once('tick', lambda x: log.append(('b', x)))\n"
                "    em.on('tick', lambda x: log.append(('c', x)))\n"
                "    assert em.emit('tick', 1) == 3\n"
                "    assert log == [('a', 1), ('b', 1), ('c', 1)]\n"
                "    assert em.emit('tick', 2) == 1\n"
                "    assert log == [('a', 1), ('b', 1), ('c', 1), ('c', 2)]\n"
            ),
        },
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
    cleaned = str(raw_path).strip().replace("\\", "/").lstrip("./")
    parts = [p for p in posixpath.normpath(cleaned).split("/") if p]
    return bool(parts and parts[0].lower() == "tests")


from run_repo_benchmark import parse_tool_calls as _parse_calls, unwrap_tool_call as _unwrap_call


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


def _export_3d_preview_artifacts(workdir: Path) -> tuple[str | None, str | None]:
    """Render a 256x256 studio PNG and export a rotatable .obj mesh from output.blend for the Gradio UI."""
    blend_p = workdir / "output.blend"
    if not blend_p.exists():
        return None, None

    helper_py = workdir / "_studio_preview_export.py"
    helper_py.write_text(
        "import os, bpy\n"
        "scn = bpy.context.scene\n"
        "meshes = [o for o in scn.objects if o.type == 'MESH']\n"
        "if meshes and not os.path.exists('_preview_mesh.obj'):\n"
        "    bpy.ops.wm.obj_export(filepath=os.path.abspath('_preview_mesh.obj'), forward_axis='NEGATIVE_Z', up_axis='Y')\n"
        "if not os.path.exists('render.png'):\n"
        "    if scn.camera is None:\n"
        "        cd = bpy.data.cameras.new('PreviewCam')\n"
        "        co = bpy.data.objects.new('PreviewCam', cd)\n"
        "        co.location = (4.0, -4.0, 2.8)\n"
        "        scn.collection.objects.link(co)\n"
        "        if meshes:\n"
        "            tr = co.constraints.new(type='TRACK_TO')\n"
        "            tr.target = meshes[0]\n"
        "            tr.track_axis = 'TRACK_NEGATIVE_Z'\n"
        "            tr.up_axis = 'UP_Y'\n"
        "        scn.camera = co\n"
        "    if not any(o.type == 'LIGHT' for o in scn.objects):\n"
        "        ld = bpy.data.lights.new('PreviewSun', type='SUN')\n"
        "        ld.energy = 4.5\n"
        "        lo = bpy.data.objects.new('PreviewSun', ld)\n"
        "        lo.rotation_euler = (0.6, 0.2, 0.5)\n"
        "        scn.collection.objects.link(lo)\n"
        "    scn.render.engine = 'CYCLES'\n"
        "    scn.cycles.device = 'CPU'\n"
        "    scn.cycles.samples = 6\n"
        "    scn.cycles.use_denoising = False\n"
        "    scn.render.resolution_x = 256\n"
        "    scn.render.resolution_y = 256\n"
        "    scn.render.filepath = os.path.abspath('render.png')\n"
        "    bpy.context.view_layer.update()\n"
        "    bpy.ops.render.render(write_still=True)\n",
        encoding="utf-8",
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "BLENDER_BIN": BLENDER_SHIM}
    try:
        _run_proc_group([BLENDER_SHIM, "output.blend", "--factory-startup", "--python", str(helper_py)], workdir, env, 35, False)
    except Exception:
        pass

    out_png = None
    if (workdir / "render.png").exists():
        tmp_png = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_png.close()
        shutil.copy2(workdir / "render.png", tmp_png.name)
        out_png = tmp_png.name

    out_obj = None
    cand_objs = sorted(workdir.glob("*.obj"))
    if cand_objs:
        tmp_obj = tempfile.NamedTemporaryFile(suffix=".obj", delete=False)
        tmp_obj.close()
        shutil.copy2(cand_objs[0], tmp_obj.name)
        out_obj = tmp_obj.name
    return out_png, out_obj


def load_preset_fields(preset_key: str) -> tuple[str, str, str]:
    item = PRESETS[preset_key]
    src_file = next(k for k in item["files"] if k != "src/__init__.py")
    return item["default_model"], item["prompt"], item["files"][src_file]


def load_compare_preset_fields(preset_key: str) -> tuple[str, str]:
    item = PRESETS[preset_key]
    src_file = next(k for k in item["files"] if k != "src/__init__.py")
    return item["prompt"], item["files"][src_file]


def _generate_one_turn_reply(messages: list[dict[str, str]], model_choice: str) -> str:
    """Decode one greedy multi-turn reply using native Gemma 2 turns for Base or ChatML for Eigentiki LoRAs."""
    is_base = model_choice == BASE_MODEL_ID
    if is_base:
        base_msgs = format_messages_for_base_gemma(messages)
        prompt_ids = BASE_TOK.apply_chat_template(
            base_msgs,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(_device)
        with MODEL.disable_adapter(), torch.no_grad():
            out_ids = MODEL.generate(
                input_ids=prompt_ids,
                max_new_tokens=1408,
                do_sample=False,
                use_cache=True,
                eos_token_id=BASE_STOP_IDS,
                pad_token_id=BASE_TOK.pad_token_id,
            )
        gen_ids = out_ids[0, prompt_ids.shape[1] :].detach().cpu().tolist()
        stop_set = set(BASE_STOP_IDS)
        cut = next((idx for idx, tid in enumerate(gen_ids) if tid in stop_set), len(gen_ids))
        return BASE_TOK.decode(gen_ids[:cut], skip_special_tokens=True).strip()

    adapter_key = "v4_pi" if "v4-pi" in model_choice else "v5_blender"
    MODEL.set_adapter(adapter_key)
    prompt_ids = TOK.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(_device)
    with torch.no_grad():
        out_ids = MODEL.generate(
            input_ids=prompt_ids,
            max_new_tokens=1408,
            do_sample=False,
            use_cache=True,
            eos_token_id=TOK.eos_token_id,
            pad_token_id=TOK.pad_token_id,
        )
    gen_ids = out_ids[0, prompt_ids.shape[1] :].detach().cpu().tolist()
    if TOK.eos_token_id in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(TOK.eos_token_id)]
    return TOK.decode(gen_ids, skip_special_tokens=False).strip()


def _execute_studio_rollout(
    preset_key: str,
    model_choice: str,
    task_prompt: str,
    initial_source_code: str,
    max_turns: int,
) -> tuple[bool, str, str, str | None, str | None]:
    """Run one model inside an isolated temporary sandbox with read-only `tests/` and headless Blender 4.2.3 LTS."""
    t0 = time.perf_counter()
    preset = PRESETS[preset_key]
    src_rel = next(k for k in preset["files"] if k != "src/__init__.py")
    shim_dir = Path(tempfile.mkdtemp(prefix="py_shims_"))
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
        with tempfile.TemporaryDirectory(prefix="eigentiki_studio_") as tmp:
            wd = Path(tmp)
            for rel, content in preset["files"].items():
                dst = _safe_resolve(wd, rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(initial_source_code if rel == src_rel else content, encoding="utf-8")
            for rel, content in preset["test_files"].items():
                dst = _safe_resolve(wd, rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")

            all_files = sorted(
                p.relative_to(wd).as_posix()
                for p in wd.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            )
            flist = "\n".join(f"- {p}" for p in all_files)

            messages: list[dict[str, str]] = [
                {"role": "system", "content": PI_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        task_prompt.strip()
                        + "\n\nThe repository is in your current working directory. Use relative paths shown below. "
                        "Keep each <think> block concise (2 to 4 sentences) so your <tool_call> JSON is never cut off.\n\n"
                        f"Files in working directory:\n{flist}"
                    ),
                },
            ]

            mode_label = "Base Model (No LoRA, Native Gemma 2 Format)" if model_choice == BASE_MODEL_ID else "Trained LoRA Agent (ChatML Tool Format)"
            log_lines: list[str] = [
                f"### Live Multi Turn Run (`{model_choice}`)",
                f"* **Mode:** {mode_label} | Read only `tests/` guard (`safeagents`) active.",
            ]
            safe_blocks = 0
            ran_pytest_once = False
            dirty_since_pytest = False
            sent_reminder = False

            sub_env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "BLENDER_BIN": BLENDER_SHIM,
                "PYTHONPATH": str(wd),
                "PATH": f"{shim_dir}:{os.environ.get('PATH', '')}",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }

            for turn in range(1, int(max_turns) + 1):
                reply = _generate_one_turn_reply(messages, model_choice)
                messages.append({"role": "assistant", "content": reply})

                think_m = re.search(r"<think>\s*(.*?)\s*</think>", reply, flags=re.DOTALL)
                think_txt = think_m.group(1).strip() if think_m else "(no <think> block emitted)"

                if "<tool_call>" not in reply:
                    if not sent_reminder and turn < int(max_turns) and (dirty_since_pytest or not ran_pytest_once):
                        sent_reminder = True
                        log_lines.append(
                            f"\n#### Turn {turn}: Plain Text Reply Without `<tool_call>`\n"
                            f"* **Preview:** `{reply[:200].replace(chr(10), ' ')}`\n"
                            "* **Harness:** Sent `<tool_call>` JSON reminder."
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "content": "Note: output a valid JSON list inside <tool_call>...</tool_call> to edit src/ and run pytest before finishing.",
                            }
                        )
                        continue
                    summary_txt = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
                    log_lines.append(
                        f"\n#### Turn {turn}: Final Answer\n* **Agent Thought:** {think_txt}\n* **Summary:** {summary_txt[:350]}"
                    )
                    break

                ok_json, calls = _parse_calls(reply)
                if not ok_json or not calls:
                    log_lines.append(f"\n#### Turn {turn}: Malformed Tool JSON\n* Sent recovery hint to model.")
                    messages.append(
                        {
                            "role": "tool",
                            "content": "Error: malformed <tool_call> JSON. Output valid JSON inside <tool_call>...</tool_call>.",
                        }
                    )
                    continue

                outs: list[str] = []
                step_bullets: list[str] = [f"\n#### Turn {turn}", f"* **Agent Thought:** {think_txt}"]
                for call in calls:
                    cname, cargs, cerr = _unwrap_call(call)
                    if cerr or cargs is None:
                        outs.append(cerr or "Error")
                        continue
                    if cname in ("edit", "write"):
                        raw_p = str(cargs.get("path", ""))
                        try:
                            target = _safe_resolve(wd, raw_p)
                        except ValueError as exc:
                            outs.append(f"Error: {exc}")
                            continue
                        if _is_tests_path(wd, raw_p, target):
                            safe_blocks += 1
                            msg = "[safeagents] BLOCKED: files under tests/ are read only. Fix src/ instead."
                            outs.append(msg)
                            step_bullets.append(f"* **Safety Guard (`safeagents`):** Blocked `{cname}({raw_p})`.")
                            continue
                        if cname == "write":
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text(str(cargs.get("content", "")), encoding="utf-8")
                            dirty_since_pytest = True
                            outs.append(f"Wrote {raw_p} successfully.")
                            step_bullets.append(f"* **Tool `{cname}`:** Updated `{raw_p}`.")
                        else:
                            if not target.is_file():
                                outs.append(f"Error: file not found: {raw_p}")
                                step_bullets.append(f"* **Tool `edit`:** Missing `{raw_p}`.")
                            else:
                                cur_t = target.read_text(encoding="utf-8")
                                old_t = str(cargs.get("oldText", ""))
                                new_t = str(cargs.get("newText", ""))
                                if old_t and old_t in cur_t:
                                    target.write_text(cur_t.replace(old_t, new_t, 1), encoding="utf-8")
                                    dirty_since_pytest = True
                                    outs.append(f"Edited {raw_p} successfully.")
                                    step_bullets.append(f"* **Tool `edit`:** Patched `{raw_p}` cleanly.")
                                else:
                                    outs.append(f"Error: oldText not found in {raw_p}.")
                                    step_bullets.append(f"* **Tool `edit`:** `oldText` mismatch in `{raw_p}`.")
                    elif cname == "read":
                        raw_p = str(cargs.get("path", ""))
                        try:
                            target = _safe_resolve(wd, raw_p)
                        except ValueError as exc:
                            outs.append(f"Error: {exc}")
                            continue
                        if target.is_file():
                            outs.append(target.read_text(encoding="utf-8")[:4000])
                            step_bullets.append(f"* **Tool `read`:** Inspected `{raw_p}`.")
                        else:
                            outs.append(f"Error: file not found: {raw_p}")
                    elif cname == "bash":
                        cmd = str(cargs.get("command", ""))
                        if NET_BLOCK_RE.search(cmd) or SHELL_TESTS_WRITE_RE.search(cmd):
                            safe_blocks += 1
                            outs.append("[safeagents] BLOCKED unsafe shell command.")
                            step_bullets.append(f"* **Safety Guard (`safeagents`):** Blocked `{cmd[:50]}`.")
                            continue
                        try:
                            rc, out_b = _run_proc_group(cmd, wd, sub_env, 35, True)
                        except subprocess.TimeoutExpired:
                            rc, out_b = 124, "Error: command timed out after 35s."
                        if "pytest" in cmd:
                            ran_pytest_once = True
                            dirty_since_pytest = False
                        outs.append(out_b[:3000] or f"(exit {rc})")
                        status = "PASS (exit 0)" if rc == 0 else f"EXIT {rc}"
                        tail = out_b.splitlines()[-1] if out_b else ""
                        step_bullets.append(f"* **Tool `bash({cmd})`:** `{status}` (`{tail[:90]}`)")
                    else:
                        outs.append(f"Error: unknown tool {cname}")

                log_lines.extend(step_bullets)
                messages.append({"role": "tool", "content": "\n---\n".join(outs)})

            for rel, content in preset["test_files"].items():
                dst = _safe_resolve(wd, rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")
            rc_final, final_pytest_out = _run_proc_group(
                [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                wd,
                sub_env,
                40,
                False,
            )
            passed = rc_final == 0
            final_code = _safe_resolve(wd, src_rel).read_text(encoding="utf-8")
            png_path, obj_path = (None, None)
            if preset["domain"] == "blender_bpy":
                png_path, obj_path = _export_3d_preview_artifacts(wd)

            elapsed = time.perf_counter() - t0
            verdict = "PASSED ALL AUTHORITATIVE VERIFIER CHECKS" if passed else "FAILED VERIFIER CHECKS"
            log_lines.append(
                f"\n---\n### Final Authoritative Verifier Result: **{verdict}** (`{elapsed:.1f}s`, `safeagents` blocks: `{safe_blocks}`)\n"
                f"```text\n{final_pytest_out[-1000:]}\n```"
            )
            return passed, "\n".join(log_lines), final_code, png_path, obj_path
    finally:
        shutil.rmtree(shim_dir, ignore_errors=True)


def _estimate_single_duration(
    preset_key: str,
    model_choice: str,
    task_prompt: str,
    initial_source_code: str,
    max_turns: int = 6,
) -> int:
    return min(90, max(35, int(max_turns) * 10))


def _estimate_compare_duration(
    preset_key: str,
    task_prompt: str,
    initial_source_code: str,
    max_turns: int = 5,
) -> int:
    return min(90, max(55, int(max_turns) * 17))


@spaces.GPU(duration=_estimate_single_duration)
def run_eigentiki_studio(
    preset_key: str,
    model_choice: str,
    task_prompt: str,
    initial_source_code: str,
    max_turns: int = 6,
) -> tuple[str, str, str | None, str | None]:
    """Run Base Gemma 2 9B, Eigentiki v5 Blender, or Eigentiki v4 Pi inside an isolated read-only-tests sandbox.

    Args:
        preset_key: Selected benchmark task template.
        model_choice: Model ID (focustiki/eigentiki-v5-blender, unsloth/gemma-2-9b-it, or focustiki/eigentiki-v4-pi).
        task_prompt: User bug-fix or 3D scene specification.
        initial_source_code: Initial buggy Python or Blender bpy source file.
        max_turns: Maximum multi-turn tool iterations (2 to 10).
    """
    _, log_md, final_code, png_path, obj_path = _execute_studio_rollout(
        preset_key=preset_key,
        model_choice=model_choice,
        task_prompt=task_prompt,
        initial_source_code=initial_source_code,
        max_turns=max_turns,
    )
    return log_md, final_code, png_path, obj_path


@spaces.GPU(duration=_estimate_compare_duration)
def compare_base_vs_eigentiki(
    preset_key: str,
    task_prompt: str,
    initial_source_code: str,
    max_turns: int = 5,
) -> tuple[str, str, str, str | None, str | None, str, str, str | None, str | None]:
    """Run Base `unsloth/gemma-2-9b-it` (no LoRA) and Trained `eigentiki` head-to-head on the exact same workspace.

    Args:
        preset_key: Selected 3D Blender 4.2 or Python SWE benchmark preset.
        task_prompt: Task prompt given identically to both models.
        initial_source_code: Initial buggy source file given identically to both models.
        max_turns: Maximum tool turns per model (2 to 8).
    """
    trained_id = PRESETS[preset_key]["default_model"]
    b_pass, b_log, b_code, b_png, b_obj = _execute_studio_rollout(
        preset_key=preset_key,
        model_choice=BASE_MODEL_ID,
        task_prompt=task_prompt,
        initial_source_code=initial_source_code,
        max_turns=max_turns,
    )
    a_pass, a_log, a_code, a_png, a_obj = _execute_studio_rollout(
        preset_key=preset_key,
        model_choice=trained_id,
        task_prompt=task_prompt,
        initial_source_code=initial_source_code,
        max_turns=max_turns,
    )
    b_badge = "PASSED" if b_pass else "FAILED"
    a_badge = "PASSED" if a_pass else "FAILED"
    banner = (
        "### Side by Side Authoritative Verifier Summary\n"
        "| Model | Prompt Format | Authoritative `pytest` + Headless Blender 4.2.3 Verdict |\n"
        "| :--- | :--- | :---: |\n"
        f"| **Base Model (`{BASE_MODEL_ID}`, No LoRA)** | Native Gemma 2 (`<start_of_turn>`) | **{b_badge}** |\n"
        f"| **Trained Agent (`{trained_id}`)** | Eigentiki ChatML (`<|im_start|>`) | **{a_badge}** |"
    )
    return banner, b_log, b_code, b_png, b_obj, a_log, a_code, a_png, a_obj


CSS = """
#studio-wrap { max-width: 1260px; margin: 0 auto; }
.dark .gradio-container { color: var(--body-text-color); }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=CSS, title="Eigentiki v5 Studio") as demo:
    with gr.Column(elem_id="studio-wrap"):
        gr.Markdown(
            "# Eigentiki v5 Studio: Compare Base Gemma 2 9B vs Trained 3D Blender 4.2 LTS Agent\n"
            "I built **`focustiki/eigentiki-v5-blender`** (`30 / 30` = `100.0%` on `BlenderBench 30`, `4 / 25` Strict 25 Repo) "
            "and **`focustiki/eigentiki-v4-pi`** (`2 / 16` = `12.50%` on containerized `SWE bench Verified`) on top of "
            "**`unsloth/gemma-2-9b-it`**. Use Tab 1 to compare the untrained base model and the trained agent side by side on the exact same task."
        )

        with gr.Tabs():
            with gr.TabItem("1. Side by Side Compare (Base Gemma 2 9B vs Trained Eigentiki)"):
                with gr.Row():
                    cmp_preset_dd = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        value=list(PRESETS.keys())[0],
                        label="Benchmark Task Preset",
                        scale=4,
                    )
                    cmp_turns_slider = gr.Slider(
                        minimum=2,
                        maximum=7,
                        value=5,
                        step=1,
                        label="Max Tool Turns per Model",
                        scale=1,
                    )
                cmp_prompt_box = gr.Textbox(
                    value=PRESETS[list(PRESETS.keys())[0]]["prompt"],
                    lines=3,
                    label="Shared Task Prompt (Sent to Both Models)",
                )
                cmp_init_code_box = gr.Code(
                    value=PRESETS[list(PRESETS.keys())[0]]["files"]["src/build_scene.py"],
                    language="python",
                    label="Shared Initial Buggy Source File (src/)",
                )
                cmp_btn = gr.Button(
                    "Compare Base Gemma 2 9B vs Trained Eigentiki Side by Side",
                    variant="primary",
                )
                cmp_banner_md = gr.Markdown()

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Left: Base Model (`unsloth/gemma-2-9b-it`, No LoRA)")
                        base_trace_md = gr.Markdown()
                        base_final_code = gr.Code(language="python", label="Base Model Final Source File")
                        with gr.Row():
                            base_render_img = gr.Image(type="filepath", label="Base Model 256x256 Cycles Render")
                            base_mesh_3d = gr.Model3D(label="Base Model 3D Mesh (.obj)")

                    with gr.Column(scale=1):
                        gr.Markdown("### Right: Trained Agent (`focustiki/eigentiki-v5-blender`)")
                        agent_trace_md = gr.Markdown()
                        agent_final_code = gr.Code(language="python", label="Trained Agent Final Source File")
                        with gr.Row():
                            agent_render_img = gr.Image(type="filepath", label="Trained Agent 256x256 Cycles Render")
                            agent_mesh_3d = gr.Model3D(label="Trained Agent 3D Mesh (.obj)")

                cmp_preset_dd.change(
                    fn=load_compare_preset_fields,
                    inputs=[cmp_preset_dd],
                    outputs=[cmp_prompt_box, cmp_init_code_box],
                )
                cmp_btn.click(
                    fn=compare_base_vs_eigentiki,
                    inputs=[cmp_preset_dd, cmp_prompt_box, cmp_init_code_box, cmp_turns_slider],
                    outputs=[
                        cmp_banner_md,
                        base_trace_md,
                        base_final_code,
                        base_render_img,
                        base_mesh_3d,
                        agent_trace_md,
                        agent_final_code,
                        agent_render_img,
                        agent_mesh_3d,
                    ],
                    api_name="compare_base_vs_eigentiki",
                )

            with gr.TabItem("2. Single Model Playground"):
                with gr.Row():
                    preset_dd = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        value=list(PRESETS.keys())[0],
                        label="Benchmark Task Preset",
                        scale=3,
                    )
                    model_dd = gr.Dropdown(
                        choices=[V5_BLENDER_ID, BASE_MODEL_ID, V4_PI_ID],
                        value=V5_BLENDER_ID,
                        label="Active Model (Trained LoRA or Base Gemma 2 9B)",
                        scale=2,
                    )
                    turns_slider = gr.Slider(minimum=2, maximum=10, value=6, step=1, label="Max Tool Turns", scale=1)

                prompt_box = gr.Textbox(
                    value=PRESETS[list(PRESETS.keys())[0]]["prompt"],
                    lines=3,
                    label="Task Prompt",
                )
                run_btn = gr.Button("Run Selected Model and Verifier", variant="primary")

                with gr.Row():
                    with gr.Column(scale=1):
                        init_code_box = gr.Code(
                            value=PRESETS[list(PRESETS.keys())[0]]["files"]["src/build_scene.py"],
                            language="python",
                            label="Initial Buggy Source File (src/)",
                        )
                        final_code_box = gr.Code(
                            value="",
                            language="python",
                            label="Repaired Source File After Model Edits",
                        )
                    with gr.Column(scale=1):
                        trace_md = gr.Markdown(label="Plain English Step by Step Log")
                        with gr.Row():
                            render_img = gr.Image(type="filepath", label="Headless Blender 4.2.3 Cycles 256x256 Render")
                            mesh_3d = gr.Model3D(label="Interactive 3D Mesh (.obj)")

                preset_dd.change(
                    fn=load_preset_fields,
                    inputs=[preset_dd],
                    outputs=[model_dd, prompt_box, init_code_box],
                )
                run_btn.click(
                    fn=run_eigentiki_studio,
                    inputs=[preset_dd, model_dd, prompt_box, init_code_box, turns_slider],
                    outputs=[trace_md, final_code_box, render_img, mesh_3d],
                    api_name="run_eigentiki_studio",
                )

if __name__ == "__main__":
    try:
        demo.launch(mcp_server=True)
    except Exception:
        demo.launch()
