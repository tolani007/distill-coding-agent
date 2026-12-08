#!/usr/bin/env python3
"""Deploy and smoke-test `focustiki/eigentiki-v5-studio` on Hugging Face Spaces ZeroGPU (`zero-a10g`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import urllib.request

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

deploy_img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.26.0", "gradio_client>=1.5.0")
    .add_local_dir(str(REPO_ROOT / "space_studio"), remote_path="/space_studio")
    .add_local_file(str(REPO_ROOT / "scripts" / "run_repo_benchmark.py"), remote_path="/space_studio/run_repo_benchmark.py")
)

app = modal.App("deploy-eigentiki-v5-studio", image=deploy_img)
SPACE_ID = "focustiki/eigentiki-v5-studio"


@app.function(secrets=[modal.Secret.from_name("secagent-hf-token")], timeout=2400)
def deploy_and_verify_space() -> dict:
    from gradio_client import Client
    from huggingface_hub import HfApi

    token = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=token)

    print(f"Creating/updating ZeroGPU Gradio Space: {SPACE_ID} ...", flush=True)
    api.create_repo(
        repo_id=SPACE_ID,
        repo_type="space",
        space_sdk="gradio",
        space_hardware="zero-a10g",
        private=False,
        exist_ok=True,
    )
    try:
        api.add_space_variable(repo_id=SPACE_ID, key="GRADIO_SSR_MODE", value="false")
    except Exception as exc:
        print(f"Note on space variable GRADIO_SSR_MODE: {exc}", flush=True)

    api.upload_folder(
        folder_path="/space_studio",
        repo_id=SPACE_ID,
        repo_type="space",
        ignore_patterns=["__pycache__/*", "*.pyc", "deploy_space.py"],
        commit_message="Deploy Eigentiki v5 ZeroGPU 3D Blender 4.2 LTS + Python SWE Studio",
    )
    print("Uploaded Space files! Waiting for ZeroGPU Space build & model pack...", flush=True)

    t0 = time.monotonic()
    last_stage = ""
    while time.monotonic() - t0 < 1500:
        rt = api.get_space_runtime(repo_id=SPACE_ID)
        stage = str(getattr(rt, "stage", ""))
        hw = str(getattr(rt, "hardware", ""))
        if stage != last_stage:
            print(f"  [{int(time.monotonic() - t0):4d}s] stage={stage} | hardware={hw}", flush=True)
            last_stage = stage
        if stage == "RUNNING":
            break
        if "ERROR" in stage:
            raw_err = getattr(rt, "raw", {}) or {}
            raise RuntimeError(f"Space entered {stage}: {raw_err}")
        time.sleep(10)
    else:
        raise TimeoutError("Space did not reach RUNNING within 1500s")

    print("Space reached RUNNING! Running real end-to-end API smoke test via gradio_client...", flush=True)
    client = Client(SPACE_ID, token=token, httpx_kwargs={"timeout": 300})
    preset_key = "1. 3D Cycles Studio Render (Blender 4.2 camera_render)"
    prompt = (
        "Fix src/build_scene.py so 'StudioCam' frames 'HeroSubject' (torus) at the origin, add a LIGHT object, "
        "assign 'StudioCam' to scene.camera, render a 256x256 PNG to render.png using CYCLES "
        "with visible contrast between the centered mesh and background corners, and save output.blend."
    )
    buggy_code = (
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
    )
    trace_md, final_code, png_res, obj_res = client.predict(
        preset_key,
        "focustiki/eigentiki-v5-blender",
        prompt,
        buggy_code,
        6,
        api_name="/run_eigentiki_studio",
    )

    png_path = png_res["path"] if isinstance(png_res, dict) else str(png_res or "")
    png_magic_ok = False
    if png_path and Path(png_path).exists():
        png_magic_ok = Path(png_path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    return {
        "space_url": f"https://huggingface.co/spaces/{SPACE_ID}",
        "stage": "RUNNING",
        "verifier_passed": "PASSED ALL AUTHORITATIVE VERIFIER CHECKS" in trace_md,
        "png_magic_ok": png_magic_ok,
        "has_3d_obj": bool(obj_res),
        "trace_tail": trace_md[-450:],
    }


@app.local_entrypoint()
def main() -> None:
    res = deploy_and_verify_space.remote()
    print(json.dumps(res, indent=2))
