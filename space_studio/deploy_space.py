#!/usr/bin/env python3
"""Deploy and smoke-test `focustiki/eigentiki-v5-studio` on Hugging Face Spaces ZeroGPU (`zero-a10g`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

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

    print(f"Updating ZeroGPU Gradio Space: {SPACE_ID} ...", flush=True)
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
        commit_message="Add 1-click Side by Side Base Gemma 2 9B vs Eigentiki v5 Blender comparison tab",
    )
    print("Uploaded Space files! Waiting for ZeroGPU Space rebuild and model pack...", flush=True)
    time.sleep(12)

    t0 = time.monotonic()
    last_stage = ""
    client = None
    while time.monotonic() - t0 < 1500:
        rt = api.get_space_runtime(repo_id=SPACE_ID)
        stage = str(getattr(rt, "stage", ""))
        hw = str(getattr(rt, "hardware", ""))
        if stage != last_stage:
            print(f"  [{int(time.monotonic() - t0):4d}s] stage={stage} | hardware={hw}", flush=True)
            last_stage = stage
        if "ERROR" in stage:
            raw_err = getattr(rt, "raw", {}) or {}
            raise RuntimeError(f"Space entered {stage}: {raw_err}")
        if stage == "RUNNING":
            try:
                cand_client = Client(SPACE_ID, token=token, httpx_kwargs={"timeout": 300})
                api_dict = cand_client.view_api(print_info=False, return_format="dict")
                named_eps = api_dict.get("named_endpoints", {}) if isinstance(api_dict, dict) else {}
                if "/compare_base_vs_eigentiki" in named_eps:
                    client = cand_client
                    break
                print("  [wait] Old Space revision still serving; waiting for new revision rollout...", flush=True)
            except Exception as exc:
                print(f"  [wait] Space transitioning ({exc}); retrying...", flush=True)
        time.sleep(10)
    else:
        raise TimeoutError("Space did not reach RUNNING with /compare_base_vs_eigentiki within 1500s")

    print("New Space revision is RUNNING! Smoke-testing /compare_base_vs_eigentiki via gradio_client...", flush=True)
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
    (
        banner_md,
        base_trace_md,
        _base_code,
        _base_png,
        _base_obj,
        agent_trace_md,
        _agent_code,
        agent_png,
        agent_obj,
    ) = client.predict(
        preset_key,
        prompt,
        buggy_code,
        5,
        api_name="/compare_base_vs_eigentiki",
    )

    png_path = agent_png["path"] if isinstance(agent_png, dict) else str(agent_png or "")
    png_magic_ok = False
    if png_path and Path(png_path).exists():
        png_magic_ok = Path(png_path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    return {
        "space_url": f"https://huggingface.co/spaces/{SPACE_ID}",
        "stage": "RUNNING",
        "banner_md": banner_md,
        "base_passed": "PASSED ALL AUTHORITATIVE VERIFIER CHECKS" in base_trace_md,
        "agent_passed": "PASSED ALL AUTHORITATIVE VERIFIER CHECKS" in agent_trace_md,
        "agent_png_magic_ok": png_magic_ok,
        "agent_has_3d_obj": bool(agent_obj),
        "base_trace_tail": base_trace_md[-350:],
        "agent_trace_tail": agent_trace_md[-350:],
    }


@app.local_entrypoint()
def main() -> None:
    res = deploy_and_verify_space.remote()
    print(json.dumps(res, indent=2))
