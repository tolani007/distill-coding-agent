#!/usr/bin/env python3
"""Deploy and smoke-test `focustiki/eigentiki-v6-studio` on Hugging Face Spaces ZeroGPU (`zero-a10g`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
SPACE_ID = "focustiki/eigentiki-v6-studio"

deploy_v6_img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.26.0", "gradio_client>=1.5.0")
    .add_local_dir(str(REPO_ROOT / "space_studio_v6"), remote_path="/space_studio_v6")
    .add_local_file(str(REPO_ROOT / "scripts" / "run_repo_benchmark.py"), remote_path="/space_studio_v6/run_repo_benchmark.py")
    .add_local_file(str(REPO_ROOT / "harbor_grpo" / "blender" / "render_and_verify.py"), remote_path="/space_studio_v6/render_and_verify.py")
)

app = modal.App("deploy-eigentiki-v6-studio", image=deploy_v6_img)


@app.function(secrets=[modal.Secret.from_name("secagent-hf-token")], timeout=2700)
def deploy_and_verify_v6_space() -> dict:
    from gradio_client import Client
    from huggingface_hub import HfApi

    token = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=token)

    print(f"Creating/updating dedicated Stage 6 ZeroGPU Space: {SPACE_ID} ...", flush=True)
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
        print(f"Note on GRADIO_SSR_MODE: {exc}", flush=True)

    cinfo = api.upload_folder(
        folder_path="/space_studio_v6",
        repo_id=SPACE_ID,
        repo_type="space",
        ignore_patterns=["__pycache__/*", "*.pyc", "deploy_space_v6.py"],
        commit_message="Deploy Eigentiki v6 Blender VL 4-View Visual + Geometry Nodes ZeroGPU Studio",
    )
    target_sha = str(getattr(cinfo, "oid", "") or "")
    # Wait up to 45s for HF Spaces to notice the new commit and enter BUILDING or APP_STARTING
    for _ in range(15):
        time.sleep(3)
        rt0 = api.get_space_runtime(repo_id=SPACE_ID)
        st0 = str(getattr(rt0, "stage", ""))
        raw0 = getattr(rt0, "raw", {}) or {}
        if st0 != "RUNNING" or (target_sha and target_sha[:8] in json.dumps(raw0)):
            break

    t0 = time.monotonic()
    last_stage = ""
    client = None
    while time.monotonic() - t0 < 1800:
        rt = api.get_space_runtime(repo_id=SPACE_ID)
        stage = str(getattr(rt, "stage", ""))
        hw = str(getattr(rt, "hardware", ""))
        if stage != last_stage:
            print(f"  [{int(time.monotonic() - t0):4d}s] stage={stage} | hardware={hw}", flush=True)
            last_stage = stage
        if "ERROR" in stage:
            raise RuntimeError(f"Space entered {stage}: {getattr(rt, 'raw', {})}")
        if stage == "RUNNING":
            try:
                cand = Client(SPACE_ID, token=token, httpx_kwargs={"timeout": 360})
                eps = (cand.view_api(print_info=False, return_format="dict") or {}).get("named_endpoints", {})
                if "/run_v6_single" in eps:
                    client = cand
                    break
            except Exception:
                pass
        time.sleep(10)
    else:
        raise TimeoutError(f"{SPACE_ID} did not reach RUNNING within 1800s")

    print(f"{SPACE_ID} is RUNNING! Smoke-testing /run_v6_single on Geometry Nodes Colonnade...", flush=True)
    preset_key = "1. Blender 4.2 Geometry Nodes Colonnade Array (InstanceOnPoints)"
    prompt = (
        "Fix the Blender 4.2 Geometry Nodes modifier on object 'colonnade_demo' in src/build_scene.py. "
        "Use GeometryNodeTree with ng.interface.new_socket('Geometry', in_out='INPUT'/'OUTPUT', socket_type='NodeSocketGeometry'), "
        "create a GeometryNodeMeshLine with Count=4 starting at (0, 0, 1.1) with Offset=(1.6, 0, 0), and wire "
        "GeometryNodeInstanceOnPoints using a GeometryNodeMeshCube of Size=(0.6, 0.6, 2.2) so all 4 pillars touch z=0.0 "
        "without overlapping and span (5.4, 0.6, 2.2). Save output.blend and verify with pytest."
    )
    buggy = (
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
    )
    log_md, _final_code, png_res, glb_res = client.predict(
        preset_key,
        "focustiki/eigentiki-v6-blender-vl",
        prompt,
        buggy,
        6,
        api_name="/run_v6_single",
    )
    png_path = png_res["path"] if isinstance(png_res, dict) else str(png_res or "")
    glb_path = glb_res["path"] if isinstance(glb_res, dict) else str(glb_res or "")
    png_ok = bool(png_path and Path(png_path).exists() and Path(png_path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")
    glb_ok = bool(glb_path and Path(glb_path).exists() and Path(glb_path).read_bytes()[:4] == b"glTF")

    return {
        "space_url": f"https://huggingface.co/spaces/{SPACE_ID}",
        "stage": "RUNNING",
        "verifier_passed": "PASSED ALL 4 VIEW AND 3D MESH CHECKS" in log_md,
        "png_4view_magic_ok": png_ok,
        "glb_magic_ok": glb_ok,
        "log_tail": log_md[-400:],
    }


@app.local_entrypoint()
def main() -> None:
    res = deploy_and_verify_v6_space.remote()
    print(json.dumps(res, indent=2))
