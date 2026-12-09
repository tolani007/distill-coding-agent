#!/usr/bin/env python3
"""Deploy and smoke-test `focustiki/eigentiki-v7-studio` on Hugging Face Spaces ZeroGPU (`zero-a10g`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
SPACE_ID = "focustiki/eigentiki-v7-studio"

deploy_v7_img = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.26.0", "gradio_client>=1.5.0")
    .add_local_dir(str(REPO_ROOT / "space_studio_v7"), remote_path="/space_studio_v7")
    .add_local_file(str(REPO_ROOT / "scripts" / "run_repo_benchmark.py"), remote_path="/space_studio_v7/run_repo_benchmark.py")
    .add_local_file(str(REPO_ROOT / "harbor_grpo" / "blender" / "render_and_verify.py"), remote_path="/space_studio_v7/render_and_verify.py")
    .add_local_file(str(REPO_ROOT / "harbor_grpo" / "blender" / "atlas_v7_render.py"), remote_path="/space_studio_v7/atlas_v7_render.py")
)

app = modal.App("deploy-eigentiki-v7-studio", image=deploy_v7_img)


@app.function(secrets=[modal.Secret.from_name("secagent-hf-token")], timeout=2700)
def deploy_and_verify_v7_space() -> dict:
    from gradio_client import Client
    from huggingface_hub import HfApi

    token = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=token)

    print(f"Creating/updating dedicated Stage 7 ZeroGPU Space: {SPACE_ID} ...", flush=True)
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
        folder_path="/space_studio_v7",
        repo_id=SPACE_ID,
        repo_type="space",
        ignore_patterns=["__pycache__/*", "*.pyc", "deploy_space_v7.py"],
        commit_message="Deploy Eigentiki v7 Atlas Unified 0/1/4-View + 16 FPS Scale Anchors ZeroGPU Studio",
    )
    target_sha = str(getattr(cinfo, "oid", "") or "")
    saw_non_running = False
    for _ in range(12):
        time.sleep(3)
        rt0 = api.get_space_runtime(repo_id=SPACE_ID)
        st0 = str(getattr(rt0, "stage", ""))
        if st0 != "RUNNING":
            saw_non_running = True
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
                if "/run_v7_atlas" in eps:
                    client = cand
                    break
            except Exception:
                pass
        time.sleep(10)
    else:
        raise TimeoutError(f"{SPACE_ID} did not reach RUNNING within 1800s")

    print(f"{SPACE_ID} is RUNNING! Smoke-testing /run_v7_atlas (1-View + 16 FPS Metric Scale Anchors)...", flush=True)
    preset_key = "1. Atlas Multi Object Table & Obelisk (1.45x Scale: 3.34m x 2.07m x 2.32m, 0 Floating BFS)"
    prompt = (
        "Reconstruct the grounded multi-object table assembly in src/build_scene.py ('AtlasTop_demo', four corner legs "
        "'AtlasLeg_0..3_demo', and centerpiece 'AtlasObelisk_demo'). Ground all four legs on z=0.0 at the four tabletop "
        "corners, rest 'AtlasTop_demo' flush on top of the legs, and rest 'AtlasObelisk_demo' centered flush on top of "
        "'AtlasTop_demo' with zero floating parts and zero overlaps. Save output.blend and run pytest."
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
        "    # Draft bug: uncalibrated 1.0x default dimensions and floating legs + centerpiece!\n"
        "    for i, (cx, cy) in enumerate([(-0.9, -0.5), (0.9, -0.5), (-0.9, 0.5), (0.9, 0.5)]):\n"
        "        add_box(f'AtlasLeg_{i}_demo', 0.14, 0.14, 0.85, (cx, cy, 0.90))\n"
        "    add_box('AtlasTop_demo', 2.0, 1.2, 0.12, (0.0, 0.0, 1.40))\n"
        "    add_box('AtlasObelisk_demo', 0.28, 0.28, 0.45, (0.0, 0.0, 2.20))\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='output.blend')\n\n"
        "if __name__ == '__main__':\n"
        "    build()\n"
    )
    t_smoke = time.perf_counter()
    log_md, _final_code, anchor_res, png_res, glb_res = client.predict(
        preset_key,
        1,
        False,
        None,
        5.5,
        "focustiki/eigentiki-v7-atlas-blender",
        prompt,
        buggy,
        5,
        api_name="/run_v7_atlas",
    )
    anchor_path = anchor_res["path"] if isinstance(anchor_res, dict) else str(anchor_res or "")
    png_path = png_res["path"] if isinstance(png_res, dict) else str(png_res or "")
    glb_path = glb_res["path"] if isinstance(glb_res, dict) else str(glb_res or "")

    anchor_ok = bool(anchor_path and Path(anchor_path).exists() and Path(anchor_path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")
    png_ok = bool(png_path and Path(png_path).exists() and Path(png_path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")
    glb_ok = bool(glb_path and Path(glb_path).exists() and Path(glb_path).read_bytes()[:4] == b"glTF")

    # Also verify our previous Stage 5 & Stage 6 Spaces remain RUNNING and untouched!
    v5_rt = api.get_space_runtime(repo_id="focustiki/eigentiki-v5-studio")
    v6_rt = api.get_space_runtime(repo_id="focustiki/eigentiki-v6-studio")

    return {
        "space_url": f"https://huggingface.co/spaces/{SPACE_ID}",
        "stage": "RUNNING",
        "smoke_elapsed_sec": round(time.perf_counter() - t_smoke, 2),
        "verifier_passed": "PASSED ALL ATLAS 3D AND KEYFRAME CHECKS" in log_md,
        "anchors_16_extracted": "Scale Anchors Used:** `16`" in log_md,
        "anchor_overlay_png_magic_ok": anchor_ok,
        "png_4view_magic_ok": png_ok,
        "glb_magic_ok": glb_ok,
        "v5_studio_stage": str(getattr(v5_rt, "stage", "")),
        "v6_studio_stage": str(getattr(v6_rt, "stage", "")),
        "log_tail": log_md[-500:],
    }


@app.local_entrypoint()
def main(out_json: str = "") -> None:
    res = deploy_and_verify_v7_space.remote()
    print(json.dumps(res, indent=2))
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
