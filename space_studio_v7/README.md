---
title: Eigentiki v7 Atlas Blender Studio
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
short_description: Unified 0, 1, 4 view Atlas & Scale Anchors Blender 4.2 agent
python_version: "3.12"
startup_duration_timeout: 1h
pinned: true
models:
  - focustiki/eigentiki-v7-atlas-blender
  - focustiki/eigentiki-v6-blender-vl
  - Qwen/Qwen2.5-VL-7B-Instruct
  - depth-anything/Depth-Anything-V2-Small-hf
datasets:
  - focustiki/eigentiki-blender-v7-atlas
tags:
  - arxiv:2612.12474
  - blender
  - geometry-nodes
  - atlas
  - scale-anchors
---

# Eigentiki v7 Atlas Studio: Unified `0 / 1 / 4` View Spectrum, Metric Scale Anchors, and Coarse to Fine Keyframe Blender `4.2` Agent

I built this interactive ZeroGPU studio on **`focustiki/eigentiki-v7-atlas-blender`** (`Qwen/Qwen2.5-VL-7B-Instruct` LoRA) and **`depth-anything/Depth-Anything-V2-Small-hf`** by adapting World Labs **`Atlas: Autoregressive View Synthesis from Reconstruction to Generation`** (https://arxiv.org/abs/2612.12474) directly to executable headless Blender `4.2.3 LTS` Python, **Geometry Nodes**, and rotatable `.glb` 3D scenes.

* **`0` Views (`Text Only + RICE Null S`):** Generates grounded, collision free 3D Blender `4.2` scenes directly from text.
* **`1` View (`Single Photo + 16 FPS Metric Scale Anchors`):** Extracts `16` Farthest Point Sampled `(u, v, z_m, log2_z)` metric depth anchors (via Blender `4.2` BVH ray casting or `Depth-Anything-V2-Small-hf` on user uploaded 2D photos) to solve single view scale ambiguity.
* **`4` Views (`2x2 Calibrated Grid + RICE SE(3) Poses + Ortho Visual Hull`):** Reconstructs exact `[X, Y, Z]` metric spans and multi branch Geometry Nodes assemblies via coarse to fine keyframe visual checks.
