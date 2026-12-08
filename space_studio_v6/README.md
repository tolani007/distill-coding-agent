---
title: Eigentiki v6 Blender VL Studio
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
short_description: 4 view visual 3D Blender 4.2 and GeoNodes VL agent
python_version: "3.12"
startup_duration_timeout: 1h
pinned: true
models:
  - focustiki/eigentiki-v6-blender-vl
  - Qwen/Qwen2.5-VL-7B-Instruct
datasets:
  - focustiki/eigentiki-blender-v6-grpo
---

# Eigentiki v6 Studio: 4 View Visual Feedback, Geometry Nodes, and Multi Object 3D Blender 4.2 Agent

I built this interactive ZeroGPU studio on **`Qwen/Qwen2.5-VL-7B-Instruct`** + **`focustiki/eigentiki-v6-blender-vl`** so anyone can watch a Vision Language coding agent build, render from four camera angles (`FRONT`, `SIDE`, `TOP`, `ANGLED`), inspect its own `512x512` `2x2` render grid, verify exact 3D mesh rules (zero floating parts via ground BFS and zero colliding walls via inward shrunk BVH), and export `.glb` 3D scenes live in headless Blender `4.2.3 LTS`.
