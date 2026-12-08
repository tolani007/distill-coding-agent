---
title: Eigentiki v5 Studio
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
short_description: Live 3D Blender 4.2 and Python SWE coding agent
python_version: "3.12"
startup_duration_timeout: 1h
pinned: true
models:
  - focustiki/eigentiki-v5-blender
  - focustiki/eigentiki-v4-pi
  - unsloth/gemma-2-9b-it
---

# Eigentiki v5 Studio: Compare Base Gemma 2 9B vs Trained 3D Blender 4.2 LTS Agent

I built this interactive ZeroGPU studio so anyone can test my two `Gemma 2 9B` multi turn coding agents and compare them directly against the untrained **`unsloth/gemma-2-9b-it`** base model live in the browser:

1. **`focustiki/eigentiki-v5-blender`:** Solved **`30 / 30` (`100.0%`)** across all five headless Blender `4.2.3 LTS` (`bpy`) 3D families (`bmesh_geometry`, `hierarchy_constraints`, `shader_nodes`, `camera_render`, `asset_export`) and **`4 / 25` (`16.0%`)** on the strict read only `tests/` Python repository benchmark.
2. **`focustiki/eigentiki-v4-pi`:** Doubled `focustiki/eigentiki-v3` (`1 / 16` -> **`2 / 16` = `12.50%`**) on gold verified containerized `princeton-nlp/SWE-bench_Verified` open source repositories and reached **`9 / 10` (`90.0%`)** on the SWE dev suite.
3. **`unsloth/gemma-2-9b-it` (Base Model, No LoRA):** Available in Tab 1 for 1 click head to head comparison against the trained agent on the exact same buggy workspace and read only `pytest` + Blender `4.2.3 LTS` verifier.

Every run executes real multi turn `bash`, `read`, `write`, and `edit` tool calls inside an isolated temporary folder with read only `tests/` protection (`safeagents`), runs real `pytest` and headless Blender `4.2.3 LTS` verifiers, and renders both a `256x256` Cycles PNG and an interactive 3D `.obj` mesh.
