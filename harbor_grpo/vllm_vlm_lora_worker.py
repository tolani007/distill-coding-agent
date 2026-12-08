#!/usr/bin/env python3
"""Dedicated GPU 0 Multimodal vLLM + Frozen 4-View VLM Rubric Judge Server for Stage 6 (`eigentiki-v6-blender-vl`).

Runs in an isolated `CUDA_VISIBLE_DEVICES=0` process alongside the GPU 1 PyTorch Clipped GRPO trainer:
1. `POST /generate_vlm`: Runs batched multi-turn visual rollouts on `Qwen/Qwen2.5-VL-7B-Instruct` with hot-swapped
   LLM-only LoRA checkpoints (`lora_id >= 1`) or frozen base weights (`lora_id == 0`, `lora_request=None`).
2. `POST /judge_4view`: Uses frozen base `Qwen/Qwen2.5-VL-7B-Instruct` (`lora_request=None`, `temperature=0.0`)
   to score each rollout's final `512x512` 2x2 4-view render grid (`FRONT`, `SIDE`, `TOP`, `ANGLED`) against
   a strict 4-axis JSON visual rubric (`[0.0, 1.0]`).
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

for _cand_root in ("/workspace", str(Path(__file__).resolve().parents[1])):
    if Path(_cand_root).exists() and _cand_root not in sys.path:
        sys.path.insert(0, _cand_root)

from harbor_grpo.vlm_processor import (
    QWEN25_VL_STOP_TOKEN_IDS,
    V6_BASE_MODEL_ID,
    V6_MAX_PIXELS,
    V6_MIN_PIXELS,
    compact_multimodal_messages,
    load_v6_processor,
    to_qwen_vl_chat_messages,
)


JUDGE_SYSTEM_PROMPT = (
    "You are a strict 3D computer graphics visual verifier. You inspect a 2x2 4-view Blender render grid "
    "(FRONT top-left, SIDE top-right, TOP bottom-left, ANGLED bottom-right) and score how accurately the rendered "
    "3D scene matches the task specification. Output ONLY a single JSON object with float scores in [0.0, 1.0]: "
    '{"shape_match": 0.0, "grounding_and_spacing": 0.0, "lighting_and_contrast": 0.0, "artifact_free": 0.0, "critique": "..."}'
)


def parse_vlm_judge_json(raw_text: str) -> dict[str, Any]:
    """Extract normalized `[0.0, 1.0]` visual rubric score from the frozen VLM judge output."""
    txt = (raw_text or "").strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        return {"score": 0.0, "valid": False, "critique": txt[:200]}
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return {"score": 0.0, "valid": False, "critique": txt[:200]}

    keys = ("shape_match", "grounding_and_spacing", "lighting_and_contrast", "artifact_free")
    vals: list[float] = []
    for k in keys:
        try:
            v = float(obj.get(k, 0.0))
        except (TypeError, ValueError):
            v = 0.0
        vals.append(min(1.0, max(0.0, v)))
    mean_score = round(sum(vals) / len(vals), 4)
    return {
        "score": mean_score,
        "valid": True,
        "axes": dict(zip(keys, vals)),
        "critique": str(obj.get("critique", ""))[:240],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Start GPU 0 Multimodal Qwen2.5-VL Multi-LoRA + Judge Worker.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18086)
    parser.add_argument("--base-model", default=V6_BASE_MODEL_ID)
    parser.add_argument("--init-adapter", default="")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--max-loras", type=int, default=6)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()

    from PIL import Image
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    processor = load_v6_processor(args.base_model)
    tok = processor.tokenizer

    llm_kwargs: dict[str, Any] = {
        "model": args.base_model,
        "dtype": "bfloat16",
        "max_model_len": args.max_model_len,
        "enable_lora": True,
        "max_lora_rank": args.max_lora_rank,
        "max_loras": args.max_loras,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "limit_mm_per_prompt": {"image": 4},
        "mm_processor_kwargs": {"min_pixels": V6_MIN_PIXELS, "max_pixels": V6_MAX_PIXELS},
    }
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("mm_processor_kwargs", None)
        llm = LLM(**llm_kwargs)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *log_args: Any) -> None:
            return

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": args.base_model})
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))

            if self.path == "/generate_vlm":
                convs: list[list[dict[str, Any]]] = payload.get("conversations", [])
                if not convs:
                    self._send_json(200, {"replies": []})
                    return
                temp = float(payload.get("temperature", 0.0))
                max_toks = int(payload.get("max_tokens", 1280))
                lora_id = int(payload.get("lora_id", 0))
                lora_path = str(payload.get("lora_path", "") or args.init_adapter)
                max_vis = int(payload.get("max_visual_turns", 3))

                sp = SamplingParams(
                    temperature=temp if temp > 0.0 else 0.0,
                    top_p=0.95 if temp > 0.0 else 1.0,
                    max_tokens=max_toks,
                    stop_token_ids=list(QWEN25_VL_STOP_TOKEN_IDS),
                )
                lreq = (
                    LoRARequest(f"eigentiki_v6_lora_{lora_id}", lora_id, lora_path)
                    if (lora_id > 0 and lora_path)
                    else None
                )

                vllm_inputs: list[dict[str, Any]] = []
                for msgs in convs:
                    comp = compact_multimodal_messages(msgs, max_text_chars=14000, max_visual_turns=max_vis)
                    q_msgs, pil_imgs = to_qwen_vl_chat_messages(comp, include_pil_images=True)
                    prompt_str = processor.apply_chat_template(q_msgs, tokenize=False, add_generation_prompt=True)
                    if pil_imgs:
                        vllm_inputs.append({"prompt": prompt_str, "multi_modal_data": {"image": pil_imgs}})
                    else:
                        vllm_inputs.append({"prompt": prompt_str})

                outs = llm.generate(vllm_inputs, sp, lora_request=lreq, use_tqdm=False)
                replies = [tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True).strip() for o in outs]
                self._send_json(200, {"replies": replies})
                return

            if self.path == "/judge_4view":
                items: list[dict[str, Any]] = payload.get("items", [])
                if not items:
                    self._send_json(200, {"judgments": []})
                    return
                sp_j = SamplingParams(
                    temperature=0.0,
                    max_tokens=256,
                    stop_token_ids=list(QWEN25_VL_STOP_TOKEN_IDS),
                )
                judge_inputs: list[dict[str, Any]] = []
                valid_flags: list[bool] = []
                for it in items:
                    grid_p = str(it.get("render_grid_path", ""))
                    t_prompt = str(it.get("task_prompt", ""))
                    if not grid_p or not Path(grid_p).exists():
                        valid_flags.append(False)
                        continue
                    valid_flags.append(True)
                    im = Image.open(grid_p).convert("RGB")
                    j_msgs = [
                        {"role": "system", "content": [{"type": "text", "text": JUDGE_SYSTEM_PROMPT}]},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": im},
                                {
                                    "type": "text",
                                    "text": f"Task specification:\n{t_prompt}\n\nScore the 4-view render grid above as JSON.",
                                },
                            ],
                        },
                    ]
                    p_str = processor.apply_chat_template(j_msgs, tokenize=False, add_generation_prompt=True)
                    judge_inputs.append({"prompt": p_str, "multi_modal_data": {"image": [im]}})

                raw_outs = (
                    llm.generate(judge_inputs, sp_j, lora_request=None, use_tqdm=False) if judge_inputs else []
                )
                out_iter = iter(raw_outs)
                judgments: list[dict[str, Any]] = []
                for ok_flag in valid_flags:
                    if not ok_flag:
                        judgments.append({"score": 0.0, "valid": False, "critique": "missing render_grid_4view.png"})
                    else:
                        o = next(out_iter)
                        txt = tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True).strip()
                        judgments.append(parse_vlm_judge_json(txt))
                self._send_json(200, {"judgments": judgments})
                return

            self.send_response(404)
            self.end_headers()

    srv = HTTPServer((args.host, args.port), _Handler)
    print(f"[vllm_vlm_lora_worker] ready on http://{args.host}:{args.port}", flush=True)
    sys.stdout.flush()
    srv.serve_forever()


if __name__ == "__main__":
    main()
