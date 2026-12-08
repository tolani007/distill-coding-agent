#!/usr/bin/env python3
"""Dedicated GPU 0 vLLM + PunicaWrapperGPU Multi-LoRA Rollout Server for Eigentiki v4.

Runs in an isolated `CUDA_VISIBLE_DEVICES=0` process alongside the GPU 1 (`CUDA_VISIBLE_DEVICES=1`) PyTorch
Clipped GRPO trainer. Accepts pre-tokenized ChatML `prompts_token_ids` (`<|im_start|>=106`, `<|im_end|>=1`)
and hot-swaps updated LoRA checkpoints from `/dev/shm` on every GRPO step via `LoRARequest(name, lora_id, lora_path)`
at ~550 to 2,500 tokens/sec with CUDA graphs and PagedAttention.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import sys

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


def main() -> None:
    parser = argparse.ArgumentParser(description="Start GPU 0 vLLM Multi-LoRA rollout worker.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--base-model", default="unsloth/gemma-2-9b-it")
    parser.add_argument("--init-adapter", default="focustiki/eigentiki-v3")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--max-loras", type=int, default=6)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import PreTrainedTokenizerFast
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tfile = hf_hub_download(args.init_adapter, "tokenizer.json")
    tok = PreTrainedTokenizerFast(
        tokenizer_file=tfile,
        bos_token="<bos>",
        eos_token="<|im_end|>",
        pad_token="<pad>",
        unk_token="<unk>",
        mask_token="<mask>",
        model_max_length=args.max_model_len,
    )
    tok_dir = "/tmp/eigentiki_vllm_fast_tok"
    tok.save_pretrained(tok_dir)
    init_lora_dir = snapshot_download(args.init_adapter)

    llm = LLM(
        model=args.base_model,
        tokenizer=tok_dir,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        enable_lora=True,
        max_lora_rank=args.max_lora_rank,
        max_loras=args.max_loras,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *log_args) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/generate":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            prompts_ids: list[list[int]] = payload["prompts_token_ids"]
            if not prompts_ids:
                body = json.dumps({"replies": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            temp = float(payload.get("temperature", 0.0))
            max_toks = int(payload.get("max_tokens", 1024))
            lora_id = int(payload.get("lora_id", 1))
            lora_path = str(payload.get("lora_path", "") or init_lora_dir)

            if temp > 0.0:
                sp = SamplingParams(
                    temperature=temp,
                    top_p=0.95,
                    max_tokens=max_toks,
                    stop_token_ids=[1],
                )
            else:
                sp = SamplingParams(
                    temperature=0.0,
                    max_tokens=max_toks,
                    stop_token_ids=[1],
                )

            lreq = LoRARequest(f"eigentiki_lora_{lora_id}", lora_id, lora_path)
            prompts_obj = [{"prompt_token_ids": p} for p in prompts_ids]
            outs = llm.generate(prompts_obj, sp, lora_request=lreq, use_tqdm=False)
            replies = [tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True) for o in outs]

            body = json.dumps({"replies": replies}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer((args.host, args.port), _Handler)
    print(f"[vllm_lora_worker] ready on http://{args.host}:{args.port}", flush=True)
    sys.stdout.flush()
    srv.serve_forever()


if __name__ == "__main__":
    main()
