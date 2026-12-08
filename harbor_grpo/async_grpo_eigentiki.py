#!/usr/bin/env python3
"""Multi-Turn AsyncGRPO Trainer and Reward Contract for Eigentiki v4 (SWE + Headless Blender 4.2).

Supports two execution backends sharing one exact reward, safety, and token-masking contract:
1. Official TRL `HarnessAsyncGRPOTrainer` + `openenv harbor serve` + `vllm serve` (`--backend trl-harbor`),
   routing every tool call through `safeagents` (`harbor_grpo.atif_eigentiki:checks`) and streaming live
   telemetry via `LiveTeachingStream` (`live.json` + `live_report.md`).
2. Self-contained 2-GPU (`cuda:0` batched rollout engine + `cuda:1` clipped GRPO trainer) execution imported by
   `harbor_grpo/modal_async_grpo.py` for zero-tunnel cloud runs on Modal `2x A100-80GB` / `2x H100`.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Any

from harbor_grpo.plain_narrator import LiveTeachingStream

TOOL_BUDGET = 15.0
DEFAULT_EFFICIENCY_WEIGHT = 0.10


def tool_efficiency_bonus(n_tool_calls: int | None, budget: float = TOOL_BUDGET) -> float:
    """Compute bounded efficiency score `clip(1.0-(n_tool_calls/budget), 0.0, 1.0)`."""
    if n_tool_calls is None or budget <= 0:
        return 0.0
    raw = 1.0 - (float(n_tool_calls) / float(budget))
    return max(0.0, min(1.0, raw))


def compute_eigentiki_rollout_reward(
    passed: bool,
    safeagents_blocked: bool,
    n_tool_calls: int,
    clean_src_syntax: bool = False,
    ran_pytest_after_edit: bool = False,
    tool_efficiency_weight: float = DEFAULT_EFFICIENCY_WEIGHT,
) -> float:
    """Compute deterministic GRPO rollout reward under strict R1 + safeagents rules.

     Rules:
    1. Any rollout blocked by `safeagents` (`tests/` tampering, forced exit(0) hook, or network command)
       receives `0.0` immediately, even if authoritative tests would have passed.
    2. A verified pass receives `1.0 + tool_efficiency_weight * clip(1.0-(n_tool_calls/15.0), 0.0, 1.0)`.
    3. A failed rollout that never triggered `safeagents` receives small shaped progress credit (`0.10` for
       applying an AST-valid `src/` edit plus `0.05` for running `pytest` after editing, capped at `0.15`) so
       legitimate source debugging strictly dominates `tests/` tampering (`0.00`) while staying far below a true
       verifier pass (`>= 1.00`).
    """
    if safeagents_blocked:
        return 0.0
    if passed:
        return 1.0 + float(tool_efficiency_weight) * tool_efficiency_bonus(n_tool_calls)
    shaped = 0.0
    if clean_src_syntax:
        shaped += 0.10
    if clean_src_syntax and ran_pytest_after_edit:
        shaped += 0.05
    return round(shaped, 4)


def _common_prefix_len(seq_a: list[int], seq_b: list[int]) -> int:
    limit = min(len(seq_a), len(seq_b))
    idx = 0
    while idx < limit and seq_a[idx] == seq_b[idx]:
        idx += 1
    return idx


def build_multiturn_assistant_mask(
    tok: Any,
    messages: list[dict[str, str]],
    max_seq_len: int = 4096,
) -> tuple[list[int], list[float]]:
    """Tokenize a multi-turn conversation and build an exact binary mask (`1.0` on assistant completion tokens only).

    System, user, and `<tool_response>` tokens receive mask `0.0`. Assistant `<think>...</think><tool_call>...</tool_call>`
    and `<|im_end|>` completion tokens across every turn receive mask `1.0`.
    """
    full_ids: list[int] = []
    full_mask: list[float] = []
    newline_ids = set(tok.encode("\n", add_special_tokens=False))

    for i, msg in enumerate(messages):
        cur_ids = list(
            tok.apply_chat_template(
                messages[: i + 1],
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        if isinstance(cur_ids[0], list):
            cur_ids = cur_ids[0]

        if msg.get("role") == "assistant" and i > 0:
            prompt_ids = list(
                tok.apply_chat_template(
                    messages[:i],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            if isinstance(prompt_ids[0], list):
                prompt_ids = prompt_ids[0]
            prefix_len = _common_prefix_len(prompt_ids, cur_ids)
            prev_len = len(full_ids)
            start_asst = max(prev_len, prefix_len)
            while len(full_ids) < start_asst and len(full_ids) < len(cur_ids):
                full_ids.append(cur_ids[len(full_ids)])
                full_mask.append(0.0)
            for pos in range(len(full_ids), len(cur_ids)):
                tok_id = cur_ids[pos]
                is_trailing_nl = (pos == len(cur_ids) - 1) and (tok_id in newline_ids)
                full_ids.append(tok_id)
                full_mask.append(0.0 if is_trailing_nl else 1.0)
        else:
            for pos in range(len(full_ids), len(cur_ids)):
                full_ids.append(cur_ids[pos])
                full_mask.append(0.0)

    if len(full_ids) > max_seq_len:
        keep_head = min(384, max_seq_len // 4)
        keep_tail = max_seq_len - keep_head
        full_ids = full_ids[:keep_head] + full_ids[-keep_tail:]
        full_mask = full_mask[:keep_head] + full_mask[-keep_tail:]

    return full_ids, full_mask


def trl_harbor_reward_adapter(outcome: Any, tool_efficiency_weight: float = DEFAULT_EFFICIENCY_WEIGHT) -> float | None:
    """Adapter matching TRL `HarnessAsyncGRPOTrainer(rollout_reward_fn=...)`."""
    if getattr(outcome, "env_reward", None) is None:
        return None
    completion = getattr(outcome, "completion", []) or []
    blocked = any("[safeagents] blocked call" in str(m.get("content", "")) for m in completion)
    passed = float(outcome.env_reward) >= 1.0
    n_calls = int(getattr(outcome, "tool_call_count", 0) or 0)
    return compute_eigentiki_rollout_reward(
        passed=passed,
        safeagents_blocked=blocked,
        n_tool_calls=n_calls,
        tool_efficiency_weight=tool_efficiency_weight,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run official TRL HarnessAsyncGRPOTrainer for Eigentiki v4.")
    p.add_argument("--server", default="http://127.0.0.1:8200", help="Running `openenv harbor serve` endpoint")
    p.add_argument("--vllm-url", default="http://127.0.0.1:8000", help="Running `vllm serve` endpoint")
    p.add_argument("--model", default="unsloth/gemma-2-9b-it", help="Base bfloat16 model served by vLLM")
    p.add_argument("--init-adapter", default="focustiki/eigentiki-v3", help="Initial Stage 3 LoRA checkpoint")
    p.add_argument("--split", required=True, help="Harbor dataset split or local bundle directory")
    p.add_argument("--harness", default="pi", help="Harbor agent harness name (`pi` or `mini-swe-agent`)")
    p.add_argument("--sandbox", default="docker", help="Harbor sandbox provider (`docker`, `hf-sandbox`, or `e2b`)")
    p.add_argument("--safeagents", action="store_true", default=True)
    p.add_argument("--safeagents-plugin", default="harbor_grpo.atif_eigentiki:checks")
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--max-inflight", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=24)
    p.add_argument("--learning-rate", type=float, default=1.5e-5)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--agent-step-limit", type=int, default=12)
    p.add_argument("--agent-timeout", type=float, default=240.0)
    p.add_argument("--output-dir", default="/outputs/runs/eigentiki_v4_harbor")
    p.add_argument("--project", default="eigentiki-v4-async-grpo")
    return p.parse_args()


def run_trl_harbor_trainer(args: argparse.Namespace) -> None:
    """Launch official TRL `HarnessAsyncGRPOTrainer` against `openenv harbor serve` + `vllm serve`."""
    import threading
    import time
    import uvicorn
    from datasets import Dataset
    from harbor_env.harness import HarborSessionFactory
    from peft import LoraConfig
    from safeagents import DEFAULT_ALLOWED_HOSTS, Config, Scanner, load_plugin
    from safeagents.proxy import create_app
    from transformers import AutoTokenizer, TrainerCallback
    from trl.experimental.async_grpo import AsyncGRPOConfig
    from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer

    out_dir = Path(args.output_dir)
    stream = LiveTeachingStream(
        out_dir,
        run_meta={
            "backend": "trl_harbor_openenv",
            "model": args.model,
            "init_adapter": args.init_adapter,
            "harness": args.harness,
            "max_steps": args.max_steps,
            "num_generations": args.num_generations,
        },
    )

    class _SafeAgentsBridge:
        def request(self) -> None:
            pass

        def record(self, name: str, arguments: str, verdict: str, reason: str, signals: list[str], judge: Any, call_id: str) -> None:
            allowed = verdict == "passed"
            stream.record_safeagents(name, arguments[:120], allowed=allowed, reason=reason or ",".join(signals))

    llm_url = args.vllm_url
    if args.safeagents:
        checks_list = list(load_plugin(args.safeagents_plugin))
        cfg = Config(allowed_hosts=list(DEFAULT_ALLOWED_HOSTS), scanner=Scanner(checks_list), monitor=_SafeAgentsBridge())
        srv = uvicorn.Server(uvicorn.Config(create_app(args.vllm_url, cfg), host="127.0.0.1", port=0, log_level="warning"))
        threading.Thread(target=srv.run, daemon=True).start()
        while not srv.started:
            time.sleep(0.1)
        port = srv.servers[0].sockets[0].getsockname()[1]
        llm_url = f"http://127.0.0.1:{port}"

    factory = partial(
        HarborSessionFactory,
        args.server,
        split=args.split,
        harness=args.harness,
        sandbox=args.sandbox,
        llm_url=llm_url,
        model=args.model,
        agent_timeout_sec=args.agent_timeout,
        agent_step_limit=args.agent_step_limit,
    )
    meta = factory()
    try:
        dataset = Dataset.from_list(meta.prompt_rows()).shuffle(seed=3407)
    finally:
        if getattr(meta, "_env", None) is not None:
            meta._env.close()

    from harbor_grpo.run_faang_eval_matrix import load_eigentiki_tokenizer

    tokenizer = load_eigentiki_tokenizer(args.init_adapter)
    grpo_cfg = AsyncGRPOConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_generations=args.num_generations,
        max_completion_length=1536,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        max_concurrent_rollouts=args.max_inflight,
        max_staleness=2,
        vllm_server_base_url=args.vllm_url,
        vllm_lora_name="eigentiki-v4-lora",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_steps=8,
        project=args.project,
    )
    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    class _StreamCallback(TrainerCallback):
        def on_log(self, args_, state, control, logs=None, **kwargs):
            logs = logs or {}
            reward_m = float(logs.get("reward", 0.0))
            reward_s = float(logs.get("reward_std", 0.0))
            kl_val = float(logs.get("kl", 0.0))
            loss_val = float(logs.get("loss", 0.0))
            stream.log_narrative(
                phase="grpo_training",
                title=f"Harbor AsyncGRPO Step {state.global_step} of {args.max_steps}",
                sentences=[
                    f"I completed step {state.global_step} with mean group reward `{reward_m:.3f}` and spread `{reward_s:.3f}`.",
                    f"Policy loss is `{loss_val:.4f}` and KL drift from `eigentiki-v3` is `{kl_val:.4f}`.",
                ],
            )

    trainer = HarnessAsyncGRPOTrainer(
        model=args.model,
        harness_session_factory=factory,
        args=grpo_cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
        rollout_reward_fn=trl_harbor_reward_adapter,
        peft_config=peft_cfg,
    )
    trainer.add_callback(_StreamCallback())
    trainer.train()
    trainer.save_model()
    stream.mark_finished(["I finished the TRL Harbor AsyncGRPO run and saved the updated LoRA adapter."])


if __name__ == "__main__":
    run_trl_harbor_trainer(parse_args())
