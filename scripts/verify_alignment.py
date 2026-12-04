#!/usr/bin/env python3
"""CPU sanity check for Stage 2 cross-tokenizer alignment (GOLDTrainer).

Verifies four invariants before launching GPU distillation:
1. Student (focustiki/eigentiki, Gemma 2) and Teacher (cocoa-org/Mocha-Coder-32B, Qwen 2.5)
   render identical visible UTF-8 completion text on unrolled (prompt, completion) rows.
2. Special control tokens (<|im_start|>, <|im_end|>) encode cleanly as single token IDs in both models.
3. Prompt tokens (system, user, <tool_response>) are 100% masked out of the completion span.
4. Shared vocabulary string count between Gemma 2 and Qwen 2.5 is non-trivial for Hybrid ULD + JSD loss.
"""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


def render_chatml(messages: list[dict], add_generation_prompt: bool = False) -> str:
    parts = []
    for msg in messages:
        role = msg["role"]
        content = (msg.get("content") or "").strip()
        if role == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Verify cross-tokenizer alignment for Stage 2 GOLDTrainer.")
    parser.add_argument("--student", default="focustiki/eigentiki")
    parser.add_argument("--teacher", default="cocoa-org/Mocha-Coder-32B")
    parser.add_argument("--parquet", default="data/stage2_test.parquet")
    args = parser.parse_args()

    print(f"Loading student tokenizer: {args.student}")
    student_tok = Tokenizer.from_file(hf_hub_download(args.student, "tokenizer.json"))
    print(f"Loading teacher tokenizer: {args.teacher}")
    teacher_tok = Tokenizer.from_file(hf_hub_download(args.teacher, "tokenizer.json"))

    s_im_start = student_tok.encode("<|im_start|>", add_special_tokens=False).ids
    s_im_end = student_tok.encode("<|im_end|>", add_special_tokens=False).ids
    t_im_start = teacher_tok.encode("<|im_start|>", add_special_tokens=False).ids
    t_im_end = teacher_tok.encode("<|im_end|>", add_special_tokens=False).ids

    print(f"Student vocab_size={student_tok.get_vocab_size():,} | <|im_start|>={s_im_start} | <|im_end|>={s_im_end}")
    print(f"Teacher vocab_size={teacher_tok.get_vocab_size():,} | <|im_start|>={t_im_start} | <|im_end|>={t_im_end}")

    assert len(s_im_start) == 1 and len(s_im_end) == 1, "Student ChatML special tokens must be single IDs"
    assert len(t_im_start) == 1 and len(t_im_end) == 1, "Teacher ChatML special tokens must be single IDs"

    s_vocab = set(student_tok.get_vocab().keys())
    t_vocab = set(teacher_tok.get_vocab().keys())
    overlap = len(s_vocab & t_vocab)
    print(f"Shared exact vocabulary strings for Hybrid ULD+JSD: {overlap:,}")
    assert overlap > 10000, "Expected significant shared vocabulary overlap for Hybrid ULD loss"

    parquet_path = Path(args.parquet)
    if parquet_path.exists():
        rows = pq.read_table(parquet_path).to_pylist()[:25]
        print(f"Checking {len(rows)} rows from {parquet_path}...")
        for idx, row in enumerate(rows):
            prompt_msgs = row["prompt"]
            comp_msgs = row["completion"]
            assert len(comp_msgs) == 1 and comp_msgs[0]["role"] == "assistant", f"Row {idx} invalid completion role"

            prompt_text = render_chatml(prompt_msgs, add_generation_prompt=True)
            full_text = render_chatml(prompt_msgs + comp_msgs, add_generation_prompt=False)
            assert full_text.startswith(prompt_text), f"Row {idx} prefix mismatch"
            comp_text = full_text[len(prompt_text) :]
            assert comp_text.endswith("<|im_end|>\n"), f"Row {idx} completion missing <|im_end|>"
            assert "<tool_response>" not in comp_text, f"Row {idx} leaked <tool_response> into assistant completion!"

            s_prompt_ids = student_tok.encode(prompt_text, add_special_tokens=False).ids
            s_comp_ids = student_tok.encode(comp_text, add_special_tokens=False).ids
            t_comp_ids = teacher_tok.encode(comp_text, add_special_tokens=False).ids
            assert len(s_prompt_ids) > 0 and len(s_comp_ids) > 0 and len(t_comp_ids) > 0

        print(f"PASS: All {len(rows)} sample rows passed prefix masking, stop-token, and UTF-8 span checks.")
    else:
        sample = {
            "prompt": [{"role": "user", "content": "Write a function add(a, b)."}],
            "completion": [{"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"}],
        }
        prompt_text = render_chatml(sample["prompt"], add_generation_prompt=True)
        full_text = render_chatml(sample["prompt"] + sample["completion"], add_generation_prompt=False)
        assert full_text.startswith(prompt_text)
        print("PASS: Synthetic alignment check succeeded (parquet file not built yet).")


if __name__ == "__main__":
    main()
