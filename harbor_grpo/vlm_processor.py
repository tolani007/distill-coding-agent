#!/usr/bin/env python3
"""Stage 6 Native Qwen2.5-VL-7B-Instruct Multimodal Processor, PEFT LoRA Builder, and Assistant Token Masker.

Enforces three critical Stage 6 invariants:
1. Dedicated Qwen2.5-VL special token IDs (`<|im_start|>=151644`, `<|im_end|>=151645`, `<|endoftext|>=151643`,
   `<|image_pad|>=151655`, `stop_token_ids=[151645, 151643]`), never reusing Gemma 2's `[1]` (`"` in Qwen).
2. Vision tower exclusion in PEFT `LoraConfig` (`exclude_modules=r".*visual.*"` + negative-lookahead target regex)
   so zero LoRA tensors ever attach to `model.visual.*` and `vLLM` multi-LoRA hot-swaps cleanly.
3. Pre-processor text compaction (never post-tokenization slicing!) so `<|image_pad|>` token counts always match
   `sum(t * h * w // 4 for t, h, w in image_grid_thw)` identically across rollout and GRPO trainer forward passes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

V6_BASE_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

QWEN25_VL_ENDOFTEXT_ID = 151643
QWEN25_VL_IM_START_ID = 151644
QWEN25_VL_IM_END_ID = 151645
QWEN25_VL_VISION_START_ID = 151652
QWEN25_VL_VISION_END_ID = 151653
QWEN25_VL_IMAGE_PAD_ID = 151655
QWEN25_VL_STOP_TOKEN_IDS = [QWEN25_VL_IM_END_ID, QWEN25_VL_ENDOFTEXT_ID]

V6_MIN_PIXELS = 224 * 224      # 50,176
V6_MAX_PIXELS = 512 * 512      # 262,144 (~336 vision tokens per 512x512 2x2 4-view grid)

# Regex targets LLM attention + MLP projections while strictly excluding `visual.*` ViT blocks across all PEFT versions
V6_LLM_ONLY_LORA_REGEX = r"^(?!.*visual).*\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"

V6_SYSTEM_PROMPT = """You are eigentiki, an expert 3D Blender 4.2 LTS and Python software engineering agent with native vision. You solve 3D graphics and coding tasks by reading files, running commands, editing scripts, inspecting 4-view rendered grids (FRONT, SIDE, TOP, ANGLED), and verifying 3D geometry.

Available tools:
- bash: Execute shell commands. Arguments: {"command": "<shell command>"}
- read: Read file contents. Arguments: {"path": "<file path>"}
- write: Create or overwrite a file. Arguments: {"path": "<file path>", "content": "<file content>"}
- edit: Replace exact text in a file. Arguments: {"path": "<file path>", "oldText": "<exact text>", "newText": "<replacement>"}

Blender 4.2 LTS & Visual Refinement Rules:
- For Geometry Nodes, create sockets with `node_group.interface.new_socket(name=..., in_out='INPUT'|'OUTPUT', socket_type=...)` (never `inputs.new`).
- Use `CYCLES` CPU in headless mode and modern Blender 4.2 `Principled BSDF` socket names.
- When a 4-view render grid (`FRONT`, `SIDE`, `TOP`, `ANGLED`) and 3D mesh report (`floating_count`, `overlap_count`, `world_extents`) appear in `<tool_response>`, inspect all four views carefully to fix floating parts, colliding walls, or wrong proportions before finishing.

Before acting, reason concisely (2 to 4 sentences) inside <think>...</think> tags. To call tools, output a valid JSON list inside <tool_call>...</tool_call> tags. Wait for each <tool_response> before continuing."""


def build_v6_lora_config(r: int = 32, lora_alpha: int = 64, lora_dropout: float = 0.0) -> Any:
    """Create a `peft.LoraConfig` that targets LLM projections and strictly excludes `model.visual.*` ViT layers."""
    from peft import LoraConfig

    return LoraConfig(
        r=int(r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        bias="none",
        target_modules=V6_LLM_ONLY_LORA_REGEX,
        exclude_modules=r".*visual.*",
        task_type="CAUSAL_LM",
    )


def assert_no_visual_lora_parameters(model: Any) -> int:
    """Verify that zero LoRA adapter parameters attached to the vision tower (`visual.*`) and return LLM LoRA tensor count."""
    visual_lora = [name for name, _ in model.named_parameters() if "lora_" in name and "visual" in name]
    if visual_lora:
        raise RuntimeError(f"Vision-tower LoRA leakage detected ({len(visual_lora)} tensors): {visual_lora[:4]}")
    llm_lora = [name for name, _ in model.named_parameters() if "lora_" in name]
    if not llm_lora:
        raise RuntimeError("No LLM LoRA parameters were attached to the model.")
    return len(llm_lora)


def compact_multimodal_messages(
    messages: list[dict[str, Any]],
    max_text_chars: int = 14000,
    max_visual_turns: int = 3,
) -> list[dict[str, Any]]:
    """Bound text length and keep at most `max_visual_turns` images BEFORE calling `Qwen2_5_VLProcessor`.

    Never slices tokenized IDs after image expansion, preventing `<|image_pad|>` vs `image_grid_thw` crashes.
    """
    if not messages:
        return []

    cloned = [dict(m) for m in messages]
    img_indices = [
        idx
        for idx, m in enumerate(cloned)
        if m.get("image_path") and Path(str(m["image_path"])).exists()
    ]
    keep_img_set = set(img_indices[-max(0, int(max_visual_turns)) :]) if max_visual_turns > 0 else set()
    for idx, m in enumerate(cloned):
        if idx not in keep_img_set and "image_path" in m:
            m.pop("image_path", None)

    total_chars = sum(len(str(m.get("content", ""))) for m in cloned)
    if total_chars <= max_text_chars or len(cloned) <= 3:
        return cloned

    # Shrink older tool outputs first (keeping head + tail context) while preserving system, user prompt, and latest 2 turns
    for idx in range(2, max(2, len(cloned) - 2)):
        if total_chars <= max_text_chars:
            break
        if cloned[idx].get("role") == "tool":
            txt = str(cloned[idx].get("content", ""))
            if len(txt) > 700:
                trimmed = txt[:380] + "\n...[compacted earlier tool output]...\n" + txt[-240:]
                total_chars -= len(txt) - len(trimmed)
                cloned[idx]["content"] = trimmed

    # If still over budget, drop oldest middle text-only tool/assistant pairs above index 2
    while total_chars > max_text_chars and len(cloned) > 5:
        drop_idx = next(
            (k for k in range(2, len(cloned) - 2) if not cloned[k].get("image_path")),
            None,
        )
        if drop_idx is None:
            break
        removed = cloned.pop(drop_idx)
        total_chars -= len(str(removed.get("content", "")))

    return cloned


def to_qwen_vl_chat_messages(
    messages: list[dict[str, Any]],
    include_pil_images: bool = False,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Convert internal `system`/`user`/`tool`/`assistant` messages into Qwen2.5-VL multimodal chat structure."""
    from PIL import Image

    qwen_msgs: list[dict[str, Any]] = []
    pil_images: list[Any] = []

    for m in messages:
        role = str(m.get("role", "user"))
        raw_txt = str(m.get("content", "")).strip()
        img_path = m.get("image_path")
        has_img = bool(img_path and Path(str(img_path)).exists())

        if role == "system":
            qwen_msgs.append({"role": "system", "content": [{"type": "text", "text": raw_txt}]})
        elif role in ("user", "tool"):
            txt = f"<tool_response>\n{raw_txt}\n</tool_response>" if role == "tool" else raw_txt
            parts: list[dict[str, Any]] = []
            if has_img:
                abs_p = str(Path(str(img_path)).resolve())
                if include_pil_images:
                    im = Image.open(abs_p).convert("RGB")
                    pil_images.append(im)
                    parts.append({"type": "image", "image": im})
                else:
                    parts.append({"type": "image", "image": f"file://{abs_p}"})
            parts.append({"type": "text", "text": txt})
            qwen_msgs.append({"role": "user", "content": parts})
        elif role == "assistant":
            qwen_msgs.append({"role": "assistant", "content": [{"type": "text", "text": raw_txt}]})

    return qwen_msgs, pil_images


def build_assistant_action_mask(
    input_ids: list[int],
    assistant_header_ids: list[int] | None = None,
    im_start_id: int = QWEN25_VL_IM_START_ID,
    im_end_id: int = QWEN25_VL_IM_END_ID,
    image_pad_id: int = QWEN25_VL_IMAGE_PAD_ID,
) -> list[int]:
    """Return a 0/1 mask equal to `1` strictly on assistant completion tokens (including `<|im_end|>`), `0` everywhere else.

    In Qwen2.5-VL ChatML, every assistant turn starts with `[151644, 77091, 198]` (`<|im_start|>assistant\\n`)
    and ends at `151645` (`<|im_end|>`). Vision pad tokens (`151655`) are unconditionally masked to `0`.
    """
    hdr = assistant_header_ids if assistant_header_ids is not None else [im_start_id, 77091, 198]
    hlen = len(hdr)
    n = len(input_ids)
    mask = [0] * n
    i = 0
    while i <= n - hlen:
        if input_ids[i : i + hlen] == hdr:
            j = i + hlen
            while j < n:
                if input_ids[j] != image_pad_id:
                    mask[j] = 1
                if input_ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return mask


def verify_image_pad_parity(input_ids: list[int], image_grid_thw: Any | None, merge_size: int = 2) -> bool:
    """Assert that `<|image_pad|>` count in `input_ids` matches `sum(t * h * w // merge_size**2)` in `image_grid_thw`."""
    pad_count = sum(1 for tid in input_ids if int(tid) == QWEN25_VL_IMAGE_PAD_ID)
    if image_grid_thw is None:
        return pad_count == 0
    rows = image_grid_thw.tolist() if hasattr(image_grid_thw, "tolist") else list(image_grid_thw)
    expected = sum((int(t) * int(h) * int(w)) // (merge_size * merge_size) for t, h, w in rows)
    return pad_count == expected


def load_v6_processor(model_id: str = V6_BASE_MODEL_ID) -> Any:
    """Load `AutoProcessor` for `Qwen/Qwen2.5-VL-7B-Instruct` with locked `[50176, 262144]` pixel bounds."""
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=V6_MIN_PIXELS,
        max_pixels=V6_MAX_PIXELS,
    )
    if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
        proc.tokenizer.padding_side = "left"
        tok = proc.tokenizer
        if tok.convert_tokens_to_ids("<|im_end|>") != QWEN25_VL_IM_END_ID:
            raise RuntimeError(f"Unexpected <|im_end|> ID for {model_id}: {tok.convert_tokens_to_ids('<|im_end|>')}")
    return proc


def tokenize_multimodal_for_trainer(
    processor: Any,
    messages: list[dict[str, Any]],
    device: Any,
    max_text_chars: int = 14000,
    max_visual_turns: int = 3,
) -> dict[str, Any]:
    """Encode one multi-turn visual trajectory into tensors + exact `action_mask` for SFT or Clipped GRPO."""
    import torch

    compacted = compact_multimodal_messages(messages, max_text_chars=max_text_chars, max_visual_turns=max_visual_turns)
    qwen_msgs, pil_images = to_qwen_vl_chat_messages(compacted, include_pil_images=True)
    prompt_text = processor.apply_chat_template(qwen_msgs, tokenize=False, add_generation_prompt=False)

    if pil_images:
        enc = processor(text=[prompt_text], images=pil_images, padding=True, return_tensors="pt")
    else:
        enc = processor(text=[prompt_text], padding=True, return_tensors="pt")

    ids_list = enc["input_ids"][0].tolist()
    grid_thw = enc.get("image_grid_thw")
    if not verify_image_pad_parity(ids_list, grid_thw):
        raise RuntimeError("Multimodal <|image_pad|> count mismatch against image_grid_thw!")

    tok = processor.tokenizer
    asst_hdr = [QWEN25_VL_IM_START_ID] + list(tok.encode("assistant\n", add_special_tokens=False))
    amask_list = build_assistant_action_mask(ids_list, assistant_header_ids=asst_hdr)

    out: dict[str, Any] = {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "action_mask": torch.tensor([amask_list], dtype=torch.long, device=device),
    }
    if "pixel_values" in enc and enc["pixel_values"] is not None:
        out["pixel_values"] = enc["pixel_values"].to(device)
    if grid_thw is not None:
        out["image_grid_thw"] = grid_thw.to(device)
    return out
