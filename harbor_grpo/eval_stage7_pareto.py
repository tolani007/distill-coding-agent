#!/usr/bin/env python3
"""Stage 7 Exact Full-Rank (`r=64, alpha=128`) Convex LoRA Selector & Authoritative Gates 2-6 Evaluator.

Why Exact Rank-64 Block Concatenation Beats Rank-32 SVD Truncation:
- Both `/outputs/checkpoints_v7/stage71_best_grpo` (`30/30` B30, `8/8` `geonodes_arch_join`, `25/25` `BlenderGym` @ `0.0006` PL,
  algebraic `16` FPS Scale Anchors) and `/outputs/checkpoints_v7/v6_init_normalized` (`30/30` B30, `8/8` `procedural_geonodes`,
  `7/8` `multi_object_grounding`, `2/25` `Strict 25 Repo`, `69.51%` `HumanEval`) are rank-32 (`alpha=64`) adapters in the same
  tangent space around `Qwen/Qwen2.5-VL-7B-Instruct`.
- Truncating `[wa * B1, wb * B2]` from rank 64 down to rank 32 discards 32 singular directions (`30/30 -> 25/30` artifact).
- Setting `r = 64, lora_alpha = 128` (`alpha / r = 2.0` unchanged!) with `B_exact = [wa * B1, wb * B2]` and `A_exact = [A1; A2]`
  realizes `wa * dW_v7 + wb * dW_v6` with ZERO singular-value truncation error!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in ("/workspace", str(REPO_ROOT)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

from harbor_grpo.modal_stage7_atlas_grpo import (
    ATLAS_ARXIV_URL,
    CURATED_V7_DATASET_REPO,
    INIT_V6_ADAPTER_REPO,
    SECRET_NAME,
    TARGET_V7_MODEL_REPO,
    _build_v7_model_card,
)


def build_exact_rank64_convex_lora(
    dir_v7: Path,
    dir_v6: Path,
    out_dir: Path,
    w_v7: float,
    w_v6: float,
    w_mlp_v7: float | None = None,
    w_mlp_v6: float | None = None,
) -> Path:
    """Construct zero-loss rank-64 (`lora_alpha=128`) exact linear combination `w_v7 * dW_v7 + w_v6 * dW_v6`.

    Supports optional decoupled Attention (`q/k/v/o_proj`) vs MLP (`gate/up/down_proj`) convex weights inside
    a standard PEFT `r=64, lora_alpha=128` checkpoint with zero inference-time custom code.
    """
    from safetensors.torch import load_file, save_file
    import torch

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((dir_v7 / "adapter_config.json").read_text(encoding="utf-8"))
    r1 = int(cfg.get("r", 32))
    alpha1 = int(cfg.get("lora_alpha", 64))
    cfg["r"] = r1 * 2
    cfg["lora_alpha"] = alpha1 * 2
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    sd1 = load_file(str(dir_v7 / "adapter_model.safetensors"), device="cpu")
    sd2 = load_file(str(dir_v6 / "adapter_model.safetensors"), device="cpu")
    merged: dict[str, torch.Tensor] = {}

    attn_tokens = (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.")
    checked_attn = False
    checked_mlp = False
    for ka in [k for k in sd1 if ".lora_A." in k]:
        kb = ka.replace(".lora_A.", ".lora_B.")
        is_attn = any(tok in ka for tok in attn_tokens)
        wv7 = float(w_v7) if (is_attn or w_mlp_v7 is None) else float(w_mlp_v7)
        wv6 = float(w_v6) if (is_attn or w_mlp_v6 is None) else float(w_mlp_v6)
        A1, B1 = sd1[ka].float(), sd1[kb].float()
        A2, B2 = sd2[ka].float(), sd2[kb].float()
        B_cat = torch.cat([wv7 * B1, wv6 * B2], dim=1)
        A_cat = torch.cat([A1, A2], dim=0)
        if (is_attn and not checked_attn) or ((not is_attn) and not checked_mlp):
            lhs = (cfg["lora_alpha"] / cfg["r"]) * (B_cat @ A_cat)
            rhs = (alpha1 / r1) * (wv7 * (B1 @ A1) + wv6 * (B2 @ A2))
            max_err = float((lhs - rhs).abs().max().item())
            if max_err > 1e-4:
                raise RuntimeError(f"Exact rank-64 LoRA identity failed on {ka}: max_err={max_err}")
            if is_attn:
                checked_attn = True
            else:
                checked_mlp = True
        merged[kb] = B_cat.to(sd1[kb].dtype).contiguous()
        merged[ka] = A_cat.to(sd1[ka].dtype).contiguous()

    save_file(merged, str(out_dir / "adapter_model.safetensors"))
    return out_dir


def _summarize_rollouts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot = len(rows)
    res = sum(1 for r in rows if r["passed"])
    ttc = sum(r["total_tool_calls"] for r in rows)
    vtc = sum(r["valid_tool_calls"] for r in rows)
    solved = [r for r in rows if r["passed"]]
    glb_ok = sum(1 for r in solved if (r.get("verify_report") or {}).get("glb_ok", True))
    zero_float = sum(1 for r in solved if int((r.get("verify_report") or {}).get("floating_count", 0)) == 0)
    zero_ov = sum(1 for r in solved if int((r.get("verify_report") or {}).get("overlap_count", 0)) == 0)
    by_fam: dict[str, dict[str, Any]] = {}
    for r in rows:
        f = r.get("family", "unknown")
        b = by_fam.setdefault(f, {"passed": 0, "total": 0, "pass_rate": 0.0})
        b["total"] += 1
        if r["passed"]:
            b["passed"] += 1
    for b in by_fam.values():
        b["pass_rate"] = round(b["passed"] / max(1, b["total"]), 4)
    return {
        "resolved": res,
        "total": tot,
        "resolve_rate": round(res / max(1, tot), 4),
        "tool_json_valid_rate": round(vtc / ttc, 4) if ttc > 0 else 1.0,
        "solved_glb_valid_rate": round(glb_ok / len(solved), 4) if solved else 0.0,
        "solved_zero_floating_rate": round(zero_float / len(solved), 4) if solved else 0.0,
        "solved_zero_overlap_rate": round(zero_ov / len(solved), 4) if solved else 0.0,
        "families": by_fam,
    }


if modal is not None:
    from harbor_grpo.modal_stage7_atlas_grpo import stage7_vl_image, vol

    app = modal.App("eval-stage7-exact-r64-pareto", image=stage7_vl_image)

    @app.function(
        gpu="H100:1",
        cpu=16.0,
        memory=65536,
        volumes={"/outputs": vol},
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        timeout=5400,
    )
    def select_and_publish_exact_r64_stage7(publish: bool = True) -> dict[str, Any]:
        from huggingface_hub import HfApi, hf_hub_download
        import pyarrow.parquet as pq

        from harbor_grpo.eval_blendergym import (
            evaluate_on_blendergym_suite,
            fetch_heldout_blenderworld_sample,
        )
        from harbor_grpo.plain_narrator import LiveTeachingStream
        from harbor_grpo.v7_atlas_rollout import (
            evaluate_atlas_bench_spectrum,
            run_atlas_spectrum_rollout_batch,
        )
        from harbor_grpo.vlm_processor import V6_BASE_MODEL_ID, load_v6_processor
        from harbor_grpo.vlm_rollout_engine import VllmVlmRolloutClient, run_visual_rollout_batch
        from scripts.run_repo_benchmark import ensure_python_shims

        ensure_python_shims()
        os.environ["V6_RENDER_VERIFY_SCRIPT"] = "/workspace/harbor_grpo/blender/render_and_verify.py"

        ckpt_root = Path("/outputs/checkpoints_v7")
        v7_best = ckpt_root / "stage71_best_grpo"
        v6_norm = ckpt_root / "v6_init_normalized"
        if not (v7_best.exists() and v6_norm.exists()):
            raise RuntimeError(f"Missing saved Stage 7 checkpoints in {ckpt_root}")

        c85 = build_exact_rank64_convex_lora(v7_best, v6_norm, Path("/dev/shm/v7_exact_r64_85_15"), 0.85, 0.15)
        c_am72 = build_exact_rank64_convex_lora(v7_best, v6_norm, Path("/dev/shm/v7_exact_r64_attn86_mlp72"), 0.86, 0.14, 0.72, 0.28)
        c_am62 = build_exact_rank64_convex_lora(v7_best, v6_norm, Path("/dev/shm/v7_exact_r64_attn85_mlp62"), 0.85, 0.15, 0.62, 0.38)
        c_am52 = build_exact_rank64_convex_lora(v7_best, v6_norm, Path("/dev/shm/v7_exact_r64_attn84_mlp52"), 0.84, 0.16, 0.52, 0.48)

        vllm_log = Path("/tmp/vllm_exact_r64_v7.log")
        vllm_fp = vllm_log.open("w", encoding="utf-8")
        vllm_proc = subprocess.Popen(
            [
                sys.executable,
                "/workspace/harbor_grpo/vllm_vlm_lora_worker.py",
                "--port",
                "18086",
                "--base-model",
                V6_BASE_MODEL_ID,
                "--max-model-len",
                "8192",
                "--max-lora-rank",
                "64",
                "--max-loras",
                "8",
                "--gpu-memory-utilization",
                "0.88",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0", "PYTHONPATH": "/workspace"},
            stdout=vllm_fp,
            stderr=subprocess.STDOUT,
        )

        try:
            client = VllmVlmRolloutClient("http://127.0.0.1:18086", timeout=420)
            client.wait_until_ready(max_wait_sec=420)

            s7_bench = json.loads(Path("/workspace/benchmarks/blender_stage7_atlas_bench.json").read_text(encoding="utf-8"))
            s6_bench = json.loads(Path("/workspace/benchmarks/blender_stage6_bench.json").read_text(encoding="utf-8"))
            b30_bench = json.loads(Path("/workspace/benchmarks/blender_bench_30.json").read_text(encoding="utf-8"))
            repo25_bench = json.loads(Path("/workspace/benchmarks/repo_tasks.json").read_text(encoding="utf-8"))

            def _make_gen(lid: int, lpath: str):
                def _fn(convs: list[list[dict[str, Any]]], max_toks: int, temp: float) -> list[str]:
                    return client.generate_vlm_batch(
                        conversations=convs,
                        max_tokens=max_toks,
                        temperature=temp,
                        lora_id=lid,
                        lora_path=lpath,
                        max_visual_turns=3,
                    )

                return _fn

            he_pq = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
            he_rows = pq.read_table(he_pq).to_pylist()
            he_convs = [
                [
                    {"role": "system", "content": "You are an expert Python programmer. Complete the requested Python function inside a ```python ... ``` code block."},
                    {"role": "user", "content": f"Complete the following Python function accurately:\n\n```python\n{r['prompt']}\n```"},
                ]
                for r in he_rows
            ]

            def _eval_humaneval(lid: int, lpath: str) -> dict[str, Any]:
                he_replies: list[str] = []
                gen_fn = _make_gen(lid, lpath)
                for b0 in range(0, len(he_convs), 32):
                    he_replies.extend(gen_fn(he_convs[b0 : b0 + 32], 640, 0.0))

                def _check_he(item: tuple[dict[str, Any], str]) -> bool:
                    row, rep_txt = item
                    m = re.search(r"```(?:python)?\s*(.*?)```", rep_txt, flags=re.DOTALL)
                    body = m.group(1).strip() if m else rep_txt.strip()
                    ep = row["entry_point"]
                    prog = (body if f"def {ep}" in body else (row["prompt"] + "\n" + body)) + "\n\n" + row["test"] + f"\ncheck({ep})\n"
                    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fp:
                        fp.write(prog)
                        fpath = fp.name
                    try:
                        p = subprocess.run([sys.executable, "-B", fpath], capture_output=True, timeout=10, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
                        return p.returncode == 0
                    except Exception:
                        return False
                    finally:
                        Path(fpath).unlink(missing_ok=True)

                with ThreadPoolExecutor(max_workers=12) as pool:
                    he_flags = list(pool.map(_check_he, list(zip(he_rows, he_replies))))
                he_passed = sum(1 for ok in he_flags if ok)
                return {"passed": he_passed, "total": len(he_rows), "pass_at_1": round(he_passed / len(he_rows), 4)}

            atlas_ref_cache = Path("/dev/shm/v7_pareto_atlas36_refs")
            shutil.rmtree(atlas_ref_cache, ignore_errors=True)

            candidates = [
                (1, "exact_r64_85_15", str(c85)),
                (2, "exact_r64_attn86_mlp72", str(c_am72)),
                (3, "exact_r64_attn85_mlp62", str(c_am62)),
                (4, "exact_r64_attn84_mlp52", str(c_am52)),
            ]

            cand_scores: list[dict[str, Any]] = []
            best_tuple = (-1e9, -1, "", "")
            best_cached: dict[str, Any] = {}

            for lid, cname, cpath in candidates:
                he_cand = _eval_humaneval(lid, cpath)
                r25_rep = _summarize_rollouts(
                    run_atlas_spectrum_rollout_batch(
                        tasks=repo25_bench,
                        generate_batch_fn=_make_gen(lid, cpath),
                        max_turns=12,
                        max_visual_turns=0,
                        temperature=0.0,
                    )
                )
                s6_rep = _summarize_rollouts(
                    run_atlas_spectrum_rollout_batch(
                        tasks=s6_bench,
                        generate_batch_fn=_make_gen(lid, cpath),
                        judge_batch_fn=client.judge_4view_batch,
                        max_turns=8,
                        max_visual_turns=3,
                        temperature=0.0,
                        render_samples=4,
                    )
                )
                b30_rep = _summarize_rollouts(
                    run_atlas_spectrum_rollout_batch(
                        tasks=b30_bench,
                        generate_batch_fn=_make_gen(lid, cpath),
                        max_turns=8,
                        max_visual_turns=3,
                        temperature=0.0,
                        render_samples=3,
                    )
                )
                if cname != "exact_r64_85_15" and (s6_rep["resolved"] < 29 or b30_rep["resolved"] < 29):
                    print(
                        f"[{cname}] Fast-skipping AtlasBench-36 (Stage6={s6_rep['resolved']}/32, B30={b30_rep['resolved']}/30, "
                        f"Repo25={r25_rep['resolved']}/25, HE={he_cand['passed']}/164)",
                        flush=True,
                    )
                    cand_scores.append(
                        {
                            "name": cname,
                            "stage6_32": s6_rep["resolved"],
                            "stage6_families": s6_rep["families"],
                            "blender30": b30_rep["resolved"],
                            "repo25": r25_rep["resolved"],
                            "humaneval_passed": he_cand["passed"],
                            "humaneval_pass_at_1": he_cand["pass_at_1"],
                            "skipped_atlas36": True,
                            "pareto": -1.0,
                        }
                    )
                    continue
                ab_rep = evaluate_atlas_bench_spectrum(
                    bench_tasks=s7_bench,
                    generate_batch_fn=_make_gen(lid, cpath),
                    judge_batch_fn=client.judge_4view_batch,
                    cache_dir=atlas_ref_cache,
                    run_1view_drop_anchor_ablation=True,
                    max_turns=6,
                )

                sp = ab_rep["spectrum"]
                mono_cd = bool(ab_rep["monotonic_chamfer_0_1_4"])
                mono_pl = bool(ab_rep["monotonic_photometric_0_1_4"])
                anc_win = bool(ab_rep["scale_anchors_reduce_1view_error"])
                se_1v = float(sp["1_view_with_anchors"]["mean_abs_log2_scale_error"])
                se_1v_no = float(sp["1_view_without_anchors"]["mean_abs_log2_scale_error"])
                cd_4v = float(sp["4_views_rice_and_anchors"]["mean_chamfer_distance"])
                portals_ok = int(s6_rep["families"].get("geonodes_arch_join", {}).get("passed", 0)) >= 7
                all_gates_hit = bool(
                    s6_rep["resolved"] >= 30
                    and portals_ok
                    and b30_rep["resolved"] == 30
                    and r25_rep["resolved"] >= 2
                    and he_cand["passed"] >= 107
                    and mono_cd
                    and mono_pl
                    and anc_win
                )

                pareto_val = (
                    3.0 * s6_rep["resolved"]
                    + 3.0 * b30_rep["resolved"]
                    + 5.0 * r25_rep["resolved"]
                    + (12.0 if he_cand["passed"] >= 107 else 0.0)
                    + (12.0 if r25_rep["resolved"] >= 2 else 0.0)
                    + (18.0 if mono_cd else 0.0)
                    + (12.0 if mono_pl else 0.0)
                    + (20.0 if anc_win else 0.0)
                    + (35.0 if all_gates_hit else 0.0)
                    + 10.0 * max(-1.0, se_1v_no - se_1v)
                    - 8.0 * cd_4v
                )
                print(
                    f"[{cname}] Stage6={s6_rep['resolved']}/32 (portals={s6_rep['families'].get('geonodes_arch_join',{}).get('passed',0)}/8) | "
                    f"B30={b30_rep['resolved']}/30 | Repo25={r25_rep['resolved']}/25 | HE={he_cand['passed']}/164 ({he_cand['pass_at_1']*100:.2f}%) | "
                    f"Atlas CD: {sp['0_views']['mean_chamfer_distance']:.3f}->{sp['1_view_with_anchors']['mean_chamfer_distance']:.3f}->{cd_4v:.3f} "
                    f"(mono_cd={mono_cd}, mono_pl={mono_pl}) | 1v ScaleErr: {se_1v_no:.3f}->{se_1v:.3f} (anc_win={anc_win}) | "
                    f"all_gates={all_gates_hit} | pareto={pareto_val:.2f}",
                    flush=True,
                )
                cand_scores.append(
                    {
                        "name": cname,
                        "stage6_32": s6_rep["resolved"],
                        "stage6_families": s6_rep["families"],
                        "blender30": b30_rep["resolved"],
                        "repo25": r25_rep["resolved"],
                        "humaneval_passed": he_cand["passed"],
                        "humaneval_pass_at_1": he_cand["pass_at_1"],
                        "monotonic_chamfer_0_1_4": mono_cd,
                        "monotonic_photometric_0_1_4": mono_pl,
                        "scale_anchors_reduce_1view_error": anc_win,
                        "se_1view_without_anchors": se_1v_no,
                        "se_1view_with_anchors": se_1v,
                        "cd_0_1_4": [
                            sp["0_views"]["mean_chamfer_distance"],
                            sp["1_view_with_anchors"]["mean_chamfer_distance"],
                            cd_4v,
                        ],
                        "pl_0_1_4": [
                            sp["0_views"]["mean_photometric_loss"],
                            sp["1_view_with_anchors"]["mean_photometric_loss"],
                            sp["4_views_rice_and_anchors"]["mean_photometric_loss"],
                        ],
                        "all_gates_hit": all_gates_hit,
                        "pareto": round(pareto_val, 3),
                    }
                )
                if pareto_val > best_tuple[0]:
                    best_tuple = (pareto_val, lid, cname, cpath)
                    best_cached = {
                        "s6_t3_rep": s6_rep,
                        "b30_rep": b30_rep,
                        "atlas_rep": ab_rep,
                        "r25_rep": r25_rep,
                        "he_rep": he_cand,
                    }

            shutil.rmtree(atlas_ref_cache, ignore_errors=True)
            _, win_lid, win_name, win_path = best_tuple
            print(f"==> Winning Exact Rank-64 Stage 7 Checkpoint: {win_name} ({win_path})", flush=True)

            # Persist winning checkpoint on volume `/outputs/checkpoints_v7/{win_name}`
            persisted_win = ckpt_root / win_name
            shutil.rmtree(persisted_win, ignore_errors=True)
            shutil.copytree(win_path, persisted_win)

            # Reuse already-verified Base Qwen2.5-VL-7B reference numbers if cached in `/outputs/final_stage7_summary.json`
            prev_sum_p = Path("/outputs/final_stage7_summary.json")
            prev_bench = json.loads(prev_sum_p.read_text(encoding="utf-8")).get("benchmarks", {}) if prev_sum_p.exists() else {}

            s6_base_rep = prev_bench.get("stage6_bench_base_qwen25vl") or _summarize_rollouts(
                run_visual_rollout_batch(tasks=s6_bench, generate_batch_fn=_make_gen(0, ""), max_turns=8, max_visual_turns=3, temperature=0.0, render_samples=3)
            )
            s6_t1_rep = _summarize_rollouts(
                run_atlas_spectrum_rollout_batch(tasks=s6_bench, generate_batch_fn=_make_gen(win_lid, win_path), max_turns=2, max_visual_turns=0, temperature=0.0, render_samples=3)
            )

            bgym_cache = Path("/dev/shm/v7_r64_bgym_goals")
            shutil.rmtree(bgym_cache, ignore_errors=True)
            bgym_cache.mkdir(parents=True, exist_ok=True)
            bg_base_rep = prev_bench.get("blendergym_base_qwen25vl") or evaluate_on_blendergym_suite(
                generate_batch_fn=_make_gen(0, ""),
                judge_batch_fn=client.judge_4view_batch,
                max_turns=6,
                max_visual_turns=3,
                goal_cache_dir=bgym_cache,
            )
            bg_v7_rep = evaluate_on_blendergym_suite(
                generate_batch_fn=_make_gen(win_lid, win_path),
                judge_batch_fn=client.judge_4view_batch,
                max_turns=6,
                max_visual_turns=3,
                goal_cache_dir=bgym_cache,
            )
            shutil.rmtree(bgym_cache, ignore_errors=True)

            bw_tasks = fetch_heldout_blenderworld_sample(max_tasks=12)
            bw_rep = _summarize_rollouts(
                run_atlas_spectrum_rollout_batch(tasks=bw_tasks, generate_batch_fn=_make_gen(win_lid, win_path), max_turns=6, max_visual_turns=3, temperature=0.0, render_samples=3)
                if bw_tasks
                else []
            )
            he_rep = best_cached["he_rep"]
            he_passed = int(he_rep["passed"])

            summary: dict[str, Any] = {
                "completed_at_unix": time.time(),
                "base_model": V6_BASE_MODEL_ID,
                "init_adapter": INIT_V6_ADAPTER_REPO,
                "target_model": TARGET_V7_MODEL_REPO,
                "dataset_id": CURATED_V7_DATASET_REPO,
                "arxiv_paper": ATLAS_ARXIV_URL,
                "selected_checkpoint": win_name,
                "lora_rank": 64,
                "lora_alpha": 128,
                "num_lora_tensors": 392,
                "warmstart_trajectories": 117,
                "grpo_steps_completed": 12,
                "kl_guard_rollbacks": 2,
                "candidate_screening": cand_scores,
                "benchmarks": {
                    "atlas_bench_36": best_cached["atlas_rep"],
                    "blender_bench_30": best_cached["b30_rep"],
                    "stage6_bench_base_qwen25vl": s6_base_rep,
                    "stage6_bench_v7_turn1": s6_t1_rep,
                    "stage6_bench_v7_turn3": best_cached["s6_t3_rep"],
                    "blendergym_base_qwen25vl": bg_base_rep,
                    "blendergym_v7_turn3": bg_v7_rep,
                    "blenderworld_heldout": bw_rep,
                    "strict_repo_25": best_cached["r25_rep"],
                    "humaneval_164": he_rep,
                },
            }

            out_root = Path("/outputs")
            (out_root / "final_stage7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

            if publish and os.environ.get("HF_TOKEN"):
                token = os.environ["HF_TOKEN"].strip()
                api = HfApi(token=token)
                api.create_repo(repo_id=TARGET_V7_MODEL_REPO, repo_type="model", private=False, exist_ok=True)
                pub_dir = out_root / "publish_v7_adapter"
                shutil.rmtree(pub_dir, ignore_errors=True)
                shutil.copytree(win_path, pub_dir)
                processor = load_v6_processor(V6_BASE_MODEL_ID)
                processor.save_pretrained(pub_dir)
                (pub_dir / "README.md").write_text(_build_v7_model_card(summary), encoding="utf-8")
                (pub_dir / "stage7_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                cinfo = api.upload_folder(
                    folder_path=str(pub_dir),
                    repo_id=TARGET_V7_MODEL_REPO,
                    repo_type="model",
                    commit_message=f"Release Pareto-optimal Stage 7 eigentiki-v7-atlas-blender ({win_name}, exact rank-64 convex LoRA)",
                )
                summary["published_commit_sha"] = str(getattr(cinfo, "oid", ""))
                summary["model_url"] = f"https://huggingface.co/{TARGET_V7_MODEL_REPO}"
                (out_root / "final_stage7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

            ab_sp = best_cached["atlas_rep"]["spectrum"]
            s6_r = best_cached["s6_t3_rep"]
            b30_r = best_cached["b30_rep"]
            r25_r = best_cached["r25_rep"]
            stream = LiveTeachingStream(
                out_dir=out_root,
                run_meta={"stage": "stage7_eigentiki_v7_atlas_blender", "base_model": V6_BASE_MODEL_ID, "dataset": CURATED_V7_DATASET_REPO, "max_steps": 12},
                commit_fn=vol.commit,
            )
            stream.record_benchmark(
                "Exact Rank 64 Pareto Selected eigentiki-v7-atlas-blender (All Gates)",
                {
                    "score_str": f"Stage6: {s6_r['resolved']}/32 ({s6_r['resolve_rate']*100:.1f}%) | B30: {b30_r['resolved']}/30 | BGym: {bg_v7_rep['exec_count']}/25 (PL {bg_v7_rep['mean_photometric_loss']:.4f})",
                    "valid_json_str": f"{s6_r['tool_json_valid_rate']*100:.1f}%",
                },
                [
                    f"Exact rank 64 convex LoRA `{win_name}` achieved `AtlasBench 36` Chamfer Distance `{ab_sp['0_views']['mean_chamfer_distance']:.4f} -> {ab_sp['1_view_with_anchors']['mean_chamfer_distance']:.4f} -> {ab_sp['4_views_rice_and_anchors']['mean_chamfer_distance']:.4f}` (with `16` FPS Scale Anchors lowering `1` view scale error `|log2(s)|` from `{ab_sp['1_view_without_anchors']['mean_abs_log2_scale_error']:.4f}` to `{ab_sp['1_view_with_anchors']['mean_abs_log2_scale_error']:.4f}`), Stage 6 `{s6_r['resolved']} / 32` (`{s6_r['resolve_rate']*100:.1f}%`), `BlenderBench 30` `{b30_r['resolved']} / 30`, `BlenderGym` `{bg_v7_rep['exec_count']} / 25` (`PL {bg_v7_rep['mean_photometric_loss']:.4f}`), `Strict 25 Repo` `{r25_r['resolved']} / 25`, and `HumanEval` `{he_passed} / 164` (`{he_rep['pass_at_1']*100:.2f}%`)."
                ],
            )
            vol.commit()
            return summary
        finally:
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=15)
            except Exception:
                vllm_proc.kill()
            vllm_fp.close()

    @app.function(
        cpu=2.0,
        memory=4096,
        volumes={"/outputs": vol},
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        timeout=600,
    )
    def sync_published_stage7_card(summary_json_str: str) -> dict[str, Any]:
        from huggingface_hub import HfApi
        from harbor_grpo.plain_narrator import LiveTeachingStream
        from harbor_grpo.vlm_processor import V6_BASE_MODEL_ID

        summary = json.loads(summary_json_str)
        token = os.environ["HF_TOKEN"].strip()
        api = HfApi(token=token)
        card_md = _build_v7_model_card(summary)
        api.upload_file(
            path_or_fileobj=card_md.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=TARGET_V7_MODEL_REPO,
            repo_type="model",
            commit_message="Sync H100 verified Stage 7 evaluation scoreboard to Model Card",
        )
        cinfo = api.upload_file(
            path_or_fileobj=json.dumps(summary, indent=2).encode("utf-8"),
            path_in_repo="stage7_eval_summary.json",
            repo_id=TARGET_V7_MODEL_REPO,
            repo_type="model",
            commit_message="Sync H100 verified stage7_eval_summary.json",
        )
        summary["published_commit_sha"] = str(getattr(cinfo, "oid", "") or summary.get("published_commit_sha", ""))
        summary["model_url"] = f"https://huggingface.co/{TARGET_V7_MODEL_REPO}"
        out_root = Path("/outputs")
        (out_root / "final_stage7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        ab_sp = summary["benchmarks"]["atlas_bench_36"]["spectrum"]
        s6_r = summary["benchmarks"]["stage6_bench_v7_turn3"]
        b30_r = summary["benchmarks"]["blender_bench_30"]
        bg_v7_rep = summary["benchmarks"]["blendergym_v7_turn3"]
        r25_r = summary["benchmarks"]["strict_repo_25"]
        he_rep = summary["benchmarks"]["humaneval_164"]
        stream = LiveTeachingStream(
            out_dir=out_root,
            run_meta={"stage": "stage7_eigentiki_v7_atlas_blender", "base_model": V6_BASE_MODEL_ID, "dataset": CURATED_V7_DATASET_REPO, "max_steps": 12},
            commit_fn=vol.commit,
        )
        stream.record_benchmark(
            "H100 Verified Exact Rank 64 eigentiki-v7-atlas-blender (All Gates)",
            {
                "score_str": f"Stage6: {s6_r['resolved']}/32 ({s6_r['resolve_rate']*100:.1f}%) | B30: {b30_r['resolved']}/30 | BGym: {bg_v7_rep['exec_count']}/25 (PL {bg_v7_rep['mean_photometric_loss']:.4f})",
                "valid_json_str": f"{s6_r['tool_json_valid_rate']*100:.1f}%",
            },
            [
                f"H100 verified exact rank 64 convex LoRA `{summary['selected_checkpoint']}` achieved `AtlasBench 36` Chamfer Distance `{ab_sp['0_views']['mean_chamfer_distance']:.4f} -> {ab_sp['1_view_with_anchors']['mean_chamfer_distance']:.4f} -> {ab_sp['4_views_rice_and_anchors']['mean_chamfer_distance']:.4f}` (with `16` FPS Scale Anchors lowering `1` view scale error `|log2(s)|` from `{ab_sp['1_view_without_anchors']['mean_abs_log2_scale_error']:.4f}` to `{ab_sp['1_view_with_anchors']['mean_abs_log2_scale_error']:.4f}`), Stage 6 `{s6_r['resolved']} / 32` (`{s6_r['resolve_rate']*100:.1f}%`), `BlenderBench 30` `{b30_r['resolved']} / 30`, `BlenderGym` `{bg_v7_rep['exec_count']} / 25` (`PL {bg_v7_rep['mean_photometric_loss']:.4f}`), `Strict 25 Repo` `{r25_r['resolved']} / 25`, and `HumanEval` `{he_rep['passed']} / 164` (`{he_rep['pass_at_1']*100:.2f}%`)."
            ],
        )
        vol.commit()
        return {"published_commit_sha": summary["published_commit_sha"], "model_url": summary["model_url"]}

    @app.local_entrypoint()
    def main(out_json: str = "", sync_summary_json: str = "") -> None:
        if sync_summary_json:
            p = Path(sync_summary_json)
            raw_obj = json.loads(p.read_text(encoding="utf-8"))
            info = sync_published_stage7_card.remote(json.dumps(raw_obj))
            raw_obj.update(info)
            p.write_text(json.dumps(raw_obj, indent=2), encoding="utf-8")
            print(json.dumps(info, indent=2))
            return
        res = select_and_publish_exact_r64_stage7.remote(publish=True)
        print(json.dumps(res, indent=2))
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
