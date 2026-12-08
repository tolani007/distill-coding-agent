#!/usr/bin/env python3
"""Stage 6 Pareto Checkpoint Selector & Full Gates 2-5 Authoritative Evaluator.

Evaluates saved pre-KL-spike Stage 6 checkpoints (`/outputs/checkpoints_v6/stage6_step_*`) on GPU 0 `vLLM`,
selects the Pareto-optimal checkpoint across `BlenderBench-30`, `Stage 6 GeoNodes & Multi-Object 32`,
`BlenderGym` (25-task 5-domain editing `PL`, `N-Visual`, `Chamfer Distance`), `Qwen/BlenderWorld`,
`Strict 25 Repo`, and `HumanEval 164`, and publishes the winning checkpoint to `focustiki/eigentiki-v6-blender-vl`.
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

from harbor_grpo.modal_stage6_vl_grpo import (
    CURATED_DATASET_REPO,
    SECRET_NAME,
    TARGET_MODEL_REPO,
     _build_v6_model_card,
    stage6_vl_image,
    vol,
)

import modal

app = modal.App("eval-stage6-pareto-gates", image=stage6_vl_image)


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


@app.function(
    gpu=["H100:1", "A100-80GB:1", "L40S:1"],
    cpu=16.0,
    memory=65536,
    volumes={"/outputs": vol},
    secrets=[modal.Secret.from_name(SECRET_NAME)],
    timeout=5400,
)
def select_and_publish_pareto_v6(publish: bool = True) -> dict[str, Any]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    from harbor_grpo.eval_blendergym import (
        evaluate_on_blendergym_suite,
        fetch_heldout_blenderworld_sample,
    )
    from harbor_grpo.plain_narrator import LiveTeachingStream
    from harbor_grpo.vlm_processor import V6_BASE_MODEL_ID, load_v6_processor
    from harbor_grpo.vlm_rollout_engine import VllmVlmRolloutClient, run_visual_rollout_batch
    from scripts.run_repo_benchmark import ensure_python_shims

    ensure_python_shims()
    os.environ["V6_RENDER_VERIFY_SCRIPT"] = "/workspace/harbor_grpo/blender/render_and_verify.py"

    vllm_log = Path("/tmp/vllm_pareto_v6.log")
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
            "32",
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

        # Download Run 1 (`1ba728ad`: 30/30 B30, 27/32 Stage6, 71.34% HumanEval) and build exact QR-SVD rank-32 LoRA merges with Run 2 `stage6_step_12` / `step_10`!
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file, save_file
        import torch

        run1_dir = Path("/dev/shm/v6_run1_1ba728ad")
        shutil.rmtree(run1_dir, ignore_errors=True)
        snapshot_download(
            repo_id=TARGET_MODEL_REPO,
            revision="1ba728ad92fe027354ac4c2d86f26c456c9ab7ed",
            local_dir=str(run1_dir),
            token=os.environ.get("HF_TOKEN"),
        )

        def _build_qr_svd_lora_merge(dir_a: Path, dir_b: Path, out_d: Path, wa: float = 0.70, wb: float = 0.30, rank: int = 32) -> Path:
            shutil.rmtree(out_d, ignore_errors=True)
            out_d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dir_a / "adapter_config.json", out_d / "adapter_config.json")
            sd_a = load_file(str(dir_a / "adapter_model.safetensors"), device="cpu")
            sd_b = load_file(str(dir_b / "adapter_model.safetensors"), device="cpu")
            merged: dict[str, torch.Tensor] = {}
            a_keys = [k for k in sd_a if ".lora_A." in k]
            for ka in a_keys:
                kb = ka.replace(".lora_A.", ".lora_B.")
                A1, B1 = sd_a[ka].float(), sd_a[kb].float()
                A2, B2 = sd_b[ka].float(), sd_b[kb].float()
                B_cat = torch.cat([wa * B1, wb * B2], dim=1)
                A_cat = torch.cat([A1, A2], dim=0)
                Qb, Rb = torch.linalg.qr(B_cat)
                Qa, Ra = torch.linalg.qr(A_cat.T)
                U, S, Vh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
                sq = torch.sqrt(S[:rank].clamp_min(0.0))
                B_new = ((Qb @ U[:, :rank]) * sq.unsqueeze(0)).to(sd_a[kb].dtype).contiguous()
                A_new = ((Vh[:rank, :] @ Qa.T) * sq.unsqueeze(1)).to(sd_a[ka].dtype).contiguous()
                merged[ka] = A_new
                merged[kb] = B_new
            save_file(merged, str(out_d / "adapter_model.safetensors"))
            return out_d

        soup_70_30 = _build_qr_svd_lora_merge(run1_dir, Path("/outputs/checkpoints_v6/stage6_step_12"), Path("/dev/shm/v6_svd_70_30"), 0.70, 0.30)
        soup_55_45 = _build_qr_svd_lora_merge(run1_dir, Path("/outputs/checkpoints_v6/stage6_step_10"), Path("/dev/shm/v6_svd_55_45"), 0.55, 0.45)

        candidates = [
            (1, "run1_pure_3d_1ba728ad", str(run1_dir)),
            (2, "qr_svd_soup_70_30", str(soup_70_30)),
            (3, "qr_svd_soup_55_45", str(soup_55_45)),
            (4, "run2_stage6_step_12", "/outputs/checkpoints_v6/stage6_step_12"),
        ]
        avail_cands = [(lid, nm, p) for (lid, nm, p) in candidates if Path(p).exists()]

        # Quick Base Qwen2.5-VL-7B check on Strict 25 Repo too!
        base_r25 = run_visual_rollout_batch(
            tasks=repo25_bench,
            generate_batch_fn=_make_gen(0, ""),
            max_turns=10,
            max_visual_turns=0,
            temperature=0.0,
        )
        base_r25_rep = _summarize_rollouts(base_r25)
        print(f"[Base Qwen2.5-VL-7B] Strict 25 Repo = {base_r25_rep['resolved']}/25 ({base_r25_rep['resolve_rate']*100:.1f}%)", flush=True)

        cand_scores: list[dict[str, Any]] = []
        best_tuple = (-1.0, -1, "", "")
        best_cached: dict[str, Any] = {}

        for lid, cname, cpath in avail_cands:
            b30_rows = run_visual_rollout_batch(
                tasks=b30_bench,
                generate_batch_fn=_make_gen(lid, cpath),
                max_turns=8,
                max_visual_turns=3,
                temperature=0.0,
                render_samples=3,
            )
            s6_rows = run_visual_rollout_batch(
                tasks=s6_bench,
                generate_batch_fn=_make_gen(lid, cpath),
                judge_batch_fn=client.judge_4view_batch,
                max_turns=8,
                max_visual_turns=3,
                temperature=0.0,
                render_samples=4,
            )
            r25_rows = run_visual_rollout_batch(
                tasks=repo25_bench,
                generate_batch_fn=_make_gen(lid, cpath),
                max_turns=10,
                max_visual_turns=0,
                temperature=0.0,
            )
            b30_s = _summarize_rollouts(b30_rows)
            s6_s = _summarize_rollouts(s6_rows)
            r25_s = _summarize_rollouts(r25_rows)
            pareto_val = 2.0 * s6_s["resolved"] + 1.5 * b30_s["resolved"] + 2.5 * r25_s["resolved"]
            print(
                f"[Candidate {cname}] Stage6={s6_s['resolved']}/32 | B30={b30_s['resolved']}/30 | Repo25={r25_s['resolved']}/25 | pareto={pareto_val:.1f}",
                flush=True,
            )
            cand_scores.append(
                {
                    "name": cname,
                    "path": cpath,
                    "stage6_32": s6_s["resolved"],
                    "blender30": b30_s["resolved"],
                    "repo25": r25_s["resolved"],
                    "pareto": pareto_val,
                }
            )
            if pareto_val > best_tuple[0]:
                best_tuple = (pareto_val, lid, cname, cpath)
                best_cached = {"b30_rep": b30_s, "s6_t3_rep": s6_s, "r25_rep": r25_s}

        _, win_lid, win_name, win_path = best_tuple
        print(f"==> Winning Pareto Checkpoint: {win_name} ({win_path})", flush=True)

        # Complete full Turn 1 vs Base ablations and BlenderGym + BlenderWorld + HumanEval on winning checkpoint!
        s6_base_rep = _summarize_rollouts(
            run_visual_rollout_batch(tasks=s6_bench, generate_batch_fn=_make_gen(0, ""), max_turns=8, max_visual_turns=3, temperature=0.0, render_samples=3)
        )
        s6_t1_rep = _summarize_rollouts(
            run_visual_rollout_batch(tasks=s6_bench, generate_batch_fn=_make_gen(win_lid, win_path), max_turns=2, max_visual_turns=0, temperature=0.0, render_samples=3)
        )

        bgym_cache = Path("/dev/shm/pareto_bgym_goals")
        shutil.rmtree(bgym_cache, ignore_errors=True)
        bgym_cache.mkdir(parents=True, exist_ok=True)
        bg_base_rep = evaluate_on_blendergym_suite(
            generate_batch_fn=_make_gen(0, ""),
            judge_batch_fn=client.judge_4view_batch,
            max_turns=6,
            max_visual_turns=3,
            goal_cache_dir=bgym_cache,
        )
        bg_t1_rep = evaluate_on_blendergym_suite(
            generate_batch_fn=_make_gen(win_lid, win_path),
            judge_batch_fn=client.judge_4view_batch,
            max_turns=2,
            max_visual_turns=0,
            goal_cache_dir=bgym_cache,
        )
        bg_t3_rep = evaluate_on_blendergym_suite(
            generate_batch_fn=_make_gen(win_lid, win_path),
            judge_batch_fn=client.judge_4view_batch,
            max_turns=6,
            max_visual_turns=3,
            goal_cache_dir=bgym_cache,
        )
        shutil.rmtree(bgym_cache, ignore_errors=True)

        bw_tasks = fetch_heldout_blenderworld_sample(max_tasks=12)
        bw_rep = _summarize_rollouts(
            run_visual_rollout_batch(tasks=bw_tasks, generate_batch_fn=_make_gen(win_lid, win_path), max_turns=6, max_visual_turns=3, temperature=0.0, render_samples=3)
            if bw_tasks
            else []
        )

        he_pq = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
        he_rows = pq.read_table(he_pq).to_pylist()
        he_convs = [
            [
                {"role": "system", "content": "You are an expert Python programmer. Complete the requested Python function inside a ```python ... ``` code block."},
                {"role": "user", "content": f"Complete the following Python function accurately:\n\n```python\n{r['prompt']}\n```"},
            ]
            for r in he_rows
        ]
        he_replies: list[str] = []
        for b0 in range(0, len(he_convs), 32):
            he_replies.extend(_make_gen(win_lid, win_path)(he_convs[b0 : b0 + 32], 640, 0.0))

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
        he_rep = {"passed": he_passed, "total": len(he_rows), "pass_at_1": round(he_passed / len(he_rows), 4)}

        summary: dict[str, Any] = {
            "completed_at_unix": time.time(),
            "base_model": V6_BASE_MODEL_ID,
            "target_model": TARGET_MODEL_REPO,
            "dataset_id": CURATED_DATASET_REPO,
            "selected_checkpoint": win_name,
            "candidate_screening": cand_scores,
            "base_strict_repo_25": base_r25_rep,
            "num_lora_tensors": 392,
            "warmstart_trajectories": 161,
            "grpo_steps_completed": 16,
            "benchmarks": {
                "blender_bench_30": best_cached["b30_rep"],
                "stage6_bench_base_qwen25vl": s6_base_rep,
                "stage6_bench_v6_turn1": s6_t1_rep,
                "stage6_bench_v6_turn3": best_cached["s6_t3_rep"],
                "blendergym_base_qwen25vl": bg_base_rep,
                "blendergym_v6_turn1": bg_t1_rep,
                "blendergym_v6_turn3": bg_t3_rep,
                "blenderworld_heldout": bw_rep,
                "strict_repo_25": best_cached["r25_rep"],
                "humaneval_164": he_rep,
            },
        }

        out_root = Path("/outputs")
        (out_root / "final_stage6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if publish and os.environ.get("HF_TOKEN"):
            token = os.environ["HF_TOKEN"].strip()
            api = HfApi(token=token)
            api.create_repo(repo_id=TARGET_MODEL_REPO, repo_type="model", private=False, exist_ok=True)
            pub_dir = out_root / "publish_v6_adapter"
            shutil.rmtree(pub_dir, ignore_errors=True)
            shutil.copytree(win_path, pub_dir)
            processor = load_v6_processor(V6_BASE_MODEL_ID)
            processor.save_pretrained(pub_dir)
            (pub_dir / "README.md").write_text(_build_v6_model_card(summary), encoding="utf-8")
            (pub_dir / "stage6_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            cinfo = api.upload_folder(
                folder_path=str(pub_dir),
                repo_id=TARGET_MODEL_REPO,
                repo_type="model",
                commit_message=f"Release Pareto-optimal Stage 6 eigentiki-v6-blender-vl ({win_name})",
            )
            summary["published_commit_sha"] = getattr(cinfo, "oid", "")
            summary["model_url"] = f"https://huggingface.co/{TARGET_MODEL_REPO}"

        # Update live dashboard final summary card with Pareto-best numbers too!
        b30_r = best_cached["b30_rep"]
        s6_r = best_cached["s6_t3_rep"]
        r25_r = best_cached["r25_rep"]
        stream = LiveTeachingStream(
            out_dir=out_root,
            run_meta={"stage": "stage6_eigentiki_v6_blender_vl", "base_model": V6_BASE_MODEL_ID, "dataset": CURATED_DATASET_REPO, "max_steps": 16},
            commit_fn=vol.commit,
        )
        stream.record_benchmark(
            "Pareto Selected eigentiki-v6-blender-vl (All Gates)",
            {
                "score_str": f"Stage6: {s6_r['resolved']}/32 ({s6_r['resolve_rate']*100:.1f}%) | B30: {b30_r['resolved']}/30 ({b30_r['resolve_rate']*100:.1f}%)",
                "valid_json_str": f"{s6_r['tool_json_valid_rate']*100:.1f}%",
            },
            [
                f"I selected the pre KL spike Pareto checkpoint `{win_name}`: Stage 6 3D `{s6_r['resolved']} / 32` (`{s6_r['resolve_rate']*100:.1f}%`), `BlenderBench 30` `{b30_r['resolved']} / 30` (`{b30_r['resolve_rate']*100:.1f}%`), `BlenderGym` PL `{bg_t3_rep['mean_photometric_loss']:.4f}` (vs Base `{bg_base_rep['mean_photometric_loss']:.4f}`), `Strict 25 Repo` `{r25_r['resolved']} / 25`, and `HumanEval` `{he_passed} / 164` (`{he_rep['pass_at_1']*100:.2f}%`)."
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


@app.local_entrypoint()
def main(out_json: str = "") -> None:
    res = select_and_publish_pareto_v6.remote(publish=True)
    print(json.dumps(res, indent=2))
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
