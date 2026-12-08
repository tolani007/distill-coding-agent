#!/usr/bin/env python3
"""ASD-STE100 Plain-English Live Narrator and `live.json` / `live_report.md` Stream Writer.

Writes synchronized visual telemetry (`live.json`) and first-person plain-English progress notes (`live_report.md`)
using short, active sentences, zero emojis, and zero em/en/spaced dashes so any reader can watch the run live and
understand every part of `AsyncGRPO`, `Harbor`, `safeagents`, and headless Blender `4.2 LTS` training.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


def sanitize_ste_text(text: str) -> str:
    """Enforce zero em dashes, zero en dashes, and zero spaced hyphens in prose."""
    cleaned = text.replace("\u2014", ": ").replace("\u2013", " to ").replace(" - ", ": ")
    return cleaned


class LiveTeachingStream:
    """Thread-safe writer for `/outputs/live.json` and `/outputs/live_report.md`."""

    def __init__(self, out_dir: str | Path, run_meta: dict, commit_fn=None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.live_json_path = self.out_dir / "live.json"
        self.report_md_path = self.out_dir / "live_report.md"
        self._commit_fn = commit_fn
        self._lock = threading.Lock()
        now = time.time()
        self.state: dict = {
            "run_meta": run_meta,
            "started_at": now,
            "updated_at": now,
            "phase": "booting",
            "headline": sanitize_ste_text("I am starting the two GPU training servers and loading Gemma 2 9B."),
            "plain_lesson": sanitize_ste_text(
                "I use two GPUs together. GPU 0 runs the coding agent inside safe test folders. "
                "GPU 1 learns from the winning repairs and updates my model weights."
            ),
            "step": 0,
            "max_steps": int(run_meta.get("max_steps", 24)),
            "finished": False,
            "screening": {
                "checked": 0,
                "kept": 0,
                "dropped_easy": 0,
                "dropped_hard": 0,
                "recent": [],
            },
            "safeagents": {
                "requests": 0,
                "passed": 0,
                "blocked": 0,
                "events": [],
            },
            "current_group": {
                "task_id": "",
                "domain": "",
                "family": "",
                "mean_reward": 0.0,
                "std_reward": 0.0,
                "pass_count": 0,
                "num_generations": 8,
                "rollouts": [],
            },
            "blender_renders": [],
            "metrics": [],
            "benchmarks": {},
            "narrative_feed": [],
        }
        header = (
            "# Eigentiki v4 Live Progress Report (Plain English)\n\n"
            "I write this report live while my two GPU cloud job trains and tests `eigentiki-v4`.\n"
            "Every entry uses short, plain sentences so anyone can follow each step.\n\n"
        )
        self.report_md_path.write_text(header, encoding="utf-8")
        self.flush(commit=True)

    def log_narrative(self, phase: str, title: str, sentences: list[str], commit: bool = True) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        clean_title = sanitize_ste_text(title)
        clean_body = " ".join(sanitize_ste_text(s.strip()) for s in sentences if s.strip())
        entry = {
            "ts": ts,
            "phase": phase,
            "title": clean_title,
            "text": clean_body,
        }
        with self._lock:
            self.state["phase"] = phase
            self.state["headline"] = clean_title
            self.state["plain_lesson"] = clean_body
            self.state["narrative_feed"].append(entry)
            self.state["narrative_feed"] = self.state["narrative_feed"][-40:]
            md_block = f"## [{ts}] {clean_title}\n\n{clean_body}\n\n"
            with self.report_md_path.open("a", encoding="utf-8") as fp:
                fp.write(md_block)
        self.flush(commit=commit)

    def record_safeagents(self, tool_name: str, arg_preview: str, allowed: bool, reason: str = "") -> None:
        with self._lock:
            sa = self.state["safeagents"]
            sa["requests"] += 1
            if allowed:
                sa["passed"] += 1
            else:
                sa["blocked"] += 1
                sa["events"].append(
                    {
                        "step": self.state["step"],
                        "tool": tool_name,
                        "target": sanitize_ste_text(arg_preview[:120]),
                        "reason": sanitize_ste_text(reason),
                    }
                )
                sa["events"] = sa["events"][-25:]

    def record_screening_item(self, task_id: str, domain: str, pass_count: int, total: int, kept: bool, note: str) -> None:
        with self._lock:
            sc = self.state["screening"]
            sc["checked"] += 1
            if kept:
                sc["kept"] += 1
            elif pass_count == 0:
                sc["dropped_hard"] += 1
            else:
                sc["dropped_easy"] += 1
            sc["recent"].append(
                {
                    "task_id": task_id,
                    "domain": domain,
                    "pass_count": pass_count,
                    "total": total,
                    "kept": kept,
                    "note": sanitize_ste_text(note),
                }
            )
            sc["recent"] = sc["recent"][-20:]
        self.flush(commit=True)

    def record_blender_render(self, task_id: str, step_label: str, png_b64: str, caption: str) -> None:
        with self._lock:
            self.state["blender_renders"].append(
                {
                    "task_id": task_id,
                    "step_label": sanitize_ste_text(step_label),
                    "png_b64": png_b64,
                    "caption": sanitize_ste_text(caption),
                }
            )
            self.state["blender_renders"] = self.state["blender_renders"][-8:]
        self.flush(commit=True)

    def record_grpo_step(
        self,
        step: int,
        task_id: str,
        domain: str,
        family: str,
        rollouts: list[dict],
        mean_reward: float,
        std_reward: float,
        loss: float,
        kl: float,
        valid_json_rate: float,
    ) -> None:
        pass_count = sum(1 for r in rollouts if r.get("passed"))
        total = len(rollouts)
        blocked_count = sum(1 for r in rollouts if r.get("safeagents_blocked"))

        domain_word = "Blender 3D scene task" if domain == "blender_bpy" else "Python folder bug task"
        sentences = [
            f"I ran {total} separate repair tries on `{task_id}` ({domain_word}).",
            f"{pass_count} out of {total} tries passed all automated checks.",
        ]
        if blocked_count > 0:
            sentences.append(
                f"My safety guard (`safeagents`) caught {blocked_count} try attempting a forbidden test edit and gave it `0.0` points."
            )
        if std_reward > 0.0:
            sentences.append(
                f"Because the {total} tries got different scores (average `{mean_reward:.2f}`, spread `{std_reward:.2f}`), "
                f"GPU 1 boosted the winning tool steps and shrank the losing steps (KL drift `{kl:.3f}`)."
            )
        else:
            sentences.append(
                f"All {total} tries scored `{mean_reward:.2f}`, so GPU 1 skipped a noisy weight jump to keep the model stable."
            )

        with self._lock:
            self.state["step"] = step
            self.state["current_group"] = {
                "task_id": task_id,
                "domain": domain,
                "family": family,
                "mean_reward": round(mean_reward, 4),
                "std_reward": round(std_reward, 4),
                "pass_count": pass_count,
                "num_generations": total,
                "rollouts": rollouts,
            }
            self.state["metrics"].append(
                {
                    "step": step,
                    "task_id": task_id,
                    "domain": domain,
                    "mean_reward": round(mean_reward, 4),
                    "std_reward": round(std_reward, 4),
                    "pass_rate": round(pass_count / max(1, total), 4),
                    "loss": round(loss, 5),
                    "kl": round(kl, 4),
                    "valid_json_rate": round(valid_json_rate, 4),
                }
            )
        self.log_narrative(
            phase="grpo_training",
            title=f"Step {step} of {self.state['max_steps']}: Trained on {task_id} ({pass_count}/{total} passed)",
            sentences=sentences,
            commit=True,
        )

    def record_benchmark(self, key: str, result: dict, summary_sentences: list[str]) -> None:
        with self._lock:
            self.state["benchmarks"][key] = result
        self.log_narrative(
            phase="evaluation",
            title=f"Benchmark Finished: {key}",
            sentences=summary_sentences,
            commit=True,
        )

    def mark_finished(self, summary_sentences: list[str]) -> None:
        with self._lock:
            self.state["finished"] = True
        self.log_narrative(
            phase="completed",
            title="Training and Benchmark Release Complete",
            sentences=summary_sentences,
            commit=True,
        )

    def flush(self, commit: bool = False) -> None:
        with self._lock:
            self.state["updated_at"] = time.time()
            payload = json.dumps(self.state, indent=2)
        tmp_path = self.live_json_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(self.live_json_path)
        if commit and self._commit_fn is not None:
            try:
                self._commit_fn()
            except Exception:
                pass
