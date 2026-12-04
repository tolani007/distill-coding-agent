# Stage 2 Evaluation Guide

I evaluate Stage 2 (`focustiki/eigentiki-v2`) using a **Dual Scoreboard** so I can measure both multi-turn repository engineering and standalone Python function writing.

## Why HumanEval Alone Is Not Enough

HumanEval (`164` problems) tests single-turn, 10-line standalone functions with zero files, zero bash commands, and zero error recovery. Even large gains in multi-turn bug localization do not show up on a 1-turn puzzle test. Therefore, `notebooks/eval_stage2.ipynb` runs two complementary benchmarks on every model:

1. **Multi-Turn Python Repo Bug-Fix Suite (`benchmarks/repo_tasks.json`, `25` repositories):**
   * Each task creates an isolated multi-file Python repository (`2` to `4` files) with a real software bug and a failing `pytest` suite.
   * The model receives `bash`, `read`, `write`, and `edit` tools in a temporary sandbox folder with up to **10 turns** (`10` seconds max per shell command).
   * After the agent finishes (or hits Turn 10), `scripts/run_repo_benchmark.py` runs an authoritative `pytest` check against clean test files so an agent cannot cheat by deleting tests.
   * Reported metrics:
     * `repo_resolve_rate`: Fraction of the 25 repositories where all tests pass (`0.0` to `1.0`).
     * `avg_turns_resolved`: Mean number of turns needed on solved tasks.
     * `tool_json_valid_rate`: Fraction of tool calls across all turns that parse as valid JSON.
     * `error_recovery_rate`: Fraction of failed tool/test turns where the next turn takes a valid corrective action.
2. **HumanEval `pass@1` (`164` problems):**
   * Identical greedy decoding (`do_sample=False`, `max_new_tokens=768`) used in Stage 1 (`107 / 164 = 65.24%`).
   * Tests two goals at once: zero forgetting of Gemma 2's core Python skills, plus any single-turn accuracy lift from the 20% Python coding slice distilled from `cocoa-org/Mocha-Coder-32B`.

## Running the Local Sandbox Harness Self-Test

Before running GPU evaluations on Colab, you can verify all 25 broken repositories and their reference fixes locally on CPU:

```bash
python3 scripts/run_repo_benchmark.py --verify-suite
```

That check confirms:
1. Every broken repository **fails** `pytest` in its initial buggy state (`0 / 25` false positives).
2. Applying each task's reference gold patch makes `pytest` **pass** (`25 / 25` solvable).
