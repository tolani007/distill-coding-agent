#!/usr/bin/env python3
"""Difficulty screener for GRPO variance (Ben Burtenshaw's UltraTerminal recipe).

GRPO normalizes rewards within each group of `G` rollouts (`A_i = (r_i - mean) / std`).
Tasks with `0 / G` passes (`std == 0`) or `G / G` identical passes (`std == 0`) give zero policy gradient.
This module filters candidate tasks so every training batch sits in the learnable band where `std > 0`
(typically `1 / G` to `(G - 1) / G` pass rate, or mixed tool-efficiency / partial verification rewards).
"""

from __future__ import annotations

import math


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> tuple[list[float], float, float]:
    """Return `(advantages, mean_reward, std_reward)` across one group of `G` rollouts."""
    if not rewards:
        return [], 0.0, 0.0
    n = len(rewards)
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    if std_r < 1e-5:
        return [0.0 for _ in rewards], mean_r, 0.0
    advs = [(r - mean_r) / (std_r + eps) for r in rewards]
    return advs, mean_r, std_r


def is_learnable_group(
    pass_flags: list[bool],
    rewards: list[float],
    min_pass_rate: float = 0.125,
    max_pass_rate: float = 0.875,
) -> tuple[bool, str]:
    """Classify whether an 8-rollout probe on a task provides non-zero GRPO learning signal."""
    if not pass_flags:
        return False, "empty_group"
    pass_rate = sum(1 for ok in pass_flags if ok) / len(pass_flags)
    _, _, std_r = compute_group_advantages(rewards)
    if min_pass_rate <= pass_rate <= max_pass_rate:
        return True, f"gold_band(pass_rate={pass_rate:.3f},std={std_r:.3f})"
    if std_r >= 0.02:
        return True, f"shaped_variance(pass_rate={pass_rate:.3f},std={std_r:.3f})"
    if pass_rate == 0.0:
        return False, "too_hard_zero_variance"
    return False, "too_easy_saturated"
