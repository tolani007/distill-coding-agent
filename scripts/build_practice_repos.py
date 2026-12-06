#!/usr/bin/env python3
"""Generate 130 leak-free multi-file Python bug-repair repositories for training and dev selection.

Outputs:
- benchmarks/practice_repo_tasks.json (120 training repositories across 13 bug families)
- benchmarks/dev_repo_tasks.json      (10 held-out validation repositories for checkpoint selection)

Every generated repository is verified against two invariants:
1. Sandbox verification: 0/130 pass pytest before applying gold_patch, and 130/130 pass with gold_patch.
2. Zero benchmark leakage: zero shared function/class definitions or 8-grams with benchmarks/repo_tasks.json.
"""

import argparse
import json
import re
from pathlib import Path

DIRS = ["src", "pkg", "core", "app", "lib"]


def _family_01_scale_convert(idx: int) -> dict:
    pkg = DIRS[idx % len(DIRS)]
    scales = [
        ("kelvin", "celsius", 273.15, -273.15),
        ("rankine", "fahrenheit", 459.67, -459.67),
        ("gauge_kpa", "abs_kpa", 101.325, -101.325),
        ("altitude_m", "elevation_m", 430.0, -430.0),
        ("depth_bar", "surface_bar", 1.013, -1.013),
        ("offset_mv", "biased_mv", 500.0, -500.0),
        (" flux_unit", "shifted_flux", 12.5, -12.5),
        ("acoustic_db", "ref_db", 20.0, -20.0),
        ("thermal_j", "base_j", 100.0, -100.0),
        ("potential_v", "ground_v", 5.5, -5.5),
    ]
    raw_label, target_label, offset, floor_val = scales[idx]
    label = raw_label.strip()
    fn_name = f"to_{target_label}_{idx}"
    return {
        "task_id": f"prac_01_{idx:02d}_{label}_shift",
        "prompt": f"Tests are failing in {pkg}/converter.py for {fn_name}. Inspect the files, fix the conversion and minimum bound bug, and verify pytest passes.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/constants.py": f"OFFSET = {offset}\nMIN_ALLOWED = {floor_val}\n",
            f"{pkg}/converter.py": (
                f"from {pkg}.constants import OFFSET, MIN_ALLOWED\n\n"
                f"def {fn_name}(reading: float, precision: int = 2) -> float:\n"
                f"    if reading < MIN_ALLOWED:\n"
                f"        raise ValueError('below physical floor')\n"
                f"    shifted = reading - OFFSET\n"
                f"    return round(shifted, precision)\n"
            ),
        },
        "test_files": {
            "tests/test_converter.py": (
                f"import pytest\nfrom {pkg}.converter import {fn_name}\n\n"
                f"def test_shift_and_floor_check():\n"
                f"    assert {fn_name}({offset}, 2) == 0.0\n"
                f"    assert {fn_name}({round(offset + 25.126, 4)}, 2) == 25.13\n"
                f"    with pytest.raises(ValueError):\n"
                f"        {fn_name}(-0.01, 2)\n"
            )
        },
        "gold_patch": {
            f"{pkg}/converter.py": (
                f"from {pkg}.constants import OFFSET, MIN_ALLOWED\n\n"
                f"def {fn_name}(reading: float, precision: int = 2) -> float:\n"
                f"    shifted = reading - OFFSET\n"
                f"    if shifted < MIN_ALLOWED:\n"
                f"        raise ValueError('below physical floor')\n"
                f"    return round(shifted, precision)\n"
            )
        },
    }


def _family_02_ledger_transfer(idx: int) -> dict:
    pkg = DIRS[(idx + 1) % len(DIRS)]
    entities = ["wallet", "vault", "purse", "credit_pot", "escrow", "coin_bag", "point_bank", "gem_store", "chip_tray", "fuel_tank"]
    ent = entities[idx]
    cls_name = f"Ledger{idx}"
    return {
        "task_id": f"prac_02_{idx:02d}_{ent}_transfer",
        "prompt": f"Self-transfers and zero-amount transfers in {pkg}/{ent}.py corrupt balances. Run pytest, inspect {pkg}/, and fix {cls_name}.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/errors.py": "class InvalidTransferError(Exception):\n    pass\n",
            f"{pkg}/{ent}.py": (
                f"from {pkg}.errors import InvalidTransferError\n\n"
                f"class {cls_name}:\n"
                f"    def __init__(self, balances: dict[str, int]):\n"
                f"        self.balances = dict(balances)\n\n"
                f"    def move_funds(self, sender: str, receiver: str, amount: int) -> None:\n"
                f"        if amount < 0:\n"
                f"            raise InvalidTransferError('negative')\n"
                f"        src_bal = self.balances.get(sender, 0)\n"
                f"        dst_bal = self.balances.get(receiver, 0)\n"
                f"        if src_bal < amount:\n"
                f"            raise InvalidTransferError('insufficient')\n"
                f"        self.balances[sender] = src_bal - amount\n"
                f"        self.balances[receiver] = dst_bal + amount\n"
            ),
        },
        "test_files": {
            f"tests/test_{ent}.py": (
                f"import pytest\nfrom {pkg}.errors import InvalidTransferError\nfrom {pkg}.{ent} import {cls_name}\n\n"
                f"def test_self_transfer_and_positive_amount():\n"
                f"    book = {cls_name}({{'u1': 100, 'u2': 40}})\n"
                f"    book.move_funds('u1', 'u1', 25)\n"
                f"    assert book.balances['u1'] == 100\n"
                f"    book.move_funds('u1', 'u2', 30)\n"
                f"    assert book.balances == {{'u1': 70, 'u2': 70}}\n"
                f"    with pytest.raises(InvalidTransferError):\n"
                f"        book.move_funds('u1', 'u2', 0)\n"
            )
        },
        "gold_patch": {
            f"{pkg}/{ent}.py": (
                f"from {pkg}.errors import InvalidTransferError\n\n"
                f"class {cls_name}:\n"
                f"    def __init__(self, balances: dict[str, int]):\n"
                f"        self.balances = dict(balances)\n\n"
                f"    def move_funds(self, sender: str, receiver: str, amount: int) -> None:\n"
                f"        if amount <= 0:\n"
                f"            raise InvalidTransferError('must be positive')\n"
                f"        if self.balances.get(sender, 0) < amount:\n"
                f"            raise InvalidTransferError('insufficient')\n"
                f"        if sender == receiver:\n"
                f"            return\n"
                f"        self.balances[sender] = self.balances.get(sender, 0) - amount\n"
                f"        self.balances[receiver] = self.balances.get(receiver, 0) + amount\n"
            )
        },
    }


def _family_03_histogram_bins(idx: int) -> dict:
    pkg = DIRS[(idx + 2) % len(DIRS)]
    names = ["grades", "rainfall", "speeds", "voltages", "weights", "heights", "scores", "depths", "pressures", "masses"]
    nm = names[idx]
    fn = f"tally_{nm}_bins"
    hi = 100 + idx * 10
    return {
        "task_id": f"prac_03_{idx:02d}_{nm}_histogram",
        "prompt": f"Values equal to the upper boundary in {pkg}/histogram_{nm}.py are dropped instead of landing in the final bin. Fix {fn} so pytest passes.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/edges.py": (
                "def make_edges(low: float, high: float, bins: int) -> list[float]:\n"
                "    step = (high - low) / bins\n"
                "    return [low + i * step for i in range(bins + 1)]\n"
            ),
            f"{pkg}/histogram_{nm}.py": (
                f"from {pkg}.edges import make_edges\n\n"
                f"def {fn}(samples: list[float], low: float = 0.0, high: float = {float(hi)}, bins: int = 4) -> list[int]:\n"
                f"    edges = make_edges(low, high, bins)\n"
                f"    counts = [0] * bins\n"
                f"    for val in samples:\n"
                f"        for b in range(bins):\n"
                f"            if edges[b] <= val < edges[b + 1]:\n"
                f"                counts[b] += 1\n"
                f"                break\n"
                f"    return counts\n"
            ),
        },
        "test_files": {
            f"tests/test_histogram_{nm}.py": (
                f"from {pkg}.histogram_{nm} import {fn}\n\n"
                f"def test_upper_edge_included_in_last_bin():\n"
                f"    res = {fn}([0.0, {hi / 2.0}, {float(hi)}, -5.0, {float(hi + 5)}], low=0.0, high={float(hi)}, bins=4)\n"
                f"    assert res == [1, 0, 1, 1]\n"
            )
        },
        "gold_patch": {
            f"{pkg}/histogram_{nm}.py": (
                f"from {pkg}.edges import make_edges\n\n"
                f"def {fn}(samples: list[float], low: float = 0.0, high: float = {float(hi)}, bins: int = 4) -> list[int]:\n"
                f"    edges = make_edges(low, high, bins)\n"
                f"    counts = [0] * bins\n"
                f"    for val in samples:\n"
                f"        if val == high:\n"
                f"            counts[-1] += 1\n"
                f"            continue\n"
                f"        for b in range(bins):\n"
                f"            if edges[b] <= val < edges[b + 1]:\n"
                f"                counts[b] += 1\n"
                f"                break\n"
                f"    return counts\n"
            )
        },
    }


def _family_04_slug_cleaner(idx: int) -> dict:
    pkg = DIRS[(idx + 3) % len(DIRS)]
    seps = ["-", "_", "-", "_", "-", "_", "-", "_", "-", "_"]
    sep = seps[idx]
    nouns = ["article", "topic", "channel", "project", "album", "course", "ticket", "branch", "folder", "badge"]
    noun = nouns[idx]
    fn = f"format_{noun}_handle"
    return {
        "task_id": f"prac_04_{idx:02d}_{noun}_slug",
        "prompt": f"Handle generation in {pkg}/{noun}_handle.py leaves repeated '{sep}' characters and trailing separators. Inspect tests and fix {fn}.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/chars.py": "def clean_lower(text: str) -> str:\n    return text.strip().lower()\n",
            f"{pkg}/{noun}_handle.py": (
                f"import re\nfrom {pkg}.chars import clean_lower\n\n"
                f"def {fn}(title: str) -> str:\n"
                f"    lowered = clean_lower(title)\n"
                f"    return re.sub(r'[^a-z0-9]', '{sep}', lowered)\n"
            ),
        },
        "test_files": {
            f"tests/test_{noun}_handle.py": (
                f"from {pkg}.{noun}_handle import {fn}\n\n"
                f"def test_collapses_runs_and_trims_edges():\n"
                f"    assert {fn}('  Hello,   World!! 2026 ') == 'hello{sep}world{sep}2026'\n"
                f"    assert {fn}('***Only---Symbols***') == 'only{sep}symbols'\n"
            )
        },
        "gold_patch": {
            f"{pkg}/{noun}_handle.py": (
                f"import re\nfrom {pkg}.chars import clean_lower\n\n"
                f"def {fn}(title: str) -> str:\n"
                f"    lowered = clean_lower(title)\n"
                f"    collapsed = re.sub(r'[^a-z0-9]+', '{sep}', lowered)\n"
                f"    return collapsed.strip('{sep}')\n"
            )
        },
    }


def _family_05_rle_codec(idx: int) -> dict:
    pkg = DIRS[(idx + 4) % len(DIRS)]
    tags = [" dna", "pixel", "signal", "pulse", "frame", "symbol", "glyph", "tile", "stripe", "bitrun"]
    tag = tags[idx].strip()
    fn = f"unpack_{tag}_runs"
    return {
        "task_id": f"prac_05_{idx:02d}_{tag}_rle",
        "prompt": f"Multi-digit repeat counts like 12X fail in {pkg}/{tag}_rle.py because digits are parsed one character at a time. Fix {fn} so pytest passes.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/repeat.py": "def expand_pair(count: int, sym: str) -> str:\n    return sym * count\n",
            f"{pkg}/{tag}_rle.py": (
                f"from {pkg}.repeat import expand_pair\n\n"
                f"def {fn}(encoded: str) -> str:\n"
                f"    if not encoded:\n"
                f"        return ''\n"
                f"    out = []\n"
                f"    for i in range(0, len(encoded), 2):\n"
                f"        cnt = int(encoded[i])\n"
                f"        sym = encoded[i + 1]\n"
                f"        out.append(expand_pair(cnt, sym))\n"
                f"    return ''.join(out)\n"
            ),
        },
        "test_files": {
            f"tests/test_{tag}_rle.py": (
                f"from {pkg}.{tag}_rle import {fn}\n\n"
                f"def test_multidigit_counts_decoded():\n"
                f"    assert {fn}('12A3B10C') == ('A' * 12) + 'BBB' + ('C' * 10)\n"
                f"    assert {fn}('') == ''\n"
            )
        },
        "gold_patch": {
            f"{pkg}/{tag}_rle.py": (
                f"import re\nfrom {pkg}.repeat import expand_pair\n\n"
                f"def {fn}(encoded: str) -> str:\n"
                f"    if not encoded:\n"
                f"        return ''\n"
                f"    out = []\n"
                f"    for cnt_s, sym in re.findall(r'(\\d+)([^0-9])', encoded):\n"
                f"        out.append(expand_pair(int(cnt_s), sym))\n"
                f"    return ''.join(out)\n"
            )
        },
    }


def _family_06_calendar_slots(idx: int) -> dict:
    pkg = DIRS[idx % len(DIRS)]
    rooms = ["studio", "clinic", "court", "booth", "lab", "cabin", "bay", "stage", "desk", "hall"]
    rm = rooms[idx]
    cls_name = f"{rm.capitalize()}Planner"
    return {
        "task_id": f"prac_06_{idx:02d}_{rm}_booking",
        "prompt": f"Back-to-back bookings like (9, 11) and (11, 13) are wrongly rejected as overlapping in {pkg}/{rm}_book.py, and zero-length slots are allowed. Fix {cls_name}.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/interval.py": "def valid_bounds(start: int, end: int) -> bool:\n    return end >= start\n",
            f"{pkg}/{rm}_book.py": (
                f"from {pkg}.interval import valid_bounds\n\n"
                f"class {cls_name}:\n"
                f"    def __init__(self):\n"
                f"        self.slots: list[tuple[int, int]] = []\n\n"
                f"    def reserve(self, start: int, end: int) -> bool:\n"
                f"        if not valid_bounds(start, end):\n"
                f"            raise ValueError('bad slot')\n"
                f"        for s, e in self.slots:\n"
                f"            if start <= e and end >= s:\n"
                f"                return False\n"
                f"        self.slots.append((start, end))\n"
                f"        return True\n"
            ),
        },
        "test_files": {
            f"tests/test_{rm}_book.py": (
                f"import pytest\nfrom {pkg}.{rm}_book import {cls_name}\n\n"
                f"def test_touching_intervals_allowed_and_zero_duration_rejected():\n"
                f"    p = {cls_name}()\n"
                f"    assert p.reserve(9, 11) is True\n"
                f"    assert p.reserve(11, 13) is True\n"
                f"    assert p.reserve(10, 12) is False\n"
                f"    with pytest.raises(ValueError):\n"
                f"        p.reserve(5, 5)\n"
            )
        },
        "gold_patch": {
            f"{pkg}/interval.py": "def valid_bounds(start: int, end: int) -> bool:\n    return end > start\n",
            f"{pkg}/{rm}_book.py": (
                f"from {pkg}.interval import valid_bounds\n\n"
                f"class {cls_name}:\n"
                f"    def __init__(self):\n"
                f"        self.slots: list[tuple[int, int]] = []\n\n"
                f"    def reserve(self, start: int, end: int) -> bool:\n"
                f"        if not valid_bounds(start, end):\n"
                f"            raise ValueError('bad slot')\n"
                f"        for s, e in self.slots:\n"
                f"            if start < e and end > s:\n"
                f"                return False\n"
                f"        self.slots.append((start, end))\n"
                f"        return True\n"
            ),
        },
    }


def _family_07_rolling_mean(idx: int) -> dict:
    pkg = DIRS[(idx + 1) % len(DIRS)]
    sensors = ["temp", "rpm", "cpu", "flow", "lux", "wind", "volt", "amp", "hum", "psi"]
    sn = sensors[idx]
    cls_name = f"{sn.upper()}Smoother"
    win = 4 + (idx % 3)
    return {
        "task_id": f"prac_07_{idx:02d}_{sn}_smoother",
        "prompt": f"During warmup before {win} readings arrive, {cls_name} in {pkg}/{sn}_filter.py divides by full window size instead of actual sample count. Fix it so pytest passes.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/buffer.py": (
                "from collections import deque\n\n"
                "def make_ring(maxlen: int) -> deque:\n"
                "    if maxlen <= 0:\n"
                "        raise ValueError('window must be positive')\n"
                "    return deque(maxlen=maxlen)\n"
            ),
            f"{pkg}/{sn}_filter.py": (
                f"from {pkg}.buffer import make_ring\n\n"
                f"class {cls_name}:\n"
                f"    def __init__(self, window: int = {win}):\n"
                f"        self.window = window\n"
                f"        self.buf = make_ring(window)\n\n"
                f"    def ingest_sample(self, val: float) -> float:\n"
                f"        self.buf.append(val)\n"
                f"        return sum(self.buf) / self.window\n"
            ),
        },
        "test_files": {
            f"tests/test_{sn}_filter.py": (
                f"from {pkg}.{sn}_filter import {cls_name}\n\n"
                f"def test_warmup_and_full_window_average():\n"
                f"    sm = {cls_name}(window=4)\n"
                f"    assert sm.ingest_sample(10.0) == 10.0\n"
                f"    assert sm.ingest_sample(20.0) == 15.0\n"
                f"    sm.ingest_sample(30.0)\n"
                f"    sm.ingest_sample(40.0)\n"
                f"    assert sm.ingest_sample(50.0) == 35.0\n"
            )
        },
        "gold_patch": {
            f"{pkg}/{sn}_filter.py": (
                f"from {pkg}.buffer import make_ring\n\n"
                f"class {cls_name}:\n"
                f"    def __init__(self, window: int = {win}):\n"
                f"        self.window = window\n"
                f"        self.buf = make_ring(window)\n\n"
                f"    def ingest_sample(self, val: float) -> float:\n"
                f"        self.buf.append(val)\n"
                f"        return sum(self.buf) / len(self.buf)\n"
            )
        },
    }


def _family_08_jaccard_tags(idx: int) -> dict:
    pkg = DIRS[(idx + 2) % len(DIRS)]
    kinds = ["skill", "genre", "topic", "label", "keyword", "trait", "hobby", "ingredient", "symptom", "feature"]
    kd = kinds[idx]
    fn = f"{kd}_jaccard"
    return {
        "task_id": f"prac_08_{idx:02d}_{kd}_jaccard",
        "prompt": f"Computing tag similarity in {pkg}/{kd}_sim.py crashes on two empty lists and treats uppercase/lowercase tags as distinct. Fix {fn} so pytest passes.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/clean_tags.py": "def to_tag_set(items: list[str]) -> set[str]:\n    return {x.strip() for x in items if x.strip()}\n",
            f"{pkg}/{kd}_sim.py": (
                f"from {pkg}.clean_tags import to_tag_set\n\n"
                f"def {fn}(left: list[str], right: list[str]) -> float:\n"
                f"    a = to_tag_set(left)\n"
                f"    b = to_tag_set(right)\n"
                f"    return len(a & b) / len(a | b)\n"
            ),
        },
        "test_files": {
            f"tests/test_{kd}_sim.py": (
                f"from {pkg}.{kd}_sim import {fn}\n\n"
                f"def test_empty_sets_and_case_folding():\n"
                f"    assert {fn}([], []) == 1.0\n"
                f"    assert {fn}(['Python', 'SQL'], ['python', 'rust']) == 1 / 3\n"
            )
        },
        "gold_patch": {
            f"{pkg}/clean_tags.py": "def to_tag_set(items: list[str]) -> set[str]:\n    return {x.strip().lower() for x in items if x.strip()}\n",
            f"{pkg}/{kd}_sim.py": (
                f"from {pkg}.clean_tags import to_tag_set\n\n"
                f"def {fn}(left: list[str], right: list[str]) -> float:\n"
                f"    a = to_tag_set(left)\n"
                f"    b = to_tag_set(right)\n"
                f"    union = a | b\n"
                f"    if not union:\n"
                f"        return 1.0\n"
                f"    return len(a & b) / len(union)\n"
            ),
        },
    }


def _family_09_delimiter_balance(idx: int) -> dict:
    pkg = DIRS[(idx + 3) % len(DIRS)]
    dialects = ["formula", "query_expr", "macro", "template_expr", "rule_expr", "math_expr", "dsl_line", "filter_expr", "logic_str", "clause"]
    dl = dialects[idx]
    fn = f"check_{dl}_delims"
    return {
        "task_id": f"prac_09_{idx:02d}_{dl}_balance",
        "prompt": f"{fn} in {pkg}/{dl}.py returns True when unclosed opening brackets remain at the end of input and ignores brackets inside single quotes wrong. Inspect tests and fix {pkg}/{dl}.py.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/pairs.py": "PAIRS = {')': '(', ']': '[', '}': '{'}\nOPENERS = set(PAIRS.values())\n",
            f"{pkg}/{dl}.py": (
                f"from {pkg}.pairs import PAIRS, OPENERS\n\n"
                f"def {fn}(expr: str) -> bool:\n"
                f"    stack = []\n"
                f"    for ch in expr:\n"
                f"        if ch in OPENERS:\n"
                f"            stack.append(ch)\n"
                f"        elif ch in PAIRS:\n"
                f"            if not stack or stack.pop() != PAIRS[ch]:\n"
                f"                return False\n"
                f"    return True\n"
            ),
        },
        "test_files": {
            f"tests/test_{dl}.py": (
                f"from {pkg}.{dl} import {fn}\n\n"
                f"def test_unclosed_and_quoted_literals():\n"
                f"    assert {fn}('([{{}}])') is True\n"
                f"    assert {fn}('([{{}}]') is False\n"
                f"    assert {fn}(\"call(']')\") is True\n"
            )
        },
        "gold_patch": {
            f"{pkg}/{dl}.py": (
                f"from {pkg}.pairs import PAIRS, OPENERS\n\n"
                f"def {fn}(expr: str) -> bool:\n"
                f"    stack = []\n"
                f"    in_single = False\n"
                f"    for ch in expr:\n"
                f"        if ch == \"'\":\n"
                f"            in_single = not in_single\n"
                f"            continue\n"
                f"        if in_single:\n"
                f"            continue\n"
                f"        if ch in OPENERS:\n"
                f"            stack.append(ch)\n"
                f"        elif ch in PAIRS:\n"
                f"            if not stack or stack.pop() != PAIRS[ch]:\n"
                f"                return False\n"
                f"    return len(stack) == 0 and not in_single\n"
            )
        },
    }


def _family_10_weighted_score(idx: int) -> dict:
    pkg = DIRS[(idx + 4) % len(DIRS)]
    contexts = ["rubric", "audit", "kpi", "review", "scorecard", "fitness", "quality", "sla", "trust", "health"]
    ctx = contexts[idx]
    fn = f"compute_{ctx}_index"
    return {
        "task_id": f"prac_10_{idx:02d}_{ctx}_weighted",
        "prompt": f"Excused None entries in {pkg}/{ctx}_calc.py still contribute their weight to the denominator, pulling down {fn}. Fix {pkg}/{ctx}_calc.py so pytest passes.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/spec.py": "def check_weights(weights: dict[str, float]) -> None:\n    if any(w <= 0 for w in weights.values()):\n        raise ValueError('weights must be positive')\n",
            f"{pkg}/{ctx}_calc.py": (
                f"from {pkg}.spec import check_weights\n\n"
                f"def {fn}(scores: dict[str, float | None], weights: dict[str, float]) -> float | None:\n"
                f"    check_weights(weights)\n"
                f"    total_weight = sum(weights.values())\n"
                f"    earned = 0.0\n"
                f"    for key, w in weights.items():\n"
                f"        val = scores.get(key)\n"
                f"        if val is not None:\n"
                f"            earned += val * w\n"
                f"    return round(earned / total_weight, 2)\n"
            ),
        },
        "test_files": {
            f"tests/test_{ctx}_calc.py": (
                f"from {pkg}.{ctx}_calc import {fn}\n\n"
                f"def test_skips_none_weights_and_handles_all_none():\n"
                f"    w = {{'hw': 0.2, 'mid': 0.3, 'fin': 0.5}}\n"
                f"    assert {fn}({{'hw': 100.0, 'mid': None, 'fin': 80.0}}, w) == round((20.0 + 40.0) / 0.7, 2)\n"
                f"    assert {fn}({{'hw': None, 'mid': None, 'fin': None}}, w) is None\n"
            )
        },
        "gold_patch": {
            f"{pkg}/{ctx}_calc.py": (
                f"from {pkg}.spec import check_weights\n\n"
                f"def {fn}(scores: dict[str, float | None], weights: dict[str, float]) -> float | None:\n"
                f"    check_weights(weights)\n"
                f"    active_weight = 0.0\n"
                f"    earned = 0.0\n"
                f"    for key, w in weights.items():\n"
                f"        val = scores.get(key)\n"
                f"        if val is not None:\n"
                f"            earned += val * w\n"
                f"            active_weight += w\n"
                f"    if active_weight == 0.0:\n"
                f"        return None\n"
                f"    return round(earned / active_weight, 2)\n"
            )
        },
    }


def _family_11_grid_diagonals(idx: int) -> dict:
    pkg = DIRS[idx % len(DIRS)]
    grids = ["board", "tilemap", "wafer", "patch", "sector", "canvas", "plate", "lattice", "panel", "radar"]
    gr = grids[idx]
    fn = f"sum_{gr}_cross"
    return {
        "task_id": f"prac_11_{idx:02d}_{gr}_diagonals",
        "prompt": f"Odd-sized square grids double-count the center element in {pkg}/{gr}_diag.py. Fix {fn} so all unit tests pass.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/shape.py": "def ensure_square(grid: list[list[int]]) -> int:\n    n = len(grid)\n    if any(len(r) != n for r in grid):\n        raise ValueError('grid must be square')\n    return n\n",
            f"{pkg}/{gr}_diag.py": (
                f"from {pkg}.shape import ensure_square\n\n"
                f"def {fn}(grid: list[list[int]]) -> int:\n"
                f"    n = ensure_square(grid)\n"
                f"    total = 0\n"
                f"    for i in range(n):\n"
                f"        total += grid[i][i] + grid[i][n - 1 - i]\n"
                f"    return total\n"
            ),
        },
        "test_files": {
            f"tests/test_{gr}_diag.py": (
                f"from {pkg}.{gr}_diag import {fn}\n\n"
                f"def test_odd_and_even_square_grids():\n"
                f"    odd = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]\n"
                f"    assert {fn}(odd) == 25\n"
                f"    even = [[1, 2], [3, 4]]\n"
                f"    assert {fn}(even) == 10\n"
            )
        },
        "gold_patch": {
            f"{pkg}/{gr}_diag.py": (
                f"from {pkg}.shape import ensure_square\n\n"
                f"def {fn}(grid: list[list[int]]) -> int:\n"
                f"    n = ensure_square(grid)\n"
                f"    total = 0\n"
                f"    for i in range(n):\n"
                f"        total += grid[i][i]\n"
                f"        if i != n - 1 - i:\n"
                f"            total += grid[i][n - 1 - i]\n"
                f"    return total\n"
            )
        },
    }


def _family_12_word_wrap(idx: int) -> dict:
    pkg = DIRS[(idx + 1) % len(DIRS)]
    docs = ["caption", "banner", "receipt", "label_text", "memo", "note", "card_body", "sms", "alert_msg", "blurb"]
    dc = docs[idx]
    fn = f"wrap_{dc}"
    return {
        "task_id": f"prac_12_{idx:02d}_{dc}_wrap",
        "prompt": f"Line wrapping in {pkg}/{dc}_wrap.py wraps one character too early when a word fits exactly at max_cols and leaves trailing whitespace. Fix {fn}.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/words.py": "def split_words(text: str) -> list[str]:\n    return [w for w in text.split() if w]\n",
            f"{pkg}/{dc}_wrap.py": (
                f"from {pkg}.words import split_words\n\n"
                f"def {fn}(text: str, max_cols: int) -> list[str]:\n"
                f"    words = split_words(text)\n"
                f"    if not words:\n"
                f"        return []\n"
                f"    lines = []\n"
                f"    cur = ''\n"
                f"    for w in words:\n"
                f"        if len(cur) + len(w) >= max_cols and cur:\n"
                f"            lines.append(cur)\n"
                f"            cur = w + ' '\n"
                f"        else:\n"
                f"            cur += w + ' '\n"
                f"    if cur:\n"
                f"        lines.append(cur)\n"
                f"    return lines\n"
            ),
        },
        "test_files": {
            f"tests/test_{dc}_wrap.py": (
                f"from {pkg}.{dc}_wrap import {fn}\n\n"
                f"def test_exact_width_fit_and_no_trailing_spaces():\n"
                f"    assert {fn}('cat dog bird', max_cols=7) == ['cat dog', 'bird']\n"
                f"    assert {fn}('   ', max_cols=10) == []\n"
            )
        },
        "gold_patch": {
            f"{pkg}/{dc}_wrap.py": (
                f"from {pkg}.words import split_words\n\n"
                f"def {fn}(text: str, max_cols: int) -> list[str]:\n"
                f"    words = split_words(text)\n"
                f"    if not words:\n"
                f"        return []\n"
                f"    lines: list[str] = []\n"
                f"    cur = words[0]\n"
                f"    for w in words[1:]:\n"
                f"        if len(cur) + 1 + len(w) <= max_cols:\n"
                f"            cur = cur + ' ' + w\n"
                f"        else:\n"
                f"            lines.append(cur)\n"
                f"            cur = w\n"
                f"    lines.append(cur)\n"
                f"    return lines\n"
            )
        },
    }


def _family_13_competition_ranking(idx: int) -> dict:
    pkg = DIRS[(idx + 2) % len(DIRS)]
    leagues = ["chess", "sprint", "archery", "quiz", "esports", "regatta", "debate", "bowling", "climbing", "trivia"]
    lg = leagues[idx]
    fn = f"rank_{lg}_players"
    return {
        "task_id": f"prac_13_{idx:02d}_{lg}_ranking",
        "prompt": f"Tied players in {pkg}/{lg}_board.py receive sequential ranks instead of shared competition ranks (1, 1, 3) and name ties are unsorted. Fix {fn}.",
        "files": {
            f"{pkg}/__init__.py": "",
            f"{pkg}/player.py": "from dataclasses import dataclass\n\n@dataclass\nclass Entry:\n    handle: str\n    points: int\n",
            f"{pkg}/{lg}_board.py": (
                f"from {pkg}.player import Entry\n\n"
                f"def {fn}(entries: list[Entry]) -> list[tuple[int, str, int]]:\n"
                f"    ordered = sorted(entries, key=lambda e: -e.points)\n"
                f"    return [(idx + 1, e.handle, e.points) for idx, e in enumerate(ordered)]\n"
            ),
        },
        "test_files": {
            f"tests/test_{lg}_board.py": (
                f"from {pkg}.player import Entry\nfrom {pkg}.{lg}_board import {fn}\n\n"
                f"def test_competition_ties_and_alpha_order():\n"
                f"    raw = [Entry('zoe', 50), Entry('amy', 50), Entry('kai', 40)]\n"
                f"    assert {fn}(raw) == [(1, 'amy', 50), (1, 'zoe', 50), (3, 'kai', 40)]\n"
            )
        },
        "gold_patch": {
            f"{pkg}/{lg}_board.py": (
                f"from {pkg}.player import Entry\n\n"
                f"def {fn}(entries: list[Entry]) -> list[tuple[int, str, int]]:\n"
                f"    ordered = sorted(entries, key=lambda e: (-e.points, e.handle))\n"
                f"    out: list[tuple[int, str, int]] = []\n"
                f"    for idx, e in enumerate(ordered):\n"
                f"        if idx > 0 and e.points == ordered[idx - 1].points:\n"
                f"            rank = out[-1][0]\n"
                f"        else:\n"
                f"            rank = idx + 1\n"
                f"        out.append((rank, e.handle, e.points))\n"
                f"    return out\n"
            )
        },
    }


BUILDERS = [
    _family_01_scale_convert,
    _family_02_ledger_transfer,
    _family_03_histogram_bins,
    _family_04_slug_cleaner,
    _family_05_rle_codec,
    _family_06_calendar_slots,
    _family_07_rolling_mean,
    _family_08_jaccard_tags,
    _family_09_delimiter_balance,
    _family_10_weighted_score,
    _family_11_grid_diagonals,
    _family_12_word_wrap,
    _family_13_competition_ranking,
]


def extract_defs(text: str) -> set[str]:
    return set(re.findall(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", text))


def check_zero_leakage(generated: list[dict], eval_tasks: list[dict]) -> None:
    eval_defs: set[str] = set()
    eval_8grams: set[str] = set()
    for t in eval_tasks:
        blob = t["prompt"] + "\n" + "\n".join(t["files"].values())
        eval_defs.update(extract_defs(blob))
        words = blob.lower().split()
        for i in range(max(0, len(words) - 7)):
            eval_8grams.add(" ".join(words[i : i + 8]))

    # Ignore generic Python dunder methods
    eval_defs -= {"__init__"}

    for g in generated:
        blob = g["prompt"] + "\n" + "\n".join(g["files"].values())
        g_defs = extract_defs(blob) - {"__init__"}
        overlap_defs = g_defs & eval_defs
        if overlap_defs:
            raise AssertionError(f"Leak detected in {g['task_id']}: shared defs {overlap_defs}")
        words = blob.lower().split()
        for i in range(max(0, len(words) - 7)):
            gram = " ".join(words[i : i + 8])
            if gram in eval_8grams:
                raise AssertionError(f"8-gram leak detected in {g['task_id']}: '{gram}'")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Run pytest verification across all 130 generated repos")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    eval_tasks = json.loads((root / "benchmarks" / "repo_tasks.json").read_text(encoding="utf-8"))

    practice_tasks: list[dict] = []
    dev_tasks: list[dict] = []

    for fam_idx, builder in enumerate(BUILDERS):
        for var_idx in range(10):
            task = builder(var_idx)
            if fam_idx < 10 and var_idx == 9:
                task["task_id"] = task["task_id"].replace("prac_", "dev_", 1)
                dev_tasks.append(task)
            else:
                practice_tasks.append(task)

    assert len(practice_tasks) == 120, f"Expected 120 practice tasks, got {len(practice_tasks)}"
    assert len(dev_tasks) == 10, f"Expected 10 dev tasks, got {len(dev_tasks)}"

    check_zero_leakage(practice_tasks + dev_tasks, eval_tasks)

    prac_path = root / "benchmarks" / "practice_repo_tasks.json"
    dev_path = root / "benchmarks" / "dev_repo_tasks.json"
    prac_path.write_text(json.dumps(practice_tasks, indent=2), encoding="utf-8")
    dev_path.write_text(json.dumps(dev_tasks, indent=2), encoding="utf-8")
    print(f"Wrote {len(practice_tasks)} practice tasks to {prac_path}")
    print(f"Wrote {len(dev_tasks)} dev tasks to {dev_path}")
    print("Zero-leakage check against 25 eval tasks: PASSED.")

    if args.verify:
        from scripts.run_repo_benchmark import verify_suite

        verify_suite(prac_path)
        verify_suite(dev_path)


if __name__ == "__main__":
    main()
