"""Same-horse final-shop GRPO micro-rollout and multi-panel Japan Cup evaluator.

This module provides two drop-in training improvements without modifying any
SHA-pinned files (`timing.py`, `train_jc_joint_v3.py`, `serve.py`):

1. `evaluate_multi_panel(game, *, panel_blocks=4)`:
   Runs `18 * panel_blocks` balanced-gate Japan Cup races (e.g. 2 -> 36 races,
   4 -> 72 races, 6 -> 108 races, up to 10 -> 180 races) in a single native
   `japan_cup.exe` call, reducing race-day skill-activation variance.

2. `sample_shop_grpo(ep, model, space, *, num_samples=4, ...)`:
   Freezes a career right at `shop_final`, forks `num_samples` independent
   clones of the exact same horse, samples `num_samples` distinct final-shop
   skill builds from `model`, evaluates each with `evaluate_multi_panel`, and
   computes low-variance same-horse group-relative advantages (GRPO).
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
import math
from random import Random
import statistics
import subprocess
from typing import Any

from practice_room.advisor import jc_coach_runner as runner
from practice_room.japan_cup import timing

DEFAULT_REWARD_CENTER = 116.0
MIN_PANEL_BLOCKS = 1
MAX_PANEL_BLOCKS = 10


@lru_cache(maxsize=64)
def _run_native_multi_panel(request_bytes: bytes, exe_path: str, exe_mtime_ns: int) -> str:
    proc = subprocess.run(
        [exe_path],
        input=request_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"japan_cup.exe failed (code {proc.returncode}): {err}")
    return proc.stdout.decode("utf-8")


def evaluate_multi_panel(game: Any, *, panel_blocks: int = 2) -> dict[str, Any]:
    """Evaluate a finished horse across `18 * panel_blocks` balanced-gate Japan Cup races.

    When `panel_blocks == 2` (36 races), delegates directly to `timing.evaluate_finished(game)`
    so receipts are 100% identical to the canonical 36-race panel.
    When `panel_blocks != 2` (e.g. 4 = 72 races, 6 = 108 races), passes `panel_blocks`
    to `japan_cup.exe` and validates balanced 18-gate blocks across all runs.
    """
    if type(panel_blocks) is not int or not (MIN_PANEL_BLOCKS <= panel_blocks <= MAX_PANEL_BLOCKS):
        raise ValueError(f"panel_blocks must be an int in {MIN_PANEL_BLOCKS}..{MAX_PANEL_BLOCKS}, got {panel_blocks!r}")

    if panel_blocks == 2:
        res = timing.evaluate_finished(game)
        if res.get("status") != "ok":
            raise RuntimeError(f"Japan Cup evaluation failed: {res.get('reason') or res.get('error_code')}")
        raw_vals = [float(s["raw_seconds"]) for s in res["samples"]]
        return {
            "status": "ok",
            "panel_blocks": 2,
            "race_count": len(raw_vals),
            "mean_raw_seconds": float(res["mean_raw_seconds"]),
            "median_raw_seconds": float(res["median_raw_seconds"]),
            "p10_raw_seconds": float(res["p10_raw_seconds"]),
            "p90_raw_seconds": float(res["p90_raw_seconds"]),
            "std_raw_seconds": float(statistics.pstdev(raw_vals)) if len(raw_vals) > 1 else 0.0,
            "samples": res["samples"],
            "learned_skills": list(res["export"]["learned_skills"]),
            "points_remaining": int(game.skill_pt),
            "native_receipt": res,
        }

    timing.require_timing_domain(game)
    if not timing.is_finished_product(game):
        raise ValueError("Game is not a settled finished product")

    product = timing._export(game)
    coverage = timing._map_skills(game)
    request = timing._request(product, coverage)
    request["panel_blocks"] = panel_blocks

    exe = timing.NATIVE
    raw_out = _run_native_multi_panel(timing._json(request), str(exe), exe.stat().st_mtime_ns)
    receipt = json.loads(raw_out)
    runs = receipt.get("runs")
    expected_races = panel_blocks * 18
    if not isinstance(runs, list) or len(runs) != expected_races:
        raise RuntimeError(f"Expected {expected_races} runs for panel_blocks={panel_blocks}, got {len(runs) if isinstance(runs, list) else type(runs)}")

    gates = [int(r["gate_number"]) for r in runs]
    for block_idx in range(panel_blocks):
        block = gates[block_idx * 18 : (block_idx + 1) * 18]
        if sorted(block) != list(range(1, 19)):
            raise RuntimeError(f"Unbalanced gate block {block_idx} in multi-panel receipt")

    raw_vals = [float(r["raw_seconds"]) for r in runs]
    summary = timing._clock_summary(raw_vals)
    return {
        "status": "ok",
        "panel_blocks": panel_blocks,
        "race_count": expected_races,
        "mean_raw_seconds": float(summary["mean"]),
        "median_raw_seconds": float(summary["median"]),
        "p10_raw_seconds": float(summary["p10"]),
        "p90_raw_seconds": float(summary["p90"]),
        "std_raw_seconds": float(statistics.pstdev(raw_vals)) if len(raw_vals) > 1 else 0.0,
        "samples": [
            {
                "seed": int(r["seed"]),
                "gate_number": int(r["gate_number"]),
                "rank": int(r["finish_order"]),
                "raw_seconds": float(r["raw_seconds"]),
                "scaled_seconds": float(r["finish_seconds"]),
            }
            for r in runs
        ],
        "learned_skills": list(product["learned_skills"]),
        "points_remaining": int(game.skill_pt),
        "native_receipt": receipt,
    }


def compute_grpo_advantages(
    rewards: list[float],
    *,
    normalize: bool = True,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute same-horse group-relative advantages (GRPO) for a list of branch rewards."""
    if len(rewards) < 2:
        raise ValueError("GRPO requires at least 2 samples per horse")
    if not all(isinstance(r, (int, float)) and math.isfinite(r) for r in rewards):
        raise ValueError("All branch rewards must be finite numbers")

    mean_r = statistics.fmean(rewards)
    centered = [float(r - mean_r) for r in rewards]
    std_r = math.sqrt(statistics.fmean(c * c for c in centered))
    if normalize and std_r > eps:
        advantages = [float(c / std_r) for c in centered]
    else:
        advantages = list(centered)

    return {
        "mean_reward": float(mean_r),
        "std_reward": float(std_r),
        "centered": centered,
        "advantages": advantages,
        "normalized": bool(normalize and std_r > eps),
    }


def derive_branch_seeds(base_seed: int, num_samples: int) -> tuple[int, ...]:
    """Derive deterministic, distinct nonnegative policy seeds for K shop branches."""
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("base_seed must be a nonnegative int")
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("num_samples must be an int >= 2")
    return tuple(base_seed * 1009 + k * 7919 + 17 for k in range(num_samples))


def sample_shop_grpo(
    ep: Any,
    model: Any,
    space: Any,
    *,
    num_samples: int = 4,
    base_seed: int = 0,
    panel_blocks: int = 2,
    reward_center: float = DEFAULT_REWARD_CENTER,
    normalize: bool = True,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Fork a career at `shop_final` into K independent final-shop rollouts on the same horse.

    Original `ep` and `ep.game.rng` are strictly preserved without mutation.
    Returns per-branch traces, multi-panel Japan Cup scores, and GRPO advantages.
    """
    import train_jc_ppo256 as train_ppo

    if ep.pending is None or ep.pending.kind != "shop_final":
        kind = getattr(ep.pending, "kind", None)
        raise ValueError(f"sample_shop_grpo must be called at pending stop 'shop_final', got {kind!r}")

    rng_before = train_ppo.rng_sha(ep.game)
    seeds = derive_branch_seeds(base_seed, num_samples)
    branches: list[dict[str, Any]] = []

    for idx, branch_seed in enumerate(seeds):
        branch = runner.fork_episode(ep)
        branch._shop_grpo_done = True
        stats = train_ppo.v3.profile()
        trace, counts, _ = train_ppo.run_career(
            branch,
            model,
            space,
            stats,
            Random(branch_seed),
            include_trace=True,
            fork_seeds=(),
        )
        panel = evaluate_multi_panel(branch.game, panel_blocks=panel_blocks)
        raw_sec = panel["mean_raw_seconds"]
        branch_reward = float(reward_center - raw_sec)
        branches.append(
            {
                "branch_index": idx,
                "policy_seed": branch_seed,
                "mean_raw_seconds": raw_sec,
                "std_raw_seconds": panel["std_raw_seconds"],
                "race_count": panel["race_count"],
                "panel_blocks": panel["panel_blocks"],
                "reward": branch_reward,
                "learned_skills": panel["learned_skills"],
                "points_remaining": panel["points_remaining"],
                "decision_counts": dict(counts),
                "trace": trace,
            }
        )

    if train_ppo.rng_sha(ep.game) != rng_before:
        raise RuntimeError("sample_shop_grpo unexpectedly mutated the source episode RNG")

    rewards = [b["reward"] for b in branches]
    grpo = compute_grpo_advantages(rewards, normalize=normalize, eps=eps)

    for b, adv, cen in zip(branches, grpo["advantages"], grpo["centered"], strict=True):
        b["grpo_advantage"] = adv
        b["grpo_centered"] = cen
        for step in b["trace"]:
            if step.get("kind") == "shop_final":
                step["grpo_advantage"] = adv
                step["grpo_centered"] = cen
                step["grpo_group_mean_reward"] = grpo["mean_reward"]
                step["grpo_group_std_reward"] = grpo["std_reward"]
                # Compatible with jc_ppo256._prepare (at gamma=1.0, advantage = terminal_reward - fork_baseline)
                step["fork_baseline"] = grpo["mean_reward"]

    seconds = [b["mean_raw_seconds"] for b in branches]
    best_idx = min(range(len(branches)), key=lambda i: branches[i]["mean_raw_seconds"])
    return {
        "num_samples": num_samples,
        "panel_blocks": panel_blocks,
        "race_count_per_branch": panel_blocks * 18,
        "reward_center": float(reward_center),
        "best_branch_index": best_idx,
        "best_raw_seconds": float(min(seconds)),
        "mean_raw_seconds": float(statistics.fmean(seconds)),
        "worst_raw_seconds": float(max(seconds)),
        "spread_seconds": float(max(seconds) - min(seconds)),
        "mean_reward": grpo["mean_reward"],
        "std_reward": grpo["std_reward"],
        "normalized": grpo["normalized"],
        "branches": branches,
    }


def build_shop_grpo_ppo_episodes(grpo_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a `sample_shop_grpo` result into PPO-compatible shop-only episode dicts.

    Each returned episode contains only the `shop_final` steps of one branch with
    `deck_mode='fixed'` and `fork_baseline = group_mean_reward`, so it can be fed
    directly into `jc_ppo256.update(...)` or `jc_ppo_torch.update(...)` alongside
    (or separately from) standard full-career episodes.
    """
    episodes: list[dict[str, Any]] = []
    for branch in grpo_result["branches"]:
        shop_trace = [deepcopy(s) for s in branch["trace"] if s.get("kind") == "shop_final"]
        if not shop_trace:
            continue
        episodes.append(
            {
                "deck_mode": "fixed",
                "failed": False,
                "terminal_reward": float(branch["reward"]),
                "steps": shop_trace,
                "grpo_branch_index": int(branch["branch_index"]),
                "grpo_advantage": float(branch["grpo_advantage"]),
                "grpo_centered": float(branch["grpo_centered"]),
                "mean_raw_seconds": float(branch["mean_raw_seconds"]),
                "race_count": int(branch["race_count"]),
            }
        )
    return episodes
