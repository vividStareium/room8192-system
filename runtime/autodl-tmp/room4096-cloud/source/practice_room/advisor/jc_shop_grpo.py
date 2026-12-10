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
from dataclasses import dataclass
from functools import lru_cache
from inspect import getattr_static
import json
import math
import os
from random import Random
import statistics
import subprocess
from typing import Any

from practice_room.advisor import jc_coach_runner as runner
from practice_room.japan_cup import jc_training_release, timing

DEFAULT_REWARD_CENTER = 116.0
MIN_PANEL_BLOCKS = 1
MAX_PANEL_BLOCKS = 10


@dataclass(frozen=True)
class ShopGRPOConfig:
    rloo: bool = False
    drop_zero_spread: bool = False
    eval_dedup: bool = False


def resolve_shop_grpo_config(environ=None) -> ShopGRPOConfig:
    env = os.environ if environ is None else environ

    def enabled(name):
        return env.get(name, "0").strip().lower() in ("1", "true", "on")

    return ShopGRPOConfig(
        rloo=enabled("UMA_SHOP_GRPO_RLOO"),
        drop_zero_spread=enabled("UMA_SHOP_GRPO_DROP_ZERO_SPREAD"),
        eval_dedup=enabled("UMA_SHOP_GRPO_EVAL_DEDUP"),
    )


@lru_cache(maxsize=64)
def _run_native_multi_panel(request_bytes: bytes, exe_path: str, exe_mtime_ns: int,
                            asset_identity=None) -> str:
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


def _evaluation_release(panel_blocks):
    binding = jc_training_release.active_worker_release_context()
    if binding is not None and panel_blocks != 2:
        raise jc_training_release.BindingError("Pinned Shop GRPO requires panel_blocks=2")
    return binding


def evaluate_multi_panel(game: Any, *, panel_blocks: int = 2, _asset_identity=None) -> dict[str, Any]:
    """Evaluate a finished horse across `18 * panel_blocks` balanced-gate Japan Cup races.

    Pinned workers require the verified 36-race candidate panel. Legacy callers
    can also select other panel sizes, with each block checked for balanced gates.
    """
    binding = _evaluation_release(panel_blocks)
    if type(panel_blocks) is not int or not (MIN_PANEL_BLOCKS <= panel_blocks <= MAX_PANEL_BLOCKS):
        raise ValueError(f"panel_blocks must be an int in {MIN_PANEL_BLOCKS}..{MAX_PANEL_BLOCKS}, got {panel_blocks!r}")

    if panel_blocks == 2:
        res = (timing.evaluate_finished(game) if binding is None
               else jc_training_release.evaluate_shop_panel(game, binding))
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
    native_args = (timing._json(request), str(exe), exe.stat().st_mtime_ns)
    # Include the same asset domain in the underlying multi-panel cache on opt-in calls.
    raw_out = (_run_native_multi_panel(*native_args) if _asset_identity is None
               else _run_native_multi_panel(*native_args, _asset_identity))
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


_NATIVE_EVALUATOR = evaluate_multi_panel
_NATIVE_FINISHED_EVALUATOR = timing.evaluate_finished


def _native_eval_key(game: Any, *, panel_blocks: int) -> tuple | None:
    binding = _evaluation_release(panel_blocks)
    if not timing.is_finished_product(game):
        return None
    if binding is not None:
        return jc_training_release.shop_panel_cache_key(game, binding, panel_blocks)
    try:
        assets = timing._assets()
    except (OSError, timing.TimingError):
        # Preserve the evaluator's handling of an unavailable native domain.
        return None
    product = timing._export(game)
    coverage = timing._map_skills(deepcopy(game) if panel_blocks == 2 else game)
    request = timing._request(product, coverage)
    request["panel_blocks"] = panel_blocks
    # The pinned binary supplies the race configuration. The full export and
    # coverage also protect receipt fields absent from the native request.
    return (assets, panel_blocks, timing._json(request), timing._json(timing._preset()),
            timing._json(product), timing._json(coverage), int(game.skill_pt))


def compute_grpo_advantages(
    rewards: list[float],
    *,
    normalize: bool | None = None,
    eps: float = 1e-6,
    rloo: bool = False,
) -> dict[str, Any]:
    """Compute same-horse group-relative advantages (GRPO) for a list of branch rewards."""
    if len(rewards) < 2:
        raise ValueError("GRPO requires at least 2 samples per horse")
    if not all(isinstance(r, (int, float)) and math.isfinite(r) for r in rewards):
        raise ValueError("All branch rewards must be finite numbers")
    if rloo and normalize:
        raise ValueError("RLOO v1 prohibits intra-group std normalization")
    if normalize is None:
        normalize = not rloo

    mean_r = math.fsum(rewards) / len(rewards) if rloo else statistics.fmean(rewards)
    centered = [float(r - mean_r) for r in rewards]
    std_r = math.sqrt(statistics.fmean(c * c for c in centered))
    exact_zero_spread = max(rewards) == min(rewards)
    if rloo:
        scale = len(rewards) / (len(rewards) - 1)
        advantages = [0.0] * len(rewards) if exact_zero_spread else [scale * c for c in centered]
    elif normalize and std_r > eps:
        advantages = [float(c / std_r) for c in centered]
    else:
        advantages = list(centered)

    return {
        "mean_reward": float(mean_r),
        "std_reward": float(std_r),
        "centered": centered,
        "advantages": advantages,
        "normalized": bool(normalize and std_r > eps),
        "baseline_mode": "rloo" if rloo else "group_mean",
        "exact_zero_spread": exact_zero_spread,
    }


def derive_branch_seeds(base_seed: int, num_samples: int) -> tuple[int, ...]:
    """Derive deterministic, distinct nonnegative policy seeds for K shop branches."""
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("base_seed must be a nonnegative int")
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("num_samples must be an int >= 2")
    return tuple(base_seed * 1009 + k * 7919 + 17 for k in range(num_samples))


def _shared_prefix_metrics(branches):
    sequences = []
    for branch in branches:
        choices = []
        for step in branch["trace"]:
            if step.get("kind") == "shop_final":
                selected = step.get("selected_id")
                choices.append(step.get("choice") if selected is None else selected)
        sequences.append(choices)
    prefix_len = 0
    for first, *others in zip(*sequences):
        if first is None or any(choice != first for choice in others):
            break
        prefix_len += 1
    shared = prefix_len * len(branches)
    total = sum(map(len, sequences))
    return dict(shared_prefix_len=prefix_len, shared_prefix_steps=shared, total_shop_steps=total,
                shared_prefix_ratio=shared / total if total else 0.0)


def sample_shop_grpo(
    ep: Any,
    model: Any,
    space: Any,
    *,
    num_samples: int = 4,
    base_seed: int = 0,
    panel_blocks: int = 2,
    reward_center: float = DEFAULT_REWARD_CENTER,
    normalize: bool | None = None,
    eps: float = 1e-6,
    rloo: bool | None = None,
    drop_zero_spread: bool | None = None,
    eval_dedup: bool | None = None,
) -> dict[str, Any]:
    """Fork a career at `shop_final` into K independent final-shop rollouts on the same horse.

    Original `ep` and `ep.game.rng` are strictly preserved without mutation.
    Returns per-branch traces, multi-panel Japan Cup scores, and GRPO advantages.

    A replacement evaluator can opt in via an explicit
    `_deterministic_dedup_key(game, panel_blocks=...)` returning complete canonical
    bytes or None to bypass caching for that game. `_stochastic=True` disables
    caching even when the evaluator provides a key.
    """
    import train_jc_ppo256 as train_ppo

    if ep.pending is None or ep.pending.kind != "shop_final":
        kind = getattr(ep.pending, "kind", None)
        raise ValueError(f"sample_shop_grpo must be called at pending stop 'shop_final', got {kind!r}")

    rng_before = train_ppo.rng_sha(ep.game)
    seeds = derive_branch_seeds(base_seed, num_samples)
    branches: list[dict[str, Any]] = []
    if rloo is None or drop_zero_spread is None or eval_dedup is None:
        config = resolve_shop_grpo_config()
        rloo = config.rloo if rloo is None else rloo
        drop_zero_spread = config.drop_zero_spread if drop_zero_spread is None else drop_zero_spread
        eval_dedup = config.eval_dedup if eval_dedup is None else eval_dedup
    if rloo and normalize:
        raise ValueError("RLOO v1 prohibits intra-group std normalization")

    evaluator = evaluate_multi_panel
    native = evaluator is _NATIVE_EVALUATOR
    key_for = None
    if eval_dedup and getattr_static(evaluator, "_stochastic", False) is not True:
        if native:
            if (panel_blocks != 2 or timing.evaluate_finished is _NATIVE_FINISHED_EVALUATOR
                    or _evaluation_release(panel_blocks) is not None):
                key_for = _native_eval_key
        elif getattr_static(evaluator, "_deterministic_dedup_key", None) is not None:
            key_for = getattr(evaluator, "_deterministic_dedup_key")
            if not callable(key_for):
                raise TypeError("_deterministic_dedup_key must be callable")
    panel_cache = {}
    cache_hits = 0
    panel_fields = ("mean_raw_seconds", "std_raw_seconds", "race_count", "panel_blocks",
                    "learned_skills", "points_remaining")
    capture = train_ppo.core_api()._room256_input_capture

    for idx, branch_seed in enumerate(seeds):
        branch = runner.fork_episode(ep)
        branch._shop_grpo_done = True
        stats = train_ppo.v3.profile()
        # The worker's live input list must correspond one-to-one to its
        # regular career trace. Branch decisions travel in their own traces.
        token = capture.set(None)
        try:
            trace, counts, _ = train_ppo.run_career(
                branch, model, space, stats, Random(branch_seed), include_trace=True, fork_seeds=(),
            )
        finally:
            capture.reset(token)
        key = None
        game_rng = getattr(branch.game, "rng", None) if key_for is not None else None
        check_rng = callable(getattr(game_rng, "getstate", None))
        if check_rng:
            branch_rng_before = game_rng.getstate()
            key = key_for(branch.game, panel_blocks=panel_blocks)
            if branch.game.rng.getstate() != branch_rng_before:
                raise RuntimeError("Shop GRPO evaluation key changed the branch RNG")
            if key is not None and not native and not isinstance(key, bytes):
                raise TypeError("_deterministic_dedup_key must return bytes or None")
        if key is not None and key in panel_cache:
            panel = deepcopy(panel_cache[key])
            cache_hits += 1
        else:
            kwargs = {"_asset_identity": key[0]} if native and key is not None and panel_blocks != 2 else {}
            evaluated = evaluator(branch.game, panel_blocks=panel_blocks, **kwargs)
            panel = {name: evaluated[name] for name in panel_fields}
            if key is not None:
                panel_cache[key] = panel
        if check_rng and (native or key is not None) and branch.game.rng.getstate() != branch_rng_before:
            raise RuntimeError("Shop GRPO terminal evaluation changed the branch RNG")
        branches.append(
            {
                "branch_index": idx,
                "policy_seed": branch_seed,
                **panel,
                "reward": float(reward_center - panel["mean_raw_seconds"]),
                "decision_counts": dict(counts),
                "trace": trace,
            }
        )

    if train_ppo.rng_sha(ep.game) != rng_before:
        raise RuntimeError("sample_shop_grpo unexpectedly mutated the source episode RNG")

    rewards = [b["reward"] for b in branches]
    grpo = compute_grpo_advantages(rewards, normalize=normalize, eps=eps, rloo=rloo)
    prefix = _shared_prefix_metrics(branches)
    prefix_len = prefix["shared_prefix_len"]

    for b, adv, cen in zip(branches, grpo["advantages"], grpo["centered"], strict=True):
        b["grpo_advantage"] = adv
        b["grpo_centered"] = cen
        shop_steps = (step for step in b["trace"] if step.get("kind") == "shop_final")
        for shop_idx, step in enumerate(shop_steps):
            masked = shop_idx < prefix_len
            step["grpo_prefix_masked"] = masked
            step["grpo_advantage"] = 0.0 if masked else adv
            step["grpo_centered"] = cen
            step["grpo_group_mean_reward"] = grpo["mean_reward"]
            step["grpo_group_std_reward"] = grpo["std_reward"]
            step["fork_baseline"] = b["reward"] - adv if rloo else grpo["mean_reward"]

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
        "rloo": rloo,
        "baseline_mode": grpo["baseline_mode"],
        "exact_zero_spread": grpo["exact_zero_spread"],
        "drop_zero_spread": drop_zero_spread,
        "eval_dedup_enabled": eval_dedup,
        "eval_total_branches": len(branches),
        "eval_unique_builds": len(branches) - cache_hits,
        "eval_cache_hits": cache_hits,
        "shared_prefix_masked_steps": prefix["shared_prefix_steps"],
        **prefix,
        "branches": branches,
    }


def build_shop_grpo_ppo_episodes(
    grpo_result: dict[str, Any], *, drop_zero_spread: bool | None = None,
) -> list[dict[str, Any]]:
    """Convert a `sample_shop_grpo` result into PPO-compatible shop-only episode dicts.

    Each branch contributes its group-relative advantage after the shared shop
    prefix and has zero critic weight in either PPO updater.
    """
    if drop_zero_spread is None:
        drop_zero_spread = grpo_result.get("drop_zero_spread")
        if drop_zero_spread is None:
            drop_zero_spread = resolve_shop_grpo_config().drop_zero_spread
    if drop_zero_spread and grpo_result.get("exact_zero_spread") is True:
        return []
    episodes: list[dict[str, Any]] = []
    for branch in grpo_result["branches"]:
        shop_trace = [deepcopy(s) for s in branch["trace"] if s.get("kind") == "shop_final"]
        if not shop_trace:
            continue
        advantage = float(branch["grpo_advantage"])
        for step in shop_trace:
            step["grpo_advantage"] = 0.0 if step.get("grpo_prefix_masked") is True else advantage
        episodes.append(
            {
                "deck_mode": "fixed",
                "failed": False,
                "terminal_reward": float(branch["reward"]),
                "steps": shop_trace,
                "grpo_actor_only": True,
                "grpo_branch_index": int(branch["branch_index"]),
                "grpo_advantage": advantage,
                "grpo_centered": float(branch["grpo_centered"]),
                "mean_raw_seconds": float(branch["mean_raw_seconds"]),
                "race_count": int(branch["race_count"]),
            }
        )
    return episodes
