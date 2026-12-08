"""Auxiliary intermediate-value prediction heads for Japan Cup PPO training.

Adds an 8-dimensional dense supervision head on top of the actor trunk and/or
independent critic hidden state, predicting terminal physical outcomes from
every intermediate step:

  0..4 : terminal display stats (speed, stamina, power, guts, wisdom) / 2000.0
  5    : terminal remaining skill_pt / 2500.0
  6    : terminal learned skill count / 40.0
  7    : terminal Japan Cup raw_seconds delta (mean_raw_seconds - 116.0) / 10.0

Weights are zero-initialized so attaching these heads to a pretrained checkpoint
preserves policy logits and value predictions identically at step 0.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

AUX_NAMES = (
    "speed_norm",
    "stamina_norm",
    "power_norm",
    "guts_norm",
    "wisdom_norm",
    "skill_pt_norm",
    "learned_skills_norm",
    "raw_seconds_delta_norm",
)
AUX_DIM = len(AUX_NAMES)
STAT_SCALE = 2000.0
SKILL_PT_SCALE = 2500.0
SKILL_COUNT_SCALE = 40.0
TIME_CENTER = 116.0
TIME_SCALE = 10.0


def init_aux_params(hidden_dim: int, *, dtype=np.float64) -> dict[str, np.ndarray]:
    """Return zero-initialized auxiliary prediction head weights and bias."""
    if hidden_dim <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
    return {
        "aux_w": np.zeros((hidden_dim, AUX_DIM), dtype=dtype),
        "aux_b": np.zeros((AUX_DIM,), dtype=dtype),
    }


def extract_aux_targets(terminal: dict[str, Any]) -> np.ndarray:
    """Extract normalized 8-dim auxiliary targets from a finished episode terminal dict.

    Accepts either a standard `terminal` dict (with `display_stats`, `points_remaining`,
    `learned_skills`, `mean_raw_seconds`) or a dict with `stats` / `skill_pt`.
    """
    stats = terminal.get("display_stats")
    if stats is None:
        stats = terminal.get("stats")
    if isinstance(stats, dict):
        stats = [stats[key] for key in ("speed", "stamina", "power", "guts", "wisdom")]
    if stats is None or len(stats) != 5:
        raise ValueError("terminal must contain 5 display_stats")

    pts = terminal.get("points_remaining", terminal.get("skill_pt", 0))
    learned = terminal.get("learned_skills", ())
    learned_count = len(learned) if isinstance(learned, (list, tuple, set)) else int(learned)
    raw_sec = terminal.get("mean_raw_seconds")
    if raw_sec is None or not math.isfinite(float(raw_sec)):
        raw_delta = 0.0
    else:
        raw_delta = (float(raw_sec) - TIME_CENTER) / TIME_SCALE

    vec = np.array(
        [
            float(stats[0]) / STAT_SCALE,
            float(stats[1]) / STAT_SCALE,
            float(stats[2]) / STAT_SCALE,
            float(stats[3]) / STAT_SCALE,
            float(stats[4]) / STAT_SCALE,
            float(pts) / SKILL_PT_SCALE,
            float(learned_count) / SKILL_COUNT_SCALE,
            float(raw_delta),
        ],
        dtype=np.float64,
    )
    if not np.isfinite(vec).all():
        raise ValueError("Non-finite auxiliary target vector")
    return vec


def aux_forward_loss_grad(
    hidden: np.ndarray,
    aux_w: np.ndarray,
    aux_b: np.ndarray,
    targets: np.ndarray,
    *,
    coef: float = 0.1,
) -> dict[str, Any]:
    """Compute auxiliary predictions, MSE loss, and exact gradients.

    Parameters
    ----------
    hidden  : (N, H) shared hidden states (actor or critic)
    aux_w   : (H, AUX_DIM) linear projection
    aux_b   : (AUX_DIM,) bias
    targets : (N, AUX_DIM) or (AUX_DIM,) normalized terminal targets
    coef    : scalar loss multiplier (default 0.1)
    """
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(aux_w, dtype=np.float64)
    b = np.asarray(aux_b, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if h.ndim != 2:
        raise ValueError(f"hidden must be 2D (N, H), got {h.shape}")
    if y.ndim == 1:
        y = np.broadcast_to(y[None, :], (h.shape[0], AUX_DIM))
    if w.shape != (h.shape[1], AUX_DIM) or b.shape != (AUX_DIM,) or y.shape != (h.shape[0], AUX_DIM):
        raise ValueError(f"Shape mismatch: hidden={h.shape}, w={w.shape}, b={b.shape}, targets={y.shape}")

    pred = h @ w + b
    diff = pred - y
    mse = float(np.mean(diff * diff))
    scale = (2.0 * float(coef)) / float(diff.size)
    d_pred = diff * scale

    d_aux_w = h.T @ d_pred
    d_aux_b = d_pred.sum(axis=0)
    d_hidden = d_pred @ w.T
    return {
        "pred": pred,
        "mse": mse,
        "weighted_loss": float(coef) * mse,
        "d_hidden": d_hidden,
        "d_aux_w": d_aux_w,
        "d_aux_b": d_aux_b,
    }
