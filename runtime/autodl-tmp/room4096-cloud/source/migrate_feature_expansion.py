"""Zero-init checkpoint migrator: V1 -> V2 features + optional 2x width + auxiliary heads.

Supports both standard `deep4096_room256` checkpoints and the AutoDL
`deep4096_room4096_trial` architecture (`shared-turn-shop-independent-critic/v2`
with factored residuals and uint8 `metadata`).

Usage:
    # V2 input features only (1x width):
    py -3.13 migrate_feature_expansion.py --input old.npz --output v2.npz

    # V2 input features + 2x network width + 8-dim auxiliary heads (recommended):
    py -3.13 migrate_feature_expansion.py --input old.npz --output v2_2x.npz --width-scale 2 --add-aux-heads --init-new-noise 1e-3

    # Read-only dry run with full end-to-end equivalence check:
    py -3.13 migrate_feature_expansion.py --input old.npz --width-scale 2 --add-aux-heads --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from practice_room.advisor.jc_aux_heads import AUX_DIM, AUX_NAMES
from practice_room.advisor.jc_feature_expansion import (
    EXPANSION_VERSION,
    NEW_CARD_DIM,
    NEW_FEATURE_DIM,
    NEW_GLOBAL_DIM,
    OLD_CARD_DIM,
    OLD_FEATURE_DIM,
    OLD_GLOBAL_DIM,
)

POOL_COUNT = 4


def _pad_nd(arr: np.ndarray, new_shape: tuple[int, ...]) -> np.ndarray:
    out = np.zeros(new_shape, dtype=arr.dtype)
    slices = tuple(slice(0, s) for s in arr.shape)
    out[slices] = arr
    return out


def _add_noise(arr: np.ndarray, slc: tuple[Any, ...], rng: np.random.Generator, scale: float) -> None:
    if scale > 0.0:
        view = arr[slc]
        view[...] = rng.normal(0.0, scale, size=view.shape).astype(arr.dtype)


def expand_checkpoint_arrays(
    arrays: dict[str, np.ndarray],
    meta: dict[str, Any] | None = None,
    *,
    width_scale: int = 1,
    add_aux_heads: bool = False,
    init_new_noise: float = 0.0,
    noise_seed: int = 0,
    reset_adam: bool | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Expand V1 checkpoint tensors to V2 input dims, optional `width_scale`x width, and aux heads.

    Guarantees exact mathematical equivalence (`max |diff| < 1e-12`) on all policy logits
    and value outputs at step 0, even when `init_new_noise > 0` (asymmetric zero-output init).
    """
    if width_scale not in (1, 2):
        raise ValueError(f"width_scale must be 1 or 2, got {width_scale}")
    if init_new_noise < 0.0:
        raise ValueError("init_new_noise must be >= 0")
    if reset_adam is None:
        reset_adam = width_scale > 1

    new_meta = dict(meta or {})
    rng = np.random.default_rng(noise_seed)
    ws = width_scale
    out: dict[str, np.ndarray] = {}

    for k, v in arrays.items():
        if reset_adam and k.startswith("adam_"):
            continue
        out[k] = np.array(v, copy=True)

    # Infer old core widths from actual tensors
    old_token = arrays["token_w"].shape[1] if "token_w" in arrays else int(new_meta.get("token_dim", 1024))
    new_token = old_token * ws
    old_hidden = arrays["trunk_b"].shape[0] if "trunk_b" in arrays else int(new_meta.get("hidden_size", 4096))
    new_hidden = old_hidden * ws
    old_cand = arrays["trunk_w"].shape[1] if "trunk_w" in arrays else old_hidden
    new_cand = old_cand * ws

    # 1) Token encoder & peer interaction
    if "token_w" in arrays:
        tw = arrays["token_w"]
        if tw.shape[0] != OLD_CARD_DIM:
            raise ValueError(f"Expected token_w.shape[0] == {OLD_CARD_DIM}, got {tw.shape}")
        expanded_tw = _pad_nd(tw, (NEW_CARD_DIM, new_token))
        if ws > 1 and init_new_noise > 0.0:
            _add_noise(expanded_tw, (slice(0, OLD_CARD_DIM), slice(old_token, new_token)), rng, init_new_noise)
        out["token_w"] = expanded_tw
    if "token_b" in arrays:
        out["token_b"] = _pad_nd(arrays["token_b"], (new_token,))
    for name in ("self_w", "peer_w"):
        if name in arrays:
            w = arrays[name]
            expanded = _pad_nd(w, (new_token, new_token))
            if ws > 1 and init_new_noise > 0.0:
                _add_noise(expanded, (slice(0, old_token), slice(old_token, new_token)), rng, init_new_noise)
            out[name] = expanded
    if "interaction_b" in arrays:
        out["interaction_b"] = _pad_nd(arrays["interaction_b"], (new_token,))

    # 2) Trunk input projection: [features | pool_0..pool_3 | occupancy]
    if "trunk_w" in arrays:
        trw = arrays["trunk_w"]
        old_in = trw.shape[0]
        expected_old_in = OLD_FEATURE_DIM + POOL_COUNT * old_token + POOL_COUNT
        if old_in == expected_old_in:
            new_in = NEW_FEATURE_DIM + POOL_COUNT * new_token + POOL_COUNT
            expanded_trw = np.zeros((new_in, new_cand), dtype=trw.dtype)
            # Old feature rows -> [:OLD_FEATURE_DIM, :old_cand]
            expanded_trw[:OLD_FEATURE_DIM, :old_cand] = trw[:OLD_FEATURE_DIM, :]
            # New V2 feature rows [OLD_FEATURE_DIM..NEW_FEATURE_DIM) remain exact 0.0
            # Each pool block: old [OLD_FEATURE_DIM + p*old_token .. +old_token] -> new [NEW_FEATURE_DIM + p*new_token .. +old_token]
            for p in range(POOL_COUNT):
                src = OLD_FEATURE_DIM + p * old_token
                dst = NEW_FEATURE_DIM + p * new_token
                expanded_trw[dst : dst + old_token, :old_cand] = trw[src : src + old_token, :]
            # Trailing occupancy rows
            expanded_trw[-POOL_COUNT:, :old_cand] = trw[-POOL_COUNT:, :]
            if ws > 1 and init_new_noise > 0.0:
                # Upstream noise into new candidate_hidden cols; downstream candidate_up[old_cand:] stays exact 0.0
                _add_noise(expanded_trw, (slice(0, OLD_FEATURE_DIM), slice(old_cand, new_cand)), rng, init_new_noise)
            out["trunk_w"] = expanded_trw
        else:
            # Generic fallback for synthetic small tests where pool_cols != 4*old_token + 4
            pool_cols = old_in - OLD_FEATURE_DIM
            expanded_trw = np.zeros((NEW_FEATURE_DIM + pool_cols, new_cand), dtype=trw.dtype)
            expanded_trw[:OLD_FEATURE_DIM, :old_cand] = trw[:OLD_FEATURE_DIM, :]
            expanded_trw[NEW_FEATURE_DIM:, :old_cand] = trw[OLD_FEATURE_DIM:, :]
            out["trunk_w"] = expanded_trw

    if "candidate_up" in arrays:
        # Downstream projection from candidate_hidden -> hidden: new rows [old_cand:] MUST stay exact 0.0
        out["candidate_up"] = _pad_nd(arrays["candidate_up"], (new_cand, new_hidden))
    if "trunk_b" in arrays:
        out["trunk_b"] = _pad_nd(arrays["trunk_b"], (new_hidden,))

    # 3) Residual blocks (both factored residual_i_w + residual_i_right and dense residual_i_w)
    for idx in range(1, 16):
        w_key = f"residual_{idx}_w"
        r_key = f"residual_{idx}_right"
        b_key = f"residual_{idx}_b"
        if w_key not in arrays:
            continue
        rw = arrays[w_key]
        if r_key in arrays:
            old_rank = rw.shape[1]
            new_rank = old_rank * ws
            expanded_rw = _pad_nd(rw, (new_hidden, new_rank))
            if ws > 1 and init_new_noise > 0.0:
                _add_noise(expanded_rw, (slice(0, old_hidden), slice(old_rank, new_rank)), rng, init_new_noise)
            out[w_key] = expanded_rw
            # Downstream right projection: new rows [old_rank:] stay exact 0.0
            out[r_key] = _pad_nd(arrays[r_key], (new_rank, new_hidden))
        else:
            expanded_rw = _pad_nd(rw, (new_hidden, new_hidden))
            out[w_key] = expanded_rw
        if b_key in arrays:
            out[b_key] = _pad_nd(arrays[b_key], (new_hidden,))

    # 4) Visible-state adapter (obs_*)
    if "obs_global_w" in arrays:
        ogw = arrays["obs_global_w"]
        if ogw.shape[0] != OLD_GLOBAL_DIM:
            raise ValueError(f"Expected obs_global_w.shape[0] == {OLD_GLOBAL_DIM}, got {ogw.shape}")
        old_obs = ogw.shape[1]
        new_obs = old_obs * ws
        expanded_ogw = _pad_nd(ogw, (NEW_GLOBAL_DIM, new_obs))
        if ws > 1 and init_new_noise > 0.0:
            _add_noise(expanded_ogw, (slice(0, OLD_GLOBAL_DIM), slice(old_obs, new_obs)), rng, init_new_noise)
        out["obs_global_w"] = expanded_ogw
        if "obs_item_w" in arrays:
            oiw = arrays["obs_item_w"]
            expanded_oiw = _pad_nd(oiw, (oiw.shape[0], new_obs))
            if ws > 1 and init_new_noise > 0.0:
                _add_noise(expanded_oiw, (slice(None), slice(old_obs, new_obs)), rng, init_new_noise)
            out["obs_item_w"] = expanded_oiw
        if "obs_query" in arrays:
            oq = arrays["obs_query"]
            expanded_oq = _pad_nd(oq, (new_hidden, new_obs))
            if ws > 1 and init_new_noise > 0.0:
                _add_noise(expanded_oq, (slice(0, old_hidden), slice(old_obs, new_obs)), rng, init_new_noise)
            out["obs_query"] = expanded_oq
        if "obs_up" in arrays:
            # Downstream projection: new rows [old_obs:] stay exact 0.0
            out["obs_up"] = _pad_nd(arrays["obs_up"], (new_obs, new_hidden))

    # 5) Context adapter (ctx_*)
    if "ctx_down" in arrays:
        cd = arrays["ctx_down"]
        branches, _, old_ctx = cd.shape
        new_ctx = old_ctx * ws
        expanded_cd = _pad_nd(cd, (branches, new_hidden, new_ctx))
        if ws > 1 and init_new_noise > 0.0:
            _add_noise(expanded_cd, (slice(None), slice(0, old_hidden), slice(old_ctx, new_ctx)), rng, init_new_noise)
        out["ctx_down"] = expanded_cd
        if "ctx_side" in arrays:
            cs = arrays["ctx_side"]
            expanded_cs = _pad_nd(cs, (branches, cs.shape[1], new_ctx))
            if ws > 1 and init_new_noise > 0.0:
                _add_noise(expanded_cs, (slice(None), slice(None), slice(old_ctx, new_ctx)), rng, init_new_noise)
            out["ctx_side"] = expanded_cs
        for name in ("ctx_self", "ctx_peer"):
            if name in arrays:
                w = arrays[name]
                expanded = _pad_nd(w, (branches, new_ctx, new_ctx))
                if ws > 1 and init_new_noise > 0.0:
                    _add_noise(expanded, (slice(None), slice(0, old_ctx), slice(old_ctx, new_ctx)), rng, init_new_noise)
                out[name] = expanded
        for name in ("ctx_b1", "ctx_b2"):
            if name in arrays:
                out[name] = _pad_nd(arrays[name], (branches, new_ctx))
        if "ctx_up" in arrays:
            # Downstream projection: new rows [:, old_ctx:, :] stay exact 0.0
            out["ctx_up"] = _pad_nd(arrays["ctx_up"], (branches, new_ctx, new_hidden))

    # 6) Policy heads: new cols [old_hidden:] stay exact 0.0
    if "heads" in arrays:
        h = arrays["heads"]
        out["heads"] = _pad_nd(h, (h.shape[0], new_hidden))

    # 7) Independent Critic (if present) + value_w
    has_indep_critic = "critic_global_w" in arrays
    if has_indep_critic:
        old_critic = arrays["critic_global_w"].shape[1]
        new_critic = old_critic * ws
        cgw = arrays["critic_global_w"]
        if cgw.shape[0] != OLD_GLOBAL_DIM:
            raise ValueError(f"Expected critic_global_w.shape[0] == {OLD_GLOBAL_DIM}, got {cgw.shape}")
        expanded_cgw = _pad_nd(cgw, (NEW_GLOBAL_DIM, new_critic))
        if ws > 1 and init_new_noise > 0.0:
            _add_noise(expanded_cgw, (slice(0, OLD_GLOBAL_DIM), slice(old_critic, new_critic)), rng, init_new_noise)
        out["critic_global_w"] = expanded_cgw

        if "critic_item_w" in arrays:
            ciw = arrays["critic_item_w"]
            expanded_ciw = _pad_nd(ciw, (ciw.shape[0], new_critic))
            if ws > 1 and init_new_noise > 0.0:
                _add_noise(expanded_ciw, (slice(None), slice(old_critic, new_critic)), rng, init_new_noise)
            out["critic_item_w"] = expanded_ciw

        if "critic_card_w" in arrays:
            ccw = arrays["critic_card_w"]
            if ccw.shape[0] != OLD_CARD_DIM:
                raise ValueError(f"Expected critic_card_w.shape[0] == {OLD_CARD_DIM}, got {ccw.shape}")
            expanded_ccw = _pad_nd(ccw, (NEW_CARD_DIM, new_critic))
            if ws > 1 and init_new_noise > 0.0:
                _add_noise(expanded_ccw, (slice(0, OLD_CARD_DIM), slice(old_critic, new_critic)), rng, init_new_noise)
            out["critic_card_w"] = expanded_ccw

        if "critic_phase_b" in arrays:
            cpb = arrays["critic_phase_b"]
            out["critic_phase_b"] = _pad_nd(cpb, (cpb.shape[0], new_critic))
        if "critic_residual_w" in arrays:
            crw = arrays["critic_residual_w"]
            expanded_crw = _pad_nd(crw, (new_critic, new_critic))
            if ws > 1 and init_new_noise > 0.0:
                _add_noise(expanded_crw, (slice(0, old_critic), slice(old_critic, new_critic)), rng, init_new_noise)
            out["critic_residual_w"] = expanded_crw
        if "critic_residual_b" in arrays:
            out["critic_residual_b"] = _pad_nd(arrays["critic_residual_b"], (new_critic,))
        if "value_w" in arrays:
            # Downstream projection: new entries [old_critic:] stay exact 0.0
            out["value_w"] = _pad_nd(arrays["value_w"], (new_critic,))
    else:
        if "value_w" in arrays:
            out["value_w"] = _pad_nd(arrays["value_w"], (arrays["value_w"].shape[0] * ws,))

    # 8) Optional 8-dim auxiliary intermediate-value prediction heads (zero-initialized)
    if add_aux_heads:
        out["aux_w"] = np.zeros((new_hidden, AUX_DIM), dtype=np.float64)
        out["aux_b"] = np.zeros((AUX_DIM,), dtype=np.float64)
        if has_indep_critic:
            out["critic_aux_w"] = np.zeros((new_critic, AUX_DIM), dtype=np.float64)
            out["critic_aux_b"] = np.zeros((AUX_DIM,), dtype=np.float64)

    # Update metadata fields
    new_meta["card_dim"] = NEW_CARD_DIM
    new_meta["feature_dim"] = NEW_FEATURE_DIM
    new_meta["visible_global_dim"] = NEW_GLOBAL_DIM
    new_meta["feature_expansion_version"] = EXPANSION_VERSION
    new_meta["width_scale"] = ws
    for dim_key in (
        "hidden_size",
        "token_dim",
        "candidate_hidden_dim",
        "residual_rank",
        "visible_hidden_dim",
        "context_hidden_dim",
        "critic_hidden_dim",
    ):
        if dim_key in new_meta and isinstance(new_meta[dim_key], int):
            new_meta[dim_key] = new_meta[dim_key] * ws
    if ws == 2 and isinstance(new_meta.get("architecture"), str):
        if "4096" in new_meta["architecture"]:
            new_meta["architecture"] = new_meta["architecture"].replace("4096", "8192") + "_v2"
        else:
            new_meta["architecture"] = new_meta["architecture"] + "_2x_v2"
    if add_aux_heads:
        new_meta["aux_head_dim"] = AUX_DIM
        new_meta["aux_head_names"] = list(AUX_NAMES)
    return out, new_meta


def _forward_full_graph(
    arr: dict[str, np.ndarray],
    *,
    cards: np.ndarray,
    peer_w: np.ndarray,
    pool_w: np.ndarray,
    features: np.ndarray,
    occupancy: np.ndarray,
    g: np.ndarray,
    items: np.ndarray,
    side: np.ndarray,
    phase: int = 1,
) -> tuple[np.ndarray, float | None]:
    """Run full actor + independent critic forward pass for exact equivalence testing."""
    token_dim = arr["token_w"].shape[1]
    enc = np.tanh(cards @ arr["token_w"] + arr["token_b"])
    if "self_w" in arr and "peer_w" in arr:
        peers = peer_w @ enc
        inter = np.tanh(enc @ arr["self_w"] + peers @ arr["peer_w"] + arr["interaction_b"])
        pooled = pool_w @ (enc + inter)
    else:
        pooled = pool_w @ enc

    trunk_in = np.concatenate(
        [features, pooled.reshape(len(features), POOL_COUNT * token_dim), occupancy],
        axis=1,
    )
    proj = trunk_in @ arr["trunk_w"]
    if "candidate_up" in arr:
        hidden = np.tanh(proj @ arr["candidate_up"] + arr["trunk_b"])
    else:
        hidden = np.tanh(proj + arr["trunk_b"])

    for idx in range(1, 16):
        w_key = f"residual_{idx}_w"
        if w_key not in arr:
            break
        r_key = f"residual_{idx}_right"
        b_key = f"residual_{idx}_b"
        if r_key in arr:
            branch = np.tanh((hidden @ arr[w_key]) @ arr[r_key] + arr[b_key])
        else:
            branch = np.tanh(hidden @ arr[w_key] + arr[b_key])
        hidden = hidden + branch

    if "obs_global_w" in arr and "obs_query" in arr and "obs_up" in arr:
        e = np.tanh(items @ arr["obs_item_w"])
        ctx = g @ arr["obs_global_w"] + e.sum(axis=0, keepdims=True) / np.sqrt(max(1, len(items)))
        b = np.tanh(hidden @ arr["obs_query"] + np.repeat(ctx, len(hidden), axis=0))
        hidden = hidden + b @ arr["obs_up"]

    if "ctx_down" in arr and "ctx_up" in arr:
        br = 0
        c1 = np.tanh(hidden @ arr["ctx_down"][br] + side @ arr["ctx_side"][br] + arr["ctx_b1"][br])
        peer_mean = np.repeat(c1.mean(axis=0, keepdims=True), len(c1), axis=0)
        c2 = np.tanh(c1 @ arr["ctx_self"][br] + peer_mean @ arr["ctx_peer"][br] + arr["ctx_b2"][br])
        hidden = hidden + c2 @ arr["ctx_up"][br]

    logits = hidden @ arr["heads"][phase] if "heads" in arr else hidden

    val = None
    if "critic_global_w" in arr and "value_w" in arr:
        ch = (
            g @ arr["critic_global_w"]
            + np.tanh(items @ arr["critic_item_w"]).mean(axis=0, keepdims=True)
            + np.tanh(cards[0] @ arr["critic_card_w"]).mean(axis=0, keepdims=True)
            + arr["critic_phase_b"][phase : phase + 1]
        )
        ch = np.tanh(ch)
        ch = ch + np.tanh(ch @ arr["critic_residual_w"] + arr["critic_residual_b"])
        val = float((ch @ arr["value_w"])[0] + arr["value_bias"][0])
    elif "value_w" in arr:
        val = float(hidden.mean(axis=0) @ arr["value_w"] + arr["value_bias"][0])

    return logits, val


def verify_zero_init_equivalence(
    old_arrays: dict[str, np.ndarray],
    new_arrays: dict[str, np.ndarray],
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Verify exact mathematical equivalence on random V1 inputs + arbitrary non-zero V2 tail inputs."""
    rng = np.random.default_rng(seed)
    n_opts, n_cards = 6, 6
    old_token = old_arrays["token_w"].shape[1]
    expected_old_in = OLD_FEATURE_DIM + POOL_COUNT * old_token + POOL_COUNT
    is_full_arch = "trunk_w" in old_arrays and old_arrays["trunk_w"].shape[0] == expected_old_in and "heads" in old_arrays

    if is_full_arch:
        cards_old = rng.normal(size=(n_opts, n_cards, OLD_CARD_DIM)).astype(np.float64)
        cards_new = np.concatenate(
            [cards_old, rng.normal(scale=3.0, size=(n_opts, n_cards, NEW_CARD_DIM - OLD_CARD_DIM))],
            axis=-1,
        )
        peer_w = rng.uniform(0.0, 0.2, size=(n_opts, n_cards, n_cards)).astype(np.float64)
        pool_w = rng.uniform(0.0, 0.5, size=(n_opts, POOL_COUNT, n_cards)).astype(np.float64)
        feat_old = rng.normal(size=(n_opts, OLD_FEATURE_DIM)).astype(np.float64)
        feat_new = np.concatenate(
            [feat_old, rng.normal(scale=3.0, size=(n_opts, NEW_FEATURE_DIM - OLD_FEATURE_DIM))],
            axis=-1,
        )
        occ = rng.uniform(0.0, 1.0, size=(n_opts, POOL_COUNT)).astype(np.float64)
        g_old = rng.normal(size=(1, OLD_GLOBAL_DIM)).astype(np.float64)
        g_new = np.concatenate(
            [g_old, rng.normal(scale=3.0, size=(1, NEW_GLOBAL_DIM - OLD_GLOBAL_DIM))],
            axis=-1,
        )
        item_dim = old_arrays["obs_item_w"].shape[0] if "obs_item_w" in old_arrays else 24
        items = rng.normal(size=(4, item_dim)).astype(np.float64)
        side_dim = old_arrays["ctx_side"].shape[1] if "ctx_side" in old_arrays else 32
        side = rng.normal(size=(n_opts, side_dim)).astype(np.float64)

        logits_old, val_old = _forward_full_graph(
            old_arrays, cards=cards_old, peer_w=peer_w, pool_w=pool_w,
            features=feat_old, occupancy=occ, g=g_old, items=items, side=side, phase=1,
        )
        logits_new, val_new = _forward_full_graph(
            new_arrays, cards=cards_new, peer_w=peer_w, pool_w=pool_w,
            features=feat_new, occupancy=occ, g=g_new, items=items, side=side, phase=1,
        )
        max_logits_diff = float(np.max(np.abs(logits_old - logits_new)))
        max_value_diff = float(abs(val_old - val_new)) if (val_old is not None and val_new is not None) else 0.0
        if max(max_logits_diff, max_value_diff) >= 1e-12:
            raise AssertionError(
                f"Full-graph equivalence failed: logits={max_logits_diff}, value={max_value_diff}"
            )
        return {
            "mode": "full_graph",
            "max_logits_diff": max_logits_diff,
            "max_value_diff": max_value_diff,
            "verified": True,
        }

    # Layer-wise fallback for minimal synthetic test fixtures
    cards_old = rng.normal(size=(n_opts, n_cards, OLD_CARD_DIM)).astype(np.float64)
    cards_new = np.concatenate(
        [cards_old, rng.normal(scale=3.0, size=(n_opts, n_cards, NEW_CARD_DIM - OLD_CARD_DIM))],
        axis=-1,
    )
    enc_old = np.tanh(cards_old @ old_arrays["token_w"] + old_arrays["token_b"])
    enc_new = np.tanh(cards_new @ new_arrays["token_w"] + new_arrays["token_b"])[..., :old_token]
    max_token_diff = float(np.max(np.abs(enc_old - enc_new)))

    pool_cols = old_arrays["trunk_w"].shape[0] - OLD_FEATURE_DIM
    feat_old = rng.normal(size=(n_opts, OLD_FEATURE_DIM)).astype(np.float64)
    feat_extra = rng.normal(scale=3.0, size=(n_opts, NEW_FEATURE_DIM - OLD_FEATURE_DIM)).astype(np.float64)
    pool_part = rng.normal(size=(n_opts, pool_cols)).astype(np.float64)
    trunk_in_old = np.concatenate([feat_old, pool_part], axis=-1)
    trunk_in_new = np.concatenate([feat_old, feat_extra, pool_part], axis=-1)
    old_out_c = old_arrays["trunk_w"].shape[1]
    proj_old = trunk_in_old @ old_arrays["trunk_w"]
    proj_new = (trunk_in_new @ new_arrays["trunk_w"])[:, :old_out_c]
    max_trunk_diff = float(np.max(np.abs(proj_old - proj_new)))

    max_obs_diff = 0.0
    if "obs_global_w" in old_arrays:
        old_obs = old_arrays["obs_global_w"].shape[1]
        g_old = rng.normal(size=(1, OLD_GLOBAL_DIM)).astype(np.float64)
        g_new = np.concatenate([g_old, rng.normal(scale=3.0, size=(1, NEW_GLOBAL_DIM - OLD_GLOBAL_DIM))], axis=-1)
        obs_old = g_old @ old_arrays["obs_global_w"]
        obs_new = (g_new @ new_arrays["obs_global_w"])[:, :old_obs]
        max_obs_diff = float(np.max(np.abs(obs_old - obs_new)))

    if max(max_token_diff, max_trunk_diff, max_obs_diff) >= 1e-12:
        raise AssertionError(
            f"Layer-wise equivalence failed: token={max_token_diff}, trunk={max_trunk_diff}, obs={max_obs_diff}"
        )
    return {
        "mode": "layer_wise",
        "max_token_diff": max_token_diff,
        "max_trunk_diff": max_trunk_diff,
        "max_obs_diff": max_obs_diff,
        "verified": True,
    }


def _load_meta(z) -> tuple[dict[str, Any], str]:
    if "metadata" in z.files:
        raw = z["metadata"]
        text = bytes(raw.tolist()).decode("utf-8") if raw.dtype == np.uint8 else str(raw.item())
        return json.loads(text), "metadata"
    if "meta" in z.files:
        raw = z["meta"].item()
        return (json.loads(raw) if isinstance(raw, (str, bytes)) else {}), "meta"
    return {}, "meta"


def _param_count(arrays: dict[str, np.ndarray]) -> int:
    return int(sum(v.size for k, v in arrays.items() if not k.startswith("adam_") and v.dtype.kind == "f"))


def migrate_file(
    input_path: Path,
    output_path: Path | None = None,
    *,
    dry_run: bool = False,
    width_scale: int = 1,
    add_aux_heads: bool = False,
    init_new_noise: float = 0.0,
) -> dict[str, Any]:
    with np.load(input_path, allow_pickle=False) as z:
        meta, meta_key = _load_meta(z)
        arrays = {k: z[k] for k in z.files if k not in ("meta", "metadata")}

    new_arrays, new_meta = expand_checkpoint_arrays(
        arrays,
        meta,
        width_scale=width_scale,
        add_aux_heads=add_aux_heads,
        init_new_noise=init_new_noise,
    )
    eq = verify_zero_init_equivalence(arrays, new_arrays)
    key_list = ("token_w", "trunk_w", "candidate_up", "heads", "obs_global_w", "critic_global_w", "value_w", "aux_w", "critic_aux_w")
    report = {
        "input": str(input_path),
        "width_scale": width_scale,
        "add_aux_heads": add_aux_heads,
        "init_new_noise": init_new_noise,
        "input_params": _param_count(arrays),
        "output_params": _param_count(new_arrays),
        "input_shapes": {k: list(arrays[k].shape) for k in key_list if k in arrays},
        "output_shapes": {k: list(new_arrays[k].shape) for k in key_list if k in new_arrays},
        "equivalence": eq,
        "dry_run": dry_run,
    }
    if not dry_run:
        if output_path is None:
            raise ValueError("output_path required when dry_run is False")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_dict = dict(new_arrays)
        meta_json = json.dumps(new_meta, ensure_ascii=False, sort_keys=True)
        if meta_key == "metadata":
            save_dict["metadata"] = np.frombuffer(meta_json.encode("utf-8"), dtype=np.uint8)
        else:
            save_dict["meta"] = np.array(meta_json)
        np.savez(output_path, **save_dict)
        report["output"] = str(output_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-init V1->V2 feature + 2x width + aux head checkpoint migrator")
    parser.add_argument("--input", type=Path, required=True, help="Source V1 checkpoint .npz")
    parser.add_argument("--output", type=Path, default=None, help="Destination migrated checkpoint .npz")
    parser.add_argument("--width-scale", type=int, choices=(1, 2), default=1, help="Network width multiplier (1 or 2)")
    parser.add_argument("--add-aux-heads", action="store_true", help="Attach zero-init 8-dim intermediate prediction heads")
    parser.add_argument("--init-new-noise", type=float, default=0.0, help="Asymmetric upstream noise for new 2x units (e.g. 1e-3)")
    parser.add_argument("--dry-run", action="store_true", help="Verify shapes and equivalence without writing output")
    args = parser.parse_args()
    res = migrate_file(
        args.input,
        args.output,
        dry_run=args.dry_run,
        width_scale=args.width_scale,
        add_aux_heads=args.add_aux_heads,
        init_new_noise=args.init_new_noise,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
