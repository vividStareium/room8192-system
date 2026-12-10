"""Offline residual PPO models with behavior-preserving, explicit migrations.

The base option pack, legal actions, rewards and optimizer belong to jc_ppo256/v3.
The context model appends per-option decision features to the base pack.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
import errno
import hashlib
import io
from itertools import chain, groupby, product, starmap
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import MappingProxyType
import zipfile
from zlib import crc32

import numpy as np

from . import jc_joint_v3_model as v3
from . import jc_ppo256 as ppo


ARCHITECTURE = "deep1536"
MAX_CHECKPOINT_BYTES = 80 * 1024 * 1024
HIDDEN_SIZE = 1536
DEPTH = 4
TOKEN_DIM = 128
SCHEMA = "island-jc-ppo-deep-v1"
_HEADER_LIMIT = 4096
_METADATA_LIMIT = 4096
_IO_CHUNK = 1024 * 1024
_SHAPES = {
    "token_w": (v3.CARD_DIM, TOKEN_DIM), "token_b": (TOKEN_DIM,),
    "self_w": (TOKEN_DIM, TOKEN_DIM), "peer_w": (TOKEN_DIM, TOKEN_DIM),
    "interaction_b": (TOKEN_DIM,),
    "trunk_w": (v3.FEATURE_DIM + v3.POOL_COUNT * (TOKEN_DIM + 1), HIDDEN_SIZE),
    "trunk_b": (HIDDEN_SIZE,),
    **{f"residual_{i}_{suffix}": shape for i in range(1, DEPTH)
       for suffix, shape in (("w", (HIDDEN_SIZE, HIDDEN_SIZE)), ("b", (HIDDEN_SIZE,)))},
    "heads": (len(v3.KINDS), HIDDEN_SIZE),
    "value_w": (HIDDEN_SIZE,), "value_bias": (1,),
}

# Legacy constants and all no-argument helpers continue to describe deep1536.
# Only fixed contracts are accepted, never checkpoint-supplied shapes.
CONTEXT_ARCHITECTURE = "deep4096_context"
CONTEXT256_ARCHITECTURE = "deep4096_context256"
VISIBLE_ARCHITECTURE = "deep4096_visible256"
ROOM_ARCHITECTURE = "deep256_room256_trial"
ROOM512_ARCHITECTURE = "deep512_room512_trial"
ROOM1024_ARCHITECTURE = "deep1024_room1024_trial"
ROOM4096_ARCHITECTURE = "deep4096_room4096_trial"
ROOM8192_ARCHITECTURE = "deep8192_room8192_trial"
_WIDE_TOKEN = {ROOM512_ARCHITECTURE: 128, ROOM1024_ARCHITECTURE: 256, ROOM4096_ARCHITECTURE: 1024, ROOM8192_ARCHITECTURE: 2048}
_ROOM_BY_TOKEN = {width: arch for arch, width in _WIDE_TOKEN.items()}
_AUX_DIM = 8
_AUX_NAMES = ("aux_w", "aux_b", "critic_aux_w", "critic_aux_b")
_BIMODAL_NAMES = ("fail_w", "fail_b", "v_ok_w", "v_ok_b", "v_fail_w", "v_fail_b")
ROOM_ARCHITECTURES = frozenset((ROOM_ARCHITECTURE, *_WIDE_TOKEN))
ROOM_ACTION_SCHEMA = "jc-room-action/v1"
ROOM_COMPACT_TOKEN_DIM = 32
_ROOM_COMPACT_CONTEXT_DIM = 16
_ROOM_COMPACT_OBS_DIM = 32
ROOM_SPLIT_POLICY = "shared-turn-independent-critic/v1"
ROOM_FACTORED_POLICY = "shared-turn-shop-independent-critic/v2"
ROOM_RESIDUAL_RANK = 32
ROOM_CANDIDATE_DIM = 8
ROOM_QUARTER_WIDTH = 64
ROOM_COMPACT_TOKEN_DIMS = (ROOM_COMPACT_TOKEN_DIM, ROOM_QUARTER_WIDTH)
_CRITIC_DIM = 32
VISIBLE_ARCHITECTURES = ROOM_ARCHITECTURES | {VISIBLE_ARCHITECTURE}
CONTEXT_ARCHITECTURES = VISIBLE_ARCHITECTURES | {CONTEXT_ARCHITECTURE, CONTEXT256_ARCHITECTURE}
CONTEXT_DIM = 32
_GLOBAL_DIM, _ITEM_DIM, _OBS_DIM = 104, 24, 64
_DECK_PHASE = v3.KINDS.index("deck")
_TURN_PHASE = v3.KINDS.index("turn")
_SHARED_TURN_AND_SHOP = frozenset(v3.KINDS.index(kind) for kind in ("turn", "shop_mid", "shop_final"))
_CONTEXT_BRANCH = {v3.KINDS.index(kind): branch for kind, branch in
                   (("event", 0), ("shop_mid", 1), ("shop_final", 1))}
DEEP_ARCHITECTURES = CONTEXT_ARCHITECTURES | {ARCHITECTURE, "deep4096"}
MAX_ANY_CHECKPOINT_BYTES = 640 * 1024 * 1024
_CONFIGS = MappingProxyType({ARCHITECTURE: (HIDDEN_SIZE, DEPTH, TOKEN_DIM, MAX_CHECKPOINT_BYTES),
                            "deep4096": (4096, 5, 512, MAX_ANY_CHECKPOINT_BYTES),
                            **{arch: (4096, 5, 512, MAX_ANY_CHECKPOINT_BYTES)
                               for arch in CONTEXT_ARCHITECTURES},
                            ROOM_ARCHITECTURE: (256, 5, 512, 32 * 1024 * 1024),
                            ROOM512_ARCHITECTURE: (512, 5, 128, 64 * 1024 * 1024),
                            ROOM1024_ARCHITECTURE: (1024, 5, 256, 192 * 1024 * 1024),
                            ROOM4096_ARCHITECTURE: (4096, 5, 1024, 1200 * 1024 * 1024),
                            ROOM8192_ARCHITECTURE: (8192, 5, 2048, 5200 * 1024 * 1024)})
_SHAPES_4096 = {
    "token_w": (v3.CARD_DIM, 512), "token_b": (512,),
    "self_w": (512, 512), "peer_w": (512, 512), "interaction_b": (512,),
    "trunk_w": (v3.FEATURE_DIM + v3.POOL_COUNT * 513, 4096), "trunk_b": (4096,),
    **{f"residual_{i}_{suffix}": shape for i in range(1, 5)
       for suffix, shape in (("w", (4096, 4096)), ("b", (4096,)))},
    "heads": (len(v3.KINDS), 4096), "value_w": (4096,), "value_bias": (1,),
}
_CONTEXT_SHAPES = {"ctx_down": (4096, CONTEXT_DIM), "ctx_side": (CONTEXT_DIM, CONTEXT_DIM),
                   "ctx_peer": (CONTEXT_DIM, CONTEXT_DIM), "ctx_up": (2, CONTEXT_DIM, 4096)}
_SHAPES_CONTEXT = _SHAPES_4096 | _CONTEXT_SHAPES
_CONTEXT256_SHAPES = {
    "ctx_down": (2, 4096, 256), "ctx_side": (2, CONTEXT_DIM, 256), "ctx_b1": (2, 256),
    "ctx_self": (2, 256, 256), "ctx_peer": (2, 256, 256), "ctx_b2": (2, 256),
    "ctx_up": (2, 256, 4096),
}
_SHAPES_CONTEXT256 = _SHAPES_4096 | _CONTEXT256_SHAPES
_OBS_SHAPES = {"obs_item_w": (_ITEM_DIM, _OBS_DIM), "obs_global_w": (_GLOBAL_DIM, _OBS_DIM),
               "obs_query": (4096, _OBS_DIM), "obs_up": (_OBS_DIM, 4096)}
_SHAPES_VISIBLE = _SHAPES_CONTEXT256 | _OBS_SHAPES
_ROOM_LEGACY_SHAPES = {
    name: tuple(256 if axis == 4096 else axis for axis in shape)
    for name, shape in _SHAPES_VISIBLE.items()
}


def _context_branch_map(params):
    if params is not None and "ctx_up" in params and params["ctx_up"].shape[0] == 3:
        return {**_CONTEXT_BRANCH, _TURN_PHASE: 2}
    return _CONTEXT_BRANCH


def _room_context_shapes(width, branches=2):
    return {name: tuple(branches if i == 0 else width if i in axes else axis
                        for i, axis in enumerate(_ROOM_LEGACY_SHAPES[name]))
            for name, axes in (("ctx_down", (2,)), ("ctx_side", (2,)), ("ctx_b1", (1,)),
                               ("ctx_self", (1, 2)), ("ctx_peer", (1, 2)), ("ctx_b2", (1,)),
                               ("ctx_up", (1,)))}


def _room_critic_width(token):
    return token if token in (64, 128, 256, 1024, 2048) else _CRITIC_DIM


def _config(architecture, token_dim=None):
    if not isinstance(architecture, str) or architecture not in DEEP_ARCHITECTURES:
        raise ValueError("unsupported deep architecture")
    hidden, depth, token, limit = _CONFIGS[architecture]
    if token_dim is None or token_dim == token:
        return hidden, depth, token, limit
    if architecture == ROOM_ARCHITECTURE and token_dim in ROOM_COMPACT_TOKEN_DIMS:
        return hidden, depth, int(token_dim), limit
    raise ValueError("unsupported deep token width")


def _visible_width(architecture, token, visible_dim):
    if architecture in _WIDE_TOKEN:
        if visible_dim in (None, token):
            return token
        raise ValueError("Observation width must match the wide policy token width")
    if architecture == ROOM_ARCHITECTURE and token == ROOM_COMPACT_TOKEN_DIM:
        if visible_dim is None:
            return _ROOM_COMPACT_OBS_DIM
        if visible_dim in (4, _ROOM_COMPACT_OBS_DIM, ROOM_QUARTER_WIDTH):
            return int(visible_dim)
    elif visible_dim is None or (architecture in VISIBLE_ARCHITECTURES and visible_dim == _OBS_DIM):
        return _OBS_DIM
    raise ValueError("unsupported deep visible-state width")


def _aux_shapes(hidden, critic):
    return dict(aux_w=(hidden, _AUX_DIM), aux_b=(_AUX_DIM,),
                critic_aux_w=(critic, _AUX_DIM), critic_aux_b=(_AUX_DIM,))


def _bimodal_shapes(critic_dim):
    return {name: (critic_dim if name.endswith("_w") else 1,) for name in _BIMODAL_NAMES}


_ITEM_GATE_SHAPES = dict(obs_item_gate_w=(_ITEM_DIM, 1), critic_item_gate_w=(_ITEM_DIM, 1))


def _critic_feature_shapes(critic_dim):
    shape = (v3.FEATURE_DIM, critic_dim)
    return dict(critic_feature_mean_w=shape, critic_feature_max_w=shape)


def _shapes(architecture=ARCHITECTURE, token_dim=None, visible_dim=None, split_policy=False,
            residual_rank=None, candidate_dim=None, critic_depth=1, has_aux=None,
            has_bimodal_critic: bool = False, turn_context: bool = False, item_gate: bool = False,
            critic_card_max: bool = False, critic_features: bool = False):
    hidden, depth, token, _ = _config(architecture, token_dim)
    if type(turn_context) is not bool or (turn_context and (architecture not in ROOM_ARCHITECTURES
                                                            or not split_policy)):
        raise ValueError("turn context requires a split-policy Room architecture")
    if type(item_gate) is not bool or (item_gate and (architecture not in ROOM_ARCHITECTURES
                                                      or not split_policy)):
        raise ValueError("item gate requires a split-policy Room architecture")
    if type(critic_card_max) is not bool or (
            critic_card_max and (architecture not in ROOM_ARCHITECTURES or not split_policy)):
        raise ValueError("critic card max requires a split-policy Room architecture")
    if type(critic_features) is not bool or (
            critic_features and (architecture not in ROOM_ARCHITECTURES or not split_policy)):
        raise ValueError("critic features requires a split-policy Room architecture")
    ctx_branches = 3 if turn_context else 2
    has_aux = architecture == ROOM8192_ARCHITECTURE if has_aux is None else has_aux
    if has_aux and architecture not in ROOM_ARCHITECTURES:
        raise ValueError("auxiliary heads require a Room policy")
    if has_bimodal_critic and architecture not in ROOM_ARCHITECTURES:
        raise ValueError("bimodal critic heads require a Room policy")
    visible = _visible_width(architecture, token, visible_dim)
    if architecture in _WIDE_TOKEN:
        if (split_policy, residual_rank, candidate_dim, critic_depth) != (True, token, token, 2):
            raise ValueError("Wide Room policy requires matching projection widths and two critic layers")
        shapes = dict(token_w=(v3.CARD_DIM, token), token_b=(token,),
                      self_w=(token, token), peer_w=(token, token), interaction_b=(token,),
                      trunk_w=(v3.FEATURE_DIM + v3.POOL_COUNT * (token + 1), candidate_dim),
                      candidate_up=(candidate_dim, hidden), trunk_b=(hidden,),
                      heads=(len(v3.KINDS), hidden), value_w=(token,), value_bias=(1,),
                      obs_item_w=(_ITEM_DIM, visible), obs_global_w=(_GLOBAL_DIM, visible),
                      obs_query=(hidden, visible), obs_up=(visible, hidden),
                      critic_global_w=(_GLOBAL_DIM, token), critic_item_w=(_ITEM_DIM, token),
                      critic_card_w=(v3.CARD_DIM, token), critic_phase_b=(len(v3.KINDS), token),
                      critic_residual_w=(token, token), critic_residual_b=(token,),
                      ctx_down=(ctx_branches, hidden, token), ctx_side=(ctx_branches, CONTEXT_DIM, token),
                      ctx_self=(ctx_branches, token, token), ctx_peer=(ctx_branches, token, token),
                      ctx_b1=(ctx_branches, token), ctx_b2=(ctx_branches, token), ctx_up=(ctx_branches, token, hidden))
        for index in range(1, depth):
            shapes[f"residual_{index}_w"] = (hidden, residual_rank)
            shapes[f"residual_{index}_right"] = (residual_rank, hidden)
            shapes[f"residual_{index}_b"] = (hidden,)
        if has_aux:
            shapes.update(_aux_shapes(hidden, token))
        if has_bimodal_critic:
            shapes.update(_bimodal_shapes(token))
        if item_gate:
            shapes.update(_ITEM_GATE_SHAPES)
        if critic_card_max:
            shapes["critic_card_max_w"] = shapes["critic_card_w"]
        if critic_features:
            shapes.update(_critic_feature_shapes(shapes["critic_global_w"][1]))
        return shapes
    if split_policy and (architecture != ROOM_ARCHITECTURE or token not in ROOM_COMPACT_TOKEN_DIMS):
        raise ValueError("shared turn and independent critic require compact Room256")
    quarter_width = residual_rank == candidate_dim == ROOM_QUARTER_WIDTH
    if critic_depth != 1 and (critic_depth != 2 or not split_policy or token != ROOM_QUARTER_WIDTH
                              or not quarter_width):
        raise ValueError("unsupported Room256 critic depth")
    if residual_rank is not None and (not split_policy or (residual_rank != ROOM_RESIDUAL_RANK and not quarter_width)):
        raise ValueError("unsupported Room256 residual rank")
    if candidate_dim is not None and not quarter_width and (residual_rank, candidate_dim) != (
            ROOM_RESIDUAL_RANK, ROOM_CANDIDATE_DIM):
        raise ValueError("unsupported Room256 candidate width")
    if architecture == ROOM_ARCHITECTURE:
        if token in ROOM_COMPACT_TOKEN_DIMS:
            if token == ROOM_QUARTER_WIDTH and not quarter_width:
                raise ValueError("64-wide cards require the quarter-width Room256 policy")
            if (visible == ROOM_QUARTER_WIDTH) != quarter_width:
                raise ValueError("Room256 quarter-width projections must use the same bottleneck width")
            context_dim = ROOM_QUARTER_WIDTH if quarter_width else _ROOM_COMPACT_CONTEXT_DIM
            shapes = _ROOM_LEGACY_SHAPES | _room_context_shapes(context_dim, ctx_branches) | {
                "token_w": (v3.CARD_DIM, token), "token_b": (token,),
                "self_w": (token, token), "peer_w": (token, token), "interaction_b": (token,),
                "trunk_w": (v3.FEATURE_DIM + v3.POOL_COUNT * (token + 1), hidden),
                "obs_item_w": (_ITEM_DIM, visible), "obs_global_w": (_GLOBAL_DIM, visible),
                "obs_query": (hidden, visible), "obs_up": (visible, hidden),
            }
            if split_policy:
                critic = _room_critic_width(token)
                shapes.update(critic_global_w=(_GLOBAL_DIM, critic), critic_item_w=(_ITEM_DIM, critic),
                              critic_card_w=(v3.CARD_DIM, critic), critic_phase_b=(len(v3.KINDS), critic),
                              value_w=(critic,))
                if critic_depth == 2:
                    shapes.update(critic_residual_w=(critic, critic), critic_residual_b=(critic,))
            if residual_rank is not None:
                for index in range(1, depth):
                    shapes[f"residual_{index}_w"] = (hidden, residual_rank)
                    shapes[f"residual_{index}_right"] = (residual_rank, hidden)
            if candidate_dim is not None:
                shapes["trunk_w"] = (shapes["trunk_w"][0], candidate_dim)
                shapes["candidate_up"] = (candidate_dim, hidden)
            if has_aux:
                shapes.update(_aux_shapes(hidden, shapes["value_w"][0]))
            if has_bimodal_critic:
                shapes.update(_bimodal_shapes(shapes["value_w"][0]))
            if item_gate:
                shapes.update(_ITEM_GATE_SHAPES)
            if critic_card_max:
                shapes["critic_card_max_w"] = shapes["critic_card_w"]
            if critic_features:
                shapes.update(_critic_feature_shapes(shapes["critic_global_w"][1]))
            return shapes
        shapes = _ROOM_LEGACY_SHAPES
        if has_aux:
            shapes = shapes | _aux_shapes(hidden, hidden)
        if has_bimodal_critic:
            shapes = shapes | _bimodal_shapes(hidden)
        return shapes
    if architecture in VISIBLE_ARCHITECTURES:
        return _SHAPES_VISIBLE
    if architecture == CONTEXT_ARCHITECTURE:
        return _SHAPES_CONTEXT
    if architecture == CONTEXT256_ARCHITECTURE:
        return _SHAPES_CONTEXT256
    return _SHAPES if architecture == ARCHITECTURE else _SHAPES_4096


def _max_checkpoint_bytes(architecture, *, turn_context=False, shapes=None):
    limit = _config(architecture)[3]
    if not turn_context:
        return limit
    if architecture not in ROOM_ARCHITECTURES:
        raise ValueError("turn context requires a Room architecture")
    if shapes is None:
        width = _WIDE_TOKEN.get(architecture, ROOM_QUARTER_WIDTH)
        shapes = _shapes(architecture, width, width, True, width, width, 2, turn_context=True)
    extra_params = sum(math.prod(shapes[name][1:]) for name in _CONTEXT256_SHAPES)
    alignment = 16 * 1024**2
    extra_bytes = 16 * extra_params  # FP64 weights and two FP32 moments.
    return ((limit + extra_bytes + alignment - 1) // alignment + 4) * alignment


def _metadata(architecture=ARCHITECTURE, token_dim=None, visible_dim=None, split_policy=False,
              residual_rank=None, candidate_dim=None, critic_depth=1, has_bimodal_critic=False,
              turn_context=False, item_gate=False, critic_card_max=False, critic_features=False):
    hidden, depth, token, _ = _config(architecture, token_dim)
    compact = architecture == ROOM_ARCHITECTURE and token in ROOM_COMPACT_TOKEN_DIMS
    context_dim = (ROOM_QUARTER_WIDTH if residual_rank == ROOM_QUARTER_WIDTH else _ROOM_COMPACT_CONTEXT_DIM
                   ) if compact else 256
    if architecture in _WIDE_TOKEN:
        context_dim = token
    return {
        "schema": SCHEMA, "architecture": architecture,
        **({"decision_feature_dim": CONTEXT_DIM} if architecture in CONTEXT_ARCHITECTURES else {}),
        **({"context_hidden_dim": context_dim, "context_depth": 2}
           if architecture in VISIBLE_ARCHITECTURES or architecture == CONTEXT256_ARCHITECTURE else {}),
        **({"visible_state_schema": "jc-visible-state/v1", "visible_state_version": "v1", "visible_global_dim": _GLOBAL_DIM,
            "visible_item_dim": _ITEM_DIM, "visible_hidden_dim": _visible_width(architecture, token, visible_dim)}
           if architecture in VISIBLE_ARCHITECTURES else {}),
        **({"room_action_schema": ROOM_ACTION_SCHEMA} if architecture in ROOM_ARCHITECTURES else {}),
        **({"room_policy_layout": ROOM_FACTORED_POLICY if residual_rank is not None else ROOM_SPLIT_POLICY,
            "critic_hidden_dim": _room_critic_width(token)} if split_policy else {}),
        **({"critic_depth": critic_depth} if critic_depth == 2 else {}),
        **({"has_bimodal_critic": True} if has_bimodal_critic else {}),
        **({"turn_context": True} if turn_context else {}),
        **({"item_gate": True} if item_gate else {}),
        **({"critic_card_max": True} if critic_card_max else {}),
        **({"critic_features": True} if critic_features else {}),
        **({"residual_rank": residual_rank} if residual_rank is not None else {}),
        **({"candidate_hidden_dim": candidate_dim} if candidate_dim is not None else {}),
        "hidden_size": hidden, "depth": depth, "token_dim": token,
        "feature_schema": v3.FEATURE_SCHEMA, "feature_dim": v3.FEATURE_DIM,
        "card_dim": v3.CARD_DIM, "max_cards": v3.MAX_CARDS,
        "pool_count": v3.POOL_COUNT, "kinds": list(v3.KINDS), "dtype": "float64",
        "card_fields": {**v3.DEFAULT_CARD_FIELDS, "station": list(v3.DEFAULT_CARD_FIELDS["station"])},
    }


def _metadata_bytes(architecture=ARCHITECTURE, token_dim=None, visible_dim=None, split_policy=False,
                    residual_rank=None, candidate_dim=None, critic_depth=1, has_bimodal_critic=False,
                    turn_context=False, item_gate=False, critic_card_max=False, critic_features=False):
    return json.dumps(_metadata(architecture, token_dim, visible_dim, split_policy, residual_rank,
                                candidate_dim, critic_depth, has_bimodal_critic, turn_context,
                                item_gate, critic_card_max, critic_features),
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def _visible_row(row, width):
    if (not isinstance(row, (list, tuple)) or len(row) != width
            or not all(isinstance(v, (float, int, np.integer, np.floating))
                       and not isinstance(v, (bool, np.bool_)) for v in row)):
        raise ValueError(f"visible_state requires a numeric row of width {width}")
    return row


_VISIBLE_ITEM_STRUCT = struct.Struct(f"={_ITEM_DIM}d")


def _pack_generated_items(rows):
    # Fast conversion applies to the built-in float rows produced by the room.
    # Give NumPy its original input for all other cases, including ragged rows
    # and objects whose conversion can raise or have side effects.
    if (type(rows) in (list, tuple)
            and set(map(type, rows)) <= {list, tuple} and set(map(len, rows)) == {_ITEM_DIM}):
        types = groupby(map(type, chain.from_iterable(rows)))
        if next(types)[0] is float and next(types, None) is None:
            items = np.empty((len(rows), _ITEM_DIM), dtype=np.float64)
            memoryview(items).cast("B")[:] = b"".join(starmap(_VISIBLE_ITEM_STRUCT.pack, rows))
            return items
    return np.asarray(rows, dtype=np.float64)


def _pack_visible(options, phase, *, room256_item_table=None, keep_indices=False, generated=False):
    markers = [o["visible_state"] for o in options if "visible_state" in o]
    if phase == _DECK_PHASE:
        if markers:
            raise ValueError("deck options cannot carry visible_state")
        return np.zeros((1, _GLOBAL_DIM)), np.empty((0, _ITEM_DIM)), np.zeros((1, 1), dtype=np.int64)
    if len(markers) != 1 or not isinstance(markers[0], dict) or markers[0].keys() != {"global", "items"}:
        raise ValueError("expected exactly one visible_state with global and items per decision")
    state = markers[0]
    if not isinstance(state["items"], (tuple, list)):
        raise ValueError("visible_state items must be a sequence of rows")
    n = len(state["items"])
    try:
        if generated:
            global_row = np.asarray([state["global"]], dtype=np.float64)
            if not n:
                items = np.empty((0, _ITEM_DIM))
            else:
                items = _pack_generated_items(state["items"])
            if global_row.shape != (1, _GLOBAL_DIM) or items.shape != (n, _ITEM_DIM):
                raise ValueError("invalid generated visible_state shape")
        elif room256_item_table is None:
            global_row = np.array([_visible_row(state["global"], _GLOBAL_DIM)], dtype=np.float64)
            items = np.array([_visible_row(row, _ITEM_DIM) for row in state["items"]],
                             dtype=np.float64).reshape(n, _ITEM_DIM)
        else:
            global_row = np.array([_visible_row(state["global"], _GLOBAL_DIM)], dtype=np.float64)
            indices = state["items"]
            if any(type(index) is not int or not 0 <= index < len(room256_item_table) for index in indices):
                raise ValueError("invalid Room256 visible_state item index")
            items = np.asarray(indices, dtype=np.intp)
            if not keep_indices:
                items = room256_item_table[items]
    except OverflowError as exc:
        raise ValueError("visible_state values must fit float64") from exc
    if not np.isfinite(global_row).all() or (room256_item_table is None and not np.isfinite(items).all()):
        raise ValueError("nonfinite visible_state")
    return global_row, items, np.array([[n]], dtype=np.int64)


class RoomInputEncoder:
    """The GPU rollout client needs only input features and the frozen architecture."""
    def __init__(self, architecture):
        if architecture not in ROOM_ARCHITECTURES:
            raise ValueError("Unsupported room input encoder")
        self.architecture = architecture
        self.card_fields = v3.DEFAULT_CARD_FIELDS

    @staticmethod
    def _pack_room256_item_table(rows):
        try:
            table = np.array([_visible_row(row, _ITEM_DIM) for row in rows],
                             dtype=np.float64).reshape(len(rows), _ITEM_DIM)
        except OverflowError as exc:
            raise ValueError("visible_state values must fit float64") from exc
        if not np.isfinite(table).all():
            raise ValueError("nonfinite visible_state")
        return table

    def pack_options(self, options, kind, *, room256_item_table=None):
        return self._pack_options(options, kind, room256_item_table=room256_item_table)

    def _pack_room(self, options, kind, *, room256_item_table=None, generated=False):
        return self._pack_options(options, kind, room256_item_table=room256_item_table,
                                  compact=True, generated=generated)

    def _pack_options(self, options, kind, *, room256_item_table=None, compact=False, generated=False):
        phase = v3._phase(kind)
        pack = v3._pack(self, options, compact_cards=compact, generated=generated)
        if compact:
            pack, card_indices = pack
        if self.architecture not in CONTEXT_ARCHITECTURES:
            return pack
        side = np.zeros((len(options), CONTEXT_DIM))
        if phase in _CONTEXT_BRANCH:
            for i, option in enumerate(options):
                vector = option.get("decision_features")
                if isinstance(vector, np.ndarray):
                    valid = vector.dtype == np.float64 and vector.shape == (CONTEXT_DIM,)
                else:
                    valid = (isinstance(vector, (list, tuple)) and len(vector) == CONTEXT_DIM
                             and all(isinstance(x, (int, float, np.integer, np.floating))
                                     and not isinstance(x, (bool, np.bool_)) for x in vector))
                if not valid:
                    raise ValueError("decision_features must be a numeric vector of length 32 (float64)")
                try:
                    side[i] = vector
                except OverflowError as exc:
                    raise ValueError("decision_features must fit float64") from exc
        if not np.isfinite(side).all():
            raise ValueError("decision_features must be finite")
        pack = (*pack, side)
        if self.architecture in VISIBLE_ARCHITECTURES:
            pack = (*pack, *_pack_visible(options, phase, room256_item_table=room256_item_table,
                                          keep_indices=compact, generated=generated))
        return (pack, card_indices) if compact else pack

@dataclass(frozen=True)
class DeepModel(RoomInputEncoder):
    hidden_size: int
    depth: int
    token_dim: int
    feature_schema: str
    card_fields: MappingProxyType
    params: MappingProxyType
    architecture: str = ARCHITECTURE
    turn_context: bool = False
    item_gate: bool = False
    critic_card_max: bool = False
    critic_features: bool = False

    @property
    def visible_dim(self):
        return self.params["obs_up"].shape[0] if self.architecture in VISIBLE_ARCHITECTURES else None

    @property
    def split_policy(self):
        return "critic_global_w" in self.params

    @property
    def has_aux(self):
        return "aux_w" in self.params

    @property
    def has_bimodal_critic(self) -> bool:
        return "fail_w" in self.params

    @property
    def critic_depth(self):
        return 2 if "critic_residual_w" in self.params else 1

    @property
    def residual_rank(self):
        right = self.params.get("residual_1_right")
        return right.shape[0] if right is not None else None

    @property
    def candidate_dim(self):
        up = self.params.get("candidate_up")
        return up.shape[0] if up is not None else None

    def forward(self, params, phase, pack, *, decision_sizes=None):
        """Omit sizes for one decision. For batches pass the tuple of legal-option counts."""
        return _forward(params, phase, pack, architecture=self.architecture, decision_sizes=decision_sizes)

    def _forward_room(self, params, phase, pack, *, decision_sizes=None, card_indices=None,
                      item_context=None):
        return _forward(params, phase, pack, architecture=self.architecture, decision_sizes=decision_sizes,
                        card_indices=card_indices, item_context=item_context, prepared=True)

    def backward(self, params, phase, cache, score_grad, grad, *, hidden_grad=None):
        _backward(params, phase, cache, score_grad, grad, architecture=self.architecture,
                  hidden_grad=hidden_grad)

    def _critic_features(self, cache):
        if self.split_policy:
            return cache[10][1][0]
        starts, sizes = cache[10]
        hidden = cache[-1]
        return np.stack([hidden[start:start + size].mean(axis=0) for start, size in zip(starts, sizes)])

    def bimodal_critic_components(self, params, cache) -> dict:
        if not self.has_bimodal_critic:
            raise ValueError("model has no bimodal critic heads")
        feat = self._critic_features(cache)
        fail_logit = feat @ params["fail_w"] + params["fail_b"][0]
        p_fail = np.exp(-np.logaddexp(0.0, -fail_logit))
        v_ok = feat @ params["v_ok_w"] + params["v_ok_b"][0]
        v_fail = feat @ params["v_fail_w"] + params["v_fail_b"][0]
        return dict(v_old=self.critic_values(params, cache), fail_logit=fail_logit, p_fail=p_fail,
                    v_ok=v_ok, v_fail=v_fail, v_mixture=(1.0 - p_fail) * v_ok + p_fail * v_fail)

    def critic_values(self, params, cache, *, blend_alpha: float = 0.0):
        if blend_alpha != 0.0 and self.has_bimodal_critic:
            blend_alpha = ppo._unit_interval(blend_alpha, "blend_alpha")
            parts = self.bimodal_critic_components(params, cache)
            return (1.0 - blend_alpha) * parts["v_old"] + blend_alpha * parts["v_mixture"]
        if self.split_policy:
            critic_hidden = cache[10][1][0]
            return critic_hidden @ params["value_w"] + params["value_bias"][0]
        if self.has_bimodal_critic:
            return np.array([row @ params["value_w"] + params["value_bias"][0]
                             for row in self._critic_features(cache)])
        hidden = cache[-1].mean(axis=0)
        return np.array([hidden @ params["value_w"] + params["value_bias"][0]])

    def critic_backward(self, params, phase, cache, derivative, grad, *, hidden_grad=None):
        _critic_backward(params, phase, cache[10][1], derivative, grad, hidden_grad=hidden_grad)

    def bimodal_critic_backward(self, params, phase, cache, aux, blend, grad, *, detach_trunk):
        feat = self._critic_features(cache)
        dh = None
        for index, prefix in enumerate(("fail", "v_ok", "v_fail")):
            weight, bias = prefix + "_w", prefix + "_b"
            combined = aux[index] if blend is None else aux[index] + blend[index]
            if np.any(combined):
                grad[weight] += combined @ feat
                grad[bias][0] += combined.sum()
            live = (None if detach_trunk else aux[index]) if blend is None else (
                blend[index] if detach_trunk else combined)
            if live is not None and np.any(live):
                incoming = live[:, None] * params[weight]
                dh = incoming if dh is None else dh + incoming
        if dh is not None:
            if self.split_policy:
                _critic_trunk_backward(params, phase, cache[10][1], dh, grad)
            else:
                sizes = cache[10][1]
                _policy_trunk_backward(params, cache, np.repeat(dh / sizes[:, None], sizes, axis=0),
                                       grad, architecture=self.architecture)

    def _layout(self):
        return dict(token_dim=self.token_dim, visible_dim=self.visible_dim, split_policy=self.split_policy,
                    residual_rank=self.residual_rank, candidate_dim=self.candidate_dim, critic_depth=self.critic_depth,
                    has_aux=self.has_aux, has_bimodal_critic=self.has_bimodal_critic,
                    turn_context=self.turn_context, item_gate=self.item_gate, critic_card_max=self.critic_card_max,
                    critic_features=self.critic_features)

    def with_params(self, params):
        return _model(params, architecture=self.architecture, **self._layout())


def _model(params, *, architecture=ARCHITECTURE, token_dim=None, visible_dim=None,
           split_policy=False, residual_rank=None, candidate_dim=None, critic_depth=1, has_aux=None,
           has_bimodal_critic: bool = False, turn_context: bool = False, item_gate: bool = False,
           critic_card_max: bool = False, critic_features: bool = False):
    hidden, depth, token, _ = _config(architecture, token_dim)
    shapes = _shapes(architecture, token, visible_dim, split_policy, residual_rank, candidate_dim,
                     critic_depth, has_aux, has_bimodal_critic, turn_context, item_gate, critic_card_max,
                     critic_features)
    if not isinstance(params, Mapping) or params.keys() != shapes.keys():
        raise ValueError("unexpected deep parameter keys")
    frozen = {}
    for name, shape in shapes.items():
        weight = params[name]
        if (not isinstance(weight, np.ndarray) or weight.dtype != np.dtype("float64")
                or weight.shape != shape or not np.isfinite(weight).all()):
            raise ValueError(f"invalid float64 deep parameter {name}")
        weight.setflags(write=False)
        frozen[name] = weight
    return DeepModel(hidden, depth, token, v3.FEATURE_SCHEMA,
                     v3.DEFAULT_CARD_FIELDS, MappingProxyType(frozen), architecture, turn_context, item_gate,
                     critic_card_max, critic_features)


def add_aux_heads(parent, adam_state=None):
    """Add zero-initialized 8-output heads, reusing every policy/value array.

    Return the migrated model, or (model, migrated Adam state) when supplied
    with an optimizer state. Existing clocks and moment arrays are retained.
    """
    _validate_model(parent)
    if parent.architecture not in ROOM_ARCHITECTURES:
        raise ValueError("auxiliary heads require a Room policy")
    layout = parent._layout()
    if adam_state is not None:
        _validate_adam_state(adam_state, **layout)
    if parent.has_aux:
        return parent if adam_state is None else (parent, adam_state)
    aux = {name: np.zeros(shape) for name, shape in _aux_shapes(parent.hidden_size, len(parent.params["value_w"])).items()}
    model = _model(dict(parent.params) | aux, architecture=parent.architecture, **(layout | {"has_aux": True}))
    if adam_state is None:
        return model
    moments = dict(adam_state)
    for name, array in aux.items():
        for moment in ("first", "second"):
            moments[f"adam_{moment}_{name}"] = np.zeros(array.shape, dtype="<f4")
    return model, moments


def add_bimodal_critic_heads(parent, adam_state=None):
    """Install zeroed readouts while retaining the frozen weights and Adam buffers."""
    _validate_model(parent)
    if parent.architecture not in ROOM_ARCHITECTURES:
        raise ValueError("bimodal critic heads require a Room policy")
    layout = parent._layout()
    if adam_state is not None:
        _validate_adam_state(adam_state, **layout)
    if parent.has_bimodal_critic:
        return parent if adam_state is None else (parent, adam_state)
    readouts = {name: np.zeros(shape, dtype=np.float64)
                for name, shape in _bimodal_shapes(parent.params["value_w"].size).items()}
    layout["has_bimodal_critic"] = True
    model = _model(dict(parent.params) | readouts, architecture=parent.architecture, **layout)
    if adam_state is None:
        return model
    moments = dict(adam_state)
    for name, array in readouts.items():
        for moment in ("first", "second"):
            moments[f"adam_{moment}_{name}"] = np.zeros(array.shape, dtype="<f4")
    return model, moments


def add_turn_context(parent, adam_state=None, *, seed=0):
    """Add a zero-output turn adapter and, when supplied, migrate its Adam state."""
    _validate_model(parent)
    if parent.architecture not in ROOM_ARCHITECTURES or not parent.split_policy or parent.turn_context:
        raise ValueError("turn context requires a two-branch split-policy Room model")
    layout = parent._layout()
    if adam_state is not None:
        _validate_adam_state(adam_state, **layout)
    layout["turn_context"] = True
    params = dict(parent.params)
    rng = np.random.default_rng(seed)
    for name in _CONTEXT256_SHAPES:
        weight = parent.params[name]
        expanded = _expand_weight(weight, (3, *weight.shape[1:]))
        if name in ("ctx_down", "ctx_side", "ctx_self", "ctx_peer"):
            expanded[2] = rng.standard_normal(weight.shape[1:]) / math.sqrt(weight.shape[1])
        params[name] = expanded
    model = _model(params, architecture=parent.architecture, **layout)
    if adam_state is None:
        return model
    state = dict(adam_state)
    for name in _CONTEXT256_SHAPES:
        for moment in ("first", "second"):
            key = f"adam_{moment}_{name}"
            state[key] = _expand_weight(adam_state[key], params[name].shape)
    state["adam_branch_times"] = np.array([*adam_state["adam_branch_times"], 0], dtype="<i8")
    _validate_adam_state(state, **layout)
    return model, state


def add_item_gate(model, adam_state=None):
    """Add zero-initialized visible item gates and optionally migrate Adam."""
    _validate_model(model)
    if model.item_gate:
        raise ValueError("model already has item gate")
    if model.architecture not in ROOM_ARCHITECTURES or not model.split_policy:
        raise ValueError("item gate requires a split-policy Room model")
    layout = model._layout()
    if adam_state is not None:
        _validate_adam_state(adam_state, **layout)
    gates = {name: np.zeros(shape, dtype=np.float64) for name, shape in _ITEM_GATE_SHAPES.items()}
    migrated = _model(dict(model.params) | gates, architecture=model.architecture, **(layout | {"item_gate": True}))
    if adam_state is None:
        return migrated
    state = dict(adam_state)
    for name, shape in _ITEM_GATE_SHAPES.items():
        for moment in ("first", "second"):
            state[f"adam_{moment}_{name}"] = np.zeros(shape, dtype="<f4")
    state["adam_obs_times"] = np.array([*adam_state["adam_obs_times"], 0], dtype="<i8")
    return migrated, state


def add_critic_card_max(model, adam_state=None):
    """Add a zero-initialized card-max critic residual and optionally migrate Adam."""
    _validate_model(model)
    if model.critic_card_max:
        raise ValueError("model already has critic card max")
    if model.architecture not in ROOM_ARCHITECTURES or not model.split_policy:
        raise ValueError("critic card max requires a split-policy Room model")
    layout = model._layout()
    if adam_state is not None:
        _validate_adam_state(adam_state, **layout)
    shape = model.params["critic_card_w"].shape
    params = dict(model.params, critic_card_max_w=np.zeros(shape, dtype=np.float64))
    migrated = _model(params, architecture=model.architecture, **(layout | {"critic_card_max": True}))
    if adam_state is None:
        return migrated
    state = dict(adam_state)
    for moment in ("first", "second"):
        state[f"adam_{moment}_critic_card_max_w"] = np.zeros(shape, dtype=np.float32)
    return migrated, state


def add_critic_features(model, adam_state=None):
    """Add zero-initialized candidate-feature critic projections and optionally migrate Adam."""
    _validate_model(model)
    if model.critic_features:
        raise ValueError("model already has critic features")
    if model.architecture not in ROOM_ARCHITECTURES or not model.split_policy:
        raise ValueError("critic features requires a split-policy Room model")
    layout = model._layout()
    if adam_state is not None:
        _validate_adam_state(adam_state, **layout)
    shapes = _critic_feature_shapes(model.params["critic_global_w"].shape[1])
    weights = {name: np.zeros(shape, dtype=np.float64) for name, shape in shapes.items()}
    migrated = _model(dict(model.params) | weights, architecture=model.architecture,
                      **(layout | {"critic_features": True}))
    if adam_state is None:
        return migrated
    state = dict(adam_state)
    for name, shape in shapes.items():
        for moment in ("first", "second"):
            state[f"adam_{moment}_{name}"] = np.zeros(shape, dtype=np.float32)
    return migrated, state


def _strongest_channels(count, *connections):
    """Rank by mean squared weight on each incident axis, normalized per tensor."""
    scores = 0.0
    for weight, axis in connections:
        channels = np.moveaxis(weight, axis, 0).reshape(weight.shape[axis], -1)
        energy = np.mean(np.square(channels), axis=1)
        scale = energy.mean()
        if scale:
            scores = scores + energy / scale
    if np.isscalar(scores):
        return np.arange(count)
    return np.sort(np.argsort(-scores, kind="stable")[:count])


def compact_room_model(parent):
    """Warm-start the compact Room256 layout by removing complete hidden channels."""
    _validate_model(parent)
    if parent.architecture != ROOM_ARCHITECTURE or parent.token_dim != 512:
        raise ValueError("Room256 compaction requires the original 512-channel Room256 layout")
    p = parent.params
    params = dict(p)
    start = v3.FEATURE_DIM
    pool_end = start + v3.POOL_COUNT * parent.token_dim
    pool_rows = p["trunk_w"][start:pool_end].reshape(v3.POOL_COUNT, parent.token_dim, parent.hidden_size)
    card = _strongest_channels(
        ROOM_COMPACT_TOKEN_DIM, (p["token_w"], 1), (p["self_w"], 0), (p["self_w"], 1),
        (p["peer_w"], 0), (p["peer_w"], 1), (pool_rows, 1))
    params.update(token_w=p["token_w"][:, card], token_b=p["token_b"][card],
                  self_w=p["self_w"][np.ix_(card, card)], peer_w=p["peer_w"][np.ix_(card, card)],
                  interaction_b=p["interaction_b"][card],
                  trunk_w=np.concatenate((p["trunk_w"][:start], pool_rows[:, card, :].reshape(-1, parent.hidden_size),
                                          p["trunk_w"][pool_end:]), axis=0))
    context = {name: [] for name in p if name.startswith("ctx_")}
    for branch in range(2):
        down, side, b1, own, peer, b2, up = (p[name][branch] for name in
            ("ctx_down", "ctx_side", "ctx_b1", "ctx_self", "ctx_peer", "ctx_b2", "ctx_up"))
        first = _strongest_channels(_ROOM_COMPACT_CONTEXT_DIM, (down, 1), (side, 1), (own, 0), (peer, 0))
        second = _strongest_channels(_ROOM_COMPACT_CONTEXT_DIM, (own, 1), (peer, 1), (up, 0))
        for name, weight in zip(("ctx_down", "ctx_side", "ctx_b1", "ctx_self", "ctx_peer", "ctx_b2", "ctx_up"),
                                (down[:, first], side[:, first], b1[first], own[np.ix_(first, second)],
                                 peer[np.ix_(first, second)], b2[second], up[second])):
            context[name].append(weight)
    params.update({name: np.stack(weights) for name, weights in context.items()})
    visible = _strongest_channels(_ROOM_COMPACT_OBS_DIM, (p["obs_item_w"], 1), (p["obs_global_w"], 1),
                                  (p["obs_query"], 1), (p["obs_up"], 0))
    params.update(obs_item_w=p["obs_item_w"][:, visible], obs_global_w=p["obs_global_w"][:, visible],
                  obs_query=p["obs_query"][:, visible], obs_up=p["obs_up"][visible])
    # Advanced indexing can produce Fortran-order arrays. The codec accepts C order only.
    params = {name: np.ascontiguousarray(weight) for name, weight in params.items()}
    return _model(params, architecture=ROOM_ARCHITECTURE, token_dim=ROOM_COMPACT_TOKEN_DIM, has_aux=parent.has_aux,
                  has_bimodal_critic=parent.has_bimodal_critic)


def split_room_policy(parent):
    """Warm-start the independent value encoder from the trained observation projection."""
    _validate_model(parent)
    if (parent.architecture != ROOM_ARCHITECTURE or parent.token_dim != ROOM_COMPACT_TOKEN_DIM
            or parent.visible_dim != _CRITIC_DIM or parent.split_policy):
        raise ValueError("expected compact Room256 with its original 32-wide observation branch")
    p = parent.params
    params = dict(p, critic_global_w=p["obs_global_w"].copy(), critic_item_w=p["obs_item_w"].copy(),
                  critic_card_w=p["token_w"] * 0.1, critic_phase_b=np.zeros((len(v3.KINDS), _CRITIC_DIM)),
                  value_w=p["obs_up"] @ p["value_w"])
    if parent.has_aux:
        params["critic_aux_w"] = p["obs_up"] @ p["critic_aux_w"]
    if parent.has_bimodal_critic:
        for name in ("fail_w", "v_ok_w", "v_fail_w"):
            params[name] = p["obs_up"] @ p[name]
    return _model(params, architecture=ROOM_ARCHITECTURE, token_dim=parent.token_dim,
                  visible_dim=parent.visible_dim, split_policy=True, has_aux=parent.has_aux,
                  has_bimodal_critic=parent.has_bimodal_critic)


def factor_room_policy(parent):
    """Warm-start each residual with its best rank-32 Frobenius approximation."""
    _validate_model(parent)
    if parent.architecture != ROOM_ARCHITECTURE or not parent.split_policy or parent.residual_rank is not None:
        raise ValueError("expected dense Room256 with shared turn and independent critic")
    params = dict(parent.params)
    for index in range(1, parent.depth):
        name = f"residual_{index}_w"
        left, singular, right = np.linalg.svd(params[name], full_matrices=False)
        scale = np.sqrt(singular[:ROOM_RESIDUAL_RANK])
        params[name] = np.ascontiguousarray(left[:, :ROOM_RESIDUAL_RANK] * scale)
        params[f"residual_{index}_right"] = np.ascontiguousarray(scale[:, None] * right[:ROOM_RESIDUAL_RANK])
    layout = parent._layout() | {"residual_rank": ROOM_RESIDUAL_RANK}
    return _model(params, architecture=ROOM_ARCHITECTURE, **layout)


def compact_room_candidates(parent):
    """Warm-start the candidate input projection with a rank-8 approximation."""
    _validate_model(parent)
    if (parent.architecture != ROOM_ARCHITECTURE or parent.residual_rank != ROOM_RESIDUAL_RANK
            or parent.candidate_dim is not None):
        raise ValueError("expected Room256 with its original candidate projection")
    left, singular, right = np.linalg.svd(parent.params["trunk_w"], full_matrices=False)
    width = ROOM_CANDIDATE_DIM
    scale = np.sqrt(singular[:width])
    params = dict(parent.params, trunk_w=np.ascontiguousarray(left[:, :width] * scale),
                  candidate_up=np.ascontiguousarray(scale[:, None] * right[:width]))
    layout = parent._layout() | {"candidate_dim": width}
    return _model(params, architecture=ROOM_ARCHITECTURE, **layout)


def _expand_weight(array, shape):
    if array.shape == shape:
        return array
    expanded = np.zeros(shape, dtype=array.dtype)
    expanded[tuple(slice(0, dim) for dim in array.shape)] = array
    return expanded


def widen_room_bottlenecks(parent, adam_state=None, *, seed=0):
    """Add trainable channels with zero initial contribution to the policy."""
    _validate_model(parent)
    if (parent.architecture, parent.visible_dim, parent.residual_rank, parent.candidate_dim) != (
            ROOM_ARCHITECTURE, _ROOM_COMPACT_OBS_DIM, ROOM_RESIDUAL_RANK, ROOM_CANDIDATE_DIM):
        raise ValueError("expected Room256 with the original factored bottlenecks")

    width = ROOM_QUARTER_WIDTH
    layout = parent._layout() | dict(visible_dim=width, residual_rank=width, candidate_dim=width)
    shapes = _shapes(ROOM_ARCHITECTURE, **layout)

    params = {name: _expand_weight(array, shapes[name]) for name, array in parent.params.items()}
    rng = np.random.default_rng(seed)
    incoming = ("trunk_w", "obs_item_w", "obs_global_w", "obs_query", "ctx_down", "ctx_side",
                *(f"residual_{i}_w" for i in range(1, parent.depth)))
    for name in incoming:
        new_channels = params[name][..., parent.params[name].shape[-1]:]
        new_channels[...] = rng.normal(scale=1 / math.sqrt(new_channels.shape[-2]), size=new_channels.shape)
    # New context channels interact with one another without changing either old hidden layer.
    start = _ROOM_COMPACT_CONTEXT_DIM
    for name in ("ctx_self", "ctx_peer"):
        new_channels = params[name][:, start:, start:]
        new_channels[...] = rng.normal(scale=1 / math.sqrt(width - start), size=new_channels.shape)

    model = _model(params, architecture=ROOM_ARCHITECTURE, **layout)
    if adam_state is None:
        return model, None
    _validate_adam_state(adam_state, **parent._layout())
    moments = {name: _expand_weight(adam_state[name], shape)
               for name, (shape, _) in _room_adam_layout(**layout).items()}
    return model, moments


def widen_room_cards_and_critic(parent, adam_state=None, *, seed=0):
    """Widen the two encoders while retaining the current policy and value readouts."""
    _validate_model(parent)
    width = ROOM_QUARTER_WIDTH
    if (parent.architecture != ROOM_ARCHITECTURE or parent.token_dim != ROOM_COMPACT_TOKEN_DIM
            or (parent.visible_dim, parent.residual_rank, parent.candidate_dim) != (width, width, width)):
        raise ValueError("expected quarter-width Room256 with 32-wide cards and critic")

    old_token = parent.token_dim
    layout = parent._layout() | dict(token_dim=width, visible_dim=width, residual_rank=width, candidate_dim=width)
    shapes = _shapes(ROOM_ARCHITECTURE, **layout)
    first_pool = v3.FEATURE_DIM
    new_pool_end = first_pool + v3.POOL_COUNT * width
    rows = np.arange(new_pool_end + v3.POOL_COUNT)
    pools = rows[first_pool:new_pool_end].reshape(v3.POOL_COUNT, width)
    keep = np.concatenate((rows[:first_pool], pools[:, :old_token].ravel(), rows[new_pool_end:]))

    # The extra card slots are inserted inside every pool, before the occupancy features.
    def expand(name, array, shape):
        if name == "trunk_w" or name.endswith("_trunk_w"):
            expanded = np.zeros(shape, dtype=array.dtype)
            expanded[keep] = array
            return expanded
        return _expand_weight(array, shape)

    params = {name: expand(name, array, shapes[name]) for name, array in parent.params.items()}
    rng = np.random.default_rng(seed)
    for name in ("token_w", "critic_global_w", "critic_item_w", "critic_card_w"):
        extra = params[name][:, parent.params[name].shape[1]:]
        extra[...] = rng.normal(scale=1 / math.sqrt(extra.shape[0]), size=extra.shape)
    for name in ("self_w", "peer_w"):
        extra = params[name][old_token:, old_token:]
        extra[...] = rng.normal(scale=1 / math.sqrt(width - old_token), size=extra.shape)

    model = _model(params, architecture=ROOM_ARCHITECTURE, **layout)
    if adam_state is None:
        return model, None
    _validate_adam_state(adam_state, **parent._layout())
    moments = {name: expand(name, adam_state[name], shape)
               for name, (shape, _) in _room_adam_layout(**layout).items()}
    return model, moments


def deepen_room_critic(parent, adam_state=None):
    """Add a zero-initialized residual layer after the 64-wide critic fusion."""
    _validate_model(parent)
    width = ROOM_QUARTER_WIDTH
    if (parent.architecture != ROOM_ARCHITECTURE or parent.critic_depth != 1
            or (parent.token_dim, parent.visible_dim, parent.residual_rank, parent.candidate_dim)
            != (width, width, width, width)):
        raise ValueError("expected quarter-width Room256 with one 64-wide critic layer")

    layout = parent._layout()
    params = dict(parent.params, critic_residual_w=np.zeros((width, width)), critic_residual_b=np.zeros(width))
    model = _model(params, architecture=ROOM_ARCHITECTURE, **(layout | {"critic_depth": 2}))
    if adam_state is None:
        return model, None
    _validate_adam_state(adam_state, **layout)
    moments = dict(adam_state)
    for name in ("critic_residual_w", "critic_residual_b"):
        moments[f"adam_first_{name}"] = np.zeros(params[name].shape, dtype="<f4")
        moments[f"adam_second_{name}"] = np.zeros(params[name].shape, dtype="<f4")
    return model, moments


def widen_room512(parent, adam_state=None, *, seed=0):
    """Embed the r132 network in Room512, preserving learned coordinates and clocks."""
    return _widen_room(parent, adam_state, seed, ROOM_ARCHITECTURE, ROOM512_ARCHITECTURE)


def widen_room1024(parent, adam_state=None, *, seed=0):
    return _widen_room(parent, adam_state, seed, ROOM512_ARCHITECTURE, ROOM1024_ARCHITECTURE)


def widen_room4096(parent, adam_state=None, *, seed=0):
    return _widen_room(parent, adam_state, seed, ROOM1024_ARCHITECTURE, ROOM4096_ARCHITECTURE)


def _widen_room(parent, adam_state, seed, source, destination):
    _validate_model(parent)
    width = _WIDE_TOKEN[destination]
    if (parent.architecture != source or not parent.split_policy or parent.critic_depth != 2 or
            (parent.token_dim, parent.visible_dim, parent.residual_rank, parent.candidate_dim) != (_WIDE_TOKEN.get(source, ROOM_QUARTER_WIDTH),) * 4):
        raise ValueError("Expected the preceding fully factored Room checkpoint")
    layout = parent._layout() | dict(token_dim=width, visible_dim=width, residual_rank=width, candidate_dim=width)
    shapes = _shapes(destination, **layout)
    start = v3.FEATURE_DIM
    end = start + v3.POOL_COUNT * layout["token_dim"]
    pools = np.arange(start, end).reshape(v3.POOL_COUNT, layout["token_dim"])
    trunk_rows = np.concatenate((np.arange(start), pools[:, :parent.token_dim].ravel(),
                                 np.arange(end, end + v3.POOL_COUNT)))

    def embed(name, array):
        target = np.zeros(shapes[name], dtype=array.dtype)
        if name == "trunk_w":
            target[trunk_rows, :array.shape[1]] = array
        else:
            target[tuple(slice(size) for size in array.shape)] = array
        return target

    rng = np.random.default_rng(seed)
    params = {}
    for name, array in parent.params.items():
        target = embed(name, array)
        # Initialize only affine maps INTO new units. Connections from new
        # units into ancestral units and both final readouts start at zero.
        if (target.ndim >= 2 and target.shape[-1] > array.shape[-1]
                and name not in ("heads", "critic_phase_b", "ctx_b1", "ctx_b2", "critic_card_max_w",
                                 "critic_feature_mean_w", "critic_feature_max_w")):
            extra = target[..., array.shape[-1]:]
            extra[...] = rng.normal(scale=1 / math.sqrt(target.shape[-2]), size=extra.shape)
        params[name] = target
    model = _model(params, architecture=destination, **layout)
    if adam_state is None:
        return model, None
    _validate_adam_state(adam_state, **parent._layout())
    moments = {name: array.copy() for name, array in adam_state.items()
               if not name.startswith(("adam_first_", "adam_second_"))}
    for name in params:
        for moment in ("first", "second"):
            key = f"adam_{moment}_{name}"
            moments[key] = embed(name, adam_state[key])
    _validate_adam_state(moments, **layout)
    return model, moments


def _shared_phases(params):
    if "residual_1_right" in params:
        return _SHARED_TURN_AND_SHOP
    return (_TURN_PHASE,) if "critic_global_w" in params else ()


def migrate(old_model, *, seed=0, architecture=ARCHITECTURE):
    """Migrate to a supported larger architecture while preserving initial outputs.

    Both context variants copy a deep4096 parent and zero their residual readout.
    Context256 also starts both branch biases at zero. Incoming projections get
    gradients once the readout learns. Legacy widening uses zero cross-links.
    """
    _config(architecture)
    if architecture in ROOM_ARCHITECTURES:
        raise ValueError("Trial seed must be explicitly sliced; implicit migration is disabled")
    if architecture == "__unused_legacy_room_migration__":
        if not isinstance(old_model, DeepModel) or old_model.architecture != VISIBLE_ARCHITECTURE:
            raise ValueError("deep256_room256_trial migration requires deep4096_visible256")
        _validate_model(old_model)
        # Both models already expose immutable weights. Reuse their storage
        # so migration adds no second full-size set of weights in memory.
        return replace(old_model, architecture=architecture)
    if architecture == VISIBLE_ARCHITECTURE:
        if isinstance(old_model, DeepModel) and old_model.architecture == "deep4096":
            old_model = migrate(old_model, seed=seed, architecture=CONTEXT256_ARCHITECTURE)
        if not isinstance(old_model, DeepModel) or old_model.architecture != CONTEXT256_ARCHITECTURE:
            raise ValueError("deep4096_visible256 migration requires deep4096_context256 or deep4096")
        _validate_model(old_model)
        params = {name: weight.copy() for name, weight in old_model.params.items()}
        rng = np.random.default_rng(seed)
        for name, shape in _OBS_SHAPES.items():
            params[name] = (np.zeros(shape) if name == "obs_up"
                            else rng.standard_normal(shape) / math.sqrt(shape[0]))
        return _model(params, architecture=architecture)
    if architecture in CONTEXT_ARCHITECTURES:
        if not isinstance(old_model, DeepModel) or old_model.architecture != "deep4096":
            raise ValueError(f"{architecture} migration requires deep4096")
        _validate_model(old_model)
        rng = np.random.default_rng(seed)
        params = {name: weight.copy() for name, weight in old_model.params.items()}
        extra = _CONTEXT256_SHAPES if architecture == CONTEXT256_ARCHITECTURE else _CONTEXT_SHAPES
        for name, shape in extra.items():
            params[name] = (np.zeros(shape) if name in ("ctx_up", "ctx_b1", "ctx_b2")
                            else rng.standard_normal(shape) / math.sqrt(shape[-2]))
        return _model(params, architecture=architecture)
    if architecture == "deep4096":
        return _migrate4096(old_model, seed=seed)
    if (not isinstance(old_model, v3.JointModel) or old_model.hidden_size != ppo.HIDDEN_SIZE
            or old_model.feature_schema != v3.FEATURE_SCHEMA
            or old_model.card_fields != v3.DEFAULT_CARD_FIELDS
            or old_model.params.keys() != ppo._SHAPES.keys()):
        raise ValueError("migration requires a PPO256 model with the frozen v3 feature contract")
    for name, shape in ppo._SHAPES.items():
        weight = old_model.params[name]
        if weight.dtype != np.float64 or weight.shape != shape or not np.isfinite(weight).all():
            raise ValueError(f"invalid old PPO256 parameter {name}")
    rng = np.random.default_rng(seed)
    params = {name: np.zeros(shape, dtype=np.float64) for name, shape in _SHAPES.items()}
    old = old_model.params
    token = v3.TOKEN_DIM
    hidden = old_model.hidden_size
    for name in ("token_w", "self_w", "peer_w", "trunk_w"):
        params[name][:] = rng.standard_normal(params[name].shape) / math.sqrt(params[name].shape[0])
    params["token_w"][:, :token] = old["token_w"]
    params["token_b"][:token] = old["token_b"]
    for name in ("self_w", "peer_w"):
        params[name][:, :token] = 0
        params[name][:token, :token] = old[name]
    params["interaction_b"][:token] = old["interaction_b"]
    # Flattened pools are four separate rows: padding the entire flattened
    # region at once would put pools 1..3 in the wrong token channels.
    params["trunk_w"][:, :hidden] = 0
    params["trunk_w"][:v3.FEATURE_DIM, :hidden] = old["trunk_w"][:v3.FEATURE_DIM]
    for pool in range(v3.POOL_COUNT):
        source = v3.FEATURE_DIM + pool * token
        target = v3.FEATURE_DIM + pool * TOKEN_DIM
        params["trunk_w"][target:target + token, :hidden] = old["trunk_w"][source:source + token]
    params["trunk_w"][-v3.POOL_COUNT:, :hidden] = old["trunk_w"][-v3.POOL_COUNT:]
    params["trunk_b"][:hidden] = old["trunk_b"]
    params["heads"][:, :hidden] = old["heads"]
    params["value_w"][:hidden] = old["value_w"]
    params["value_bias"][:] = old["value_bias"]
    return _model(params)


def _migrate4096(old_model, *, seed):
    if isinstance(old_model, DeepModel):
        _validate_model(old_model)
        if old_model.architecture != ARCHITECTURE:
            raise ValueError("deep4096 migration requires PPO256 or deep1536")
        old_token, old_depth = old_model.token_dim, old_model.depth
    else:
        if (not isinstance(old_model, v3.JointModel) or old_model.hidden_size != ppo.HIDDEN_SIZE
                or old_model.feature_schema != v3.FEATURE_SCHEMA
                or old_model.card_fields != v3.DEFAULT_CARD_FIELDS
                or old_model.params.keys() != ppo._SHAPES.keys()):
            raise ValueError("deep4096 migration requires PPO256 or deep1536")
        for name, shape in ppo._SHAPES.items():
            weight = old_model.params[name]
            if weight.dtype != np.float64 or weight.shape != shape or not np.isfinite(weight).all():
                raise ValueError(f"invalid old PPO256 parameter {name}")
        old_token, old_depth = v3.TOKEN_DIM, 1
    hidden, _, token, _ = _config("deep4096")
    old_hidden, old = old_model.hidden_size, old_model.params
    rng = np.random.default_rng(seed)
    params = {name: np.zeros(shape, dtype=np.float64) for name, shape in _SHAPES_4096.items()}
    for name in ("token_w", "self_w", "peer_w", "trunk_w"):
        # Fill in bounded blocks, avoiding a second full large matrix temporary.
        flat = params[name].reshape(-1)
        for start in range(0, len(flat), _IO_CHUNK // 8):
            end = min(start + _IO_CHUNK // 8, len(flat))
            flat[start:end] = rng.standard_normal(end - start) / math.sqrt(params[name].shape[0])
    params["token_w"][:, :old_token] = old["token_w"]
    params["token_b"][:old_token] = old["token_b"]
    for name in ("self_w", "peer_w"):
        params[name][:, :old_token] = 0
        params[name][:old_token, :old_token] = old[name]
    params["interaction_b"][:old_token] = old["interaction_b"]
    params["trunk_w"][:, :old_hidden] = 0
    params["trunk_w"][:v3.FEATURE_DIM, :old_hidden] = old["trunk_w"][:v3.FEATURE_DIM]
    for pool in range(v3.POOL_COUNT):
        source = v3.FEATURE_DIM + pool * old_token
        target = v3.FEATURE_DIM + pool * token
        params["trunk_w"][target:target + old_token, :old_hidden] = old["trunk_w"][source:source + old_token]
    params["trunk_w"][-v3.POOL_COUNT:, :old_hidden] = old["trunk_w"][-v3.POOL_COUNT:]
    params["trunk_b"][:old_hidden] = old["trunk_b"]
    for index in range(1, old_depth):
        params[f"residual_{index}_w"][:old_hidden, :old_hidden] = old[f"residual_{index}_w"]
        params[f"residual_{index}_b"][:old_hidden] = old[f"residual_{index}_b"]
    # Extra residual blocks are identity, with nonzero tanh derivative at zero.
    # New trunk channels are alive; their outgoing head/old-channel links learn
    # first, while zero cross-links prevent any initial change to old outputs.
    params["heads"][:, :old_hidden] = old["heads"]
    params["value_w"][:old_hidden] = old["value_w"]
    params["value_bias"][:] = old["value_bias"]
    return _model(params, architecture="deep4096")


def _decision_groups(decision_sizes, count):
    sizes = (count,) if decision_sizes is None else decision_sizes
    if (not isinstance(sizes, tuple) or not sizes
            or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer))
                   or n <= 0 for n in sizes) or sum(map(int, sizes)) != count):
        raise ValueError("decision_sizes must be a tuple of positive widths covering exactly the pack")
    return np.cumsum((0, *sizes[:-1]), dtype=np.intp), np.asarray(sizes, dtype=np.intp)


def _context_forward(params, branch, hidden, side, groups):
    starts, sizes = groups
    a = np.tanh(hidden @ params["ctx_down"] + side @ params["ctx_side"])
    mean = np.add.reduceat(a, starts, axis=0) / sizes[:, None]
    f = np.tanh(a + np.repeat(mean @ params["ctx_peer"], sizes, axis=0))
    return hidden + f @ params["ctx_up"][branch], (branch, hidden, side, starts, sizes, a, mean, f)


def _context_backward(params, cache, output_grad, grad):
    branch, hidden, side, starts, sizes, a, mean, f = cache
    grad["ctx_up"][branch] += f.T @ output_grad
    direct = (output_grad @ params["ctx_up"][branch].T) * (1 - f ** 2)
    group_grad = np.add.reduceat(direct, starts, axis=0)
    grad["ctx_peer"] += mean.T @ group_grad
    mean_grad = (group_grad @ params["ctx_peer"].T) / sizes[:, None]
    pre_grad = (direct + np.repeat(mean_grad, sizes, axis=0)) * (1 - a ** 2)
    grad["ctx_side"] += side.T @ pre_grad
    grad["ctx_down"] += hidden.T @ pre_grad
    return output_grad + pre_grad @ params["ctx_down"].T


def _context256_forward(params, branch, hidden, side, groups):
    starts, sizes = groups
    a = np.tanh(hidden @ params["ctx_down"][branch] + side @ params["ctx_side"][branch]
                + params["ctx_b1"][branch])
    mean = np.add.reduceat(a, starts, axis=0) / sizes[:, None]
    f = np.tanh(a @ params["ctx_self"][branch]
                + np.repeat(mean @ params["ctx_peer"][branch], sizes, axis=0) + params["ctx_b2"][branch])
    return hidden + f @ params["ctx_up"][branch], (branch, hidden, side, starts, sizes, a, mean, f)


def _context256_backward(params, cache, output_grad, grad):
    branch, hidden, side, starts, sizes, a, mean, f = cache
    grad["ctx_up"][branch] += f.T @ output_grad
    df = (output_grad @ params["ctx_up"][branch].T) * (1 - f ** 2)
    group_grad = np.add.reduceat(df, starts, axis=0)
    grad["ctx_self"][branch] += a.T @ df
    grad["ctx_peer"][branch] += mean.T @ group_grad
    grad["ctx_b2"][branch] += df.sum(axis=0)
    mean_grad = (group_grad @ params["ctx_peer"][branch].T) / sizes[:, None]
    da = (df @ params["ctx_self"][branch].T + np.repeat(mean_grad, sizes, axis=0)) * (1 - a ** 2)
    grad["ctx_down"][branch] += hidden.T @ da
    grad["ctx_side"][branch] += side.T @ da
    grad["ctx_b1"][branch] += da.sum(axis=0)
    return output_grad + da @ params["ctx_down"][branch].T


def _visible_inputs(arrays, group_count, phase):
    g, items, lengths = arrays
    if (not all(isinstance(a, np.ndarray) for a in arrays)
            or g.shape != (group_count, _GLOBAL_DIM) or g.dtype != np.float64
            or items.ndim != 2 or items.shape[1] != _ITEM_DIM or items.dtype != np.float64
            or lengths.shape != (group_count, 1) or lengths.dtype.kind not in "iu"
            or np.any(lengths < 0) or sum(map(int, lengths[:, 0])) != len(items)
            or not np.isfinite(g).all() or not np.isfinite(items).all()):
        raise ValueError("invalid packed visible_state globals, items or per-decision lengths")
    if phase == _DECK_PHASE and (len(items) or np.any(g)):
        raise ValueError("deck needs an empty packed visible_state")
    return g, items, lengths[:, 0].astype(np.intp, copy=False)


def _visible_context(g, items, counts, global_w, item_w, item_context, gate_w):
    context = g @ global_w
    if item_context is not None:
        return context + item_context, None, None
    encoded = np.tanh(items @ item_w)
    gate = None if gate_w is None else np.tanh(items @ gate_w)
    projected = encoded if gate is None else encoded * (1 + gate)
    scale = np.sqrt(np.maximum(1, counts))[:, None]
    # reduceat cannot represent empty groups. Their sum is zero, including at the tail.
    nonempty = counts > 0
    if np.any(nonempty):
        offsets = (np.cumsum(counts) - counts)[nonempty]
        context[nonempty] += np.add.reduceat(projected, offsets, axis=0) / scale[nonempty]
    return context, (encoded, gate), scale


def _item_backward(items, activation, upstream, grad, prefix):
    encoded, gate = activation
    if gate is not None:
        dg = (upstream * encoded).sum(axis=-1, keepdims=True) * (1 - gate ** 2)
        grad[prefix + "_item_gate_w"] += items.T @ dg
        upstream = upstream * (1 + gate)
    grad[prefix + "_item_w"] += items.T @ (upstream * (1 - encoded ** 2))


def _visible_forward(params, hidden, inputs, groups, item_context=None):
    g, items, counts = inputs
    starts, sizes = groups
    context, activation, scale = _visible_context(
        g, items, counts, params["obs_global_w"], params["obs_item_w"], item_context, params.get("obs_item_gate_w"))
    b = np.tanh(hidden @ params["obs_query"] + np.repeat(context, sizes, axis=0))
    cache = (hidden, g, items, counts, scale, starts, activation, b) if item_context is None else None
    return hidden + b @ params["obs_up"], cache


def _visible_backward(params, cache, output_grad, grad):
    hidden, g, items, counts, scale, starts, activation, b = cache
    grad["obs_up"] += b.T @ output_grad
    db = (output_grad @ params["obs_up"].T) * (1 - b ** 2)
    grad["obs_query"] += hidden.T @ db
    dc = np.add.reduceat(db, starts, axis=0)
    grad["obs_global_w"] += g.T @ dc
    _item_backward(items, activation, np.repeat(dc / scale, counts, axis=0), grad, "obs")
    return output_grad + db @ params["obs_query"].T


def _critic_forward(params, phase, features, cards, card_indices, observations, groups, item_context):
    g, items, counts = observations
    starts, sizes = groups
    card_rows = cards.mean(axis=1)
    if card_indices is not None:
        card_rows = card_rows[card_indices]
    card_state = np.add.reduceat(card_rows, starts, axis=0) / sizes[:, None]
    context, activation, scale = _visible_context(
        g, items, counts, params["critic_global_w"], params["critic_item_w"], item_context,
        params.get("critic_item_gate_w"))
    critic_input = context + card_state @ params["critic_card_w"] + params["critic_phase_b"][phase]
    card_max_mean = None
    if "critic_card_max_w" in params:
        card_max = np.max(cards, axis=1)
        if card_indices is not None:
            card_max = card_max[card_indices]
        card_max_mean = np.add.reduceat(card_max, starts, axis=0) / sizes[:, None]
        critic_input = critic_input + card_max_mean @ params["critic_card_max_w"]
    feature_mean = feature_max = None
    if "critic_feature_mean_w" in params:
        feature_mean = np.add.reduceat(features, starts, axis=0) / sizes[:, None]
        critic_input = critic_input + feature_mean @ params["critic_feature_mean_w"]
        feature_max = np.maximum.reduceat(features, starts, axis=0)
        critic_input = critic_input + feature_max @ params["critic_feature_max_w"]
    first_hidden = np.tanh(critic_input)
    correction = None
    hidden = first_hidden
    if "critic_residual_w" in params:
        correction = np.tanh(first_hidden @ params["critic_residual_w"] + params["critic_residual_b"])
        hidden = first_hidden + correction
    return (hidden, g, items, counts, activation, scale, card_state, first_hidden, correction, card_max_mean,
            feature_mean, feature_max)


def _critic_backward(params, phase, cache, derivative, grad, *, hidden_grad=None):
    hidden = cache[0]
    grad["value_w"] += derivative @ hidden
    grad["value_bias"][0] += derivative.sum()
    dh = derivative[:, None] * params["value_w"]
    if hidden_grad is not None:
        dh += hidden_grad
    _critic_trunk_backward(params, phase, cache, dh, grad)


def _critic_trunk_backward(params, phase, cache, dh, grad):
    (_, g, items, counts, activation, scale, card_state, first_hidden, correction, card_max_mean,
     feature_mean, feature_max) = cache
    if correction is not None:
        dc = dh * (1 - correction ** 2)
        grad["critic_residual_w"] += first_hidden.T @ dc
        grad["critic_residual_b"] += dc.sum(axis=0)
        dh = dh + dc @ params["critic_residual_w"].T
    dh *= 1 - first_hidden ** 2
    grad["critic_phase_b"][phase] += dh.sum(axis=0)
    grad["critic_global_w"] += g.T @ dh
    grad["critic_card_w"] += card_state.T @ dh
    if card_max_mean is not None:
        grad["critic_card_max_w"] += card_max_mean.T @ dh
    if feature_mean is not None:
        grad["critic_feature_mean_w"] += feature_mean.T @ dh
        grad["critic_feature_max_w"] += feature_max.T @ dh
    _item_backward(items, activation, np.repeat(dh / scale, counts, axis=0), grad, "critic")


def _forward(params, phase, pack, *, architecture=ARCHITECTURE, decision_sizes=None,
             card_indices=None, item_context=None, prepared=False):
    _, depth, token, _ = _config(architecture, params["token_w"].shape[1])
    if architecture in VISIBLE_ARCHITECTURES:
        if len(pack) != 9:
            raise ValueError(f"{architecture} requires a nine-array visible option pack")
        pack, observations = pack[:6], pack[6:]
    if architecture in CONTEXT_ARCHITECTURES:
        if len(pack) != 6:
            raise ValueError(f"{architecture} requires a six-array option pack")
        pack, side = pack[:5], pack[5]
        groups = _decision_groups(decision_sizes, len(pack[0]))
        if architecture in VISIBLE_ARCHITECTURES:
            if prepared:
                g, items, lengths = observations
                observations = (g, items, lengths[:, 0])
            else:
                observations = _visible_inputs(observations, len(groups[1]), phase)
        if not prepared and (not isinstance(side, np.ndarray) or side.dtype != np.float64
                             or side.shape != (len(pack[0]), CONTEXT_DIM) or not np.isfinite(side).all()):
            raise ValueError("invalid packed decision_features")
    features, cards, peer_weights, pool_weights, occupancy = pack
    encoded = np.tanh(cards @ params["token_w"] + params["token_b"])
    peers = peer_weights @ encoded
    interaction = np.tanh(encoded @ params["self_w"] + peers @ params["peer_w"]
                          + params["interaction_b"])
    pooled = pool_weights @ (encoded + interaction)
    pooled = pooled.reshape(len(cards), v3.POOL_COUNT * token)
    weight = params["trunk_w"]
    if card_indices is not None and (architecture in _WIDE_TOKEN or
                                     architecture == ROOM_ARCHITECTURE and token in ROOM_COMPACT_TOKEN_DIMS):
        card_rows = np.concatenate((pooled, occupancy), axis=1)
        card_projection = card_rows @ weight[v3.FEATURE_DIM:]
        trunk_in = (features, card_rows)
        projection = features @ weight[:v3.FEATURE_DIM] + card_projection[card_indices]
    else:
        if card_indices is not None:
            pooled, occupancy = pooled[card_indices], occupancy[card_indices]
        trunk_in = np.concatenate((features, pooled, occupancy), axis=1)
        projection = trunk_in @ weight
    split_policy = "critic_global_w" in params
    shared_state = phase in _shared_phases(params)
    if shared_state:
        starts, sizes = groups
        trunk_projection = np.add.reduceat(projection, starts, axis=0) / sizes[:, None]
    else:
        trunk_projection = projection
    candidate_up = params.get("candidate_up")
    if candidate_up is not None:
        trunk_projection = trunk_projection @ candidate_up
    hidden = np.tanh(trunk_projection + params["trunk_b"])
    first_hidden = hidden
    residuals = []
    for index in range(1, depth):
        projected = hidden @ params[f"residual_{index}_w"]
        right = params.get(f"residual_{index}_right")
        branch = np.tanh((projected if right is None else projected @ right) + params[f"residual_{index}_b"])
        residuals.append((hidden, branch, projected if right is not None else None))
        hidden = hidden + branch
    cache = (cards, peer_weights, pool_weights, encoded, peers, interaction,
             trunk_in, first_hidden, residuals, card_indices)
    if split_policy:
        critic_items = None
        if item_context is not None:
            width = params["obs_item_w"].shape[1]
            item_context, critic_items = item_context[:, :width], item_context[:, width:]
        critic = _critic_forward(params, phase, features, cards, card_indices, observations, groups, critic_items)
    if architecture in VISIBLE_ARCHITECTURES:
        visible_cache = None
        if phase != _DECK_PHASE:
            visible_groups = (np.arange(len(sizes)), np.ones_like(sizes)) if shared_state else groups
            hidden, visible_cache = _visible_forward(params, hidden, observations, visible_groups, item_context)
    action_hidden = None
    if shared_state:
        # The residual stack and observation adapter encode the decision once.
        # The action projection and phase adapter still distinguish each option.
        action_projection = projection if candidate_up is None else projection @ candidate_up
        hidden = np.tanh(action_projection + params["trunk_b"]
                         + np.repeat(hidden - first_hidden, sizes, axis=0))
        action_hidden = hidden
    if architecture in CONTEXT_ARCHITECTURES:
        context = None
        branch = _context_branch_map(params).get(phase)
        if branch is not None:
            forward = _context_forward if architecture == CONTEXT_ARCHITECTURE else _context256_forward
            hidden, context = forward(params, branch, hidden, side, groups)
    if split_policy:
        cache += ((groups if shared_state else None, critic, action_hidden,
                   projection if candidate_up is not None else None),)
    elif "fail_w" in params:
        cache += (groups,)
    if architecture in VISIBLE_ARCHITECTURES:
        cache += ((phase, visible_cache),)
    if architecture in CONTEXT_ARCHITECTURES:
        cache += (context,)
    logits = hidden @ params["heads"][phase]
    if not np.isfinite(logits).all() or not np.isfinite(hidden).all():
        raise ValueError("nonfinite deep model scores")
    return logits, (*cache, hidden)


def _backward(params, phase, cache, score_grad, grad, *, architecture=ARCHITECTURE, hidden_grad=None):
    grad["heads"][phase] += score_grad @ cache[-1]
    dh = score_grad[:, None] * params["heads"][phase]
    if hidden_grad is not None:
        dh += hidden_grad
    _policy_trunk_backward(params, cache, dh, grad, architecture=architecture)


def _policy_trunk_backward(params, cache, hidden_grad, grad, *, architecture):
    _, depth, token, _ = _config(architecture, params["token_w"].shape[1])
    (cards, peer_weights, pool_weights, encoded, peers, interaction,
     trunk_in, first_hidden, residuals) = cache[:9]
    shared_groups = cache[10][0] if "critic_global_w" in params else None
    # Core's critic substitutes its value weights as head 0. The forward cache
    # still identifies the actual decision branch whose representation it used.
    if architecture in CONTEXT_ARCHITECTURES and cache[-2] is not None:
        backward = _context_backward if architecture == CONTEXT_ARCHITECTURE else _context256_backward
        hidden_grad = backward(params, cache[-2], hidden_grad, grad)
    if shared_groups is not None:
        starts, sizes = shared_groups
        action_grad = hidden_grad * (1 - cache[10][2] ** 2)
        shared_grad = np.add.reduceat(action_grad, starts, axis=0)
        hidden_grad = shared_grad
    if architecture in VISIBLE_ARCHITECTURES:
        real_phase, visible_cache = cache[-3]
        if real_phase != _DECK_PHASE:
            hidden_grad = _visible_backward(params, visible_cache, hidden_grad, grad)
    for index in range(depth - 1, 0, -1):
        previous, branch, projected = residuals[index - 1]
        branch_grad = hidden_grad * (1 - branch ** 2)
        grad[f"residual_{index}_b"] += branch_grad.sum(axis=0)
        if projected is not None:
            right_name = f"residual_{index}_right"
            grad[right_name] += projected.T @ branch_grad
            branch_grad = branch_grad @ params[right_name].T
        grad[f"residual_{index}_w"] += previous.T @ branch_grad
        hidden_grad = hidden_grad + branch_grad @ params[f"residual_{index}_w"].T
    if shared_groups is not None:
        hidden_grad = hidden_grad - shared_grad
    hidden_grad = hidden_grad * (1 - first_hidden ** 2)
    if shared_groups is not None:
        hidden_grad = action_grad + np.repeat(hidden_grad / sizes[:, None], sizes, axis=0)
    grad["trunk_b"] += hidden_grad.sum(axis=0)
    if "candidate_up" in params:
        # The mean over candidates and the linear lift commute, including in backward.
        grad["candidate_up"] += cache[10][3].T @ hidden_grad
        hidden_grad = hidden_grad @ params["candidate_up"].T
    card_indices = cache[9]
    pool_end = v3.FEATURE_DIM + v3.POOL_COUNT * token
    pool_weights_t = params["trunk_w"][v3.FEATURE_DIM:pool_end].T
    if isinstance(trunk_in, tuple):
        features, card_rows = trunk_in
        card_grad = np.zeros((len(cards), hidden_grad.shape[1]), dtype=hidden_grad.dtype)
        np.add.at(card_grad, card_indices, hidden_grad)
        grad["trunk_w"][:v3.FEATURE_DIM] += features.T @ hidden_grad
        grad["trunk_w"][v3.FEATURE_DIM:] += card_rows.T @ card_grad
        pool_grad = card_grad @ pool_weights_t
    else:
        grad["trunk_w"] += trunk_in.T @ hidden_grad
        trunk_grad = hidden_grad @ params["trunk_w"].T
        pool_grad = trunk_grad[:, v3.FEATURE_DIM:pool_end]
        if card_indices is not None:
            unique_grad = np.zeros((len(cards), pool_grad.shape[1]), dtype=pool_grad.dtype)
            np.add.at(unique_grad, card_indices, pool_grad)
            pool_grad = unique_grad
    joined_grad = pool_weights.transpose(0, 2, 1) @ pool_grad.reshape(-1, v3.POOL_COUNT, token)
    interaction_grad = joined_grad * (1 - interaction ** 2)
    flat_interaction = interaction_grad.reshape(-1, token)
    grad["self_w"] += encoded.reshape(-1, token).T @ flat_interaction
    grad["peer_w"] += peers.reshape(-1, token).T @ flat_interaction
    grad["interaction_b"] += flat_interaction.sum(axis=0)
    peer_grad = interaction_grad @ params["peer_w"].T
    encoded_grad = (joined_grad + interaction_grad @ params["self_w"].T
                    + peer_weights.transpose(0, 2, 1) @ peer_grad)
    token_grad = (encoded_grad * (1 - encoded ** 2)).reshape(-1, token)
    grad["token_w"] += cards.reshape(-1, v3.CARD_DIM).T @ token_grad
    grad["token_b"] += token_grad.sum(axis=0)


def parameter_sha(model) -> str:
    """Hash canonical metadata and named C-order little-endian float64 arrays."""
    _validate_model(model)
    metadata = _metadata_bytes(model.architecture, model.token_dim, model.visible_dim,
                               model.split_policy, model.residual_rank, model.candidate_dim, model.critic_depth,
                               model.has_bimodal_critic, model.turn_context, model.item_gate,
                               model.critic_card_max, model.critic_features)
    digest = hashlib.sha256(metadata)
    for name in sorted(model.params):
        digest.update(b"\0" + name.encode("ascii") + b"\0")
        weight = model.params[name].astype("<f8", copy=False)
        if weight.flags.c_contiguous:
            view = memoryview(weight).cast("B")
            for start in range(0, view.nbytes, _IO_CHUNK):
                digest.update(view[start:start + _IO_CHUNK])
        else:
            for chunk in np.nditer(weight, flags=["external_loop", "buffered"],
                                   op_dtypes=["<f8"], order="C", buffersize=_IO_CHUNK // 8):
                digest.update(chunk.tobytes())
    return digest.hexdigest()


def _validate_model(model):
    if not isinstance(model, DeepModel):
        raise ValueError("invalid deep model contract")
    hidden, depth, token, _ = _config(model.architecture, model.token_dim)
    if (type(model.hidden_size) is not int or model.hidden_size != hidden
            or type(model.depth) is not int or model.depth != depth
            or type(model.token_dim) is not int or model.token_dim != token
            or model.feature_schema != v3.FEATURE_SCHEMA or model.card_fields != v3.DEFAULT_CARD_FIELDS):
        raise ValueError("invalid deep model contract")
    _model(model.params, architecture=model.architecture, **model._layout())


# The versioned Room256 extension keeps metadata and parameter SHA weights-only.
_ROOM_ADAM_VERSION = 1
_ROOM_ADAM_OBSERVATIONS = ("obs_global_w", "obs_item_w", "obs_query", "obs_up")


def _room_adam_observations(item_gate):
    return (*_ROOM_ADAM_OBSERVATIONS, "obs_item_gate_w") if item_gate else _ROOM_ADAM_OBSERVATIONS


def _room_adam_layout(token_dim=None, visible_dim=None, split_policy=False, residual_rank=None,
                      candidate_dim=None, critic_depth=1, has_aux=None, has_bimodal_critic=False,
                      turn_context=False, item_gate=False, critic_card_max=False, critic_features=False):
    architecture = _ROOM_BY_TOKEN.get(token_dim, ROOM_ARCHITECTURE)
    shapes = _shapes(architecture, token_dim, visible_dim, split_policy, residual_rank, candidate_dim,
                     critic_depth, has_aux, has_bimodal_critic, turn_context, item_gate, critic_card_max,
                     critic_features)
    return {
        "adam_version": ((), "|u1"),
        "adam_iteration": ((), "<i8"),
        "adam_head_times": ((len(v3.KINDS),), "<i8"),
        "adam_branch_times": ((3 if turn_context else 2,), "<i8"),
        "adam_obs_times": ((len(_room_adam_observations(item_gate)),), "<i8"),
        **{f"adam_{moment}_{name}": (shape, "<f4")
           for moment in ("first", "second") for name, shape in shapes.items()},
    }


def _validate_adam_version(version):
    if version.item() != _ROOM_ADAM_VERSION:
        raise ValueError("unsupported Room256 Adam checkpoint version")


def _adam_clocks(iteration, head_times, branch_times, obs_times, *, item_gate=False):
    return {
        "adam_version": np.array(_ROOM_ADAM_VERSION, dtype="u1"),
        "adam_iteration": np.array(iteration, dtype="<i8"),
        "adam_head_times": head_times.astype("<i8", copy=False),
        "adam_branch_times": np.array(branch_times, dtype="<i8"),
        "adam_obs_times": np.array([obs_times.get(name, 0) for name in _room_adam_observations(item_gate)],
                                   dtype="<i8"),
    }


def _validate_adam_state(state, token_dim=None, visible_dim=None, split_policy=False, residual_rank=None,
                         candidate_dim=None, critic_depth=1, has_aux=None, has_bimodal_critic=False,
                         turn_context=False, item_gate=False, critic_card_max=False, critic_features=False):
    layout = _room_adam_layout(token_dim, visible_dim, split_policy, residual_rank, candidate_dim, critic_depth,
                              has_aux, has_bimodal_critic, turn_context, item_gate, critic_card_max, critic_features)
    if not isinstance(state, Mapping) or state.keys() != layout.keys():
        raise ValueError("unexpected Room256 Adam keys")
    for name, (shape, dtype) in layout.items():
        array = state[name]
        if (not isinstance(array, np.ndarray) or array.shape != shape
                or array.dtype.str != dtype or not array.flags.c_contiguous):
            raise ValueError(f"invalid Room256 Adam array {name}")
        if dtype == "<f4" and (not np.isfinite(array).all()
                               or (name.startswith("adam_second_") and (array < 0).any())):
            raise ValueError(f"invalid Room256 Adam moment {name}")
    _validate_adam_version(state["adam_version"])
    iteration = state["adam_iteration"].item()
    if iteration < 0 or any(((state[name] < 0) | (state[name] > iteration)).any()
                            for name in ("adam_head_times", "adam_branch_times", "adam_obs_times")):
        raise ValueError("invalid Room256 Adam clocks")


def _npy_header(source, info, shape, dtype_str="<f8"):
    """Validate the bounded header against a fixed contract before allocation."""
    version = np.lib.format.read_magic(source)
    if version not in ((1, 0), (2, 0)):
        raise ValueError("unsupported NPY version")
    width = 2 if version == (1, 0) else 4
    length_raw = source.read(width)
    if len(length_raw) != width:
        raise ValueError("truncated NPY header length")
    header_size = int.from_bytes(length_raw, "little")
    if not 0 < header_size <= _HEADER_LIMIT:
        raise ValueError("oversized NPY header")
    header = source.read(header_size)
    if len(header) != header_size:
        raise ValueError("truncated NPY header")
    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
              else np.lib.format.read_array_header_2_0)
    dims, fortran, dtype = reader(io.BytesIO(length_raw + header), max_header_size=_HEADER_LIMIT)
    if (fortran or dtype.hasobject or not isinstance(dims, tuple)
            or any(type(dim) is not int or dim < 0 for dim in dims)):
        raise ValueError("object or Fortran-order arrays are forbidden")
    if shape is None:
        if dtype != np.dtype("uint8") or len(dims) != 1 or not 0 < dims[0] <= _METADATA_LIMIT:
            raise ValueError("invalid metadata array")
    elif dims != shape or dtype.str != dtype_str:
        if dtype_str == "<f8":
            raise ValueError("deep parameter shape or float64 dtype mismatch")
        raise ValueError(f"invalid Room256 Adam NPY shape or dtype: {info.filename}")
    size = math.prod(dims) * dtype.itemsize
    if info.file_size != source.tell() + size:
        raise ValueError("NPY member size mismatch")
    return dims, dtype, size


def _read_npy(archive, info, *, shape=None, dtype_str="<f8"):
    with archive.open(info) as source:
        dims, dtype, size = _npy_header(source, info, shape, dtype_str)
        array = np.empty(dims, dtype=dtype)
        view = memoryview(array).cast("B")
        start = 0
        while start < size:
            count = source.readinto(view[start:min(start + _IO_CHUNK, size)])
            if not count:
                raise ValueError("truncated NPY member")
            start += count
        if source.read(1):
            raise ValueError("trailing NPY member bytes")
    if shape is not None and dtype_str == "<f8" and not np.isfinite(array).all():
        raise ValueError("nonfinite deep parameter")
    return array


class _MemoryReader:
    """Seekable view over existing web bytes, without copying the whole upload."""
    def __init__(self, raw):
        self.view, self.position = memoryview(raw), 0

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else (self.position if whence == 1 else len(self.view)) + offset
        if whence not in (0, 1, 2) or position < 0:
            raise ValueError("invalid checkpoint stream seek")
        self.position = position
        return position

    def read(self, size=-1):
        end = len(self.view) if size < 0 else min(self.position + size, len(self.view))
        raw = self.view[self.position:end].tobytes()
        self.position = end
        return raw


def _npz_central_directory(source, length, counts):
    source.seek(-22, 2)
    signature, disk, central_disk, count_disk, count, size, offset, comment = struct.unpack(
        "<4s4H2IH", source.read(22))
    if signature != b"PK\x05\x06" or disk or central_disk or comment:
        raise ValueError("unsafe NPZ central directory")

    end = length - 22
    if length >= 98:
        source.seek(-42, 2)
        locator_sig, locator_disk, zip64_offset, disks = struct.unpack("<4sIQI", source.read(20))
        if locator_sig == b"PK\x06\x07":
            end = length - 98
            if locator_disk or disks != 1 or zip64_offset != end:
                raise ValueError("unsafe ZIP64 locator")
            source.seek(end)
            signature, record_size, _, _, disk, central_disk, count_disk64, count64, size64, offset64 = (
                struct.unpack("<4sQ2H2I4Q", source.read(56)))
            if (signature != b"PK\x06\x06" or record_size != 44 or disk or central_disk
                    or count_disk64 != count64 or count_disk not in (count_disk64, 0xFFFF)
                    or count not in (count64, 0xFFFF) or size not in (size64, 0xFFFFFFFF)
                    or offset not in (offset64, 0xFFFFFFFF)):
                raise ValueError("unsafe ZIP64 central directory")
            count, count_disk, size, offset = count64, count_disk64, size64, offset64

    if (count not in counts or count_disk != count or size > count * (_HEADER_LIMIT + 46)
            or offset + size != end):
        raise ValueError("unsafe NPZ central directory")
    return count, offset


def _inspect_stream(source, *, build, with_adam):
    """Preflight all headers, then load arrays or stream their canonical hash."""
    source.seek(0, 2)
    length = source.tell()
    maximum = max(_max_checkpoint_bytes(arch, turn_context=arch in ROOM_ARCHITECTURES)
                  for arch in DEEP_ARCHITECTURES)
    if not 22 <= length <= maximum:
        raise ValueError("checkpoint exceeds bounded request size or is truncated")
    contracts = {(arch, False, None, None, None, 1, False, False, False, False, False, False): _shapes(arch)
                 for arch in DEEP_ARCHITECTURES if arch not in ROOM_ARCHITECTURES}
    room_adam = {}

    def room_contract(arch, token, visible, split=False, rank=None, candidate=None, depth=1):
        enabled = (False, True) if split else (False,)
        for flags in product((False, True), (False, True), enabled, enabled, enabled, enabled):
            key = (arch, split, rank, candidate, token, depth, *flags)
            layout = (token, visible, split, rank, candidate, depth, *flags)
            contracts[key] = _shapes(arch, *layout)
            room_adam[key] = _room_adam_layout(*layout)

    room_contract(ROOM_ARCHITECTURE, _CONFIGS[ROOM_ARCHITECTURE][2], None)
    room_contract(ROOM_ARCHITECTURE, ROOM_COMPACT_TOKEN_DIM, None)
    for arch, width in _WIDE_TOKEN.items():
        room_contract(arch, width, width, True, width, width, 2)
    for token, rank, candidate_dim, visible_dim, critic_depth in (
            (ROOM_COMPACT_TOKEN_DIM, None, None, None, 1),
            (ROOM_COMPACT_TOKEN_DIM, ROOM_RESIDUAL_RANK, None, None, 1),
            (ROOM_COMPACT_TOKEN_DIM, ROOM_RESIDUAL_RANK, ROOM_CANDIDATE_DIM, None, 1),
            (ROOM_COMPACT_TOKEN_DIM, ROOM_QUARTER_WIDTH, ROOM_QUARTER_WIDTH, ROOM_QUARTER_WIDTH, 1),
            (ROOM_QUARTER_WIDTH, ROOM_QUARTER_WIDTH, ROOM_QUARTER_WIDTH, ROOM_QUARTER_WIDTH, 1),
            (ROOM_QUARTER_WIDTH, ROOM_QUARTER_WIDTH, ROOM_QUARTER_WIDTH, ROOM_QUARTER_WIDTH, 2)):
        room_contract(ROOM_ARCHITECTURE, token, visible_dim, True, rank, candidate_dim, critic_depth)
    counts = {len(shapes) + 1 for shapes in contracts.values()}
    counts.update(len(contracts[key]) + 1 + len(adam) for key, adam in room_adam.items())
    count, offset = _npz_central_directory(source, length, counts)
    source.seek(0)
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        names = [info.filename for info in members]
        if (archive.start_dir != offset or len(names) != count or len(set(names)) != count
                or "metadata.npy" not in names):
            raise ValueError("unexpected or duplicate NPZ members")
        # Count and fixed names identify a candidate contract before metadata.
        member_keys = {name.removesuffix(".npy") for name in names}
        if any(not name.endswith(".npy") for name in names):
            raise ValueError("unexpected NPZ parameter keys")
        candidates = []
        adam_candidates = []
        for key, params in contracts.items():
            required = params.keys() | {"metadata"}
            if member_keys == required:
                candidates.append(key)
            elif key in room_adam and member_keys == required | room_adam[key].keys():
                candidates.append(key)
                adam_candidates.append(room_adam[key])
        has_adam = bool(adam_candidates)
        adam_bounds = {name: max(math.prod(layout[name][0]) * np.dtype(layout[name][1]).itemsize
                                 for layout in adam_candidates)
                       for name in adam_candidates[0]} if has_adam else {}
        if not candidates:
            raise ValueError("unexpected NPZ parameter keys")
        # Legacy visible and Room256 archives share member names. Use the
        # larger physical bounds until metadata identifies the architecture.
        shapes = {name: max((contracts[key][name] for key in candidates), key=math.prod)
                  for name in contracts[candidates[0]]}
        if min(info.header_offset for info in members) != 0:
            raise ValueError("checkpoint prefix mismatch")
        total = 0
        for info in members:
            name = info.filename[:-4]
            if name == "metadata":
                bound = _METADATA_LIMIT
            elif name in adam_bounds:
                bound = adam_bounds[name]
            else:
                bound = math.prod(shapes[name]) * 8
            bound += _HEADER_LIMIT
            if (info.is_dir() or info.flag_bits & 1 or not 0 < info.file_size <= bound
                    or not 0 < info.compress_size <= length
                    or not 0 <= info.header_offset < archive.start_dir
                    or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                raise ValueError("unsafe NPZ member")
            total += info.file_size
        if total > maximum:
            raise ValueError("decompressed checkpoint exceeds maximum size")
        metadata = _read_npy(archive, archive.getinfo("metadata.npy")).tobytes()
        actual = json.loads(metadata.decode("utf-8"), object_pairs_hook=v3._unique_keys)
        if not isinstance(actual, dict):
            raise ValueError("deep checkpoint metadata mismatch")
        architecture = actual.get("architecture")
        split_policy = actual.get("room_policy_layout") in (ROOM_SPLIT_POLICY, ROOM_FACTORED_POLICY)
        residual_rank = actual.get("residual_rank")
        candidate_dim = actual.get("candidate_hidden_dim")
        token_dim = actual.get("token_dim")
        critic_depth = actual.get("critic_depth", 1)
        turn_context = actual.get("turn_context", False)
        if type(turn_context) is not bool:
            raise ValueError("invalid turn context metadata")
        item_gate = actual.get("item_gate", False)
        if "item_gate" in actual and item_gate is not True:
            raise ValueError("invalid item gate metadata")
        critic_card_max = actual.get("critic_card_max", False)
        if "critic_card_max" in actual and critic_card_max is not True:
            raise ValueError("invalid critic card max metadata")
        critic_features = actual.get("critic_features", False)
        if "critic_features" in actual and critic_features is not True:
            raise ValueError("invalid critic features metadata")
        # The complete parameter key set already identifies auxiliary layouts.
        # Keep canonical metadata and legacy parameter hashes byte-identical.
        has_aux = "aux_w" in member_keys
        has_bimodal = "fail_w" in member_keys
        key = (architecture, split_policy, residual_rank, candidate_dim,
               token_dim if architecture in ROOM_ARCHITECTURES else None, critic_depth, has_aux, has_bimodal,
               turn_context, item_gate, critic_card_max, critic_features)
        if key not in candidates:
            raise ValueError("deep checkpoint metadata mismatch")
        visible_dim = actual.get("visible_hidden_dim")
        canonical = _metadata_bytes(architecture, token_dim, visible_dim, split_policy, residual_rank, candidate_dim,
                                    critic_depth, has_bimodal, turn_context, item_gate, critic_card_max, critic_features)
        if json.dumps(actual, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() != canonical:
            raise ValueError("deep checkpoint metadata mismatch")
        shapes = _shapes(architecture, token_dim, visible_dim, split_policy, residual_rank, candidate_dim,
                         critic_depth, has_aux, has_bimodal, turn_context, item_gate, critic_card_max, critic_features)
        limit = _max_checkpoint_bytes(architecture, turn_context=turn_context, shapes=shapes)
        if length > limit or total > limit:
            raise ValueError("checkpoint exceeds metadata-selected architecture limit")
        # Validate every header before allocating either weights or moments.
        layout = {name: (shape, "<f8") for name, shape in shapes.items()}
        if has_adam:
            adam_layout = _room_adam_layout(token_dim, visible_dim, split_policy, residual_rank, candidate_dim,
                                            critic_depth, has_aux, has_bimodal, turn_context, item_gate,
                                            critic_card_max, critic_features)
            layout.update(adam_layout)
        for name, (shape, dtype) in layout.items():
            info = archive.getinfo(name + ".npy")
            if info.file_size > min(limit, math.prod(shape) * np.dtype(dtype).itemsize + _HEADER_LIMIT):
                raise ValueError("NPZ member exceeds metadata-selected bounds")
            with archive.open(info) as member:
                _npy_header(member, info, shape, dtype)
        adam_state = None
        if has_adam:
            if with_adam:
                adam_state = {
                    name: _read_npy(archive, archive.getinfo(name + ".npy"), shape=shape, dtype_str=dtype)
                    for name, (shape, dtype) in adam_layout.items()
                }
                _validate_adam_state(adam_state, token_dim, visible_dim, split_policy, residual_rank, candidate_dim,
                                     critic_depth, has_aux, has_bimodal, turn_context, item_gate, critic_card_max,
                                     critic_features)
            else:
                # Weights-only readers check the extension structure and
                # version without decoding optimizer arrays.
                version = _read_npy(archive, archive.getinfo("adam_version.npy"), shape=(), dtype_str="|u1")
                _validate_adam_version(version)
        if build:
            params = {name: _read_npy(archive, archive.getinfo(name + ".npy"), shape=shape)
                      for name, shape in shapes.items()}
            model = _model(params, architecture=architecture, token_dim=token_dim,
                           visible_dim=visible_dim, split_policy=split_policy, residual_rank=residual_rank,
                           candidate_dim=candidate_dim, critic_depth=critic_depth, has_aux=has_aux,
                           has_bimodal_critic=has_bimodal, turn_context=turn_context, item_gate=item_gate,
                           critic_card_max=critic_card_max, critic_features=critic_features)
            return (model, adam_state) if with_adam else model
        digest = hashlib.sha256(canonical)
        for name in sorted(shapes):
            info = archive.getinfo(name + ".npy")
            digest.update(b"\0" + name.encode("ascii") + b"\0")
            with archive.open(info) as member:
                _, _, remaining = _npy_header(member, info, shapes[name])
                while remaining:
                    raw = member.read(min(_IO_CHUNK, remaining))
                    if not raw or len(raw) % 8 or not np.isfinite(np.frombuffer(raw, dtype="<f8")).all():
                        raise ValueError("truncated or nonfinite deep parameter")
                    digest.update(raw)
                    remaining -= len(raw)
                if member.read(1):
                    raise ValueError("trailing NPY member bytes")
        sha = digest.hexdigest()
        return (sha, adam_state) if with_adam else sha


def _read_stream(source, *, build=True, with_adam=False):
    try:
        return _inspect_stream(source, build=build, with_adam=with_adam)
    except (zipfile.BadZipFile, EOFError, OSError, UnicodeError, KeyError, TypeError,
            OverflowError, NotImplementedError, RuntimeError, RecursionError, struct.error) as error:
        raise ValueError("invalid deep NPZ checkpoint") from error


def loads(raw: bytes) -> DeepModel:
    """Load bounded web bytes or a seekable binary upload stream; auto-detect arch.

    Streams are caller-owned and must contain a complete checkpoint at offset 0.
    Parsing seeks but never reads a whole archive into another bytes object.
    """
    if isinstance(raw, bytes):
        if not 0 < len(raw) <= MAX_ANY_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be bounded raw bytes")
        return _read_stream(_MemoryReader(raw))
    if all(callable(getattr(raw, name, None)) for name in ("read", "seek", "tell")):
        return _read_stream(raw)
    raise ValueError("checkpoint needs bounded bytes or a seekable binary stream")


def load_model(path, *, with_adam=False) -> DeepModel | tuple[DeepModel, Mapping | None]:
    """Load weights, or explicitly return (weights, validated Adam state or None)."""
    with Path(path).open("rb") as source:
        return _read_stream(source, with_adam=with_adam)


def checkpoint_parameter_sha(path):
    """Validate and hash checkpoint parameters without allocating the model or Adam tensors."""
    with Path(path).open("rb") as source:
        return _read_stream(source, build=False)


def _file_sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checkpoint_file_identity(path):
    """Identify a checkpoint across same-volume link or rename operations."""
    return _file_identity(Path(path).stat())


def _file_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class _HashingReader:
    """Read a freshly written NPZ in physical order and hash every raw byte."""

    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()
        self.offset = 0

    def read(self, size):
        data = self.source.read(size)
        if len(data) != size:
            raise ValueError("truncated checkpoint read-back")
        self.digest.update(data)
        self.offset += size
        return data

    def expect(self, expected, field):
        actual = self.read(len(expected))
        if actual != expected:
            raise ValueError(f"checkpoint {field} read-back mismatch")
        return actual


def _array_byte_chunks(array):
    if array.flags.c_contiguous:
        view = memoryview(array).cast("B")
        for start in range(0, view.nbytes, _IO_CHUNK):
            yield view[start:start + _IO_CHUNK]
    else:
        for chunk in np.nditer(array, flags=["external_loop", "buffered"],
                               op_flags=["readonly", "contig"], order="C",
                               buffersize=_IO_CHUNK // array.itemsize):
            yield memoryview(chunk).cast("B")


def _verify_zip_directory(reader, members):
    """Check the stored ZIP directory, including offsets past the ZIP32 limit."""
    start = reader.offset
    for info in members:
        name = info.filename.encode("ascii")
        offset = info.header_offset
        size = info.file_size
        extra = []
        if size > zipfile.ZIP64_LIMIT:
            extra.extend((size, size))
            size = 0xffffffff
        if offset > zipfile.ZIP64_LIMIT:
            extra.append(offset)
            offset = 0xffffffff
        extension = struct.pack("<HH" + "Q" * len(extra), 1, 8 * len(extra), *extra) if extra else b""
        header = struct.pack(
            "<4s6H3I5H2I", b"PK\x01\x02", info.create_version | (info.create_system << 8),
            info.extract_version, 0, zipfile.ZIP_STORED, 0, 33, info.CRC, size, size,
            len(name), len(extension), 0, 0, 0, 0o600 << 16, offset)
        reader.expect(header + name + extension, "ZIP central directory")
    end = reader.offset
    size = end - start
    count = len(members)
    if max(start, size) > zipfile.ZIP64_LIMIT or count > zipfile.ZIP_FILECOUNT_LIMIT:
        reader.expect(struct.pack("<4sQ2H2I4Q", b"PK\x06\x06", 44, 45, 45, 0, 0,
                                  count, count, size, start)
                      + struct.pack("<4sIQI", b"PK\x06\x07", 0, end, 1), "ZIP64 directory")
    reader.expect(struct.pack("<4s4H2IH", b"PK\x05\x06", 0, 0, min(count, 0xffff),
                              min(count, 0xffff), min(size, 0xffffffff), min(start, 0xffffffff), 0),
                  "ZIP end record")


def _verify_saved_npz(source, length, metadata, params, adam_state):
    """Verify exactly the uncompressed dialect emitted by the unchanged np.savez writer."""
    reader = _HashingReader(source)
    param_digest = hashlib.sha256(metadata)
    canonical = iter(sorted(params))
    next_param = next(canonical, None)
    pending = set()
    members = []
    arrays = {"metadata": np.frombuffer(metadata, dtype=np.uint8), **params, **(adam_state or {})}
    for name, array in arrays.items():
        header = io.BytesIO()
        fields = np.lib.format.header_data_from_array_1_0(array)
        if fields["fortran_order"]:
            raise ValueError("object or Fortran-order arrays are forbidden")
        np.lib.format.write_array_header_1_0(header, fields)
        npy_header = header.getvalue()

        info = zipfile.ZipInfo(name + ".npy")
        info.header_offset = reader.offset
        info.file_size = info.compress_size = len(npy_header) + array.nbytes
        info.CRC = 0
        local = reader.read(len(info.FileHeader(zip64=True)))
        info.CRC = struct.unpack_from("<I", local, 14)[0]
        if local != info.FileHeader(zip64=True):
            raise ValueError(f"checkpoint ZIP local header read-back mismatch: {name}")
        crc = crc32(reader.expect(npy_header, f"NPY header for {name}"))
        in_order = name == next_param
        if in_order:
            param_digest.update(b"\0" + name.encode("ascii") + b"\0")
        for expected in _array_byte_chunks(array):
            actual = reader.expect(expected, name)
            crc = crc32(actual, crc)
            if in_order:
                param_digest.update(actual)
        if crc != info.CRC:
            raise ValueError(f"checkpoint CRC read-back mismatch: {name}")
        members.append(info)

        if in_order:
            next_param = next(canonical, None)
            # The archive keeps insertion order. Hash already byte-compared
            # parameters in canonical order from the matching host views.
            while next_param in pending:
                pending.remove(next_param)
                param_digest.update(b"\0" + next_param.encode("ascii") + b"\0")
                for chunk in _array_byte_chunks(params[next_param]):
                    param_digest.update(chunk)
                next_param = next(canonical, None)
        elif name in params:
            pending.add(name)
    _verify_zip_directory(reader, members)
    if reader.offset != length or source.read(1):
        raise ValueError("unexpected bytes after checkpoint ZIP end record")
    return reader.digest.hexdigest(), param_digest.hexdigest()


def _rename_noreplace(source, target):
    if os.name == "nt":
        # Windows rename fails if the destination exists.
        os.rename(source, target)
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(target)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(src, dst, 4)  # RENAME_EXCL
    else:
        raise OSError(errno.ENOTSUP, "exclusive checkpoint rename unavailable", target)
    if result:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)


def _publish_checkpoint(temporary, path):
    try:
        os.link(temporary, path)
    except OSError as error:
        if (error.errno not in {errno.EXDEV, errno.EPERM, errno.ENOSYS, errno.ENOTSUP, errno.EMLINK}
                and getattr(error, "winerror", None) not in {1, 50, 1314}):
            raise
        _rename_noreplace(temporary, path)


def save_model(model, path, *, adam_state=None) -> str:
    """Atomically create an exclusive NPZ, returning its read-back file SHA256.

    Existing files are never replaced. Publication uses a hard link or an
    atomic no-replace rename from the same directory.
    """
    _validate_model(model)
    if adam_state is not None:
        if model.architecture not in ROOM_ARCHITECTURES:
            raise ValueError("Adam checkpoints require a Room policy")
        _validate_adam_state(adam_state, **model._layout())
    path = Path(path)
    if path.exists():
        # Avoid writing another large temporary for an already-published model;
        # os.link below still protects against a destination created concurrently.
        raise FileExistsError(f"checkpoint already exists: {path}")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", dir=path.parent, prefix=".checkpoint-",
                                         suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            metadata = _metadata_bytes(model.architecture, model.token_dim, model.visible_dim,
                                       model.split_policy, model.residual_rank, model.candidate_dim, model.critic_depth,
                                       model.has_bimodal_critic, model.turn_context, model.item_gate,
                                       model.critic_card_max, model.critic_features)
            np.savez(output, metadata=np.frombuffer(metadata, dtype=np.uint8),
                     **model.params, **(adam_state if adam_state is not None else {}))
            output.flush()
            os.fsync(output.fileno())
        sealed_info = temporary.stat()
        sealed = _file_identity(sealed_info)
        shapes = {name: weight.shape for name, weight in model.params.items()}
        if sealed[2] > _max_checkpoint_bytes(model.architecture, turn_context=model.turn_context, shapes=shapes):
            raise ValueError("checkpoint exceeds byte limit")
        with temporary.open("rb", buffering=0) as source:
            opened = os.fstat(source.fileno())
            if _file_identity(opened) != sealed:
                raise ValueError("checkpoint changed before read-back")
            recorded, checked = _verify_saved_npz(source, sealed[2], metadata, model.params, adam_state)
            observed = os.fstat(source.fileno())
            # Windows path stat and handle stat can report different ctime
            # fields. Compare each against its own pre-read timestamp.
            if _file_identity(observed) != sealed or observed.st_ctime_ns != opened.st_ctime_ns:
                raise ValueError("checkpoint changed during read-back")
        if checked != parameter_sha(model):
            raise ValueError("checkpoint parameter read-back mismatch")
        verified = temporary.stat()
        if _file_identity(verified) != sealed or verified.st_ctime_ns != sealed_info.st_ctime_ns:
            raise ValueError("checkpoint changed during read-back")
        _publish_checkpoint(temporary, path)
        # A link or same-volume rename publishes the already verified inode.
        if checkpoint_file_identity(path) != sealed:
            raise ValueError("published checkpoint identity differs from verified file")
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        return recorded
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
