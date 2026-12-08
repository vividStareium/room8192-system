"""Bounded, explicit web loading and adapters for the frozen offline PPO policy."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from threading import Lock, RLock
from uuid import uuid4
from zipfile import BadZipFile

from practice_room.application.errors import TrainingBusy


MAX_MODEL_BYTES = 8 * 1024 * 1024
MAX_REQUEST_BYTES = 10 * 1024 * 1024
MAX_NPZ_BYTES = 80 * 1024 * 1024
CONTEXT_ARCHITECTURE = 'deep4096_context'
VISIBLE_ARCHITECTURE = 'deep4096_visible256'
ROOM_ARCHITECTURE = 'deep256_room256_trial'
ROOM_ACTION_SCHEMA = 'jc-room-action/v1'
CONTEXT_ARCHITECTURES = (CONTEXT_ARCHITECTURE, 'deep4096_context256', VISIBLE_ARCHITECTURE,
                         ROOM_ARCHITECTURE)
LARGE_ARCHITECTURES = ('deep4096', *CONTEXT_ARCHITECTURES)
NPZ_ARCHITECTURES = ('deep1536', *LARGE_ARCHITECTURES)
BUILTIN = Path(__file__).resolve().parents[2] / 'models/island-jc-ppo256.json'
BUILTIN_SHA256 = 'aac167347dd9f7f65a73f69d3b0b40d9e100f603eb18da226ee82a14bd7f9191'


def _bundle_architecture(bundle):
    actual = getattr(bundle['model'], 'architecture', None)
    declared = bundle.get('architecture')
    if declared is not None and declared != actual:
        raise ValueError('PPO 权重与登记的模型架构不一致。')
    return actual


def architecture_fields(bundle):
    architecture = _bundle_architecture(bundle)
    if architecture == ROOM_ARCHITECTURE:
        return dict(architecture=architecture, room_action_schema=ROOM_ACTION_SCHEMA)
    return dict(architecture=architecture) if architecture in NPZ_ARCHITECTURES else {}


def npz_request_limit():
    # The codec owns the ceiling. Old codecs remain usable with their old limit.
    try:
        from . import jc_ppo_deep as deep
    except ImportError as exc:
        raise TrainingBusy('深网 NPZ 推理组件尚未就绪或缺少 NumPy。') from exc
    limit = getattr(deep, 'MAX_ANY_CHECKPOINT_BYTES', deep.MAX_CHECKPOINT_BYTES)
    if (deep.ARCHITECTURE != 'deep1536' or deep.MAX_CHECKPOINT_BYTES != MAX_NPZ_BYTES
            or type(limit) is not int or not MAX_NPZ_BYTES <= limit <= 640 * 1024 * 1024):
        raise TrainingBusy('深网 NPZ 加载契约不符，请核对本地推理组件。')
    return limit


class Registry:
    """One registry per parent/companion pair; never evict a game's checkpoint."""
    def __init__(self):
        self.lock = RLock()
        # Held during HTTP body reading and decoding: only one large payload.
        self.upload_lock = Lock()
        self.models = {}
        self.opening_session = uuid4().hex

    def load(self, body, loads):
        if type(body) is not dict or set(body) - {'model_text'}:
            raise ValueError('PPO 加载仅接受 model_text 权重文本，不接受路径。')
        try:
            if 'model_text' in body:
                if type(body['model_text']) is not str:
                    raise ValueError('model_text 必须是 UTF-8 JSON 文本。')
                raw = body['model_text'].encode('utf-8', errors='strict')
            else:
                if BUILTIN.resolve() != BUILTIN:
                    raise ValueError('PPO 内置权重位置无效。')
                with BUILTIN.open('rb') as source:
                    raw = source.read(MAX_MODEL_BYTES + 1)
            if not raw or len(raw) > MAX_MODEL_BYTES:
                raise ValueError('PPO 权重为空或超出大小限制。')
            digest = sha256(raw).hexdigest()
            if 'model_text' not in body and digest != BUILTIN_SHA256:
                raise ValueError('PPO 内置权重 SHA-256 不符。')
            payload = loads(raw.decode('utf-8', errors='strict'))
            # The offline loader accepts numeric arrays. Web input additionally
            # rejects booleans and numeric strings before that exact schema check.
            def numbers(value):
                if type(value) is list:
                    for item in value:
                        numbers(item)
                elif type(value) not in (int, float):
                    raise ValueError('PPO 参数必须是有限数值数组。')
            if type(payload) is not dict or type(payload.get('params')) is not dict:
                raise ValueError('PPO 权重结构无效。')
            for value in payload['params'].values():
                numbers(value)
            from .jc_ppo256 import deserialize
            model = deserialize(payload)
        except ImportError as exc:
            raise TrainingBusy('PPO 推理需要 NumPy；请在练习目录用 py -3.13 -B serve.py 启动练习房。') from exc
        except (OSError, UnicodeError, RecursionError, OverflowError, TypeError, KeyError) as exc:
            raise ValueError('PPO 权重编码、结构或本地文件无效。') from exc
        with self.lock:
            if digest not in self.models:
                if len(self.models) >= 4:
                    raise TrainingBusy('PPO 注册已达四份上限，请关闭练习房后重新加载。')
                self.models[digest] = dict(model=model, model_sha256=digest, policy='ppo256', expanded=True)
            return self.models[digest]

    def load_npz(self, raw):
        """Load a bounded checkpoint without evicting a game's model."""
        limit = npz_request_limit()
        if type(raw) is not bytes or not raw or len(raw) > limit:
            raise ValueError('PPO NPZ 权重为空或超出大小限制。')
        try:
            from . import jc_ppo_deep as deep
        except ImportError as exc:
            raise TrainingBusy('深网 NPZ 推理组件尚未就绪或缺少 NumPy。') from exc
        digest = sha256(raw).hexdigest()
        # Bound concurrent decoding as well as stored models. No raw blob is retained.
        with self.lock:
            if digest in self.models:
                return self.models[digest]
            if len(self.models) >= 4:
                raise TrainingBusy('PPO 注册已达四份上限，请关闭练习房后重新加载。')
            # A second NPZ might contain another 4096-wide model, even if compressed.
            # Reject before allocating it; the active model is never evicted.
            if any(item.get('architecture') in LARGE_ARCHITECTURES for item in self.models.values()):
                raise TrainingBusy('已有 deep4096 权重，请关闭练习房后再加载其他 NPZ。')
            try:
                model = deep.loads(raw)
            except ImportError as exc:
                raise TrainingBusy('深网 NPZ 推理需要 NumPy。') from exc
            except (ValueError, OSError, UnicodeError, RecursionError, OverflowError,
                    TypeError, KeyError, EOFError, BadZipFile) as exc:
                raise ValueError('PPO NPZ 权重编码或结构无效。') from exc
            architecture = model.architecture
            supported = getattr(deep, 'DEEP_ARCHITECTURES', frozenset((deep.ARCHITECTURE,)))
            if architecture not in supported or architecture not in NPZ_ARCHITECTURES:
                raise ValueError('PPO NPZ 模型架构不受支持。')
            if architecture == ROOM_ARCHITECTURE:
                try:
                    from . import jc_room_policy
                except ImportError as exc:
                    raise TrainingBusy('PPO 练习房动作组件尚未就绪。') from exc
                if (deep._metadata(architecture).get('room_action_schema') != ROOM_ACTION_SCHEMA
                        or jc_room_policy.ROOM_ACTION_SCHEMA != ROOM_ACTION_SCHEMA):
                    raise ValueError('PPO NPZ 练习房动作协议不一致。')
            if architecture in (VISIBLE_ARCHITECTURE, ROOM_ARCHITECTURE):
                from train_jc_ppo256 import visible_state_modules
                try:
                    visible_state_modules()
                except ImportError as exc:
                    raise TrainingBusy('PPO 局内可见状态编码组件尚未就绪。') from exc
            bundle = dict(model=model, model_sha256=digest, policy='ppo256', expanded=True,
                          architecture=architecture)
            self.models[digest] = bundle
            return bundle

    def get(self, digest):
        if type(digest) is not str or re.fullmatch('[0-9a-f]{64}', digest) is None:
            raise ValueError('PPO model_sha256 无效。')
        with self.lock:
            if digest not in self.models:
                raise TrainingBusy('请先显式加载这份 PPO 权重，再生成或确认配卡。')
            return self.models[digest]


def _ranked(step):
    rows = list(zip(step['options'], step['logits'], strict=True))
    return sorted(rows, key=lambda row: (-row[1], str(row[0]['id'])))


def _sample(bundle, kind, options, state):
    from . import jc_ppo256 as core

    # A fresh stream for the exact stop means reads, retries and other heads
    # cannot consume each other's draw or the environment's random stream.
    # The policy seed identifies the stop and legal choices. Derived network
    # inputs, including which candidate carries the shared observation, add no entropy.
    seed_options = options
    if _bundle_architecture(bundle) in CONTEXT_ARCHITECTURES:
        seed_options = [{k: v for k, v in row.items() if k not in ('decision_features', 'visible_state')}
                        for row in options]
    if _bundle_architecture(bundle) == ROOM_ARCHITECTURE:
        # Facility tickets are bound to a freshly generated Stop. Keep the
        # receipt in the candidate, but don't use it to pick an index.
        seed_options = [dict(row, choice={k: v for k, v in row['choice'].items() if k != 'ticket'})
                        if isinstance(row['choice'], dict) and 'ticket' in row['choice'] else row
                        for row in seed_options]
    material = ['ppo-web-sample-v1', bundle['model_sha256'], kind, state, seed_options]
    wire = json.dumps(material, sort_keys=True, separators=(',', ':'), allow_nan=False)
    rng = Random(int.from_bytes(sha256(wire.encode('utf-8')).digest(), 'big'))
    return core.decide_neural(bundle['model'], kind, options, rng=rng)


def deck_proposal(body, bundle, space, snapshot, *, session):
    import train_jc_ppo256 as train
    from . import jc_ppo256_deck as deck
    from .jc_joint_actions import ACTOR

    chosen = [deck.LOCKED_CARD, *((row['card_id'], row['level']) for row in body['selected'])]
    revision = snapshot.revision if snapshot is not None else None
    steps = []
    while len(chosen) < 6:
        options = train.v3.checked_options(deck.card_options(space, chosen), 'deck')
        legal = {pair for pair in space.legal(chosen) if space.cards[pair][0] != ACTOR}
        if {row['choice'] for row in options} != legal:
            raise ValueError('PPO 配卡候选与当前合法卡档不一致。')
        step = _sample(bundle, 'deck', options, [session, revision, body['character'], chosen])
        pair = options[step['selected']]['choice']
        chosen.append(pair)
        steps.append(dict(selected=dict(card_id=pair[0], level=pair[1]), candidates=[
            dict(card_id=option['choice'][0], level=option['choice'][1], score=score)
            for option, score in _ranked(step)]))
    slots = deck.final_slots(chosen)
    train.v3.check_deck(slots, space)
    cards = [dict(card_id=cid, level=level) for cid, level in slots]
    identity = sha256(json.dumps(cards, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    result = dict(status='ready', mode='joint', policy='ppo256', character=body['character'],
                  selected=body['selected'], deck=cards, steps=steps, deck_identity_sha256=identity,
                  model_sha256=bundle['model_sha256'])
    if snapshot is not None:
        result['pool_revision'] = snapshot.revision
    result.update(architecture_fields(bundle))
    return result


def room_deck_pool(space, catalog, revision):
    """Expose exactly the selectable profiles used by the room256 deck sampler."""
    from .jc_ppo256_deck import LOCKED_CARD

    cards = []
    for card in catalog['cards']:
        card_id = card['card_id']
        levels = [level for level in card['levels'] if (card_id, level) in space.cards]
        if levels:
            cards.append(dict(card, levels=levels))
    locked = dict(card_id=LOCKED_CARD[0], level=LOCKED_CARD[1])
    return dict(cards=cards, pool_revision=revision, locked=locked)


def decision(game, kind, bundle, *, draft=None, room_policy=None):
    """Sample the current legal stop without advancing Practice or a shared policy RNG."""
    import train_jc_ppo256 as train
    from . import jc_coach_runner as runner
    from .jc_expanded_pool import registered_team_space

    before = game.rng.getstate()
    ep = runner.resume_episode(game, pool=True)
    ep.pending = stop = runner.Stop(kind, game.turn, ep.serial)
    space = registered_team_space()
    architecture = _bundle_architecture(bundle)
    if architecture == ROOM_ARCHITECTURE:
        from . import jc_room_policy
        if draft is not None:
            ep.room_draft = [dict(item) for item in draft]
        options = jc_room_policy.options(ep, stop, space, room_policy=room_policy)
    else:
        runner._require_pool_stop(game, kind)
        options = train.career_options(ep, stop, space, bundle['model'])
    # Include successive events and purchases on the same turn. The random
    # Stop ticket and presentation caches are deliberately outside this identity.
    state = [game.seed, game.turn, game.skills, game.plan,
             [(row.get('event'), row.get('choice'), row.get('turn')) for row in game.event_outcomes],
             game._event_view() if kind == 'event' else None]
    step = _sample(bundle, kind, options, state)
    if game.rng.getstate() != before:
        raise ValueError('PPO 查询改变了练习 RNG。')
    selected = step['options'][step['selected']]
    result = dict(choice=selected['choice'], selected=step['selected_id'], score=step['logits'][step['selected']],
                  ranked=[dict(id=option['choice'], score=score) for option, score in _ranked(step)]
                  if kind in ('turn', 'event') else [], count=len(options), mode='joint')
    if architecture == ROOM_ARCHITECTURE:
        result['ranked'] = [dict(id=option['id'], choice=option['choice'], score=score)
                            for option, score in _ranked(step)]
    result.update(architecture_fields(bundle))
    return result
