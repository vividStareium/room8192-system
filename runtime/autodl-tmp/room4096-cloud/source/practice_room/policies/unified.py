"""V6: independent weights, visible conditions and a legal medical action.

Action 10 uses the lexicographically first eligible lazy identity. Neither
observation construction nor legality reads the game RNG or predicts outcomes.
"""
from dataclasses import dataclass
import random

from practice_room.unified_config import CONTENT_VERSION, require_identity, require_rules
from practice_room.training import CLINIC_LAZY_IDENTITIES
from .legacy import (_bound_content_version, _observe_turn, _observe_event, _observe_skill,
                     legal_turn_actions)
from .network import NetworkPolicy, EVENT_FEATURE_SIZE, _encode_visible_turn
from .observations import TurnObservation

# Existing public condition labels, with an explicit aggregate for other labels.
CONDITIONS = ('なまけ癖', '太り気味', '练习上手', '练习上手◎', '练习下手', '夜ふかし気味', '幸运体质')
INPUTS = 24 + len(CONDITIONS) + 5
OUTPUTS = 11


@dataclass(frozen=True, slots=True)
class UnifiedTurnObservation:
    base: TurnObservation
    conditions: tuple[str, ...]
    laziness_probability: float
    clinic_probability: float
    medical_available: bool
    camp: bool

    @property
    def content_version(self):
        return self.base.content_version

    @property
    def legal_actions(self):
        return self.base.legal_actions


def validate_game(game):
    _bound_content_version(game, require_identity, CONTENT_VERSION)
    require_rules(game)


def medical_target(game):
    return next((target for target in sorted(CLINIC_LAZY_IDENTITIES)
                 if game.clinic_preview(target).available), None)


def observe_turn(game):
    validate_game(game)
    legal = legal_turn_actions(game)
    available = medical_target(game) is not None
    if available:
        legal += (10,)
    if any(type(value) is not str for value in game.conditions):
        raise ValueError('invalid visible condition')
    return UnifiedTurnObservation(
        _observe_turn(game, CONTENT_VERSION, legal), tuple(sorted({game._condition_identity(c) for c in game.conditions})),
        game.laziness_refusal_probability, game._validated_clinic()['probability'],
        available, game.camp)


class UnifiedTinyPolicy(NetworkPolicy):
    content_version = CONTENT_VERSION

    def __init__(self, seed=123):
        # Reuse REINFORCE architecture, never load or relabel v3/v4/v5 weights.
        rng = random.Random('unified-v6:' + str(seed))
        self.feature_version = 6
        self.inputs, self.hidden, self.outputs = INPUTS, 12, OUTPUTS
        self.w1 = [[rng.gauss(0, .16) for _ in range(self.inputs)] for _ in range(self.hidden)]
        self.b1 = [0.0] * self.hidden
        self.w2 = [[rng.gauss(0, .12) for _ in range(self.hidden)] for _ in range(self.outputs)]
        self.b2 = [0.0] * self.outputs
        self.choice_weights = [rng.gauss(0, .1) for _ in range(EVENT_FEATURE_SIZE)]
        self.skill_weights = [rng.gauss(0, .1) for _ in range(6)]

    def _check_version(self):
        if (type(self.feature_version) is not int or self.feature_version != 6
                or self.content_version != CONTENT_VERSION
                or (self.inputs, self.hidden, self.outputs) != (INPUTS, 12, OUTPUTS)):
            raise ValueError('unsupported unified network version or dimensions')

    def _check_observation(self, observation):
        self._check_version()
        if observation.content_version != CONTENT_VERSION:
            raise ValueError('v6 observation content mismatch')

    def validate_practice_content(self, game):
        validate_game(game)
        self._check_version()

    def action_distribution(self, observation):
        self._check_observation(observation)
        if type(observation) is not UnifiedTurnObservation:
            raise ValueError('v6 requires visible condition/medical observation')
        legal = observation.legal_actions
        if any(type(action) is not int or not 0 <= action < OUTPUTS for action in legal):
            raise ValueError('unsupported unified action')
        if (10 in legal) != observation.medical_available:
            raise ValueError('medical legality mismatch')
        x = _encode_visible_turn(observation.base, allow_cardless=False)
        x += [float(label in observation.conditions) for label in CONDITIONS]
        x += [float(bool(set(observation.conditions) - set(CONDITIONS))),
              observation.laziness_probability, observation.clinic_probability,
              float(observation.medical_available), float(observation.camp)]
        h, probs = self.forward(x, legal)
        return x, h, probs

    def choose(self, game, rng):
        observation = observe_turn(game)
        x, h, probs = self.action_distribution(observation)
        action = rng.choices(range(self.outputs), weights=probs)[0]
        return action, (x, h, probs, action)

    def choose_event(self, game, rng):
        self.validate_practice_content(game)
        observation = _observe_event(game, CONTENT_VERSION, game._classified_pending())
        vectors, probs = self.event_distribution(observation)
        selected = rng.choices(observation.legal_actions, weights=probs)[0]
        return selected, ('event', vectors, probs, selected)

    def choose_skill(self, game, entry, rng):
        self.validate_practice_content(game)
        observation = _observe_skill(game, entry, CONTENT_VERSION)
        vectors, probs = self.skill_distribution(observation)
        selected = rng.choices(observation.legal_actions, weights=probs)[0]
        return selected, ('skill', vectors, probs, selected)
