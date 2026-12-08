"""Calibration-gated, round-frozen blending of the Room critic."""

from dataclasses import asdict, dataclass, field, fields
import math
from numbers import Real
import os


SCHEMA_VERSION = "bimodal-alpha-schedule/v1"
SCHEDULE_ENV = "UMA_PPO_BIMODAL_SCHEDULE"
_THRESHOLDS = (
    "brier_improvement_min", "mae_improvement_min", "max_objective_regression",
    "max_failure_rate_increase", "max_abs_mean_bias",
)
_METRICS = (
    "fail_brier", "base_rate_brier", "v_mixture_mae", "v_old_mae",
    "v_mixture_mean_bias", "v_old_mean_bias", "eval_raw_reward", "ref_raw_reward",
    "eval_failure_rate", "ref_failure_rate",
)
_UNIT_METRICS = ("fail_brier", "base_rate_brier", "eval_failure_rate", "ref_failure_rate", "calibration_ece")
_ACTIONS = {"warmup", "hold", "pass", "advance", "degraded", "rollback", "cooldown"}


def _number(value, name, low, high=math.inf):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")
    return float(value)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def base_rate_brier(y_eval, p_train):
    """Score the constant training-cohort base rate on independent labels."""
    p = _number(p_train, "p_train", 0.0, 1.0)
    labels = tuple(y_eval)
    if not labels or any(y not in (0, 1) for y in labels):
        raise ValueError("y_eval must contain binary outcomes")
    return math.fsum((float(y) - p) ** 2 for y in labels) / len(labels)


@dataclass
class BimodalAlphaSchedule:
    schema_version: str = SCHEMA_VERSION
    alpha: float = 0.0
    alpha_max: float = 0.5
    allow_high_alpha: bool = False
    warmup_rounds: int = 5
    pass_streak_required: int = 3
    step_up: float = 0.05
    fail_streak_required: int = 2
    step_down: float = 0.10
    cooldown_rounds: int = 5
    brier_improvement_min: float = 0.10
    mae_improvement_min: float = 0.05
    max_objective_regression: float = 0.0
    max_failure_rate_increase: float = 0.02
    max_abs_mean_bias: float = 0.5
    history_limit: int = 64
    rounds_observed: int = 0
    consecutive_passes: int = 0
    consecutive_degradations: int = 0
    cooldown_remaining: int = 0
    history: list = field(default_factory=list)
    active_round_id: int | None = None
    active_round_alpha: float | None = None
    active_round_finished: bool = False
    last_round_id: int | None = None

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unknown bimodal alpha schedule schema")
        for name in ("allow_high_alpha", "active_round_finished"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        self.alpha_max = _number(self.alpha_max, "alpha_max", 0.0, 1.0 if self.allow_high_alpha else 0.5)
        if not self.alpha_max:
            raise ValueError("alpha_max must be positive")
        self.alpha = _number(self.alpha, "alpha", 0.0, self.alpha_max)
        for name in ("step_up", "step_down"):
            if not _number(getattr(self, name), name, 0.0, 1.0):
                raise ValueError(f"{name} must be positive")
        for name in _THRESHOLDS:
            _number(getattr(self, name), name, 0.0,
                    1.0 if name in (*_THRESHOLDS[:2], "max_failure_rate_increase") else math.inf)
        for name in ("warmup_rounds", "cooldown_rounds", "rounds_observed", "consecutive_passes",
                     "consecutive_degradations", "cooldown_remaining"):
            _integer(getattr(self, name), name)
        for name in ("pass_streak_required", "fail_streak_required", "history_limit"):
            _integer(getattr(self, name), name, 1)
        if (self.cooldown_remaining > self.cooldown_rounds
                or max(self.consecutive_passes, self.consecutive_degradations) > self.rounds_observed
                or self.consecutive_passes and (self.consecutive_degradations or self.cooldown_remaining)):
            raise ValueError("invalid schedule counters")
        if self.last_round_id is not None:
            _integer(self.last_round_id, "last_round_id")
            if not self.rounds_observed:
                raise ValueError("last_round_id requires an observed round")
        if self.active_round_id is None:
            if self.active_round_alpha is not None or self.active_round_finished:
                raise ValueError("inactive schedule cannot have a frozen alpha or completion marker")
        else:
            _integer(self.active_round_id, "active_round_id")
            if (self.last_round_id is not None and self.active_round_id <= self.last_round_id
                    or _number(self.active_round_alpha, "active_round_alpha", 0.0, self.alpha_max) != self.alpha):
                raise ValueError("invalid active round binding")
        self._validate_history()

    @property
    def frozen_round_id(self):
        return self.active_round_id

    def alpha_for_round(self, round_id):
        _integer(round_id, "round_id")
        if self.active_round_id is not None:
            if self.active_round_id != round_id:
                raise ValueError("finish and evaluate the active round before freezing another round")
            return self.active_round_alpha
        if self.last_round_id is not None and round_id <= self.last_round_id:
            raise ValueError("round_id must increase")
        self.active_round_id = round_id
        self.active_round_alpha = self.alpha
        return self.active_round_alpha

    def mark_round_finished(self, round_id):
        """Record PPO completion before accepting any schedule decision."""
        _integer(round_id, "round_id")
        if round_id != self.active_round_id:
            raise ValueError("round_id does not match the frozen round")
        self.active_round_finished = True

    def step_after_round(self, metrics, *, round_id):
        _integer(round_id, "round_id")
        return self.evaluate_round(metrics, round_id=round_id)

    def evaluate_round(self, metrics, *, round_id=None):
        if round_id is not None or self.active_round_id is not None:
            _integer(round_id, "round_id")
            if round_id != self.active_round_id:
                raise ValueError("round_id does not match the frozen round")
            if not self.active_round_finished:
                raise ValueError("PPO must finish before evaluating the frozen round")
        names = (*_METRICS, "calibration_ece") if "calibration_ece" in metrics else _METRICS
        values = {}
        invalid = []
        for name in names:
            value = metrics.get(name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value):
                invalid.append(name)
                continue
            low = 0.0 if name in _UNIT_METRICS or name in ("v_mixture_mae", "v_old_mae") else -math.inf
            values[name] = _number(value, name, low, 1.0 if name in _UNIT_METRICS else math.inf)
        paired_ci_passed = metrics.get("paired_ci_passed", True)
        if type(paired_ci_passed) is not bool:
            raise ValueError("paired_ci_passed must be boolean")

        frozen_alpha = self.alpha if round_id is None else self.active_round_alpha
        self.rounds_observed += 1
        reasons = []
        if invalid:
            reasons = [f"non_finite:{name}" for name in invalid]
            action = self._rollback()
        else:
            action, reasons = self._transition(values, paired_ci_passed)
        decision = dict(round_id=round_id, rounds_observed=self.rounds_observed,
                        frozen_alpha=frozen_alpha, next_alpha=self.alpha, action=action, reasons=reasons)
        self.history.append(decision)
        del self.history[:-self.history_limit]
        if round_id is not None:
            self.last_round_id = round_id
            self.active_round_id = self.active_round_alpha = None
            self.active_round_finished = False
        return dict(decision, reasons=list(reasons))

    def _rollback(self):
        rolled_back = self.alpha > 0.0
        self.alpha = max(0.0, round(self.alpha - self.step_down, 10))
        self.cooldown_remaining = self.cooldown_rounds
        self.consecutive_passes = self.consecutive_degradations = 0
        return "rollback" if rolled_back else "cooldown"

    def _transition(self, m, paired_ci_passed):
        bias = abs(m["v_mixture_mean_bias"])
        degraded = {
            "mixture_mae": m["v_mixture_mae"] > m["v_old_mae"],
            "fail_brier": m["fail_brier"] > m["base_rate_brier"],
            "raw_reward": m["eval_raw_reward"] < m["ref_raw_reward"] - self.max_objective_regression,
            "failure_rate": m["eval_failure_rate"] > m["ref_failure_rate"] + self.max_failure_rate_increase,
            "mean_bias": (bias > self.max_abs_mean_bias
                          and bias > abs(m["v_old_mean_bias"]) + self.max_abs_mean_bias),
        }
        reasons = [name for name, failed in degraded.items() if failed]
        if reasons:
            self.consecutive_passes = 0
            self.consecutive_degradations += 1
            if self.consecutive_degradations >= self.fail_streak_required and self.alpha > 0.0:
                return self._rollback(), reasons
            return "degraded", reasons

        self.consecutive_degradations = 0
        gates = {
            "brier_improvement": m["fail_brier"] <= m["base_rate_brier"] * (1.0 - self.brier_improvement_min),
            "mae_improvement": m["v_mixture_mae"] <= m["v_old_mae"] * (1.0 - self.mae_improvement_min),
            "paired_ci": paired_ci_passed,
        }
        reasons = [name for name, passed in gates.items() if not passed]
        if self.cooldown_remaining:
            self.cooldown_remaining -= 1
            self.consecutive_passes = 0
            return "cooldown", reasons
        if self.rounds_observed <= self.warmup_rounds:
            self.consecutive_passes = 0
            return "warmup", reasons
        if reasons:
            self.consecutive_passes = 0
            return "hold", reasons
        self.consecutive_passes += 1
        if self.consecutive_passes >= self.pass_streak_required and self.alpha < self.alpha_max:
            self.alpha = min(self.alpha_max, round(self.alpha + self.step_up, 10))
            self.consecutive_passes = 0
            return "advance", []
        return "pass", []

    def _validate_history(self):
        if type(self.history) is not list or len(self.history) > min(self.history_limit, self.rounds_observed):
            raise ValueError("invalid schedule history length")
        first_round = self.rounds_observed - len(self.history) + 1
        for observed, decision in enumerate(self.history, first_round):
            if (type(decision) is not dict
                    or set(decision) != {"round_id", "rounds_observed", "frozen_alpha", "next_alpha", "action", "reasons"}
                    or _integer(decision["rounds_observed"], "history rounds_observed", 1) != observed
                    or type(decision["action"]) is not str or decision["action"] not in _ACTIONS
                    or type(decision["reasons"]) is not list
                    or any(type(reason) is not str for reason in decision["reasons"])):
                raise ValueError("invalid schedule history decision")
            if decision["round_id"] is not None:
                _integer(decision["round_id"], "history round_id")
            for name in ("frozen_alpha", "next_alpha"):
                _number(decision[name], name, 0.0, self.alpha_max)
        if self.history and self.history[-1]["next_alpha"] != self.alpha:
            raise ValueError("schedule history alpha differs from the current alpha")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if type(data) is not dict or set(data) != {entry.name for entry in fields(cls)}:
            raise ValueError("invalid bimodal alpha schedule fields")
        schedule = cls(**data)
        schedule.history = [dict(row, reasons=list(row["reasons"])) for row in schedule.history]
        return schedule


def resolve_bimodal_schedule_config(environ=None):
    """Return the opt-in schedule, or None when scheduling is disabled."""
    env = os.environ if environ is None else environ
    enabled = env.get(SCHEDULE_ENV, "0")
    if enabled not in ("0", "1"):
        raise ValueError(f"{SCHEDULE_ENV} must be 0 or 1")
    if enabled == "0":
        return None
    overrides = {}
    for name in ("alpha_max", *_THRESHOLDS):
        key = SCHEDULE_ENV + "_" + name.upper()
        if key in env:
            try:
                overrides[name] = float(env[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be numeric") from exc
    return BimodalAlphaSchedule(**overrides)
