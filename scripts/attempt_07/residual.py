"""Bounded release references and episodic search for experiment seven."""

from dataclasses import asdict, dataclass
from math import isfinite
from random import Random
from statistics import mean


@dataclass(frozen=True)
class Residual:
    """Left and right offsets from the experiment-six r29 release reference."""

    index_offset: tuple[float, float] = (0.0, 0.0)
    wrist_offset_m: tuple[float, float] = (0.0, 0.0)
    advance_limit_m: float | None = None

    def __post_init__(self):
        if len(self.index_offset) != 2 or not all(-0.15 <= value <= 0.0 for value in self.index_offset):
            raise ValueError("Left and right index offsets must be in [-0.15, 0]")
        if len(self.wrist_offset_m) != 2 or not all(0.0 <= value <= 0.007 for value in self.wrist_offset_m):
            raise ValueError("Left and right wrist offsets must be in [0, 0.007] metres")
        if self.advance_limit_m is not None and not 0.040 <= self.advance_limit_m <= 0.048:
            raise ValueError("Advance limit must be in [0.040, 0.048] metres or None")

    @property
    def index_fractions(self):
        return tuple(round(0.45 + value, 6) for value in self.index_offset)

    @property
    def wrist_retreat_m(self):
        return tuple(round(0.005 + value, 6) for value in self.wrist_offset_m)

    def summary(self):
        return dict(asdict(self), index_fractions=self.index_fractions, wrist_retreat_m=self.wrist_retreat_m)


ACTIONS = {
    "zero": Residual(),
    "cutoff_44mm": Residual(advance_limit_m=0.044),
    "cutoff_48mm": Residual(advance_limit_m=0.048),
    "left_combined": Residual((-0.15, 0.0), (0.007, 0.0)),
    "both_backoff": Residual(wrist_offset_m=(0.007, 0.007)),
    "both_combined": Residual((-0.15, -0.15), (0.004, 0.004)),
    "both_index": Residual(index_offset=(-0.15, -0.15)),
    "left_backoff": Residual(wrist_offset_m=(0.007, 0.0)),
    "left_index": Residual(index_offset=(-0.15, 0.0)),
    "right_combined": Residual((0.0, -0.15), (0.0, 0.007)),
}


class RolloutSearch:
    """Successive halving with the zero arm retained on every development case.

    Each round uses one case and compares its arms on the same PhysX reset.
    Observed returns determine which arms proceed to the next case. The final
    choice uses only complete rounds and breaks exact ties in favour of zero.
    The caller supplies its episode return and runs the frozen choice on a
    separate set of evaluation cases.
    """

    def __init__(self, case_names, action_names=ACTIONS, *, seed=None):
        self.case_names = tuple(case_names)
        self.action_names = tuple(action_names)
        if not self.case_names or len(set(self.case_names)) != len(self.case_names):
            raise ValueError("Provide at least one distinct development case")
        if (not self.action_names or self.action_names[0] != "zero"
                or len(set(self.action_names)) != len(self.action_names)
                or set(self.action_names) - ACTIONS.keys()):
            raise ValueError("Provide distinct known actions starting with zero")
        tie_order = list(self.action_names[1:])
        if seed is not None:
            Random(seed).shuffle(tie_order)
        self.seed = seed
        self._tie_order = {name: i for i, name in enumerate(("zero", *tie_order))}
        self._case_index = 0
        self._active = self.action_names
        self._scores = {}
        self._rounds = []

    def next_trial(self):
        """Return the next (action name, case name), or None when done."""
        if self._case_index == len(self.case_names):
            return None
        case = self.case_names[self._case_index]
        action = next(name for name in self._active if (name, case) not in self._scores)
        return action, case

    def _rank(self, means):
        return sorted(means, key=lambda name: (-means[name], self._tie_order[name]))

    def observe(self, action_name, case_name, score):
        """Record the finite, higher-is-better return from the requested trial."""
        key = (action_name, case_name)
        if self.next_trial() != key:
            raise ValueError(f"Unexpected rollout result: {key}")
        score = float(score)
        if not isfinite(score):
            raise ValueError("Rollout return must be finite")
        self._scores[key] = score
        if any((action, case_name) not in self._scores for action in self._active):
            return
        completed_cases = self.case_names[:self._case_index + 1]
        means = {name: mean(self._scores[name, case] for case in completed_cases) for name in self._active}
        self._rounds.append({"case": case_name, "mean_return": means})
        self._case_index += 1
        challengers = [name for name in self._rank(means) if name != "zero"]
        self._active = ("zero", *challengers[:(len(challengers) + 1) // 2])

    def best_action(self):
        """Return the leader on the common cases in the last completed round."""
        if not self._rounds:
            raise RuntimeError("No fully paired development round")
        return self._rank(self._rounds[-1]["mean_return"])[0]

    def summary(self):
        """Return trial provenance suitable for JSON serialization."""
        selected = self.best_action() if self._rounds else None
        return {
            "method": "episodic successive halving on common development cases",
            "development_cases": self.case_names,
            "tie_break_seed": self.seed,
            "actions": {name: ACTIONS[name].summary() for name in self.action_names},
            "rollouts": [dict(action=action, case=case, score=score)
                         for (action, case), score in self._scores.items()],
            "rounds": self._rounds,
            "selected_action": selected,
        }
