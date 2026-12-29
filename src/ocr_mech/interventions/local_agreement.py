"""Compare matched local evidence on one frozen set of proposed transcriptions."""

from __future__ import annotations

import math
from typing import NamedTuple


class Trial(NamedTuple):
    """Candidate coordinates contain no answers, image IDs or scores against a reference."""

    pred: str
    step: float
    full: float
    cover: float | None
    near: float
    far: float
    blank: float
    shift_drop: float
    letter_a: float
    letter_b: float

    def evaluate(self):
        if (
            not isinstance(self.pred, str)
            or not self.pred
            or any(x is None or not math.isfinite(x) for x in (*self[1:3], *self[4:]))
            or (self.cover is not None and not math.isfinite(self.cover))
        ):
            raise ValueError("Expected finite local comparisons")
        # Keep the previous visible-prefix fallback and its original units.
        prior = self.cover if self.cover is not None else self.full
        midpoint = (self.letter_a + self.letter_b) / 2
        separated = self.letter_b - self.letter_a >= 6
        calibrated = self.near - midpoint
        remote, empty = self.near - self.far, self.near - self.blank
        corrected = min(calibrated, remote, empty)
        localized = self.shift_drop >= 0
        trusted = separated and localized

        def joint(value, valid=trusted, original=prior):
            if valid and value >= 2.5:
                return original + 0.6 * min(8.0, value)

        return dict(
            cover=prior,
            strict=joint(corrected),
            no_render=joint(min(remote, empty), localized),
            no_midpoint=joint(min(remote, empty)),
            no_separation=joint(corrected, localized),
            no_shift=joint(corrected, separated),
            no_far=joint(min(calibrated, empty)),
            no_blank=joint(min(calibrated, remote)),
            no_context=joint(corrected, original=0.0),
            full=joint(corrected, original=self.full),
            first=joint(corrected, original=self.step),
            far_only=joint(remote, localized),
            blank_only=joint(empty, localized),
        )


METHODS = (
    "cover", "strict", "no_render", "no_midpoint", "no_separation", "no_shift",
    "no_far", "no_blank", "no_context", "full", "first", "far_only", "blank_only",
)


def choices(original, proposals):
    """At most one different complete transcript per rule. Earlier proposals win ties."""
    seen = {original}
    best = {k: 0.0 if k == "cover" else math.log(4) for k in METHODS}
    result = dict.fromkeys(METHODS, original)
    for trial in proposals:
        if trial.pred in seen:
            raise ValueError("Repeated proposal")
        seen.add(trial.pred)
        for rule, score in trial.evaluate().items():
            if score is not None and score > best[rule]:
                best[rule] = score
                result[rule] = trial.pred
    return result
