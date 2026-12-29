"""A split between characters can change token paths without moving the glyph under test."""

import numpy as np
import pytest

from ocr_mech.data.word_spacing import examples, render, VIEWS
from ocr_mech.metrics.word_spacing import aggregate, stratum
from ocr_mech.tracing.word_spacing import encode


@pytest.mark.parametrize("a,b", [("boatt", "coatt"), ("mista", "mists")])
def test_gap_conserves_cell(a, b):
    try:
        panels, info = render(a, b)
    except OSError:
        pytest.skip("Local test requires DejaVu Serif")
    x, y = info["cell"]
    for state in ("changed", "regular", "hidden"):
        crops = [np.asarray(panels[state, k])[:, x:y] for k in VIEWS]
        assert all(np.array_equal(c, crops[0]) for c in crops)
    assert np.all(np.asarray(panels["hidden", "inner"])[:, x:y] == 255)
    assert not np.array_equal(
        np.asarray(panels["changed", "outer"])[:, x:y],
        np.asarray(panels["regular", "outer"])[:, x:y],
    )


class Tokenizer:
    def encode(self, s):
        return [s]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(ids)

    @property
    def tok(self):
        return self


def test_spelling_identity_and_paired_metrics():
    old, new = [encode(Tokenizer(), s, 2, True) for s in ("coat", "boat")]
    assert old["literal"] == ["coat"] and old["space"] == ["co at"]
    assert old["boundary"] == ["co", "at"]
    scores = dict(total=[-1, 3, 2, -4, -3, -2, -2, 0, 0], first=[-1, 3, 2, -4, -3, -2, -2, 0, 0])
    entry = dict(
        old=old,
        new=new,
        info={"split": 2, "left": True},
        free=[
            dict(pred=s, truncated=False)
            for s in ["coat", "bo at", "bo", "coat", "coat", "co", "", "", ""]
        ],
        scores={k: scores for k in old},
    )
    assert stratum(entry) == 2
    rows = list(aggregate([("a", "boat", "coat", entry)]))

    def get(metric, path):
        return next(
            x["mean"]
            for x in rows
            if x["measure"] == metric
            and x["path"] == path
            and x["paths_changed"] == "all"
            and x["view"] == "inner_minus_outer"
        )

    assert get("both", "greedy") == 1
    assert get("response", "literal_total") == 3
    assert get("both", "boundary_minus_literal_total") == 0
    with pytest.raises(ValueError):
        list(examples([dict(kind="changed", meta={"pair": "test"})]))
