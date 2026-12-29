from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from ocr_mech.data.faithful_words import matched_words, letter_index
from ocr_mech.interventions.word_views import word_views, proposals, options, one_edit
from ocr_mech.interventions.word_check import letter_box, occlusions, decisions, path_scores
from ocr_mech.metrics.word_regions import resolve, explain


def test_visibility_changes_only_one_cell():
    a, b, box = matched_words("poper", "paper")
    assert letter_index("poper", "paper") == 1
    assert letter_index("abc", "abcd") is None
    assert letter_index("poper", "upper") is None
    assert a.size == b.size and a.tobytes() != b.tobytes()
    x = occlusions(a, box, (255,) * 3)
    y = occlusions(b, box, (255,) * 3)
    assert x[1].tobytes() == y[1].tobytes() and x[2].tobytes() != y[2].tobytes()
    assert x[3].tobytes() == y[3].tobytes()
    rect, _ = letter_box(a, 5, 1)
    assert 0 < rect[0] < rect[2] < a.width
    with pytest.raises(ValueError):
        matched_words("abc", "abc")


def test_no_ink_changes_across_permutations():
    im = Image.new("RGB", (63, 13), "white")
    for k in range(6):
        im.paste("black", (10 * k + 3, 2, 10 * k + 7, 11))
    views, info = word_views(im)
    assert len(set(v.size for v in views.values())) == 1 and len(views) == 6

    def ink(x):
        return int(np.sum(255 - np.array(x)))

    for k in ("padded", "gap", "reverse", "spaced"):
        assert ink(im) == ink(views[k])
    assert ink(im) == ink(views["left"]) + ink(views["right"])
    mid, g = info["middle"], info["gap"]
    rev = views["reverse"]
    restored = np.concatenate(
        [np.asarray(rev)[:, im.width - mid + g :], np.asarray(rev)[:, : im.width - mid]], axis=1
    )
    assert np.array_equal(restored, np.asarray(im))


def test_votes_and_no_marked_box_leakage():
    words = dict(
        raw="paper",
        reverse="per po",
        gap="po per",
        padded="paper",
        left="po",
        right="per",
        spaced="p o p e r",
    )
    readings = {k: dict(pred=v, truncated=False) for k, v in words.items()}
    choices = options(proposals(readings))
    assert choices["single_vote"] == "poper"
    assert one_edit("a", "b") == 0 and one_edit("x1", "x2") is None
    choices["ctc_single"] = "poper"
    trial = dict(
        readings=readings, candidates=choices, checks={"poper": dict(scores=[-1, -6, -2, 1])}
    )
    result = resolve(trial)
    assert result["native_localized"] == "poper" and result["single_vote_direct"] == "paper"
    trial["checks"]["poper"]["annotated"] = True
    with pytest.raises(ValueError, match="labelled"):
        resolve(trial)
    assert not decisions([-1, -6, -2, 1])["remote"]


def test_marginal_termination_at_each_candidate_length():
    ctx = SimpleNamespace(
        eos={2, 3},
        extend=lambda *args: {},
        lm=lambda **kw: SimpleNamespace(last_hidden_state=torch.zeros((4, 5, 4))),
        head=lambda h: h,
    )
    a, b = path_scores(ctx, None, [[1, 0], [1]])
    assert a.shape == (2, 3) and b.shape == (2, 2)
    assert a[0, -1] == b[0, -1] == pytest.approx(np.log(0.5))
    assert a[0, 1] == pytest.approx(np.log(0.25))


def test_paired_prompts_score_ignores_unscored_rows():
    rows = [
        dict(kind=k, gt=x, alternative=y, meta=dict(pair="id"), group_id="g")
        for k, x, y in (("changed", "poper", "paper"), ("regular", "paper", "poper"))
    ]
    records = [
        {
            key: dict(
                annotated=key == "exact", scores=[v, 0, v, 0], first=[v * 2, 0, v * 2, 0], common=0
            )
            for key in ("estimated", "exact")
        }
        for v in (2, -1)
    ]
    out = {
        r["test"]: r["mean"]
        for r in explain(rows, records)
        if r["kind"] == "pair" and r["score"] == "scores"
    }
    assert out["response"] == 3 and out["paired_correct"] == 1 and out["hidden_response"] == 0
