from copy import deepcopy
from itertools import product

import numpy as np
from PIL import ImageFont
import pytest

from ocr_mech.metrics import print_transfer as trial


ROW = dict(normal="jacket", altered="jaeket", line="My blue {} hung beside the door.",
           middle="The house was cold after sunset.", last="I chose a warmer {} for the trip.", control="coat")


def documents(r):
    return {(k, m): trial.transcript(r, k, "blank" if m == "mirror" else m)
            for k in trial.FORMS for m in trial.MODES}


def test_intrusion_moves_only_the_second_site():
    pages, pitch, spans = trial.render(ROW, ImageFont.load_default(size=72))
    assert len(pages) == 12
    top = np.asarray(pages["O", "repeat_X"])
    bottom = np.asarray(pages["O", "repeat_O"])
    assert np.array_equal(top[:4*pitch], bottom[:4*pitch])
    pages["X", "mirror"].putpixel((1, 2), (0, 0, 0))
    with pytest.raises(ValueError):
        trial.verify(pages, pitch, spans)


def test_perfect_words_and_reflected_context_denominator():
    scores, c = trial.outcomes(ROW, documents(ROW))
    assert c["swap"] == c["all_four"] == 1
    assert c["earlier_OX"] == c["earlier_XO"] == 0
    assert sum(t["assessed"] for t in scores.values()) == 10
    assert scores["mirror"]["chars"] == scores["mirror"]["perfect"] == 0
    assert all(t["track"] == 1 and t["edits"] == 0 for t in scores.values())


def test_following_the_second_position_at_the_wrong_place():
    data = documents(ROW)
    for k, h in product("OX", repeat=2):
        data[k, "repeat_"+h] = data[h, "repeat_"+h]
    scores, c = trial.outcomes(ROW, data)
    assert c["swap"] == c["all_four"] == 0
    assert c["earlier_OX"] == 2 and c["earlier_XO"] == 0
    assert scores["repeat_O"]["both_normal"] == scores["repeat_X"]["both_altered"] == 1
    assert scores["repeat_O"]["edits"] == scores["repeat_X"]["edits"] == 1


def test_ambiguous_words_and_unreadable_context():
    with pytest.raises(ValueError):
        trial.check(dict(ROW, last=ROW["line"]))
    with pytest.raises(ValueError):
        trial.transcript(ROW, "O", "mirror")
    texts = documents(ROW)
    texts["X", "other"] += " My blue jaeket hung beside the door."
    scores, _ = trial.outcomes(ROW, texts)
    assert scores["other"]["missing"] == 1 and scores["other"]["track"] == 0
    del texts["X", "other"]
    with pytest.raises(ValueError):
        trial.outcomes(ROW, texts)


def test_use_one_sign_per_sentence_not_per_view_or_font():
    scores, c = trial.outcomes(ROW, documents(ROW))
    totals = {s: deepcopy(scores) for s in trial.STAGES}
    totals["raw"]["tight"]["track"] = 0
    trials = [(i, totals, dict.fromkeys(trial.STAGES, c)) for i in range(24) for _ in range(2)]
    tests = list(trial.tests(trials, "toy"))
    assert len(tests) == 12
    assert tests[0]["wins"] == 24 and tests[0]["net"] == 48 and tests[0]["exact"] == 2**-23
    with pytest.raises(ValueError):
        list(trial.tests(trials[2:], "toy"))
