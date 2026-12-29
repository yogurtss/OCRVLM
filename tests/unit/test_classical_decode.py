import re
from types import SimpleNamespace

import numpy as np
import pytest

from ocr_mech.data.glyph_strips import between_words
from ocr_mech.experiments import classical_continue
from ocr_mech.interventions import ink_candidates, visual_decode, word_branches
from ocr_mech.metrics import classical_trial


def matched(word, proposal, pos):
    option = {
        "new": proposal,
        "ink": 0.99,
        "ink_gain": 1.0,
        "edge_gain": 1.0,
        "beta": 1.0,
        "cost": 0.08,
        "gain": 0.05,
        "width_error": 0.0,
    }
    return {
        "word": word,
        "options": [option],
        "start": pos,
        "width_error": 0.0,
        "box": [0, 0, 10, 5],
    }


def context():
    return SimpleNamespace(
        tok=SimpleNamespace(decode=lambda ids, **kwargs: "".join(ids)),
        encode=list,
        prepare=lambda *args: None,
        continue_from=lambda batch, ids, limit: "".join(ids) + " then again",
    )


def support(blank=-6.0):
    return {"native": -3.0, "away": -3.0, "blank": blank, "ranks": [1, 2]}


DRAFT = {"pred": "walk along", "truncated": False}
OBS = {"words": [matched("walk", "walks", 0), matched("along", "alng", 5)]}


def test_history_and_length_changes():
    seen = []

    def replay(left, edit, tail):
        seen.append((left, tail))
        return support()

    out = visual_decode.search(context(), None, DRAFT, OBS, mode="sequential", replay=replay)
    assert out["pred"] == "walks alng"
    assert seen == [("", " along"), ("walks ", "")]
    assert visual_decode.search(context(), None, DRAFT, OBS, limit=10, mode="pool")["refused"]
    for bad in (dict(DRAFT, truncated=True), dict(DRAFT, pred="\ufffd")):
        assert visual_decode.search(context(), None, bad, OBS)["pred"] == bad["pred"]
    edits = out["edits"]
    assert visual_decode.extend_support("walk along", "walk aiong", edits) == edits[:1]
    with pytest.raises(ValueError):
        ink_candidates.apply("bad along", edits)
    with pytest.raises(ValueError):
        ink_candidates.apply(DRAFT["pred"], edits[::-1])


def test_shared_candidate_masks_and_rank_controls():
    first = ink_candidates.choose(OBS, "pool")[0]
    assert visual_decode.accepts(first, support())
    for name in ["lm", "no_mask", "distant"]:
        assert not visual_decode.accepts(first, support(), name)
    assert not visual_decode.accepts(first, dict(support(), away=-9.0))
    assert not visual_decode.accepts(first, dict(support(), ranks=[1, 33]))
    assert not visual_decode.accepts(first, {"skipped": "outside"})
    assert not visual_decode.accepts(dict(first, beta=-1.0), support())


def test_free_generation_updates_prefix_and_preserves_no_ops(monkeypatch):
    def altered(ctx, image, history, edit, tail, limit):
        assert history == "walks "
        return support(0.0)

    monkeypatch.setattr(word_branches, "compare", altered)
    out = classical_continue.compare_histories(
        context(), None, DRAFT, OBS, 32, lambda *a: support()
    )
    assert out["texts"] == {
        "guided": "walks alng",
        "sequential": "walks along",
        "first": "walks along",
        "resume_old": "walk then again",
        "resume_new": "walks then again",
    }
    empty = classical_continue.compare_histories(
        context(), None, DRAFT, OBS, 32, lambda *a: support(0.0)
    )
    assert set(empty["texts"].values()) == {DRAFT["pred"]}


def test_recovered_region_must_be_single_isolated_word_on_same_line():
    a = np.full((15, 45, 3), 255, np.uint8)
    a[2:7, 12:25] = 0

    def regions(text="one missing two", base=9):
        words = list(re.finditer(r"\S+", text))
        pairs = [(words[0], (0, 0, 10, 10, 9)), (words[-1], (30, 0, 40, 10, base))]
        return [(s[0], box) for s, box in between_words(a, text, pairs, 12)]

    assert regions() == [("missing", (12, 0, 25, 10, 9))]
    assert not regions("one two")
    assert not regions("one more than two")
    assert not regions(base=8)
    a[:, 16:22] = 255
    assert not regions()


def test_clustered_primary_tests_keep_ties_and_require_all_replicates():
    observations = []
    for i in range(48):
        for j in range(16):
            row = {"sample_id": f"{i}-{j}", "group_id": str(i), "split": "transfer"}
            stats = {name: {"errors": int(i < 4)} for name in classical_trial.PRIMARY}
            stats["guided"] = {"chars": 100, "errors": 0}
            observations.append((row, stats))
    data = dict.fromkeys(classical_trial.MODELS, observations)
    results = classical_trial.primary_tests(data, draws=200)
    assert len(results) == 14
    for r in results:
        assert r["wins"] == 4 and r["losses"] == 0 and r["saved"] == 64
        assert r["p"] == 0.125 and r["p_holm"] == 1
    observations.pop()
    with pytest.raises(ValueError):
        classical_trial.primary_tests(data)
