from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ocr_mech.metrics import letter_veto as rules

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_verified_font as app


def record(before, after):
    edits = [dict(index=i, old=a, new=b, box=[0, 0, 8, 8])
             for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    return dict(source=before, pred=after, geometry_edits=[], edits=edits)


def test_no_overwriting_or_partial_switches_to_another_reader():
    src = "free free free"
    fixed = record(src, "frec free free")
    variant = record(src, "frce frcc frce")
    change, = rules.additions(src, fixed, variant)
    assert change == dict(index=12, old="e", new="c", box=[0, 0, 8, 8])
    variant["edits"].clear()
    with pytest.raises(ValueError):
        rules.additions(src, fixed, variant)


def test_the_nearest_other_word_does_not_vote_twice():
    points = [SimpleNamespace(index=i, word=w, symbol=s) for i, (w, s) in enumerate([
        ("see", "e"), ("see", "e"), ("let", "e"), ("let", "e"),
        ("need", "e"), ("nice", "c"),
    ])]
    similarities = np.array([1., 1., .998, .995, .981, .99])
    first = rules.support(points, similarities, 0)
    assert first["witnesses"] == [2] and first["rivals"] == .99
    similarities[-1] = .97
    assert rules.support(points, similarities, 0)["witnesses"] == [2, 4]
    similarities[4] = .98
    assert rules.support(points, similarities, 0)["witnesses"] == [2]
    similarities[5] = .998
    assert not rules.support(points, similarities, 0)["witnesses"]


def test_weak_geometry_or_two_witnesses_can_each_block_the_change():
    note = dict(witnesses=[1], word=dict(best=.94, width_gain=.01, gain=.03))
    assert rules.accept(note, "veto") and not rules.accept(note, "one")
    two = dict(note, witnesses=[1, 6])
    assert rules.accept(two, "word_only") and not rules.accept(two, "veto")
    weak = dict(note, word=dict(best=.94, width_gain=0, gain=.03))
    assert not rules.accept(weak, "veto")
    assert all(rules.accept(weak, k) for k in ("old_only", "free_width", "unchecked"))
    with pytest.raises(ValueError):
        rules.accept(note, "edit")


def test_no_observation_needed_when_fonts_match():
    src = "twelve friends"
    one = record(src, "twelvc friends")
    evidence = dict(choices=dict(stable="times.ttf"), answers={"times.ttf": one})
    row = app.verify(None, src, evidence, {"times.ttf": None}, None, 512)
    assert row["before"] == row["results"]["veto"]["pred"] == one["pred"]
    assert row["notes"]["times.ttf"] == []


def test_unencodable_new_changes_retain_the_fixed_correction(monkeypatch):
    src = "free free"
    first = record(src, "frec free")
    second = record(src, "free frec")
    check = dict(choices=dict(stable="arial.ttf"), answers={"times.ttf": first, "arial.ttf": second})
    fake = SimpleNamespace(encode=lambda *a, **kw: [12, 5])
    note = dict(second["edits"][0], witnesses=[], word=dict(best=.99, width_gain=.02, gain=.02))
    monkeypatch.setattr(rules, "observe", lambda *a: [note])
    q = app.verify(None, src, check, {"arial.ttf": None}, fake, 2)
    assert q["results"]["veto"]["refused"] and q["results"]["veto"]["pred"] == first["pred"]
