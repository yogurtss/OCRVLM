from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from ocr_mech.metrics import paragraph_fonts as q
from ocr_mech.metrics.glyph_neighbors import Site

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_paragraph_font as audit
import read_paragraph_font as app


def votes(count=12, value=.85, where=1):
    v = np.zeros(9)
    v[where] = value*count
    return count, v


def test_font_change_has_to_survive_every_spelling_exclusion():
    reference = dict(alpha=votes(), beta=votes())
    rival = dict(alpha=votes(value=.99), beta=votes(value=.83))
    full = {q.REFERENCE: reference, "other": rival}
    result = q.choose(*q.scores(full))
    assert result["pooled"] == "other" and result["stable"] == q.REFERENCE
    assert result["dissent"] == 1 and not result["assured"]
    rival["beta"] = votes(value=.95)
    result = q.choose(*q.scores(full))
    assert result["pooled"] == result["stable"] == "other" and result["assured"]


def test_size_is_shared_but_refit_after_exclusion():
    a = dict(red=votes(where=3), blue=votes(value=.95, where=4))
    b = dict(red=votes(value=.72), blue=votes(value=.72))
    names, points, n = q.scores({q.REFERENCE: a, "other": b})
    assert points[0, 0] == pytest.approx(12*.95) and n[0, 0] == 24
    assert np.allclose(sorted(points[1:, 0]), [12*.85, 12*.95])
    assert q.choose(names, points, n)["dissent"] == 2


def test_ties_and_weak_support_abstain_and_missing_words_contribute_nothing():
    for records in [
        {q.REFERENCE: {}, "other": {}},
        {q.REFERENCE: {"one": votes()}, "other": {"one": votes()}},
        {q.REFERENCE: {}, "other": {"one": votes(), "two": votes(count=9)}},
    ]:
        result = q.choose(*q.scores(records))
        assert result["stable"] == q.REFERENCE and not result["assured"]
    _, points, counts = q.scores({q.REFERENCE: {}, "other": dict(k=votes())})
    assert points[0, 0] == 0 and counts[1, 1] == 0


def test_blindly_removing_a_group_of_faces_cannot_reintroduce_them():
    entries = {
        face: dict(a=votes(value=.99 if face in app.EXCLUDE else .8),
                   b=votes(value=.99 if face in app.EXCLUDE else .8)) for face in q.FACES
    }
    entries["cour.ttf"] = dict(a=votes(value=.90), b=votes(value=.90))
    out = q.choose(*q.scores(entries), omit=app.EXCLUDE)
    assert out["stable"] == "cour.ttf" and all(k not in out["sums"] for k in app.EXCLUDE)
    for omit in [(q.REFERENCE,), ("unknown",), q.FACES[1:]]:
        with pytest.raises(ValueError):
            q.choose(*q.scores(entries), omit=omit)


def test_only_the_transcribed_letter_contributes_and_repetitions_leave_together(monkeypatch):
    sites = [Site(i, "echo", "echo", "e", 1., 3, (0, 0, 5, 3)) for i in range(12)]
    monkeypatch.setattr(q.glyph_neighbors, "sites", lambda *a: (sites, 12))
    monkeypatch.setattr(q.letter_templates, "sample", lambda *a: np.tile([[.4, .1], [.1, .65]], (12, 1, 1)))
    values = np.ones((9, 26, 2))
    values[:, 4, 0] = 0
    bank = SimpleNamespace(advances=None, templates=values)
    support = q.by_word(None, "echo", bank)
    n, v = support["echo"]
    assert n == 12 and np.allclose(v, 12*.65)
    assert not q.choose(*q.scores({q.REFERENCE: {}, "other": support}))["assured"]


def test_vote_vectors_must_be_physical():
    for value in [np.nan, 2.]:
        with pytest.raises(ValueError):
            q.scores({q.REFERENCE: {}, "other": {"word": votes(value=value)}})


def test_excluded_comparisons_cannot_adjust_main_answer(monkeypatch):
    obj = object.__new__(app.FontCheck)
    obj.banks = dict.fromkeys(q.FACES)
    obj.engines = {k: SimpleNamespace(review=lambda im, s, k=k: k) for k in q.FACES}
    stub = {k: dict(a=votes(value=.99 if k == "georgia.ttf" else .8),
                    b=votes(value=.99 if k == "georgia.ttf" else .8)) for k in q.FACES}
    monkeypatch.setattr(q, "estimate", lambda *a: q.scores(stub))
    im = Image.new("RGB", (10, 10))
    x = obj.review(im, "")
    y = obj.review(im, "", controls=True)
    assert app.result(x, "stable") == app.result(y, "stable") == "georgia.ttf"
    assert app.result(y, "masked") == q.REFERENCE


def test_real_paragraph_audit_keeps_first_step_and_checks_later_edits():
    a = dict(index=0, old="a", new="e")
    b = dict(index=2, old="o", new="c")
    entry = dict(source="ato", pred="etc", geometry_edits=[b], edits=[a], refused=False)
    assert audit.combine(entry)["edits"] == [a, b]
    for bad in [dict(entry, pred="etc."), dict(entry, edits=[a, b]), dict(entry, geometry_edits=[])]:
        with pytest.raises(ValueError):
            audit.combine(bad)
