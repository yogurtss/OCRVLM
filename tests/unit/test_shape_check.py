from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from ocr_mech.metrics import letter_geometry as geometry

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import audit_letter_geometry as audit
import benchmark_shape_check as bench
import read_shape_check as app


BANK = dict(i=(28, -70, -60, -46, 0), l=(28, -70, 0), n=(50, -46, 0),
            m=(78, -46, 0), e=(44, -46, 1), c=(44, -46, 1))


def change(old="e", new="c", index=1, *, best=.995, native=.87, supports=2):
    return dict(old=old, new=new, index=index, best=best, native=native,
                supports=supports, other_letters=3, box=[0, 1, 22, 8])


def test_equal_extent_misses_disconnected_ink():
    assert geometry.compare(BANK, "i", "l") == dict(width=True, height=True, runs=False, shape=False)
    assert geometry.compare(BANK, "n", "m") == dict(width=False, height=True, runs=True, shape=False)
    assert geometry.compare(BANK, "e", "c")["shape"]
    assert geometry.compare(dict(BANK, s=(34., -36, 1)), "e", "s")["shape"]
    with pytest.raises(ValueError):
        geometry.compare(dict(BANK, i=(28, -70, -60, -46)), "i", "n")


def test_reject_weak_and_misaligned_references_before_testing_geometry():
    offers = [change(), change("m", "n"), change("i", "l"), change(supports=1), change(native=.994)]
    q = audit.selections({"offers": offers}, [BANK])
    assert q["matched"] == offers[:3]
    assert q["shape"] == app.supported(BANK, offers) == [offers[0]]
    assert len(q["peers_shape"]) == 3 and q["width"] == [offers[0], offers[2]]


def test_equal_budget_per_fold_never_uses_target_or_dataset():
    a, b, c = change(best=.99, native=.95), change("i", "l", best=.998, native=.997), change(best=.98)
    options = {"x": dict(shape=[a], matched=[a, b]), "y": dict(shape=[], matched=[c])}
    audit.budget(options)
    assert options["x"]["best"] == [b] and options["y"]["best"] == []
    assert options["y"]["relative"] == [c] and options["x"]["relative"] == []
    with pytest.raises(ValueError):
        audit.budget({"x": dict(shape=[a], matched=[])})


def test_nonparagraph_must_be_exact_and_a_line_needs_its_own_baseline():
    row = dict(pred="abc", prior_text="abc", pp6_forwards=3)
    out = bench.fields(row, "line", "ab")
    assert out == dict(original="ab", pred="abc", checked="abc", pp6=3, edits=[])
    with pytest.raises(ValueError):
        bench.fields(row, "line", None)
    with pytest.raises(ValueError):
        bench.fields(dict(row, original="abc", pred="xyz"), "formula", None)
    item = dict(pred="lctter", prior_text="letter", original="letters", pp6_forwards=2,
                letters=dict(before="letter", pred="lctter", edits=[change()]))
    assert bench.fields(item, "paragraph", None)["edits"][0]["start"] == 1
    with pytest.raises(ValueError):
        bench.fields(dict(item, prior_text="letters"), "paragraph", None)
    with pytest.raises(ValueError):
        bench.fields(dict(item, letters=dict(item["letters"], edits=[])), "paragraph", None)


def test_nonparagraph_does_not_invoke_a_typeface(monkeypatch):
    fake = dict(pred="abc", method="grid_fields", requested="checked", pp6_forwards=2)
    monkeypatch.setattr(app, "CheckedReader", lambda *_: SimpleNamespace(read=lambda _: fake))
    reader = app.ShapeReader({}, "paddle18", "line", "cpu")
    assert reader.read("a") == dict(fake, requested="shape_checked", prior_text=fake["pred"])
    with pytest.raises(ValueError):
        app.ShapeReader({}, "paddle18", "line", "cpu", single=True)
    with pytest.raises(ValueError):
        app.ShapeReader({}, "paddle18", "paragraph", "cpu")


def test_only_shape_compatible_matches_are_applied(monkeypatch):
    item = dict(offers=[change(), change("m", "n", index=4)], sites=24,
                results={"matched": dict(pred="lcttnr")})
    monkeypatch.setattr(app.match, "examine", lambda *_: item)
    tok = SimpleNamespace(encode=lambda s, **_: list(s), decode=lambda ids, **_: "".join(ids))
    out = app.check(Image.new("RGB", (100, 17)), "lettmr", tok, 80, None, BANK)
    assert out["pred"] == "lcttmr" and out["edits"] == [change()]
    assert out["matched"] == "lcttnr" and out["offered"] == 2
