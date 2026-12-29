from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_registered_mini as suite
import profile_registered as timing


def test_non_paragraph_retains_each_stage():
    case = SimpleNamespace(kind="table")
    results = suite.review(case, {"original":"A", "pred":"B"}, None, None)
    assert results == dict(single=dict.fromkeys(suite.STAGES, "A"),
                           combined=dict.fromkeys(suite.STAGES, "B"))


def test_two_starts_share_only_the_same_ocr_string(monkeypatch, tmp_path):
    seen = []

    def fake_check(image, source, original, registered):
        assert image.size == (17, 18)
        seen.append(source)
        return {"source": source, "pred": source[::-1]}

    monkeypatch.setattr(suite, "check", fake_check)
    path = tmp_path/"crop.png"
    Image.new("RGB", (17, 18)).save(path)
    case = SimpleNamespace(kind="paragraph", path=path)
    raw = dict(original="one", pred="one")
    data = suite.review(case, raw, None, None)
    assert seen == ["one"] and data["combined"] == data["single"]
    raw["pred"] = "two"
    data = suite.review(case, raw, None, None)
    assert seen == ["one", "one", "two"]
    assert data["combined"]["pred"] == "owt"
    assert data["single"]["pred"] == "eno"


def test_profile_measures_whole_registration_and_detects_drift():
    jobs = [("a", "g", SimpleNamespace(key="x")), ("b", "h", SimpleNamespace(key="y"))]
    record = {"single": dict(source="one", advance="a", pred="b"),
              "combined": dict(source="two", advance="c", pred="d")}
    reference = timing.expected(jobs, {case.key:record for _, _, case in jobs})
    h = timing.timing.prior.bench.direct.fingerprint
    assert reference["x","original"] == dict(native=h("one"), source=h("one"), before=h("a"), final=h("b"))
    assert reference["x","checked"] == dict(native=h("one"), source=h("two"), before=h("c"), final=h("d"))
    logs = [dict(base=arm, key=key, repeat=i, start_s=2., earlier_s=.2, registration_s=.8,
                 calls=int(arm=="checked"), **target)
            for (key, arm), target in reference.items() for i in (0, 1)]
    outputs = list(timing.summarize(jobs, logs, reference))
    assert len(outputs) == 6 and all(t["drift"] == 0 for t in outputs)
    assert all(t["ratio"] == 1.5 and t["registration_s"] == pytest.approx(.8) for t in outputs)
    logs[-1]["final"] = h("wrong")
    assert list(timing.summarize(jobs, logs, reference))[-1]["drift"] == 1
    with pytest.raises(ValueError):
        list(timing.summarize(jobs, logs[1:], reference))
