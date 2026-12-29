from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import probe_word_fallback as policy


def read(text, at_limit=False):
    return dict(pred=text, truncated=at_limit)


def old(aux="lost", first="last", gap="last"):
    return dict(raw=read(first), auxiliary=aux, gap=read(gap) if gap is not None else None)


def test_fallback_only_after_an_eligible_failure():
    previous = old()
    assert policy.needs_second(previous)
    views = {"frame": read("lo st"), "padded": read("lost", True), "spaced": read("LoSt")}
    outputs = policy.choices(previous, views)
    assert outputs["frame"] == "lost"
    assert {outputs[k] for k in ("spaced", "gap_once", "padded")} == {"last"}
    with pytest.raises(ValueError, match="unexpected"):
        policy.choices(previous, None)
    with pytest.raises(ValueError, match="initial gap"):
        policy.needs_second(old(gap=None))
    for row, expected in [(old(gap="lost"), "lost"), (old(aux="wxyz", gap=None), "last"),
                          (old(aux="Last", gap=None), "last"), (old(aux="17", first="11"), "11")]:
        assert not policy.needs_second(row)
        assert policy.choices(row, None)["frame"] == expected
        with pytest.raises(ValueError, match="unexpected"):
            policy.choices(row, views)


def test_image_only_calls_the_extra_model_view_at_most_once(monkeypatch):
    image = Image.new("RGB", (40, 10), "white")
    calls = []

    def greedy(batch, limit):
        calls.append((batch.size, limit))
        yield read("last")

    def extra(ctx, im, controls):
        assert im is image and not controls
        calls.append("frame")
        return dict(frame=read("lost"))

    def gap(ctx, im):
        calls.append("gap")
        return read("last")

    monkeypatch.setattr(policy.word_literal, "read_gap", gap)
    monkeypatch.setattr(policy, "observe", extra)
    ctx = SimpleNamespace(greedy=greedy, prepare=lambda images, task: images[0])
    aux = SimpleNamespace(read=lambda im: ("lost", None))
    assert policy.transcribe(ctx, aux, image) == "lost"
    assert calls == [((40, 10), 48), "gap", "frame"]
    calls.clear()
    aux.read = lambda im: ("last", None)
    assert policy.transcribe(ctx, aux, image) == "last"
    assert calls == [((40, 10), 48)]


def test_same_page_words_keep_all_failures_and_unmodified_cases():
    rows = [dict(sample_id=i, group_id=1, gt=t, kind="word", alternative=None)
            for i, t in enumerate(("lost", "last", "exact"))]
    reads = [policy.choices(old(), dict.fromkeys(policy.VIEWS, read("lost"))) for _ in range(2)]
    reads.append(policy.choices(old(aux="exact", first="exact", gap=None), None))
    notes = [dict(extra_reads=1), dict(extra_reads=1), dict(extra_reads=0)]
    r, = (r for r in policy.results(rows, reads, notes, None)
          if (r["method"], r["reference"]) == ("frame", "gap_once"))
    assert (r["n"], r["groups"], r["rescued"], r["harmed"], r["extra_reads"]) == (3, 1, 1, 1, 2)
    assert r["low"] == r["high"] == 0
    with pytest.raises(ValueError):
        list(policy.results(rows + rows, reads + reads, notes + notes, None))


def test_literal_removal_cannot_correct_digits_or_case_or_an_incomplete_response():
    wrap = r"\(\underline{\text{test}}\)"
    samples = [dict(gt=text, group_id=i, alternative=None)
               for i, text in enumerate(["test", "Test", "test", "10"])]
    items = [dict(raw=read("test"), frame=read(text, i == 2))
             for i, text in enumerate([wrap, wrap, wrap, wrap.replace("test", "10")])]
    final = list(policy.surfaces(samples, items))[-1]
    assert final["exact"] == 1 and final["harmed"] == 1
