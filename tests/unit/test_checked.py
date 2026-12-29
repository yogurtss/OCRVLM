from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_checked as probe
import read_checked as app
import score_checked as scoring


def context():
    return SimpleNamespace(
        tok=SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids))),
        encode=lambda text: list(map(ord, text)),
    )


def edit(a, old, new):
    return dict(start=a, end=a+len(old), old=old, new=new, box=[0, 0, 34, 12],
                support=["line", "gap"])


def example():
    raw = "The tree near home"
    change = edit(4, "tree", "true")
    previous = edit(9, "near", "neat")
    edge = edit(14, "home", "dome")
    old = app.rank.PRIMARY
    item = dict(
        texts=dict(baseline=raw, spaced_check=raw, **{old: "The true near dome"}),
        edits={old: [change, edge]}, refused={old: 0}, checks={old: 2},
        offered={old: 2}, selected={old: 2}, auxiliary_calls={old: 7}, words=3,
    )
    return item, dict(pred="The tree neat home", changes=[previous])


def test_skip_edge_letters_and_already_overwritten_words():
    new = edit(0, "more", "mare")
    assert app.eligible("more", [edit(0, "more", "mord"), edit(0, "more", "nore"), new]) == [new]
    assert app.eligible("mare", [new]) == []
    assert app.eligible("more", [dict(old="more")]) == []


def test_replay_carries_only_approved_internal_letters():
    item, carry = example()
    image = Image.new("RGB", (50, 20))
    v = probe.compose(context(), image, item, carry, 100, app.PRIMARY)
    assert v["pred"] == "The true neat home"
    assert (v["added"], v["extra_checks"], v["selected"]) == (1, 1, 2)
    assert v["shortened"] is False
    assert not app.integrate(context(), image, carry["pred"], v["checked_changes"], 12)["added"]
    item["refused"][app.rank.PRIMARY] = 1
    with pytest.raises(ValueError):
        probe.compose(context(), image, item, carry, 100, app.PRIMARY)


def test_reader_real_interfaces_and_cleanup(tmp_path, monkeypatch):
    path = tmp_path / "block.png"
    Image.new("RGB", (34, 12), "white").save(path)
    reader = object.__new__(app.CheckedReader)
    reader.model, reader.scope, reader.request = "paddle18", "paragraph", "revised"
    reader.budget, reader.root, reader.limit = app.PRIMARY, "pp6", 100
    reader.method = app.punctuation.block_check.METHOD
    ctx = context()
    net = torch.nn.Identity()
    reader.decoder = SimpleNamespace(context=ctx, line_ctc=SimpleNamespace(model=net))
    item, carry = example()
    raw = item["texts"]["baseline"]
    old = app.rank.PRIMARY
    seen = []

    def run(engine, p):
        assert engine is reader and p == path and torch.is_inference_mode_enabled()
        return dict(**carry, checks=3, strict=raw, original=raw)

    def fresh(aux, image, before, strict, method):
        assert image.size == (34, 12) and strict == before == raw
        for _ in range(7):
            net(torch.ones(1))
        return dict(edits=item["edits"][old], selected=2, words=3, auxiliary_calls=7)

    def prepare(images, task):
        seen.append(images)
        return task

    ctx.prepare = prepare
    ctx.greedy = lambda batch, limit: iter([dict(pred="tr ue", truncated=False)])
    monkeypatch.setattr(app.punctuation, "transcribe", run)
    monkeypatch.setattr(app, "proposals", fresh)
    out = reader.read(path)
    assert len(seen) == 1 and out["pp6_forwards"] == 7 and not net._forward_hooks
    v = probe.compose(ctx, Image.new("RGB", (34, 12), "white"), item, carry, 100, app.PRIMARY)
    probe.validate(v, out, raw, raw, 3, app.PRIMARY)
    with pytest.raises(ValueError):
        probe.validate(v, dict(out, pred="other"), raw, raw, 3, app.PRIMARY)
    with pytest.raises(AssertionError):
        reader.read(tmp_path / "missing.png")
    assert not net._forward_hooks


@pytest.mark.parametrize("scope", ["line", "word", "formula", "table"])
def test_scope_keeps_frozen_method(monkeypatch, scope):
    reader = object.__new__(app.CheckedReader)
    reader.scope, reader.root, reader.budget = scope, None, app.PRIMARY
    reader.model, reader.method, reader.request = "ovis", app.METHODS[scope], "revised"
    original = app.EvidenceReader.__bases__[0]
    name = "_word" if scope == "word" else "_region"
    monkeypatch.setattr(original, name, lambda self, path: dict(pred="text"))
    got = reader.read(Path("unused"))
    assert got["method"] == app.METHODS[scope] and got["pred"] == "text"


def test_incomplete_group_rejected():
    with pytest.raises(ValueError):
        scoring.update_cases([], {}, {}, {})
    with pytest.raises(ValueError):
        list(scoring.unique({}, {}))
