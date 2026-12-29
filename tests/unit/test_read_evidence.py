from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_evidence_mini as mini
import probe_spaced_blocks as blocks
import read_evidence as app


def dummy(scope="paragraph"):
    reader = object.__new__(app.EvidenceReader)
    reader.model, reader.scope, reader.request = "paddle18", scope, "revised"
    reader.method = app.revised_review.METHODS[scope]
    reader.root = "local-ctc"
    reader.decoder = SimpleNamespace(line_ctc=SimpleNamespace(model=torch.nn.Identity()))
    return reader


def test_paragraph_records_predictions_and_removes_count_hook(monkeypatch):
    reader = dummy()
    net = reader.decoder.line_ctc.model
    paths = []

    def transcribe(engine, path):
        assert engine is reader and torch.is_inference_mode_enabled()
        paths.append(path)
        net(torch.ones(1))
        return dict(texts=dict(baseline="a", block_check="b", spaced_check="c"),
                    counts=dict(extra_reads=2))

    monkeypatch.setattr(blocks, "transcribe_block", transcribe)
    for name in ("first.png", "second.png"):
        item = reader.read(Path(name))
        assert (item["original"], item["revised"], item["pred"]) == ("a", "b", "c")
        assert (item["requested"], item["method"]) == ("evidence", "spaced_check")
        assert item["pp6_forwards"] == 1 and item["trace"]["extra_reads"] == 2
        assert not net._forward_hooks
    assert paths == [Path("first.png"), Path("second.png")]

    def fail(*args):
        raise ValueError("bad image")

    monkeypatch.setattr(blocks, "transcribe_block", fail)
    with pytest.raises(ValueError, match="bad image"):
        reader.read(Path("missing.png"))
    assert not net._forward_hooks


@pytest.mark.parametrize("scope", ["word", "line", "formula", "table"])
def test_other_scopes_pass_through(monkeypatch, scope):
    reader = dummy(scope)
    reader.root = None
    func = "_word" if scope == "word" else "_region"
    monkeypatch.setattr(app.FrozenReader, func, lambda self, path: dict(pred=str(path)))
    result = reader.read(Path("a.png"))
    assert result["pred"] == "a.png"
    assert result["method"] == app.revised_review.METHODS[scope] == app.METHODS[scope]
    assert result["pp6_forwards"] == 0


def test_reconcile_demands_identical_original_and_revised(tmp_path):
    path = tmp_path / "crop"
    path.write_bytes(b"given")
    cases = [SimpleNamespace(key="A", kind="paragraph", path=path),
             SimpleNamespace(key="B", kind="line")]
    old = dict(baseline={"A": dict(pred="a"), "B": dict(pred="x")},
               revised={"A": dict(pred="b"), "B": dict(pred="y")})
    data = {"A": dict(original="a", revised="b", pred="c")}
    stored = {"A": dict(stamp=mini.digest(path),
                        texts=dict(baseline="a", block_check="b", spaced_check="c"))}
    all_data = mini.reconcile(cases, data, old, stored)
    assert all_data["evidence"] == {"A": dict(pred="c"), "B": dict(pred="y")}
    assert old["revised"]["A"]["pred"] == "b"
    for key in ("original", "revised", "pred"):
        changed = {"A": dict(data["A"], **{key: "changed"})}
        with pytest.raises(ValueError, match="disagree"):
            mini.reconcile(cases, changed, old, stored)
    with pytest.raises(ValueError, match="selection"):
        mini.reconcile(cases, data, old, {})
    path.write_bytes(b"altered")
    with pytest.raises(ValueError, match="disagree"):
        mini.reconcile(cases, data, old, stored)


@pytest.mark.parametrize("kind", ["paragraph", "line", "formula", "table"])
def test_five_requests_verify_pixel_code_and_cache(tmp_path, monkeypatch, kind):
    image = tmp_path / "sample"
    image.write_bytes(b"image")
    args = SimpleNamespace(output=tmp_path / "run", cached=False, device="cpu")
    calls = []

    class Reader:
        def __init__(self, cfg, model, scope, *values):
            self.scope = scope
            self.model = model
            self.request = "baseline" if len(values) == 2 else "evidence"

        def read(self, path):
            calls.append((path, self.request))
            row = dict(scope=self.scope, model=self.model, requested=self.request,
                       pp6_forwards=1, pred="initial", method="baseline")
            if self.request != "baseline":
                row.update(method=app.METHODS[self.scope], pred="final")
                if self.scope != "line":
                    row.update(original="initial")
                if self.scope == "paragraph":
                    row.update(revised="previous")
            return row

    monkeypatch.setattr(mini.direct, "protocol", lambda *_: dict(test=True))
    monkeypatch.setattr(mini.direct, "FrozenReader", Reader)
    monkeypatch.setattr(app, "EvidenceReader", Reader)
    batch = [SimpleNamespace(kind=kind, index=0, path=image, key="foo")]
    result = mini.generate(args, {}, "paddle18", batch, {})
    assert result == {"foo": dict(pred="final", original="initial", pp6=1,
                                 revised="previous" if kind == "paragraph" else "final")}
    args.cached = True
    assert mini.generate(args, {}, "paddle18", batch, {}) == result
    assert calls == ([(image, "baseline")] if kind == "line" else []) + [(image, "evidence")]
    image.write_bytes(b"different")
    with pytest.raises(ValueError, match="Invalid reading"):
        mini.generate(args, {}, "paddle18", batch, {})
