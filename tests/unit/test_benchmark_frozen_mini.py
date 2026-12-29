from argparse import Namespace
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture()
def mini(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import benchmark_frozen_mini
    return benchmark_frozen_mini


@pytest.fixture()
def requests(mini, tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"fixture")
    cfg = dict(seed=7, models=dict(paddle18=dict(path=str(weights))))
    args = Namespace(output=tmp_path / "out", cached=False, device="cpu")
    cases = []
    for i, kind in enumerate(mini.REQUESTS):
        image = tmp_path / f"crop-{i}.png"
        image.write_bytes(b"input")
        cases.append(mini.Request(i, f"id-{i}", image, kind))
    return cfg, args, cases


def mock_reader(mini, monkeypatch):
    monkeypatch.setattr(mini.gc, "collect", lambda: 0)
    calls = []

    class Reader:
        def __init__(self, cfg, model, kind, request, device):
            assert device == "cpu" and model == "paddle18"
            cfg["touched"] = True
            self.kind = kind
            self.request = request

        def read(self, path):
            assert not torch.is_grad_enabled() and path.name.startswith("crop-")
            calls.append((self.kind, self.request, path))
            raw = self.request == "baseline"
            info = {} if self.kind == "line" else {"original": "old"}
            return dict(
                model="paddle18", scope=self.kind, requested=self.request, pp6_forwards=int(not raw),
                method=mini.revised_review.resolve(self.kind, self.request),
                pred="old" if raw else self.kind, **info,
            )

    monkeypatch.setattr(mini, "FrozenReader", Reader)
    return calls


def test_direct_pass_and_replay_without_labels(mini, requests, monkeypatch):
    cfg, args, cases = requests
    calls = mock_reader(mini, monkeypatch)
    data = mini.predict(args, cfg, "paddle18", cases, {})
    assert len(calls) == 5 and calls[0][:2] == ("line", "baseline")
    assert "touched" not in cfg
    assert data == {c.key: dict(original="old", pred=c.kind, pp6=1) for c in cases}
    args.cached = True
    assert mini.predict(args, cfg, "paddle18", cases, {}) == data and len(calls) == 5
    args.cached = False
    (args.output / "paddle18/revised/002.json").unlink()
    assert mini.predict(args, cfg, "paddle18", cases, {}) == data and len(calls) == 6
    assert calls[-1][:2] == ("formula", "revised")


@pytest.mark.parametrize("change", ["image", "cache", "weight", "seed", "missing", "request"])
def test_cached_direct_check_rejects_drift(mini, requests, monkeypatch, change):
    cfg, args, cases = requests
    calls = mock_reader(mini, monkeypatch)
    mini.predict(args, cfg, "paddle18", cases, {})
    args.cached = True
    path = args.output / "paddle18/revised/001.json"
    if change == "image":
        cases[2].path.write_bytes(b"new")
    elif change == "cache":
        record = mini.read(path)
        record["result"]["pred"] = "different"
        mini.save(path, record)
    elif change == "weight":
        (Path(cfg["models"]["paddle18"]["path"]) / "model.safetensors").write_bytes(b"v2")
    elif change == "seed":
        cfg["seed"] += 1
    elif change == "missing":
        path.unlink()
    elif change == "request":
        cases[1] = mini.Request(1, "other", cases[1].path, "paragraph")
    with pytest.raises(FileNotFoundError if change == "missing" else ValueError):
        mini.predict(args, cfg, "paddle18", cases, {})
    assert len(calls) == 5


def test_locks_the_original_manifest_and_drops_all_reference_fields(mini, monkeypatch, tmp_path):
    source = tmp_path / mini.MANIFEST
    source.parent.mkdir(parents=True)
    lock = tmp_path / "lock.json"
    monkeypatch.setattr(mini, "LOCK", lock)
    monkeypatch.setattr(mini, "REQUESTS", dict(line=2))

    def write(keys):
        source.write_text("".join(json.dumps(dict(
            image="crop.png", sample_id=k, task="text", granularity="line", gt="reference",
        )) + "\n" for k in keys))
        mini.save(lock, {"inputs": {mini.MANIFEST: mini.digest(source)}})

    write(["a", "b"])
    rows, cases = mini.roster(tmp_path, {})
    assert rows[0]["gt"] == "reference"
    assert set(vars(cases[0])) == {"path", "index", "kind", "key"}
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest"):
        mini.roster(tmp_path, {})
    write(["a", "a"])
    with pytest.raises(ValueError, match="Duplicate|repeated"):
        mini.roster(tmp_path, {})


def test_historical_predictions_cannot_affect_scoring(mini):
    rows = [dict(sample_id=k, source="synth_ctrl", task="text", granularity="block",
                 group_id="page", gt="ab") for k in ["a", "b"]]
    data = {k: dict(original="ac", pred="ab" if k == "a" else "ac", pp6=2) for k in ["a", "b"]}
    old = {k: dict(original="ac", pred="ba") for k in ["a", "b"]}
    original, method = list(mini.summaries(rows, data, None, old))
    assert original["cer"] == 0.5 and method["cer"] == 0.25
    assert method["original_drift"] == 0 and method["pred_drift"] == 2
    assert method["rescued"] == 1 and method["harmed"] == 0
    assert method["groups"] == 1 and method["pp6_forwards"] == 4
    fresh = list(mini.summaries(rows, data, None))[1]
    assert fresh["cer"] == method["cer"] and fresh["pred_drift"] == ""
    with pytest.raises(ValueError, match="Incomplete"):
        list(mini.summaries(rows, data, None, {"a": old["a"]}))
