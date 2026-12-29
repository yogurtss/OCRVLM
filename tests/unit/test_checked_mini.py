from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_checked_mini as bench


def test_identity_and_prediction_checked_before_reuse(tmp_path):
    cache = tmp_path / "check.json"
    who = dict(scope="paragraph", method="checked", model="ovis", requested="checked",
               image="abc", key="k", settings="old")
    row = dict(who, pred="transcription", pp6_forwards=1)
    with pytest.raises(FileNotFoundError):
        bench.read_case(cache, who)
    assert bench.read_case(cache, who, lambda: row) == row
    assert bench.read_case(cache, who, lambda: pytest.fail("unexpected model run")) == row
    for key in who:
        with pytest.raises(ValueError):
            bench.read_case(cache, {**who, key: "new"})
    record = bench.read(cache)
    record["result"]["pred"] = ""
    bench.save(cache, record)
    with pytest.raises(ValueError):
        bench.read_case(cache, who)


@pytest.mark.parametrize("kind", ["line", "paragraph", "formula", "table"])
def test_contrasts_keep_actual_predictions_including_blanks(kind):
    row = dict(strict="checked once", original="", pred="revised", pp6_forwards=6)
    before = "" if kind == "line" else None
    out = bench.contrasts(kind, row, before)
    assert out == dict(original="", pred="revised", pp6=6,
                       spaced="checked once" if kind == "paragraph" else "revised")
    with pytest.raises(ValueError):
        bench.contrasts(kind, row, None if before == "" else "")
    if kind == "line":
        with pytest.raises(ValueError):
            bench.contrasts(kind, row, "conflicting native read")


def test_score_labels_distinguish_intermediate_from_historical_revision():
    groups, data = {("chaos_bench_block", "paragraph"): []}, {}
    for i, (raw, spaced, new) in enumerate([
        ("there", "there", "thcre"), ("there", "thcre", "thcre"), ("", "", ""),
    ]):
        key = str(i)
        groups["chaos_bench_block", "paragraph"].append(
            dict(source="chaos_bench_block", task="text", sample_id=key, group_id=key,
                 spans=[dict(visible="thcre", prior="there")])
        )
        data[key] = dict(original=raw, spaced=spaced, pred=new, pp6=1)
    row, = list(bench.summarize(groups, data, "paddle18", None))
    assert row["method"] == "checked" and row["pp6_forwards"] == 3
    assert row["spaced"] == 1 / 3 and row["score"] == 2 / 3 and row["baseline"] == 0
    assert row["wins"] == 2 and row["vs_spaced_wins"] == 1
    assert all("revised" not in k for k in row)


def test_image_only_path_resume_and_no_access_to_labels(tmp_path, monkeypatch):
    cases = []
    for i, k in enumerate(bench.direct.REQUESTS):
        path = tmp_path / str(i)
        path.write_bytes(bytes([i]))
        cases.append(bench.direct.Request(i, f"item-{i}", path, k))
    seen = []

    def make(cfg, model, scope, *args):
        requested = "baseline" if len(args) == 2 else "checked"
        method = "baseline" if requested == "baseline" else bench.METHODS[scope]

        def read(path):
            seen.append((path, scope, method))
            return dict(model=model, scope=scope, requested=requested, method=method,
                        original="raw", pred="raw" if method == "baseline" else "answer",
                        strict="draft", pp6_forwards=1)

        return SimpleNamespace(read=read)
    monkeypatch.setattr(bench.direct, "protocol", lambda *args: {"locked": True})
    monkeypatch.setattr(bench.direct, "FrozenReader", make)
    monkeypatch.setattr(bench.app, "CheckedReader", make)
    args = SimpleNamespace(output=tmp_path, cached=False, device="cpu", split="lock")
    before = {}
    fresh = bench.inference(args, {}, "ovis", cases, before)
    assert len(seen) == 5
    assert all(row["original"] == "raw" and row["pred"] == "answer" for row in fresh.values())
    args.cached = True
    after = {}
    assert bench.inference(args, {}, "ovis", cases, after) == fresh
    assert before == after and len(seen) == 5
    args.split = "dev"
    with pytest.raises(ValueError):
        bench.inference(args, {}, "ovis", cases, {})
    args.split = "lock"
    cases[0].path.write_bytes(b"replacement")
    with pytest.raises(ValueError):
        bench.inference(args, {}, "ovis", cases, {})
