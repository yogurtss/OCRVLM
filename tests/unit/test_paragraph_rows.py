from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from ocr_mech.interventions import paragraph_rows as rows


INFO = dict(peaks=[6, 19], capacity=18)
A = "abcdefgh"
B = "ijklmnop"
C = "qrstuvwx"
LOOP = "，是" * 51


def rec(text, limit=False):
    return dict(pred=text, at_limit=limit)


@pytest.mark.parametrize("body,limit,expected", [
    (LOOP, False, None), (LOOP, True, "loop"), ("甲" * 47, True, None),
    (A + B + C + A + B + C, True, None), (A, True, None), (A, False, "short"),
    (A * 2, False, "short"), ("一二三四五六七八九", False, None),
    (A[:-1] + "!! !", False, None), (A + "�", False, None),
])
def test_trigger_uses_ink_length_not_punctuation(body, limit, expected):
    raw = rec(body, limit)
    assert rows.signal(INFO, raw) == expected
    assert rows.signal({}, raw) is None
    assert rows.signal(dict(INFO, peaks=[2]), raw) is None
    assert rows.signal(dict(INFO, peaks=list(range(13))), raw) is None


def test_preserve_all_pixels_and_reject_impossible_rows():
    image = Image.fromarray(np.arange(32 * 42, dtype=np.uint8).reshape(32, 42))
    for peaks in ([3, 9], [5, 11, 23], [4, 6, 9, 12, 15, 19]):
        parts = rows.strips(image, dict(peaks=peaks))
        assert len(parts) == len(peaks)
        assert all(p.width == image.width and p.height for p in parts)
        np.testing.assert_array_equal(np.concatenate(list(map(np.array, parts))), image)
    for peaks in ([0, 3], [3, 32], [4, 4], [3, 8, 4], [18]):
        with pytest.raises(ValueError):
            rows.strips(image, dict(peaks=peaks))


def test_literal_suffix_and_loop_guards():
    assert rows.collapse(LOOP) == "，是"
    assert rows.collapse("Hello!" + A * 8) == "Hello!" + A
    assert rows.collapse("Hello!" + A * 3) == "Hello!" + A * 3
    assert rows.collapse("x" * 5 + "#") == "x" * 5 + "#"
    assert rows.consistent(A + B + C, 18)
    assert not rows.consistent(A + B, 18)
    assert not rows.consistent("一种" * 9, 18)
    assert not rows.consistent(A + B + C, 6)


def test_zoom_takes_priority_over_join_and_rejected_zoom_falls_back_to_rows():
    base = rec(A)
    parts = [rec(A), rec(B + C)]
    opts = dict(survey=INFO, reason="short", strips=parts)
    variants, metrics = rows.choose(base, dict(opts, full=rec(A + B + C)))
    assert variants[rows.METHOD] == variants["width_only"] == A + B + C
    assert variants["valid_rows"] == A + "\n" + B + C
    assert metrics == dict(short=1, loop=0, retries=1, rows=0, zoom_changed=1, rows_changed=0)
    bad = C + B + A
    variants, metrics = rows.choose(base, dict(opts, full=rec(bad)))
    assert variants[rows.METHOD] == A + "\n" + B + C
    assert variants["width_only"] == A and variants["zoom_always"] == bad
    assert metrics["retries"] == 3 and metrics["rows_changed"] == 1
    variants, _ = rows.choose(base, dict(opts, full=rec(bad), strips=[rec(B), rec(A + C)]))
    assert variants[rows.METHOD] == A


@pytest.mark.parametrize("parts", [
    [rec(A + B), rec(A + " " + B)], [rec(A + B), rec(C, True)],
    [rec(A + B + C), rec("!!!")], [rec(A + B), rec(C + "�")], [rec(A), rec(B)],
])
def test_unsafe_rows_leave_complete_original_even_if_repetitive(parts):
    opts = dict(survey=INFO, reason="loop", strips=parts)
    choices, metrics = rows.choose(rec(LOOP, True), opts)
    assert choices[rows.METHOD] == LOOP and choices["collapse_loop"] == "，是"
    assert metrics["rows"] == metrics["retries"] == 2 and metrics["rows_changed"] == 0


@pytest.mark.parametrize("reason,options", [
    (None, {}), ("short", {}), ("short", dict(full=rec(A), strips=[rec(A)])),
])
def test_incomplete_trace_rejected(reason, options):
    with pytest.raises(ValueError):
        rows.choose(rec(A), dict(survey=INFO, reason=reason, **options))


@pytest.mark.parametrize("raw,zoom,parts,expected,requests", [
    (rec(LOOP, True), A, [A, B + C], A + "\n" + B + C, 2),
    (rec(A), A + B + C, [A, B + C], A + B + C, 1),
    (rec(A), C, [A, B + C], A + "\n" + B + C, 3),
    (rec(A + B + C), A, [A, B + C], A + B + C, 0),
])
def test_production_matches_controls_without_extra_generations(
    raw, zoom, parts, expected, requests, monkeypatch
):
    monkeypatch.setattr(rows, "survey", lambda im: INFO)
    monkeypatch.setattr(rows, "_resolution", lambda adapter, area: (1, area))
    image = Image.new("RGB", (36, 24), "white")
    adapter = SimpleNamespace(prepare=lambda im, record: (im, record))
    for audit in (False, True):
        reads = []
        split = iter(parts)

        def decode(batch, task, limit, method):
            im, row = batch
            assert torch.is_inference_mode_enabled()
            assert row == dict(task="text", sample_id="coverage")
            assert (task, limit, method) == ("text", 64, "baseline")
            reads.append(im.size)
            return (zoom if im.height == 60 else next(split)), 5, None

        log = rows.observe(adapter, decode, image, raw, 64, area=4000, scale=2.0, controls=audit)
        result, metrics = rows.choose(raw, log)
        assert result[rows.METHOD] == expected
        assert metrics["retries"] == requests
        assert len(reads) == (3 if audit and requests else requests)


def test_frozen_reader_runs_only_requested_path(tmp_path, monkeypatch):
    from ocr_mech.experiments import frozen_inference as inference

    reader = object.__new__(inference.FrozenReader)
    reader.task = "text"
    reader.model = "ovis"
    reader.scope = "paragraph"
    reader.root = None
    reader.method = reader.request = rows.METHOD
    reader.steps = ["baseline"]
    reader.zoom = dict(scale=2.0, area=4000)
    reader.limit = 64
    calls = []

    def predict(path, row, step, cache):
        assert row["source"] == "unknown" and step == "baseline" and not cache
        calls.append(step)
        return rec(A)

    def observe(adapter, decode, image, raw, limit, *, scale, area):
        assert (adapter, decode, limit, scale, area) == (1, 2, 64, 2, 4000)
        assert image.mode == "RGB" and raw["pred"] == A
        calls.append("retry")
        return dict(survey=INFO, reason="short", full=rec(A + B + C))

    path = tmp_path / "test.png"
    Image.new("L", (36, 24), "white").save(path)
    reader.decoder = SimpleNamespace(predict=predict, adapter=1, decode=2)
    monkeypatch.setattr(rows, "observe", observe)
    result = reader.read(path)
    assert result["original"] == A and result["pred"] == A + B + C
    assert calls == ["baseline", "retry"] and result["pp6_forwards"] == 0
    assert result["trace"][rows.METHOD]["retries"] == 1
