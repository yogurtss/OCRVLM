from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_mech.interventions import paragraph_prefix as policy


BASE = "abcdefgh"
MORE = "ijklmnopqrstuvwx"
COMPLETE = BASE + MORE


def read(text, truncated=False):
    return dict(pred=text, at_limit=truncated)


def trace(d=COMPLETE, lower=MORE, kept=BASE):
    return dict(
        pred=kept,
        survey={"capacity": 19},
        views=dict(full=read(d), upper=read(BASE), lower=read(lower)),
    )


def test_prefix_ablations():
    for candidate, n in (
        (None, 0), (read(COMPLETE, True), 0), (read("�"), 0),
        (read("abc"), 1), (read("xyzwqrst" + MORE), 2),
        (read(COMPLETE * 5), 3), (read(BASE * 3), 4), (read(COMPLETE), 5),
    ):
        assert policy.depth(read(BASE), candidate, 19) == n
    assert policy.depth(read(BASE, True), read(COMPLETE), 19) == 1
    assert policy.depth(read(BASE[:6]), read(COMPLETE), 19) == 1
    assert policy.depth(read(BASE), read(COMPLETE), 60) == 3
    with pytest.raises(ValueError):
        policy.depth(read(BASE), read(COMPLETE), float("inf"))


def test_keep_punctuation_in_selected_read_and_allow_a_small_difference():
    text = "abc!deXgh," + MORE
    out, counts = policy.choose(read(BASE), trace(text), {})
    assert counts == dict(attempts=1, second_available=0, d_pass=1, b_pass=0)
    for key in ("paragraph_prefix", "prefix_recovery", "prefix_anchors", "d_capacity"):
        assert out[key] == text
    assert out["prefix_grid"] == BASE


def test_disallow_unread_branches_and_truncated_candidates():
    old = read(BASE)
    from_b = dict(alternate=COMPLETE, grid_attempt=True)
    out, counts = policy.choose(old, dict(pred=BASE, survey={}), from_b)
    assert not counts["attempts"] and set(out.values()) == {BASE}
    with pytest.raises(ValueError):
        policy.choose(old, dict(pred=BASE, survey={"capacity": 30}), from_b)
    with pytest.raises(ValueError):
        policy.choose(old, trace(), dict(alternate=COMPLETE))
    t = trace()
    t["views"]["full"]["at_limit"] = True
    out, counts = policy.choose(old, t, from_b)
    assert not counts["d_pass"] and counts["b_pass"] == 1
    assert out["paragraph_prefix"] == BASE
    for key in policy.HYBRID:
        assert out[key] == COMPLETE


def test_coverage_priority_and_lower_anchor_requirement():
    b = dict(alternate=COMPLETE, grid_attempt=True)
    out, _ = policy.choose(read(BASE), trace(BASE, lower=BASE), b)
    assert out["prefix_recovery"] == COMPLETE and out["prefix_anchors"] == BASE
    out, _ = policy.choose(read(BASE), trace(BASE, kept="other"), b)
    assert out["prefix_recovery"] == out["prefix_anchors"] == "other"


def test_single_decode_is_exactly_one_extra_read_when_needed(monkeypatch):
    image = Image.new("RGB", (120, 50))
    adapter = SimpleNamespace(
        prepare=lambda im, row: (im.size, row),
        kwargs=dict(processor_kwargs=dict(images_kwargs=dict(
            size=dict(shortest_edge=16, longest_edge=200000)
        ))),
    )
    expected = []
    calls = []

    def decode(batch, task, limit, mode):
        calls.append((batch, task, limit, mode))
        return COMPLETE, 19, {}

    for capacity in (12, 19):
        monkeypatch.setattr(policy, "survey", lambda im: dict(capacity=capacity))
        pred, trace_info = policy.single(
            adapter, decode, image, read(BASE), 48, scale=2, area=1003520
        )
        if capacity == 19:
            expected.append((((254, 112), dict(task="text", sample_id="coverage")),
                             "text", 48, "baseline"))
        assert trace_info["attempted"] == bool(expected)
        assert pred == (COMPLETE if expected else BASE)
        assert calls == expected
