"""Controls for identical histories, disjoint pixels, and signed lexical contrasts."""

import numpy as np
import torch
import pytest

from ocr_mech.config import digest, read
from ocr_mech.data.future_context import (
    items,
    SOURCE,
    LOCK,
    STATES,
    CONTEXTS,
    SIZE,
    render,
    validate,
    fingerprint,
)
from ocr_mech.tracing.future_context import mixed_visual, partition
from ocr_mech.metrics.future_context import read_target, summary, fidelity


def test_lexical_set_and_control_partners():
    pairs = list(items())
    assert digest(SOURCE) == read(LOCK)["source"]
    assert len(pairs) == len(set(p.key for p in pairs)) == 96
    assert len(set(p.group for p in pairs)) == 48
    for i, p in enumerate(pairs):
        assert p.endings == pairs[i ^ 1].controls
        assert read_target(p, p.sentence(0, 1)) == 1
        assert read_target(p, p.sentence(1, 0)) == -1
    assert read_target(pairs[0], "The boats were here.") == 0


def test_identical_ink_outside_assigned_cells():
    from PIL import ImageFont

    try:
        font = ImageFont.truetype("DejaVuSerif.ttf", 24)
    except OSError:
        pytest.skip("Install DejaVu Serif to exercise the lexical font control")
    case = next(items())
    images, offsets = render(case, font)
    validate(images, offsets)
    assert len(images) == len(STATES) * len(CONTEXTS)
    assert len(fingerprint(images)) == 64
    assert not np.array_equal(np.asarray(images["a", "a"]), np.asarray(images["b", "a"]))
    images["hidden", "b"].putpixel((0, 0), (1, 2, 3))
    with pytest.raises(ValueError):
        validate(images, offsets)


def test_disjoint_site_partition():
    grid = torch.arange(1, 25).view(2, 12)
    sites, cols = partition(grid, SIZE[0] // 3, 28)
    assert cols == 3
    assert int((sites == 1).sum()) == 6
    assert int((sites == 2).sum()) == 18
    emb = torch.zeros(2, 28, 3)
    emb[0, grid] = 2
    emb[1, grid] = 1
    pos = torch.zeros(3, 2, 28, dtype=torch.long)
    mixed, coords = mixed_visual(emb, pos, sites)
    assert coords.shape == (3, 4, 28)
    assert torch.equal(mixed[1, sites == 1], emb[0, sites == 1])
    assert torch.equal(mixed[1, sites == 2], emb[1, sites == 2])
    emb[1, 0] = 1
    with pytest.raises(ValueError, match="template"):
        mixed_visual(emb, pos, sites)


def mock_output(case):
    raw = [3.0, -3.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    route = dict(
        first=[-3.0, -1.0, 1.0, 3.0],
        word=[-3.0, -1.0, 1.0, 3.0],
        early=3,
        cache=dict(identity=0, odds=[-3.0, -1.0, 1.0, 3.0, -3.0, -1.0, 1.0, 3.0]),
    )
    return dict(
        native=[True] * 4,
        shared=1,
        free={
            s: [dict(pred=case.sentence(i, i), truncated=False)] * len(STATES)
            for i, s in enumerate(("a", "b", "isolated"))
            if i < 2
        },
        odds={s: dict(first=raw, word=raw, shared_max=0) for s in STATES},
        routes={s: route for s in ("a", "b", "hidden", "balanced")},
    )


def test_paired_analysis_has_correct_sign_and_no_erased_accuracy():
    examples = list(items())[:4]
    samples = []
    for c in examples:
        r = mock_output(c)
        r["free"]["isolated"] = r["free"]["a"]
        assert fidelity(r)["batch_drift"] == 0
        samples.append((c, r))
    out = {
        (v["condition"], v["endpoint"], v["test"]): v["mean"] for v in summary(samples, draws=12)
    }
    assert out["clear", "greedy", "match_minus_conflict"] == 1
    assert out["clear", "greedy", "toward_context"] == 1
    assert out["faint", "first", "effect_minus_mirror"] == 6
    assert out["balanced", "cache", "text"] == 0
    assert out["hidden", "cache", "late"] == pytest.approx(4)
    assert out["hidden", "visual_word", "early"] == 2
    assert ("hidden", "greedy", "match_target") not in out
    with pytest.raises(ValueError, match="partner"):
        list(summary(samples[:3], draws=2))
