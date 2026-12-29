from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ocr_mech.data.natural_edges import CONDITIONS, conditions
from ocr_mech.interventions.line_scope import Band
from ocr_mech.metrics.natural_edges import summarize
from ocr_mech.tracing import natural_edges
from ocr_mech.tracing.natural_edges import counterfactual, token_odds
from ocr_mech.tracing.stop_probe import stop_odds


def test_masks_change_disjoint_pixels_and_commute():
    a = np.full((100, 250, 3), 245, np.uint8)
    a[5:10] = a[45:48] = a[92:98] = 20
    orig, top, bot, both = map(
        np.asarray, conditions(Image.fromarray(a), Band(0.1, 0.2, 0.8, 0, 0.7))
    )
    assert np.array_equal(orig, a)
    assert np.any(top != orig) and np.any(bot != orig)
    assert not np.any((top != orig) & (bot != orig))
    assert np.array_equal(np.maximum(top, bot), both)
    assert np.array_equal(both[30:70], orig[30:70])


def test_log_odds_are_over_all_other_tokens():
    scores = torch.tensor([[11, 12, 13, 14], [5, 6, 7, 8]], dtype=torch.float32)
    hold = scores.clone()
    assert torch.allclose(
        token_odds(scores, [2, 0]),
        torch.stack([stop_odds(scores[0], {2}), stop_odds(scores[1], {0})]),
    )
    assert torch.equal(scores, hold)
    with pytest.raises(ValueError):
        token_odds(scores, [2])


def test_first_query_has_no_answer_history(monkeypatch):
    a = dict(inputs_embeds=torch.tensor([[[1.0], [1.0], [0.0]]]))
    b = dict(inputs_embeds=torch.tensor([[[3.0], [4.0], [0.0]]]))

    def prefix(ctx, inputs):
        state = inputs["inputs_embeds"][:, None, :-1]
        return SimpleNamespace(layers=[SimpleNamespace(keys=state, values=state)])

    def last(ctx, inputs, cache):
        return torch.tensor([cache.layers[0].values.sum(), 0.0])

    monkeypatch.setattr(natural_edges, "prefix_cache", prefix)
    monkeypatch.setattr(natural_edges, "last_logits", last)
    out = counterfactual(None, a, b, torch.tensor([1, 2]), {0})
    assert out["identity_max"] == 0
    assert out["log_odds"] == [2, 4, 5, 7] * 2
    b["inputs_embeds"][0, -1] = 1
    with pytest.raises(ValueError):
        counterfactual(None, a, b, torch.tensor([1, 2]), {0})


def test_signs_of_position_contrasts_and_disjoint_groups():
    views = {
        key: dict(start=a, end=b, interior=-1, first_correct=a > 0, ends=b > 0)
        for key, a, b in zip(CONDITIONS, [0, 3, 1, 4], [0, 1, 3, 4], strict=True)
    }
    start = dict(log_odds=[0, 3, 1, 4] * 2, identity_max=0)
    end = dict(log_odds=[0, 1, 1, 2, 2, 3, 3, 4], identity_max=0)
    item = dict(group="a", sample_id="1", observed=views, start=start, end=end)
    batch = [item, dict(sample_id="2", group="a", excluded="encoding")]
    report = list(summarize(batch, "m", "s", dict(both_edges=2)))
    assert all(r["n"] == 1 and r["groups"] == 1 for r in report)
    stats = {(r["test"], r["query"]): r["mean"] for r in report}
    assert stats["contrast", "start"] == stats["contrast", "end"] == 2
    assert stats["cache_history", "start"] == 0
    assert stats["cache_history", "end"] == pytest.approx(2)
    with pytest.raises(ValueError, match="Repeated"):
        list(summarize([item, item], "m", "s", dict(both_edges=2)))
