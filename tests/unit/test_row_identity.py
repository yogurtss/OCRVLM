from types import SimpleNamespace

import pytest
import torch

from ocr_mech.metrics.row_identity import score_readings, summarize
from ocr_mech.tracing.row_identity import decode, layout, forced_indices


def test_content_and_origin():
    p, copy = layout("P")
    assert p["top.aligned"] == (0, 1, 0) and p["top.moved"] == (0, 4, 0)
    assert p["top.blank"] == (7, 1, 7)
    r, _ = layout("R")
    assert r["bottom.aligned"] == (0, 0, 2) and r["bottom.moved"] == (0, 0, 3)
    together, _ = layout("PR")
    assert together["top.moved"] == (0, 4, 4)
    names = list(p)
    origins = forced_indices(names, copy)
    assert origins[0][names.index("bottom.late")] == 0
    assert origins[0][names.index("bottom.first")] == names.index("bottom.aligned")
    assert origins[1][names.index("bottom.first")] == names.index("bottom.first")
    assert origins[1][names.index("bottom.first_three")] == names.index("bottom.aligned")
    with pytest.raises(ValueError):
        forced_indices(names, {"full": ("top.late", 1), "top.late": ("full", 2)})


class SimpleLM:
    def embed_tokens(self, ids):
        return ids[..., None]

    def __call__(self, **inputs):
        caches = inputs["past_key_values"]
        logits = torch.nn.functional.one_hot(caches.pop(0), 8).float()
        return SimpleNamespace(last_hidden_state=logits[:, None], past_key_values=caches)


def test_forced_prefix_and_early_stop():
    ctx = SimpleNamespace(
        eos={0, 7},
        lm=SimpleLM(),
        proc=SimpleNamespace(decode=lambda ids, **kw: str(ids)),
        head=lambda x: x,
    )
    names = ["a", "repeat", "copied", "late", "early"]
    emitted = [[2, 2, 5, 2, 7], [4, 4, 3, 2, 1], [0, 0, 6, 3, 5], [0, 0, 0, 0, 0]]
    rep = decode(
        ctx,
        torch.zeros(5, 1, 1),
        torch.zeros(3, 5, 1),
        torch.ones(5, 4),
        [torch.tensor(x) for x in emitted],
        names,
        {"copied": ("a", 1), "late": ("early", 3)},
        4,
    )
    assert rep["first_drift"] == 0
    assert rep["reads"]["late"]["ids"] == []
    assert rep["reads"]["copied"]["ids"] == [2, 3, 6]


def test_conflict_counts_identity_separately_from_position():
    pair = [dict(sample_id="a", gt="苹果味道好"), dict(sample_id="b", gt="明天去上学")]
    donor = [dict(sample_id="c", gt="晴朗的天空"), dict(sample_id="d", gt="出门要走路")]
    reads = {k: dict(ids=[1], pred=pair[0]["gt"], truncated=False) for k in layout("P")[0]}
    reads["bottom.isolated"] = dict(pred=pair[1]["gt"], ids=[2], truncated=False)
    reads["top.foreign_read"] = reads["top.foreign"] = dict(
        pred=donor[0]["gt"], ids=[3], truncated=False
    )
    t = score_readings(reads, pair, donor)
    assert t["top", "moved"]["choice"] == 1 and t["bottom", "moved"]["choice"] == -1
    assert t["top", "foreign"]["foreign"] == 1 and t["top", "foreign"]["foreign_first"] == 1
    assert t["both_directions", "isolated"]["switch"] == 1
    with pytest.raises(ValueError):
        list(summarize([{}], [pair], "test"))
