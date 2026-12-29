from types import SimpleNamespace

import pytest
import torch

from ocr_mech.metrics.local_sites import CONDITIONS, free_effects, summarize, token_effects
from ocr_mech.tracing.local_sites import dose_views, interpolate, transcribe
from ocr_mech.tracing.pixel_support import split_views


def test_dose_levels_are_local_and_use_the_control_at_the_right_endpoint():
    a, b = torch.zeros(5, 6), torch.ones(5, 6)
    b[0] = b[4] = 0
    loc, rest = torch.tensor([1, 2]), torch.tensor([3])
    copies, _ = split_views(a, b, loc, rest, controls=True)
    v, err = dose_views(a, b, loc, rest, copies)
    assert err < 1e-6
    assert torch.equal(v["swapped"], b) and torch.equal(v["duplicate"], a)
    for i in range(1, 4):
        assert (v[f"local_{i}"][loc] == i / 4).all()
        assert (v[f"joint_{i}"][loc] == i / 4).all()
        assert not v[f"local_{i}"][rest].any()
        assert (v[f"joint_{i}"][rest] == b[rest]).all()
    with pytest.raises(ValueError):
        interpolate(a, b, loc, 2)


def test_generation_prefills_once_and_stops_at_the_first_legal_eos():
    class Model:
        def __init__(self):
            self.calls = []

        def __call__(self, *, inputs_embeds, attention_mask, position_ids, use_cache, past_key_values=None):
            assert use_cache and attention_mask.shape == (1, 4 + len(self.calls))
            assert int(position_ids[0, 0, -1]) == 3 + len(self.calls)
            assert (not self.calls) == (past_key_values is None)
            self.calls.append(inputs_embeds.shape[1])
            return SimpleNamespace(
                last_hidden_state=torch.tensor([[[0.0, 1.0, len(self.calls) - 0.5]]]),
                past_key_values=len(self.calls),
            )

        def embed_tokens(self, token):
            assert token.tolist() == [[1]]
            return torch.zeros(1, 1, 3)

    ctx = SimpleNamespace(
        model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2, 3])),
        tok=SimpleNamespace(eos_token_id=3), proc=SimpleNamespace(decode=lambda ids, **opts: str(ids)),
        lm=Model(), head=lambda x: x,
    )
    result = transcribe(ctx, torch.zeros(4, 3), torch.arange(4).view(1, 1, 4), torch.ones(1, 4), 7)
    assert result == dict(pred="[1]", ids=[1], truncated=False)
    assert ctx.lm.calls == [4, 1]


def trajectories():
    path = {}
    for source, scale in (("own", -1), ("alien", 1)):
        values = dict(original=0, swapped=5, duplicate=0, local=3, context=1, forward=0,
                      backward=0, equal_local=1.5, equal_context=1)
        path[source] = dict(size=6, scores={
            k: dict(logp=[-6] + [-6 + scale * v] * 4 + [-6], correct=[False] * 6)
            for k, v in values.items()
        })
    return path


def test_readouts_average_tokens_within_sources_then_pair_directions():
    paths = trajectories()
    raw = token_effects(paths, "logp", False)
    inner = token_effects(paths, "logp", True)
    assert inner["swapped"] == inner["local_contribution"] + inner["context_contribution"] == 5
    assert inner["local_minus_context"] == 2
    assert inner["equal_difference"] == 0.5
    assert raw["local"] == 2
    paths["alien"] = dict(excluded="encoding")
    assert token_effects(paths, "logp", True) is None


def test_unmatched_history_excludes_only_that_pair_from_token_scoring():
    reads = {k: dict(ids=[1]) for k in CONDITIONS}
    outcomes = {
        k: dict(
            own=int(k in ("original", "duplicate", "context")),
            alien=int(k in ("swapped", "whole", "local")), target=1, edits=1,
            truncated=False, alien_both=0, own_both=0,
        ) for k in CONDITIONS
    }
    d = dict(
        reads=reads, geometry=dict(zero=False), dose_error=0.0, paths=trajectories(),
        effects=free_effects(reads, outcomes, reads, outcomes),
    )
    omit = dict(d, paths=dict(own=dict(excluded="short"), alien=dict(excluded="short")))
    records = list(summarize([(d, d), (omit, d)]))
    assert all(r["pairs"] == 2 and r["scored_pairs"] == 1 for r in records)
    hit = next(r for r in records if r["condition"] == "local" and r["metric"] == "alien")
    assert hit["total"] == 4
    assert not any(r["history"] != "free" for r in summarize([(d, omit)]))
    with pytest.raises(ValueError):
        list(summarize([(d,)]))
