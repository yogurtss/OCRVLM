from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from ocr_mech.metrics import cue_routes as study

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_cue_routes as reader


def test_coarse_grid_is_exactly_embedded():
    old = [[(s, t) for t in range(8)] for s in range(8)]
    matrix = study.complete(old, [None]*24)
    assert len(matrix) == 32
    for i in range(32):
        for t in range(8):
            for q in range(2):
                k, v, p, d, r = study.donors(q, i, t)
                assert (p & 1) == (d & 1) == (r & 1)
                if matrix[i] is not None:
                    assert p == d == r
                    assert (k, v, r) == study.binding.sources(q, *matrix[i][t])
                else:
                    assert p != r or d != r
    with pytest.raises(ValueError):
        study.complete(old, [None]*25)
    with pytest.raises(ValueError):
        study.donors(0, 32, 2)


def test_direct_effects_and_negative_remote_terms():
    def f(i, j):
        a = (i & 1)+3*((i >> 2) & 1)+2*((i >> 3) & 1)-4*((i >> 4) & 1)
        return 31*i+7*j+a*((j >> 1) & 1)

    result = study.decompose([[f(i, j) for j in range(8)] for i in range(32)])
    assert result["KV"] == pytest.approx(1)
    assert result["cue"] == pytest.approx(5)
    assert result["near_minus_far"] == pytest.approx(1)
    assert result["later"] == pytest.approx(-4)
    assert result["direct"] == pytest.approx(6)
    assert result["RV"] == pytest.approx(1)
    assert result["total"] == pytest.approx(2)


def test_nested_orders_share_interaction_only_within_the_group():
    matrix = [[int(i == 31 and j == 7) for j in range(8)] for i in range(32)]
    results = study.decompose(matrix)
    for p in study.ROUTES:
        for field in "KVR":
            assert results[p+"_"+field] == pytest.approx(1/27)
    assert results["KV"] == results["RV"] == pytest.approx(1/9)
    matrix[5][3] = float("nan")
    with pytest.raises(ValueError):
        study.decompose(matrix)


def test_near_far_and_later_donors_are_independent_across_heads():
    rows = torch.arange(4*3*9*5).reshape(4, 3, 9, 5)
    mem = torch.arange(4*12).reshape(4, 12)
    cache = SimpleNamespace(layers=[
        SimpleNamespace(keys=rows, values=rows+11),
        SimpleNamespace(conv_states={0: mem}, recurrent_states={0: mem+1}, has_previous_state={0: True}),
    ])
    before = deepcopy(cache)
    donors = torch.tensor([study.donors(t % 2, t*4, t) for t in range(8)])
    mode = reader.graft(cache, 4, donors)
    alternate = reader.graft(cache, 4, donors, independent=True)
    for i, (k, v, p, d, r) in enumerate(donors):
        for attr, source in (("keys", k), ("values", v)):
            trial = getattr(mode.layers[0], attr)
            orig = getattr(cache.layers[0], attr)
            assert trial.equal(getattr(alternate.layers[0], attr))
            for j, origin in enumerate([r, r, d, p, source, r, r, r, r]):
                assert trial[i, :, j].equal(orig[origin, :, j])
        assert mode.layers[1].recurrent_states[0][i].equal(mem[r]+1)
    mode.layers[0].keys.zero_()
    mode.layers[1].conv_states[0].zero_()
    assert before.layers[0].keys.equal(cache.layers[0].keys)
    assert before.layers[1].conv_states[0].equal(cache.layers[1].conv_states[0])


def test_plan_must_change_exactly_two_context_ids():
    spec = dict(histories=dict(AO=[1, 2, 3], BO=[2, 1, 3], AX=[1, 2, 4], BX=[2, 1, 4]),
                queries=dict(A=[1, 2], B=[2, 1]), slot=2,
                endings={k: dict(O=[3, 9], X=[4, 9]) for k in "AB"})
    reader.check_plan(spec)
    spec["queries"]["B"][0] = 1
    with pytest.raises(ValueError):
        reader.check_plan(spec)
