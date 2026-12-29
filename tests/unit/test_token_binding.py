from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from ocr_mech.metrics import token_binding as study

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_token_binding as reader


def test_sources_are_balanced_and_conserve_labels():
    for q in (0, 1):
        table = {study.sources(q, s, t) for s in range(8) for t in range(8)}
        assert table == set(product(range(4), repeat=3))
        assert study.sources(q, 7, 7) == (2*q+1,)*3
        assert study.sources(q, 0, 0) == (2*(1-q),)*3
        assert study.sources(q, 7, 3) == (2*q+1, 2*q+1, 2*q)
    assert study.sources(0, 1, 2) == (0, 3, 2)
    with pytest.raises(ValueError):
        study.sources(3, 0, 0)


def test_bilinear_map_recovers_order_direction_and_negative_terms():
    def toy(s, t):
        return 5*s - 3*t + 7*(s & 1)*((t >> 1) & 1) - 2*((s >> 1) & 1)*(t & 1)

    matrix = [[toy(i, j) for j in range(8)] for i in range(8)]
    effects = study.split(matrix)
    assert effects["KV"] == effects["only_key"] == 7
    assert effects["VK"] == effects["only_value"] == -2
    assert effects["forward_minus_reverse"] == effects["over_remaining"] == 9
    assert effects["total"] == 5
    assert all(effects[k] == 0 for k in ("KK", "KR", "VR", "RR", "VV", "RK", "RV"))
    assert study.split([list(v) for v in zip(*matrix)])["KV"] == -2


def test_pure_higher_order_term_divides_equally():
    matrix = [[int(i == j == 7) for j in range(8)] for i in range(8)]
    effects = study.split(matrix)
    for a, b in product("KVR", repeat=2):
        assert effects[a+b] == pytest.approx(1/9)
    assert effects["total"] == 1
    matrix[0][0] = float("nan")
    with pytest.raises(ValueError):
        study.split(matrix)
    with pytest.raises(ValueError):
        study.split([[0]])


def fake():
    cache = torch.arange(4*2*7*3).reshape(4, 2, 7, 3)
    cache[1::2, :, :3] = cache[::2, :, :3]
    tensor = torch.arange(4*3).reshape(4, 3)
    return SimpleNamespace(layers=[
        SimpleNamespace(keys=cache, values=cache+1000),
        SimpleNamespace(conv_states={0: tensor}, recurrent_states={0: tensor+500}, has_previous_state={0: True}),
    ])


def test_batched_slot_surgery_keeps_receiver_memory_and_original_tensors():
    cache = fake()
    before = deepcopy(cache)
    assert reader.validate(cache, 3) == 1
    indices = torch.tensor([study.sources(0, j, 7-j) for j in range(8)])
    after = reader.cross(cache, 3, indices)
    other = reader.cross(cache, 3, indices, independent=True)
    old, mem = before.layers
    new, recurrent = after.layers
    assert new.keys.equal(other.layers[0].keys) and new.values.equal(other.layers[0].values)
    for i, (k, v, r) in enumerate(indices):
        assert new.keys[i, :, 3].equal(old.keys[k, :, 3])
        assert new.values[i, :, 3].equal(old.values[v, :, 3])
        assert new.keys[i, :, 4:].equal(old.keys[r, :, 4:])
        assert new.values[i, :, :3].equal(old.values[r, :, :3])
        assert recurrent.recurrent_states[0][i].equal(mem.recurrent_states[0][r])
        assert recurrent.conv_states[0][i].equal(mem.conv_states[0][r])
    new.keys.zero_()
    recurrent.recurrent_states[0].zero_()
    recurrent.has_previous_state[0] = False
    assert cache.layers[0].keys.equal(old.keys)
    assert cache.layers[1].recurrent_states[0].equal(mem.recurrent_states[0])
    assert cache.layers[1].has_previous_state[0]
    cache.layers[0].keys[1, 1, 2, 1] = -111
    with pytest.raises(ValueError, match="Earlier"):
        reader.validate(cache, 3)
    with pytest.raises(ValueError):
        reader.cross(cache, 10, indices)


def test_positive_change_at_earlier_site_requires_a_matched_control():
    matrices = {}
    for site in study.SITES:
        i = 1 if site == "slot" else 2
        mat = [[bool(s & i)*bool(t & 2) for t in range(8)] for s in range(8)]
        matrices[site] = [{k: mat for k in study.MEASURES} for _ in range(2)]
    y = study.summarize_image(dict(tables=matrices))
    assert y["logit_over_next"] == 1
    assert y["logit_total"] == y["logit_next_total"] == 1
    matrices["next"][0]["choice"][7][7] = 0
    with pytest.raises(ValueError, match="intact"):
        study.summarize_image(dict(tables=matrices))
