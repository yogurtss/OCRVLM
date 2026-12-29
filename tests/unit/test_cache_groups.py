from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from ocr_mech.metrics import cache_groups as study

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_cache_groups as app


def make_cache():
    data = torch.arange(4*2*6*5).view(4, 2, 6, 5)
    memory = torch.arange(12).view(4, 3)
    return SimpleNamespace(layers=[
        SimpleNamespace(keys=data, values=data+1000),
        SimpleNamespace(conv_states={1: memory}, recurrent_states={1: memory+20}, has_previous_state={1: True}),
        SimpleNamespace(keys=data-1000, values=data-2000),
    ])


@pytest.mark.parametrize("query", (0, 1))
@pytest.mark.parametrize("chosen", [set(), {(0, 0)}, {(0, 1), (2, 0), (2, 1)}])
def test_mixed_layer_state(query, chosen):
    cache = make_cache()
    assert set(app.census(cache)) == {"000.000", "000.001", "002.000", "002.001"}
    ids = torch.tensor(study.donors(query))
    a = app.intervene(cache, 3, ids, chosen)
    b = app.intervene(cache, 3, ids, chosen, independent=True)
    for j in (0, 2):
        for i, field in enumerate(("keys", "values")):
            src = getattr(cache.layers[j], field)
            dest = getattr(a.layers[j], field)
            assert torch.equal(dest, getattr(b.layers[j], field))
            assert torch.equal(src, getattr(make_cache().layers[j], field))
            for k in (0, 1):
                for t in range(6):
                    which = i if (j, k) in chosen and t == 3 else 2
                    assert torch.equal(dest[:, k, t], src[ids[:, which], k, t])
    assert torch.equal(a.layers[1].conv_states[1], cache.layers[1].conv_states[1][ids[:, 2]])
    assert torch.equal(a.layers[1].recurrent_states[1], cache.layers[1].recurrent_states[1][ids[:, 2]])
    with pytest.raises(ValueError):
        app.intervene(cache, 3, ids, {(1, 0)})


def test_current_query_and_symmetric_baselines():
    for q in (0, 1):
        pairs = study.donors(q)
        assert len(set(pairs)) == 8
        assert pairs[2] == (2*q,)*3 and pairs[7] == (2*q+1,)*3
        for (k, v, r), (base, correct, x) in zip(pairs, study.DESIGN, strict=True):
            assert k % 2 == base == r % 2
            assert k // 2 == (q if correct else 1-q)
            assert v % 2 == x and v // 2 == r // 2 == q


def test_interaction_sign_selection_and_failure():
    rows = [[a*13 - b*8 + c*6 + (a+q)*b*c for a, b, c in study.DESIGN] for q in (0, 1)]
    assert study.interaction(rows) == pytest.approx(1)
    scaled = [[-2*x for x in v] for v in rows]
    segment = dict(effects={"002.001": scaled, "001.000": rows, "000.001": rows})
    result = study.ranking([segment]*study.COUNT)
    assert [v["group"] for v in result] == ["000.001", "001.000", "002.001"]
    assert result[-1]["mean"] == -2 and result[-1]["negative"] == study.COUNT
    with pytest.raises(ValueError):
        study.ranking([segment])
    with pytest.raises(ValueError):
        study.interaction([rows[0]])
    with pytest.raises(ValueError):
        study.interaction([[float("nan")]*8, rows[0]])
