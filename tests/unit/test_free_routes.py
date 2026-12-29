from types import SimpleNamespace

import pytest
import torch

from ocr_mech.metrics.free_routes import foreign, paired_units, summarize
from ocr_mech.tracing.free_routes import identity_error, layout, mix


def test_free_route_masks_and_mutable_state_isolation():
    x = torch.arange(30).reshape(5, 1, 3, 2)
    kv = SimpleNamespace(keys=x, values=x + 100)
    linear = SimpleNamespace(
        conv_states={0: x + 200}, recurrent_states={0: x + 300}, has_previous_state={0: True}
    )
    cache = SimpleNamespace(layers=[kv, linear])
    mask = torch.tensor([False, True, False])
    assert identity_error(cache, mask, 5) == 0
    patched = mix(cache, mask, torch.tensor([[3, 2, 4], [0, 0, 0]]))
    assert patched.layers[0].keys[:, 0, :, 0].tolist() == [[12, 20, 16], [0, 2, 4]]
    assert patched.layers[1].conv_states[0][0, 0, 0, 0] == 224
    patched.layers[1].recurrent_states[0].zero_()
    patched.layers[0].keys.zero_()
    assert linear.recurrent_states[0].min() == 300
    assert int(kv.keys.max()) == 29
    assert layout(True)["top.donor_non_image"] == (0, 3, 3)
    assert layout(False)["bottom.image"] == (2, 0, 0)
    assert "top.memory" not in layout(False)


def test_matched_donor_blocks_and_exclusive_text():
    pair = [dict(sample_id="A", gt="ABCD"), dict(sample_id="B", gt="EFGH")]
    donor = [dict(sample_id="C", gt="ABCD"), dict(sample_id="D", gt="WXYZ")]
    assert not foreign("ABCD", pair, donor)
    assert foreign("WXYZ", pair, donor)
    assert paired_units([0, 1, 2, 2]) == [0.5, 2]
    with pytest.raises(ValueError):
        paired_units([1, 1, 0])

    def scene(a, b):
        rows = {}
        for name, (i, p, _) in layout(False).items():
            text = a + b if not i else (a if i == 1 else b)
            rows[name] = dict(ids=[i, p], pred=text, truncated=False)
        return dict(predictions=rows, identity=0.0, duplicate=0.0)

    def record(x, y):
        a, b = (r["gt"] for r in x)
        return dict(
            ids=[r["sample_id"] for r in x + y],
            trials=dict(ab=scene(a, b), ba=scene(b, a)),
        )

    results = list(summarize([record(pair, donor), record(donor, pair)], [pair, donor], "model"))
    values = {(r["method"], r["reference"], r["metric"]): r["mean"] for r in results}
    assert values["full", "", "both"] == 1
    assert values["image", "prompt", "switch"] == 1
    assert all(r["groups"] == 1 for r in results)
