import pytest
import torch

from ocr_mech.interventions import ctc_stability as c


def primary():
    return {
        "route": "spans",
        "pred": "bcd",
        "line_read": "bcd",
        "regions": [(0, 1, 0, 1), (2, 3, 2, 3)],
        "selected": 3,
        "cover_edges": [
            dict(position=j, a=a, b=a | (1 << j), ctc=3, full=-2, sum=-0.5)
            for j, a in ((0, 0), (0, 2), (1, 0), (1, 1))
        ],
    }


def test_translation_keeps_every_source_pixel():
    x = torch.arange(3 * 48 * 9).view(1, 3, 48, 9)
    batch = c.translated(x)
    assert batch.shape == (5, 3, 48, 13)
    for i in range(5):
        assert torch.equal(x[0], batch[i, :, :, i : i + 9])
    assert torch.equal(batch[0, :, :, -4:], batch[-1, :, :, :4])
    with pytest.raises(ValueError):
        c.translated(x[:, :, :47])


def test_veto_uses_all_contexts_and_reverses_only_selected_span():
    p = primary()
    texts = c.candidates("ace", p, "bcd")
    assert texts == ["ace", "bce", "acd", "bcd"]
    # Position 0 would pass in its original context, but fails after position 1 is changed.
    centered = [-10, -7, -5, -3]
    moved = [-10, -7, -5, -5]
    effects = c.evidence(p, [moved, moved, centered, moved, moved], 1.1)
    assert effects[0]["shift_mean"] < 1.1 < effects[0]["shift_center"]
    assert effects[1]["shift_all"] > 1.1
    assert c.revert(texts, p, [0]) == "acd"
    assert c.revert(texts, p, []) == "bcd"
    with pytest.raises(ValueError):
        c.revert(texts, p, [0, 0])
    p["cover_edges"].pop()
    with pytest.raises(ValueError):
        c.evidence(p, [moved] * 5, 1.1)


def test_partial_and_ineligible_rows_do_not_activate():
    p = primary()
    assert not c.candidates("ace", p, "bcd.")
    assert not c.candidates("ace", dict(p, route="scope"), "bcd")
    assert c.evidence(p, [[None, 0, 0, 0]] * 5, 1) == {}
    with pytest.raises(ValueError):
        c.evidence(p, [[0, 1, 2, 3]], 1)
