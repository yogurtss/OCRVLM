import numpy as np
import pytest
from PIL import Image

from ocr_mech.interventions.paragraph_edge import cut_edges, choices, deletion


def sample(side):
    pixels = np.full((60, 128), 240, dtype=np.uint8)
    pixels[23:31, ::3] = 5
    if side:
        pixels[0:5, ::4] = 5
    return Image.fromarray(pixels[::-1] if side == "bottom" else pixels)


def test_only_cut_line_is_removed_and_interior_digits_stay_intact():
    kept = "First 234 word.\r\n   Next 89 words"
    removed = "Last 56 segment"
    base = dict(pred=removed + "\r\n" + kept, at_limit=False)
    alt = dict(grid_attempt=True, alternate=kept)
    assert cut_edges(sample("top")) == {"top"}
    assert cut_edges(sample("bottom")) == {"bottom"}
    assert not cut_edges(sample(None))
    reads, decision = choices(sample("top"), base, alt, base, base)
    assert reads["edge_only"] == reads["paragraph_scope"] == kept and decision == "drop_top"
    for side in (None, "bottom"):
        assert choices(sample(side), base, alt)[0]["edge_only"] == base["pred"]
    assert not deletion(base["pred"], kept.replace("234", "235"))
    assert deletion(kept + "\r\n" + removed, kept) == ("bottom", kept)
    assert not deletion("test strings\ntest strings", "test strings")


def test_neither_repeat_nor_expansion_silently_selects_an_unverified_trim():
    raw = "Paragraph body"
    alt = dict(grid_attempt=True, alternate="Note 892\n" + raw)
    base = dict(pred=raw, at_limit=False)
    assert choices(sample("top"), base, alt, dict(pred=alt["alternate"]))[0]["edge_extent"] == raw
    item = dict(pred=alt["alternate"], at_limit=True)
    assert (
        choices(sample("top"), item, dict(grid_attempt=True, alternate=raw))[0]["edge_only"]
        == item["pred"]
    )
    with pytest.raises(ValueError):
        choices(sample("top"), dict(base, task="table"), alt)
