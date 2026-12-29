from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_fixed_band as strip


@pytest.mark.parametrize("h", [7, 10, 19, 35])
def test_strip_preserves_size_and_pixel_centers(h):
    source = np.repeat(np.arange(h, dtype="uint8")[:, None, None], 12, axis=1)
    image = Image.fromarray(source.repeat(3, axis=2))
    result = strip.fixed(image)
    assert image.size == result.size
    assert [result.getpixel((3, i))[0] for i in range(h)] == [
        i if 0.2 <= (i + 0.5) / h <= 0.8 else (h - 1) // 2 for i in range(h)
    ]


def test_original_mini_requires_all_identities():
    rows = [dict(sample_id=k, image=k + ".png", gt=k, task="text", group_id="g") for k in "abc"]
    assert strip.select(rows, [rows[2], rows[0]], 2) == {"a", "c"}
    for subset in (rows, [rows[0]] * 2, [rows[0], dict(rows[1], image="other")],
                   [rows[0], dict(rows[1], sample_id="d")]):
        with pytest.raises(ValueError):
            strip.select(rows, subset, 2)


def test_change_gate_and_boundary_separately():
    raw = dict(pred="full", at_limit=False, token_ids=[1])
    fixed = dict(pred="part", at_limit=True)
    grid = dict(raw, masked_input=False)
    inactive = strip.decisions(False, raw, grid, fixed)
    assert inactive["gated_fixed"] == raw
    assert inactive["fixed"] == fixed
    grid = dict(raw, masked_input=True, pred="tilted", token_ids=[2])
    active = strip.decisions(True, raw, grid, fixed)
    assert active["gated_fixed"] == fixed
    assert active["grid_line"] == grid
    with pytest.raises(ValueError):
        strip.decisions(False, raw, grid, fixed)
    with pytest.raises(ValueError):
        strip.decisions(False, raw, dict(grid, masked_input=False), fixed)
