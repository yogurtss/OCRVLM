import numpy as np
import pytest

from ocr_mech.metrics.ink_visibility import high_low, stratify, visibility


def test_ink_and_area_differ_and_source_to_target_direction_is_preserved():
    image = np.full((10, 8), 255, dtype=np.uint8)
    image[2:5, :] = 0
    top = visibility(image, (10, 8), [[1, 0, 0], [0, 1, -5]], 0.2)
    bottom = visibility(image, (10, 8), [[1, 0, 0], [0, 1, 5]], 0.2)
    assert top == dict(area=0.5, ink=0)
    assert bottom == dict(area=0.5, ink=1)
    with pytest.raises(ValueError):
        visibility(image, (10, 8), [[1, 0], [0, 1]], 0.2)


def test_group_bootstrap_preserves_shared_blocks_and_single_stratum():
    groups = ["file1", "file1", "file2", "file2"]
    y = high_low(groups, [1, 0, 1, 0], [1, 0, 1, 0], draws=100)
    assert y["valid"] == 100
    assert y["low"] == y["high"] == y["difference"] == 1
    assert not high_low(groups, [0] * 4, [0] * 4)["valid"]
    with pytest.raises(ValueError):
        high_low(groups, [0] * 3, [0] * 4)


def test_bin_boundaries_and_high_low():
    rows = [
        dict(value=v, group=i, donor=int(v > 0.25), control=0, target=1)
        for i, v in enumerate((0.05, 0.10, 0.25, 0.50, 1.0))
    ]
    table = list(stratify(rows))
    assert [r["n"] for r in table] == [2, 1, 1, 1, 5]
    assert table[-1]["difference"] == 1
    assert table[-1]["n_high"] == 2 and table[-1]["n_low"] == 3
