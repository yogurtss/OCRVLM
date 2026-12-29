import numpy as np
import pytest
from PIL import Image

from ocr_mech.data.margin_exchange import Margin, conditions, match
from ocr_mech.metrics.margin_exchange import hits, summarize


def record(index=1, side="above", slope=0.2, size=(128, 32)):
    return Margin(str(index), str(index), index, index + 200, side, slope, 0.25, *size)


@pytest.mark.parametrize("side", ["above", "below"])
def test_exchange_touching_only_the_forbidden_side_and_rgb_histogram(side):
    a = record(side=side)
    b = record(2, side=side, slope=-0.15, size=(123, 27))
    rng = np.random.default_rng(234)
    rgb = rng.integers(0, 255, size=(32, 128, 3), dtype=np.uint8)
    donor = np.full((27, 123, 3), 0, dtype=np.uint8)
    donor[b.mask()] = [1, 2, 3]
    views, notes = conditions(Image.fromarray(rgb), a, Image.fromarray(donor), b)
    assert notes["support"] == 1
    for name in ("original", "duplicate", "swapped", "blank", "reflected", "swapped_reflected"):
        assert np.array_equal(np.asarray(views[name])[~a.mask()], rgb[~a.mask()])
    assert np.all(np.asarray(views["swapped"])[a.mask()] == [1, 2, 3])
    for name, control in (("original", "reflected"), ("swapped", "swapped_reflected")):
        for row, other in zip(np.asarray(views[name]), np.asarray(views[control]), strict=True):
            assert sorted(map(tuple, row)) == sorted(map(tuple, other))


def test_zero_depth_donor_columns_only_leave_background():
    a = record(1, slope=0)
    b = record(2, slope=0.9)
    host = Image.new("RGB", (128, 32), "white")
    donor = Image.new("RGB", (128, 32), "black")
    views, notes = conditions(host, a, donor, b)
    assert 0 < notes["support"] < 1
    assert np.all(np.asarray(views["swapped"])[:, 0] == 255)
    with pytest.raises(ValueError, match="side"):
        conditions(host, a, donor, record(side="below"))


def test_matching_uses_each_crop_once_and_requires_one_orientation():
    items = [record(1), record(2), record(3), record(4, side="below"), record(201)]
    first = match(items)
    assert first == match(items[::-1])
    used = [i for pair in first for row in pair for i in (row.index, row.neighbor)]
    assert len(set(used)) == len(used)
    assert first and all(a.side == b.side for a, b in first)


def test_transfer_excludes_foreign_central_words_and_bootstraps_pairs():
    target, own, alien = "中心内容", "上边内容", "增加效应"
    reads = {
        k: dict(pred=v, ids=[1], truncated=False)
        for k, v in dict(
            original=own + target, duplicate=own + target, blank=target,
            swapped=alien + target, reflected=target, swapped_reflected=target,
            original_filtered=target, swapped_filtered=target,
        ).items()
    }
    item = hits(reads, target, own, alien, [], "above")
    assert item["effects"]["identity"] == item["effects"]["switched"] == 1
    assert item["items"]["swapped"]["alien_ordered"] == 1
    excluded = hits(reads, target, own, alien, [alien], "above")
    assert excluded["identifiable"] == excluded["items"]["swapped"]["alien"] == 0
    for entry in (item, excluded):
        entry.update(support=.8, area=.2, original_masked=True, swapped_masked=True)
    table = list(summarize([[item, excluded]]))
    v = next(r for r in table if r["metric"] == "new_vs_reflected")
    assert v["pairs"] == 1 and v["n"] == 2 and v["mean"] == 0.5
    with pytest.raises(ValueError):
        list(summarize([[item]]))
