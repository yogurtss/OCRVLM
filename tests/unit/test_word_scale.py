from fractions import Fraction
from pathlib import Path
import sys

from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import probe_word_scale as probe


def test_widening_changes_only_the_border_and_preserves_offsets():
    word = Image.new("RGB", (37, 12), "black")
    word.putpixel((2, 3), (240, 100, 77))
    for h in (1, 4):
        small = probe.frame(word, 28, h)
        large = probe.frame(word, 28, h, 2)
        assert small.size == (896, 168) and large.size == (1792, 336)
        assert large.crop((448, 84, 1344, 252)).tobytes() == small.tobytes()
    original = probe.background(word, (60, 40), (9, 2))
    assert original.crop((9, 2, 46, 14)).tobytes() == word.tobytes()
    with pytest.raises(ValueError, match="does not fit"):
        probe.background(word, (15, 20))


def test_extreme_ratios_do_not_crop_and_invalid_grids_fail():
    image = Image.new("RGB", (999, 2), "black")
    view = probe.frame(image, 4)
    assert view.getpixel((0, 11)) == view.getpixel((127, 11)) == (0, 0, 0)
    with pytest.raises(ValueError):
        probe.frame(image, 0)


def test_patch_grid_reconciles_both_orders_and_rejects_tiny_changes():
    raster = torch.arange(12 * 64, dtype=torch.float32).reshape(-1, 1, 1, 1)
    grouped = raster.view(6, 2, 32, 2).transpose(1, 2).reshape(-1, 1)
    grid = torch.tensor([[1, 12, 64]])
    a, b = [probe.patch_grid(dict(image_grid_thw=grid, pixel_values=x), 2)
            for x in (raster, grouped)]
    assert torch.equal(a, b) and list(a[0, 0]) == [0, 1, 64, 65]
    large = torch.zeros(12, 64, 4)
    large[3:9, 16:48] = b
    probe.verify_patches(a, large)
    large[3, 16, 0] += 1e-5
    with pytest.raises(ValueError, match="changed"):
        probe.verify_patches(a, large)
    with pytest.raises(ValueError, match="grid"):
        probe.patch_grid(dict(image_grid_thw=grid, pixel_values=grouped[:-1]), 2)


def item(s):
    return dict(pred=s, truncated=False, ids=[len(s)])


def row(k, gt, alt, group=1):
    return dict(sample_id=k, group_id=group, meta=dict(pair=k), gt=gt, alternative=alt)


def test_eligibility_stays_on_historical_raw_and_all_rows_remain():
    cases = [row(0, "abc", "xyz"), row(1, "x", None)]
    results = [dict(raw=item("xbC"), frame=item("abc")), dict(raw=item("x"), frame=item("X"))]
    past = [dict(raw=item("xbc"), auxiliary="abc", gap=item("xbc")),
            dict(raw=item("x"), auxiliary="x", gap=None)]
    stats = list(probe.summary("repeat", cases, results, past))
    assert len(stats) == 6 and all(r["raw_drift"] == 1 for r in stats)
    raw, chosen = stats[0], stats[1]
    assert raw["exact"] == chosen["exact"] == 1
    assert chosen["case_or_format_harmed"] == 1 and chosen["after_format"] == 2
    assert chosen["rescued"] == chosen["harmed"] == 1
    assert chosen["test"] == 1
    assert stats[-1]["reference"] == "gap" and stats[-1]["exact"] == 2


def test_template_pairs_distinguish_reading_both_from_always_predicting_regular(monkeypatch):
    monkeypatch.setattr(probe, "SIZES", dict(regular=1, changed=1))
    cases = dict(regular=[row(1, "cat", "cet")], changed=[row(1, "cet", "cat")])
    output = dict(regular=[dict(raw=item("cat"), frame=item("cat"))],
                  changed=[dict(raw=item("cat"), frame=item("cet"))])
    old, new = probe.paired_words(cases, output)
    assert old["both_regular"] == 1 and old["both_correct"] == 0
    assert new["both_correct"] == 1 and new["different"] == 1
    cases["changed"][0]["group_id"] = 2
    with pytest.raises(ValueError, match="pairing"):
        list(probe.paired_words(cases, output))


def test_exchange_family_excludes_known_layout_checks_and_rejects_partial_input():
    tests = [dict(model=m, suite=s, test=Fraction(1, 80)) for m in probe.MODELS
             for s in probe.SIZES if s != "siblings"]
    with pytest.raises(ValueError, match="family"):
        probe.adjust(tests[:-1])
    probe.adjust(tests)
    assert len(tests) == 15
    assert {r["p_holm"] for r in tests} == {15 / 80}
