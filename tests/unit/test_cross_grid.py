from dataclasses import asdict
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest

from ocr_mech.interventions import cell_grid
from ocr_mech.interventions.line_scope import Band

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import probe_cross_grid as probe
from score_cross_grid import evaluate, select


@pytest.mark.parametrize("slope", [-0.8, 0, 0.25])
def test_effective_height_counts_pixels_kept_at_the_image_boundary(slope):
    # The background median of the half-black image differs from every pixel.
    pixels = np.zeros((25, 36, 3), dtype=np.uint8)
    pixels[:, 18:] = 255
    band = Band(slope, -0.1, 0.78, 0, 0.73)
    image = Image.fromarray(pixels)
    kept = (np.asarray(band.isolate(image)) == pixels).all(axis=2)
    assert probe.support_fraction(image.size, band) == kept.mean()


def test_regular_or_crossing_lines_never_undo_existing_protections():
    for flags in product([False, True], repeat=5):
        full, wide, regular, both, shorter = flags
        masks = probe.choices(*flags)
        assert masks["wide"] >= masks["pattern"] >= masks["cross"] >= masks["relative"]
        assert masks["grid"] != full
        if both and (full or shorter):
            assert not masks["relative"]
        if not both and not regular and not wide:
            assert masks["relative"]


def test_relative_height_only_applies_to_intersecting_short_strokes(monkeypatch):
    image = Image.new("RGB", (800, 80), "white")
    pen = ImageDraw.Draw(image)
    for x in range(60, 401, 80):
        pen.line([(x, 14), (x, 65)], fill="black", width=3)
    info = dict(masked_input=True, top_rule=0.3, bottom_rule=0.4,
                band=asdict(Band(0, 0.125, 0.875, 0, 0.9)))
    monkeypatch.setattr(probe.line_prefilter, "prepare_line", lambda im: (im, info))
    assert not cell_grid.detect(image)
    assert probe.spaced(cell_grid.fences(image, support=0.6))
    masks, meta = probe.decision(image)
    assert meta["fraction"] == 0.75
    assert masks == dict(grid=True, wide=True, pattern=True, cross=True, relative=False)
    info["top_rule"] = 0.29
    assert all(probe.decision(image)[0].values())
    info["masked_input"] = False
    assert not any(probe.decision(image)[0].values())


def test_decode_uses_the_exact_band_once_and_retains_native_ids():
    image = Image.new("RGB", (32, 24), "white")
    image.putpixel((0, 3), (0, 0, 0))
    band = Band(0.1, 0.25, 0.75, 1, 0.8)
    info = dict(masked_input=True, band=asdict(band))
    calls = []

    def decode(pixels, task, limit, method):
        calls.append((pixels.getpixel((0, 3)), task, limit, method))
        return "text", 2, dict(token_ids=[3, 2])

    def review(path, meta, method, cache):
        assert meta["source"] == "unknown" and method == "grid_fields"
        base = cache["grid_line"]
        assert base["at_limit"] and base["token_ids"] == [3, 2]
        return base

    decoder = SimpleNamespace(
        cfg={"runtime": {"max_new_tokens": {"text": 2}}},
        adapter=SimpleNamespace(prepare=lambda im, meta: im), decode=decode, predict=review,
    )
    reader = SimpleNamespace(decoder=decoder)
    masked = probe.single(reader, None, image, info, True, True)
    raw = probe.single(reader, None, image, info, False, False)
    assert masked["fields"] == "text" and masked["at_limit"] and masked["ids"] == [3, 2]
    assert "fields" not in raw
    assert calls == [((255, 255, 255), "text", 2, "baseline"), ((0, 0, 0), "text", 2, "baseline")]
    with pytest.raises(ValueError, match="valid band"):
        probe.single(reader, None, image, dict(masked_input=False), True, False)


def test_unchanged_rule_reuses_old_output_and_changed_rule_counts_drift():
    row = dict(sample_id=7, group_id=1, gt="abcd", source="viscgec")
    masks = probe.choices(False, False, False, True, True)
    case = dict(different=True, suite="vis", index=0, masks=masks)
    original = {7: dict(pred="ab", fields="abc", ids=[1])}
    pair = dict(original=dict(pred="abcd", fields="abce", ids=[2]),
                masked=dict(pred="a", fields="ab", ids=[3]))
    pairs = {("vlm", "vis", 0): pair}
    res = {(r["rule"], r["reader"]): r
           for r in evaluate([row], {7: case}, pairs, "vlm", original)}
    assert len(res) == 8
    for r in res.values():
        assert r["drift_pred"] == r["drift_ids"] == 1
        if r["rule"] != "relative":
            assert r["changed"] == r["saved"] == r["paired_saved"] == 0
        elif r["reader"] == "single":
            assert (r["saved"], r["paired_saved"], r["unmasked"]) == (2, 3, 1)
            assert r["gain"] == 0.5
        else:
            assert r["saved"] == 0 and r["paired_saved"] == 1
    with pytest.raises(ValueError, match="missing its pair"):
        select([7], {7: dict(case, different=False)}, pairs, "vlm", original, "relative")


def test_double_rows_keep_a_distinct_denominator_and_report_complete_line_losses():
    rows = [dict(sample_id=0, group_id="page", gt="abcd\nefgh", tier="full",
                 meta=dict(first="abcd", second="efgh", complete=True))]
    old = {0: dict(pred="abcdefgh")}
    flags = probe.choices(True, False, False, False, False)
    cases = {0: dict(suite="double_test", index=0, different=True, masks=flags)}
    pairs = {("m", "double_test", 0): dict(original=old[0], masked=dict(pred="abcd"))}
    scores = list(evaluate(rows, cases, pairs, "m", old, double=True))
    assert len(scores) == 4
    for r in scores:
        assert r["requested_lines"] == 2 and r["level"] == "full"
        assert r["both_before"] == r["lost_both"] == r["lost_one"] == 1
        assert r["both_after"] == 0 and r["saved"] == r["paired_saved"] == -4
        assert r["gain"] == r["ci_low"] == r["ci_high"] == -0.5


def test_same_suite_does_not_mix_incomplete_and_complete_lines():
    whole = dict(sample_id=0, group_id="page", gt="abcd\nefgh", tier="full",
                 meta=dict(first="abcd", second="efgh", complete=True))
    part = dict(whole, sample_id=1, gt="abcd", tier="half", meta=dict(whole["meta"], complete=False))
    flags = dict.fromkeys(probe.RULES, False)
    cases = {i: dict(suite="double_test", different=False, masks=flags) for i in (0, 1)}
    old = {0: dict(pred="abcdefgh"), 1: dict(pred="abcdefgh")}
    with pytest.raises(ValueError, match="separately"):
        list(evaluate([whole, part], cases, {}, "m", old, double=True))
    with pytest.raises(ValueError, match="Inconsistent requested"):
        list(evaluate([dict(part, gt=whole["gt"])], cases, {}, "m", old, double=True))
    for r in evaluate([part], cases, {}, "m", old, double=True):
        assert r["level"] == "half" and r["requested_lines"] == 1
        assert r["chars"] == 4 and r["count_before"] == 4 and r["second_after"] == 1


def test_stored_pair_rejects_tampering(tmp_path):
    file = tmp_path / "test.json"
    pair = {"original": {"pred": "word"}, "masked": {"pred": "line"}}
    probe.save(file, dict(setup={}, input=3, result=pair, checksum=probe.fingerprint(pair)))
    assert probe.recorded(file, 3, {}) == pair
    with pytest.raises(ValueError, match="Changed decision"):
        probe.recorded(file, 2, {})
    altered = probe.read(file)
    altered["result"]["masked"]["pred"] = "word"
    probe.save(file, altered)
    with pytest.raises(ValueError, match="Changed decision"):
        probe.recorded(file, 3, {})
