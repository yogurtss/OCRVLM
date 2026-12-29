from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.interventions.line_scope import Band
from ocr_mech.metrics import reader_contrast as metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import probe_grid_auxiliary as aux
from score_grid_auxiliary import predictions, verify_image


def rows(source="casia_hwdb2"):
    return [dict(sample_id=k, source=source, gt="ab", group_id="same" if k < 2 else "last")
            for k in range(3)]


def test_mask_effect_is_error_reduction_with_shared_denominator():
    a = {0: "abc", 1: "a", 2: "ab"}
    b = {0: "ab", 1: "ab", 2: "ab"}
    c = {0: "x", 1: "abcd", 2: "ab"}
    d = {0: "ab", 1: "ab", 2: "xx"}
    # PP6 saves two, VLM saves four in the first group and loses two in the other.
    for source, name in [("casia_hwdb2", "ar"), ("viscgec", "cer")]:
        r = metrics.outcomes(rows(source), [c, d])
        assert r["metric"] == name and r["saved"] == 2
        assert r["gain"] == pytest.approx(2 / 6)
        assert (r["rescued"], r["harmed"], r["groups"]) == (2, 1, 2)
        s = metrics.outcomes(rows(source), [a, b, c, d], interaction=True)
        assert s["count_before"] == s["count_after"] == 2
        assert s["saved"] == 0 and s["saved_without_best"] == -2
        assert s["rescued"] is None and s["probability"] == 1
        assert (s["ci_low"], s["ci_high"]) == (-1, 0.5)
        t = metrics.outcomes(rows(source), [b, b, a, b], interaction=True)
        assert t["gain"] == pytest.approx(2 / 6)
        assert t["probability"] == 1  # Two lines changed in only one group.
    with pytest.raises(ValueError, match="one line source"):
        metrics.outcomes(rows()[:1] + rows("viscgec")[1:], [c, d])


def prepared():
    def system(cap):
        return {
            "baseline": {i: dict(pred="xx", at_limit=i == cap) for i in range(3)},
            "grid_line": {i: dict(pred="ab", masked_input=True) for i in range(3)},
            "grid_fields": {i: dict(pred="ac", masked_input=True, line_read="xx" if i else None)
                            for i in range(3)},
        }

    return {i: dict(raw="xx", pred="ab", masked=True) for i in range(3)}, {
        "v": system(0), "w": system(1),
    }


def test_logged_read_does_not_replace_standalone_and_caps_excluded_symmetrically():
    pp, models = prepared()
    results = list(metrics.compare(rows(), pp, models))
    assert len(results) == (1 + 2 * 5) * 2
    assert {r["n"] for r in results if r["subset"] == "uncapped"} == {1}
    item = next(r for r in results if r["comparison"] == "joint_vs_pp6")
    assert item["n"] == 3 and item["drift"] == item["logged"] == 2
    assert item["saved"] == -3 and item["harmed"] == 3
    assert item["count_before"] == 0


@pytest.mark.parametrize("problem", ["missing", "mask", "auxiliary", "duplicate"])
def test_nonpaired_comparisons_are_rejected(problem):
    pp, models = prepared()
    samples = rows()
    if problem == "missing":
        models["w"]["grid_fields"].pop(1)
    elif problem == "mask":
        models["v"]["grid_line"][2]["masked_input"] = False
    elif problem == "auxiliary":
        pp.pop(0)
    else:
        samples.append(samples[0])
    with pytest.raises(ValueError):
        list(metrics.compare(samples, pp, models))


def test_unmasked_reuses_one_call_and_pixel_changes_are_detected():
    image = Image.new("RGB", (24, 12), "white")
    image.putpixel((0, 0), (0, 0, 0))
    b = Band(0.2, 0.25, 0.75, 1, 0.8)
    changed = b.isolate(image)
    calls = []

    def observe(im):
        calls.append(im)
        return ("ab", None)

    reader = SimpleNamespace(read=observe)
    assert aux.read_pair(reader, image, changed, False)["pred"] == "ab"
    aux.read_pair(reader, image, changed, True)
    assert calls == [image, image, changed]
    row = dict(sample_id=1, pixels=pixel_hash(image), result=pixel_hash(changed),
               masked=True, raw="aa", pred="ab")
    assert row["pixels"] != row["result"]
    assert aux.check([row], [dict(sample_id=1)]) == {1: row}
    line = dict(masked_input=True, band=asdict(b))
    verify_image(image, line, row)
    with pytest.raises(ValueError, match="RGB"):
        verify_image(image, line, dict(row, result=row["pixels"]))
    with pytest.raises(ValueError, match="selection"):
        verify_image(image, line, dict(row, masked=False))
    with pytest.raises(ValueError, match="Unmasked"):
        aux.check([dict(row, masked=False)], [dict(sample_id=1)])


def test_veto_rejoins_correct_reader_without_inventing_a_logged_read():
    systems = {
        "baseline": {1: dict(pred="original")},
        "evidence_lines": {1: dict(line_read="unmasked")},
        "line_prefilter": {1: dict(pred="first", masked_input=True)},
        "filtered_fields": {1: dict(pred="second", masked_input=True, line_read="masked")},
    }
    fields = {1: dict(pred="checked")}
    row = dict(sample_id=1)
    base, single, joint = predictions(row, systems, fields, True)
    assert base["pred"] == single["pred"] == "original"
    assert joint["pred"] == "checked" and joint["line_read"] == "unmasked"
    assert not single["masked_input"] and not joint["masked_input"]
    assert "line_read" not in fields[1]
    _, single, joint = predictions(row, systems, fields, False)
    assert joint["line_read"] == "masked" and single["pred"] == "first"
    systems["grid_line"], systems["grid_fields"] = {1: single}, {1: joint}
    assert predictions(row, systems, None, True)[1:] == (single, joint)


def test_prespecified_family_does_not_grow_with_cpu_repeats():
    models = ("a", "b", "c")
    names = [("pp6", "pp6_mask")] + [(m, t) for m in models for t in metrics.TESTS]
    design = [
        dict(model=m, comparison=t, cohort=g, dataset=d, probability=Fraction(1, 1000),
             device=device, subset=subset)
        for m, t in names for g in ("cells", "transfer") for d in (metrics.CASIA, metrics.VIS)
        for device in ("cuda:0", "cpu") for subset in ("all", "uncapped")
    ]
    with pytest.raises(ValueError, match="paired family"):
        metrics.adjust([dict(s) for s in design[1:]], models)
    metrics.adjust(design, models)
    assert sum("p_holm" in r for r in design) == 40
    for r in design:
        if r["device"] == "cuda:0" and r["subset"] == "all":
            assert r["p_holm"] == 0.04
        else:
            assert "p_holm" not in r
