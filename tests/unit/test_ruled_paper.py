from dataclasses import asdict

import numpy as np
from PIL import Image, ImageOps
import pytest

from ocr_mech.interventions.line_scope import Band
from ocr_mech.interventions.ruled_paper import compatibility_change, rule_support, veto
from ocr_mech.metrics.line_arbitration import choose


def paper(bottom=True, upper=True):
    a = np.full((82, 702), 255, dtype=np.uint8)
    a[23:51, 20:604:5] = 0
    a[-8:, 20:604:4] = 0
    x = np.arange(a.shape[1])
    offset = np.rint(np.linspace(-3.3, 3.3, len(x))).astype(int)
    if upper:
        a[offset + 5, x] = 0
    if bottom:
        a[offset + 76, x] = 0
    return Image.fromarray(a)


@pytest.mark.parametrize("invert", (False, True))
def test_coverage_requires_both_edges(invert):
    img = paper()
    if invert:
        img = ImageOps.invert(img)
    assert min(rule_support(img)) > 0.95
    assert min(rule_support(paper(bottom=False))) < 0.3
    # A tilted scan can graze the top of the letters without suggesting a rule.
    assert min(rule_support(paper(upper=False))) < 0.03
    assert rule_support(Image.new("L", (1, 1))) == (0.0, 0.0)


@pytest.mark.parametrize("route", ("center", "shorter"))
def test_veto_does_not_invoke_fallback(route):
    old = dict(pred="正文在这一行", n_tokens=10, at_limit=False)
    clipped = dict(pred="这一行")
    new = ("这一行", 3, dict(route=route, triggers=1))
    pred, n, meta = veto(paper(), old, new)
    assert pred == old["pred"] and n == 10
    assert meta["route"] == "ruled" and meta["triggers"] == 0
    assert veto(paper(False), old, new)[0] == "这一行"
    assert choose(paper(), old, clipped, clipped, clipped, {}) == (old, old, old)
    field = ("扩展", 2, dict(route="fields"))
    assert veto(paper(), old, field) == field
    assert choose(paper(), old, old, old, clipped, {})[:2] == (old, clipped)
    with pytest.raises(ValueError):
        veto(paper(), old, new, threshold=1.01)
    with pytest.raises(ValueError, match="Inconsistent"):
        choose(paper(), old, clipped, clipped, old, {})


def test_formatting_does_not_override_content_or_previous_refusal():
    old = dict(pred="保留，逗号", at_limit=False)
    alt = "保留,逗号"
    assert compatibility_change(old["pred"], alt)
    assert not compatibility_change(old["pred"], "保留逗号")
    trace = dict(masked=alt, band=asdict(Band(0, -1, 0.8, 0, 0.75)))
    one, both, fmt = choose(paper(False), old, old, old, old, trace)
    assert one == both == old and fmt["pred"] == alt
    assert choose(paper(), old, old, old, old, trace)[2] == old
    assert choose(paper(False), old, dict(pred="删"), old, old, trace)[2] == old
    cap = dict(old, at_limit=True)
    assert choose(paper(False), cap, cap, cap, cap, trace)[2] == cap
