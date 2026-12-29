from types import SimpleNamespace

import numpy as np
from PIL import Image

from ocr_mech.interventions.paragraph_coverage import (
    controls,
    ordered_evidence,
    review,
    should_check,
    survey,
)


def stripes():
    gray = np.full((100, 240), 237, dtype=np.uint8)
    for y in range(8, 90, 20):
        gray[y : y + 11, 6:229:3] = 38
    return Image.fromarray(gray).convert("RGB")


def entry(t, cap=False):
    return dict(pred=t, n_tokens=len(t), at_limit=cap)


def trace(a, b, c):
    return dict(views=dict(full=a, upper=b, lower=c))


def test_estimate_blank_and_paragraph():
    info = survey(stripes())
    assert len(info["peaks"]) == 5
    assert 38 < info["cut"] < 62
    assert should_check(info, entry("abc"))
    assert not should_check(info, entry("a" * 50))
    assert should_check(info, entry("a" * 50, True))
    assert not survey(Image.new("L", (300, 120), 0))
    assert not should_check({}, entry("abc", True))


def test_evidence_from_different_physical_crops():
    assert ordered_evidence("abcd", "abcdefghi", "abcd", "efghi")
    assert not ordered_evidence("abcd", "efghiabcd", "abcd", "efghi")
    assert not ordered_evidence("efghi", "abcdefghi", "abcd", "efghi")
    assert not ordered_evidence("abcd", "abcdabcd", "abcd", "abcd")
    assert not ordered_evidence("abc", "abcdefg", "abcd", "defg")


def test_full_candidate_rejected_when_extra_text_is_unsupported():
    a, b, c = entry("ABCDEFGH"), entry("ABCD"), entry("EFGH")
    out, why = controls(b, trace(a, b, c))
    assert out["paragraph_coverage"] == a["pred"] and why == "extended"
    assert out["paragraph_join"] == "ABCD\nEFGH"
    wrong, why = controls(b, trace(entry("ABCD" + "Z" * 17 + "EFGH"), b, c))
    assert wrong["paragraph_coverage"] == b["pred"] and why == "distance"
    assert wrong["paragraph_anchors"] != b["pred"]
    bad, why = controls(b, trace(a, b, dict(c, at_limit=True)))
    assert why == "invalid_parts" and bad["paragraph_coverage"] == b["pred"]
    bad, why = controls(b, trace(dict(a, at_limit=True), b, c))
    assert why == "invalid_full" and bad["paragraph_coverage"] == b["pred"]


def test_native_full_read_never_joined_for_primary():
    calls = []
    outputs = iter(["AB CD ef gh", "aB CD", "ef gh"])
    adapter = SimpleNamespace(
        kwargs={
            "processor_kwargs": {
                "images_kwargs": {"size": {"shortest_edge": 100, "longest_edge": 100000}}
            }
        },
        prepare=lambda image, row: image.size,
    )

    def emit(batch, task, limit, method):
        assert task == "text" and method == "baseline"
        calls.append(batch)
        text = next(outputs)
        return text, len(text), {}

    # Mismatch in case can remove the only upper anchor.
    assert review(adapter, emit, stripes(), entry("ABCD"), 50)[0] == "ABCD"
    assert len(calls) == 3
    assert review(adapter, emit, stripes(), entry("X" * 60), 80)[0] == "X" * 60
    assert len(calls) == 3
