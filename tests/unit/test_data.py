from pathlib import Path
import random

import pytest
from ocr_mech.config import load
from ocr_mech.data.align import AlignmentError, candidates, evidence
from ocr_mech.data.templates import groups
from ocr_mech.data.shuffle import draw_indices, swap, variants
from ocr_mech.experiments.case import evaluate

ROOT = Path(__file__).resolve().parents[2]


def test_box_to_tokens_after_merge():
    mapping = evidence((120, 60), (40, 0, 80, 30), (1, 4, 6), 2, range(10, 16))
    assert mapping.raw == (2, 3, 8, 9)
    assert mapping.merged == (1,)
    assert mapping.target == (11,)
    with pytest.raises(AlignmentError):
        evidence((120, 60), (40, 0, 80, 30), (1, 4, 6), 2, range(10, 15))


@pytest.mark.parametrize(
    "encoded,reason",
    [([9], "prefix_retokenized"), ([1, 2, 3], "not_single_token"), ([1, 4], "identical_ids")],
)
def test_token_boundary_errors(encoded, reason):
    with pytest.raises(AlignmentError, match=reason):
        candidates({"x": [1], "xa": encoded, "xb": [1, 4]}.__getitem__, "x", "ab")


def test_split_isolation_and_quartets():
    config = load(ROOT / "configs/full.yaml")
    seen = {}
    for group in groups(config):
        for r in group:
            assert seen.setdefault(r["template_id"], r["split"]) == r["split"]
        if len(group) == 4:
            assert {r["visual"] + r["prior"] for r in group} == {"AA", "AB", "BA", "BB"}
    assert len(seen) == 20
    assert set(seen.values()) == {"discovery", "selection", "heldout"}


def test_reference_and_nested_transpositions():
    cfg = load(ROOT / "configs/cases/reading_order.yaml")
    items = list(variants(cfg))
    assert items == list(variants(cfg))
    text = items[0][0]["canonical"]
    reference = swap(text, items[1][2])
    assert (
        reference
        == "研表究明，汉字的序顺并不定一会影阅响读。比如当看你完这句话后，才发这现里的字全是都乱的。"
    )
    assert set(items[2][2]) < set(items[3][2]) < set(items[4][2])
    for item, name, indices in items:
        changed = swap(text, indices)
        assert sum(a != b for a, b in zip(text, changed)) == 2 * len(indices)
        assert swap(changed, indices) == text
    assert evaluate(reference, text, text, items[1][2])["restored"] == 7
    assert evaluate(reference, text, reference[:-1], items[1][2])["faithful"] == 7
    result = evaluate(reference, text, reference[:1] + reference[2:], items[1][2])
    assert result["unaligned"] == 1
    assert result["faithful"] == 6


def test_disallow_overlapping_or_impossible_swaps():
    with pytest.raises(ValueError):
        swap("甲乙丙", [0, 1])
    with pytest.raises(ValueError):
        swap("甲，乙", [0])
    with pytest.raises(ValueError):
        draw_indices("甲乙，丙丁", 1, random.Random(0), True)


@pytest.mark.parametrize("profile,blocks", [("pilot", 80), ("full", 400)])
def test_evidence_crossed_with_prompt(profile, blocks):
    cfg = load(ROOT / f"configs/{profile}.yaml")
    by_text, normal = {}, []
    for group in groups(cfg):
        if len(group) == 4:
            by_text.setdefault(tuple(row["gt"] for row in group), []).append(
                group[0]["evidence_level"]
            )
        else:
            normal.append(group[0]["gt"])
    assert len(by_text) == blocks
    assert all(sorted(values) == sorted(cfg["limits"]["evidence"]) for values in by_text.values())
    assert len(set(normal)) == len(normal) == cfg["limits"]["groups"]
