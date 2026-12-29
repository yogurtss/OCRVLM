import itertools
from fractions import Fraction
from random import Random

import pytest

from ocr_mech.interventions.grid_choice import agreed_symbols, variants
from ocr_mech.metrics.grid_choice import minimum_page, scores


def test_minimum_page_is_not_a_mean_of_minima():
    # For the last region 1/3 is worse than 0 alone, yet lowers page Edit.
    costs = [[(10, 10)], [(0, 1), (1, 3)]]
    assert minimum_page(costs) == [0, 1]
    assert minimum_page([[(0, 2), (0, 3)]]) == [0]
    with pytest.raises(ValueError):
        minimum_page([[(0, 0)]])


def test_many_pages_against_exhaustive_assignment():
    def ratio(choices):
        d, n = map(sum, zip(*choices, strict=True))
        return Fraction(d, n)

    rng = Random(1103)
    for _ in range(120):
        page = []
        for _ in range(rng.randint(1, 5)):
            options = []
            for _ in range(rng.randint(1, 4)):
                n = rng.randint(1, 80)
                options.append((rng.randint(0, n), n))
            page.append(options)
        picks = minimum_page(page)
        achieved = ratio([row[j] for row, j in zip(page, picks, strict=True)])
        assert achieved == min(map(ratio, itertools.product(*page)))


def test_partial_vote_at_edges_and_repeated_context():
    a = "A hello 世界 112"
    b = "B hello 世界 113"
    assert agreed_symbols(a, b, b) == b
    assert agreed_symbols(a, b, "A hello 世界 113") == "A hello 世界 113"
    assert agreed_symbols(a, b, b, numbers=False) == "B hello 世界 112"
    assert agreed_symbols("x" * 18, "x" * 7 + "X" + "x" * 10) == "x" * 18
    assert agreed_symbols("甲乙丙丁", "甲乙戊丁") == "甲乙戊丁"


def test_reject_markup_and_nearby_ambiguities():
    for a, b in (
        ("<td>A</td>", "<th>A</td>"),
        (r"z=\alpha", r"z=\alphi"),
        ("12345678", "12Z45678"),
        ("plain", "ploan"),
    ):
        assert agreed_symbols(a, b, b) == a


def triple(a="xyz", b="xzz", c="xzz", pref=(-1.0, 4.0, 2.0)):
    return (
        dict(pred=a),
        dict(
            pred=b, route="grid", alternate=b, preferences=pref, native_ids=True, grid_attempt=True
        ),
        dict(pred=a, observation=dict(proposal=b, verification=c)),
    )


def test_distinguish_verification_and_protection():
    a, b, c = triple()
    out = variants("text", a, b, c)
    assert out["midpoint"] == "xyz" and out["independent_grid"] == "xzz"
    assert out["third_equal"] == out["third_confirmed"] == "xzz"
    assert variants("text", *triple("xy1", "xyz", "xyz"))["independent_grid"] == "xy1"
    b["native_ids"] = False
    with pytest.raises(ValueError):
        variants("text", a, b, c)


def test_no_alternative_preserves_prior_structural_correction():
    out = variants("table", dict(pred="A"), dict(pred="B", route="caption"), dict(pred="B"))
    assert out["local_bc"] == out["protected"] == "B"


def test_hme_ceiling_selects_only_actually_generated_candidates():
    rows = [
        dict(sample_id=str(i), source="ocrbench_hme", task="formula", group_id=str(i), gt="q")
        for i in range(4)
    ]
    labels = ("baseline", "document_evidence", "document_extent")
    systems = {name: {} for name in labels}
    for i, texts in enumerate([("q", "b", "b"), ("a", "b", "q"), ("a", "q", "c"), ("x", "y", "z")]):
        for name, output in zip(labels, triple(*texts), strict=True):
            systems[name][str(i)] = output
    table = {r["method"]: r for r in scores(rows, systems, None) if r["reference"] == "baseline"}
    assert table["oracle_veto"]["hits"] == 2
    assert table["oracle_second"]["hits"] == 2
    assert table["oracle_third"]["hits"] == 3
    assert table["oracle_third"]["uses_reference"] == 1
    assert table["protected"]["hits"] == 1 and not table["protected"]["uses_reference"]
