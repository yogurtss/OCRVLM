import sys
from pathlib import Path

import pytest

from ocr_mech.report import word_tables as wt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from score_short_words import align


def results():
    for (suite, kind), n in wt.ROSTER.items():
        for m in wt.MODELS:
            item = dict(
                model=m, suite=suite, kind=kind, n=n, groups=3, chars=4 * n,
                exact=n - 1, accuracy=(n - 1) / n, low=0, high=0, delta=0, reference="raw",
                rescued=0, harmed=0, changes=0, opposite=0, edits=1, cer=1 / (4 * n),
            )
            yield dict(item, method="raw")
            yield dict(item, method="raw", ctc="False", transformed_words="0", transformed_views="0")
            yield dict(item, method="literal_raw", stripped=1, exact=n, accuracy=1, delta=1/n,
                       edits=0, cer=0, changes=1, rescued=1, high=.1)
            yield dict(item, method="gap_once", triggered=2)
            yield dict(item, method="literal_gap_once", triggered=2, stripped=0)


def test_matched_aggregates_only_and_format_cannot_hide_inference_cost():
    rows = list(wt.matched_words(results()))
    assert len(rows) == len(wt.ROSTER) * 3 * 4
    for row in rows:
        extra = "gap" in row["method"]
        assert row["transformed_words"] == row["transformed_views"] == 2 * int(extra)
        assert row["ctc"] == extra
        assert "pred" not in row


@pytest.mark.parametrize("change", [
    dict(exact=1), dict(low=2), dict(delta=1), dict(n=0), dict(cer=float("nan")),
    dict(rescued=9), dict(transformed_views="7"), dict(ctc="True"),
])
def test_inconsistent_overlap_and_nonfinite_scores_rejected(change):
    rows = list(results())
    rows[1].update(change)
    with pytest.raises(ValueError):
        list(wt.matched_words(rows))


def test_all_models_required_even_if_aggregate_scores_are_available():
    with pytest.raises(ValueError, match="Missing paired"):
        list(wt.matched_words(list(results())[:-1]))


def test_funsd_alignment_uses_pixels_and_raw_reference_without_filename_leakage():
    a = dict(sample_id="a", gt="New", pixel_sha256="p", group_id="g", source="funsd_word")
    b = dict(a, sample_id="b", gt="bar")
    assert align([a, b], [b, a]) == [a, b]
    for stale in ([a, a], [a], [dict(a, gt="new"), b], [dict(a, pixel_sha256="q"), b]):
        with pytest.raises(ValueError):
            align([a, b], stale)
