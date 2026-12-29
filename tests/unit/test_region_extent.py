import pytest

from ocr_mech.metrics.region_extent import coverage_counts, resized_pairs


def test_coverage_is_not_an_accuracy_metric():
    rows = [
        dict(sample_id="a", gt="ＡＢＣＤ—甲乙丙丁戊己"),
        dict(sample_id="b", gt="甲乙丙丁"),
        dict(sample_id="c", gt="一二"),
        dict(sample_id="d", gt="abcdef"),
    ]
    preds = {
        "a": dict(pred="ABCD", at_limit=False, observation={"termination": [0, 1]}),
        "b": dict(pred="无关的甲乙丙丁", at_limit=True, reason="retry"),
        "c": dict(pred="", at_limit=False),
        "d": dict(pred="abcd", at_limit=False, reason="expanded"),
    }
    assert coverage_counts(rows, preds) == dict(
        eligible=3,
        first_four=2,
        last_four=1,
        prefix_short=1,
        shortfall=10,
        excess=3,
        original_letters=22,
        expanded=1,
        retried=1,
        stop_checks=1,
        at_limit=1,
    )
    del preds["b"]["at_limit"]
    assert "at_limit" not in coverage_counts(rows, preds)


def _row(name, **updates):
    return dict(
        dict(
            sample_id=name,
            gt="甲",
            group_id="p",
            meta={},
            task="text",
            source="s",
            dimensions=[2, 2],
            pixel_sha256="a",
        ),
        **updates,
    )


def test_reduced_pairs_require_actual_size_change_and_the_same_reference():
    a, b = _row("same"), _row("large", dimensions=[16, 16])
    assert resized_pairs([a, b], [_row("large"), a]) == {"large"}
    for other in [[], [a, a], [_row("same", gt="乙")], [_row("same", pixel_sha256="b")]]:
        with pytest.raises(ValueError):
            resized_pairs([a], other)
