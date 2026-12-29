from hashlib import sha256

import pytest

from ocr_mech.metrics.frozen_time import GRID_METHODS, METHODS, ratio_interval, summarize


def test_bootstrap_preserves_group_pairing():
    ratios = ratio_interval([("a", 2, 3), ("a", 1, 3), ("b", 1, 2)])
    assert ratios == (2, 2, 2)
    low, high = ratio_interval([("a", 1, 1), ("b", 3, 9)])[1:]
    assert low == 1 and high == 3
    with pytest.raises(ValueError):
        ratio_interval([("a", 1, 0)])


def records(methods=METHODS):
    outputs = {m: {"x": dict(pred="A", at_limit=False)} for m in methods}
    data = dict(repeats=2, per_task=1, methods=list(methods), measurements=[], summary={"text": {}})
    for method in methods:
        t = 2.0 if method == "spanning_fields" else 1.0
        data["summary"]["text"][method] = dict(
            n=2,
            ratio=t,
            changes=0,
            median_ms=t * 1000,
            p95_ms=t * 1000,
        )
        for rep in range(2):
            data["measurements"].append(
                dict(
                    sample_id="x",
                    method=method,
                    repeat=rep,
                    seconds=t,
                    task="text",
                    tokens=1,
                    output_tokens=1,
                    pred_sha256=sha256(b"A").hexdigest(),
                    base_sha256=sha256(b"A").hexdigest(),
                    triggers=False,
                )
            )
    return data, [dict(sample_id="x", group_id="g")], outputs


def test_counts_drift_without_removing_records():
    data, rows, outputs = records()
    outputs["spanning_fields"]["x"]["pred"] = "B"
    costs = list(summarize(data, rows, outputs))
    assert costs[-1]["requests"] == costs[-1]["disagree_requests"] == 2
    assert costs[-1]["unstable_rows"] == 0
    assert costs[-1]["ratio"] == 2


def test_grid_timings_are_paired_only_with_the_separate_grid_baseline():
    data, rows, systems = records(GRID_METHODS)
    systems["grid_fields"]["x"]["pred"] = "B"
    checks = list(summarize(data, rows, systems, grid=True))
    assert [r["method"] for r in checks] == list(GRID_METHODS)
    assert checks[-1]["disagree_requests"] == 2
    assert sum(r["requests"] for r in checks) == 10
    with pytest.raises(ValueError, match="Missing methods"):
        list(summarize(data, rows, systems))
    with pytest.raises(ValueError, match="Missing methods"):
        list(summarize(*records(), grid=True))


@pytest.mark.parametrize("issue", ["missing", "duplicate", "broken_pair", "bad_summary"])
def test_invalid_timing_design_rejected(issue):
    data, rows, outputs = records()
    items = data["measurements"]
    if issue == "missing":
        items.pop()
    elif issue == "duplicate":
        items.append(items[0])
    elif issue == "broken_pair":
        items[-1]["tokens"] = 2
    elif issue == "bad_summary":
        data["summary"]["text"]["baseline"]["n"] = 999
    with pytest.raises(ValueError):
        list(summarize(data, rows, outputs))
