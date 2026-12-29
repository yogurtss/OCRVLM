from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import profile_checked as profile


def selected(n=8):
    records = [(dict(source=source, group_id=f"doc{i//2}_p{i}"),
                SimpleNamespace(kind="paragraph", key=f"{source}-{i}"))
               for source in profile.SOURCES for i in range(2*n)]
    rows, cases = zip(*records, strict=True)
    return profile.sample(rows, cases, 7, n)


def test_distinct_source_groups_and_order_balanced_across_methods():
    choices = selected()
    for s in profile.SOURCES:
        assert len({g for source, g, _ in choices if source == s}) == 8
        for offset in range(4):
            order = Counter(profile.order(i, j)[offset] for i, (src, _, _) in enumerate(choices)
                            if src == s for j in range(2))
            assert all(order[m] == 4 for m in profile.METHODS)
    assert choices == selected()
    with pytest.raises(ValueError):
        profile.sample([], [], 4)


def test_timings_count_predictions_per_repeat_and_do_not_drop_failures():
    picks = selected(2)
    expected = {c.key: {m: m for m in profile.METHODS} for _, _, c in picks}
    values = [dict(key=case.key, method=m, text=m, raw="baseline", repeat=j,
                   pp6=i, seconds=(i + 1) * (j + 2))
              for _, _, case in picks for i, m in enumerate(profile.METHODS) for j in range(2)]
    values[4]["text"] = "changed"
    scores = list(profile.scores(picks, values, expected))
    assert len(scores) == 12
    assert scores[2]["baseline_ratio"] == 3 and scores[2]["checked_all_ratio"] == 0.75
    assert scores[2]["pred_drift"] == scores[2]["repeat_drift"] == 1
    assert scores[2]["pp6"] == 8 and scores[2]["n"] == 2
    assert scores[2]["raw_drift"] == 0
    for wrong in (values[1:], values + values[:1]):
        with pytest.raises(ValueError):
            list(profile.scores(picks, wrong, expected))
