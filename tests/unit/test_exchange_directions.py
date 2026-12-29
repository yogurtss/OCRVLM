import pytest

from ocr_mech.metrics.exchange_directions import summarize, two_sided, witnesses


def test_two_directions_never_count_a_pair_twice():
    old, new, missing = {"oldA", "oldB"}, {"new"}, set()
    pairs = [
        [(old, missing), (missing, {"oldB"})],
        [(missing, new), (old, missing)],
        [(missing, missing), (old, new)],
        [(missing, new), (old, new)],
        [(old, missing), (missing, missing)],
        [(missing, new), (missing, new)],
        [(old, new), (new, old)],
    ]
    row = summarize(pairs)
    assert row == summarize([p[::-1] for p in pairs])
    assert row["pairs"] == 7 and row["one"] == 5
    assert row["absent"] == row["double"] == 1
    assert row["both"] == row["neither"] == 1
    assert row["follows_ink"] == 2 and row["follows_host"] == 1
    assert row["excess"] == pytest.approx(1 / 5)
    assert row["repeated_source"] == 5 and row["shared_4gram"] == 3


def test_no_eligible_pair_has_no_estimate():
    empty = set(), set()
    row = summarize([[empty, empty]])
    assert row["one"] == 0 and row["excess"] is row["p_symmetry"] is None
    assert two_sided(6, 0) == two_sided(0, 6) == pytest.approx(1 / 32)
    assert two_sided(1, 1) == two_sided(1, 0) == 1
    with pytest.raises(ValueError):
        summarize([[empty]])


def test_exclude_locations_and_keep_every_witness():
    read = {"original": {"pred": "识别甲乙丙丁。"}, "swapped": {"pred": "再次识别天地玄黄"}}
    labels = ["识别甲乙丙丁", "天地玄黄", "识别甲乙"]
    checks = {"original": {"own": 1}, "swapped": {"alien": 1}}
    old, moved = witnesses(read, labels, 0, 1, [2], checks, "swapped")
    assert old == {"别甲乙丙", "甲乙丙丁"} and moved == {"天地玄黄"}
    checks["original"]["own"] = 0
    with pytest.raises(ValueError, match="witnesses"):
        witnesses(read, labels, 0, 1, [2], checks, "swapped")


def test_net_zero_can_hide_target_loss():
    from ocr_mech.metrics.exchange_directions import target_changes

    observations = [
        {"original": {"target": a}, "swapped": {"target": b}}
        for a, b in ((0, 1), (1, 0), (1, 1), (0, 0))
    ]
    assert target_changes(observations, "swapped") == dict(
        both_target=1, lost=1, gained=1, no_target=1,
    )
