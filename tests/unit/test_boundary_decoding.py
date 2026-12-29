import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from audit_boundary_decoding import METHODS, flags, summarize


def example(i, a, b, cap=False, cap_b=False, raw="xx", masked="ab"):
    row = dict(sample_id=str(i), group_id=str(i), task="text", source="casia_hwdb2", gt="ab")
    batch = {m: dict(pred=a, truncated=cap, ids=[0, 1]) for m in METHODS}
    batch["isolated"] = dict(pred=b, truncated=cap_b, ids=[2, 3])
    return row, batch, dict(pred=raw, token_ids=[0, 1]), dict(masked=masked)


def test_match_and_length_checks_are_separate():
    _, reads, raw, masked = example(1, "xx", "ab", cap_b=True)
    raw["token_ids"] = [5]
    f = flags(reads["original"], reads["isolated"], raw, masked)
    assert f["both"] and f["original_uncapped"] and not f["stable"]
    assert f["endpoint_capped"] and not f["same_tokens"]


def test_diagnostic_subsets_do_not_change_primary_denominator():
    cases = [
        example(1, "xx", "ab"), example(2, "XX", "ab"),
        example(3, "xx", "ab", cap=True), example(4, "xx", "ab", cap_b=True),
    ]
    scored = {(r["sample"], r["method"]): r for r in summarize(cases)}
    assert {r["all_rows"] for r in scored.values()} == {4}
    assert {r["both"] for r in scored.values()} == {3}
    assert {r["endpoint_capped"] for r in scored.values()} == {2}
    for subset, n in (("all", 4), ("original_uncapped", 3), ("stable", 1)):
        assert scored[subset, "isolated"]["n"] == n
        assert scored[subset, "isolated"]["ar"] == 1
        assert scored[subset, "original"]["edits"] == 2 * n
        assert scored[subset, "native_center"]["reference"] == "native"
        assert scored[subset, "isolated"]["rescued"] == n


def test_duplicate_sample_names_cannot_be_pooled():
    one = example(1, "aa", "bc")
    with pytest.raises(ValueError, match="unique"):
        list(summarize([one, one]))


def test_compatible_tokens_and_punctuation_counted_separately():
    from audit_boundary_decoding import boundary_content as content

    case = example(1, "ａｂ，", "ab")
    _, reads, _, _ = case
    for name in ("first", "first_stop", "three", "three_stop"):
        reads[name] = dict(pred="ａｂ，", truncated=False, ids=[2, 3])
    rows = [
        r for r in content.content_report([case], flags)
        if r["sample"] == "all" and r["method"] == "first_stop" and r["reference"] == "isolated"
    ]
    assert [r["edits"] for r in rows] == [3, 1, 0]
    assert [r["same"] for r in rows] == [0, 0, 1]
    assert [r["shared_opening"] for r in rows] == [0] * 3


def test_prefix_substitution_validated_and_duplicate_drift_kept():
    from audit_boundary_decoding import boundary_content as content

    _, reads, _, _ = example(1, "xx", "ab")
    with pytest.raises(ValueError, match="prefix"):
        content.checks(reads)
    reads["isolated"]["ids"] = [0, 1]
    reads["three"] = reads["three_stop"].copy()
    reads["first"]["ids"] = [0, 1, 2]
    assert content.checks(reads) == dict(
        shared_opening=1, first_replay_drift=1, stop_replay_drift=0
    )
    reads["first_stop"]["ids"] = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="extra"):
        content.checks(reads)
