import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from audit_word_case import audit


def test_only_ascii_case_is_ignored_but_case_still_counts_in_full_match():
    examples = [
        ("ABC", "abc", "ABC"), ("a", "a", "A"), ("CASE", "cose", "case"),
        ("É", "é", "É"), ("AB.", "AB", "AB."), ("a b", "ab", "A B"), ("abc", "xy", "XY"),
    ]
    rows = [dict(sample_id=i, group_id=str(i // 2), gt=t[0]) for i, t in enumerate(examples)]
    out = {i: dict(old=a, new=b) for i, (_, a, b) in enumerate(examples)}
    r = audit(rows, out, "old", "new")
    assert (r["n"], r["groups"], r["changes"]) == (7, 4, 7)
    assert (r["rescued"], r["harmed"], r["exact"]) == (3, 1, 3)
    assert (r["case_changed"], r["case_rescued"], r["case_harmed"]) == (3, 1, 1)
    assert (r["folded_before"], r["folded_after"]) == (2, 6)
    assert r["folded_rescued"] == 4 and r["folded_harmed"] == 0
    with pytest.raises(ValueError, match="repeated"):
        audit(rows + rows[:1], out, "old", "new")
