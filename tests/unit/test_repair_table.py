from pathlib import Path
import sys

import pytest

from ocr_mech.report import repair_table as table
from ocr_mech.report.evidence_tables import read_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts"))
import summarize_repair


def pair():
    # There is an actual loss compared with the previous check in this fixture.
    first = dict(cohort="mini", model="ovis", scope="paragraph", metric="cer", n="4", groups="2",
                 task="text", dataset="dummy", direction="down", method="checked", baseline=".5",
                 score=".25", p_holm="1")
    last = dict(first, method="word_fit_checked", score=".3", checked=".25", gain=".2",
                delta="-.2", ci_low="-.4", ci_high=".1", wins="1", losses="1", changed="3",
                rescued="1", harmed="1", vs_checked_wins="0", vs_checked_losses="1",
                vs_checked_rescued="0", vs_checked_harmed="1", vs_checked_changed="1",
                vs_checked_delta=".05", vs_checked_ci_low="0", vs_checked_ci_high=".2",
                pp6_forwards="2", p="1", min_leave_one_out="-.1")
    return first, last


def test_table_preserves_previous_advantage_and_rejects_wrong_reference():
    a, b = pair()
    single = dict(b, method="word_fit_single", pp6_forwards="0")
    out = table.augment(a, single, b, 30)
    assert out["score"] == ".3" and out["checked"] == ".25"
    assert out["vs_checked_losses"] == "1"
    for update in (dict(changed="1"), dict(gain="-.2"), dict(n="5"), dict(p_holm=".5"),
                   dict(checked=".5"), dict(vs_checked_delta="-.05"), dict(vs_checked_harmed="2")):
        with pytest.raises(ValueError):
            table.augment(a, single, dict(b, **update), 30)
    with pytest.raises(ValueError):
        table.augment(a, dict(single, pp6_forwards="1"), b, 30)
    with pytest.raises(ValueError, match="different scope"):
        table.validate(dict(a, scope="line"), dict(b, scope="line", method="checked"), "combined")


def test_archive_and_original_mini_have_identical_endpoints():
    folder = Path(__file__).resolve().parents[2]/"docs/records/evidence"
    def subset(name):
        return {table.identity(dict(row, cohort="mini")): row
                for row in read_csv([folder/(name+".csv")])
                if row.get("cohort", "mini") == "mini" and row["scope"] == "paragraph"}
    for mode in table.SCOPE:
        original = subset("repair-lock-"+mode)
        old = subset("repair-history-"+mode)
        assert len(original) == len(old) == 12
        for k, row in original.items():
            assert all(table.old.close(row[f], old[k][f]) for f in ("score", "baseline", "checked",
                                                                     *table.old.FIELDS, "gain"))


def test_empty_or_incomplete_ledger_cannot_be_rendered(tmp_path):
    with pytest.raises(ValueError):
        table.assemble([], {})
    for mode in table.SCOPE:
        for batch in ("lock", "dev", "history"):
            (tmp_path/f"repair-{batch}-{mode}.csv").write_text("x\ny\n")
    previous = tmp_path/"checked-table.csv"
    previous.write_text("do not change")
    with pytest.raises(ValueError, match="overwrite"):
        summarize_repair.summarize(tmp_path, previous)
    assert previous.read_text() == "do not change"
