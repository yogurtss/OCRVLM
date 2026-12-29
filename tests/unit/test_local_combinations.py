from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from audit_local_combinations import CORNERS, MODELS, compare_totals, counts, summarize


def case(a, local, context, full, cap=None):
    return (a, local, context, full), tuple(k == cap for k in CORNERS), 4


def test_new_successes_partition_only_the_baseline_errors_recovered_by_full_replacement():
    values = [case(2, 0, 1, 0), case(1, 1, 0, 0), case(1, 0, 0, 0), case(1, 1, 1, 0),
              case(0, 1, 1, 0), case(0, 0, 0, 1), case(3, 0, 0, 2)]
    c = counts(values)
    assert c["rescued"] == 4 and c["harmed"] == 1 and c["n"] == 7
    assert all(c[k] == 1 for k in ("neither", "either", "only_local", "only_context"))
    assert c["context_alone"] == 5
    assert c["context_after_local"] == 0
    assert c["interaction"] == c["context_after_local"] - c["context_alone"]
    assert c["positive"] + c["negative"] + c["zero"] == 7


def test_cap_in_one_method_of_one_reader_removes_the_line_for_every_reader():
    a = case(1, 0, 1, 0)
    pool = {m: dict(x=a, y=a, z=a) for m in MODELS}
    pool[MODELS[0]]["x"] = case(1, 0, 110, 0, "context")
    pool[MODELS[1]]["y"] = case(100, 0, 1, 0, "original")
    rows = list(summarize(pool))
    assert len(rows) == 6
    assert (rows[0]["new_cap"], rows[0]["context_cap_edits"]) == (1, 110)
    assert rows[2]["new_cap"] == 0 and rows[2]["capped"] == 1
    for row in rows[1::2]:
        assert row["sample"] == "uncapped"
        assert (row["excluded"], row["n"], row["chars"], row["capped"]) == (2, 1, 4, 0)
        assert row["only_local"] == 1


def test_incompatible_readers_and_observations_fail_before_selection():
    a = case(1, 0, 1, 0)
    pool = {m: dict(x=a) for m in MODELS}
    pool[MODELS[1]]["x"] = (*a[:2], 7)
    with pytest.raises(ValueError, match="sizes"):
        list(summarize(pool))
    del pool[MODELS[1]]["x"]
    with pytest.raises(ValueError, match="Masks"):
        list(summarize(pool))
    with pytest.raises(ValueError, match="Empty"):
        counts([])


def test_reconcile_four_decoded_endpoints_and_rescued_count():
    a = case(1, 0, 1, 0)
    row = dict(model="test", **counts([a]))
    references = [dict(method=k, model="test", n="1", chars="4", edits=str(x),
                       original_drift="0", rescued="1", harmed="0")
                  for k, x in zip(CORNERS.values(), a[0])]
    compare_totals(row, references)
    with pytest.raises(ValueError, match="Different rescued"):
        compare_totals(dict(row, rescued=0), references)
    references[2]["edits"] = "0"
    with pytest.raises(ValueError, match="context_line"):
        compare_totals(row, references)
