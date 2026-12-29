import pytest

from ocr_mech.data.margin_halves import VIEWS
from ocr_mech.metrics.mixed_margins import (
    crossed_score, locations, observations, split_keys, summarize,
)


def test_splits_exclude_repetition_across_halves_odd_centers_and_other_sources():
    group = split_keys("abcd12345", "bcdeABCD", ["d123abcd"], 4)
    assert group == {"al": set(), "ar": {"2345"}, "bl": {"bcde"}, "br": {"ABCD"}}
    group = split_keys("aaaaaaaa", "1abcd111", [], 3)
    assert not group["al"] and not group["ar"]
    assert group["bl"] == {"1ab", "abc"} and "bcd" not in group["br"]
    with pytest.raises(ValueError):
        split_keys("a", "b", [], 0)


def test_order_requires_nonoverlapping_fragments_in_one_line():
    keys = split_keys("ABCDEFGH", "12345678", [], 4)
    for text in ("ABCD\n5678", "5678ABCD", "ABCD", "5678"):
        assert not crossed_score(locations(text, keys, 4), "ab", 4)["joined"]
    assert crossed_score(locations("ＡBC D。5678", keys, 4), "ab", 4)["joined"]
    keys = split_keys("ABCDqrst", "1234CDEF", [], 4)
    pos = locations("ABCDEF", keys, 4)
    assert not crossed_score(pos, "ab", 4)["joined"]
    assert crossed_score(pos, "ab", 4)["unordered"]


def test_position_contrasts_within_each_host_then_aggregate_pairs():
    reads = {k: dict(pred="", ids=[], truncated=False) for k in VIEWS}
    for key, text in zip(("aa", "ab", "ba", "bb"), ("ABCDEFGH", "ABCD5678", "1234EFGH", "12345678")):
        reads[key]["pred"] = text
    old = {k: dict(ids=[]) for k in ("original", "blank", "swapped")}
    row = observations(reads, old, "ABCDEFGH", "12345678", [], 4)
    assert row["host"][0]["adjusted"] == 1
    result = {(r["condition"], r["metric"]): r for r in summarize([[row, row]])}
    assert result["host", "interaction"]["mean"] == 1
    assert result["crossed", "joined"]["total"] == 4
    assert result["crossed", "reverse"]["total"] == 0
    assert result["host", "mixed_aa"]["total"] == 0
    assert result["host", "identifiable"]["n"] == 2
    assert result["host", "joined_vs_mirror"]["low"] == 1
    with pytest.raises(ValueError):
        list(summarize([[row]]))


def test_always_copying_the_left_source_does_not_imply_spatial_tracking():
    reads = {k: dict(pred="", ids=[], truncated=False) for k in VIEWS}
    for key in ("aa", "ab"):
        reads[key]["pred"] = "ABCDEFGH"
    for key in ("ba", "bb"):
        reads[key]["pred"] = "12345678"
    old = {k: dict(ids=[]) for k in ("original", "blank", "swapped")}
    row = observations(reads, old, "ABCDEFGH", "12345678", [], 4)
    assert row["host"][0]["adjusted"] == 0
    assert all(v["joined"] == 0 for v in row["crossed"])
