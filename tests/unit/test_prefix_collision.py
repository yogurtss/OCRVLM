import pytest

from ocr_mech.data.prefix_pairs import match
from ocr_mech.metrics.prefix_collision import score, summarize
from ocr_mech.tracing.prefix_collision import layout
from ocr_mech.tracing.row_identity import forced_indices


def test_roster_requires_shared_native_ids_but_different_second_characters():
    rows = [
        dict(group_id=i, sample_id=i, gt=word + "abcdefghijk")
        for i, word in enumerate(["aa", "ab", "ca", "cd"])
    ]
    tokens = {i: (i // 2, i // 2 + 2, i // 2 + 8) for i in range(4)}
    (group,) = match(rows, tokens, 1)
    assert set(r["sample_id"] for r in group) == set(range(4))
    assert group[0]["gt"][0] == group[1]["gt"][0] != group[2]["gt"][0]
    with pytest.raises(ValueError, match="disjoint"):
        match(rows, tokens | {3: (1, 3, 55)}, 1)
    rows[0]["group_id"] = rows[-1]["group_id"]
    with pytest.raises(ValueError, match="disjoint"):
        match(rows, tokens, 1)


@pytest.mark.parametrize("route", ["P", "PR"])
def test_visual_state_fixed_within_scene_and_prefix_borrowed_only_at_first_steps(route):
    state, rules = layout(route)
    names = list(state)
    ids = forced_indices(names, rules)
    assert len(ids) == 2
    for idx, scene in enumerate(("same", "distinct")):
        for method, src in state.items():
            if method.startswith(scene + "."):
                assert src[0] == idx
                assert src[2] == (idx if route == "P" else src[1])
        for name in ("full", "aligned", "foreign", "matched"):
            k = names.index(f"{scene}.{name}_one")
            assert ids[0][k] == names.index("target") and ids[1][k] == k
            assert state[f"{scene}.{name}_one"] == state[f"{scene}.{name}"]
        assert ids[1][names.index(scene + ".full_two")] == names.index("target")


def block():
    state, rules = layout("P")
    reads = {}
    for name in state:
        ids = [1, 2, 3]
        if name == "mate_top":
            ids = [1, 8, 4]
        if name == "other_top":
            ids = [7, 2, 3]
        tail = "abcd" if name in ("distinct.full_one", "same.full_two") else ""
        reads[name] = dict(ids=ids, pred="abcd", tail=tail, truncated=False)
    return dict(first_drift=0.0, reads=reads)


def test_interaction_uses_only_continuation_and_counts_groups():
    data = [("one", ("abcd", "afgh", "ijkl"), {"P": block()}) for _ in range(4)]
    table = list(summarize(data, "toy"))
    subset = [
        r for r in table if r["scene"] == "interaction" and r["method"] == "full_one"
        and r["subset"] == "all"
    ]
    assert len(subset) == 2
    for r in subset:
        assert r["n"] == r["realized"] == r["second"] == 4
        assert r["groups"] == 1 and r["duplicate"] == r["self_mismatch"] == 0
        assert r["mean"] == (1 if r["metric"] == "tail" else 0)
    with pytest.raises(ValueError, match="four"):
        list(summarize(data[:3], "toy"))


def test_truncated_or_unmatched_pair_stays_in_primary_denominator():
    b = block()
    b["reads"]["mate_top"].update(ids=[], truncated=True)
    result, _ = score(b, "P", "abcd", "afgh", "ijkl")
    assert result["realized"] == 0
    b["reads"]["same.full_one"]["ids"] = [6]
    with pytest.raises(ValueError, match="copied"):
        score(b, "P", "abcd", "afgh", "ijkl")
