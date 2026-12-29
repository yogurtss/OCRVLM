import pytest

from ocr_mech.metrics.same_passage import Edge, compare, match


def candidates():
    labels = {
        10: "中午十二点三十八分开始吃饭",
        11: "鸟语花香草长莺飞",
        91: "中午十二点三十八分开始吃饭",
        92: "确实是鸟语花香",
        170: "中午十二点三十八分开始",
        171: "鸟语花香",
    }
    edges = [Edge(10, 11, "above", 0.42), Edge(91, 92, "above", 0.25)]
    return labels, edges


def test_same_four_grams_not_a_hit_elsewhere_in_the_longer_reference():
    labels, edges = candidates()
    n, pairs = match(edges, labels)
    assert n == len(pairs) == 1
    assert pairs[0].donor_keys == {"鸟语花香"}
    raw = {10: labels[10] + "鸟语花香", 91: labels[91] + "确实是鸟"}
    out = compare(pairs, raw, labels)
    assert out["difference"] == 1 and out["high_only"] == 1 and out["low_only"] == 0
    assert out["low_target"] == out["high_target"] == 1
    assert out["blocks"] == 2 and out["pairs"] == 1
    assert out["high_edits"] == out["low_edits"] == 4
    raw[10] = labels[10] + "草长莺飞"
    assert compare(pairs, raw, labels)["neither"] == 1


def test_screen_ambiguous_donor_and_wrong_side():
    labels, edges = candidates()
    assert match(edges, labels, 16) == (0, [])
    assert match([edges[0], Edge(91, 92, "below", 0.2)], labels) == (0, [])
    labels[47] = "鸟语花香"
    both = [edges[0], Edge(91, 92, "above", 0.05, opposite=47)]
    assert match(both, labels) == (0, [])
    labels[10] += "鸟语花香"
    assert match(edges, labels) == (0, [])


def test_use_longest_overlap_and_disallow_repeated_slots():
    labels, edges = candidates()
    edges.append(Edge(170, 171, "above", 0.03))
    n, pairs = match(edges, labels, 8)
    assert n == 2 and len(pairs) == 1 and pairs[0].low.target == 91
    assert match(edges[::-1], labels, 8) == (n, pairs)
    with pytest.raises(ValueError, match="single edge"):
        match(edges + edges, labels)


def test_optional_block_exclusion_and_identity():
    labels, edges = candidates()
    labels.update({20: labels[10], 21: labels[11]})
    edges.extend([Edge(20, 21, "above", 0.6), Edge(170, 171, "above", 0.03)])
    assert len(match(edges, labels, 8)[1]) == 2
    assert len(match(edges, labels, 8, distinct_blocks=True)[1]) == 1
    with pytest.raises(ValueError):
        Edge(1, 1, "above", 0.1)
    with pytest.raises(ValueError):
        Edge(1, 2, "left", 0.1)
