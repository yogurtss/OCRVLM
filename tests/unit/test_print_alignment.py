from itertools import combinations
import re

import numpy as np
from PIL import ImageFont
import pytest

from ocr_mech.metrics import print_alignment as q


def test_disjoint_alignment_matches_brute_force():
    # Sorted by right edge. A broad candidate overlaps both short ones.
    intervals = [(0, 2), (0, 5), (3, 5), (6, 8), (8, 12)]
    prev = [0, 0, 1, 3, 4]
    rng = np.random.default_rng(72)
    for _ in range(20):
        w = rng.normal(size=(4, 5))
        score, pairs = q.align(w, prev)
        assert all(a < b and intervals[c][1] <= intervals[d][0]
                   for (a, c), (b, d) in zip(pairs, pairs[1:]))
        expected = max(sum(w[i, j] for i, j in zip(tokens, boxes, strict=True))
                       for length in range(5)
                       for tokens in combinations(range(4), length)
                       for boxes in combinations(range(5), length)
                       if all(intervals[i][1] <= intervals[j][0] for i, j in zip(boxes, boxes[1:])))
        assert sum(w[i, j] for i, j in pairs) == pytest.approx(expected)
        assert score == pytest.approx(expected)


def test_interval_links_ignore_horizontal_position_on_other_rows():
    mask = np.array([1]*5+[0, 0]+[1]*4+[0]*10+[1]*5, dtype=bool)
    boxes, pred = q.candidate_spans([(5, 14, 12, 0, mask), (15, 24, 22, 18, mask)])
    assert len(set(boxes)) == len(boxes) == 8
    for j, b in enumerate(boxes):
        compatible = [i for i, a in enumerate(boxes[:j]) if a[1] != b[1] or a[2] <= b[0]]
        assert compatible == list(range(pred[j]))
    assert pred[4] == 4


def test_invalid_predecessors_and_zero_matches():
    w = np.zeros((2, 3))
    assert q.align(w, [0, 1, 2]) == (0., [])
    with pytest.raises(ValueError):
        q.align(w, [0, 2, 2])
    with pytest.raises(ValueError):
        q.align(w, [0])
    with pytest.raises(ValueError):
        q.align(w+np.nan, [0, 1, 2])


def test_discover_gutter_and_y_order_in_repeated_layout():
    pixels = np.ones((80, 150), dtype=float)
    pixels[:, 68:82] = 0
    assert q.gutter(pixels) == 75
    pixels[:, 68:82] = 1
    assert q.gutter(pixels) is None
    pixels[:] = 0
    pixels[9:18, 6:44] = 1
    pixels[2:12, 91:111] = 1
    lines = list(q.lines(pixels, 75))
    assert [(a, b, base, x) for a, b, base, x, _ in lines] == [(9, 18, 18, 0), (2, 12, 12, 75)]


def test_mixed_case_offsets_and_hyphen_are_preserved():
    token = re.search(r"\S+", "  Mixed-case, sample")
    sites = q.letters_at([(token, (5, 8, 101, 22, 19))], 12., len)
    assert "".join(p.symbol for p in sites) == "ixedcase"
    assert [p.index for p in sites] == [3, 4, 5, 6, 8, 9, 10, 11]
    assert all(p.word == "mixed-case" and p.token == "Mixed-case," for p in sites)


def test_two_resolution_vectors_and_zero_ink():
    font = ImageFont.load_default(size=60)
    patches = [q.stencil(font, t) for t in ("Word", "Word", "Ward")]
    patches.append(np.zeros_like(patches[0]))
    desc = q.describe(patches)
    m = desc @ desc.T
    assert m[0, 1] == pytest.approx(1., abs=1e-5)
    assert 0 < m[0, 2] < 1 and np.all(m[3] == 0)
