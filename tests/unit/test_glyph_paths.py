from itertools import combinations, product
from string import ascii_lowercase

import numpy as np
import pytest
from PIL import ImageFont

from ocr_mech.data.classical_pairs import POINTS, render, validate
from ocr_mech.data.glyph_strips import sample
from ocr_mech.interventions.glyph_paths import ALPHABET, SYMBOLS, alternatives, charts
from ocr_mech.metrics.letter_templates import CENTER
from ocr_mech.metrics.printed_pairs import SCALE


def enumerate_cost(table, seq):
    n, k = table.shape[1:]
    scores = []
    for middle in combinations(range(1, n), len(seq) - 1):
        ends = [*middle, n]
        starts = [0, *middle]
        if max(y - x for x, y in zip(starts, ends, strict=True)) <= k:
            scores.append(
                sum(
                    table[SYMBOLS[c], x, y - x - 1]
                    for c, x, y in zip(seq, starts, ends, strict=True)
                )
            )
    return min(scores, default=np.inf)


def test_glyph_edits_match_exhaustive_segmentations():
    word = "bcc"
    data = np.random.default_rng(512).uniform(size=(len(ALPHABET), 7, 4))
    l, r, _ = charts(data, [SYMBOLS[c] for c in word])
    old, rivals = alternatives(data, word, 12)
    assert l[-1, -1] == pytest.approx(r[0, 0])
    assert old.cost == pytest.approx(enumerate_cost(data, word))
    edits = set()
    for i, a in product(range(len(word) + 1), ascii_lowercase):
        edits.add(word[:i] + a + word[i:])
        if i < len(word):
            edits.add(word[:i] + word[i + 1 :])
            edits.add(word[:i] + a + word[i + 1 :])
    brute = {s: enumerate_cost(data, s) for s in edits - {word}}
    assert [p.word for p in rivals] == sorted(brute, key=brute.get)[:12]
    assert [p.cost for p in rivals] == pytest.approx(sorted(brute.values())[:12])


def test_blanks_not_reused_and_duplicate_branches_collapse():
    data = np.full((len(ALPHABET), 4, 2), 20.0)
    data[SYMBOLS["a"], :, 0] = 0.0
    for word, op in [("aaa", "insert"), ("aaaaa", "delete"), ("baaa", "replace")]:
        _, options = alternatives(data, word)
        assert (options[0].word, options[0].cost, options[0].action) == ("aaaa", 0.0, op)
        assert len({o.word for o in options}) == len(options)
    with pytest.raises(ValueError):
        alternatives(data, "未知")


def test_strip_does_not_sample_outside_word():
    a = np.full((17, 30, 3), 255, np.uint8)
    b = a.copy()
    b[:, :3] = b[:, 21:] = b[:2] = b[14:] = 0
    box = [3, 2, 21, 14, 11]
    assert np.array_equal(sample(a, box, 12.0, CENTER), sample(b, box, 12.0, CENTER))
    with pytest.raises(ValueError):
        sample(b, [-1, 2, 21, 14, 11], 12.0, CENTER)


def test_pairs_partition_and_fixed_flanks():
    item = {
        "split": "pilot",
        "word": "ferry",
        "altered": "fery",
        "first": "Our {} was late.",
        "last": "The {} has arrived.",
    }
    assert validate([item])["pilot", -1] == 1
    with pytest.raises(ValueError):
        validate([item, dict(item, split="transfer")])
    font = ImageFont.truetype("DejaVuSerif.ttf", POINTS * SCALE)
    result, _, boxes = render(item, font, "We waited.", True)
    assert set(result) == {"OO", "XO", "OX", "XX"}
    assert boxes[0][3] < boxes[1][1]
    assert result["OX"][2] == ["ferry", "fery"]
