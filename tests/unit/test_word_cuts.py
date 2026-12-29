from itertools import product

import numpy as np
import pytest

from ocr_mech.data.word_cuts import positions, render_pair
from ocr_mech.metrics.word_cuts import aggregate, scores, groups
from ocr_mech.tracing.word_cuts import encode


def test_cuts_stay_on_one_side_and_do_not_move_the_glyph():
    for n in range(5, 23):
        for j in range(n):
            a, b = positions(n, j)
            assert 0 < a < n and 0 < b < n and a != b and ((a <= j) == (b <= j))
    for word in ("first", "abcde", "quick"):
        for j in range(len(word)):
            alternative = word[:j] + "X" + word[j + 1 :]
            try:
                panels, meta = render_pair(word, alternative)
            except OSError:
                pytest.skip("Local DejaVu Sans Mono missing")
            arrays = [np.asarray(im) for im in panels]
            for j in (0, 3):
                for k in (1, 2):
                    assert np.array_equal(
                        np.sort(arrays[j], axis=1), np.sort(arrays[j + k], axis=1)
                    )
                assert len({p.crop(meta["cell"]).tobytes() for p in panels[j : j + 3]}) == 1
    with pytest.raises(ValueError):
        render_pair("print", "print")


class Tokenizer:
    @property
    def tok(self):
        return self

    def encode(self, s):
        return [s]

    def decode(self, ids, skip_special_tokens):
        return "".join(ids)


def test_counts_strictly_equal_segment_lengths_and_exact_paths():
    paths = [encode(Tokenizer(), word, [1, 3]) for word in ("study", "stuty")]
    assert paths[0]["space0"] == ["s tudy"]
    assert paths[1]["cut1"] == ["stu", "ty"]
    assert list(groups(paths)) == ["all", "changed_2", "equal_lengths", "both_equal_lengths"]
    assert list(groups([dict(cut0=[1], cut1=[1])] * 2)) == ["all", "changed_0"]


def _data():
    words = ["study", "stuty"]
    paths = [encode(Tokenizer(), word, [1, 3]) for word in words]
    free = [
        dict(pred=t, truncated=False)
        for t in ("s tudy", "stu dy", "study", "s tuty", "stu ty", "study")
    ]
    all_scores = {}
    for path in paths[0]:
        matched = [-1 if path.endswith(str(j)) else -2 for j in range(3)]
        totals = [matched + [-4] * 3, [-4] * 3 + matched]
        all_scores[path] = dict(totals=totals, first=[0] * 6, common=0)
    return dict(free=free, scores=all_scores, paths=paths), words


def test_alignment_separates_likelihood_from_discrimination():
    outputs, words = _data()
    table = list(aggregate([("page", outputs, words, [1, 3])]))

    def get(path, key):
        return next(
            r["mean"]
            for r in table
            if (r["stratum"], r["path"], r["contrast"], r["measure"])
            == ("all", path, "difference", key)
        )

    assert get("cut", "true_logp") == 1
    assert get("cut", "false_logp") == 0
    assert get("cut", "response") == 2
    assert get("cut", "both") == 0
    assert get("free", "split") == 1
    for p, i in product(outputs["scores"].values(), range(3)):
        res = scores(p, i)
        assert res["response"] == 2 * (res["true_logp"] - res["false_logp"])
