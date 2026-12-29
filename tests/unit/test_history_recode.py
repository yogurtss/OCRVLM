from copy import deepcopy

import pytest

from ocr_mech.metrics import history_recode as recode


class Fake:
    all_special_ids = []

    def __init__(self):
        self.vocab = ["cat", "c", "at", "o", "across", "a", "cross", "!", "ot", "ca", "t", "cut"]

    def encode(self, s, add_special_tokens=False):
        if s in self.vocab:
            return [self.vocab.index(s)]
        return [99, 98]

    def decode(self, code, skip_special_tokens=True):
        return "".join(self.vocab[c] for c in code)


def encoded(tokens, left):
    return dict(free=tokens, common=tokens, left=left, suffix=dict(X=[1], O=[0]))


def test_letters_change_at_one_token_and_later_control_leaves_both_spellings_untouched():
    ordinary = encoded([0, 4, 7], "catacross!")
    altered = encoded([1, 8, 4, 7], "cotacross!")
    p = recode.match(Fake(), ordinary, altered, "", dict(O="cat", X="cot"))
    assert p["status"] == "ok" and p["slot"] == 1 and p["extra"] == 1
    assert p["cases"]["M"]["free"] == [1, 2, 4, 7]
    assert p["cases"]["R"]["free"] == [0, 5, 6, 7]
    assert p["cases"]["M"]["left"] == p["cases"]["R"]["left"] == ordinary["left"]
    assert ordinary["free"] == [0, 4, 7]


def test_control_never_changes_query_or_candidate_suffix():
    altered = encoded([1, 8, 4, 7], "cotacross!")
    ordinary = encoded([0, 4, 7], "catacross!")
    assert recode.remote(Fake(), ordinary, 4, 1) is None
    with pytest.raises(ValueError):
        recode.substitute(Fake(), ordinary, 2, [3], "catacrosso")
    changed = dict(ordinary, suffix=dict(X=[5], O=[0]))
    assert recode.match(Fake(), changed, altered, "", dict(O="cat", X="cot"))["status"] == "next_word"
    tok = Fake()
    tok.vocab[2] = "ba"
    assert recode.match(tok, ordinary, altered, "", dict(O="cat", X="cot"))["status"] == "no_id"


def synthetic():
    points = {"O": -2, "X": 5, "M": 2, "R": -1}
    return {k: dict(grid=[1, 8, 8],
                    scores={h: dict(first=x, word=x+1, causal_drift=.01) for h, x in points.items()},
                    words=dict(X=k[1], O="O", M="O", R="?", to_X=k[1], to_M="O"))
            for k in recode.CASES}


def test_two_components_recover_natural_and_generate_treats_other_as_a_miss():
    data = synthetic()
    z = recode.page(data)
    assert z["first_recode"] == 4 and z["first_identity"] == 3 and z["word_natural"] == 7
    assert z["word_local"] == 3 and z["word_remote"] == 1
    assert z["generate_patch_X"] == 1 and z["generate_patch_O"] == 0
    data["XX"]["grid"][-1] = 9
    with pytest.raises(ValueError):
        recode.page(data)


def test_repeated_typefaces_share_a_single_sign():
    plan = dict(status="ok", changed=True, remote=1, extra=2)
    records = [(i//2, deepcopy(plan), synthetic()) for i in range(48)]
    effects, words, q = recode.summarize(records, "model", "type", 17)
    assert q["matched"] == 24
    assert all(t["n"] == 24 for t in effects) and all(t["n"] == 48 for t in words)
    assert sum(t["primary"] for t in effects) == 9
    with pytest.raises(ValueError):
        recode.adjusted(effects, ["model"])
    records[0] = (0, dict(status="no_id"), {})
    with pytest.raises(ValueError):
        recode.summarize(records, "model", "type", 17)
