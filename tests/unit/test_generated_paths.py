from types import SimpleNamespace

import pytest

from ocr_mech.interventions import generated_paths


class Split:
    eos_token_id = 0
    pieces = ("", "a", "b", "c", "ab", "ac", " ", "x", "xab", "xa", "bc")

    def decode(self, ids, **_):
        return "".join(self.pieces[i] for i in ids)

    def encode(self, text):
        pieces = {"xab": [8], "xac": [7, 5], "ab": [4], "ac": [5]}
        if text.endswith(" "):
            return pieces[text[:-1]] + [6]
        return pieces[text]


def test_alternate_first_pass_tokens_and_shared_lookahead():
    t = Split()
    ctx = SimpleNamespace(tok=t, encode=t.encode)
    edit = {"start": 1, "old": "b", "new": "c"}
    draft = {"pred": "ab ", "ids": [1, 2, 6]}
    status, pair = generated_paths.paths(ctx, draft, edit, 0, 8)
    assert status == "different" and pair == ([1, 2, 6], [5, 6], 0)
    draft["ids"] = [4, 6]
    assert generated_paths.paths(ctx, draft, edit, 0, 8)[0] == "same"
    draft["ids"] = [5, 6]
    with pytest.raises(ValueError, match="Stale"):
        generated_paths.paths(ctx, draft, edit, 0, 8)


def test_beginning_retokenized_but_generated_sequence_retained():
    t = Split()
    ctx = SimpleNamespace(tok=t, encode=t.encode)
    draft = {"pred": "xab", "ids": [9, 2]}
    edit = {"start": 2, "old": "b", "new": "c"}
    status, pair = generated_paths.paths(ctx, draft, edit, 0, 8)
    assert status == "different" and pair == ([9, 2, 0], [7, 5, 0], 0)
