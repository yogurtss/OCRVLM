from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from audit_stopping_prefixes import outcomes


def node(txt, ids):
    return dict(pred=txt, ids=ids, truncated=False)


def test_token_agreement_does_not_assume_one_character_per_id():
    full = node("东风西风", [1, 2])
    watch = node("东风", [1])
    key, scores = outcomes("东风", full, watch, watch)
    assert key == "shared" and scores["compared_steps"] == 1
    assert scores["same_position"] == scores["same_characters"] == 1
    split = node("东风", [3, 4])
    key, scores = outcomes("东风", full, split, watch)
    assert key == "diverged" and not scores["same_position"] and scores["same_characters"]
    assert scores["agreed_steps"] == 0 and scores["sync_earlier"] == 1
    with pytest.raises(ValueError):
        outcomes("东风", full, split, split)
