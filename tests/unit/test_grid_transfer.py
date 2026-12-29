import sys
from pathlib import Path

import pytest

from ocr_mech.metrics.line_reuse import EarlierLines

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from score_grid_transfer import parts, unique_items


def line(name, text, src="viscgec"):
    return dict(sample_id=name, gt=text, source=src, meta={"orig_split": "train"},
                image=name, pixel_sha256=name, group_id=name)


def test_no_first_match_advantage_or_within_line_repetition_penalty():
    items = [line("a", "ＡＢＣＤ，ＥＦＧＨ"), line("b", "0ABCDEFGH"),
             line("c", "ABCDEFGH", "casia_hwdb2"), line("d", "01234567" * 2), line("e", "短")]
    assert unique_items(items) == unique_items(reversed(items)) == {"c", "d"}
    with pytest.raises(ValueError, match="Repeated"):
        unique_items(items + items[:1])


def test_caps_filter_after_phrase_audit_and_never_admit_earlier_matches():
    prior = EarlierLines()
    prior.include([line("train", "123456789")], {})
    now = [line("a", "012345678"), line("b", "ABCDEF12"), line("c", "ABCDEF34"),
           line("d", "ABCDEFGH"), line("e", "ABCDEFGH2")]
    details = prior.scan(now, {})
    result = {k: [r["sample_id"] for r in group]
              for k, group in parts(now, details, unique_items(now), {"b", "d"})}
    assert result == dict(reduced=["b", "c", "d", "e"], unique=["b", "c"],
                          reduced_uncapped=["c", "e"], unique_uncapped=["c"])
    with pytest.raises(ValueError, match="uncapped"):
        list(parts(now, details, unique_items(now), {"b", "c"}))
