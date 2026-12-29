from pathlib import Path
from types import SimpleNamespace

import pytest

from ocr_mech.metrics.printed_time import METHODS, fingerprint, summarize


def measurements():
    rows = [dict(source="chaos_bench_block", sample_id="A", group_id="g")]
    output = {"A": {"baseline": "x", "printed_agreement": "y"}}
    readings = [
        dict(method=m, key="A", seconds=t, repeat=j, checked=i,
             result="y" if i else "x", base="x")
        for i, (m, t) in enumerate(zip(METHODS, [1, 2, 4])) for j in (0, 1)
    ]
    return rows, readings, output


def test_printed_pairs_cost_and_detects_location_drift():
    rows, records, targets = measurements()
    records[2].update(base="z", result="z")
    b, direct, full = summarize(rows, records, targets)
    assert direct["vs_every"] == direct["vs_every_low"] == direct["vs_every_high"] == 0.5
    assert b["requests"] == 2 and direct["ratio"] == 2 and full["ratio"] == 4
    assert direct["unstable_rows"] == direct["disagree_requests"] == direct["base_drift"] == 1
    with pytest.raises(ValueError, match="repeated"):
        list(summarize(rows, records + [records[0]], targets))
    with pytest.raises(ValueError, match="Unmatched"):
        list(summarize(rows, records[:-1], targets))
    change = dict(start=0, end=4, old="word", new="wore", box=[1, 2, 3, 4])
    assert fingerprint("wore", [change]) != fingerprint("wore", [dict(change, box=[0, 2, 3, 4])])


@pytest.mark.parametrize("limit,accepted", [(1, False), (10, True)])
def test_every_word_checks_identical_views_and_respects_budget(monkeypatch, limit, accepted):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from profile_printed import agreement, every_word, printed_words
    line = dict(text="read taday", words=[
        dict(crop="read", box=[0, 0, 4, 4], line="read", span=[0, 4]),
        dict(crop="taday", box=[5, 0, 10, 4], line="taday", span=[5, 10]),
    ])
    seen = []

    def crop(reader, word, *, audit):
        assert not audit
        seen.append(word)
        return dict(raw=word, rgb="unknown")

    for library in (printed_words, agreement):
        monkeypatch.setattr(library, "locate_words", lambda *args: [line])
        monkeypatch.setattr(library, "read_crop", crop)
    ctx = SimpleNamespace(encode=lambda t: [10], tok=SimpleNamespace(decode=lambda *a, **k: "read taday"))
    base = dict(pred="read today", at_limit=False, n_tokens=1)
    full = every_word(ctx, None, None, base, limit)
    assert seen == ["read", "taday"]
    direct, _, info = agreement.agree(ctx, None, None, base, limit)
    assert seen == ["read", "taday", "taday"]
    assert direct == full["pred"] == ("read taday" if accepted else "read today")
    assert info["edits"] == full["edits"]
    assert not every_word(ctx, None, None, dict(base, at_limit=True), 999)["checked"]
