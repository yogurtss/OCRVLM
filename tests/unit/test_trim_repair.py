from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_trim_repair as trim


RAW = "Found milk and some apples."
NEW = "Found silk and some apples."
EDIT = dict(start=6, end=10, old="milk", new="silk", box=[3, 1, 30, 12])
CTX = SimpleNamespace(encode=list, tok=SimpleNamespace(decode=lambda ids, **kw: "".join(ids)))


def test_transfer_keeps_whole_block_switch_and_restores_only_one_letter():
    old = "We found milk and some ripe apples."
    item = trim.transfer(CTX, RAW, old, NEW, [EDIT], 512)
    assert item["pred"] == "We found silk and some ripe apples."
    assert item["changes"] == [dict(EDIT, start=9, end=13)]
    assert trim.distance(old, item["pred"]) == 1


@pytest.mark.parametrize("prior", [
    "Found milk and some apples. Found milk and some apples.",
    "Found silk and some apples.", "Found milks and some apples.", "No text", "milk",
])
def test_no_unanchored_transfer(prior):
    item = trim.transfer(CTX, RAW, prior, NEW, [EDIT], 512)
    assert item == dict(pred=prior, changes=[])


def test_reject_changes_without_source_or_budget():
    for new, limit in [(NEW, len(NEW)), (NEW + "!", 512), (RAW, 512)]:
        assert trim.transfer(CTX, RAW, RAW, new, [EDIT], limit) == dict(pred=RAW, changes=[])


def test_strict_incremental_audit_preserves_original_denominator():
    rows = [dict(sample_id=k, spans=[dict(visible="silk", prior="milk", bbox_crop=EDIT["box"])])
            for k in "ab"]
    prior = "We found milk and some ripe apples."
    output = trim.transfer(CTX, RAW, prior, NEW, [EDIT], 512)
    cached = dict(stamp="hash", texts=dict(baseline=RAW, spaced_check=prior, two_trim=NEW),
                  costs=dict(spaced_check=2))
    same = dict(stamp="hash2", texts=dict(baseline=RAW, spaced_check=RAW, two_trim=RAW))
    direct = dict(original=RAW, strict=prior, trimmed=NEW, checks=2, **output)
    stats = trim.summarize("ovis", "mini", rows, dict(a=cached, b=same), {"hash": direct})
    assert stats["n"] == stats["labels"] == 2
    assert stats["more_than_one"] == stats["changed_length"] == stats["carried_edits"] == 1
    assert stats["gained"] == stats["position"] == stats["iou_half"] == 1
    direct["strict"] = "other"
    with pytest.raises(ValueError):
        trim.summarize("ovis", "mini", rows, dict(a=cached, b=same), {"hash": direct})
