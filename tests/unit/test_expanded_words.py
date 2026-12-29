from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_expanded_words as probe
import read_expanded as policy
import score_expanded_words as score


RAW = "I felt last and rode."
PARENT = "I felt lost and rode."
FINAL = "I felt lost and rose."
A = dict(start=7, end=11, old="last", new="lost", box=[0, 0, 20, 20])
B = dict(start=16, end=20, old="rode", new="rose", box=[24, 0, 44, 20])
CROP = Image.new("RGB", (50, 23), "white")


def claims():
    bundle = {k: [] for k in (*policy.word_consensus.EVIDENCE, "bgr")}
    return dict(bundle, agreement=[A], line=[A], rgb=[A, B], spaced=[B])


def context(*reads):
    texts = iter(reads)
    return SimpleNamespace(
        prepare=lambda x, y: x, greedy=lambda x, limit: iter([dict(pred=next(texts), truncated=False)]),
        tok=SimpleNamespace(decode=lambda ids, **kw: "".join(ids)), encode=list,
    )


def test_no_override_of_original_proposal_or_word_box():
    votes = claims()
    assert policy.remaining(RAW, PARENT, votes) == [dict(B, support=["rgb", "spaced"])]
    assert not policy.remaining(RAW, FINAL, votes)
    assert not policy.remaining(RAW, "new paragraph", votes)
    votes.update(raw=[dict(B, new="Rode")], gap=[dict(B, new="Rode")])
    assert policy.remaining(RAW, RAW, votes) == [dict(B, support=["rgb", "spaced"])]
    votes["spaced"] = []
    votes["bgr"] = [B]
    assert not policy.remaining(RAW, PARENT, votes)
    votes["gap"] = [dict(B, box=A["box"])]
    assert not policy.remaining(RAW, PARENT, votes)


@pytest.mark.parametrize("other", [dict(B, new="role"), dict(B, box=[2, 0, 12, 23])])
def test_conflicting_modal_words_or_crops_are_rejected(other):
    c = dict(claims(), gap=[other], raw=[other])
    assert not policy.remaining(RAW, RAW, c)
    # Two distinct positions cannot both receive the same source crop.
    c = dict(claims(), agreement=[], gap=[dict(A, box=B["box"])], raw=[dict(A, box=B["box"])])
    assert not policy.remaining(RAW, RAW, c)


def test_full_pixel_detector_fixture_and_direct_decision():
    word = dict(span=[16, 20], line="rode", raw="rode", rgb="rose", bgr="rose", gap="rode",
                spaced="rose", box=B["box"])
    plan = policy.prepare(RAW, RAW, [dict(text=RAW, words=[word])])
    assert plan["edits"] == [dict(B, support=["rgb", "spaced"])]
    assert plan["auxiliary_calls"] == 4
    direct = policy.verify(context("ro se"), CROP, RAW, RAW, plan["edits"], 512, controls=False)
    assert direct["results"][policy.PRIMARY] == dict(pred="I felt last and rose.", added=1, refused=0)


def test_repair_requires_exact_roundtrip_and_exact_matching():
    edits = policy.remaining(RAW, PARENT, claims())
    for content in ("rose", "ro se", "rose.", "ro�se", "Rose"):
        full = policy.verify(context(content, "rose", "rode"), CROP, RAW, PARENT, edits, 512,
                             controls=True)
        expected = FINAL if content in ("rose", "ro se") else PARENT
        result = full["results"]
        assert result["expanded_spaced"]["pred"] == expected
        assert result["either_gap"]["pred"] == result["two_votes"]["pred"] == FINAL
        assert result["three_spaced"]["pred"] == result["three_votes"]["pred"] == PARENT
        info = dict(edits=edits, existing=[A], words=1, strips=1, auxiliary_calls=4)
        texts = dict(baseline=RAW, spaced_check=PARENT)
        joined = probe.combine(texts, info, full)
        assert joined["checks"]["two_votes"] == 0
        assert joined["checks"]["either_gap"] == (1 if expected == FINAL else 2)
    result = policy.verify(context(), CROP, RAW, PARENT, edits, len(RAW), controls=False)
    assert result["results"][policy.PRIMARY] == dict(pred=PARENT, added=0, refused=1)
    truncated = dict(spaced=dict(pred="rose", truncated=True))
    assert not policy.accepts(policy.PRIMARY, B, truncated)
    with pytest.raises(ValueError):
        policy.verify(context(), CROP, RAW, PARENT, [dict(B, box=[0, 0, 100, 20])], 512,
                      controls=False)


def test_score_added_positions_against_parent_only():
    row = dict(sample_id="1", source="chaos_bench_block", group_id="article", task="text",
               spans=[dict(visible="lost", prior="last", bbox_crop=A["box"]),
                      dict(visible="rose", prior="rode", bbox_crop=B["box"])])
    data = dict(texts=dict(baseline=RAW, spaced_check=PARENT, expanded_spaced=FINAL),
                edits=[A, dict(B, support=["rgb", "spaced"])])
    parent, both, new = score.strict_scores([row], {"1": data}, [policy.PRIMARY])
    assert parent["position"] == new["position"] == new["gained"] == 1
    assert new["reference"] == policy.PARENT and both["position"] == new["whole"] == 2
    assert new["iou_half"] == 1
    data["texts"][policy.PRIMARY] = "a different paragraph"
    with pytest.raises(ValueError):
        list(score.strict_scores([row], {"1": data}, [policy.PRIMARY]))
