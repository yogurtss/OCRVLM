from PIL import Image, ImageDraw
import pytest

from ocr_mech.interventions import aligned_words as method


def reads(old, new):
    return dict(raw=dict(pred=old, truncated=False), gap=dict(pred=new, truncated=False))


def scores():
    return {
        "literal": [[1, 1, 2], [0, 0, -2], [1, 1, -2]],
        "cut0": [[2, -1, 0], [-1, 1, 0], [2, 0, 0]],
        "cut1": [[0, 3, 0], [2, -1, 0], [0, 1, 0]],
        "space0": [[5, 3, 0], [4, 0, 0], [4, 0, 0]],
        "space1": [[5, 3, 0], [4, 3, 0], [4, 3, 0]],
    }


def test_proposals_do_not_require_another_recognizer():
    assert method.proposal(reads("quite", "qui le")) == ("quite", "quile")
    for new in ("QUITE", "quiTe", "quite!", "quileA", "qui1e", "quite", "qu𠀀te"):
        assert method.proposal(reads("quite", new)) is None
    item = reads("quite", "quile")
    item["gap"]["truncated"] = True
    assert method.proposal(item) is None


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4])
def test_three_breaks_do_not_translate_dispute(index):
    im = Image.new("RGB", (100, 24), "white")
    for j in range(5):
        ImageDraw.Draw(im).rectangle((j * 20 + 4, 2, j * 20 + 15, 21), fill=(30 * j, 0, 0))
    panels, info = method.panels(im, 5, index)
    assert len(panels) == 9
    a, _, b, _ = info["box"]
    w = info["gap"]
    for x, panel in zip(info["columns"], panels[:3], strict=True):
        assert x <= a or x >= b
        restored = panel.crop((0, 0, 100, 24))
        if x < 100:
            restored.paste(panel.crop((x + w, 0, 100 + w, 24)), (x, 0))
        assert restored.tobytes() == im.tobytes()
    assert len({i.tobytes() for i in panels}) == 9


def test_local_evidence_requires_both_sites_and_remote_preservation():
    obs = reads("quite", "quile")
    record = dict(scores=scores())
    out = method.decide(obs, record)
    assert out["aligned_local"] == "quile"
    assert out["displaced_local"] == out["space_local"] == out["outer_local"] == "quite"
    assert out["space_odds"] == out["outer_odds"] == "quile"
    record["scores"]["cut1"][2][1] = -5
    assert method.decide(obs, record)["aligned_local"] == "quite"
    record["scores"]["cut1"][2][1] = 1
    record["scores"]["cut1"][0][1] = -0.1
    assert method.decide(obs, record)["aligned_local"] == "quite"


def test_unavailable_location_and_malformed_records():
    obs = reads("quite", "quile")
    assert method.decide(obs, {"skipped": "box"})["located"] == "quite"
    with pytest.raises(ValueError):
        method.decide(obs, None)
    broken = scores()
    broken["space0"][0][0] = float("inf")
    with pytest.raises(ValueError):
        list(method.contrasts(broken))
