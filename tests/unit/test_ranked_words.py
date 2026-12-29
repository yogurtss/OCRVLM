from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_ranked_words as probe
import read_ranked as rank


def sample():
    words = "rain gear near main town road milk book".split()
    text = " ".join(words)
    regions = []
    offset = 0
    for i, word in enumerate(words):
        regions.append(dict(
            span=[offset, offset + 4], line=word, strength=(i + 1) / 10,
            box=[i * 30, 0, (i + 1) * 30, 12],
            raw=word, gap=word, bgr=word, rgb="pain" if i == 0 else word,
            spaced="pain" if i == 0 else word,
        ))
        offset += len(word) + 1
    return text, [dict(text=text, rect=[0, 0, 240, 12], words=regions)]


def test_keep_ctc_peaks_between_blanks():
    probs = torch.tensor([[0.9, 0.1], [0.4, 0.6], [0.1, 0.9], [0.6, 0.4], [0.2, 0.8]])
    assert rank.confidence(probs) == pytest.approx([0.9, 0.8])
    assert not rank.confidence(probs[:1])
    with pytest.raises(ValueError):
        rank.confidence(2 * probs)


@pytest.mark.parametrize("n", [0, 1, 3, 8, 9, 21, 112])
def test_ranked_views_have_equal_budgets(n):
    for values in ([0.3] * n, list(range(n))):
        picks = [rank.subset(values, k) for k in rank.RANKS[:3]]
        assert all(len(v) == (n + 7) // 8 and v <= set(range(n)) for v in picks)
        if n > 1 and values[1] != values[0]:
            assert 0 in picks[0] and n - 1 in picks[1]


def test_exact_agreement_and_unmatched_words_have_separate_budgets():
    text, lines = sample()
    info = rank.proposed(text, text, lines, rank.PRIMARY)
    assert len(info["edits"]) == 1 and info["edits"][0]["new"] == "pain"
    assert (info["words"], info["selected"], info["auxiliary_calls"]) == (8, 1, 4)
    other = rank.proposed(text, text, lines, "strong_eighth")
    assert not other["edits"] and other["auxiliary_calls"] == 4
    assert rank.allocation(text, lines, "disagreements") == set()
    assert rank.allocation(text.replace("town", "down"), lines, "disagreements") == {(0, 4)}
    assert rank.allocation(text.replace("town", "missing"), lines, "disagreements") == {(0, 4)}
    with pytest.raises(ValueError):
        rank.subset([1], "unknown")


def test_live_reads_only_selected_crop(monkeypatch):
    text, lines = sample()
    visited = []
    clean = rank.proposed(text, text, lines, rank.PRIMARY)
    for i, word in enumerate(lines[0]["words"]):
        word["crop"] = i

    def observe(reader, crop):
        visited.append(crop)
        return {k: lines[0]["words"][crop][k] for k in ("raw", "rgb", "bgr", "gap", "spaced")}

    monkeypatch.setattr(rank.printed_words, "read_crop", observe)
    assert rank.proposed(text, text, lines, rank.PRIMARY, object()) == clean
    assert visited == [0]


def test_require_full_location_identity():
    _, lines = sample()
    assert probe.join(lines, lines) == lines
    with pytest.raises(ValueError):
        probe.join(lines, [dict(lines[0], text="Changed line")])
    words = lines[0]["words"]
    with pytest.raises(ValueError):
        probe.join(lines, [dict(lines[0], words=[dict(words[0], line="bad!"), *words[1:]])])
    with pytest.raises(ValueError):
        probe.join(lines, [])


def test_all_policies_keep_the_parent_edits_for_location_scoring():
    raw, pred = "The pain test.", "The rain test."
    edit = dict(start=4, end=8, old="pain", new="rain", box=[10, 0, 40, 10])
    p = probe.policy
    original = dict(
        texts={"baseline": raw, p.PARENT: pred, p.PRIMARY: pred}, edits=[edit],
        offered=0, auxiliary_calls=4, words=1, strips=1,
        **{k: {p.PRIMARY: 0} for k in ("checks", "added", "refused", "verified")},
    )
    values = {m: dict(edits=[], existing=[edit], words=1, strips=1, selected=1,
                      auxiliary_calls=4) for m in rank.RANKS}
    entry = probe.combine(original, values, {})
    assert entry["edits"].keys() == entry["texts"].keys() - {"baseline"}
    row = dict(sample_id="demo", group_id="g", spans=[
        dict(visible="rain", prior="pain", bbox_crop=[10, 0, 40, 10]),
    ])
    output = list(probe.scoring.strict_scores([row], {"demo": entry}, rank.METHODS))
    assert output[0]["method"] == p.PARENT and output[0]["iou_half"] == 1
    assert all(v["official"] == 1 for v in output)
