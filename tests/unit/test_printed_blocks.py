from copy import deepcopy

import numpy as np
from PIL import Image, ImageDraw
import pytest

from ocr_mech.experiments.printed_blocks import variants, candidates, requests
from ocr_mech.interventions.printed_words import panels, word_boxes, interleave
from ocr_mech.interventions.word_consensus import READINGS, choices, proposals, revise
from ocr_mech.metrics.printed_blocks import compare_blocks


def word(new="censer", start=5):
    return dict(span=[start, start + len(new)], box=[11, 3, 46, 17], **dict.fromkeys(READINGS, new))


def lines():
    return [dict(text="Some censer here.", words=[word()])]


def test_projection_separates_one_row_of_white():
    image = Image.new("RGB", (110, 30), "white")
    assert not panels(image)
    draw = ImageDraw.Draw(image)
    for y in (1, 10):
        for x in (*range(5, 45, 10), *range(60, 100, 10)):
            draw.rectangle((x, y, x + 7, y + 7), fill="black")
    regions = panels(image)
    assert len(regions) == 2
    rect, pad, panel = regions[0]
    centers = [(x - rect[0] + pad) / panel.width for x in (9, 19, 29, 39, 50, 64, 74, 84, 94)]
    bounds = list(word_boxes(panel, "also here", centers))
    assert [m[0] for m, box in bounds] == ["also", "here"]
    assert bounds[0][1][2] < bounds[1][1][0]
    assert not list(word_boxes(panel, "two", centers))
    with pytest.raises(ValueError):
        list(word_boxes(panel, "also here", centers[::-1]))


def test_stripe_direction_control():
    sample = np.array([[[7, 1, 5], [8, 9, 6]]], dtype=np.uint8)
    image = Image.fromarray(sample)
    assert np.array(interleave(image))[0, :, 0].tolist() == [7, 1, 5, 8, 9, 6]
    assert np.array(interleave(image, reverse=True))[0, :, 0].tolist() == [5, 1, 7, 6, 9, 8]


def test_unique_flanks_and_punctuation():
    base = "Some censor here. Some censor there."
    edits = proposals(base, lines())["four"]
    assert revise(base, edits) == "Some censer here. Some censor there."
    repeated = "Some censor here. Some censor here."
    assert not proposals(repeated, lines())["line"]
    with pytest.raises(ValueError):
        revise("Some Censor here.", edits)
    with pytest.raises(ValueError):
        revise(base, edits + edits)
    stale = lines()
    stale[0]["words"][0]["span"][0] -= 1
    with pytest.raises(ValueError, match="Stale"):
        proposals(base, stale)


def test_plurality_excludes_reverse_stripe():
    w = word()
    w.update(bgr="censor", gap="censor", spaced="censor")
    assert choices(w)["mode"] == "censer"
    assert not choices(w)["four"]
    assert not choices(w)["replicated"]
    w.update(gap="censer,", raw="[censer]")
    assert choices(w)["four"] == choices(w)["replicated"] == "censer"


def test_verify_stages_and_scoring_are_separate():
    base = dict(pred="Some censor here.", at_limit=False)
    regions = lines()
    edits = list(requests(candidates(base, regions)).values())
    assert len(edits) == 1
    checks = [
        dict(
            edit=edits[0],
            score=dict(scores=[-1, -5, 4, 0]),
            free=dict(pred="censer", truncated=False),
        )
    ]
    results = variants(base, regions, checks)
    assert results["four_localized"]["pred"] == "Some censer here."
    assert results["four_joint"]["pred"] == base["pred"]
    assert results["raw_greedy"]["pred"] == "Some censer here."
    assert results["line_remote"]["pred"] == base["pred"]
    assert not requests(candidates(dict(base, at_limit=True), regions))
    with pytest.raises(ValueError):
        variants(base, regions, [])
    poisoned = deepcopy(checks)
    poisoned[0]["score"]["annotated"] = True
    with pytest.raises(ValueError, match="annotated"):
        variants(base, regions, poisoned)
    row = dict(
        source="chaos_bench_block",
        task="text",
        group_id="test",
        sample_id="demo",
        spans=[dict(visible="censer", prior="censor", bbox_crop=[11, 3, 46, 17])],
    )
    table = {k: {"demo": v} for k, v in results.items() if k in {"baseline", "four"}}
    scores = {r["method"]: r for r in compare_blocks([row], table)}
    assert scores["four"]["visible"] == scores["four"]["within"] == 1
    assert scores["four"]["rescued"] == 1
    row["spans"][0]["bbox_crop"] = [0, 0, 1, 1]
    scores = {r["method"]: r for r in compare_blocks([row], table)}
    assert scores["four"]["outside_or_ambiguous"] == 1
    assert scores["four"]["visible"] == 1


def test_fast_route_verifies_only_contested_occurrences(monkeypatch):
    from ocr_mech.interventions import printed_agreement as fast

    class Context:
        @staticmethod
        def encode(x):
            return list(x)

        class tok:
            @staticmethod
            def decode(x, skip_special_tokens=True):
                return "".join(x)

    sample = lines()
    sample[0]["words"].append(word("Some", 0))
    for w in sample[0]["words"]:
        w["crop"] = w["line"]

    seen = []

    def reader(mock, crop, *, audit):
        assert not audit
        seen.append(crop)
        return dict(raw=crop, rgb=crop)

    monkeypatch.setattr(fast, "read_crop", reader)
    monkeypatch.setattr(fast, "locate_words", lambda reader, image: iter(sample))
    base = dict(pred="Some censor here.", at_limit=False, n_tokens=10)
    text, count, info = fast.agree(Context, None, None, base, 512)
    assert text == variants(base, sample)["agreement"]["pred"] == "Some censer here."
    assert info["triggers"] == 1 and seen == ["censer"] and count == len(text)
    assert fast.agree(Context, None, None, base, 15)[0] == base["pred"]
    assert fast.agree(Context, None, None, dict(base, at_limit=True), 512)[0] == base["pred"]
