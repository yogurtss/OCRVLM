from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_letter_clipping as clip


def word(x, text):
    return dict(text=text, box=[x, 2, x+15, 12])


def test_old_ambiguous_invalid_and_overlapping_words_excluded():
    words = [word(x, text) for x, text in [
        (0, "main"), (2, "work"), (22, "vane"), (22, "Word"), (41, "work"),
        (62, "mid"), (81, "west"), (87, "news"), (110, "mild!"), (150, "maxi"),
    ]]
    valid = list(clip.candidates((150, 14), words, [[56, 0, 58, 14]]))
    assert valid == [((0, 0, 17, 14), "main"), ((79, 0, 98, 14), "west")]


def test_intact_and_clipped_share_spacing_and_exact_coordinates():
    image = np.full((12, 42, 3), 255, np.uint8)
    image[2:9, 1:41:2] = (24, 35, 45)
    image[4:6, 1:41] = (15, 32, 40)
    images, geometry = clip.views(Image.fromarray(image), 4)
    assert tuple(images) == clip.VIEWS
    assert (geometry["left"], geometry["end"], geometry["width"]) == (1, 41, 5)
    right = np.asarray(images["raw_near"])
    assert np.all(right[:, 1:6] == 255)
    assert np.array_equal(right[:, 6:], image[:, 6:])
    clean = np.asarray(images["clean"])
    for key in ("near", "far", "mirror"):
        data = np.asarray(images[key])
        assert data.shape == clean.shape
        if key == "mirror":
            assert np.array_equal(np.sort(data.flatten()), np.sort(clean.flatten()))
        else:
            assert data.sum() > clean.sum()
        if key == "far":
            assert np.array_equal(data[:, :20], clean[:, :20])
        else:
            assert np.array_equal(data[:, -20:], clean[:, -20:])
    with pytest.raises(ValueError):
        clip.views(Image.fromarray(image), 2)


def read(a, b, truncated=False):
    return dict(pred=a, pp6=b, truncated=truncated)


def test_confusion_needs_both_readers_but_whole_word_is_stricter():
    assert clip.outcomes("main", read(" n ain.", "nain"))["joint_word"]
    joint = clip.outcomes("work", read("vork", "vine"))
    assert joint["joint"] and not joint["same_bad"] and not joint["joint_word"]
    assert not clip.outcomes("main", read("nain", "nain", True))["joint"]
    assert not clip.outcomes("main", read("Nain", "nain"))["joint"]
    assert not clip.outcomes("word", read("vord�", "vord"))["joint"]
    assert clip.outcomes("note", read("mote", "mote"))["joint_word"]


def test_exact_signs_cluster_by_page_and_keep_failed_reads():
    rows, items = [], []
    for i, g in enumerate(("a", "a", "b", "c")):
        rows.append(dict(group=g, gt="word"))
        obs = {v: read("word", "word") for v in clip.VIEWS}
        obs["near"] = read("vord", "vord", truncated=i == 3)
        items.append(obs)
    out = list(clip.summarize("model", rows, items))
    s = {r["view"]: r for r in out if r["initials"] == "mw"}
    assert s["near"]["word_flip"] == s["near"]["joint"] == 3
    assert s["near"]["n"] == 4 and s["near"]["truncated"] == 1
    assert s["clean"]["p"] == 0.5 and s["clean"]["pages"] == 3
    assert s["far"]["gain"] == s["mirror"]["gain"] == 3
    assert s["raw"]["p"] == "" and s["raw"]["gain"] == 0
    with pytest.raises(ValueError):
        clip.adjust(out)
    with pytest.raises(ValueError):
        list(clip.summarize("model", rows, items[:-1]))


def test_primary_family_uses_only_pooled_spaced_conditions():
    data = []
    rows = [dict(group="a", gt=w) for w in ["main", "work", "none", "vine"]]
    for model in clip.MODELS:
        obs = [{v: read(r["gt"], r["gt"]) for v in clip.VIEWS} for r in rows]
        data.extend(clip.summarize(model, rows, obs))
    clip.adjust(data)
    assert len(data) == 108
    assert len([v for v in data if v["p_holm"] == 1]) == 18
