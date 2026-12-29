import numpy as np
from PIL import Image
import pytest

from ocr_mech.interventions.han_evidence import disputes, glyph_views, rules
from ocr_mech.metrics.han_evidence import outputs, summarize


def test_require_aligned_han_substitutions():
    assert disputes("我想去买衣服", "我想去卖衣服") == [3]
    assert disputes("一二三年，九", "一二三年,九") == []
    assert disputes("看灯123", "看灯111") == []
    assert disputes("你我大家好", "她他小家长") == []
    assert disputes("你好字不一", "你好字不少一") == []
    assert disputes("你我\n朋友", "你我\n朋有") == []


def test_local_and_surrounding_ink_reconstruct_exact_full_image():
    data = np.full((38, 150, 3), 249, dtype=np.uint8)
    for j in range(5):
        data[5:33, 8 + 30 * j : 21 + 30 * j] = j * 15
    image = Image.fromarray(data)
    (full, hidden, remote, blank, only), (x, _, y, _) = glyph_views(
        image, [0.1, 0.3, 0.5, 0.7, 0.9], 2
    )
    assert 50 < x < 68 and 81 <= y < 98
    assert np.array_equal(np.asarray(full), data)
    assert np.array_equal(np.asarray(hidden)[:, x:y], np.asarray(blank)[:, x:y])
    assert np.array_equal(np.asarray(remote)[:, x:y], data[:, x:y])
    merged = np.asarray(hidden).copy()
    merged[:, x:y] = np.asarray(only)[:, x:y]
    assert np.array_equal(merged, data)
    assert not glyph_views(image, [0.1, 0.8, 0.7], 2)


def test_rules_require_both_sources_and_keep_controls_separate():
    trial = dict(ctc=1.8, line=dict(full=[-1, -5, -2, 0, 0]), glyph=dict(full=[-1, 0, 0, 4, 4]))
    chosen = rules(trial)
    assert chosen["joint"] and not chosen["joint_shift"]
    assert not chosen["remote"] and not chosen["ordinary_sum"]
    assert not rules(dict(trial, ctc=0))["joint"]
    with pytest.raises(ValueError):
        rules(dict(trial, ctc=float("nan")))


def test_all_refusals_are_still_counted():
    data = [
        dict(sample_id=k, gt=t, group_id="g", task="text", source="viscgec")
        for k, t in [("x", "我想去卖衣服"), ("y", "谁也不想去")]
    ]
    original = {"x": dict(pred="我想去买衣服"), "y": dict(pred=data[1]["gt"])}
    alternatives = {"x": dict(pred=data[0]["gt"]), "y": original["y"]}
    trial = dict(
        index=3,
        ctc=2.3,
        line=dict(full=[0, -2, -1, 0, 0], drift=0),
        glyph=dict(full=[0, 0, 0, 0, 2], drift=0),
    )
    observations = {"x": dict(reason="tested", probes=[trial])}
    scores = list(summarize(data, original, alternatives, observations))
    joint = next(x for x in scores if x["method"] == "joint")
    assert joint["n"] == 2 and joint["edits"] == 0 and joint["eligible"] == joint["rescued"] == 1
    assert original["x"]["pred"] == "我想去买衣服"
    observations["x"]["probes"].append(trial)
    with pytest.raises(ValueError):
        outputs(data, original, alternatives, observations)
