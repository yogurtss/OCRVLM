from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_mech.experiments.benchmark import Decoder
from ocr_mech.experiments.local_disputes import proposals, recrop, replay
from ocr_mech.metrics.evidence import center_controls


def test_explicit_instruction_never_replaces_the_next_native_prompt(tmp_path):
    readers = []

    class Adapter:
        arch = "ovis"
        device = "cpu"
        prompts = {"text": "all"}

        def prepare(self, image, row):
            readers.append(self.prompts["text"])
            return self.prompts["text"]

    d = Decoder.__new__(Decoder)
    d.cfg = {
        "methods": {"prompt": dict(engine="line_prompt", prompt="center"), "baseline": {}},
        "runtime": {"max_new_tokens": {"text": 10, "table": 12}},
    }
    d.adapter = Adapter()
    d.line_root = None
    d.decode = lambda batch, task, limit, name: (batch, 1, {"triggers": 0})
    image = tmp_path / "crop.png"
    Image.new("L", (120, 10)).save(image)
    item = dict(sample_id="example", source="test", quadrant="unknown", task="text")
    assert d.predict(image, item, "prompt", {})["pred"] == "center"
    assert d.predict(image, item, "baseline", {})["pred"] == "all"
    assert readers == ["center", "all"]
    with pytest.raises(ValueError, match="text"):
        d.predict(image, dict(item, task="table"), "prompt", {})


def test_crop_keeps_precisely_the_same_anchors_in_both_hypotheses():
    im = SimpleNamespace(width=100, height=20)
    box, a, b = recrop(im, [0.1, 0.3, 0.5, 0.7, 0.9], "甲乙丙丁戊", (2, 3, "冰"), 1)
    assert box == (20, 0, 80, 20) and (a, b) == ("乙冰丁", "乙丙丁")
    box, a, b = recrop(im, [0.1, 0.3, 0.5, 0.7, 0.9], "甲乙丙丁戊", (0, 0, "子"), 2)
    assert box == (0, 0, 40, 20) and (a, b) == ("子甲乙", "甲乙")
    with pytest.raises(ValueError):
        recrop(im, [0.1], "甲乙", (0, 1, ""), 1)


def test_crop_control_keeps_the_style_decision_and_uses_the_median():
    base = "甲乙，丙"
    candidate = dict(
        scores=[0, 1, 2, 3],
        regions=[(0, 1, 0, 1), (2, 3, 2, 3)],
        content=1,
        selected=2,
        line_read="戊乙,丙",
        pred="甲乙,丙",
        cover_edges=[dict(position=0, ctc=1.0, full=-3.0)],
    )
    assert list(proposals(base, candidate)) == [(0, (0, 1, "甲"))]
    scores = {0: [dict(p=[-2.0, -1.0]), dict(p=[-1, -101]), dict(p=[-5, -1])]}
    result = replay(base, candidate, scores)
    assert result["local"] == candidate["line_read"]
    assert result["scope_lines"] == result["plus"] == result["average"] == candidate["pred"]
    with pytest.raises(ValueError):
        replay(base, candidate, {0: scores[0][:2]})


def test_both_ends_unchanged_vetoes_an_internal_expansion():
    start = dict(pred="开头中间结尾", at_limit=False)
    changed = dict(pred="开头内部增加文字结尾", masked="开头内部增加文字结尾")
    result = center_controls(
        {
            "baseline": {"a": start},
            "isolated_line": {"a": start},
            "checked_fields": {"a": {"pred": "再检查"}},
        },
        {"a": changed},
    )
    assert result["center_isolated"]["a"] == changed
    assert result["ends_only"]["a"] == start
    assert result["ends_checked"]["a"]["pred"] == "再检查"
