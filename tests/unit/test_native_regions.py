from PIL import Image

from ocr_mech.adapters.region_ocr import assemble, paddle_resize, parse_spots, region_prompt
from ocr_mech.experiments.requested_line import ORDERS, PROMPTS
from ocr_mech.metrics.region_requests import summarize


def box(top, bottom):
    return "".join(f"<|LOC_{v}|>" for v in (0, top, 900, top, 900, bottom, 0, bottom))


def test_eight_locations_and_segment_order():
    data = "上" + box(50, 350) + "\n行" + box(100, 370) + "\n下行" + box(560, 890)
    boxes = parse_spots(data)
    for near in (False, True):
        assert assemble(boxes, "top", nearest=near) == "上行"
        assert assemble(boxes, "bottom", nearest=near) == "下行"
    assert parse_spots(data[:-1]) == []
    assert parse_spots(data + "<|LOC_12|>") == []
    assert parse_spots("错" + box(0, 1001)) == []
    assert not assemble([], "center", nearest=True)


def test_region_parameters():
    assert region_prompt(" {target_region}\n", "center") == "[0,200,999,800]"
    assert region_prompt("{target_region}", "bottom") == "[0,500,999,999]"
    assert paddle_resize(Image.new("RGB", (1499, 82))).size == (2998, 164)
    assert paddle_resize(Image.new("RGB", (1500, 74))).size == (1500, 74)


def test_requested_switch_requires_both_orders_paired_before_resampling():
    def entry(text):
        return dict(pred=text, nearest=text, truncated=False)

    a, b = "甲乙丙丁", "子丑寅卯"
    pairs = [({"sample_id": "a", "gt": a}, {"sample_id": "b", "gt": b})]
    reg = {"ids": ["a", "b"], "trials": {}}
    raw = {"a": "a", "b": "b", "trials": {}}
    for name, (x, y) in zip(ORDERS, ((a, b), (b, a)), strict=True):
        reg["trials"][name] = {"top": entry(x), "bottom": entry(y if name == "ab" else x)}
        raw["trials"][name] = {
            k: {"full": [entry(x + y)] * 2, "isolated": [entry(x), entry(y)]}
            for k in ("native", *PROMPTS)
        }
    records = {
        (r["method"], r["reference"], r["metric"]): r["mean"]
        for r in summarize(pairs, [raw], [reg], "paddle16")
    }
    assert records["region", "", "switch"] == 0.5
    assert records["region", "", "requested"] == 0.75
    assert records["native_isolated", "region", "switch"] == 0.5
    assert records["native_full", "", "both"] == 1
