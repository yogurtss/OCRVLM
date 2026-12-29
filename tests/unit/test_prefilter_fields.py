from dataclasses import asdict

from PIL import Image

from ocr_mech.experiments.matrix import compatible, dependencies, plan
from ocr_mech.interventions import prefilter_fields
from ocr_mech.interventions.line_scope import Band


def test_fields_use_only_prefilter_not_baseline():
    cfg = dict(
        models=dict(p=dict(arch="paddle", path="p"), o=dict(arch="ovis", path="o")),
        methods={"baseline": {}},
        optional_methods=dict(
            line_prefilter=dict(engine="line_prefilter"),
            filtered_fields=dict(engine="filtered_fields"),
        ),
    )
    method = cfg["optional_methods"]["filtered_fields"]
    assert compatible("ovis", method)
    assert dependencies("filtered_fields", method) == ["line_prefilter"]
    expected = ["baseline", "line_prefilter", "filtered_fields"]
    assert plan(cfg, ["p", "o"], ["filtered_fields"]) == {"p": expected, "o": expected}


def test_same_band_used_for_recognition_and_check(monkeypatch):
    pixels = Image.new("RGB", (128, 64), "white")
    pixels.paste("blue", (5, 42, 87, 55))
    band = Band(0, 0.05, 0.52, 0, 0.86)
    base = dict(pred="一路平安", n_tokens=4, masked_input=True, band=asdict(band), at_limit=False)
    called = []

    def check(ctx, ctc, image, cached, limit, rules, threshold):
        called.append(image.tobytes())
        return cached["pred"], 4, dict(triggers=0, route="unchanged")

    monkeypatch.setattr(prefilter_fields, "checked", check)
    for record in (base, dict(base, masked_input=False), dict(base, at_limit=True)):
        text, n, log = prefilter_fields.review(
            None, None, pixels, record, 60, primary={}, width_margin=2.0
        )
        assert text == base["pred"] and n == 4 and log["masked_input"] == record["masked_input"]
    assert called == [band.isolate(pixels).tobytes(), pixels.tobytes()]
