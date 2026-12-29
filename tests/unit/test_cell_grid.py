from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from ocr_mech.data.single_reader import pixel_hash
from ocr_mech.experiments.benchmark import Decoder
from ocr_mech.experiments.matrix import dependencies
from ocr_mech.interventions import cell_grid, line_prefilter
from ocr_mech.metrics import grid_lines


def cells(n=7, ink=75, paper=240):
    image = Image.new("L", (540, 80), paper)
    draw = ImageDraw.Draw(image)
    for i in range(n):
        draw.line((25 + 70 * i, 5, 25 + 70 * i, 75), fill=ink, width=3)
    return image.convert("RGB")


def test_column_support_ignores_thick_and_short_strokes():
    assert cell_grid.detect(cells()) and cell_grid.detect(cells(ink=233, paper=4))
    assert cell_grid.regular(cell_grid.fences(cells()))
    assert not cell_grid.detect(cells(3))
    assert not cell_grid.detect(Image.new("L", (5, 100)))
    small = cells()
    ImageDraw.Draw(small).rectangle((0, 30, 540, 80), fill="white")
    assert not cell_grid.detect(small)
    ruled = cells(0)
    draw = ImageDraw.Draw(ruled)
    for y in (5, 76):
        draw.line((0, y, ruled.width - 1, y), fill="black", width=2)
    assert not cell_grid.detect(ruled)


def test_grid_calls_exactly_one_read_and_parent_is_never_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(
        line_prefilter, "prepare_line",
        lambda im, **kw: (Image.new("RGB", im.size), dict(masked_input=True, reason="clipped")),
    )
    policy = dict(engine="line_prefilter", protect_grid=True, min_border_ratio=.25, rule_threshold=.6)
    decoder = object.__new__(Decoder)
    decoder.cfg = dict(methods=dict(grid_line=policy), runtime=dict(max_new_tokens={"text": 8}))
    decoder.adapter = SimpleNamespace(device="cpu", arch="paddle", prepare=lambda im, _: im)
    seen = []

    def decode(im, task, limit, method):
        seen.append(pixel_hash(im))
        return "ok", 1, {}

    decoder.decode = decode
    path = tmp_path / "grid.png"
    cells().save(path)
    row = dict(sample_id="any", quadrant="any", task="text", source="any")
    result = decoder.predict(path, row, "grid_line", {})
    assert not result["masked_input"] and result["reason"] == "grid"
    assert seen == [pixel_hash(cells())]
    assert dependencies("grid_line", policy) == []
    assert dependencies("grid_fields", {"engine": "filtered_fields", "parent_method": "grid_line"}) == ["grid_line"]


def test_replay_reports_differences_and_keeps_direct_results(tmp_path, monkeypatch):
    image = cells()
    image.save(tmp_path / "x.png")
    monkeypatch.setattr(grid_lines, "checks", lambda *args: {"grid": True})
    rows = [dict(sample_id="x", image="x.png", pixel_sha256=pixel_hash(image))]
    predictions = {
        k: {"x": dict(pred=k, masked_input=k in {"line_prefilter", "filtered_fields"})}
        for k in ("baseline", "checked_fields", "line_prefilter", "filtered_fields", "grid_line")
    }
    out, notes = grid_lines.replay(tmp_path, rows, predictions)
    assert out["grid_line"]["x"]["pred"] == "grid_line"
    assert out["grid_fields"]["x"]["pred"] == "checked_fields"
    assert notes["grid_line"]["direct_differences"] == 1
    assert notes["grid_fields"]["direct_differences"] is None
    predictions["grid_line"]["x"]["masked_input"] = True
    with pytest.raises(ValueError, match="disagrees"):
        grid_lines.replay(tmp_path, rows, predictions)

def test_spanning_option_rejects_local_vertical_strokes():
    grid = cells()
    assert cell_grid.detect(grid, min_span=0.5)
    canvas = Image.new("RGB", (1440, grid.height), "white")
    canvas.paste(grid, (0, 0))
    assert cell_grid.detect(canvas) and not cell_grid.detect(canvas, min_span=0.5)
    with pytest.raises(ValueError):
        cell_grid.detect(canvas, min_span=2)
