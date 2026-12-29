from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_mech.experiments.matrix import compatible
from ocr_mech.interventions import document_fusion as df
from ocr_mech.interventions import view_fusion


def test_second_view_is_reserved_for_unchanged_unsupported_text_and_structures(monkeypatch):
    wide = Image.new("RGB", (256, 32))
    tall = Image.new("RGB", (60, 100))
    text = "这是一个完整的单行"
    base = dict(pred=text, at_limit=False)
    assert not df.needs_view(wide, "text", base, text)
    assert df.needs_view(tall, "text", base, text)
    assert not df.needs_view(tall, "text", dict(base, pred="短"), "短")
    assert not df.needs_view(tall, "unknown", base, text)
    for task in ("text", "table", "formula"):
        assert not df.needs_view(tall, task, base, "已改")
        assert not df.needs_view(tall, task, dict(base, at_limit=True), text)
        assert not df.needs_view(tall, task, dict(base, pred=""), "")
    seen = []

    def read(adapter, decode, image, task, cached, limit, **options):
        seen.append((task, cached, options))
        return "另一个读法", 5, dict(triggers=1)

    monkeypatch.setattr(view_fusion, "two_views", read)
    primary = (text, 7, dict(reason="uncertain_line_count"))
    ctx = SimpleNamespace()
    opts = dict(scale=1.55)
    assert df.review(ctx, None, wide, "text", base, 10, primary, opts) is primary
    pred, n, trace = df.review(ctx, None, wide, "formula", base, 10, primary, opts)
    assert (pred, n, trace) == (
        "另一个读法",
        5,
        dict(triggers=1, route="resampled", second_view=True),
    )
    assert seen == [("formula", base, opts)]
    settings = dict(engine="selective", spans={"max_spans": 3})
    assert compatible("ovis", settings)
    assert not compatible("ovis", dict(settings, second_view=opts))


def test_document_replay_checks_settings_and_never_stacks_a_caption_change(tmp_path):
    Image.new("L", (64, 128)).save(tmp_path / "a.png")
    rows = [dict(sample_id=k, image="a.png", task="table") for k in (1, 2)]
    raw = {k: dict(pred="row", at_limit=False) for k in (1, 2)}
    primary = {1: dict(pred="new", caption="outside"), 2: raw[2]}
    secondary = {k: dict(pred="alternative") for k in (1, 2)}
    cover = dict(cover_budget=16)
    views = dict(engine="view_fusion", scale=1.55)
    policy = dict(cover, second_view=dict(scale=1.55))
    args = (tmp_path, rows, raw, primary, secondary, cover, views)
    assert df.from_components(*args, policy) == {1: primary[1], 2: secondary[2]}
    with pytest.raises(ValueError, match="settings"):
        df.from_components(*args, dict(policy, cover_budget=8))
    with pytest.raises(ValueError, match="settings"):
        df.from_components(*args, dict(policy, second_view=dict(scale=2)))


def test_slanted_frame_veto_requires_a_parallel_line_above_the_title(tmp_path):
    from PIL import ImageDraw

    from ocr_mech.interventions.table_caption import protect_headers

    image = Image.new("L", (300, 160), 255)
    draw = ImageDraw.Draw(image)
    draw.line((0, 48, 299, 40), 0, 3)
    draw.text((70, 20), "A title", 0)
    image.save(tmp_path / "open.png")
    draw.line((0, 14, 299, 6), 0, 3)
    image.save(tmp_path / "closed.png")
    rows = [dict(sample_id=k, task="table", image=f"{k}.png") for k in ("open", "closed")]
    base = {k: dict(pred="titlebody") for k in ("open", "closed")}
    pred = {
        k: dict(
            pred="body", outside_row="title", route="caption", boundary=dict(center=44, tilt=-8)
        )
        for k in base
    }
    actual = protect_headers(tmp_path, rows, base, pred)
    assert actual["open"]["pred"] == "body"
    assert actual["closed"]["pred"] == "titlebody"
    assert "outside_row" not in actual["closed"]
    assert all(p["pred"] == "body" for p in pred.values())
    pred["closed"]["outside_row"] = "different"
    with pytest.raises(ValueError, match="reconstruct"):
        protect_headers(tmp_path, rows, base, pred)
