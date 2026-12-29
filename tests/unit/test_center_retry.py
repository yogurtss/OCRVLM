from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from ocr_mech.experiments.matrix import plan
from ocr_mech.interventions import center_strip, line_retry
from ocr_mech.interventions.document_guard import guard_grid, reject_switch
from ocr_mech.interventions.line_scope import Band
from ocr_mech.metrics.evidence import center_controls, grid_controls


def test_projection_finds_tilt_and_preserves_the_target_pixels():
    for pol in (1, -1):
        x = (np.arange(1024) + 0.5) / 1024 - 0.5
        y = (np.arange(96)[:, None] + 0.5) / 96 - pol * 0.35 * x
        target = abs(y - 0.49) < 0.095
        interference = abs(y - 0.06) < 0.05
        im = Image.fromarray(np.uint8(255 * (~(interference | target))))
        band, _ = center_strip.center_band(im)
        assert band is not None
        assert band.slope == pytest.approx(0.35 * pol, abs=0.06)
        masked = np.array(band.isolate(im))
        assert (masked[target] == 0).all()
        assert (masked[interference] == 255).all()


def test_center_refuses_empty_images_two_whole_lines_and_formula_shaped_tiles():
    im = Image.new("L", (960, 100), "white")
    assert center_strip.center_band(im) == (None, "empty")
    assert center_strip.center_band(im.crop((0, 0, 80, 80))) == (None, "domain")
    im.paste(0, (5, 18, 950, 37))
    im.paste(0, (5, 62, 950, 84))
    assert center_strip.center_band(im) == (None, "two_rows")


def test_both_directions_are_allowed_for_uncapped_center_decision_only():
    change = center_strip.shortening_or_retry
    assert change("甲乙丙丁", "甲乙丙丁戊己庚", False)
    assert not change("甲乙丙丁", "甲乙丙丁戊己庚", True)
    assert change("甲乙" * 150, "甲乙丙丁戊", True)
    for bad in ("甲乙丙", "甲乙丙丁\n戊", "甲乙丙丁�", "甲乙" * 100):
        assert not change("甲乙" * 150, bad, True)


@pytest.mark.parametrize("capped", [True, False])
@pytest.mark.parametrize("truncated", [True, False])
@pytest.mark.parametrize("retry", [True, False])
def test_fast_dispatch_and_offline_decisions_agree(capped, truncated, retry, monkeypatch):
    target = "中间这一行"
    base = dict(pred=target + "\n多余内容", at_limit=capped, n_tokens=10)
    counts = []
    monkeypatch.setattr(
        center_strip, "center_band", lambda _: (Band(0.0, 0.2, 0.9, 0, 0.75), "")
    )

    def read(*args):
        counts.append("geometry")
        yield dict(pred=target, ids=[4, 5], truncated=truncated)

    def fallback(*args, **kwargs):
        counts.append("fallback")
        return "另一候选", 4, dict(triggers=1)

    monkeypatch.setattr(line_retry, "isolated_line", fallback)
    ctx = SimpleNamespace(prepare=lambda *args: None, greedy=read)
    im = Image.new("L", (800, 80), "white")
    online = line_retry.read_single(ctx, None, im, base, 10, retry_only=retry)
    assert counts.count("geometry") == int(capped or not retry)
    assert counts.count("fallback") == int(not capped and (retry or truncated))
    audit = center_strip.center_read(ctx, im, base, 10, audit=True)
    replay = center_controls(
        {"baseline": {0: base}, "isolated_line": {0: {"pred": "另一候选"}}},
        {0: dict(pred=audit[0], **audit[2])},
    )
    method = "isolated_retry" if retry else "center_isolated"
    assert replay[method][0]["pred"] == online[0]


def test_mixed_fallback_is_explicit_and_task_specific():
    config = yaml.safe_load((Path(__file__).parents[2] / "configs/server.yaml").read_text())
    names = ["center_isolated", "isolated_retry", "center_both", "document_guard"]
    methods = plan(config, "ovis,paddle16,paddle18", names)
    assert all(values == ["baseline", *names] for values in methods.values())
    for name in names[:2]:
        assert not ({"root", "primary"} & config["methods"][name].keys())
    assert config["methods"][names[2]]["primary"] == config["optional_methods"]["evidence_lines"]


def test_text_digit_guard_is_not_a_correctness_filter():
    assert reject_switch("text", "３分", "分") == "lost_digit"
    assert reject_switch("text", "①元", "元") == "lost_digit"
    assert not reject_switch("text", "342", "243")
    assert not reject_switch("table", "123", "0")
    assert reject_switch("formula", "a+b", "a + b") == "spacing_switch"
    assert not reject_switch("formula", "a+b", "a+ b")
    with pytest.raises(ValueError):
        reject_switch("formula", "A", "B", max_space_jump=-1)


def test_document_decisions_are_identical_for_replay_and_runtime():
    cached = dict(pred="3分", n_tokens=2, task="text")
    stats = dict(route="grid", grid_attempt=True, alternate="分", preferences=[1, 2, 2])
    primary = dict(route="caption", preferences=None)
    for info in (stats, primary):
        actual = guard_grid("text", cached, ("分", 1, info))
        res = grid_controls({0: cached}, {0: dict(info, pred="分")}, 1.38)
        assert actual[0] == res["document_guard"][0]["pred"]
        assert res["all_three"][0]["pred"] == "分"
        if info is stats:
            assert actual[:2] == ("3分", 2)
            assert actual[2]["triggers"] == 0
        else:
            assert actual[:2] == ("分", 1)
    with pytest.raises(ValueError):
        grid_controls({0: cached}, {0: dict(stats, preferences=[2, -1, 5], pred="分")}, 1.38)
