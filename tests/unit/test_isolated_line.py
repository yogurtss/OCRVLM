from pathlib import Path

import pytest
import yaml

from ocr_mech.experiments.matrix import plan
from ocr_mech.interventions import isolated_line as lines
from ocr_mech.interventions.line_scope import Band
from ocr_mech.metrics.evidence import isolation_controls


def test_only_substantial_shortening_is_eligible():
    assert lines.shorter("一二三四五六七八九", "一二三四五六")
    assert lines.shorter("一二三四五\n六七", "一二三四五")
    assert not lines.shorter("一二三四五六七", "一二三四五")
    assert not lines.shorter("一二三四五六七八九", "一二三四\n五六")
    assert not lines.shorter("一二三四五六七八九", "一二三四�")
    assert not lines.shorter("一二三四五", "一二三四五六七八九")


def test_single_model_does_not_need_an_auxiliary_or_a_template_change():
    cfg = yaml.safe_load((Path(__file__).parents[2] / "configs/server.yaml").read_text())
    methods = plan(cfg, "paddle16,paddle18,ovis", "isolated_line,isolated_checked")
    assert all(
        names == ["baseline", "isolated_line", "isolated_checked"] for names in methods.values()
    )
    assert cfg["methods"]["isolated_line"] == {"engine": "isolated_line"}
    assert (
        cfg["methods"]["isolated_checked"]["primary"] == cfg["optional_methods"]["evidence_lines"]
    )


@pytest.mark.parametrize("truncated", [True, False])
def test_direct_implementation_reconstructs_audited_output_without_using_the_full_text(
    truncated, monkeypatch
):
    base = dict(pred="一二三四五\n六七", at_limit=False, n_tokens=8)
    masked = "一二三四五"

    class Reader:
        def prepare(self, images, task):
            assert task == "text"
            return images

        def greedy(self, images, limit):
            yield dict(truncated=truncated, ids=list(range(5)), pred=masked)

    monkeypatch.setattr(lines, "request", lambda im, b: (Band(0, 0.1, 0.7, 0, 0.8), ""))
    monkeypatch.setattr(Band, "isolate", lambda self, im: im)
    text, n, _ = lines.isolated_line(Reader(), None, None, base, 16)
    assert text == (base["pred"] if truncated else masked)
    assert n == (8 if truncated else 5)
    audited = base["pred"] if truncated else masked
    systems = {
        "baseline": {"a": base},
        "direct_mask": {"a": {"pred": audited}},
        "checked_fields": {"a": {"pred": "其他"}},
    }
    replay = isolation_controls(systems)
    assert replay["isolated_line"]["a"]["pred"] == text
    assert replay["isolated_checked"]["a"]["pred"] == ("其他" if truncated else masked)


def test_limit_refuses_every_stage_before_any_image_read():
    base = dict(pred="一二三四五\n六七", at_limit=True, n_tokens=8)
    assert lines.isolated_line(None, None, None, base, 8, primary={})[:2] == (base["pred"], 8)
