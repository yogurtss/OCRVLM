from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from ocr_mech.adapters.context_paddle import ContextPaddle
from ocr_mech.data.edge_pairs import HEIGHT, LEVELS, LINE, canvases
from ocr_mech.metrics.stop_probe import extra_match, summarize
from ocr_mech.tracing.stop_probe import (
    intervene,
    matched_sites,
    replace_sites,
    stop_odds,
    visual_rows,
)


def test_visible_fraction_and_mirror_are_controlled_in_pixel_space():
    image = Image.new("RGB", (300, 60), "white")
    d = ImageDraw.Draw(image)
    d.rectangle((10, 5, 200, 40), fill="black")
    d.ellipse((205, 10, 251, 48), fill="black")
    views = [np.asarray(im) for im in canvases(image, image)]
    for n in range(1, 5):
        cutoff = HEIGHT - n * LINE // 4
        np.testing.assert_array_equal(views[0][:cutoff], views[n][:cutoff])
        np.testing.assert_array_equal(
            views[n][cutoff:], views[4][-LINE : -LINE + n * LINE // 4 or None]
        )
    cutoff = HEIGHT - 3 * LINE // 4
    np.testing.assert_array_equal(views[3][:cutoff], views[-1][:cutoff])
    np.testing.assert_array_equal(views[3][cutoff:, ::-1], views[-1][cutoff:])


def sample():
    ids = torch.tensor([[1, 7, 7, 7, 7, 2]] * 2)
    pos = torch.zeros((4, 2, 6), dtype=torch.long)
    pos[-2, :, 1:5] = torch.tensor([2, 2, 3, 3])
    pos[-1, :, 1:5] = torch.tensor([2, 3, 2, 3])
    batch = dict(image_grid_thw=torch.tensor([[1, 4, 4]] * 2), input_ids=ids)
    return batch, pos


def test_ovis_positions_match_the_processor_and_reject_different_prompts():
    batch, pos = sample()
    assert visual_rows(batch, 7, 2, pos).tolist() == [[1, 2], [3, 4]]
    assert visual_rows(batch, 7, 2, pos[1:]).tolist() == [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="order"):
        visual_rows(batch, 7, 2, pos.flip(0))
    batch["input_ids"][0, 0] = 10
    with pytest.raises(ValueError, match="Prompts"):
        visual_rows(batch, 7, 2, pos)
    batch, pos = sample()
    batch["image_grid_thw"][1, 2] = 6
    with pytest.raises(ValueError, match="grids"):
        visual_rows(batch, 7, 2, pos)


def test_stop_odds_aggregate_all_eos_tokens_and_handle_large_logits():
    probs = torch.tensor([[0.25, 0.1, 0.5, 0.15]])
    assert stop_odds(probs.log() + 120, {0, 2}).exp().item() == pytest.approx(3, abs=2e-5)
    with pytest.raises(ValueError):
        stop_odds(probs, set())


def test_matched_patch_preserves_non_target_positions_and_does_not_extrapolate():
    x = torch.zeros(4, 2)
    y = torch.ones_like(x)
    sites = torch.tensor([0, 2])
    changed = matched_sites(x, y, sites, 1.0)
    assert changed.norm().item() == pytest.approx(1.0)
    assert torch.equal(changed[1::2], x[1::2])
    assert torch.equal(matched_sites(x, y, sites, 1000), replace_sites(x, y, sites))
    assert torch.equal(replace_sites(x, x, sites), x)
    assert x.sum() == 0 and y.sum() == 8


class FakeLM(torch.nn.Module):
    def forward(self, inputs_embeds, position_ids, use_cache):
        assert not use_cache
        assert position_ids.shape[1:] == inputs_embeds.shape[:2]
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))


class Paired:
    def __init__(self):
        self.lm = FakeLM()
        self.model = SimpleNamespace(config=SimpleNamespace(image_token_id=7))
        self.proc = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2))
        self.head = torch.nn.Identity()
        self.eos = {1}

    def visual(self, batch):
        value = torch.zeros(2, 6, 3)
        value[1, 1:3, 0] = 0.5
        value[1, 3:5, 0] = 1.0
        return value, sample()[1]

    def extend(self, view, texts):
        assert texts == [[1, 2]]
        x, pos = view
        return dict(inputs_embeds=x, position_ids=pos)


def test_identity_patch_preserves_logits_and_norm_matching_removes_size_confound():
    record = intervene(Paired(), sample()[0], [1, 2], source=1, affected_fraction=0.4)
    assert record["identity_max"] == 0.0
    assert record["patches"]["identity"] == record["odds"][1]
    assert record["patches"]["restore_bottom"] > record["patches"]["restore_top"]
    assert record["patches"]["restore_matched_bottom"] == pytest.approx(
        record["patches"]["restore_matched_top"]
    )
    assert record["patches"]["inject_bottom"] < record["patches"]["inject_top"]


def test_visual_capture_removes_hook_on_success_and_on_exception():
    lm = FakeLM()
    ctx = object.__new__(ContextPaddle)
    ctx.lm = lm
    ctx.model = lm
    pos, emb = torch.zeros(3, 1, 2), torch.zeros(1, 2, 3)
    result = ctx.visual(dict(inputs_embeds=emb, position_ids=pos))
    assert result[0] is emb and result[1] is pos
    assert not lm._forward_pre_hooks
    with pytest.raises(KeyError):
        ctx.visual({"inputs_embeds": emb})
    assert not lm._forward_pre_hooks


def test_donor_metric_does_not_credit_shared_or_punctuation_only_grams():
    assert extra_match("一二三四，五", "一二三四", "二三四五")
    assert not extra_match("一二三四。", "一二三四", "一二三四五")
    assert not extra_match("。。。。", "你好", "。。。。")
    with pytest.raises(ValueError, match="Incomplete"):
        list(summarize([], [], "test"))
    with pytest.raises(ValueError, match="Mismatched"):
        list(
            summarize(
                [dict(target="a", donor="b", trials=dict.fromkeys(LEVELS))],
                [({"sample_id": "b"}, {"sample_id": "a"})],
                "test",
            )
        )
