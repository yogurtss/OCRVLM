from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ocr_mech.interventions.focus_replay import (
    axis,
    branches,
    choose,
    formula_edit,
    observe,
    paired,
    peaks,
    rejoin,
    single_edit,
    value,
    window,
    zooms,
)


def test_rejoin_requires_suffix_or_eos_and_supports_length_changes():
    assert rejoin([1, 2, 3, 4, 5], [7, 8, 2, 3, 4, 9], 0) == [7, 8, 2, 3, 4, 5]
    assert rejoin([1, 2, 3], [7, 3, 0, 4], 0) == [7, 3]
    assert rejoin([1, 2, 3], [7, 3], 0) is None
    assert rejoin([1, 2, 3], [7, 0, 1, 2, 3], 0) == [7]
    assert rejoin([1, 2, 3, 4], [5, 2, 3, 7, 9], 0) is None


def test_only_one_complete_visible_change():
    assert formula_edit(r"\[y_{22}-1\]", r"\[y_{2}=-1\]") == "atom"
    assert formula_edit(r"x>\frac{1}{3}", r"x>\frac{7}{3}") == "atom"
    assert formula_edit("k_{3}x", "kx") == formula_edit("kx", "k_{3}x") == "script"
    for base, alt in (
        (r"\rho", "P"),
        ("mx", "NY"),
        ("a^{2}", "a_{2}"),
        ("x", "x_{123}"),
        (r"q\tag{3}", r"q\tag{4}"),
        ("32+5=37", "32+5=317"),
        ("x_{1}", "x_{2"),
        ("12.23", "12,23"),
        ("x=y", "x<z"),
    ):
        assert formula_edit(base, alt) is None
    assert single_edit("一周左右", "一周右左", "text") == "swap"
    assert single_edit("价格", "价值", "text") == "glyph"
    assert not single_edit("测试", "文字", "text")
    assert single_edit("<fcel>X<ecel><nl>", "<fcel>B<ecel><nl>", "table") == "glyph"
    assert not single_edit("<fcel>X<ecel><nl>", "<fcel>X<lcel><nl>", "table")


def test_consistent_requires_same_evidence_on_first_and_whole_paths():
    hide = [-1, -6, -1, -1, -1, -1, -1]
    zoom = [-1, -1, -1, 2, 1, 3, 1]
    item = dict(first=hide, effects=zoom)
    assert value(item, "whole") == 2 and value(item, "first") == 4
    assert choose([item]) is None
    assert choose([dict(item, effects=hide)])
    assert choose([dict(item, first=zoom)])
    far = [-1, -6, -6, 2, 2, 2, 1]
    assert choose([dict(first=far, effects=far)]) is None
    assert choose([dict(first=hide, effects=hide)], margin=4) is None


def test_zoom_is_monotone_with_mirrored_budget_and_fixed_sizes():
    u, v = (axis(336, 120, t, 1, 28) for t in (0.23, 0.77))
    assert np.allclose(u, 119 - v[::-1])
    assert (np.diff(u) > 0).all()
    a = np.arange(120 * 56).reshape(56, 120).astype(np.uint8)
    image = Image.fromarray(a).convert("RGB")
    views, near, far = window(image, (3, 13), (0.35, 0.3))
    assert near[2] <= far[0] and near[2] - near[0] == far[2] - far[0]
    assert all(v.size == image.size for v in views)
    assert np.array_equal(views[0].crop(far), views[1].crop(far))
    warped = zooms(image, (3, 13), (0.35, 0.3), 28)
    assert len(warped) == 4 and all(v.size == (364, 84) for v in warped)


def small_lm(attn):
    paddle = pytest.importorskip("transformers.models.paddleocr_vl.modeling_paddleocr_vl")
    torch.manual_seed(7)
    cfg = paddle.PaddleOCRTextConfig(
        hidden_size=32,
        intermediate_size=48,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=41,
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [1, 1, 2]},
        attn_implementation=attn,
    )
    model = paddle.PaddleOCRTextModel(cfg).eval().requires_grad_(False)
    head = torch.nn.Linear(32, 41).eval().requires_grad_(False)
    return model, head


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.inference_mode()
def test_parallel_forks_match_independent_autoregression(attention):
    lm, head = small_lm(attention)
    prompt = torch.randn(1, 7, 32)
    pos = torch.arange(7)[None, None].expand(3, 1, 7).clone()
    pos[2, 0, 3] = 0
    ids = [3, 4, 5, 6, 7, 8, 9]

    def run(seq):
        x = torch.cat([prompt, lm.embed_tokens(torch.tensor([seq]))], dim=1)
        p = torch.cat([pos, pos[..., -1:] + torch.arange(1, len(seq) + 1)], dim=-1)
        return lm(
            inputs_embeds=x,
            position_ids=p,
            attention_mask=torch.ones(x.shape[:2], dtype=torch.long),
            use_cache=True,
        )

    cache = run(ids).past_key_values
    forks = [0, 3, 3, 6]
    first = [28, 29, 30, 31]
    actual = branches(lm, head, pos, cache, len(ids), torch.tensor(forks), torch.tensor(first), 6)
    for j, (start, tok) in enumerate(zip(forks, first, strict=True)):
        prefix = ids[:start]
        path = [tok]
        for _ in range(5):
            path.append(int(head(run(prefix + path).last_hidden_state[0, -1]).argmax()))
        assert actual[j] == path


@torch.inference_mode()
def test_localization_matches_eager_attention_and_hooks_always_removed():
    lm, _ = small_lm("eager")
    module = lm.layers[1].self_attn
    with pytest.raises(RuntimeError), observe(module):
        raise RuntimeError("failure in model")
    assert not module._forward_pre_hooks
    ids = torch.arange(12)[None]
    with observe(module) as state:
        out = lm(input_ids=ids, output_attentions=True)
    assert not module._forward_pre_hooks
    visual = torch.arange(1, 7)
    steps = torch.tensor([0, 2, 3])
    heads = [1, 2]
    actual = peaks(module, state, heads, 8, visual, (2, 3), steps)
    for j, i in enumerate(steps):
        expected = out.attentions[1][0, heads, 7 + i, 1:7].mean(0).reshape(2, 3)
        assert actual[j][0] == pytest.approx((expected.sum(0).argmax().item() + 0.5) / 3)
        assert actual[j][1] == pytest.approx((expected.sum(1).argmax().item() + 0.5) / 2)
        assert actual[j][2] == pytest.approx(expected.sum().item(), abs=1e-6)


@torch.inference_mode()
def test_unequal_paths_are_scored_up_to_the_same_anchor_in_all_views():
    from ocr_mech.adapters.context_paddle import ContextPaddle

    lm, head = small_lm("sdpa")
    c = ContextPaddle.__new__(ContextPaddle)
    c.lm, c.head, c.device, c.tok = lm, head, "cpu", SimpleNamespace(eos_token_id=0)
    v = (torch.randn(7, 6, 32), torch.arange(6)[None, None].expand(3, 7, 6))
    paths = [[5, 6, 20, 9, 0], [5, 8, 7, 6, 20, 9, 0]]
    gains, first = paired(c, v, paths, 1)
    a, x = c.forced(v, paths[0], 1)
    b, y = c.forced(v, paths[1], 1)
    torch.testing.assert_close(torch.tensor(gains), b - a, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        torch.tensor(first), y[:, paths[1][1]] - x[:, paths[0][1]], atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.inference_mode()
def test_query_edge_probe_preserves_other_path_queries_and_cleans_up(attention):
    from ocr_mech.tracing.query_edges import block_edges

    model, _ = small_lm(attention)
    module = model.layers[1].self_attn
    ids = torch.arange(11).repeat(6, 1)
    edits = [None, ([0, 2], [1, 3, 5]), ([1, 3], [2, 4, 6])]
    ref = model(input_ids=ids, use_cache=False).last_hidden_state
    with block_edges(model.layers, 8, {1: edits}):
        out = model(input_ids=ids, use_cache=False, output_attentions=(attention == "eager"))
    assert not module._forward_pre_hooks
    after = out.last_hidden_state
    torch.testing.assert_close(after[::3], ref[::3])
    torch.testing.assert_close(after[:, :8], ref[:, :8])
    torch.testing.assert_close(after[:, 9:], ref[:, 9:])
    torch.testing.assert_close(after[:3], after[3:])
    assert not torch.allclose(after[1, 8], ref[1, 8])
    if attention == "eager":
        attn = out.attentions[1]
        assert torch.all(attn[1, [0, 2], 8][:, [1, 3, 5]] == 0)
        assert torch.all(attn[1, [1, 3], 8][:, [1, 3, 5]] > 0)
        assert torch.all(attn[2, [1, 3], 8][:, [2, 4, 6]] == 0)
        assert torch.count_nonzero(attn.triu(1)) == 0
    with (
        pytest.raises(ValueError, match="support"),
        block_edges(model.layers, 5, {1: [([0], [6])]}),
    ):
        model(input_ids=ids, use_cache=False)
    assert not module._forward_pre_hooks
    torch.testing.assert_close(model(input_ids=ids, use_cache=False).last_hidden_state, ref)


def test_physical_columns_have_same_token_budget_at_both_edges():
    from ocr_mech.experiments.anomaly_probe import image_columns

    assert image_columns(list(range(20)), 2, 10, (0, 0, 20, 10), 100) == [0, 1, 10, 11]
    assert image_columns(list(range(20)), 2, 10, (80, 0, 100, 10), 100) == [8, 9, 18, 19]
    with pytest.raises(ValueError):
        image_columns([0], 2, 10, (80, 0, 100, 10), 100)
