from types import SimpleNamespace

import pytest
import torch

from ocr_mech.interventions.factorial import (
    FactorialConfig,
    limit_history,
    masks,
    packed_scores,
    run_pass,
    scan,
    select_edit,
)
from ocr_mech.interventions.view_replay import (
    alternatives,
    changed_spans,
    choose_edit,
    detail_accept,
    refine_draft,
    safe_output,
    well_formed_table,
)


def test_conditional_requires_history_and_visual_support():
    c = FactorialConfig()
    good = {"effects": [-1, 2, -1, -3]}
    bad_visual = {"effects": [-1, 2, -1, 3]}
    bad_history = {"effects": [2, 1, -1, -3]}
    assert select_edit([good], c) == good
    assert select_edit([bad_history, bad_visual], c) is None
    assert select_edit([bad_visual], c, "history") == bad_visual
    assert select_edit([bad_history], c, "likelihood") == bad_history
    assert select_edit([{"effects": [1, 1, 1, 1]}], c) is None


def test_tree_masks_and_cleanup():
    offsets = torch.tensor([5, 6, 4])
    branch = (torch.tensor([2, 2, 1]), torch.tensor([0, 0, 1]))
    full, late = masks(3, 4, offsets, branch, 2, torch.float32)
    assert full[0, 0, 0].eq(0).nonzero().flatten().tolist() == [0, 1, 2, 3, 4, 7]
    assert full[0, 0, 2].eq(0).nonzero().flatten().tolist() == [0, 1, 2, 3, 9]
    assert late[1, 0, 1].eq(0).nonzero().flatten().tolist() == [0, 1, 2, 7, 8]
    layers = [torch.nn.Identity(), torch.nn.Identity()]
    with pytest.raises(RuntimeError), limit_history(layers, 1, late):
        assert len(layers[1]._forward_pre_hooks) == 1
        raise RuntimeError
    assert not any(m._forward_pre_hooks for m in layers)


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
@pytest.mark.parametrize("restrict", [True, False])
@torch.inference_mode()
def test_packed_log_probs_match_isolated_branches(attn, restrict):
    paddle = pytest.importorskip("transformers.models.paddleocr_vl.modeling_paddleocr_vl")
    torch.manual_seed(7)
    config = paddle.PaddleOCRTextConfig(
        hidden_size=32,
        intermediate_size=48,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=3,
        vocab_size=40,
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [1, 1, 2]},
        attn_implementation=attn,
    )
    lm = paddle.PaddleOCRTextModel(config).eval().requires_grad_(False)
    head = torch.nn.Linear(32, 40).eval().requires_grad_(False)
    cfg = FactorialConfig(window=2, cut_ratio=0.5, min_prob=0.001)
    condition = cfg if restrict else None
    p = 5
    pos = torch.arange(p).view(1, 1, p).expand(3, 1, p).clone()
    pos[1, 0, 2] = 0
    visual = torch.randn(1, p, 32)
    other = torch.randn(1, p, 32)
    prompts = torch.cat([visual, visual, other, other])
    m = SimpleNamespace(lm=lm, head=head, pos=pos, emb=visual)

    def prefill(ids):
        text = lm.embed_tokens(torch.tensor(ids))[None].expand(4, -1, -1)
        x = torch.cat([prompts, text], 1)
        position = torch.cat([pos, pos[..., -1:] + torch.arange(1, len(ids) + 1)], dim=-1)
        return run_pass(
            m, x, position.expand(-1, 4, -1), torch.arange(x.size(1)), len(ids), condition
        )

    ids = [1, 3, 4, 5, 6, 7, 8, 9, 10]
    out = prefill(ids)
    labels = torch.tensor(ids + [2])
    ref, top, values, _ = scan(head, out.last_hidden_state[:, p - 1 :], labels, cfg)
    raw = head(out.last_hidden_state[:, p - 1 :]).log_softmax(-1)
    torch.testing.assert_close(
        ref, raw.gather(2, labels[None, :, None].expand(4, -1, 1)).squeeze(2)
    )
    torch.testing.assert_close(values, raw.gather(2, top[None].expand(4, -1, -1)))
    # Replacement, insertion, deletion and EOS-only branch, including overlapping prefixes.
    branches = [
        (0, 0, 3, [11, 3, 4]),
        (4, 0, 8, [16, 6, 7, 8, 9]),
        (4, 0, 8, [7, 8, 9]),
        (8, 0, 10, [2]),
    ]
    actual = packed_scores(m, out.past_key_values, branches, len(ids), condition)
    for col, (start, _, _, tail) in enumerate(branches):
        if len(tail) == 1:
            assert not actual[:, col].count_nonzero()
            continue
        independent = prefill(ids[:start] + tail[:-1])
        h = independent.last_hidden_state[:, p + start :]
        scores = head(h).log_softmax(-1)
        labels = torch.tensor(tail[1:])[None, :, None].expand(4, -1, 1)
        torch.testing.assert_close(
            actual[:, col], scores.gather(2, labels).sum((1, 2)), atol=1e-5, rtol=1e-5
        )
    assert not any(m._forward_pre_hooks for m in lm.layers)


def test_syntax_guards():
    assert well_formed_table("<fcel>x<lcel><nl><ucel><xcel><nl>")
    assert not well_formed_table("<fcel>x<lcel><nl><ucel><ecel><nl>")
    assert not well_formed_table("<lcel><nl>")
    assert not well_formed_table("<ecel><ecel><nl><fcel>x<nl>")
    assert not well_formed_table("<fcel>x")
    assert safe_output("formula", r"\[x^{2}\]", r"\[x^{3}\]")
    assert not safe_output("formula", r"\[x^{2}\]", r"\[x^2}\]")
    assert not safe_output("text", "abc", "abc")
    assert not safe_output("text", "abc", "�")


def test_replay_no_change_and_disagreement():
    assert changed_spans([1, 2, 3, 4, 5, 6], [1, 8, 3, 4, 5, 7]) == [(1, 2, [8]), (5, 6, [7])]
    assert changed_spans([1, 2, 3], [1, 2, 3]) == []
    assert dict(alternatives([3, 4], 0, 4))["delete"] == []
    assert refine_draft(None, [1, 2], [(0, 0, 1), (0, 0, 2)], {2}, 5, 2) == ([1], True, 1)
    edit = {"gains": [2, 4, -1]}
    assert choose_edit([edit], "agreement", 0) is None
    assert choose_edit([edit], "mean", 0) == edit
    assert not detail_accept([(1, 0), (-1, -2)], 0.5, 0)
    assert detail_accept([(1, -2), (-1, -3)], 0.5, 0)
