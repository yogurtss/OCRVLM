from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ocr_mech.experiments.matrix import compatible, dependencies
from ocr_mech.interventions.formula_phase import (
    PLACES,
    generate,
    medoid,
    pool,
    summarize,
    translated_views,
)
from ocr_mech.metrics.formula_phase import controls, matches, stability


def test_position_changes_without_resampling_or_clipping():
    pixels = np.full((28, 112, 3), 237, dtype=np.uint8)
    pixels[:17, 23:28] = 0
    pixels[21:, 45:] = 48
    views = translated_views(Image.fromarray(pixels), 112, 28, 14)
    for view, (cx, cy) in zip(views, [(14, 14), (14, 7), (14, 21), (7, 14), (21, 14)], strict=True):
        p = np.asarray(view)
        assert p.shape == (56, 140, 3)
        assert np.array_equal(p[cy : cy + 28, cx : cx + 112], pixels)
        assert int((p != 237).sum()) == int((pixels != 237).sum())


def test_pooling_is_normalized_per_view_and_invariant_to_duplication():
    logits = torch.tensor([[20.0, 1.0], [2.0, 7.0], [1.0, 4.0]])
    assert logits.mean(0).argmax() == 0
    assert pool(logits) == 1
    assert pool(logits + torch.tensor([[2000.0], [0.0], [2.0]])) == 1
    assert pool(logits[:1].expand(5, -1)) == 0


def test_identical_views_reproduce_the_independent_trajectory_and_stop():
    class Decoder:
        def __call__(
            self, *, inputs_embeds, attention_mask, position_ids, past_key_values, use_cache
        ):
            assert use_cache
            t = past_key_values or 0
            assert attention_mask.size(1) == 2 + t
            assert (position_ids[..., -1] == 1 + t).all()
            return SimpleNamespace(last_hidden_state=inputs_embeds, past_key_values=t + 1)

        def embed_tokens(self, ids):
            return torch.nn.functional.one_hot((ids + 1) % 4, num_classes=4).float()

    read = SimpleNamespace(
        lm=Decoder(),
        head=lambda h: h,
        grid=(1, 1),
        pos=torch.arange(2).repeat(3, 1, 1),
        emb=torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]),
    )
    assert generate([read] * 5, {3}, 12) == [[1, 2]] * 6
    assert generate([read] * 5, {3}, 1) == [[1]] * 6
    other = SimpleNamespace(pos=read.pos + 1, grid=read.grid)
    with pytest.raises(ValueError, match="position"):
        generate([read, other], {3}, 5)


def test_unfiltered_instability_and_guarded_controls_are_separate():
    wrong = r"\[x=8\]"
    right = r"\[x=3\]"
    views = {k: dict(pred=right, truncated=False) for k in (*PLACES, "pooled")}
    views["up"]["pred"] = wrong
    views["left"]["truncated"] = True
    views["down"]["pred"] = r"\[x={3\]"
    info = dict(views=views)
    assert summarize(wrong, info)["majority"] == wrong
    assert medoid(["z", "a"]) == "z"
    baseline = {"i": dict(pred=wrong)}
    results = {"i": dict(phase=info, pred=right)}
    ctls = controls(baseline, results)
    assert ctls["phase_left"]["i"]["pred"] == wrong
    assert ctls["phase_up"]["i"]["pred"] == wrong
    assert ctls["phase_center"]["i"]["pred"] == right
    rows = [dict(sample_id="i", gt="x = 3")]
    assert matches(rows, results) == dict(raw_exact=0, unwrapped_exact=1)
    assert stability(rows, results)["phase_mixed"] == 1
    with pytest.raises(ValueError, match="pooled"):
        controls(baseline, {"i": dict(phase=info, pred=wrong)})
    assert all(x == wrong for x in summarize(wrong, dict(skipped="area")).values())


def test_phase_is_explicit_and_has_only_a_baseline_dependency():
    cfg = dict(engine="formula_phase")
    assert compatible("ovis", cfg) and compatible("paddle", cfg)
    assert not compatible("oxr", cfg)
    assert dependencies("formula_phase", cfg) == ["baseline"]


def test_body_and_unwrapped_are_separate_diagnostics():
    from ocr_mech.metrics.evidence import formula_diagnostics

    rows = [dict(sample_id="a", gt="x+y")]
    pred = {"a": dict(pred=r"x+y\tag{2}")}
    generic = formula_diagnostics(rows, pred, pred)
    phase = matches(rows, pred)
    assert generic.keys().isdisjoint(phase)
    assert generic["body_exact"] == 1
    assert phase["unwrapped_exact"] == 0
