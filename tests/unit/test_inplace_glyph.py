from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw

from ocr_mech.adapters.context_paddle import ContextPaddle
from ocr_mech.interventions import inplace_glyph as policy
from ocr_mech.metrics import inplace_glyph as metrics


def trial():
    return dict(step=1, index=1, first=2, second=3, other="旗",
                scores=[5, -1, -1, 0, -4, 4], gap=1)


def test_in_place_swap_retains_identical_outside_and_shifted_support():
    source = Image.new("RGB", (44, 16), "red")
    g = Image.new("L", (24, 24), "white")
    other = g.copy()
    ImageDraw.Draw(other).rectangle((2, 2, 12, 12), fill=0)
    imgs = policy.draw(source, (8, 0, 18, 16), (244, 244, 244), [g, other])
    assert len(imgs) == 6
    assert imgs[0].tobytes() == source.tobytes()
    assert imgs[1].tobytes() == imgs[2].tobytes() != imgs[3].tobytes()
    assert imgs[3].crop((8, 0, 18, 16)).tobytes() == imgs[5].crop((34, 0, 44, 16)).tobytes()
    for i in range(6):
        assert imgs[i].crop((18, 0, 34, 16)).tobytes() == source.crop((18, 0, 34, 16)).tobytes()
    assert policy.draw(source, (2, 0, 36, 16), (240,) * 3, [g, other]) is None


@pytest.mark.parametrize("ids,paths,next_tokens", [
    ([4, 2], [[4, 2], [4, 3]], [None]),
    ([4, 2, 1], [[4, 2, 1], [4, 3, 1]], [1, None]),
    ([4, 2, 1, 0, 3, 5], [[4, 2, 1, 0], [4, 3, 1, 0]], [1, 0, 3]),
])
def test_preserve_native_history_and_include_eos_only_with_room(ids, paths, next_tokens):
    assert policy.branches(ids, trial()) == (paths, next_tokens)
    with pytest.raises(ValueError):
        policy.branches(ids, dict(trial(), first=1))


class TinyModel:
    def embed_tokens(self, ids):
        return torch.nn.functional.one_hot(ids, num_classes=6).float()

    def __call__(self, inputs_embeds, **kwargs):
        return SimpleNamespace(last_hidden_state=inputs_embeds)


class TinyContext:
    extend = ContextPaddle.extend
    lm = TinyModel()
    eos = {5}

    def prepare(self, images, task):
        return dict(input_ids=torch.tensor([[1, 2]] * len(images)),
                    image_grid_thw=torch.tensor([[1, 4, 8]] * len(images)))

    def visual(self, batch):
        ids = batch["input_ids"]
        return self.lm.embed_tokens(ids), torch.zeros(3, *ids.shape)

    def head(self, state):
        # Hidden states carry only the previously consumed ID.
        x = torch.zeros_like(state)
        x[:, 2] = 3 * state[:, 4]
        x[:, 3] = state[:, 4]
        x[:, 5] = 4 * state[:, 3]
        return x


def test_full_context_scores_at_true_predecessor_and_future_gap():
    paths, next_tokens = policy.branches([4, 2], trial())
    (direct, total), error = policy.score(TinyContext(), [None, None], paths, next_tokens)
    assert error == 0 and direct == [-2, -2]
    expected = -2 + 4 + torch.log(torch.tensor(6.0) / (torch.exp(torch.tensor(4.0)) + 5))
    assert total == pytest.approx([float(expected)] * 2)


def test_position_specificity_and_paired_candidate_comparisons():
    step = [-1, -4, -10, 3, -1, 1]
    path = [2, -0.5, -6, 3, -2, 0]
    obs = dict(step=step, path=path, count=3, eos=False, common=0, drift=0)
    bad = dict(obs, step=[-1, -4, -10, 3, -10, 3])
    assert policy.choose("国期", [trial()], [obs])["inplace"] == "国旗"
    assert policy.choose("国期", [trial()], [bad])["inplace"] == "国期"
    assert policy.choose("国期", [trial()], [bad])["path"] == "国旗"
    with pytest.raises(ValueError):
        policy.choose("国期", [trial(), trial()], [bad, obs])
    with pytest.raises(ValueError):
        policy.evidence([float("nan")] * 6)
    rows = [dict(sample_id="a", source="casia_hwdb2", group_id=1, task="text", gt="国旗")]
    results, groups = metrics.evaluate(
        rows, {"a": dict(pred="国期")}, {"a": dict(candidates=[trial()])}, {"a": [obs]}
    )
    main = next(r for r in results if r["method"] == "inplace" and r["reference"] == "baseline")
    assert main["ar"] == 1 and main["rescued"] == main["slot_improved"] == 1
    assert len(groups) == 4 and {g["stratum"] for g in groups} == {"all", "second_true"}
