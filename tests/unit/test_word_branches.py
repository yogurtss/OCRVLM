from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ocr_mech.interventions import word_branches as branches


class CharacterContext:
    """One id per character, with a fixed public history for each of three images."""

    def __init__(self, drift=0.0):
        self.tok = SimpleNamespace(
            eos_token_id=0, decode=lambda ids, **_: "".join(chr(n) for n in ids)
        )
        self.drift = drift

    def encode(self, text):
        return [ord(c) for c in text]

    def extend(self, prompt, seqs):
        history = torch.tensor(seqs).repeat_interleave(len(prompt), dim=0)
        ids = torch.cat((prompt.repeat(len(seqs), 1), history), 1)
        return {"ids": ids}

    def lm(self, ids, use_cache):
        assert not use_cache
        logits = torch.nn.functional.one_hot(ids.cumsum(1) % 16, 16).float() * 2
        logits[3:, :, 1] += self.drift
        return SimpleNamespace(last_hidden_state=logits)

    @staticmethod
    def head(tensor):
        return tensor


def test_bounds_cover_first_matching_token_or_eos():
    ctx = CharacterContext()
    old, new, index = branches.branches(ctx, "An ", "oak", "oaks", " tree", 16)
    assert old == ctx.encode("An oak ")
    assert new == ctx.encode("An oaks ")
    assert index == len("An oak")
    assert branches.branches(ctx, "", "oak", "oak", "", 10) is None
    assert branches.branches(ctx, "", "oak", "oaks", "", 4) is None
    assert branches.branches(ctx, "", "oak", "oaks", "", 5)[1][-1] == 0
    ctx.tok.decode = lambda *args, **kwargs: "damaged"
    assert branches.branches(ctx, "An ", "oak", "oaks", "", 10) is None


def test_paired_scores_match_separate_unpadded_sums():
    ctx = CharacterContext()
    prompt = torch.tensor([[2, 3], [4, 5], [8, 9]])
    old, new, i = [8, 6, 2], [8, 7, 4, 3, 2], 1
    a, b, first, drift = branches.paired_scores(ctx, prompt, old, new, i)
    assert drift == 0
    for path, actual in [(old, a), (new, b)]:
        logits = ctx.lm(**ctx.extend(prompt, [path[:-1]]), use_cache=False).last_hidden_state
        offset = prompt.shape[1] - 1
        expected = sum(
            logits[:, j + offset].log_softmax(-1)[:, path[j]] for j in range(i, len(path))
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(first, logits[:, i + offset])
    with pytest.raises(ValueError, match="first divergent"):
        branches.paired_scores(ctx, prompt, old, new, 2)
    with pytest.raises(ValueError, match="drift"):
        branches.paired_scores(CharacterContext(0.1), prompt, old, new, i)


def test_whiteout_uses_disjoint_equal_area_matched_ink():
    x = np.full((10, 24, 3), 255, np.uint8)
    x[:4, :6] = x[6:, 18:] = 0
    im = Image.fromarray(x)
    views, other = branches.views(im, (0, 0, 6, 4))
    assert other == [18, 6, 24, 10]
    assert np.array_equal(np.asarray(im), x)
    for view, box in zip(views[1:], [(0, 0, 6, 4), other], strict=True):
        l, t, r, d = box
        expected = x.copy()
        expected[t:d, l:r] = 255
        assert np.array_equal(np.asarray(view), expected)
    assert branches.views(im, [0, 0, 24, 10]) is None
    with pytest.raises(ValueError):
        branches.views(im, [-1, 0, 6, 4])


def test_compare_refuses_grid_mismatch():
    ctx = CharacterContext()
    ctx.prepare = lambda *args: {"image_grid_thw": torch.tensor([[1, 2, 3], [1, 2, 4], [1, 2, 3]])}
    with pytest.raises(ValueError, match="grid"):
        branches.compare(
            ctx,
            Image.new("RGB", (20, 10)),
            "",
            {"old": "read", "new": "red", "box": [0, 0, 4, 8]},
            "",
            20,
        )
