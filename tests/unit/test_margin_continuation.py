from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ocr_mech.data.margin_exchange import Margin, conditions
from ocr_mech.data.margin_halves import VIEWS, crossed
from ocr_mech.metrics import margin_continuation as metrics
from ocr_mech.tracing import margin_continuation as trace


@pytest.mark.parametrize("side", ["above", "below"])
def test_crossed_views_are_exact_original_and_transfer_endpoints(side):
    a = Margin("h", "a", 0, 1, side, .08, .26, 131, 21)
    b = Margin("s", "b", 2, 3, side, -.1, .32, 172, 23)
    rng = np.random.default_rng(5)
    img, src = [
        Image.fromarray(rng.integers(0, 256, (t.height, t.width, 3), dtype=np.uint8))
        for t in (a, b)
    ]
    views = crossed(img, a, src, b)
    old, _ = conditions(img, a, src, b)
    assert tuple(views) == VIEWS
    for here, prev in (("aa", "original"), ("bb", "swapped"), ("blank", "blank")):
        assert np.array_equal(views[here], old[prev])
    mask = a.mask()
    for view in views.values():
        assert np.array_equal(np.asarray(view)[~mask], np.asarray(img)[~mask])
    for key in ("aa", "ab", "ba", "bb"):
        for i, half in enumerate((np.arange(a.width) < 65, np.arange(a.width) >= 65)):
            plain = np.asarray(views[key])
            source = np.asarray(views[2 * key[i]])
            assert np.array_equal(plain[:, half], source[:, half])
            mirror = np.asarray(views["mirror_" + key])
            for y, row in enumerate(mask):
                assert np.array_equal(plain[y, row & half], mirror[y, row & half][::-1])


def path(key, n=9):
    """The left glyphs determine the beginning and the right glyphs determine the end."""
    refs = [4] * n
    values = {}
    for name in VIEWS:
        view = "aa" if name == "repeat" else name
        signals = [False] * n
        if len(view) == 2:
            signals = [view[int(i >= n // 2)] == key for i in range(n)]
        values[name] = dict(
            logp=[-1.0 if b else -3.0 for b in signals],
            top=[4 if b else 7 for b in signals],
        )
    return dict(tokens=refs, measures=values)


@pytest.mark.parametrize("key", ["a", "b"])
def test_left_contrast_respects_the_reference_not_the_host(key):
    p = path(key)
    result = metrics.contrasts(p, key, "logp")
    assert result["early_left_minus_right"] == 2.0
    assert result["late_left_minus_right"] == -2.0
    assert result["source"] == result["after_four"] == result["after_eight"] == 2
    assert result["interaction"] == result["trimmed"] == result["adjusted"] == 2.0
    assert result["mirror_interaction"] == 0
    top = metrics.contrasts(p, key, "top")
    assert top["adjusted"] == top["interaction"] == 1
    p["measures"]["mirror_ab"] = p["measures"]["ab"]
    p["measures"]["mirror_ba"] = p["measures"]["ba"]
    assert metrics.contrasts(p, key, "top")["adjusted"] == 0


def test_both_references_on_both_hosts_required_for_each_summary():
    def item(b):
        return dict(histories=dict(ordered=dict(a=path("a"), b=b)))

    x = item(path("b"))
    short = item(dict(excluded="short"))
    outputs = [[x, x], [x, short], [item(path("b", 6)), x]]
    results = list(metrics.summarize(outputs, "ordered"))
    assert all(r["short"] == 1 and r["references"] == 12 for r in results)
    assert all(r["pairs"] == (1 if r["metric"] == "after_eight" else 2) for r in results)
    assert all(r["duplicate_max"] == r["duplicate_flips"] == 0 for r in results)
    with pytest.raises(ValueError, match="directions"):
        list(metrics.summarize([[x]], "ordered"))
    bad = item(path("b"))
    del bad["histories"]["ordered"]["b"]["measures"]["ba"]
    with pytest.raises(ValueError, match="Incomplete"):
        metrics.evaluate(bad, "ordered")


class IdentityContext:
    """Last token is always the most probable next token. Check the exact offset."""
    eos = {0}

    def __init__(self):
        self.tok = SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids)))
        self.calls = []

    def encode(self, text):
        return list(map(ord, text))

    def prepare(self, views, task):
        return dict(image_grid_thw=torch.ones((len(views), 3), dtype=torch.long))

    def visual(self, batch):
        n = len(batch["image_grid_thw"])
        return torch.full((n, 1), ord("X")), torch.ones(3, n, 1)

    def extend(self, visual, choices):
        prompt, _ = visual
        ids = torch.tensor(choices).expand(len(prompt), -1)
        self.calls.append(choices[0])
        return dict(ids=torch.cat((prompt, ids), 1))

    def lm(self, ids, use_cache):
        assert not use_cache and not torch.is_grad_enabled()
        return SimpleNamespace(last_hidden_state=ids.unsqueeze(-1))

    def head(self, x):
        return torch.nn.functional.one_hot(x.squeeze(-1), 128).float()


def test_replay_keeps_prefix_but_scores_only_the_donor():
    ctx = IdentityContext()
    x = trace.measure(ctx, dict.fromkeys(VIEWS), "H", "abcdef", "123456", "below")
    o = x["histories"]["ordered"]["a"]
    i = x["histories"]["isolated"]["a"]
    assert o["tokens"] == i["tokens"] == ctx.encode("abcdef")
    assert o["prefix"] == ctx.encode("H\n") and not i["prefix"]
    assert o["measures"]["aa"]["top"] == ctx.encode("\nabcde")
    assert i["measures"]["aa"]["top"] == ctx.encode("Xabcde")
    assert len(ctx.calls) == 4 and ctx.calls[0] == ctx.encode("H\nabcde")
    assert trace.encode(ctx, "", "abc")["excluded"] == "short"
    ctx.tok.decode = lambda *args, **kw: "wrong"
    assert trace.encode(ctx, "", "123456") == dict(excluded="encoding")
