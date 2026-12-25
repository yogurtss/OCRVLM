from types import SimpleNamespace

import pytest
import torch

from ocr_mech.data.context_pairs import formula_stress, sequence, verify_quartet
from ocr_mech.interventions.context import (
    balanced,
    divergence,
    patch_cache,
    matched_pair,
    nested_branches,
)
from ocr_mech.metrics.context import event


def test_controlled_formulas():
    groups = set()
    for rows, images in formula_stress():
        assert [r["c"] * 2 + r["x"] for r in rows] == [0, 1, 2, 3]
        assert len({r["split"] for r in rows}) == 1
        assert rows[0]["group"] not in groups
        groups.add(rows[0]["group"])
        for row in rows:
            assert event(row, row["gt"]) == row["x"]
    assert len(groups) == 128


def test_bad_quartet():
    im, _ = sequence("script", 0, 1, 1, 1)
    with pytest.raises(ValueError):
        verify_quartet([im] * 4)


def test_history_cache_exchange_is_involutive():
    x = torch.arange(2 * 3 * 5 * 4).reshape(2, 3, 5, 4)
    layer = SimpleNamespace(keys=x.clone(), values=x.clone())
    cache = SimpleNamespace(layers=[layer])
    patch_cache(cache, [1, 3])
    for t in (layer.keys, layer.values):
        assert torch.equal(t[0, :, 1], x[1, :, 1])
        assert torch.equal(t[:, :, 2], x[:, :, 2])
    patch_cache(cache, [1, 3])
    assert torch.equal(layer.keys, x) and torch.equal(layer.values, x)


def test_balancing_and_aligned_events():
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 7.0, -2.0])
    assert torch.equal(balanced([a, a]), a)
    assert torch.equal(balanced([a, b]), balanced([b, a]))
    assert divergence([1, 2, 3], [1, 2, 8]) == 2
    with pytest.raises(ValueError):
        divergence([1], [1, 2])
    tags = dict(ecel=1, ucel=2, fcel=3, lcel=4, nl=5)
    assert matched_pair([3, 1, 5, 3, 3, 5, 3, 2], tags) == (1, 7, (1, 2))
    assert matched_pair([1, 3, 5, 3, 2], tags) is None


def test_latex_variants_and_missing_events():
    r = dict(kind="fraction", task="formula", repeat=1)
    assert event(r, r"\[a+{b\over c}+{d+e\over f}\]") == 1
    assert event(r, r"\frac{a+b}{c}+d+\frac{e}{f}") == 0
    assert event(r, r"\frac{a+b}{c}") is None
    r["kind"] = "powers"
    assert event(r, "x^{3}_{2}+x^{2}_{4}") == 1
    r["kind"] = "nested"
    assert event(r, "x_{i1}+x_{i_{2}}") == 1
    assert event(r, "x_{i1}+x_{i2}") == 0
    assert event(r, "x_{i1}+x_{2}") is None
    rows, choices = nested_branches("x_{i1}+x_{i_{2}}")
    assert len(set(r["gt"] for r in rows)) == 4
    assert choices == ["x_{i1}+x_{i2}", "x_{i1}+x_{i_{2}}"]
    assert nested_branches("x_{i1}+x_{2}") is None


def test_diagnose_one_image_with_four_transcripts():
    from ocr_mech.interventions.context import diagnose

    class Scores:
        def visual(self, batch):
            return batch

        def encode(self, text):
            return [int(t) for t in text]

        def forced(self, visual, tokens, start):
            assert start == 1
            logits = torch.tensor([[1.0, 2.0]])
            return logits[:, tokens[1]], logits

    result = diagnose(Scores(), None, [{"gt": s} for s in ["00", "01", "10", "11"]])
    assert len(result) == 1
    assert result[0]["full"] == [1.0, 1.0]


def test_quartet_reports_depend_on_history_and_evidence():
    from ocr_mech.experiments.context_report import summary

    rows = []
    for c in range(2):
        for x in range(2):
            m = [2 * x - 1 + 3 * (2 * h - 1) for h in range(2)]
            rows.append(
                dict(
                    c=c,
                    x=x,
                    observed=c,
                    probe=dict(first=m, full=m, routes=None),
                    rollout=None,
                    truncated=False,
                )
            )
    result = summary(rows)
    assert result["full"]["prefix"] == [6.0, 4]
    assert result["full"]["target"] == [2.0, 0]
    assert result["full"]["wins"] == 2
    assert result["full"]["balanced"] == 4


def test_brace_control_keeps_target_fixed_unless_aligned():
    from ocr_mech.experiments.context import match_lengths

    rows = [{"gt": "x_{i1}+x_{i2}"}, {"gt": "x_{i_{1}}+x_{i2}"}]
    assert match_lengths(rows)[0]["gt"] == "x_{i{1}}+x_{i2}"
    assert match_lengths(rows, True)[0]["gt"] == "x_{i{1}}+x_{i{2}}"
    assert match_lengths(rows)[1] == rows[1]
