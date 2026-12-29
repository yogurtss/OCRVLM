from pathlib import Path
import sys

import pytest
import torch

from ocr_mech.metrics import spelling_history as score
from ocr_mech.metrics.spelling_neighbors import token_id

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_spelling_history as history
import trace_spelling_history as trace


class Letters:
    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))


SAMPLE = dict(key="s0", page="p0", span=dict(visible="poper", prior="paper"), original="OX", count=1,
              anchors=[[[token_id("the")], []], [[], [token_id("later")]]])
TEXT = "the paper comes before poper later."


def fixture():
    source = history.assemble(SAMPLE, [("a", "wrong"), ("b", TEXT)])
    return history.plan(Letters(), SAMPLE, source)


def test_plan_independent_of_spelling_inside_source_appearance():
    result = fixture()
    assert result["source"] == "b"
    replacement = TEXT.replace("paper", "poper")
    assert result == history.plan(Letters(), SAMPLE, history.assemble(SAMPLE, [("b", replacement)]))
    x, t = result["later"]["X"], result["later"]["T"]
    assert history.compatible(x, t)
    assert x["free"] == list(map(ord, "the poper comes before"))
    assert x["common"][-2:] == list(map(ord, " p"))
    assert x["suffix"] == {"X": list(map(ord, "oper")), "O": list(map(ord, "aper"))}
    assert t["control"] not in TEXT and len(t["control"]) == 5
    assert history.assemble(SAMPLE, [("a", "the paper later")]) is None


def test_exchange_sites_require_same_unaltered_query_and_positions():
    sites = trace.groups(4, [3, 4, 2, 1, 6], [3, 7, 2, 1, 6], "cpu")
    assert torch.equal(sites, torch.tensor([4, 4, 4, 4, 4, 1, 2, 2]))
    for alt in ([3, 4], [3, 5], [1], []):
        with pytest.raises(ValueError):
            trace.groups(4, [3, 4], alt, "cpu")


def test_complete_word_only():
    assert trace.first_word("  hello\nnext") == "hello"
    assert trace.first_word("  hello", True) == "hello"
    assert trace.first_word("  hello") is None
    assert trace.first_word("!hello ", True) is None


def test_partition_includes_aggregate_and_assigns_interaction_symmetrically():
    terms = score.contributions([int(i & 1 > 0) + 4*int(i & 3 == 3) + 2*int(i & 8 > 0) for i in range(16)])
    assert terms == dict(changed=3, later=2, prior=0, memory=2, only_changed=1, entire=7)
    with pytest.raises(ValueError):
        score.contributions([1]*7)


def manipulations(p):
    result = {}
    foe = p["later"]["T"]["control"]
    words = {**p["forms"], "T": foe}
    for k in score.CASES:
        a, b = (int(x == "X") for x in k)

        def value(n):
            return dict(first=n, word=2*n, causal_drift=0)

        result[k] = dict(
            early=value(5*a-2*b),
            later={h: value(a+4*b+j) for h, j in (("O", 0), ("X", 3), ("T", 1))},
            matched={"X": value(3), "T": value(0)},
            exchange=dict(odds=[2*(i & 1) for i in range(8)], slots=[1, 5, 3], error=0, split_drift=0),
            greedy={h: dict(word=words[h.split("_")[-1]]) for h in ("O", "X", "T", "to_X", "to_T")},
            grid=[1, 5, 8],
        )
    return result


def test_factorial_effects_keep_unobserved_and_greedy_assays_separate():
    p = fixture()
    data = manipulations(p)
    v, _ = score.page(p, data)
    assert v["first"]["earlier_print"] == 1 and v["first"]["later_print"] == -2
    assert v["first"]["earlier_written"] == 3 and v["first"]["matched_written"] == 2
    assert v["word"]["own_second"] == 8
    assert v["generation"]["copied_error_O"] == 1 and v["generation"]["swap_O"] == 1
    rows, counts, audit = score.summarize(
        "model", [SAMPLE, dict(SAMPLE, key="s1", page="p1")],
        {"s0": (p, data), "s1": (None, {})}, 12,
    )
    assert audit["missing"] == 1 and audit["one_token"] == 1 and len(counts) == 40
    assert all(r["p_holm"] == 1 for r in score.adjust(rows, ["model"]) if r["primary"])
    with pytest.raises(ValueError):
        score.adjust(rows, ["model", "other"])
    with pytest.raises(ValueError):
        score.page(p, {"XO": data["XO"]})
