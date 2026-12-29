"""The event ends on the first crossing of a character boundary, including EOS if required."""

from types import SimpleNamespace

import pytest
import torch

from ocr_mech.interventions.prefix_mass import SurfaceIndex, common_length, event, likelihoods


class TinyVocabulary:
    words = ["", "甲", "乙", "甲乙", "甲乙丙", "乙丙", "�", "甲"]
    eos_token_id = 0

    def __len__(self):
        return len(self.words)

    def decode_batch(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return [self.words[i] for [i] in ids]


def test_covers_stop_on_the_earliest_matching_token_and_include_all_continuations():
    idx = SurfaceIndex(TinyVocabulary())
    assert common_length("甲乙", "甲") == 1
    assert idx.covers("甲乙") == [((), (3, 4)), ((1,), (2, 5)), ((7,), (2, 5))]
    assert idx.covers("甲乙", eos=True) == [((3,), (0,)), ((1, 2), (0,)), ((7, 2), (0,))]
    assert idx.covers("甲乙", budget=2) is None
    assert idx.covers("甲乙", budget=3) is not None
    assert idx.covers("缺") is None
    assert event(idx, (6,), "甲乙丙", 2) is None
    assert event(idx, (2,), "甲乙丙", 2) is None
    assert event(idx, (1,), "甲", 2) == ((1,), [((), (0,))])
    assert event(idx, (1,), "甲乙", 2) == ((1,), [((), (2, 5))])


def test_first_cover_probability_matches_direct_enumeration_for_multiple_views():
    # The first two columns are scaled differently in each image. Logits also
    # depend on the most recent history ID to catch accidental EOS padding.
    tok = TinyVocabulary()
    idx = SurfaceIndex(tok)

    def logits(token, view):
        return torch.tensor([token * 0.1, view * 0.1, -0.2, 0.3, 0.11, token * 0.2, 2.0, 0.35])

    def extend(v, paths):
        hidden = torch.stack(
            [
                torch.stack([logits(i, view) for i in [0, *path]])
                for path in paths
                for view in [1, 2]
            ]
        )
        return {"hidden": hidden}

    ctx = SimpleNamespace(
        tok=tok,
        extend=extend,
        lm=lambda hidden, use_cache: SimpleNamespace(last_hidden_state=hidden),
        head=lambda x: x,
    )
    visual = (torch.zeros(2, 1, 1),)
    queries = {k: event(idx, (), "甲乙", k) for k in [1, 2, 3]}
    results = likelihoods(ctx, visual, queries, chunk=4)
    for view in (1, 2):
        p, q, r, s, t = [logits(i, view).softmax(-1) for i in (0, 1, 7, 3, 2)]
        marg = p[3] + p[4] + p[1] * (q[2] + q[5]) + p[7] * (r[2] + r[5])
        end = p[3] * s[0] + (p[1] * q[2] + p[7] * r[2]) * t[0]
        for key, want in [(1, p[1] + p[3] + p[4] + p[7]), (2, marg), (3, end)]:
            assert results[key][view - 1].exp().item() == pytest.approx(want.item())


def test_coverage_control_keeps_anchor_in_a_word_and_falls_back_symmetrically():
    from ocr_mech.interventions.cover_fusion import choose, native_cover, prepare
    from ocr_mech.interventions.span_fusion import evidence

    class Vocab(TinyVocabulary):
        words = ["", "甲", "乙", "甲乙", "甲乙丙", "乙丙", "�", "丁", "丁乙", "丙"]

    idx = SurfaceIndex(Vocab())
    texts = ["甲乙丙", "丁乙丙"]
    paths = [[4], [7, 5]]
    rec = dict(
        content=1, regions=[(0, 1, 0, 1)], edges=evidence(paths, [[-1, -1], [-2, -2, -1]], [1, 3])
    )
    edges, reqs = prepare(idx, paths, texts, rec, 16)
    assert reqs[0, "native", 0] == ((), [((), (4,))])
    assert reqs[0, "native", 1] == ((), [((7,), (5,))])
    assert ((), (3, 4)) in reqs[0, "sum", 0][1]
    assert ((), (8,)) in reqs[0, "sum", 1][1]
    assert native_cover(reqs[0, "sum", 1], [6]) is None
    raw = {(0, "sum", 0): -4, (0, "sum", 1): -3, (0, "native", 0): -5, (0, "native", 1): -6}
    assert choose(edges, raw, 1.5) == dict(sum=1, native=0)
    with pytest.raises(ValueError, match="endpoint"):
        choose(edges, {(0, "sum", 0): -1}, 1)
    edges, reqs = prepare(idx, paths, texts, rec, 1)
    assert reqs == {}
    assert choose(edges, {}, 1.5) == dict(sum=0, native=0)


def test_inserted_terminal_character_requires_eos_on_both_paths():
    from ocr_mech.interventions.cover_fusion import prepare
    from ocr_mech.interventions.span_fusion import evidence

    idx = SurfaceIndex(TinyVocabulary())
    paths = [[1], [1, 2]]
    rec = dict(
        content=1, regions=[(1, 1, 1, 2)], edges=evidence(paths, [[-1, -1], [-1, -2, 0]], [1, 3])
    )
    _, req = prepare(idx, paths, ["甲", "甲乙"], rec, 16)
    assert req[0, "native", 0] == ((1,), [((), (0,))])
    assert req[0, "native", 1] == ((1,), [((2,), (0,))])
