import math
from types import SimpleNamespace

import pytest
import torch

from ocr_mech.interventions import line_proposals as proposal


class Reader:
    eos = {6, 7}

    @staticmethod
    def extend(visual, paths):
        return dict(ids=torch.cat([visual[0].expand(len(paths), -1), torch.tensor(paths)], 1))

    @staticmethod
    def lm(ids, use_cache):
        assert not use_cache
        return SimpleNamespace(last_hidden_state=ids[..., None])

    @staticmethod
    def head(hidden):
        return -((hidden + 1 - torch.arange(8)).float() ** 2)


def test_alternatives_exclude_emitted_id_even_after_argmax_drift():
    hidden = torch.tensor([[0.1, 1.0, 0.5, -100], [2.0, 1.0, 0.6, -99]])
    options, drift = proposal.candidates(
        SimpleNamespace(head=lambda x: x), hidden, [0, 0]
    )
    assert drift == 1 and len(options) == 4
    assert options[0]["step"] == options[0]["token"] - 1 == 0
    assert options[0]["margin"] == pytest.approx(0.9)
    assert all(r["token"] in (1, 2) for r in options)
    assert [q["lp"] for q in options] == sorted((q["lp"] for q in options), reverse=True)


def test_suffixes_use_last_causal_query_before_their_padding():
    options = [dict(step=2, token=3), dict(step=0, token=1)]
    got = proposal.complete(Reader(), (torch.tensor([[0, 0]]),), [2, 3, 4], options, length=4)
    assert got == [[3, 4, 5, 6], [1, 2, 3, 4]]
    with pytest.raises(ValueError):
        proposal.complete(Reader(), (torch.tensor([[0]]),), [2], options)


def test_full_scores_include_all_stops_at_each_paths_own_endpoint():
    paths, reader = [[1], [2, 4], [1, 2, 3, 4]], Reader()
    scores = proposal.full_scores(reader, (torch.tensor([[0, 0]]),), paths)
    for path, actual in zip(paths, scores, strict=True):
        logits = reader.head(torch.tensor([0, *path])[:, None]).float()
        p = logits.softmax(-1)
        expected = sum(math.log(p[i, tok]) for i, tok in enumerate(path))
        expected += math.log(p[-1, 6] + p[-1, 7])
        assert actual == pytest.approx(expected, abs=2e-6)


def test_single_short_content_fragment_only():
    assert proposal.single_fragment("他来过", "他去过") == (1, 2, 1, 2)
    for text in ("他来过", "他来过。", "�", "她来啦", "他来很多很多过", ""):
        assert proposal.single_fragment("他来过", text) is None


def test_branch_rejoins_only_at_a_shared_anchor_and_deduplicates_predictions():
    chars = "_甲乙丙丁戊己庚"
    tok = SimpleNamespace(
        all_special_ids=[20, 21], eos_token_id=20,
        decode=lambda ids, **kwargs: "".join(chars[i] for i in ids),
    )
    ctx = SimpleNamespace(tok=tok, eos={20, 21}, encode=lambda s: [chars.index(c) for c in s])
    base = "甲乙丙丁戊"
    ids = ctx.encode(base)
    options = [{"step": 1}] * 3 + [{"step": 4}]
    paths = [[6, 3, 4, 5], [6, 3, 4, 5], [7, 3, 4], [7, 21, 4, 4]]
    result = proposal.alternatives(ctx, base, ids, options, paths)
    assert [v["pred"] for v in result] == ["甲己丙丁戊", "甲乙丙丁庚"]


def test_truncated_line_skips_before_visual_encoding():
    assert proposal.propose(None, None, None, "正文", [1], True) == dict(skipped=True, proposals=[])
