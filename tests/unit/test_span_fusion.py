import itertools
from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_mech.interventions import span_fusion as sf


def test_shared_characters_are_preserved_and_ties_get_one_region():
    x, y = "有一行，错字。", "这一行,措字。"
    pieces = sf.spans(x, y)
    assert pieces == [(0, 1, 0, 1), (3, 5, 3, 5)]
    assert sf.lattice(x, y, pieces) == [x, "这一行，错字。", "有一行,措字。", y]
    assert sf.spans("前人人后", "前人后") == [(1, 3, 1, 2)]
    assert sf.spans("购入", "请购买") == [(0, 0, 0, 1), (1, 2, 2, 3)]
    assert sf.spans("甲中丙后", "乙中丁后", 1) == [(0, 3, 0, 3)]
    assert sf.content_mask("甲，乙", "甲,乙", [(1, 2, 1, 2)]) == 0
    with pytest.raises(ValueError):
        sf.spans("a", "b", 0)


def test_lattice_round_trip_across_gaps_and_ambiguous_repeats():
    values = ["".join(x) for n in range(5) for x in itertools.product("ab", repeat=n)]
    for a in values:
        for b in values:
            parts = sf.spans(a, b)
            options = sf.lattice(a, b, parts)
            assert options[0] == a and options[-1] == b and len(options) <= 8
            assert len(options) == len(set(options))
            assert all(a[l:r] != b[i:j] for l, r, i, j in parts)


def test_worst_context_rule_prevents_a_change_supported_only_by_the_other_change():
    paths = [[1, 3], [2, 3], [1, 4], [2, 4]]
    values = [[0, -10, 0], [0, -7, 0], [0, -4, 0], [0, -3, 0]]
    r = dict(content=3, scores=[-10, -7, -4, -3], edges=sf.evidence(paths, values, [0] * 4))
    assert sf.decide(r, 1.5) == 2
    assert sf.decide(r, 1.5, "original") == 3
    assert sf.decide(r, 1.5, "reverse") == 2
    assert sf.decide(r, 1.5, "first") == 2
    assert sf.decide(r, 1.5, "whole") == 3
    assert sf.decide(r, 1.5, "map_content") == 2
    assert sf.decide(r, 0.5) == 3
    assert sf.decide(dict(r, content=1), 0.5) == 1
    assert sf.decide(dict(r, content=1), 0.5, "whole_content") == 0
    assert sf.decide(dict(r, content=1), 0.5, "unprotected") == 3
    assert sf.decide({}, 0.5) == 0


def test_first_different_token_can_be_the_shorter_paths_eos():
    edges = sf.evidence([[1], [1, 2, 3]], [[-2, -7], [-2, -1, -3, -1]], [-1, -0.5])
    assert edges == [[dict(a=0, b=1, first=6.0, lm=2.0, ctc=0.5)]]


def test_review_only_changes_content_and_can_recover_a_missing_prefix(monkeypatch):
    old, new = "学习一篇文章，体会", "初次学习一篇文章,体会"
    calls = []
    x = Image.new("RGB", (510, 60))
    ctc = SimpleNamespace(alphabet={}, read=lambda _: (new, None))
    rec = dict(pred=old, n_tokens=9, at_limit=False)
    ctx = SimpleNamespace(encode=list, tok=SimpleNamespace(decode=lambda ids, **_: "".join(ids)))
    monkeypatch.setattr(sf, "path_log_probs", lambda p, a, rows: dict.fromkeys(rows, 0))

    def score(ctx, img, paths):
        calls.append(img)
        return [[-20 + 5 * int(p[0] == "初") + 3 * int("," in p)] + [0.0] * len(p) for p in paths]

    monkeypatch.setattr(sf, "score_paths", score)
    assert sf.fuse(ctx, ctc, x, rec, 128)[0] == "初次" + old
    assert sf.fuse(ctx, ctc, x, rec, 5)[0] == old
    assert sf.fuse(ctx, ctc, x, dict(rec, at_limit=True), 128)[0] == old
    assert len(calls) == 1


def test_coverage_probes_distinguish_delayed_and_unequal_progress():
    from ocr_mech.experiments.span_probe import coverage, extent

    assert coverage("第一", "第", 2, 3, 3) == "neither_started"
    assert coverage("第一", "第二步", 2, 3, 3) == "incomplete"
    assert coverage("我们购买", "我们构", 2, 3, 3) == "unequal_suffix"
    assert coverage("好", "好人", 1, 1, 2) == "same_extent"
    assert coverage("汉�", "汉字", 1, 2, 2) == "partial"

    dic = ["", "我们", "购买", "构", "买", "菜"]
    tokenizer = SimpleNamespace(
        eos_token_id=0, decode=lambda tokens, **_: "".join(dic[t] for t in tokens)
    )
    paths = [[1, 2, 5], [1, 3, 4, 5]]
    values = [[-2, -3, -2, -1], [-2, -1, -1, -1, -1]]
    e = sf.evidence(paths, values, [0, 0])[0][0]
    m = extent(tokenizer, paths, values, [(2, 3, 2, 3)], 0, e)
    assert m["first"] == 2 and m["joint"] == 1 and m["plus_one"] == m["lm"] == 2
    assert m["coverage"] == "unequal_suffix"
    assert m["divergent"] == [1, 2]
    with pytest.raises(ValueError):
        extent(tokenizer, paths, values, [(2, 3, 2, 3)], 0, dict(e, lm=4))


def test_two_views_keep_table_tags_and_tex_command_names_aligned():
    from ocr_mech.interventions.view_fusion import aligned_units, replay_controls

    a = "<fcel>apple<fcel>23<nl>"
    b = "<fcel>apples<fcel>234<nl>"
    blocks = aligned_units("table", a, b, 3)
    assert sf.lattice(a, b, blocks)[1] == "<fcel>apples<fcel>23<nl>"
    assert aligned_units("table", a, "<fcel>apple<ecel><nl>", 3) is None
    assert aligned_units("formula", r"\frac{a}{b}", r"\frac{x}{b}", 3)
    for other in [r"\sqrt{a}{b}", r"\frac{{a}}{b}", r"\frac{a_b}{b}"]:
        assert aligned_units("formula", r"\frac{a}{b}", other, 3) is None
    trace = dict(pred=a, alternate=b)
    assert replay_controls(a, trace, 1.0)["views_whole"] == a
    assert replay_controls(a, trace, 1.0)["rescaled_only"] == b


def test_target_probe_keeps_distant_control_disjoint_and_scores_equal_images(monkeypatch):
    from ocr_mech.experiments import span_probe as sp

    x = Image.new("L", (300, 40), 255)
    x.paste(0, (0, 10, 300, 12))
    centers = [(i + 0.5) / 12 for i in range(12)]
    c = SimpleNamespace(
        prepare=lambda views, task: views, visual=lambda v: v, tok=SimpleNamespace(eos_token_id=0)
    )
    ctc = SimpleNamespace(alphabet={}, read_bands=lambda images: [(None, 1), (None, 2)])

    def score(ctx, views, choices, pivot):
        assert len(views) == 2
        assert choices == [[1, 3, 0], [1, 2, 0]] and pivot == 1
        return [0.5, 2], [0, -1]

    monkeypatch.setattr(sp, "paired", score)
    monkeypatch.setattr(sp, "path_log_probs", lambda p, a, s: {"x": 3, "y": p})
    args = (["x", "y"], [[1, 3], [1, 2]])
    assert not sp.target_response(c, ctc, x, centers, (3, 4, 3, 3), *args)
    result = sp.target_response(c, ctc, x, centers, (3, 4, 3, 4), *args)
    assert result["full"] == 1.5 and result["first"] == -1 and result["ctc"] == 1
    assert result["ink_ratio"] == 1
    a, b = sorted([result["near"], result["far"]])
    assert a[2] <= b[0] and a[2] - a[0] == b[2] - b[0]


def test_mixed_documents_reject_two_horizontal_bands_and_unclear_layout(monkeypatch):
    from PIL import ImageDraw, ImageOps

    from ocr_mech.interventions.partition import one_text_band
    from ocr_mech.interventions.selective import selective_read

    base = dict(pred="一二三四五六七八", at_limit=False, n_tokens=8)
    single = Image.new("L", (450, 76), 255)
    assert not one_text_band(single)
    plot = ImageDraw.Draw(single)
    for k in range(15):
        plot.rectangle((5 + k * 30, 10, 21 + k * 30, 32), fill=20)
    assert one_text_band(single)
    multi = single.copy()
    ImageDraw.Draw(multi).rectangle((9, 48, 87, 68), fill=20)
    assert not one_text_band(multi) and not one_text_band(ImageOps.invert(multi))
    monkeypatch.setattr(sf, "fuse", lambda *args, **kwargs: ("一二三四五六", 6, dict(triggers=1)))

    def output(image, check):
        return selective_read(
            None,
            None,
            None,
            image,
            "text",
            base,
            128,
            line=None,
            table={},
            spans={},
            require_single_line=check,
        )

    assert output(single, True) == output(multi, False)
    kept = output(multi, True)
    assert kept[:2] == (base["pred"], base["n_tokens"])
    assert kept[2]["reason"] == "uncertain_line_count" and kept[2]["triggers"] == 0


def test_ovis_transfer_does_not_enable_paddle_structural_decoders():
    from ocr_mech.experiments.matrix import compatible

    assert compatible("ovis", {"engine": "selective", "spans": {"max_spans": 3}})
    assert not compatible("ovis", {"engine": "selective", "line": {}})
    assert not compatible("ovis", {"engine": "view_fusion"})
    assert not compatible("oxr", {"engine": "selective", "spans": {"max_spans": 3}})


def test_matched_first_is_label_free_and_matches_changed_lines_with_ties(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from compare_span_rules import matched_first

    rows = [{"sample_id": k} for k in "cba"]
    base = {k: {"pred": "山山。"} for k in "abc"}
    records = {
        k: dict(
            pred="山山。" if k != "c" else "木山。",
            line_read="木山？",
            regions=[(0, 1, 0, 1), (2, 3, 2, 3)],
            content=1,
            scores=[0, 1, 2, 3],
            edges=[
                [dict(first=1, ctc=2), dict(first=(3 if k != "c" else -3), ctc=0)],
                [dict(first=99, ctc=0)],
            ],
        )
        for k in "abc"
    }
    systems = dict(baseline=base, span_fusion=records)
    result = matched_first(rows, systems)
    assert [result[k]["pred"] for k in "abc"] == ["木山。", "山山。", "山山。"]
    records["c"]["pred"] = "山山。"
    assert matched_first(rows, systems) == base


def test_opposing_merges_use_only_vocabulary_and_shared_prefix():
    from ocr_mech.data.paired_glyphs import crossed_pairs

    class Tokenizer:
        def __init__(self, word):
            self.tokens = [*"甲乙丙丁戊己构购买", word]

        def get_vocab_size(self):
            return len(self.tokens)

        def encode(self, s, add_special_tokens):
            assert not add_special_tokens
            ids = []
            while s:
                p = self.tokens[-1] if s.startswith(self.tokens[-1]) else s[0]
                ids.append(self.tokens.index(p))
                s = s[len(p) :]
            return SimpleNamespace(ids=ids)

        def decode(self, ids):
            return "".join(self.tokens[i] for i in ids)

        def decode_batch(self, batch):
            return list(map(self.decode, batch))

    a, b = Tokenizer("构买"), Tokenizer("购买")
    assert list(crossed_pairs(a, b)) == [(4, 5, "甲乙丙买构买丁戊己", "甲乙丙买购买丁戊己")]
    assert not list(crossed_pairs(a, a))


def test_crossover_pixels_share_both_neighbors_and_never_touch_target():
    from ocr_mech.data.paired_glyphs import crossed_views
    from ocr_mech.data.render import local_font

    try:
        font = local_font(dict(language="zh", font_size=36))
    except FileNotFoundError:
        pytest.skip("A local CJK font is needed to render these controls")
    pair = (4, 5, "甲乙丙买构买丁戊己", "甲乙丙买购买丁戊己")
    views = crossed_views(pair, font)
    assert len(views) == 6
    for clean, left, right in (views[:3], views[3:]):
        x = 9 + 4 * 36
        box = x, 0, x + 36, clean.height
        assert len({im.crop(box).tobytes() for im in (clean, left, right)}) == 1
        for im, l in [(left, x - 36), (right, x + 36)]:
            region = l, 0, l + 36, clean.height
            assert im.crop(region).tobytes() != clean.crop(region).tobytes()
            im.paste(clean.crop(region), region)
            assert im.tobytes() == clean.tobytes()
    with pytest.raises(ValueError, match="comparison glyph"):
        crossed_views((4, 5, "甲乙丙木构买丁戊己", "甲乙丙木购买丁戊己"), font)


def test_ctc_prefix_beam_matches_all_paths_with_blanks_and_repeated_labels():
    import math
    from collections import defaultdict

    import torch

    from ocr_mech.experiments.ctc_beam import prefixes

    prob = torch.tensor(
        [[0.23, 0.7, 0.07], [0.46, 0.31, 0.23], [0.12, 0.37, 0.51], [0.32, 0.57, 0.11]],
        dtype=torch.float64,
    )
    exact = defaultdict(float)
    for path in itertools.product(range(3), repeat=4):
        seq = tuple(t for t, _ in itertools.groupby(path) if t)
        exact[seq] += math.prod(float(prob[i, t]) for i, t in enumerate(path))
    beam = prefixes(prob, 100)
    assert {k: sum(v) for k, v in beam.items()} == pytest.approx(dict(exact))
    assert (1, 1) in beam and (2, 2) in beam and () in beam
    assert len(prefixes(prob, 3)) == 3
    with pytest.raises(ValueError):
        prefixes(prob, 0)
