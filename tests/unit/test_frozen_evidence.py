from itertools import product
from math import exp, prod
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw

from ocr_mech.adapters.ctc import path_log_probs
from ocr_mech.experiments.line_probe import matched_window
from ocr_mech.interventions.anchored import aligned_tail, script_alternatives, table_alternatives
from ocr_mech.interventions.equation_tag import insert_tag, read_tag, tag_crop, tag_value
from ocr_mech.interventions.formula_image import choose_image, image_effects, render
from ocr_mech.interventions.guarded import content_edit
from ocr_mech.interventions.line_evidence import (
    align_frames,
    anchor_scores,
    checked_score,
    ctc_edits,
    disagreements,
    perturb,
    select,
)
from ocr_mech.interventions.line_matching import lookup, matches
from ocr_mech.interventions.partition import agreed_edits, eligible
from ocr_mech.interventions.rulings import grid_read
from ocr_mech.interventions.selective import selective_read
from ocr_mech.interventions.table_caption import boundary_views, caption_candidate, detach_caption
from ocr_mech.interventions.view_replay import well_formed_table


def test_path_probability_is_exact_unrenormalized_and_repeated_labels_need_blanks():
    prob = torch.tensor([[0.1, 0.5, 0.25, 0.15], [0.5, 0.1, 0.3, 0.1], [0.4, 0.4, 0.1, 0.1]])
    alphabet = {"a": 1, "b": 2}
    strings = ["a", "b", "ab", "aa", "ba", "a", "?", "aaa", ""]
    scores = path_log_probs(prob, alphabet, strings)
    for s in ("a", "b", "ab", "aa", "ba"):
        total = 0.0
        for path in product(range(4), repeat=3):
            collapsed = "".join(
                " abx"[v] for i, v in enumerate(path) if v and (i == 0 or v != path[i - 1])
            )
            if collapsed == s:
                total += prod(float(prob[i, v]) for i, v in enumerate(path))
        assert exp(scores[s]) == pytest.approx(total, rel=1e-5)
    assert scores["?"] is scores["aaa"] is scores[""] is None
    assert path_log_probs(torch.tensor([[1.0, 0.0, 0.0]]), alphabet, ["a"])["a"] is None


def test_ctc_substitutions_preserve_context_and_do_not_split_a_swap():
    assert list(disagreements("天明去", "明天去")) == [(0, 0, 2)]
    assert list(disagreements("吃吃饭。", "吃饭，")) == []
    assert list(disagreements("买苹菓", "去买苹果")) == [(2, 3, 1)]
    assert agreed_edits("天明去", ["明天去", "明天去"]) == [dict(pos=0, end=2, pred="明天去")]
    prob = torch.tensor([[0.05, 0.05, 0.9], [0.05, 0.9, 0.05]])
    e = ctc_edits("ab", "ba", prob, {"a": 1, "b": 2})
    assert len(e) == 1 and e[0]["pred"] == "ba" and min(e[0]["ctc"]) > 5
    assert not ctc_edits("ax", "ba", prob, {"a": 1, "b": 2})


def test_joint_gates_locality_clipping_and_fallback():
    weaker = dict(pos=3, lm=-1.0, ctc=[2.0, 1.5])
    stronger = dict(pos=3, lm=-1.0, ctc=[3.0, 3.0])
    excessive = dict(pos=3, lm=-6.0, ctc=[16.0, 18.0])
    assert select([weaker, excessive], 5, 0.5) is None
    assert select([weaker, stronger], 5, 0.5) is stronger
    assert select([excessive], 5, 0.5, "unbounded") is excessive
    assert checked_score(stronger, dict(pos=3, gaps=[0, 3]), 5) == 2.0
    assert checked_score(stronger, dict(pos=3, gaps=[0, 0.25]), 5) < 0
    assert checked_score(stronger, dict(pos=3, gaps=[2, 15]), 5) == 0.0
    assert checked_score(stronger, None, 5) < 0
    with pytest.raises(ValueError):
        select([weaker], 5, 0.5, "unknown")


def test_frame_projection_and_displaced_area():
    prob = torch.eye(3)[[0, 1, 1, 0, 1, 2, 0, 0]]
    assert align_frames(prob, 0.75) == pytest.approx([2 / 6, 4.5 / 6, 5.5 / 6])
    im = Image.new("RGB", (500, 40), "white")
    assert eligible(im, "这个问题不容易解决")
    assert not eligible(im, "含有 空格的 OCR 文本")
    views, near, far = perturb(im, 0.39, 66)
    assert views[0] is im and near[2] - near[0] == far[2] - far[0]
    assert near[2] <= far[0] and all(v.size == im.size for v in views)


def test_boundary_eos_insertion_deletion_and_ambiguous_band():
    assert aligned_tail([1, 2], [1, 2], 0, 6) is None
    assert aligned_tail([1, 2], [1, 2, 5], 0, 6) == (2, 2, 3, 3, [5, 0])
    assert aligned_tail([1, 2, 3], [1, 3], 0, 6) == (1, 2, 1, 4, [3, 0])
    assert aligned_tail([1, 2, 3, 4], [1, 5, 6, 3, 4], 0, 1) == (1, 2, 3, 3, [5, 6, 3])
    cell = "<fcel>甲乙旧丙丁<ecel><nl>"
    assert list(matches(cell, lookup(cell, "table", 2), "甲乙新丙丁", 2)) == [
        (8, cell.replace("旧", "新"), "甲乙旧丙丁")
    ]
    assert not lookup(cell + cell, "table", 2)
    assert list(script_alternatives("a_{i1}+a_{i2}")) == [("script", "a_{i1}+a_{i_{2}}")]
    assert list(script_alternatives("a_{i1}+a_{i_{2}}")) == [("script", "a_{i1}+a_{i2}")]
    assert not list(script_alternatives("a_{i2}"))
    tab = "<fcel>A<ecel><nl><fcel>B<ecel><nl>"
    assert list(table_alternatives(tab)) == [("repeat", tab.replace("B<ecel>", "B<lcel>"))]


@torch.inference_mode()
def test_anchored_batch_equals_separate_full_forward():
    paddle = pytest.importorskip("transformers.models.paddleocr_vl.modeling_paddleocr_vl")
    from ocr_mech.adapters.context_paddle import ContextPaddle

    torch.manual_seed(27)
    cfg = paddle.PaddleOCRTextConfig(
        hidden_size=32,
        intermediate_size=48,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=32,
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [1, 1, 2]},
        attn_implementation="sdpa",
    )
    ctx = ContextPaddle.__new__(ContextPaddle)
    ctx.lm = paddle.PaddleOCRTextModel(cfg).eval()
    ctx.head = torch.nn.Linear(32, 32).eval()
    ctx.tok = SimpleNamespace(eos_token_id=0, decode=lambda ids, **kw: "".join(map(str, ids)))
    ctx.encode = lambda s: [int(a) for a in s]
    emb = torch.randn(1, 6, 32)
    pos = torch.arange(6).expand(3, 1, -1)
    visual = (emb, pos)
    out = anchor_scores(
        ctx,
        visual,
        "123456",
        [dict(pred=s) for s in ["12456", "1278456", "923456", "123457"]],
        30,
        2,
    )
    assert len(out) == 4
    for e in out:
        base, other = list(range(1, 7)), ctx.encode(e["pred"])
        i, _, _, end, tail = aligned_tail(base, other, 0, 2)
        a, _ = ctx.forced(visual, (base + [0])[:end], i)
        b, _ = ctx.forced(visual, other[:i] + tail, i)
        assert e["lm"] == pytest.approx((b - a).item(), abs=1e-5)


def test_grid_read_preserves_content_and_vetoes_partial_or_crossed_edges():
    def drawing(low):
        im = Image.new("L", (182, 102), 255)
        d = ImageDraw.Draw(im)
        d.rectangle((5, 5, 175, 95), outline=0, width=2)
        d.line((5, 50, 175, 50), fill=0, width=2)
        d.line((90, low, 90, 95), fill=0, width=2)
        return im

    base = "<fcel>title<ecel><nl><fcel>a<fcel>b<nl>"
    alt = base.replace("<ecel>", "<lcel>")
    assert grid_read(drawing(50), base) == (alt, "supported")
    assert grid_read(drawing(5), alt) == (base, "supported")
    assert grid_read(drawing(25), base)[0] == base
    two = base.replace("<ecel>", "<fcel>text")
    assert grid_read(drawing(50), two)[0] == two
    assert grid_read(Image.new("L", (100, 100), 255), base)[0] == base
    assert not content_edit(base, alt, "table")
    assert content_edit(base, base.replace("title", "tifle"), "table")
    assert not content_edit("23", "123", "text")
    assert not content_edit("A,B", "A，B", "text")
    assert not content_edit(r"\cos", r"\cot", "text")
    assert well_formed_table(alt)


def test_only_insert_detached_numbers_and_preserve_formula():
    assert tag_value(r"\[(2.4)\]") == "2.4"
    assert tag_value(r"（S. 38）") == "S.38"
    assert tag_value("(a+b)") is None
    assert tag_value("1.23") is None
    assert insert_tag(r"\[a+b\]", "12") == r"\[a+b\tag{12}\]"
    assert insert_tag(r"\[a+b(12)\]", "12") is None
    assert insert_tag(r"\[a+b\tag{12}\]", "13") is None
    assert insert_tag(r"\[a\]", r"\input") is None
    image = Image.new("RGB", (300, 45), "white")
    d = ImageDraw.Draw(image)
    d.rectangle((0, 5, 180, 38), fill="black")
    d.rectangle((240, 12, 282, 32), fill="black")
    assert tag_crop(image) == (240, 12, 283, 33)
    mock = SimpleNamespace(
        prepare=lambda images, t: images,
        greedy=lambda *a, **kw: [
            dict(pred="(1)", truncated=False),
            dict(pred="(2)", truncated=False),
        ],
    )
    assert read_tag(mock, image, r"\[a\]")[0] is None


def test_template_registration_fails_closed():
    assert render(r"\[\begin{array}a\end{array}\]", "cm") is None
    assert render(r"\input{foo}", "cm") is None
    assert render("x" * 321, "cm") is None
    assert not image_effects(Image.new("RGB", (12, 12), "white"), "a", [dict(pred="b")])
    e = dict(effects=[-1, 2, -1, 0], image=[[0.6, 0.75, 0.7], [0.5, 0.75, 0.6]])
    assert choose_image([e]) == e
    assert not choose_image([dict(e, image=[e["image"][0], [0.5, 0.7, -0.3]])])
    for mode in ("columns", "mass"):
        img = Image.fromarray((255 - render("x+y", "cm")).astype("uint8"))
        out = image_effects(img, "x-y", [dict(pred="x+y")], registration=mode)
        assert len(out) == 1 and out[0]["image"][0][1] > 0.9


def test_displaced_window_matches_mass_outside_target():
    image = Image.new("L", (100, 20), 255)
    assert matched_window(image, (4, 0, 20, 20)) is None
    d = ImageDraw.Draw(image)
    for x in (6, 59):
        d.rectangle((x, 4, x + 10, 15), fill=0)
    view, box, ratio = matched_window(image, (4, 0, 20, 20))
    assert ratio == 1.0 and box[0] >= 29 and box[2] - box[0] == 16
    assert view.crop((4, 0, 20, 20)).tobytes() == image.crop((4, 0, 20, 20)).tobytes()
    assert view.tobytes() != image.tobytes()


def test_outside_title_is_lossless_and_requires_disjoint_region_support():
    image = Image.new("RGB", (230, 132), "white")
    draw = ImageDraw.Draw(image)
    draw.line((0, 25, 229, 28), fill="black", width=3)
    title = "<fcel>Table 12<lcel><nl>"
    body = "<fcel>name<fcel>price<nl><fcel>tea<fcel>2<nl><fcel>milk<fcel>1<nl>"
    full = title + body
    assert caption_candidate(body) is None
    assert caption_candidate(full) == ("Table 12", body)
    assert caption_candidate(full.replace("<lcel>", "<ecel>")) is None
    assert caption_candidate(full.replace("<fcel>name", "<ucel>")) is None
    views = boundary_views(image, 4)
    assert views and 23 <= views[2]["center"] <= 30
    for pair in (["name price", "Table 12"], ["Table 12", "Table 12"], ["", ""]):
        responses = iter(pair)
        pred, details = detach_caption(image, full, lambda _, texts=responses: next(texts))
        assert pred == full and "caption" not in details
    outputs = iter(["TABLE-12", "name price"])
    pred, details = detach_caption(image, full, lambda _: next(outputs))
    assert pred == body and details["caption"] == "Table 12"
    assert details["outside_row"] + pred == full
    draw.line((0, 4, 229, 4), fill="gray", width=3)
    assert boundary_views(image, 4) is None
    assert detach_caption(image, full, None)[0] == full


def test_selective_abstains_on_unsupported_and_unencodable_changes(monkeypatch):
    image = Image.new("L", (120, 20), 255)
    cached = dict(pred=r"\[x\]", n_tokens=5, at_limit=False)
    ctx = SimpleNamespace(encode=list, tok=SimpleNamespace(decode=lambda ids, **kw: "".join(ids)))

    def run(task, limit=20, **changes):
        return selective_read(
            None, ctx, None, image, task, dict(cached, **changes), limit, line={}, table={}
        )

    for task in ("document", "formula", "text", "table"):
        assert run(task)[:2] == (cached["pred"], 5)
    monkeypatch.setattr(
        "ocr_mech.interventions.selective.read_tag", lambda *a: (r"\[x\tag{8}\]", {})
    )
    assert run("formula", at_limit=True)[:2] == (cached["pred"], 5)
    assert run("formula", limit=6)[:2] == (cached["pred"], 5)
    pred, n, info = run("formula")
    assert pred == r"\[x\tag{8}\]" and n == len(pred) and info["route"] == "tag"
    ctx.tok.decode = lambda ids, **kw: "lossy"
    assert run("formula")[:2] == (cached["pred"], 5)


def test_paddle_regions_never_queries_a_previously_loaded_ctc_on_eligible_text():
    image = Image.new("RGB", (360, 32), "white")
    cached = dict(pred="这个问题不容易解决", n_tokens=5, at_limit=False)
    assert eligible(image, cached["pred"])
    result = selective_read(
        None, None, object(), image, "text", cached, 512, line=None, table={"reader": "paddle"}
    )
    assert result == (cached["pred"], 5, dict(triggers=0, route="unchanged"))


def test_spectral_interference_and_equal_strength_displaced_filter():
    import numpy as np
    from PIL import Image

    from ocr_mech.interventions.spectrum import carriers, clean

    plain = Image.new("RGB", (250, 125), "white")
    assert carriers(plain) == []
    assert clean(plain, []) is plain
    y, x = np.indices((125, 250))
    pattern = 175 + 29 * np.cos(2 * np.pi * (0.24 * y + 0.264 * x))
    screen = Image.fromarray(pattern.round().astype(np.uint8)).convert("RGB")
    peaks = carriers(screen)
    assert peaks and abs(peaks[0][0] - 0.24) <= 0.04 and abs(peaks[0][1] - 0.264) <= 0.04
    actual = np.array(clean(screen, peaks))
    control = np.array(clean(screen, peaks, "decoy"))
    assert abs(actual.mean() - control.mean()) < 0.2
    assert actual.std() < 0.6 * control.std()
    assert control.std() > 0.9 * np.array(screen).std()


def test_matched_spectrum_decision_and_separated_edit_spans():
    from ocr_mech.interventions.spectrum import decide

    base = "123456789"

    def edit(i, ch, effects):
        return dict(i=i, idx=i, ch=ch, effects=effects, first=[-1, 2, 2, -1])

    items = [
        edit(0, "a", [-1, 2, 4, -1]),
        edit(6, "b", [-1, 1, 3, -1]),
        edit(7, "c", [-1, 2, 1, -1]),
        edit(8, "d", [-1, 5, 5, 2]),
    ]
    assert decide(base, items)[0] == "a234567c9"
    assert decide(base, items, budget=1)[0] == "a23456789"
    assert decide(base, items, mode="both")[0] == "a2345678d"
    assert decide(base, [edit(4, "x", [1, 3, 4, -1])])[0] == base
    assert decide(base, [edit(4, "x", [-1, 0.5, 4, -1])])[0] == base


def test_split_paths_keep_unchanged_tokens_and_eos_even_when_the_start_moves():
    from ocr_mech.interventions.anchored import split_paths

    words = {0: "", 1: "他", 2: "说", 3: "今年", 4: "今", 5: "年", 6: "开", 7: "始", 8: "天"}
    reverse = {value: k for k, value in words.items()}
    context = SimpleNamespace(
        tok=SimpleNamespace(decode=lambda ids, **_: "".join(words[x] for x in ids)),
        encode=lambda s: [reverse[s]],
    )
    raw = [1, 2, 3, 6, 7]
    alt = [1, 2, 4, 8, 6, 7]
    paths = [raw + [0], alt + [0]]
    changed, off, lens = split_paths(context, raw, alt, 2, 3, 4, paths)
    assert changed == [[1, 2, 4, 5, 6, 7, 0], [1, 2, 4, 8, 6, 7, 0]]
    assert off == 3 and lens == [2, 2]
    assert paths[0] == raw + [0]
    context.encode = lambda s: [8]
    assert split_paths(context, raw, alt, 2, 3, 4, paths) is None


def test_verified_bonus_cannot_exceed_local_evidence_or_survive_a_failed_control():
    from ocr_mech.interventions.line_evidence import unit_check, unit_score

    e = dict(lm=-2, ctc=[4, 2], pos=1)
    p = dict(visual=1.5, review=True, first=10, whole=20)
    assert unit_score(e, p) == unit_score(e, p, "length") == 1
    assert unit_score(e, p, "no_split") == -0.5
    assert unit_score(e, dict(p, whole=-0.1)) == -0.5
    assert unit_score(e, dict(p, first=0.3)) == pytest.approx(-0.2)
    assert unit_score(e, dict(p, visual=None)) == -float("inf")
    assert unit_score(e, dict(p, visual=-1)) == -float("inf")
    assert not unit_check(None, None, "abc", e, None, 6, 0.5)["review"]
    assert not unit_check(None, None, "abc", e, {"pos": 1, "gaps": [3, 4]}, 6, 0.5)["review"]
    # No resegmentation call when even the lower bound clears the threshold.
    assert not unit_check(None, None, "abc", dict(e, lm=0), {"pos": 1, "gaps": [2, 4]}, 6, 0.5)[
        "review"
    ]


def test_controlled_pair_changes_only_the_documented_slot():
    from PIL import ImageFont

    from ocr_mech.data.paired_glyphs import glyph_views

    views, box = glyph_views((1, 2, "abc", "adc"), ImageFont.truetype("DejaVuSans.ttf", 36))
    assert len(views) == 5 and len({v.size for v in views}) == 1
    for im in views:
        im.paste("white", box)
        assert im.tobytes() == views[-1].tobytes()
    with pytest.raises(ValueError):
        glyph_views((1, 2, "abc", "dbc"), ImageFont.truetype("DejaVuSans.ttf", 36))


def test_matched_steps_do_not_change_characters_or_touch_the_immediate_anchor():
    from ocr_mech.experiments.merge_probe import expanded_suffix, matched_paths

    vocab = ["", "购买", "构", "买", "购", "了", "牛奶", "牛", "奶"]

    def encode(s):
        return {"购买了牛奶": [1, 5, 6], "构买了牛奶": [2, 3, 5, 6]}.get(s) or [
            vocab.index(ch) for ch in s
        ]

    ctx = SimpleNamespace(
        encode=encode,
        tok=SimpleNamespace(eos_token_id=0, decode=lambda ids, **_: "".join(vocab[x] for x in ids)),
    )
    info, paths = matched_paths(ctx, (0, 1, "构买了牛奶", "购买了牛奶"))
    assert info["atomic"] and info["added"] == (1, 0)
    assert paths["remote"][0] == [[1, 5, 7, 8, 0], [2, 3, 5, 6, 0]]
    assert paths["local"][0] == [[4, 3, 5, 6, 0], [2, 3, 5, 6, 0]]
    assert paths["symmetric"][0] == [[1, 5, 7, 8, 0], [2, 3, 5, 7, 8, 0]]
    assert expanded_suffix(ctx, [6, 5], (1, 0)) is None
    assert expanded_suffix(ctx, [5, 6, 6], (1, 2))[0] == [[5, 7, 8, 6], [5, 7, 8, 7, 8]]
    assert expanded_suffix(ctx, [5, 6, 6], (2, 1))[0] == [[5, 7, 8, 7, 8], [5, 7, 8, 6]]


def test_merged_first_character_sums_native_mass_without_renormalizing():
    from ocr_mech.interventions.right_context import HanStarts, native_sites

    class Vocabulary:
        terms = ["", "购", "买", "购买", "构", "构造", "我", "我购买", "A"]

        def __len__(self):
            return len(self.terms)

        def decode(self, ids, **kwargs):
            return "".join(self.terms[i] for i in ids)

        def decode_batch(self, seqs, **kwargs):
            return [self.decode(ids) for ids in seqs]

    tokenizer = Vocabulary()
    vocab = HanStarts(tokenizer, "cpu")
    probs = torch.tensor([[0.1, 0.1, 0.05, 0.2, 0.05, 0.05, 0.1, 0.05, 0.3]])
    mass = vocab.mass(probs.log())[0]
    assert mass[vocab.index["购"]].item() == pytest.approx(0.3)
    assert mass[vocab.index["构"]].item() == pytest.approx(0.1)
    assert mass.sum().item() == pytest.approx(0.6)
    # Reencoding the full string as "我购买" would lose the genuine second query.
    assert native_sites(tokenizer, vocab, [6, 3], "我购买") == [(1, 1)]
    assert native_sites(tokenizer, vocab, [7], "我购买") == []
    assert native_sites(tokenizer, vocab, [6, 3], "我构买") == []


def test_right_views_do_not_blur_the_character_under_review():
    import numpy as np
    from PIL import Image

    from ocr_mech.interventions.right_context import boundaries, region_views

    image = Image.fromarray(
        np.random.default_rng(2).integers(0, 255, size=(35, 280, 3), dtype="uint8")
    )
    xs = boundaries(image, "这是图片上的文字")
    assert len(xs) == 9 and xs[0] == 0 and xs[-1] == image.width and xs == sorted(set(xs))
    right, end, current, left = region_views(image, [0, 40, 80, 120, 160, 200, 240, 280], 3)

    def region(a, l, r):
        return a.crop((l, 0, r, 35)).tobytes()

    for x in (right, end, left):
        assert region(x, 120, 160) == region(image, 120, 160)
    assert region(current, 120, 160) != region(image, 120, 160)
    assert region(left, 80, 120) != region(image, 80, 120)
    assert region(right, 160, 200) != region(image, 160, 200)
    assert region(right, 200, 280) == region(image, 200, 280)
    assert set(region(end, 160, 280)) == {255}
    assert region_views(image, [0, 40, 80, 120], 0) is None


def test_future_blur_consensus_requires_both_displaced_and_current_controls():
    from ocr_mech.interventions.right_context import choose

    valid = dict(prob=[0.6, 0.8, 0.1, 0.21], old_prob=[0.1, 0.2, 0.2, 0.22])
    stronger = dict(valid, prob=[0.7, 0.9, 0.1, 0.21])
    assert choose([stronger, valid]) is stronger
    assert choose([dict(valid, prob=[0.5, 0.8, 0.1, 0.21])]) is None
    for item in [dict(valid, prob=[0.6, 0.8, 0.2, 0.21]), dict(valid, prob=[0.6, 0.8, 0.1, 0.22])]:
        assert choose([item]) is None
        assert choose([item], "no_control") is item


def test_right_neighbor_classification_and_unique_physical_triple():
    from ocr_mech.data.paired_glyphs import merge_kind
    from ocr_mech.experiments.merge_probe import triple_boxes

    class ToyToken:
        def __call__(self, text, **kwargs):
            groups = ["我", "购买", "了"] if text == "我购买了" else list(text)
            offsets = []
            start = 0
            for t in groups:
                offsets.append((start, start + len(t)))
                start += len(t)
            return dict(input_ids=groups, offset_mapping=offsets)

        def decode(self, tokens, **kwargs):
            return "".join(tokens)

    ctx = SimpleNamespace(tok=ToyToken())
    pair = (1, 2, "我构买了", "我购买了")
    assert merge_kind(ctx, pair) == "right"
    assert merge_kind(ctx, (1, 2, pair[-1], pair[-2])) == "reverse_right"
    assert merge_kind(ctx, (1, 2, pair[-2], "我沟买了")) == "single"
    c = [0.125, 0.375, 0.625, 0.875]
    boxes = triple_boxes(pair, "我构买了", c, (400, 80))
    assert boxes == [(5, 0, 95, 80), (105, 0, 195, 80), (205, 0, 295, 80)]
    assert triple_boxes(pair, "我构卖了", c, (400, 80)) is None
    assert triple_boxes(pair, "我购买了", c[:-1], (400, 80)) is None


def test_stopping_points_do_not_rescore_the_shared_suffix_or_invent_an_anchor():
    from ocr_mech.interventions.line_evidence import horizon_scores

    a = torch.tensor([-2.0, -4.0, -0.25])
    b = torch.tensor([-3.0, -1.0, -0.5, -0.25])
    gap = horizon_scores(b, 2) - horizon_scores(a, 1)
    assert gap.tolist() == [-1.0, -2.0, 1.5, 1.5]
    assert horizon_scores(a, 3).tolist() == [-2, -6.25, -6.25, -6.25]
    for n in (0, 4):
        with pytest.raises(ValueError):
            horizon_scores(a, n)
