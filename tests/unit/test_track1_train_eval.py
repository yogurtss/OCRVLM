"""Unit tests for self-contained Track 1 training and evaluation pipeline."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "track1_train_eval.py"


def _load_track1_module():
    spec = importlib.util.spec_from_file_location("track1_train_eval", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["track1_train_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_word_bank_and_zh_pairs_have_distinct_counterfactuals():
    m = _load_track1_module()
    for o, x in m.EN_WORD_BANK:
        assert o.lower() != x.lower(), f"Identical EN pair: {(o, x)}"
    for s_o, s_x, w_o, w_x in m.ZH_PAIRS:
        assert s_o != s_x, f"Identical ZH sentence pair: {s_o}"
        assert w_o != w_x, f"Identical ZH target words: {(w_o, w_x)}"
        assert w_o in s_o and w_x in s_x
    for o, x in m.ZH_4CHAR_PAIRS:
        assert o != x and len(o) == 4 and len(x) == 4, f"Invalid ZH 4-char pair: {(o, x)}"


def test_zero_word_leakage_in_training_builder(tmp_path):
    m = _load_track1_module()
    forbidden = {o.lower() for o, _ in m.EN_WORD_BANK[:20]}
    en_fonts, _ = m.discover_fonts()
    recs = m.build_training_dataset(
        bench_root=tmp_path,
        forbidden=forbidden,
        en_fonts=en_fonts,
        zh_font=None,
        difficulty="hard",
        n_en_pairs=50,
        n_real_anchor=0,
        seed=42,
    )
    assert len(recs) == 50 * 4
    for r in recs:
        for fw in r["focus_words"]:
            assert fw.lower() not in forbidden


def test_token_weight_mask_targets_focus_words_only():
    m = _load_track1_module()

    class DummyTok:
        vocab = ["The ", "algor", "ithn", " ran ", "fast."]

        def decode(self, ids, skip_special_tokens=True):
            return self.vocab[ids[0]]

    weights = m.token_weight_mask(DummyTok(), [0, 1, 2, 3, 4], ["algorithn"], focus_weight=8.0)
    assert weights == [1.0, 8.0, 8.0, 1.0, 1.0]


def test_resolve_arm_layers_across_architectures():
    m = _load_track1_module()

    def make_stub(arch: str, layer_ids: list[int], mlp_ids: list[int] | None = None):
        stub = object.__new__(m.VLMRunner)
        stub.arch = arch
        stub.discover_attn_layers = lambda: (layer_ids, {i: [f"layers.{i}.self_attn.q_proj"] for i in layer_ids})
        m_ids = mlp_ids if mlp_ids is not None else layer_ids
        stub.discover_mlp_layers = lambda: (m_ids, {i: [f"layers.{i}.mlp.down_proj"] for i in m_ids})
        return stub

    # PaddleOCR-VL-1.8 (18 layers)
    p = make_stub("paddle", list(range(18)))
    assert p.resolve_arm_layers("hard_targeted") == [12, 13, 14, 15, 16]
    assert p.resolve_arm_layers("crvc_targeted") == [12, 13, 14, 15, 16]
    assert p.resolve_arm_layers("crvc_midlate") == [8, 9, 10, 11, 12, 13, 14, 15, 16]
    assert p.resolve_arm_layers("crvc_circuit") == [12, 13, 14, 15, 16, 17]
    assert p.resolve_arm_mlp_layers("crvc_circuit") == [13, 15, 17]
    assert p.resolve_arm_layers("crvc_circuit_mid") == [8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    assert p.resolve_arm_mlp_layers("crvc_circuit_mid") == [13, 15, 17]
    assert p.resolve_arm_layers("crvc_lens") == [12, 13, 14, 15, 16, 17]
    assert p.resolve_arm_layers("crvc_lens_mid") == [8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    assert p.resolve_arm_mlp_layers("crvc_lens_mid") == [13, 15, 17]
    assert p.resolve_lens_layer_idx() == 13
    assert p.resolve_arm_mlp_layers("crvc_targeted") == []
    assert p.resolve_arm_layers("crvc_no_margin") == [12, 13, 14, 15, 16]
    assert p.resolve_arm_layers("crvc_full") is None
    assert p.resolve_arm_layers("hard_early") == [0, 1, 2, 3, 4]
    assert p.resolve_arm_layers("hard_full") is None
    assert p.resolve_arm_layers("hard_no_kl") is None
    assert len(p.resolve_arm_layers("hard_random")) == 5

    # OvisOCR3 (6 full-attention layers, 24 total MLP layers)
    o = make_stub("ovis", [3, 7, 11, 15, 19, 23], list(range(24)))
    assert o.resolve_arm_layers("hard_targeted") == [15, 19, 23]
    assert o.resolve_arm_layers("crvc_midlate") == [11, 15, 19, 23]
    assert o.resolve_arm_layers("crvc_circuit") == [15, 19, 23]
    assert o.resolve_arm_mlp_layers("crvc_circuit") == [19, 21, 23]
    assert o.resolve_arm_layers("hard_early") == [3, 7, 11]

    # OXR-1.0 (28 layers)
    x = make_stub("oxr", list(range(28)))
    assert x.resolve_arm_layers("hard_targeted") == [19, 20, 21, 22, 23, 24, 25, 26]
    assert x.resolve_arm_layers("crvc_midlate") == list(range(13, 27))
    assert x.resolve_arm_layers("crvc_circuit") == list(range(19, 28))
    assert x.resolve_arm_mlp_layers("crvc_circuit") == [23, 25, 27]
    assert x.resolve_arm_layers("hard_early") == [0, 1, 2, 3, 4, 5, 6, 7]


def test_metrics_helpers():
    m = _load_track1_module()
    assert m.exact_cer("abc", "abc") == 0.0
    assert m.exact_cer("abc", "axc") == 1.0 / 3.0
    assert m.norm_formula_eval(r"$$ \left( a + b \right) $$") == "(a+b)"


def test_rule_equivalence_mask_filters_formatting_tokens():
    m = _load_track1_module()

    class DummyTok:
        vocab = [
            "Hello ",      # 0: prose -> 1.0
            "$x_",         # 1: inside inline math -> 0.0
            "1$",          # 2: inside inline math -> 0.0
            " ",           # 3: whitespace -> 0.0
            "<td>",        # 4: HTML tag -> 0.0
            "Cell",        # 5: table cell text -> 1.0
            "</td>",       # 6: HTML tag -> 0.0
            "\\begin{bmatrix}",  # 7: LaTeX env -> 0.0
            "1",                 # 8: inside LaTeX env -> 0.0
            "\\end{bmatrix}",    # 9: LaTeX env -> 0.0
        ]

        def decode(self, ids, skip_special_tokens=True):
            return self.vocab[ids[0]]

    tok = DummyTok()
    # Formula task: entire sequence is KL-anchored (0.0)
    assert m.rule_equivalence_mask(tok, [0, 1, 2], task="formula") == [0.0, 0.0, 0.0]
    # Mixed document task: prose & table cell text get 1.0; math spans, LaTeX envs, HTML tags & whitespace get 0.0
    assert m.rule_equivalence_mask(tok, list(range(10)), task="document") == [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0
    ]


def test_compute_crvc_loss_rewards_gt_and_suppresses_hijack_rival():
    import torch
    import torch.nn.functional as F

    m = _load_track1_module()
    # Two tokens, vocab size 4:
    # Token 0: frozen ref is confidently WRONG (prefers rival=1 over gt=0) -> high conflict
    # Token 1: frozen ref is confidently RIGHT (prefers gt=2) -> low conflict
    ref_logits = torch.tensor([[[0.0, 5.0, -2.0, -2.0], [-2.0, -2.0, 6.0, -2.0]]])
    ref_lp = F.log_softmax(ref_logits, dim=-1)
    ref_p = ref_lp.exp()
    tgt = torch.tensor([[0, 2]])
    eq_mask = torch.tensor([1.0, 1.0])

    stu_logits = ref_logits.clone().detach().requires_grad_(True)
    stu_lp = F.log_softmax(stu_logits, dim=-1)
    loss, info = m.compute_crvc_loss(stu_lp, ref_lp, ref_p, tgt, eq_mask, is_cf=True)
    loss.backward()

    assert torch.isfinite(loss)
    assert info["conflict_frac"] == 0.5
    # On conflict token 0, gradient must push GT logit (0) UP (negative grad) and rival logit (1) DOWN (positive grad)
    assert stu_logits.grad[0, 0, 0].item() < 0.0
    assert stu_logits.grad[0, 0, 1].item() > 0.0
    # Equivalence gate = 0 on token 0 suppresses conflict_frac to 0 and zeros out CE gradient on token 0
    stu_logits2 = ref_logits.clone().detach().requires_grad_(True)
    loss_eq, info_eq = m.compute_crvc_loss(
        F.log_softmax(stu_logits2, dim=-1), ref_lp, ref_p, tgt, torch.tensor([0.0, 1.0]), is_cf=False
    )
    loss_eq.backward()
    assert info_eq["conflict_frac"] == 0.0
    assert stu_logits2.grad[0, 0].abs().max().item() < 1e-6

    # Pure KL-only anchor mode yields zero loss & zero gradient when stu == ref
    stu_logits3 = ref_logits.clone().detach().requires_grad_(True)
    loss_kl, info_kl = m.compute_crvc_loss(
        F.log_softmax(stu_logits3, dim=-1), ref_lp, ref_p, tgt, eq_mask, is_cf=False, kl_only=True
    )
    loss_kl.backward()
    assert info_kl["ce"] == 0.0 and info_kl["margin"] == 0.0
    assert loss_kl.item() < 1e-6 and stu_logits3.grad.abs().max().item() < 1e-6

    # Mid-layer Logit-Lens conflict loss pushes mid_hidden away from rival (1) and toward gt (0) ONLY on active conflict token 0
    mid_h = torch.tensor([[[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]]], requires_grad=True)
    norm_w = torch.ones(4)
    unembed_w = torch.eye(4)
    stu_logits4 = ref_logits.clone().detach().requires_grad_(True)
    loss_ll, info_ll = m.compute_crvc_loss(
        F.log_softmax(stu_logits4, dim=-1),
        ref_lp,
        ref_p,
        tgt,
        eq_mask,
        is_cf=True,
        mid_hidden=mid_h,
        norm_weight=norm_w,
        unembed_weight=unembed_w,
        lens_weight=0.5,
        lens_margin=1.5,
    )
    loss_ll.backward()
    assert info_ll["lens"] > 0.0 and info_ll["lens_m"] > 0.0
    # On conflict token 0, grad pushes dim 0 (gt) UP (negative grad) and dim 1 (rival) DOWN (positive grad)
    assert mid_h.grad[0, 0, 0].item() < 0.0 and mid_h.grad[0, 0, 1].item() > 0.0
    # On non-conflict token 1, mid_h receives strictly ZERO gradient (normal token preserved!)
    assert mid_h.grad[0, 1].abs().max().item() == 0.0


def test_e2e_layout_matching_and_markdown_assembly():
    e2e_path = Path(__file__).resolve().parents[2] / "scripts" / "eval_e2e_benchmarks.py"
    spec = importlib.util.spec_from_file_location("eval_e2e_benchmarks", e2e_path)
    e2e = importlib.util.module_from_spec(spec)
    sys.modules["eval_e2e_benchmarks"] = e2e
    spec.loader.exec_module(e2e)

    root = Path("/mnt/g/models")
    assert e2e.resolve_layout_spec("auto", "/mnt/g/models/paddleocr-vl-16", "paddle", root)[0] == "PP-DocLayoutV3"
    assert e2e.resolve_layout_spec("auto", "/mnt/g/models/paddleocr-vl-18", "paddle", root)[0] == "PP-DocLayoutV4"
    assert e2e.resolve_layout_spec("auto", "/mnt/g/models/OvisOCR3", "ovis", root) == (None, None)

    boxes = [
        {"label": "header", "coordinate": [0, 0, 100, 20], "order": None},
        {"label": "text", "coordinate": [0, 100, 100, 150], "order": 2},
        {"label": "doc_title", "coordinate": [0, 30, 100, 60], "order": 1},
    ]
    ordered = e2e.sort_layout_boxes(boxes, keep_ignored=False)
    assert [b["label"] for b in ordered] == ["doc_title", "text"]

    md = e2e.assemble_page_markdown([
        ("doc_title", "Introduction"),
        ("display_formula", r"\[E = mc^2\]"),
        ("table", "<fcel>A<fcel>B<nl><fcel>1<fcel>2<nl>"),
    ])
    assert md.startswith("# Introduction\n\n$$\nE = mc^2\n$$")
    assert "<table>" in md and "<td>A</td>" in md

    ov = e2e.compute_full_dataset_summary({
        "omnidoc_e2e": {"text_edit_pct": 2.0, "formula_edit_pct": 6.0, "table_teds_pct": 98.0},
        "real5_e2e": {"text_edit_pct": 4.0, "formula_edit_pct": 8.0, "table_teds_pct": 96.0},
        "doc_all_e2e": {"overall_no_cdm_pct": 95.333},
        "chaos_e2e": {"target_recall_pct": 40.0, "prior_rewrites": 50},
        "viscgec_official": {"overall_corpus_cer_pct": 1.0, "faithful_recall_pct": 90.0},
    })
    assert ov["omnidoc_clear_overall_pct"] == 96.667
    assert ov["real5_screen_overall_pct"] == 94.667
    assert ov["doc_all_pooled_overall_pct"] == 95.333
    assert ov["viscgec_corpus_acc_pct"] == 99.0
    assert ov["all_benchmarks_macro_pct"] == round((96.667 + 94.667 + 40.0 + 99.0) / 4.0, 3)
    assert ov["balanced_doc_faithful_overall_pct"] == round(0.5 * 95.333 + 0.5 * 65.0, 3)
    md_summary = e2e.render_summary_markdown({"demo": {"overall_summary": ov}})
    assert "Doc All (Pooled)" in md_summary and "95.33" in md_summary


def test_omni_block_anchors_extracts_all_three_modalities_strictly_disjoint(tmp_path):
    import json
    import random

    m = _load_track1_module()
    raw_dir = tmp_path / "raw/OmniDocBench"
    img_dir = raw_dir / "images"
    img_dir.mkdir(parents=True)
    train_img = img_dir / "train_page_1.png"
    heldout_img = img_dir / "heldout_page_2.png"
    train_img.write_bytes(b"png")
    heldout_img.write_bytes(b"png")

    omni_json = [
        {
            "page_info": {"image_path": "train_page_1.png"},
            "layout_dets": [
                {"category_type": "text_block", "ignore": False, "poly": [0, 0, 100, 0, 100, 30, 0, 30], "text": "Hello world"},
                {"category_type": "equation_isolated", "ignore": False, "poly": [0, 40, 100, 40, 100, 70, 0, 70], "latex": "x^2 + y^2 = z^2"},
                {"category_type": "table", "ignore": False, "poly": [0, 80, 200, 80, 200, 160, 0, 160], "html": "<table><tr><td>1</td></tr></table>"},
                {"category_type": "text_block", "ignore": True, "poly": [0, 170, 100, 170, 100, 190, 0, 190], "text": "Ignored"},
            ],
        },
        {
            "page_info": {"image_path": "heldout_page_2.png"},
            "layout_dets": [
                {"category_type": "text_block", "ignore": False, "poly": [0, 0, 100, 0, 100, 30, 0, 30], "text": "LEAKED"},
            ],
        },
    ]
    (raw_dir / "OmniDocBench.json").write_text(json.dumps(omni_json), encoding="utf-8")

    omni_pool = [{"image": "raw/OmniDocBench/images/train_page_1.png", "quadrant": "Q2_normal_clear"}]
    # Default structural_only=True selects formula + table (avoiding redundant printed-prose KL lock)
    blocks_struct = m._build_omni_block_anchors(tmp_path, omni_pool, n_omni=10, rng=random.Random(0))
    assert len(blocks_struct) == 2
    assert {b["task"] for b in blocks_struct} == {"formula", "table"}
    assert all(len(b["bbox"]) == 4 for b in blocks_struct)

    # structural_only=False returns all three modalities with zero leakage
    blocks_all = m._build_omni_block_anchors(tmp_path, omni_pool, n_omni=10, rng=random.Random(0), structural_only=False)
    assert len(blocks_all) == 3
    assert {b["task"] for b in blocks_all} == {"text", "formula", "table"}
    assert all(b["gt"] != "LEAKED" and b["gt"] != "Ignored" for b in blocks_all)


def test_training_dataset_uses_zero_omnidoc_and_renders_synth_structural_anchors(tmp_path):
    import json
    import random

    m = _load_track1_module()
    en_fonts, _ = m.discover_fonts()

    # Create a fake train pool containing OmniDocBench + VisCGEC train + VisCGEC test rows
    fs_dir = tmp_path / "full_suite"
    fs_dir.mkdir(parents=True)
    omni_img = tmp_path / "omni.png"
    vis_tr_img = tmp_path / "raw/VisCGEC/dataset/Visual_image/train/1_1.png"
    vis_te_img = tmp_path / "raw/VisCGEC/dataset/Visual_image/test/2_1.png"
    vis_tr_img.parent.mkdir(parents=True)
    vis_te_img.parent.mkdir(parents=True)
    for p in (omni_img, vis_tr_img, vis_te_img):
        p.write_bytes(b"png")

    pool_rows = [
        {"source": "omnidocbench", "quadrant": "Q2_normal_clear", "task": "document", "image": "omni.png", "gt": "OMNI"},
        {"source": "viscgec", "quadrant": "Q3_degraded_normal", "task": "text", "image": "raw/VisCGEC/dataset/Visual_image/train/1_1.png", "gt": "正常手写"},
        {"source": "viscgec", "quadrant": "Q1_faithful", "task": "text", "image": "raw/VisCGEC/dataset/Visual_image/test/2_1.png", "gt": "测试集不得泄露"},
    ]
    (fs_dir / "full_train_pool.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool_rows), encoding="utf-8")

    recs = m.build_training_dataset(
        bench_root=tmp_path,
        forbidden=set(),
        en_fonts=en_fonts,
        zh_font=None,
        difficulty="hard",
        n_en_pairs=10,
        n_real_anchor=80,
        seed=7,
    )
    # ZERO OmniDocBench / Real5 records, ZERO VisCGEC test records!
    assert all(r.get("source") != "omnidocbench" for r in recs)
    assert all("/test/" not in str(r.get("image_path", "")) for r in recs)
    assert any(r["kind"] == "synth_formula" for r in recs)
    assert any(r["kind"] == "synth_table" for r in recs)
    assert any(r.get("source") == "viscgec" and "/train/" in str(r.get("image_path", "")) for r in recs)

    # Verify synthetic formula and table renderers produce valid RGB images
    rng = random.Random(0)
    f_rec = next(r for r in recs if r["kind"] == "synth_formula")
    t_rec = next(r for r in recs if r["kind"] == "synth_table")
    f_img = m.render_formula_block(f_rec["latex"], rng, degrade=True)
    t_img = m.render_table_block(t_rec["headers"], t_rec["rows"], t_rec["font"], rng, degrade=True)
    assert f_img.mode == "RGB" and f_img.width > 20 and f_img.height > 10
    assert t_img.mode == "RGB" and t_img.width > 40 and t_img.height > 20
