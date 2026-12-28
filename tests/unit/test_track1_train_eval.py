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

    def make_stub(arch: str, layer_ids: list[int]):
        stub = object.__new__(m.VLMRunner)
        stub.arch = arch
        stub.discover_attn_layers = lambda: (layer_ids, {i: [f"layers.{i}.self_attn.q_proj"] for i in layer_ids})
        return stub

    # PaddleOCR-VL-1.8 (18 layers)
    p = make_stub("paddle", list(range(18)))
    assert p.resolve_arm_layers("hard_targeted") == [12, 13, 14, 15, 16]
    assert p.resolve_arm_layers("hard_early") == [0, 1, 2, 3, 4]
    assert p.resolve_arm_layers("hard_full") is None
    assert p.resolve_arm_layers("hard_no_kl") is None
    assert len(p.resolve_arm_layers("hard_random")) == 5

    # OvisOCR3 (6 full-attention layers)
    o = make_stub("ovis", [3, 7, 11, 15, 19, 23])
    assert o.resolve_arm_layers("hard_targeted") == [15, 19, 23]
    assert o.resolve_arm_layers("hard_early") == [3, 7, 11]

    # OXR-1.0 (28 layers)
    x = make_stub("oxr", list(range(28)))
    assert x.resolve_arm_layers("hard_targeted") == [19, 20, 21, 22, 23, 24, 25, 26]
    assert x.resolve_arm_layers("hard_early") == [0, 1, 2, 3, 4, 5, 6, 7]


def test_metrics_helpers():
    m = _load_track1_module()
    assert m.exact_cer("abc", "abc") == 0.0
    assert m.exact_cer("abc", "axc") == 1.0 / 3.0
    assert m.norm_formula_eval(r"$$ \left( a + b \right) $$") == "(a+b)"
