from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

from ocr_mech.experiments.matrix import plan
from ocr_mech.interventions import document_evidence as doc


def test_methods_are_explicit_and_keep_the_original_prompts_on_all_models():
    cfg = yaml.safe_load((Path(__file__).parents[2] / "configs/server.yaml").read_text())
    for method in ["scope_lines", "evidence_lines", "edge_window", "document_evidence"]:
        assert method not in cfg["methods"]
    chosen = plan(cfg, "paddle18,paddle16,ovis", "evidence_lines,edge_window,document_evidence")
    for seq in chosen.values():
        assert seq == ["baseline", "evidence_lines", "edge_window", "document_evidence"]
    old = (
        cfg["methods"]["cover_lines"]
        if "cover_lines" in cfg["methods"]
        else cfg["optional_methods"]["cover_lines"]
    )
    assert "scope" not in old and "verify_band" not in old
    assert cfg["methods"]["document_evidence"]["primary"] == cfg["methods"]["evidence_lines"]


def test_no_single_sampling_grid_can_force_a_change():
    assert doc.choose_grid([-2.0, 2.0, 2.0], 1.0)
    assert not doc.choose_grid([-1.0, 40.0, 0.0], 1.0)
    assert not doc.choose_grid([-1.0, -1.0, 40.0], 1.0)
    assert not doc.choose_grid([-4.0, 2.0, 3.0], 1.0)
    with pytest.raises(ValueError):
        doc.choose_grid([0, 0, float("inf")], 0)


def test_formula_rejects_partial_commands_and_missing_display_markers():
    base = r"\[A=\frac{3}{5}\]"
    assert doc.valid_proposal("formula", base, r"\[A=\frac{3}{8}\]")
    assert not doc.valid_proposal("formula", base, r"\[A=\frac{3}{8\]")
    assert not doc.valid_proposal("formula", base, r"$$A=\frac{3}{8}$$")
    env = r"$$\begin{matrix}1&5\end{matrix}$$"
    assert doc.valid_proposal("formula", env, env.replace("5", "6"))
    assert not doc.valid_proposal("formula", env, env.replace("end{matrix}", "end{array}"))
    assert not doc.valid_proposal("formula", env, env[:-2])
    assert not doc.valid_proposal("text", "same", "same")


def test_native_table_families_are_not_interchanged():
    base = '<table border=1><tr><td rowspan="2">A</td></tr></table>'
    otsl = "<fcel>甲<ecel><nl><fcel>乙<lcel><nl>"
    assert doc.valid_proposal("table", base, base.replace("A", "B"))
    assert not doc.valid_proposal("table", base, base.replace("</td>", ""))
    assert not doc.valid_proposal("table", base, otsl)
    assert doc.valid_proposal("table", otsl, otsl.replace("甲", "田"))
    assert not doc.valid_proposal("table", otsl, otsl.replace("<ecel>", ""))


def test_path_preserves_native_tokenization_and_rejects_mismatched_cache():
    tok = SimpleNamespace(
        eos_token_id=9, decode=lambda tokens, **kw: "abc" if tokens == [7] else "bad"
    )
    assert doc._path(tok, dict(pred="abc", token_ids=[7])) == [7, 9]
    assert doc._path(tok, dict(pred="abc", token_ids=[1, 2, 3])) is None


def test_three_scores_use_the_same_two_candidates_and_the_check_cannot_add_a_third(monkeypatch):
    ids = {1: "old", 2: "new"}
    seen = []

    class View:
        def __init__(self, adapter, batch):
            self.grid = (1, 2)

        def score(self, tokens):
            seen.append(tokens)
            return [-5.0 if tokens[0] == 1 else -1.0, -0.1]

    monkeypatch.setattr(doc, "Reading", View)
    adapter = SimpleNamespace(
        kwargs={},
        processor=SimpleNamespace(
            image_processor=SimpleNamespace(size=dict(shortest_edge=10, longest_edge=10000))
        ),
        prepare=lambda im, r: im.size,
        tok=SimpleNamespace(eos_token_id=9, decode=lambda t, **kw: ids[t[0]]),
    )
    cfg = dict(scale=1.55, verify=1.25, margin=1.4, cap=100, area=3000)
    cached = dict(pred="old", token_ids=[1], n_tokens=1, at_limit=False)
    image = Image.new("RGB", (60, 30))
    decodes = []

    def decode(batch, task, limit, method):
        decodes.append((batch, task, limit, method))
        return "new", 1, dict(token_ids=[2])

    alt, _, log = doc.check_grid(adapter, decode, image, "text", cached, 12, **cfg)
    assert alt == "new" and log["native_ids"]
    assert log["preferences"] == pytest.approx([4.0] * 3)
    assert seen == [[1, 9], [2, 9]] * 3
    assert len(decodes) == 1 and decodes[0][1:] == ("text", 12, "baseline")
    base = doc.check_grid(
        adapter, pytest.fail, image, "text", dict(cached, at_limit=True), 12, **cfg
    )
    assert base[0] == "old"


def test_header_veto_never_deletes_a_row_then_tries_another_policy(monkeypatch):
    from ocr_mech.interventions import selective, table_caption

    monkeypatch.setattr(
        selective,
        "selective_read",
        lambda *a, **kw: ("body", 1, dict(route="caption", boundary={})),
    )
    monkeypatch.setattr(table_caption, "upper_rule_support", lambda *_: 0.8)
    result = doc.check_region(
        SimpleNamespace(arch="paddle"),
        pytest.fail,
        None,
        None,
        None,
        "table",
        dict(pred="head+body", n_tokens=3),
        50,
        primary={},
        grid={},
    )
    assert result[0] == "head+body" and result[2]["reason"] == "header"
