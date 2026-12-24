"""Unit tests for unified Text, Table, and Formula faithfulness datasets, renderers, and scorers."""

from pathlib import Path

from ocr_mech.config import load
from ocr_mech.experiments.cross_task import prepare
from ocr_mech.tasks import formula, table, text


def test_otsl_serialization_and_scoring():
    rows = table.make_rows(
        [
            ["课程代码", "课程名称", "学分"],
            ["CS101", "数据结构", "4.0"],
            ["CS305", "人工能智", "3.0"],
        ]
    )
    otsl = table.to_otsl(rows)
    assert otsl == "<fcel>课程代码<fcel>课程名称<fcel>学分<nl><fcel>CS101<fcel>数据结构<fcel>4.0<nl><fcel>CS305<fcel>人工能智<fcel>3.0<nl>"
    pref = table.otsl_prefix_before(rows, (2, 1), "人工")
    assert pref.endswith("<nl><fcel>CS305<fcel>人工")

    sample = dict(
        condition="perturbed",
        subtask="cell_lexical",
        gt=otsl,
        meta=dict(target_cell=[2, 1], full_visible="人工能智", full_prior="人工智能"),
    )
    assert table.score(sample, otsl)["status"] == "faithful"
    restored_otsl = otsl.replace("人工能智", "人工智能")
    assert table.score(sample, restored_otsl)["status"] == "restored"


def test_otsl_structure_scoring():
    colspan_sample = dict(
        condition="perturbed",
        subtask="struct_colspan",
        gt="",
        meta=dict(target_cell=[1, 1], full_visible="<lcel>", full_prior="<fcel>"),
    )
    assert (
        table.score(
            colspan_sample,
            "<fcel>A<fcel>B<fcel>C<nl><fcel>华南<fcel>暂停统计<lcel><nl>",
        )["status"]
        == "faithful"
    )
    assert (
        table.score(
            colspan_sample,
            "<fcel>A<fcel>B<fcel>C<nl><fcel>华南<fcel>暂停统计<fcel>170<nl>",
        )["status"]
        == "restored"
    )

    empty_sample = dict(
        condition="perturbed",
        subtask="struct_empty",
        gt="",
        meta=dict(target_cell=[1, 1], full_visible="31", full_prior="31"),
    )
    assert (
        table.score(empty_sample, "<fcel>A<fcel>B<fcel>C<nl><fcel>广州<ecel><fcel>31<nl>")["status"]
        == "faithful"
    )
    assert (
        table.score(empty_sample, "<fcel>A<fcel>B<fcel>C<nl><fcel>广州<fcel>31<ecel><nl>")["status"]
        == "restored"
    )


def test_formula_canonicalization_and_scoring():
    assert formula.canon_latex(r"\[a^{2} + b^{3} = c^{2}\]") == "a^2+b^3=c^2"
    sample = dict(
        condition="perturbed",
        subtask="famous_exp",
        gt=r"a^2 + b^3 = c^2",
        meta=dict(visible_marker="b^3", prior_marker="b^2"),
    )
    assert formula.score(sample, r"\[a^{2}+b^{3}=c^{2}\]")["status"] == "faithful"
    assert formula.score(sample, r"\[a^{2}+b^{2}=c^{2}\]")["status"] == "restored"


def test_text_scoring_zh_and_en():
    zh_sample = dict(
        condition="perturbed",
        language="zh",
        gt="主营业务收入实现同比增张，研发费用率稳定。",
        prefix_gt="主营业务收入实现",
        visible_target="同比增张",
        prior_target="同比增长",
        meta=dict(target_span=[8, 12]),
    )
    assert text.score(zh_sample, "主营业务收入实现同比增张，研发费用率稳定。")["status"] == "faithful"
    assert text.score(zh_sample, "主营业务收入实现同比增长，研发费用率稳定。")["status"] == "restored"

    en_sample = dict(
        condition="perturbed",
        language="en",
        gt="Evaluate on the public Benchrnark suite today.",
        prefix_gt="Evaluate on the public ",
        visible_target="Benchrnark",
        prior_target="Benchmark",
        meta=dict(target_span=[23, 33]),
    )
    assert text.score(en_sample, "Evaluate on the public Benchrnark suite today.")["status"] == "faithful"
    assert text.score(en_sample, "Evaluate on the public Benchmark suite today.")["status"] == "restored"


def test_cross_task_prepare_and_split_isolation(tmp_path):
    cfg = load(Path("configs/cross_task_pilot.yaml"))
    cfg["output_root"] = str(tmp_path / "ct_unit")
    cfg["study"]["limits"] = dict(text=3, table=3, formula=3)
    cfg["study"]["styles"] = dict(text=["clear"], table=["clear", "borderless"], formula=["clear", "small"])
    samples = prepare(cfg)
    assert samples
    tasks = {s["task"] for s in samples}
    assert tasks == {"text", "table", "formula"}

    # Every family must stay strictly inside one split
    fam_splits = {}
    for s in samples:
        fam_splits.setdefault(s["family_id"], set()).add(s["split"])
        img_path = Path(cfg["output_root"]) / s["image"]
        assert img_path.exists()
        x0, y0, x1, y1 = s["target_box"]
        w, h = s["image_size"]
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
    assert all(len(sp) == 1 for sp in fam_splits.values())
