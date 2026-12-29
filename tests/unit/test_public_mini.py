import sys
from pathlib import Path

import numpy as np
import pytest

from ocr_mech.config import read
from ocr_mech.data.omnidoc16 import ANNOTATION_SHA256, REVISION, document_id, fresh_regions
from ocr_mech.data.public_mini import rectangle, select, stratum
from ocr_mech.data.server import write_rows
from ocr_mech.experiments.matrix import dependencies, plan
from ocr_mech.interventions.selective import layout_prior
from ocr_mech.metrics.mathml import mathml_tokens, strip_display
from ocr_mech.metrics.public_mini import (
    formula_tokens,
    harm_bound,
    higher,
    measures,
    paddle_rectangles,
    paired_interval,
    summarize,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from build_hwdb_check import pairs, repeat_pairs
from build_hwdb_check import stratum as hwdb_stratum
from run_hncd_config import load_config
from score_lines import matched
from score_public_mini import paired


def test_chunked_cluster_interval_keeps_the_same_draws_and_document_weights():
    groups = np.arange(617) % 257
    values = np.random.default_rng(73).normal(size=len(groups))
    sizes = np.bincount(groups)
    sums = np.bincount(groups, weights=values)
    idx = np.random.default_rng(127).integers(len(sizes), size=(2500, len(sizes)))
    expected = np.quantile(sums[idx].sum(1) / sizes[idx].sum(1), [0.025, 0.975])
    result = paired_interval(values, groups, 127, 2500)
    assert result == expected.tolist()
    result.clear()
    assert paired_interval(values, groups, 127, 2500) == expected.tolist()
    with pytest.raises(ValueError):
        paired_interval([], [])
    with pytest.raises(ValueError):
        paired_interval([0], ["a", "b"])


def test_sampling_is_deterministic_by_group_and_unique_across_both_splits():
    samples = [dict(group_id=f"g{i // 2}", sample_id=f"sample{i}", gt=f"v{i}") for i in range(16)]
    a = select({"a": samples, "b": samples}, {"a": [1, 2], "b": [1, 2]}, 99)
    b = select({"a": samples[::-1], "b": samples}, {"a": [1, 2], "b": [1, 2]}, 99)
    assert a == b
    assert len({r["group_id"] for r in a["dev"] + a["test"]}) == 6
    with pytest.raises(ValueError):
        select({"x": [dict(s, gt="identical") for s in samples]}, {"x": [1, 1]}, 7)
    assert rectangle([1, 1, 70, 1, 70, 20, 1, 20], 100, 100) == [0, 0, 74, 24]
    assert rectangle([1, 1, 101, 1, 101, 6, 1, 6], 100, 100) is None


def test_locked_split_has_no_repeated_pages():
    lock = read(ROOT / "configs/datasets/public_mini.lock.json")
    assert lock["revision"] == REVISION and lock["annotation_sha256"] == ANNOTATION_SHA256
    ids = lock["sample_ids"]
    pages = {int(k.split("_")[1]) for k in ids}
    assert len(ids) == len(pages) == 252
    assert not pages & set(lock["excluded_pages"])
    assert set(ids) == set(lock["page_sha256"])
    assert len(set(lock["page_sha256"].values())) == len(ids)


def test_server_excludes_both_historical_and_development_siblings_and_preserves_ids():
    names = [
        "first.pdf_12.png",
        "first.pdf_24.png",
        "book_x_003.png",
        "book_x_004.png",
        "fresh.png",
    ]
    block = dict(category_type="text_block", text="a" * 42)
    pages = [dict(page_info={"image_path": name}, layout_dets=[block]) for name in names]
    rows = [
        dict(
            sample_id=f"source{i}",
            group_id=document_id(n),
            meta=dict(page_index=i, block_index=0, data_source="exam"),
        )
        for i, n in enumerate(names)
    ]
    lock = dict(
        revision=REVISION,
        annotation_sha256=ANNOTATION_SHA256,
        excluded_pages=[0],
        sample_ids=["odb_0002_000"],
    )
    output = fresh_regions(pages, rows, lock)
    assert [r["sample_id"] for r in output] == ["source4"]
    assert output[0]["tier"] == "simple"
    with pytest.raises(ValueError):
        fresh_regions(pages, rows, dict(lock, revision="other"))
    with pytest.raises(ValueError):
        fresh_regions(pages, rows, dict(lock, sample_ids=["odb_1000_999"]))
    with pytest.raises(ValueError):
        fresh_regions(pages, rows, dict(lock, sample_ids=["bad"]))
    assert (
        stratum(dict(category_type="text_block", text="汉字材料案例" + ("Foo " * 22)), "paper")[1]
        == "mixed"
    )
    assert stratum(dict(category_type="text_block", text="1" * 80), "note") is None


def test_paired_metrics_keep_simple_harm_separate_and_group_bootstrap():
    rows = [dict(sample_id=str(i), task="text", gt="文", group_id=f"g{i}") for i in range(3)]

    def system(seq):
        return {str(i): dict(pred=v, latency_s=1, at_limit=False) for i, v in enumerate(seq)}

    baseline = system("文支文")
    alt = system("支文文")
    result = summarize(rows, baseline, alt)
    assert result["metrics"]["CER"]["delta"] == 0
    assert result["correct_to_wrong"] == result["wrong_to_correct"] == 1
    assert result["retention"] == 0.5
    assert harm_bound(0, 24) == pytest.approx(0.1173462, abs=0.00001)
    assert harm_bound(0, 298) > 0.01 > harm_bound(0, 299)
    assert harm_bound(0, 0) is None
    rows[1]["group_id"] = "g0"
    clustered = summarize(rows, baseline, alt)
    assert clustered["groups"] == 2 and clustered["harm_upper95"] is None
    assert clustered["groups_harmed"] == 1
    assert paired_interval(np.array([1.0, -1.0, 0.0]), ["doc", "doc", "else"]) == [0.0, 0.0]


def test_exact_ids_and_continuation_claims(tmp_path):
    path = tmp_path / "preds.jsonl"
    rows = [dict(task="text", sample_id="a"), dict(task="text", sample_id="b")]
    write_rows(path, [dict(r, pred="yes") for r in reversed(rows)])
    assert paired(path, rows)["a"]["pred"] == "yes"
    with pytest.raises(ValueError):
        paired(path, rows[:1])
    with pytest.raises(ValueError):
        paired(path, [dict(rows[0], task="formula"), rows[1]])
    write_rows(path, [rows[0], rows[0]])
    with pytest.raises(ValueError):
        paired(path, rows)


def test_format_only_and_expression_metrics():
    assert not higher("body_token_error")
    assert not higher("content_CER")
    assert higher("body_exact")
    assert strip_display(r"\[x\]") == "x"
    assert formula_tokens("$$x_1$$") == formula_tokens(r"\[x_{1}\]")
    assert formula_tokens("a_{i2}") != formula_tokens("a_{i_{2}}")
    assert formula_tokens(r"a\cdot b") != formula_tokens(r"a\times b")
    assert formula_tokens(r"\mathbf{x}") != formula_tokens("x")
    x = measures("formula", r"\[x_{1}\tag{S.2}\]", r"\[x_1\]")
    assert x["token_error"] > 0 and x["body_token_error"] == 0 and not x["tag_exact"]
    assert measures("text", "中文，正确", "中文,正确")["content_CER"] == 0
    assert layout_prior("text", "中,文,12.0") == "中，文,12.0"
    assert layout_prior("formula", "中,文") == "中,文"
    dense = "<fcel>x<fcel>y<fcel>z<nl>"
    sparse = "<fcel>section<ecel><ecel><nl>"
    assert layout_prior("table", dense + sparse + dense) == dense + sparse + dense
    assert layout_prior("table", dense + (sparse + dense) * 2).count("<lcel>") == 4


def test_double_spans_score_equally_in_paddle_and_strict_grid_dialects():
    a = "<fcel>X<xcel><fcel>右<nl><xcel><xcel><fcel>end<nl>"
    b = "<fcel>X<lcel><fcel>右<nl><ucel><xcel><fcel>end<nl>"
    assert paddle_rectangles(a) == paddle_rectangles(b) == b
    assert measures("table", b, a)["exact"] == measures("table", a, b)["exact"] == 1
    for bad in (a.replace("<xcel><xcel>", "<xcel><fcel>cross"), "<xcel><ecel><nl>", a[:-4]):
        assert paddle_rectangles(bad) == bad


def test_mathml_keeps_operator_slots_and_ignores_redundant_groups():
    a = "<math><mrow><mi>x</mi><mi>y</mi></mrow><annotation>cmd</annotation></math>"
    b = "<span><math><mi>x</mi><mspace/><mi>y</mi></math></span>"
    assert mathml_tokens(a) == mathml_tokens(b)
    x = "<math><msub><mrow><mi>x</mi><mi>y</mi></mrow><mn>1</mn></msub></math>"
    y = "<math><mi>x</mi><msub><mi>y</mi><mn>1</mn></msub></math>"
    assert mathml_tokens(x) != mathml_tokens(y)
    assert mathml_tokens("<bad>") is None


def test_optional_methods_are_opt_in_and_preserve_baseline_dependencies():
    cfg = load_config(ROOT / "configs/server.yaml")
    cfg["models"]["paddle18"]["path"] = "vendor/model"
    raw = plan(cfg, ["paddle18"], preset="all")["paddle18"]
    assert not cfg["optional_methods"].keys() & set(raw)
    assert plan(cfg, ["paddle18"], ["selective"])["paddle18"] == ["baseline", "selective"]
    assert "selective" not in plan(cfg, ["paddle18"], preset="all")["paddle18"]
    assert plan(cfg, ["paddle18"], ["detail_replay"])["paddle18"] == [
        "baseline",
        "bvce_c3e",
        "detail_replay",
    ]
    assert dependencies("detail_replay", cfg["methods"]["detail_replay"]) == [
        "baseline",
        "bvce_c3e",
    ]
    assert cfg["methods"]["selective"]["line"]["local"] is True
    opts = ["regional", "regional_lite", "paddle_regions"]
    assert plan(cfg, ["paddle18"], opts)["paddle18"] == ["baseline", *opts]
    full, lite, single = (cfg["methods"][m] for m in opts)
    assert full["table"] == lite["table"] == single["table"] == {"reader": "paddle"}
    assert lite["line"] == dict(full["line"], local=False, margin=1.38629436112)
    assert single["line"] is None and single["root"] is None
    combined = ["right_context", "regional_right"]
    assert plan(cfg, ["paddle18"], combined)["paddle18"] == ["baseline", *combined]
    primary, cascade = (cfg["methods"][name] for name in combined)
    assert primary["line"] is primary["root"] is None
    assert primary["right"] == cascade["right"] == {"min_prob": 0.01, "max_sites": 4}
    assert primary["table"] == cascade["table"] == full["table"]
    assert cascade["line"] == full["line"] and cascade["root"] == full["root"]


def test_handwriting_repeat_excludes_used_blocks_and_transcriptions():
    plain = "这是不带任何标点的手写汉字"
    mixed = "这是带数字的手写汉字12"
    texts = [plain, mixed, plain, mixed, plain + "。", mixed + "号"]
    first = pairs(texts, n=1, block=2)
    assert first == pairs(texts, n=1, block=2)
    assert {hwdb_stratum(texts[i]) for i in first} == {"simple", "target"}
    follow = repeat_pairs(texts, first, n=1, block=2)
    assert follow == {4: 2, 5: 2}
    assert set(first.values()).isdisjoint(follow.values())
    with pytest.raises(ValueError):
        repeat_pairs(texts, first, n=2, block=2)
    with pytest.raises(ValueError):
        pairs(texts, n=2, block=2)


def test_matched_controls_have_identical_edit_budget_without_labels():
    rows = [{"sample_id": k} for k in "ab"]
    base = {k: dict(pred="0") for k in "ab"}
    records = {
        "a": dict(pred="0", edits=[dict(ctc=[3, 3], lm=-1, pred="1")]),
        "b": dict(pred="1", edits=[dict(ctc=[1, 4], lm=1, pred="1")]),
    }
    assert matched(rows, records, base, "ctc")["a"]["pred"] == "1"
    assert matched(rows, records, base, "lm")["b"]["pred"] == "1"
    assert matched(rows, records, base, "joint", clip=1)["b"]["pred"] == "1"


def test_line_groups_exclude_previous_training_and_local_work():
    items = read(ROOT / "configs/datasets/vis_lines.lock.json")["suites"]
    seen = {"729"}
    for name, data in items.items():
        groups = {key.split("_")[1] for key in data["ids"]}
        assert not seen & groups
        assert len(set(data["ids"])) == len(data["ids"])
        if name == "server_vis":
            assert len(groups) == 112 and len(data["ids"]) == 180
        elif name == "vis_shift":
            assert len(groups) == 55 and len(data["ids"]) == 92
        else:
            assert len(groups) == len(data["ids"])
        seen.update(groups)


def test_screen_selection_and_photograph_pairs(tmp_path):
    from build_screen_check import selected
    from score_public_mini import paired_clear, transfer

    from ocr_mech.config import digest, save

    digital = read(ROOT / "configs/datasets/public_mini.lock.json")
    photo = read(ROOT / "configs/datasets/screen_check.lock.json")
    repeat = read(ROOT / "configs/datasets/screen_repeat.lock.json")
    assert len(repeat["items"]) == 32
    assert set(repeat["items"]) <= set(digital["sample_ids"][36:])
    assert set(repeat["items"]).isdisjoint(photo["items"])
    for key in ("digital_manifest_sha256", "digital_revision", "revision", "seed"):
        assert repeat[key] == photo[key]
    assert len(photo["items"]) == 36
    assert set(photo["items"]) <= set(digital["sample_ids"][36:])
    assert all(0.1 < v["coverage"] < 1.2 and v["inliers"] >= 8 for v in photo["items"].values())
    blocks = [
        dict(sample_id=f"{task}.{tier}.{i}", task=task, tier=tier, meta={"parent_page": i})
        for task in ("text", "table", "formula")
        for tier in ("simple", "target")
        for i in range(20)
    ]
    pages = set(range(15))
    paired_blocks = selected(blocks, pages)
    assert len(paired_blocks) == 36
    assert selected(blocks[::-1], pages) == paired_blocks
    prior = {r["sample_id"] for r in paired_blocks}
    extra = selected(blocks, set(range(20)), exclude=prior)
    assert len(extra) == 32 and not prior.intersection(r["sample_id"] for r in extra)
    for task in ("text", "table"):
        for tier in ("simple", "target"):
            assert sum(r["task"] == task and r["tier"] == tier for r in extra) == 8
    assert all(r["meta"]["parent_page"] in pages for r in paired_blocks)
    with pytest.raises(ValueError):
        selected(blocks, set(range(6)))
    folder = tmp_path / "model"
    folder.mkdir()
    r = dict(sample_id="digital", task="text", gt="ab", group_id="g", tier="target")
    s = dict(r, sample_id="photo", meta={"paired_clear_block_id": "digital"})
    manifest = tmp_path / "manifest.jsonl"
    write_rows(manifest, [r])
    run = dict(
        model="m",
        runtime={},
        local_weights={},
        seed=1,
        methods={"baseline": {}, "test": {}},
        manifest_sha256=digest(manifest),
    )
    save(folder / "run.json", run)
    for name in run["methods"]:
        write_rows(folder / f"{name}.jsonl", [dict(r, pred="ab")])
    clear = paired_clear(folder, [s], run, ["test"])
    result = transfer([s], {"photo": {"pred": "ax"}}, {"photo": {"pred": "ab"}}, clear, "test")
    assert result["difference"] == -0.5 and result["clean"] == result["clean_method"] == 0
    for bad in (dict(s, gt="ax"), dict(s, group_id="g2")):
        with pytest.raises(ValueError):
            paired_clear(folder, [bad], run, ["test"])
    with pytest.raises(ValueError):
        paired_clear(folder, [s], dict(run, seed=2), ["test"])


def test_real_hme_uses_expression_only_and_retains_references():
    from build_hme import select as select_hme
    from build_hme import strata

    assert strata("1+2=3")[0] == "simple"
    assert strata(r"x_{2}=\frac{7}{3}+12")[0] == "target"
    rows = [
        dict(
            tier="target" if i < 64 else "simple",
            sample_id=str(i),
            group_id="g" + str(i),
            pixel_sha256=str(i),
        )
        for i in range(100)
    ]
    a, b = select_hme(rows), select_hme(rows[::-1])
    assert a == b and [len(a[s]) for s in ("hme_dev", "hme_check")] == [25, 75]
    with pytest.raises(ValueError):
        select_hme([rows[0], *rows[:-1]])
    r = dict(
        rows[0], task="formula", source="ocrbench_hme", gt="x=2", meta=dict(alternatives=["x=Z"])
    )
    base = {"0": dict(pred="x=Z", latency_s=0.1, at_limit=False)}
    alt = {"0": dict(pred="x=2", latency_s=0.2, at_limit=False)}
    result = summarize([r], base, alt)
    assert result["metrics"]["any_ref_token_error"]["baseline"] == 0
    assert result["metrics"]["token_error"]["baseline"] > 0
    assert "any_ref_exact" not in measures("formula", "x=2", "x=Z")


def test_positional_anomaly_score_does_not_credit_another_occurrence_or_neighbour():
    from ocr_mech.metrics.faithful import contrast, reading, transitions

    row = dict(
        sample_id="a",
        gt="今日我作业多，今天我作业多",
        canonical="今日我做业多，今天我作业多",
        spans=[dict(pos=3, type="typo_sub")],
    )
    pair = contrast(row, row["spans"][0])
    assert reading(pair, row["canonical"]) == "corrected"
    assert reading(pair, "前" + row["gt"]) == "source"
    assert reading(pair, row["gt"].replace("日", "天")) == "source"
    assert reading(pair, row["gt"].replace("作", "昨")) == "other"
    assert reading(pair, "") == "ambiguous"
    swap = dict(gt="一三二四", canonical="一二三四")
    alt = contrast(swap, dict(pos=1, type="swap"))
    assert reading(alt, swap["canonical"]) == "corrected"
    assert reading(alt, swap["gt"]) == "source"
    correct = {"a": dict(pred=row["gt"])}
    wrong = {"a": dict(pred=row["canonical"])}
    out = transitions([row], wrong, correct)
    assert out["prior_to_source"] == out["aligned_source"] == 1 and out["source_lost"] == 0


def test_boundary_controls_have_one_shared_decision_per_row():
    from score_lines import controls

    e = dict(ctc=[7, 6], lm=-5.0, pred="构买")
    trace = dict(e, divergent=[1, 2], first=-7.0, boundary=-6.0, one_more=-5.1)
    orig = {"a": dict(pred="购买")}
    params = {
        "boundary_sum": {"line": {"margin": 0.5, "trace": True, "clip": None}},
        "line_evidence": {"margin": 0.5, "clip": 5.0},
    }
    methods = {
        "boundary_sum": {"a": dict(edits=[trace], line_read="构买", pred="构买")},
        "line_evidence": {"a": dict(edits=[e], line_read="构买", pred="购买")},
    }
    out = controls(methods, params, orig)
    assert [out["stop_" + s]["a"]["pred"] for s in ("first", "boundary", "one_more")] == [
        "购买",
        "购买",
        "构买",
    ]
    assert out["ctc_unbounded"]["a"]["pred"] == "构买"
    e["lm"] = -3
    with pytest.raises(ValueError):
        controls(methods, params, orig)


def test_whole_line_control_changes_only_the_requested_scoring_context():
    from compare_line_fusion import decisions, group

    edit = dict(ctc=[4, 2], lm=-1.0, pred="构买", divergent=[1, 2])
    record = dict(pred="构买", edits=[edit])
    trace = dict(whole=dict(pred="构埋", ctc=[7, 7], lm=-6), edits=[dict(edit, lm=-2)])
    a = decisions("购买", record, trace, 0.5)
    assert a["whole_sum"] == "构埋" and a["edit_eos_single"] == "构买"
    assert a["edit_eos"] == "购买" and a["edit_single"] == "构买"
    assert group(record) == "longer"
    assert group(dict(edits=[edit, dict(edit, divergent=[2, 1])])) == "mixed"
    with pytest.raises(ValueError):
        decisions("购买", record, dict(trace, edits=[]), 0.5)
    assert decisions("购买", record, dict(trace, whole=None), 0.5)["whole_sum"] == "购买"


def test_extent_keeps_previously_sampled_hwdb_blocks_and_texts_out():
    from build_hwdb_check import remaining_blocks

    texts = [
        "春天快到了大家都很高兴啊",
        "初春时节气温提升了12度",
        "春天快到了大家都很高兴啊",
        "今天古城街上很安静没有行人。",
        "清晨温度低至15度非常凉",
        "暑假开始了学生都回了家。",
    ]
    subset = remaining_blocks(texts, {0: 0}, per_tier=1, block=2)
    assert subset == {3: 1, 4: 2, 5: 2}
    with pytest.raises(ValueError):
        remaining_blocks(texts, subset | {0: 0}, block=2)


def test_same_budget_whole_uses_the_score_of_the_endpoints_only():
    from compare_span_rules import matched_whole

    rows = [{"sample_id": k} for k in "abc"]
    data = {
        "baseline": {k: dict(pred="x") for k in "abc"},
        "span_fusion": {
            "a": dict(pred="m", line_read="y", scores=[4, 9, 1, 5]),
            "b": dict(pred="x", line_read="z", scores=[-2, 2]),
            "c": dict(pred="x"),
        },
    }
    result = matched_whole(rows, data)
    assert [result[k]["pred"] for k in "abc"] == ["x", "z", "x"]


def test_candidate_audit_keeps_punctuation_and_wrong_agreement_distinct():
    from audit_cover_lines import bottlenecks
    from probe_line_beam import best, options

    rows = [dict(sample_id=i, gt="乙。") for i in range(3)]
    base = {0: dict(pred="乙,"), 1: dict(pred="甲。"), 2: dict(pred="丙。")}
    data = {
        0: dict(pred="乙,", line_read="乙。", scores=[1, 2], content=0, regions=[(1, 2, 1, 2)]),
        1: dict(pred="甲。", line_read="甲。", reason="agreement"),
        2: dict(pred="乙。", line_read="乙。", scores=[1, 3], content=1, regions=[(0, 1, 0, 1)]),
    }
    result = bottlenecks(rows, dict(baseline=base, cover_lines=data))
    assert (
        result["recovered"]
        == result["agreement"]
        == result["correct_content"]
        == result["extra_unprotected"]
        == 1
    )
    assert result["original_errors"] == 3 and result["extra_view"] is None
    assert options("甲中乙,", ["丙中乙,", "甲中乙。"]) == {"甲中乙,", "丙中乙,"}
    pair = {"a": dict(ctc=-4, vlm=-3), "b": dict(ctc=-1, vlm=-4)}
    assert best(pair, "a", 2) == "a" and best(pair, "a", 1) == "b"


def test_digit_abstention_is_label_free_and_separates_counts_from_values():
    from audit_cover_lines import digit_controls

    before = {k: dict(pred=s) for k, s in enumerate(["19日", "1日", "壹日", "３天"])}
    after = {k: dict(pred=s) for k, s in enumerate(["月日", "6日", "一日", "了天"])}
    z = digit_controls(before, after)
    assert [s["pred"] for s in z["cover_digit_count"].values()] == ["19日", "6日", "一日", "３天"]
    assert [s["pred"] for s in z["cover_digits"].values()] == ["19日", "1日", "一日", "３天"]
    assert after[0]["pred"] == "月日"
