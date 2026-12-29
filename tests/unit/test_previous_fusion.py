import sys
from pathlib import Path

import pytest

from ocr_mech.metrics.dataset_scores import OMNI

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from score_scope_review import previous
from verify_previous_fusion import METHODS, check_score, compare_previous, pair_regions


def row(key="q"):
    return dict(
        sample_id=key, group_id="p", source="omnidocbench_block",
        task="text", image="page.png", gt="word",
    )


def test_prior_reports_require_paired_reference_and_pixels():
    items = [row(), row("b")]
    assert pair_regions(items, items[::-1]) == items
    for other in ([row()], [row(), row()], [row(), dict(row("b"), gt="Word")],
                  [dict(row(), image="a.png"), row("b")]):
        with pytest.raises(ValueError, match="Changed|sample IDs"):
            pair_regions(items, other)


def test_require_previous_method_for_paddle_only():
    methods = {"document_fusion": "old", "document_fusion_frame": "frame"}
    assert previous("table", "paddle18", methods, None) == methods
    assert previous("formula", "paddle16", methods, None) == {"document_fusion": "old"}
    assert not previous("table", "ovis", {}, None)
    assert previous("line", "ovis", {}, dict(cover_lines=1)) == dict(cover_lines=1)
    with pytest.raises(KeyError):
        previous("paragraph", "paddle18", {}, None)
    with pytest.raises(KeyError):
        previous("line", "ovis", {}, {})


def test_every_table_metric_is_checked():
    values = dict(metric="teds", n=5, dataset=OMNI, groups=4, task="table",
                  teds=.98, teds_s=.99, table_edit=.03)
    old = {k: str(v) for k, v in values.items()}
    assert check_score(values, old) == 3
    for key in ("teds", "teds_s", "table_edit", "n", "task"):
        with pytest.raises(ValueError, match="archived"):
            check_score(values, dict(old, **{key: "0"}))


def test_replay_requires_identical_raw_length_and_counts_different_decisions():
    def scorer(dataset, task, gt, pred):
        return (int(gt != pred), 4)

    published = {
        (OMNI, "text", method): dict(dataset=OMNI, n="1", groups="1", task="text",
                                      metric="text_edit", text_edit=".25")
        for method in METHODS
    }
    obs = dict(pred="ward", n_tokens=1, at_limit=False)
    old = {k: {"q": obs} for k in METHODS}
    new = {k: {"q": dict(obs, token_ids=[1])} for k in METHODS}
    new["document_fusion"]["q"]["pred"] = "word"
    result = list(compare_previous([row()], old, new, published, scorer))
    assert len(result) == 3
    assert result[1]["changed"] == result[1]["wins"] == result[1]["rescued"] == 1
    assert result[1]["delta"] == -.25
    new["baseline"]["q"]["token_ids"] = []
    with pytest.raises(ValueError, match="native"):
        list(compare_previous([row()], old, new, published, scorer))
    new["baseline"]["q"]["n_tokens"] = 0
    with pytest.raises(ValueError, match="baseline"):
        list(compare_previous([row()], old, new, published, scorer))
