from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from ocr_mech.data.sibling_blocks import refusal
from ocr_mech.interventions import spelling_priority as priority


def options(raw="word test", grid="word text", gap="ward test"):
    return dict(baseline=raw, review="ward test", document_extent=grid, block_check=grid,
                block_major=gap, block_no_gap=grid, spelling_gap=gap, printed_agreement="ward test")


def test_reordering_replaces_a_whole_candidate_without_cross_editing():
    original = options()
    result = priority.decide(original, "grid", "agreement")
    assert result["movable"]
    assert result["choices"]["local_first"] == result["choices"]["printed_first"] == "ward test"
    assert result["choices"]["block_check"] == "word text" and original == options()
    result = priority.decide(options(gap="word test"), "grid", "agreement")
    assert result["choices"]["local_first"] == "word text"
    assert result["choices"]["printed_first"] == "ward test"


@pytest.mark.parametrize("route,reason", [
    ("grid", "expanded"), ("grid", "retry"), ("parts", "agreement"),
    ("rows", "agreement"), ("edge", "agreement"), ("gap", "no_proposal"),
])
def test_cannot_displace_any_earlier_repairs(route, reason):
    result = priority.decide(options(), route, reason)
    assert not result["movable"]
    pairs = result["choices"]
    assert pairs["local_first"] == pairs["block_check"]
    assert pairs["printed_first"] == pairs["block_no_gap"]


def test_mixed_or_unsupported_record_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        priority.decide(options(), "later", "agreement")
    with pytest.raises(ValueError, match="Inconsistent"):
        priority.decide(options(), "original", "agreement")
    with pytest.raises(ValueError, match="grid"):
        priority.decide(dict(options(), document_extent="misc"), "grid", "agreement")
    result = priority.decide(options(grid="word test", gap="word test"), "original", "no_proposal")
    assert result["choices"]["local_first"] == "word test"


def test_fresh_reader_does_not_expose_origins_or_annotations(tmp_path, monkeypatch):
    path = tmp_path / "doc.png"
    Image.new("L", (100, 30), 255).save(path)
    raw = dict(pred="word test", at_limit=False)
    inputs = dict(baseline=raw, document_evidence=raw, paragraph_coverage=raw,
                  document_extent=dict(pred="word text", reason="agreement"),
                  printed_agreement=dict(pred="ward test", edits=[
                      dict(start=0, end=4, old="word", new="ward", box=[0, 0, 52, 28]),
                  ]))
    seen = []

    def predict(filename, row, key, cache):
        assert not torch.is_grad_enabled() and filename == path
        assert row == dict(task="text", source="unknown", quadrant="unknown", sample_id="crop")
        assert list(cache) == seen
        seen.append(key)
        return inputs[key]

    def greedy(batch, limit):
        assert len(batch) == 1 and batch[0].mode == "RGB" and limit == 48
        yield dict(pred="wa rd", truncated=False)

    monkeypatch.setattr(priority.paragraph_rows, "observe",
                        lambda *a, **kw: dict(survey={}, reason=None))
    ctx = SimpleNamespace(prepare=lambda images, name: images, greedy=greedy, encode=list,
                          tok=SimpleNamespace(decode=lambda ids, **kw: "".join(ids)))
    decoder = SimpleNamespace(adapter=None, decode=None, context=ctx, predict=predict)
    reader = SimpleNamespace(method="block_check", scope="paragraph", steps=list(inputs),
                             limit=128, zoom=dict(scale=1.4, area=10000), decoder=decoder)
    result = priority.read_block(reader, path)
    assert seen == list(inputs) and result["route"] == "grid"
    assert result["choices"]["block_check"] == "word text"
    assert result["choices"]["local_first"] == "ward test"
    reader.scope = "line"
    with pytest.raises(ValueError):
        priority.read_block(reader, path)


def test_disjoint_context_and_exact_coverage_of_page_annotations():
    strip = dict(crop_box=[10, 5, 90, 75], spans=[
        dict(bbox_crop=[2, 2, 30, 17], visible="ward", prior="word")
    ])
    labels = [((12, 7, 40, 22), "ward", "word")]
    assert refusal(strip, [[0, 0, 10, 30]], [], labels) == ""
    assert refusal(strip, [[0, 0, 11, 30]], [], labels) == "historic"
    assert refusal(strip, [], [[2, 4, 20, 25]], labels) == "kept"
    assert refusal(strip, [], [], labels * 2) == "other"
    assert refusal(strip, [], [], labels + [((85, 5, 95, 19), "mark", "park")]) == "other"
    strip["spans"][0]["bbox_crop"][0] = -1
    assert refusal(strip, [], [], labels) == "outside"


def test_score_overlap_is_separate_from_the_change_counts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import probe_spelling_priority as probe

    rows = [dict(sample_id=k, source="chaos_bench_block", group_id="page", task="text",
                 spans=[dict(visible="ward", prior="word")]) for k in "ab"]
    results = dict(a=priority.decide(options(), "grid", "agreement"),
                   b=priority.decide(options(grid="ward test"), "grid", "agreement"))
    pairs = {(r["reference"], r["method"]): r for r in probe.summarize(rows, results, None)}
    item = pairs["block_check", "local_first"]
    assert item["gap_overlap"] == 2 and item["changed"] == 1 and item["rescued"] == 1
    assert item["groups"] == 1 and item["visible"] == 2 and item["delta"] == 0.5
    with pytest.raises(ValueError):
        list(probe.summarize(rows[:1], results, None))
