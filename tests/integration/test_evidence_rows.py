import importlib
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image

from ocr_mech.config import digest
from ocr_mech.data.edge_validation import validation_pairs
from ocr_mech.data.server import read_rows, write_rows


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts"))
    return importlib.import_module("build_evidence_holdout")


def test_block_and_passage_exclusion_are_enforced(builder):
    labels = ["共同片段用于查重样本" + str(i) for i in range(80 * 4)]
    labels[3] = "短文本"
    for i in range(4):
        labels[i * 80 + 1] = "没有历史重叠的手写行" + str(i)
    forbidden = builder.grams(builder.content(labels[0]))
    chosen = builder.casia_indices(labels, forbidden, {1}, n=3)
    assert set(chosen) == {1, 161, 241}
    with pytest.raises(ValueError, match="Only 3"):
        builder.casia_indices(labels, forbidden, {1}, n=4)


def row(tmp_path, i):
    image = Image.new("RGB", (600, 40), (200 + i, 200, 220))
    name = f"{i}.png"
    image.save(tmp_path / name)
    return dict(
        sample_id=str(i),
        group_id=f"g{i // 2}",
        image=name,
        source="casia_hwdb2",
        task="text",
        quadrant="Q3_degraded_normal",
        gt="placeholder",
        pixel_sha256=sha256(image.tobytes()).hexdigest(),
    )


def test_both_manifests_checked_before_any_destination_changes(tmp_path, builder):
    data = {"a": [row(tmp_path, 1)], "b": [row(tmp_path, 2)]}
    hashes = builder.publish_manifests(tmp_path, data, None)
    root = tmp_path / "evidence_lines"
    with pytest.raises(ValueError, match="Unexpected"):
        builder.publish_manifests(tmp_path, data, dict(hashes, b="0" * 64))
    assert all(digest(root / f"{name}.jsonl") == sha for name, sha in hashes.items())
    data["b"][0]["gt"] = "change"
    with pytest.raises(ValueError, match="overwrite"):
        builder.publish_manifests(tmp_path, data, None)
    assert digest(root / "b.jsonl") == hashes["b"]


def test_pairing_uses_disjoint_groups_and_is_independent_of_labels(tmp_path):
    rows = [row(tmp_path, i) for i in range(8)]
    path = tmp_path / "evidence_lines" / "hwdb_followup.jsonl"

    def choose():
        write_rows(path, rows)
        lock = dict(manifests=dict(hwdb_followup=digest(path)))
        pairs = validation_pairs(tmp_path, lock, 2)
        assert len({r["group_id"] for pair in pairs for r in pair}) == 4
        return [r["sample_id"] for pair in pairs for r in pair]

    first = choose()
    for r in rows:
        r.pop("gt")
    assert first == choose()
    assert len(read_rows(path)) == len(rows)
    with pytest.raises(ValueError, match="Wrong follow-up"):
        validation_pairs(tmp_path, {"manifests": {"hwdb_followup": "wrong"}}, 2)


def test_transfer_is_disjoint_and_excludes_reserved_rows_before_text_use(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts"))
    mod = importlib.import_module("build_line_transfer")
    labels = ["新年天气特别晴朗大家出门玩耍" + str(i) for i in range(240)]
    labels[80:160] = [None] * 80
    labels[3] = "这行内容不用参与前面的重复检测"
    main, extra = mod.two_samples(labels, {1}, {0, 1}, mod.grams(mod.content(labels[2])), 2)
    assert len(main) == 4 and set(main).isdisjoint(extra)
    assert all(i not in (0, 1) and i // 80 != 1 for i in main + extra)
    assert 3 in main + extra and all(i == 3 for i in extra)
