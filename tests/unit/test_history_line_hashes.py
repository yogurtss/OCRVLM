from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from score_region_lines import digest, line_digests, save


def test_use_existing_hashes_and_refuse_missing_unrelated_ones(tmp_path):
    rows = [dict(pixel_sha256="a")]
    assert line_digests(tmp_path, "test", rows, {}) == ["a"]
    with pytest.raises(ValueError):
        line_digests(tmp_path, "test", [{}], {})
    with pytest.raises(ValueError):
        line_digests(tmp_path, "vis_check", rows + [{}], {})


def test_require_original_pixel_receipt_and_exact_ids(tmp_path):
    directory = tmp_path / "history"
    plan = tmp_path / "cross-grid/plan.json"
    manifest = directory / "vis_check/manifest.jsonl"
    rows = [dict(sample_id="sample", image="line.png")]
    save(manifest, rows[0])
    case = dict(suite="vis_check", index=0, key="sample", path="line.png", pixels="pixel-digest")
    save(plan, dict(manifests=dict(vis_check=digest(manifest)), cases=[case]))
    save(plan.with_name("inputs.json"), dict(inputs={str(plan): digest(plan)}))
    log = {}
    assert line_digests(directory, "vis_check", rows, log) == ["pixel-digest"]
    assert len(log) == 2
    with pytest.raises(ValueError, match="identity"):
        line_digests(directory, "vis_check", [dict(rows[0], sample_id="other")], {})
    save(manifest, dict(rows[0], gt="changed"))
    with pytest.raises(ValueError, match="manifest"):
        line_digests(directory, "vis_check", rows, {})
    save(plan, {})
    with pytest.raises(ValueError, match="pixel plan"):
        line_digests(directory, "vis_check", rows, {})
