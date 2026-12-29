from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import compare_archived_decoders as archive


def test_archive_matches_order_task_and_exact_native_tokens():
    rows = [dict(source="s", quadrant="q", sample_id=str(i), task=t)
            for i, t in enumerate(["text", "formula", "table"])]
    reads = [dict(row, pred="sample", n_tokens=n) for row, n in zip(rows, (512, 1024, 4096))]
    first = archive.validated(rows, reads)
    assert archive.validated(rows, reads, first) == first
    for other in (reads[::-1], reads[:2], [dict(reads[0], n_tokens=513), *reads[1:]],
                  [dict(reads[0], source="other"), *reads[1:]], [reads[0], reads[0], reads[2]]):
        with pytest.raises(ValueError):
            archive.validated(rows, other)
    for name, val in (("n_tokens", 5), ("pred", "sample ")):
        with pytest.raises(ValueError):
            archive.validated(rows, [dict(reads[0], **{name: val}), *reads[1:]], first)


def test_snapshot_has_exactly_six_controls_and_greedy_for_two_paddles():
    assert archive.digest(archive.INDEX) == archive.PIN
    index = archive.read(archive.INDEX)
    assert len(index) == 14
    assert {f"{d}/{m}.jsonl" for d in archive.MODELS.values()
            for m in (*archive.DECODERS, "baseline")} == set(index)
