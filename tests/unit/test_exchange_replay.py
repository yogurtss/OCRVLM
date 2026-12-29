from pathlib import Path

from PIL import Image
import pytest

from ocr_mech.metrics import exchange_replay as replay


def test_different_ids_need_not_be_different_text_or_ink():
    a = dict(pred="写。", ids=[1], truncated=False)
    b = dict(pred="写。", ids=[2, 3], truncated=False)
    marks = dict(own=1, alien=0)
    result = replay.differences(a, b, marks, marks)
    assert result["different_ids"] == 1 and result["different_text"] == 0
    assert result["both_own"] == 1 and result["different_source"] == 0
    b.update(pred="写！", truncated=True)
    result = replay.differences(a, b, marks, marks)
    assert result["different_text"] == result["different_limit"] == 1
    assert result["different_content"] == 0


def test_cutoff_applies_to_saved_matrix_not_only_short_answers():
    text = dict(pred="x", ids=list(range(160)), truncated=True)
    mask = dict(own=True, alien=False)
    readings = dict.fromkeys(["original", "swapped", "original_filtered"], text)
    arms = dict.fromkeys(["single", "api", "features", "batch"], readings)
    scores = {k: dict.fromkeys(v, mask) for k, v in arms.items()}
    old = dict(token_ids=list(range(161)), n_tokens=161)
    matrix = dict(original=old, original_filtered=old)
    got = replay.contrast(arms, scores, matrix)
    assert got["single_vs_matrix", "original"]["different_ids"] == 0
    old["n_tokens"] += 1
    with pytest.raises(ValueError, match="Incomplete"):
        replay.contrast(arms, scores, matrix)


def test_reuse_only_if_the_same_pixels_were_retained(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import replay_margin_exchange as task

    class Reader:
        def prepare(self, views, task):
            assert len(views) == 1 and task == "text"
            return views[0]

        def greedy(self, batch, limit):
            yield batch.getpixel((0, 0))

    monkeypatch.setattr(task.local_sites, "native", lambda ctx, batch, limit: batch.getpixel((0, 0)))
    names = ("original", "swapped", "reflected", "blank", "swapped_reflected",
             "original_filtered", "swapped_filtered")
    images = {k: Image.new("L", (12, 12), i) for i, k in enumerate(names)}
    flag = dict(original_masked=True, swapped_masked=False)
    with pytest.raises(ValueError, match="Unexpected"):
        task.generate(Reader(), images, flag, dict(swapped="prior"))
    images["swapped_filtered"] = images["swapped"].copy()
    result = task.generate(Reader(), images, flag, dict(swapped="prior"))
    assert result["extra"]["swapped_filtered"] == "prior"
    assert result["extra"]["original_filtered"] == 5
    assert result["api"] == dict(original=0, swapped=1)
