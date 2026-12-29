from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_mech.data.single_reader import pixel_hash


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import verify_frozen_reader
    return verify_frozen_reader


def test_replay_samples_changed_and_unmodified_without_referring_to_answers(replay):
    entries = [replay.Case(str(i), Path("x"), "abc", "A", "A" if i else "B")
               for i in range(15)]
    a = replay.select(entries)
    assert set(x.expected for x in a) == {"A", "B"}
    assert a == replay.select(entries[::-1])
    assert len(replay.select(entries[1:])) == 2
    with pytest.raises(ValueError, match="unique"):
        replay.select(entries + entries[:1])


def test_replay_counts_actual_drift_and_cross_checks_optional_recognizers(replay, tmp_path):
    image = Image.new("RGB", (32, 12), "white")
    path = tmp_path / "sample.png"
    image.save(path)
    case = replay.Case("safe", path, pixel_hash(image), "first", "second")
    data = dict(
        pred="first", original="first", scope="formula", method="document_guard",
        requested="review", pp6_configured=False, pp6_forwards=0,
    )
    reader = SimpleNamespace(read=lambda p: data if p == path else {})
    result = replay.check(reader, case)
    assert result == dict(expected_change=1, matching=0, matching_original=1, pp6_forwards=0)
    data["pp6_configured"] = True
    with pytest.raises(ValueError, match="extra reader"):
        replay.check(reader, case)
    image.putpixel((2, 1), (34, 20, 15))
    image.save(path)
    with pytest.raises(ValueError, match="image changed"):
        replay.check(reader, case)

def test_revised_reader_retains_word_auxiliary(replay, tmp_path):
    image = Image.new("RGB", (12, 14), "black")
    path = tmp_path / "word.png"
    image.save(path)
    case = replay.Case("word", path, pixel_hash(image), "test", "teat")
    data = dict(pred="teat", scope="word", method="gap_once", requested="revised",
                pp6_configured=True, pp6_forwards=1)
    reader = SimpleNamespace(read=lambda p: data)
    assert replay.check(reader, case, "revised")["matching"] == 1
    with pytest.raises(ValueError, match="Different deployed"):
        replay.check(reader, case, "review")
    data["pp6_configured"] = False
    with pytest.raises(ValueError, match="extra reader"):
        replay.check(reader, case, "revised")

def test_source_receipt_round_trips(replay, tmp_path):
    path = tmp_path/"inputs.json"
    sources = replay.dependencies()
    assert len(sources) == 7
    replay.save(path, dict(inputs=sources))
    assert replay.read(path)["inputs"] == sources
