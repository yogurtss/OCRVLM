from types import SimpleNamespace

from PIL import Image
import pytest

from ocr_mech.interventions import block_check as method
from ocr_mech.metrics.block_check import summarize


class Reader:
    def __init__(self, reads):
        self.reads = iter(reads)
        self.tok = SimpleNamespace(decode=lambda ids, **kwargs: "".join(ids))

    def prepare(self, images, task):
        assert len(images) == 1 and task == "text"
        return images

    def greedy(self, batch, limit):
        assert limit == 48
        s = next(self.reads)
        yield dict(pred=s, truncated=s.endswith("#"))

    def encode(self, s):
        return list(s)


def sample():
    image = Image.new("RGB", (100, 30), "white")
    base = dict(pred="word test", at_limit=False)
    edited = dict(pred="ward test", edits=[
        dict(start=0, end=4, old="word", new="ward", box=[0, 0, 52, 28]),
    ])
    return image, base, edited


def verify(reads=("ward", "word", "w ard", "wa", "rd"), limit=128, controls=True):
    return method.inspect(Reader(reads), *sample(), limit=limit, controls=controls)


def decide(output, extent=None, parts=None):
    image, base, printed = sample()
    return method.choose(
        image, base, base, extent or dict(base, reason="original"), parts or base, printed,
        dict(survey={}, reason=None), output,
    )


def test_gap_support_must_equal_entire_spelling():
    checks = verify()
    results, route = decide(checks)
    assert results["spelling_gap"] == "ward test" and route == "gap"
    assert results["block_check"] == "ward test"
    assert results["spelling_padded"] == results["spelling_left"] == "word test"
    assert results["spelling_right"] == "word test"
    deploy = verify(["w ard"], controls=False)
    assert decide(deploy)[0]["block_check"] == results["block_check"]
    assert set(deploy["variants"]) == {"gap"}


@pytest.mark.parametrize("text", ("ward.", "ward#", "wa�d", "Word", "WARD", ""))
def test_rejects_extra_output_case_changes_and_nonmatches(text):
    outputs, route = decide(verify([text], controls=False))
    assert outputs["block_check"] == outputs["baseline"]
    assert outputs["block_no_gap"] == "ward test"
    assert route == "original"


def test_grid_replacement_does_not_inherit_partial_changes():
    extent = dict(pred="word plus text", reason="confirmed")
    proposals, route = decide(verify(), extent)
    assert route == "grid" and proposals["block_check"] == "word plus text"
    assert proposals["block_major"] == "ward test"
    proposals, _ = decide(verify(), dict(extent, reason="retry"))
    assert proposals["block_major"] == "word plus text"
    parts = dict(pred="word and a second part")
    assert decide(verify(), extent, parts)[1] == "parts"


def test_budget_and_stale_edit_rejected_before_inference():
    checks = verify(limit=9)
    assert checks["variants"]["gap"]["rejected_budget"]
    assert decide(checks)[1] == "original"
    image, base, edited = sample()
    edited["edits"][0]["old"] = "wordy"
    with pytest.raises(ValueError, match="stale"):
        method.inspect(None, image, base, edited, limit=128, controls=True)
    with pytest.raises(ValueError, match="Missing"):
        decide(dict(checks, records=[]))


def test_no_box_labels_in_inference_and_unchanged_blocks_kept_in_word_metric():
    row = dict(source="chaos_bench_block", group_id="page", task="text",
               spans=[dict(visible="ward", prior="word")])
    rows = [dict(row, sample_id=str(k)) for k in range(2)]
    checks = verify()
    image, base, printed = sample()
    rejected = dict(pred=base["pred"], edits=[])
    none = method.inspect(None, image, base, rejected, limit=100, controls=True)
    unmodified = method.choose(image, base, base, dict(base, reason="no_proposal"), base,
                               rejected, dict(survey={}, reason=None), none)
    cases = {"0": (*decide(checks), printed, checks), "1": (*unmodified, rejected, none)}
    results = list(summarize(rows, cases, None))
    main, = [r for r in results if r["reference"] == "baseline" and r["method"] == "block_check"]
    assert main["n"] == 2 and main["groups"] == 1
    assert main["visible_rate"] == 0.5 and main["prior_only"] == 1
    assert main["selected_gap"] == main["selected_original"] == main["gap_matches"] == 1
    assert main["padded_original"] == main["left_other"] == main["right_other"] == 1
