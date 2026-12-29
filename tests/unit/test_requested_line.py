import numpy as np
import pytest
import torch
from PIL import Image

from ocr_mech.data.edge_pairs import WIDTH, LINE
from ocr_mech.experiments.requested_line import instruction_site, scenes
from ocr_mech.metrics.requested_line import classify, summarize


def test_instruction_difference_is_one_nonvisual_position():
    pair = torch.tensor([[0, 9, 9, 6, 7, 8], [0, 9, 9, 6, 3, 8]]).repeat(2, 1)
    batch = dict(input_ids=pair, attention_mask=torch.ones_like(pair))
    assert instruction_site(batch, 9) == 4
    pair[0, 3] += 1
    with pytest.raises(ValueError):
        instruction_site(batch, 9)


def test_images_match_under_row_exchange_and_selective_occlusion():
    one = Image.new("RGB", (WIDTH, LINE), "red")
    two = Image.new("RGB", (WIDTH, LINE), "black")
    ab, ba = scenes(one, two)
    for full, up, down in (ab, ba):
        assert np.array_equal(np.minimum(up, down), np.asarray(full))
        assert np.minimum(up, down).shape == (152, WIDTH, 3)
    assert np.array_equal(np.asarray(ab[0])[8:72], np.asarray(ba[0])[80:144])


def test_mixed_answers_do_not_count_as_correct_switching():
    a, b = "四字词语", "一二三四"
    pairs = [(dict(sample_id="a", gt=a), dict(sample_id="b", gt=b))]
    assert classify(a + b, a, b)["both"] == 1

    def read(t):
        return dict(pred=t, truncated=False)

    trials = {}
    for key, top, bottom in (("ab", a, b), ("ba", b, a)):
        good = dict(
            isolated=[read(top), read(bottom)],
            full=[read(top), read(bottom)],
            odds=[[4, 1], [1, 5]],
            start_matches=[True, True],
        )
        trials[key] = dict(zh=good, en=good, native=dict(good, full=[read(top + bottom)] * 2))
    out = list(summarize([dict(trials=trials, a="a", b="b", equal_start=False)], pairs, "m"))
    means = {(r["prompt"], r["scene"], r["metric"]): r["mean"] for r in out}
    assert means["en", "full", "switch"] == means["zh", "full", "requested"] == 1
    assert means["en", "full", "odds"] == 3.5
    assert means["native", "full", "requested"] == 0
    assert means["native", "isolated_minus_full", "requested"] == 1
    assert means["native", "full", "same"] == 1
