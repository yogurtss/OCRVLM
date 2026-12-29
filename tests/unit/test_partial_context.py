from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from ocr_mech.metrics import partial_context as match

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_partial_context as trial
import read_partial_context as reader


class Letters:
    @staticmethod
    def encode(text, **_):
        return list(map(ord, text))

    @staticmethod
    def decode(ids, **_):
        return "".join(map(chr, ids))


def blocks():
    x = np.full((36, 84, 3), 255, dtype=np.uint8)
    for i, j in product(range(2), range(4)):
        x[i*18+3:i*18+14, j*20+2:j*20+15] = [5, i+20, j]
    return Image.fromarray(x)


def test_partition_never_duplicates_moves_or_erases_source_strokes_across_readings():
    im = blocks()
    boxes = reader.tiles(im)
    assert len(boxes) == 8 and boxes[0] == (0, 0, 18, 17)
    assert reader.tiles(im.crop((0, 0, 18, 17))) == []
    for k in match.SPLITS:
        parts = reader.partitions(im, boxes, k)
        assert all(p.size == im.size for p in parts)
        assert len(parts) == (3 if k == "thirds" else 2)
        assert np.array_equal(sum(255-np.asarray(p, dtype=int) for p in parts), 255-np.asarray(im))
        if k == "alternate":
            assert [parts[0].getpixel((4+20*i, 10)) for i in range(2)] == [(5, 20, 0), (255, 255, 255)]
    spans = [dict(bbox_crop=[1, 2, 16, 15]), dict(bbox_crop=[0, 0, 84, 36])]
    kept = trial.preserved(im, boxes, spans)
    assert kept == {(name, 0): 0 for name in match.SPLITS}


def test_all_best_alignments_by_exhaustive_enumeration():
    labels = ("coal", "Coat", "coat", "cold", "coat", "8")
    for n in (3, 6):
        for part in product(("coat", "coal", "8", "x"), repeat=3):
            all_pairs = []
            for size in range(4):
                for left in combinations(range(n), size):
                    for right in combinations(range(3), size):
                        mapping = dict(zip(left, right))
                        weights = [match.similarity(labels[i], part[j]) for i, j in mapping.items()]
                        if all(weights):
                            all_pairs.append((sum(weights), mapping))
            best = max(v for v, _ in all_pairs)
            out = list(match.possibilities(" ".join(labels[:n]), " ".join(part)))
            assert len(out) == n
            for i, (token, choices, optional, _) in enumerate(out):
                assert token[0] == labels[i]
                options = {record.get(i) for score, record in all_pairs if score == best}
                assert set(choices) == options - {None} and optional == (None in options)


def test_unique_pair_and_internal_letter_must_be_supported_by_just_one_view():
    a = "Some long page goes outside"
    assert match.candidates(a, ["Some pAge outside", "long goes"]) == []
    assert match.candidates(a, ["Some pagc outside", "long goes"]) == []
    assert match.candidates(a, ["Some poge outside", "long page goes"]) == []
    assert match.candidates("page page", ["poge", "else"]) == []
    records = match.candidates(a, ["Some poge outside", "long goes"])
    assert records == [dict(start=10, end=14, old="page", new="poge")]


def test_decline_whole_if_input_unusable_or_budget_reached():
    original = "Some long page goes outside"
    forms = {"alternate": ["Some poge outside", "long goes"], "thirds": ["Some", "long outside", "page goes"]}
    views = {name: [dict(pred=s, capped=False) for s in texts] for name, texts in forms.items()}
    def run(name, limit):
        return match.reconcile(original, views, Letters(), limit, name)

    assert run("alternate", 512)["pred"] == original.replace("page", "poge")
    assert run("confirmed", 512)["pred"] == original
    assert run("alternate", len(original))["status"] == "invalid_output"
    assert run("contiguous", 512)["status"] == "inactive"
    views["alternate"][1]["capped"] = True
    assert run("alternate", 512)["status"] == "invalid_part"
    views["alternate"].pop()
    with pytest.raises(ValueError):
        run("alternate", 512)


def test_equal_aggregate_reading_budget_and_end_to_end_comparisons():
    full = "Some long page goes outside"
    example = dict(source="chaos_bench_block", group_id="d", sample_id="k", task="text",
                   spans=[dict(visible="poge", prior="page")])
    outcome = dict(pred=full, edits=[], status="unchanged")
    fields = {k: outcome for k in match.METHODS}
    fields["alternate"] = dict(pred=full.replace("page", "poge"), edits=[{}], status="edited")
    obs = dict(original=dict(pred=full, tokens=7), decisions=fields, views={
        k: [dict(capped=False, tokens=4)] * (3 if k == "thirds" else 2) for k in match.SPLITS
    })
    rows = list(trial.summarize("model", [example], {"k": obs}, None))
    assert len(rows) == 6
    check, = [x for x in rows if x["reference"] == "contiguous"]
    assert check["changed"] == check["wins"] == check["restored_hits"] == 1
    assert check["before"] == 0 and check["score"] == 1 and check["extra_reads"] == 2
