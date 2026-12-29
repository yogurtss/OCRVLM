from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from ocr_mech.metrics import token_reuse as study

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_token_reuse as reader


class Toy:
    all_special_ids = []

    @staticmethod
    def encode(text, add_special_tokens=False):
        return [sum(ord(x)*256**i for i, x in enumerate(text[j:j+2])) for j in range(0, len(text), 2)]

    @staticmethod
    def decode(ids, skip_special_tokens=True):
        return "".join(chr(t % 256)+(chr(t//256) if t >= 256 else "") for t in ids)


def test_recode_moves_one_boundary_on_the_intended_side():
    tok = Toy()
    words = dict(O="mapped", X="maoped")
    frame = dict(before="A ", bridge=" line has ")
    for factor in study.FACTORS:
        p = study.design(tok, frame, words, factor)
        assert p["status"] == "ok"
        for mode in study.CUTS:
            first, second = [p["histories"][mode+h] for h in study.FORMS]
            assert [j for j, (x, y) in enumerate(zip(first, second, strict=True)) if x != y] == [p["slot"]]
            for q in study.CUTS:
                prompt = first+p["queries"][q]
                assert tok.decode(prompt+p["endings"][q]["X"]) == "A mapped line has maoped"
        assert (p["queries"]["A"] == p["queries"]["B"]) == (factor == "target")
        assert (p["endings"]["A"] == p["endings"]["B"]) == (factor == "cue")


def test_ineligible_strings_and_tampered_alignment():
    tok = Toy()
    assert study.recodings(tok, dict(O="tow", X="tov"), "target") is None
    assert study.recodings(tok, dict(O="tow", X="wow"), "cue") is None
    assert study.design(tok, dict(before="", bridge=" after "), dict(O="tow", X="wow"), "cue") == {
        "status": "boundary"}
    words = dict(O="mapped", X="maoped")
    p = study.recodings(tok, words, "target")
    p["forms"]["A"]["X"].append(10)
    with pytest.raises(ValueError, match="lengths"):
        study.verify(tok, words, "target", p)


def cache(level):
    keys = torch.full((1, 2, 5, 3), level)
    return SimpleNamespace(layers=[
        SimpleNamespace(keys=keys, values=keys+10),
        SimpleNamespace(conv_states=keys, recurrent_states=keys+1),
    ])


def test_key_value_only_one_slot_and_recipient_memory_isolated():
    src, dest = cache(1), cache(7)
    for operation in study.INTERVENTIONS:
        expected_slot = 3 if operation == "next" else 2
        copy = reader.transplant(src, dest, 2, operation)
        for name in ("keys", "values"):
            result = getattr(copy.layers[0], name)
            expected = getattr(dest.layers[0], name).clone()
            if operation in ("pair", "next") or operation+"s" == name:
                expected[:, :, expected_slot] = getattr(src.layers[0], name)[:, :, expected_slot]
            torch.testing.assert_close(result, expected)
        assert not torch.any(copy.layers[1].conv_states != 7)
        copy.layers[1].recurrent_states.zero_()
        assert torch.all(dest.layers[1].recurrent_states == 8)
        assert torch.all(dest.layers[0].keys == 7) and torch.all(src.layers[0].keys == 1)
    with pytest.raises(ValueError):
        reader.transplant(src, dest, 4, "next")


def outcomes(consistent):
    result = {}
    for code in study.FORMS:
        for part in ("", *study.INTERVENTIONS):
            acted = part in ("value", "pair")
            value = 1 if (code == "X") != acted else -1
            scores = torch.tensor([0., float(value), -10.]) if consistent else torch.tensor([0., 1., 10.])
            result[code+part] = reader.record(scores, dict(O=0, X=1))
    return result


def test_positive_interaction_and_exact_shapley_decomposition():
    matrices = {c: outcomes(c[0] == c[1]) for c in study.COMBINATIONS}
    cells = study.cell_table({case: dict(grid=[1, 1, 1], responses=matrices) for case in study.CASES})
    stats = study.contrasts(cells)
    for name in ("pair", "history", "value", "value_share", "value_minus_key"):
        assert stats[name+"_interaction"] == 2
    assert stats["greedy_interaction"] == 1
    assert stats["next_interaction"] == stats["key_share_interaction"] == stats["local_ink_interaction"] == 0
    assert stats["off_pair_different"] == 1 and stats["off_pair_same"] == 0


def test_all_images_and_both_readouts_are_required():
    f = {c: outcomes(True) for c in study.COMBINATIONS}
    cells = {s: dict(grid=[1, 2, 3], responses=deepcopy(f)) for s in study.CASES}
    cells["XX"]["grid"][1] = 1
    with pytest.raises(ValueError, match="image"):
        study.cell_table(cells)
    cells["XX"]["grid"][1] = 2
    del cells["OX"]["responses"]["BA"]
    with pytest.raises(ValueError, match="two-by-two"):
        study.cell_table(cells)
    with pytest.raises(ValueError):
        study.adjusted([], ("m",))
