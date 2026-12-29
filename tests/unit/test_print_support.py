from types import SimpleNamespace

import pytest
from PIL import Image

from ocr_mech.metrics import print_support as study


def obs(beta=.6, noise=.2, own=.2, peer=.9, original=.85, alternative=.92):
    return dict(measured=True, own=own, peer=peer, original=original, alternative=alternative,
                residual=dict(beta=beta, energy=1., signal=beta, pixels=noise, columns=noise, rows=noise))


def test_peer_can_be_absent_but_two_consistent_visual_tests_can_pass():
    assert study.compare(obs(beta=.8, own=0., peer=0.))
    assert not study.compare(obs(beta=2/3, own=0., peer=0.))
    assert not study.compare(obs(beta=.8, own=.99, original=.93))
    assert not study.compare(obs(beta=.9, peer=0., noise=.9))


def test_external_witness_needs_some_independent_support():
    assert study.compare(obs(beta=.1))
    assert study.compare(obs(original=.98))
    assert not study.compare(obs(beta=.2, original=.98))
    assert study.compare(obs(beta=.2, original=.98), "weak")
    assert not study.compare(obs(beta=.2), "inverted")
    assert not study.compare(obs(beta=.2, peer=.2))


def test_zero_measurements_are_explicit():
    engine = SimpleNamespace(align=SimpleNamespace(estimate=lambda pixels, text: None))
    image = Image.new("RGB", (8, 8), "white")
    assert not study.evidence(None, "word", "word", None)
    x = study.evidence(image, "notes", "nates", engine)
    assert x == [dict(index=1, old="o", new="a", measured=False)]
    assert study.select("notes", "nates", x) == x
    assert not study.select("notes", "nates", x, "strict")


def test_no_new_letters_or_shifted_indices():
    letters = study.edits("boat", "goat")
    bad = [[], letters*2, [dict(letters[0], new="c")]]
    for notes in bad:
        with pytest.raises(ValueError):
            study.select("boat", "goat", notes)
    with pytest.raises(ValueError):
        study.edits("boat", "boats")
    with pytest.raises(ValueError):
        study.edits("book", "Book")
    with pytest.raises(ValueError):
        study.select("x", "x", [], "wrong")


def test_alternatives_never_choose_an_unproposed_character():
    notes = [dict(t, **details) for t, details in zip(study.edits("teal", "seam"),
                                                     [obs(), obs(peer=.1)], strict=True)]
    for rule in study.METHODS:
        for item in study.select("teal", "seam", notes, rule):
            assert item in notes
    assert study.select("teal", "seam", notes) == notes[:1]
