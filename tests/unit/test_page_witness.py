from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_page_witness as witness


def check(level, same=.89, policy=witness.MAIN, measured=True):
    edit = dict(index=1, old="c", new="o")
    support = [dict(edit, peer=level, own=same, measured=measured)]
    fits = [dict(edit, face=0, scores=[[.87, .89], [.91, .93], [.975, .94], [.89, .93]])]
    return witness.select("ice", "ioe", support, fits, policy)


def test_exemplar_must_beat_the_old_letter_and_the_strict_cut():
    assert not check(.98) and not check(.99, .99)
    assert check(.981) and check(.981, policy="lower")
    assert not check(.985, policy="higher")
    assert not check(1., measured=False)
    with pytest.raises(ValueError):
        check(.94, policy="typo")


def test_cannot_add_an_extra_edit_or_override_uncontested_letters():
    e = dict(index=1, old="c", new="o")
    item = dict(e, measured=False)
    assert witness.select("ice", "ioe", [item], [e]) == [item]
    with pytest.raises(ValueError):
        witness.select("ice", "ioe", [item, item], [e])
    with pytest.raises(ValueError):
        witness.select("ice", "ioe", [dict(item, old="x")], [e])
