from pathlib import Path

import pytest


def utilities(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import build_line_recheck

    return build_line_recheck


def test_recheck_draw_ignores_protected_labels_and_history(monkeypatch):
    module = utilities(monkeypatch)
    labels = ["legible letters"] * (70 * 80)
    labels[52 * 80 : 68 * 80] = [None] * (16 * 80)
    used = set(range(75))
    for i in range(80, 156):
        labels[i] = "#"
    rows = module.draw(labels, used)
    assert rows == module.draw(labels, used)
    assert len(rows) == len(set(rows)) == 4 * (70 - 16)
    assert not used.intersection(rows)
    assert not any(52 <= i // 80 < 68 for i in rows)
    assert set(rows[4:8]) == set(range(156, 160))


def test_recheck_rejects_renamed_pixels(monkeypatch):
    module = utilities(monkeypatch)
    a = dict(sample_id="a", pixel_sha256="pixels")
    b = dict(a, sample_id="b")
    c = dict(a, pixel_sha256="other")
    for x in (b, c):
        with pytest.raises(ValueError, match="Repeated line"):
            module.verify([a], [x])
        with pytest.raises(ValueError, match="Repeated line"):
            module.verify([], [a, x])
