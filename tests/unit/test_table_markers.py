from pathlib import Path
import sys

from PIL import Image, ImageDraw
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_table_markers as table


def rendered(w):
    image = Image.new("L", (321, 81), 255)
    draw = ImageDraw.Draw(image)
    for x in range(4, 321, 78):
        draw.line((x, 4, x, 76), fill=0)
    for y in range(4, 77, 36):
        draw.line((4, y, 316, y), fill=0)
    for i, width in enumerate((20, w, w, 30)):
        x = 43+i*78-width//2
        draw.rectangle((x, 15, x+width-1, 28), fill=0)
    return image


def row(a, b):
    return "<fcel>排序<fcel>长度"+a+"公分"+b+"<fcel>宽度"+a+"公分"+b+"<fcel>总重量<nl><ecel><ecel><ecel><ecel><nl>"


@pytest.mark.parametrize("size,narrow", [(50, True), (60, False)])
@pytest.mark.parametrize("flip", [False, True])
def test_cjk_width_check_uses_unchanged_cells_and_accepts_both_directions(size, narrow, flip):
    a, b = row("(", ")"), row("（", "）")
    x, y = (b, a) if flip else (a, b)
    z = table.evaluate(rendered(size), x, y)
    assert len(z["markers"]) == 2
    assert all(len(v["evidence"]) == 2 for v in z["markers"])
    for key in ("combined", "fit", "stable"):
        assert z["predictions"][key] == (a if narrow else b)
    assert z["predictions"]["half"] == a
    assert z["predictions"]["full"] == b
    assert z["predictions"]["keep"] == x


def test_no_grid_no_width_decision_or_shape_change():
    a = row("(", ")")
    b = row("（", "）")
    img = Image.new("RGB", (100, 100), "white")
    z = table.evaluate(img, a, b)
    assert z["predictions"]["stable"] == b
    assert not any(v["evidence"] for v in z["markers"])
    assert not table.repeated(img, a, b+"<ecel><nl>")
    assert not table.repeated(img, a, b.replace("（", "(", 1).replace("）", ")", 1))


def test_repeated_symbol_keeps_an_unrelated_letter_edit_and_markup():
    a = "<table><tr><td>/a'b/</td><td>/c'd/</td></tr></table>"
    b = a.replace("'", "ˈ").replace("cˈd", "cˈe")
    img = Image.new("RGB", (100, 100), "white")
    result = table.evaluate(img, a, b)
    assert result["predictions"]["combined"] == b.replace("ˈ", "'")
    assert result["predictions"]["fit"] == b
    assert table.repeated(img, a, b.replace("<td>", '<td lang="ˈ">')) == []
    assert table.repeated(img, a, a.replace("'", "a")) == []
    assert table.repeated(img, a.replace("d/", "dˈ/"), b.replace("e/", "eˈ/")) == []


def test_one_cell_or_multiple_targets_is_ambiguous():
    a = "<fcel>A!B!<fcel>C!<nl>"
    b = a.replace("!", "！")
    assert table.markers(table.tr.layout(a), table.tr.layout(b))
    for other in (b.replace("C！", "C!"), b.replace("A！", "A?")):
        assert not table.markers(table.tr.layout(a), table.tr.layout(other))
