from pathlib import Path
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import read_table_width as width


def grid(n):
    image = Image.new("L", (201, 120), 255)
    draw = ImageDraw.Draw(image)
    for i in range(n+1):
        x = round(5+190*i/n)
        draw.line((x, 3, x, 116), 40, width=2)
    for y in (3, 60, 116):
        draw.line((5, y, 195, y), 40, width=2)
    return image


GOOD = "<fcel>A<fcel>B<fcel>C<nl><fcel>D<fcel>E<ecel><nl>"
EXCESS = GOOD.replace("<ecel>", "<fcel><ecel>")


def test_remove_only_one_empty_start_and_preserve_all_visible_and_empty_fields():
    for s in (EXCESS, " \n"+EXCESS+"\n", EXCESS.replace("E", "文 , ")):
        fixed = width.check(grid(3), s)
        assert fixed["status"] == "removed" and fixed["row"] == 1 and fixed["columns"] == 3
        assert fixed["pred"] == s.replace("<fcel><ecel>", "<ecel>")
        assert width.check(grid(3), fixed["pred"])["status"] == "unchanged"
    assert width.repair(EXCESS.replace("E", "!"))["candidate"] == GOOD.replace("E", "!")


def test_same_predictions_do_not_warrant_deletion_with_other_or_absent_columns():
    for screen in (grid(2), grid(4), Image.new("RGB", (250, 150), "white")):
        out = width.check(screen, EXCESS)
        assert out["pred"] == EXCESS and out["status"] == "no_grid"
    assert width.vertical_rules(Image.new("RGB", (12, 8))) == []


def test_structural_abstentions_do_not_shorten_valid_uneven_or_ambiguous_rows():
    for text in (
        GOOD,
        EXCESS.replace("A", "A<ecel>"),
        EXCESS.replace("E", "<ecel>"),
        EXCESS.replace("A", "A<lcel><fcel>X"),
        EXCESS.replace("<ecel>", " <ecel>"),
        EXCESS.replace("<ecel>", "text<ecel>"),
        EXCESS.replace("<ecel>", "<ecel>X"),
        EXCESS.removesuffix("<nl>"),
        EXCESS.replace("<fcel>A", "<ucel>"),
        "<table><tr><td>word</td></tr></table>",
    ):
        assert width.repair(text) is None
        assert width.check(grid(3), text)["pred"] == text


def test_already_present_valid_empty_cell_marker_on_another_row_is_preserved():
    text = "  <fcel>A<fcel><ecel><nl><fcel>D<fcel>E<fcel><ecel><nl>"
    assert width.check(grid(3), text)["pred"] == text.replace("E<fcel>", "E")
