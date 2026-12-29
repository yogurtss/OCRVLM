import pytest

from ocr_mech.metrics import ocr_notation as notation


def test_braces_keep_scope_and_units():
    s = r"\vec { \bf B } + T_{\rm w} + {\bf 2}0"
    clean = r"\vec {\mathbf{B}} + T_{\mathrm{w}} + {\mathbf{2}}0"
    assert notation.formula(s) == clean
    assert notation.formula(clean) == clean
    assert notation.formula(r"\text{a {\bf c}}+{\bf y}") == r"\text{a {\bf c}}+{\mathbf{y}}"


@pytest.mark.parametrize("text", [
    r"\text{\bf K}", r"\mbox{a {\bf y}}", r"\operatorname { \rm F }",
    r"{\bf a + b}", r"{\bf \theta}", r"\bf a", r"\{\bf K\}",
    r"{\bf K}}", r"{\bf K} % test", r"\verb|{\bf A}|", r"{\bfa}",
])
def test_leave_ambiguous_formulae_alone(text):
    assert notation.formula(text) == text


def test_inline_preserves_glyphs_and_does_not_flatten():
    text = "θ₁₂, H₂O, m², A¹³, 10³, 字₂, θ12"
    v = "θ_{12}, H_{2}O, m^{2}, A^{13}, 10³, 字₂, θ12"
    assert notation.inline(text) == notation.inline(v) == v
    assert notation.inline("x_2 o₂") == "x_2 o_{2}"


def test_retention_is_a_separate_decision():
    out = notation.variants("text", "P_{x} + y₂", "Px + y2")
    assert out["review_format"] == "Px + y2"
    assert out["retain"] == out["native_format"] == "P_{x} + y_{2}"
    assert notation.retain("P_{z} + y₂", "Px + y2") == "Px + y2"
    assert notation.retain("P_{x}", "P^{x}") == "P^{x}"
    assert "retain" not in notation.variants("formula", "P_{x}", "Px")
    with pytest.raises(ValueError):
        notation.variants("table", "x", "y")
