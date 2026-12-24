"""Unit tests for mitigation helper logic."""

from ocr_mech.experiments.mitigation import _cer, _is_multichar_word


def test_is_multichar_word():
    assert _is_multichar_word("人工智能") is True
    assert _is_multichar_word("发展") is True
    assert _is_multichar_word("发") is False
    assert _is_multichar_word("Performance") is True
    assert _is_multichar_word("the") is False
    assert _is_multichar_word("<fcel>") is False
    assert _is_multichar_word("12345") is False
    assert _is_multichar_word("") is False


def test_cer_computation():
    assert _cer("人工智能", "人工智能", is_zh=True) == 0.0
    assert _cer("人工智能", "人工能智", is_zh=True) == 0.5
    assert _cer("hello world", "hello   world", is_zh=False) == 0.0
