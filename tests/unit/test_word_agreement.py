from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ocr_mech.data.word_recheck import candidates
from ocr_mech.interventions import word_agreement as rule, word_literal


def read(text, truncated=False):
    return dict(pred=text, truncated=truncated)


@pytest.mark.parametrize("raw,aux", [("cat", "cut"), ("cat", "cart"), ("a-b", "a-c")])
def test_includes_old_edits_even_with_internal_punctuation(raw, aux):
    original = read(raw)
    assert all(rule.triggers(original, aux).values())
    for gap in (read(aux), read(aux, True), read(raw), read(""), read("�")):
        options = rule.decisions(original, aux, gap)
        expected = word_literal.decide(original, aux, gap)
        assert options["gap_once"] == options["letter_match"] == options["word_match"] == expected


@pytest.mark.parametrize("raw,aux", [("boot", "boaty"), ("PEN", "pen"), ("rest", "est")])
def test_more_than_one_change_still_needs_exact_confirmation(raw, aux):
    original = read(raw)
    assert rule.triggers(original, aux) == dict(gap_once=False, letter_match=True, word_match=True)
    assert rule.decisions(original, aux, read(" ".join(aux)))["letter_match"] == aux
    for gap in (read(aux + "s"), read(aux, True), read("")):
        options = rule.decisions(original, aux, gap)
        assert options["letter_no_gap"] == aux
        assert options["gap_once"] == options["letter_match"] == options["word_match"] == raw


@pytest.mark.parametrize("raw", ["", "a-b", "No.", "word1", "记号"])
def test_relaxing_character_types_is_diagnostic_only(raw):
    opts = rule.decisions(read(raw), "word", read("word"))
    assert opts["letter_match"] == opts["gap_once"] == raw
    assert opts["word_match"] == "word"


@pytest.mark.parametrize("raw,aux", [
    (read("broken", True), "repair"), (read("a�"), "aa"), (read("a b"), "ab"),
    (read("ab"), ""), (read("ab"), "a�"), (read("ab"), "3"), (read("ab"), "ä"),
])
def test_no_support_for_invalid_or_equal_proposals(raw, aux):
    assert not any(rule.triggers(raw, aux).values())
    opts = rule.decisions(raw, aux, None)
    assert opts["letter_match"] == opts["raw"]
    with pytest.raises(ValueError, match="selective"):
        rule.decisions(raw, aux, read(aux))


def test_reject_missing_observation():
    with pytest.raises(ValueError, match="selective"):
        rule.decisions(read("word"), "wrong", None)


@pytest.mark.parametrize("raw,aux,result,needed", [
    ("ori gin", "go od", "good", 1), ("origin.", "good", "origin.", 0), ("good", "good", "good", 0)
])
def test_no_extra_call_for_ineligible_word(monkeypatch, raw, aux, result, needed):
    image = object()
    calls = []

    def prepare(images, mode):
        assert images == [image] and mode == "text"
        return "input"

    def greedy(batch, limit):
        assert not torch.is_grad_enabled() and batch == "input" and limit == 32
        yield read(raw)

    def check(view):
        assert view is image
        calls.append("pp6")
        return (aux,)

    def third(context, view, *, limit):
        assert view is image and context is ctx and limit == 32 and not torch.is_grad_enabled()
        calls.append("gap")
        return read("good")

    ctx = SimpleNamespace(prepare=prepare, greedy=greedy)
    reader = SimpleNamespace(read=check)
    monkeypatch.setattr(word_literal, "read_gap", third)
    assert rule.transcribe(ctx, image, reader, limit=32) == result
    assert calls == ["pp6"] + ["gap"] * needed
    calls.clear()
    item = rule.observe(ctx, image, reader, limit=32)
    assert rule.decisions(**item)["letter_match"] == result
    assert calls == ["pp6"] + ["gap"] * int(rule.triggers(read(raw), "good")["word_match"])


def test_word_controls_deterministic_and_disjoint():
    def word(text, x):
        return dict(text=text, box=[x, 1, x + 12, 14])

    words = [word("Alpha", 0), word("Bravo", 20), word("Close", 30), word("Mixed.", 50),
             word("Other!", 70), word("Prior", 90), word("Tiny", 145), word("1234", 12),
             word("Wrong", 110), word("Right", 110), word("Last", 130)]
    before = [[100, 4, 108, 13], [129, 3, 131, 6]]
    out = list(candidates("A", (150, 20), words, before))
    assert out == list(candidates("A", (150, 20), list(reversed(words)), before))
    assert sorted(r[0] for r in out) == ["letters", "letters", "punctuation"]
    names = {r[2] for r in out}
    assert "Alpha" in names and len(names & {"Bravo", "Close"}) == 1
    assert len(names & {"Mixed.", "Other!"}) == 1
    assert ("letters", (0, 0, 14, 16), "Alpha") in out


def test_post_score_counts_history_drift_and_reads_separately(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from probe_word_agreement import score

    rows = [dict(kind="letters", gt="good", alternative="past", group_id="page"),
            dict(kind="punctuation", gt="end.", alternative=None, group_id="page")]
    items = [dict(raw=read("past"), auxiliary="good", gap=read("good")),
             dict(raw=read("end."), auxiliary="end", gap=read("end"))]
    prior = [dict(raw="past", pp6="best", gap_once="past"),
             dict(raw="end.", pp6="end", gap_once="end.")]
    reports = list(score(rows, items, prior))
    all_rows = {(r["reference"], r["method"]): r for r in reports if r["kind"] == "all"}
    best = all_rows["gap_once", "letter_match"]
    assert (best["rescued"], best["harmed"], best["groups"], best["exact"]) == (1, 0, 1, 2)
    assert (best["pp6_drift"], best["gap_once_drift"], best["raw_drift"]) == (1, 0, 0)
    assert (best["gap_once_reads"], best["letter_match_reads"], best["word_match_reads"]) == (0, 1, 2)
    assert all_rows["letter_match", "word_match"]["harmed"] == 1
    assert {r["kind"] for r in reports} == {"letters", "punctuation", "all"}
    with pytest.raises(ValueError, match="Incomplete"):
        list(score(rows, items, prior[:1]))
