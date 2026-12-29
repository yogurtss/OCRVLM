from pathlib import Path
import sys

import pytest

from ocr_mech.report import checked_table as tables

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import summarize_checked as cli


def paragraph():
    base = dict(cohort="mini", dataset="Synthetic control", model="paddle18", scope="paragraph",
                protocol="local_crop", task="text", metric="cer", chars="333", n="24",
                groups="8", spans="", pages="", direction="down")
    arms = {"baseline": .2, "review": .16, "block_check": .17, "spaced_check": .1, "checked": .11}

    def reading(method):
        value = arms[method]
        return dict(base, method=method, reference="baseline", cer=value, delta=value - .2,
                    ci_low=-.2, ci_high=.02, wins="7", losses="1", changed="8", rescued="1", harmed="1")

    old = [reading(k) for k in arms if k != "checked"]
    new = [reading(k) for k in ("baseline", "spaced_check", "checked")]
    return dict(base, baseline=.2, review=.16, revised=.17, previous=.18), old, new


def test_only_the_fixed_choice_is_reported_even_when_the_intermediate_is_better():
    r, old, new = paragraph()
    previous = {tables.key(r): r}
    result, = tables.paragraphs(previous, old, new)
    assert result["score"] == .11 and result["spaced"] == .1
    assert result["previous"] == .18 and result["gain"] == pytest.approx(.09)
    direct = dict(result, p_holm=.023)
    assert tables._merge_direct(result, direct, "mini")["execution"] == "direct_full"
    dev = tables._merge_direct(result, dict(direct, n="48"), "mini_dev")
    assert dev["previous"] == dev["revised"] == dev["review"] == ""
    assert dev["score"] == .11 and dev["groups"] == "8"
    with pytest.raises(ValueError, match="sample size"):
        tables._merge_direct(result, direct, "mini_dev")
    with pytest.raises(ValueError, match="changed"):
        tables._merge_direct(result, dict(direct, baseline=.3), "mini")
    with pytest.raises(ValueError, match="Mismatch"):
        tables._merge_direct(result, dict(direct, ci_low=-.31), "mini")
    with pytest.raises(ValueError, match="statistics"):
        tables._merge_direct(result, dict(direct, gain=-.09), "mini")


def test_intermediate_endpoints_and_denominators_must_match():
    r, old, new = paragraph()
    previous = {tables.key(r): r}
    for field, wrong in [("groups", "12"), ("n", "23"), ("metric", "ar"), ("chars", "340"),
                         ("losses", "18"), ("harmed", "2"), ("delta", 2), ("ci_high", -1)]:
        with pytest.raises(ValueError):
            list(tables.paragraphs(previous, old, [*new[:-1], dict(new[-1], **{field: wrong})]))
    with pytest.raises(ValueError, match="Two-pass"):
        list(tables.paragraphs(previous, old, [new[0], dict(new[1], cer=.15, delta=-.05), new[2]]))
    with pytest.raises(ValueError, match="Duplicate"):
        list(tables.paragraphs(previous, old + [old[1]], new))
    with pytest.raises(ValueError, match="Missing"):
        list(tables.paragraphs(previous, old[:-1], new))
    with pytest.raises(ValueError, match="coverage"):
        list(tables.paragraphs({}, old, new))
    with pytest.raises(ValueError, match="Historical"):
        list(tables.paragraphs({tables.key(r): dict(r, revised=.15)}, old, new))


def test_three_readers_are_required_and_inputs_cannot_be_overwritten(tmp_path):
    r, _, _ = paragraph()
    with pytest.raises(ValueError, match="reader"):
        tables.render([r])
    with pytest.raises(ValueError, match="Repeated"):
        tables.render([r, r])
    paths = [tmp_path / (name + ".csv") for name in cli.SOURCES]
    for p in paths:
        p.write_text("test")
    with pytest.raises(ValueError, match="destination"):
        cli.summarize(paths, paths[-1])
    assert all(p.read_text() == "test" for p in paths)
