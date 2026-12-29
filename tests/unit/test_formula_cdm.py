from pathlib import Path

import pytest

from ocr_mech.metrics import formula_cdm as cdm


def test_equation_wrappers_and_one_prediction():
    def drop_tag(t):
        return t.replace(r"\tag{1}", "")

    assert cdm.normalize(r"\[a\tag{1}\]", drop_tag) == "a"
    fenced = "Header ```latex\n$$x + y$$\n```other"
    assert cdm.normalize(fenced, drop_tag, prediction=True) == "x + y"
    assert cdm.normalize(r"\(\text{变量}\)", drop_tag) == r"\text{变量}"


def test_fixed_denominator_and_direction():
    def data(*values):
        return [{"status": "ok" if v else "failed_pred", "f1": v} for v in values]

    reports = list(
        cdm.summarize(
            "test", ["a", "a", "b", "c"], {"baseline": data(1, 0.7, 0, 1), "test": data(0, 1, 0, 1)}
        )
    )
    r = reports[-1]
    assert r["n"] == 4 and r["cdm"] == 0.5 and r["groups"] == 3
    assert r["failures"] == 2 and r["render_errors"] == 2
    assert r["delta"] == pytest.approx(-0.175)
    assert (r["wins"], r["losses"], r["harmed"], r["rescued"]) == (1, 1, 1, 1)
    with pytest.raises(ValueError):
        list(cdm.summarize("test", ["a", "b"], {"baseline": data(1)}))


def test_ordinary_math_in_historical_crops():
    assert cdm.admissible(r"\sum_{\delta=n \atop \delta \equiv m \pmod{p}}\coth(x)")
    assert cdm.admissible(r"\intop_0^1 \varPi \mod p \mbox{to} \frown \Large \l")
    assert not cdm.admissible(r"\qquada")
    assert not cdm.admissible(r"\mbox{\input{file}}")


def test_restrictions_and_zero_fallback(monkeypatch):
    def broken(*args, **kwargs):
        raise ArithmeticError

    for t in ("shell_escape", "openout_any", "openin_any", "MAGICK_THREAD_LIMIT"):
        monkeypatch.setenv(t, "t")
    cdm.init_renderer()
    assert cdm.os.environ["shell_escape"] == "f"
    assert cdm.os.environ["openin_any"] == cdm.os.environ["openout_any"] == "p"
    assert cdm.admissible(r"\begin{matrix}\frac{x}{y} & \sum_i z\\ x & 3\end{matrix}")
    assert cdm.admissible(r"\\a>0")
    assert not cdm.admissible(r"\\\input{x}")
    for formula in (r"\input{x}", r"\def\a{b}", r"\begin{filecontents}", "^^", r"\openout"):
        assert cdm.evaluate(("x", formula), broken, ".")["status"] == "filtered_pred"
    assert cdm.evaluate(("x", ""), broken, ".")["status"] == "empty_pred"
    assert cdm.evaluate(("x", "y"), broken, ".") == {"status": "error_ArithmeticError", "f1": 0.0}
    with pytest.raises(ValueError):
        cdm.load_cdm(Path("absent"), Path("configs/datasets/omni_cdm.lock.json"), Path("."))
