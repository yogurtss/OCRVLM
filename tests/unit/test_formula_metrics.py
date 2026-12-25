"""Unit tests for canonicalized LaTeX formula metrics."""

from ocr_mech.metrics.formula_metrics import canonicalize_latex, formula_canon_cer, formula_canon_exact


def test_canonicalize_cosmetic_equivalences():
    gt = r"$$ \binom{n}{k} = \binom{n-1}{k} + \binom{n-1}{k-1}, $$"
    pred = r"\[\binom{n}{k}=\binom{n-1}{k}+\binom{n-1}{k-1},\]"
    assert formula_canon_exact(gt, pred)
    assert formula_canon_cer(gt, pred) == 0.0

    gt2 = r"$$ d \vec{\mathbf{s}} \times \hat{\mathbf{r}} = \left| d \vec{\mathbf{s}} \times \hat{\mathbf{r}} \right| $$"
    pred2 = r"\[ d\overrightarrow{\mathbf{s}} \times \hat{\mathbf{r}} = \big| d\overrightarrow{\mathbf{s}} \times \hat{\mathbf{r}} \big| \]"
    assert formula_canon_exact(gt2, pred2)

    assert formula_canon_exact(r"\[\boldsymbol{v} = \mathbf{A} \bm{x}\]", r"\[v = A x\]")


def test_canonicalize_preserves_real_math_errors():
    gt = r"\[ u^{2}(P_{x}) = \frac{1}{t^{2}} u^{2}(w) + \frac{w^{2}}{t^{4}} u^{2}(t) \]"
    pred_err = r"\[ u^{2}(P_{x}) = \frac{1}{t^{2}} u^{2}(w) + \frac{w^{2}}{t^{2}} u^{2}(t) \]"
    assert not formula_canon_exact(gt, pred_err)
    assert formula_canon_cer(gt, pred_err) > 0.0

    # Nested subscript vs flat subscript must remain distinct!
    assert canonicalize_latex(r"\[x_{i_{4}}\]") != canonicalize_latex(r"\[x_{i4}\]")
    assert not formula_canon_exact(r"\[x_{i_{4}}\]", r"\[x_{i4}\]")

    # Corrupted LaTeX command must remain distinct!
    assert not formula_canon_exact(r"\frac{\partial f}{\partial w}", r"\frac{\tilde{\theta} f}{\tilde{\theta} w}")


def test_oxr_inline_math():
    assert formula_canon_exact(r"$a_{2}+d_{2}$", r"\[a_2+d_2\]")
    assert not formula_canon_exact(r"$a_2", "a_2")
