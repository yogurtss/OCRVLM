"""Optional OmniDocBench 1.6 CDM on known pairs of formula crops.

Use an isolated renderer for trusted, locally reviewed data only. This module
does not attempt to sandbox TeX. No imported benchmark code is in the package.
"""

from __future__ import annotations

import importlib
import math
import os
import re
import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType

from ..config import digest, read
from .dataset_scores import compare
from .omni_upstream import POST16, PRE16, REVISIONS, _module

# Only standalone math and math environments are needed in these crop sets.
_MATH = frozenset(
    """
    Big Bigg Biggl Biggr Bigl Bigr Box Delta Gamma Lambda Omega Phi Pi Psi Rightarrow S
    Sigma Theta Upsilon Xi alpha angle approx arccos arcsin arctan ast bar because beta bf
    big bigg bigl bigr biggl biggr bigcap bigcup bigoplus bigotimes bigvee bigwedge binom
    boldsymbol bot boxed cal cap cases cdot cdots check chi circ cong cos cosh cot csc cup
    dagger ddagger ddot ddots deg delta det dfrac displaystyle div dot dots downarrow ell
    emptyset equiv epsilon eta exists exp forall frac gamma ge geq geqslant gg hat hbar
    iff iint iiint implies in infty int iota kappa lambda langle lbrace lbrack ldots le
    left leftarrow leftrightarrow leq leqslant lesssim lfloor lceil lim limits ll ln log
    longrightarrow mapsto mathbb mathbf mathcal mathfrak mathit mathop mathrel mathring
    mathrm mathscr mathsf mathtext mathtt max mid min mp mu nabla ne neq neg ni nolinebreak
    nolimits nonumber not notag notin nu odot oint omega operatorname oplus otimes over
    overbrace overline overrightarrow overset parallel partial perp phi pi pm prec preceq
    prime prod propto psi qquad quad rangle rbrace rbrack Re Im rfloor rceil rho right
    rightarrow rm scriptstyle scriptscriptstyle sec setminus sigma sim simeq sin sinh
    sqcup sqrt square stackrel star substack subset subseteq succ succeq sum sup supset
    supseteq tag tan tanh tau text textbf textcircled textit textrm textstyle tfrac
    therefore theta tilde times to top triangle underbrace underline underset uparrow
    upsilon varepsilon varphi varrho varsigma vartheta vec vee vert Vert vdots wedge
    widehat widetilde xi zeta xrightarrow xleftarrow eqno bm colon lor vphantom pmb coloneqq
    atop coth frown intop l Large mbox mod pmod varPi
    """.split()
)
_ENV = re.compile(
    r"\\(?:begin|end)\s*\{(?:[bpBvV]?matrix|array|subarray|aligned|split|gathered|cases|align\*?)\}"
)


def admissible(text):
    if len(text) > 4096 or "^^" in text or "\0" in text:
        return False
    commands = re.findall(r"\\\\|\\([a-zA-Z@]+)", _ENV.sub("", text))
    return _MATH.issuperset(c for c in commands if c)


def normalize(text, strip_tags, *, prediction=False):
    """Follow cal_metric.py's single-prediction path, without a best-of-two oracle."""
    text = str(text or "")
    if prediction:
        text = text.split("```latex")[-1].split("```")[0]
    text = text.strip().lstrip("$$").rstrip("$$").strip().lstrip("$").rstrip("$").strip()
    for start, end in ((r"\[", r"\]"), (r"\(", r"\)")):
        if text.startswith(start) and text.endswith(end):
            text = text[2:-2].strip()
    return strip_tags(text).strip()


def prepare_cdm(root: Path, lock: Path):
    """Fetch the official renderer separately and verify each downloaded source."""
    from urllib.request import urlopen

    for name, expected in read(lock).items():
        path = root / name
        version, source = name.split("/", 1)
        if version != "v16" or ".." in path.parts or source.startswith("/"):
            raise ValueError("Invalid upstream path")
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"Conflicting file at {path}")
            continue
        url = f"https://raw.githubusercontent.com/opendatalab/OmniDocBench/{REVISIONS[version]}"
        with urlopen(f"{url}/{source}", timeout=45) as response:
            content = response.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected upstream contents for {source}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(content)


def load_cdm(root: Path, lock: Path, upstream: Path):
    """Import exactly the pinned CDM tree, without the full evaluation framework."""
    hashes = read(lock)
    tree = root / "v16/src/metrics/cdm"
    files = {str(f.relative_to(root)) for f in tree.rglob("*.py")}
    expected = {name for name in hashes if name.startswith("v16/src/metrics/cdm/")}
    if not files or files != expected or any(digest(root / k) != h for k, h in hashes.items()):
        raise ValueError("Unexpected OmniDocBench CDM files")
    key = "src.core.preprocess.text_postprocess"
    prior = sys.modules.get(key)
    sys.modules[key] = _module(upstream, POST16)
    try:
        strip_tags = _module(upstream, PRE16).strip_formula_tags
    finally:
        if prior is None:
            sys.modules.pop(key)
        else:
            sys.modules[key] = prior
    package = "_omni_cdm_" + digest(lock)[:16]
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(tree.resolve())]
        sys.modules[package] = module
    render = importlib.import_module(package + ".cdm").cdm_metrics
    runtime = importlib.import_module(package + ".modules.texlive_env").describe_tex_runtime()
    return strip_tags, render, runtime


def init_renderer():
    """Disable shell escapes and absolute or parent paths in TeX, including in workers."""
    os.environ.update(shell_escape="f", openin_any="p", openout_any="p", MAGICK_THREAD_LIMIT="1")


def evaluate(pair, render, tmp):
    """Count failures as zero and keep an auditable reason, including for empty guesses."""
    gt, pred = pair
    if not gt or not pred:
        return {"f1": 0.0, "status": "empty_ref" if not gt else "empty_pred"}
    if not admissible(gt) or not admissible(pred):
        return {"f1": 0.0, "status": "filtered_ref" if not admissible(gt) else "filtered_pred"}
    try:
        data = render(gt, pred, tmp_dir=str(tmp))
    except Exception as exc:
        return {"f1": 0.0, "status": "error_" + type(exc).__name__}
    f1 = float(data["F1_score"])
    status = "ok"
    if not data["gt_tokens"]:
        status = "failed_ref"
    elif not data["pred_tokens"]:
        status = "failed_pred"
    if not 0 <= f1 <= 1 or (status != "ok" and f1):
        raise ValueError("CDM returned an inconsistent result")
    return dict(f1=f1, status=status, gt=data["gt_tokens"], pred=data["pred_tokens"], tp=data["tp"])


def summarize(dataset, groups, results):
    """Mean over fixed formula pairs with group-level confidence intervals."""
    if not groups or "baseline" not in results:
        raise ValueError("No formula pairs or missing baseline")

    def metric(rows):
        values = [float(row["f1"]) for row in rows]
        if any(not 0 <= v <= 1 for v in values):
            raise ValueError("Invalid F1")
        units = [(g, v, 1) for g, v in zip(groups, values, strict=True)]
        failures = [r["status"] for r in rows if r["status"] != "ok"]
        score = dict(
            dataset=dataset,
            metric="cdm",
            n=len(rows),
            groups=len(set(groups)),
            cdm=math.fsum(values) / len(values),
            failures=len(failures),
            empty=failures.count("empty_pred"),
            filtered=sum(s.startswith("filtered") for s in failures),
            render_errors=sum(s.startswith(("failed", "error")) for s in failures),
        )
        return score, values, units

    base = metric(results["baseline"])
    for method, rows in results.items():
        yield dict(method=method, **compare(base, metric(rows), interval=True))
