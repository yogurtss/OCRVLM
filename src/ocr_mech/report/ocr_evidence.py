"""Evidence plots from aggregate paired measurements, with no embedded samples."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

MODELS = {
    "paddle18": ("PaddleOCR-VL-1.8", "#006199", "o"),
    "paddle16": ("PaddleOCR-VL-1.6", "#BD4D0A", "s"),
    "ovis": ("OvisOCR3", "#08785B", "^"),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#A7B0BA",
    "axes.titlepad": 10,
    "axes.labelpad": 5,
    "axes.labelcolor": "#233345",
    "text.color": "#172A3E",
    "xtick.color": "#31465A",
    "ytick.color": "#31465A",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.axisbelow": True,
    "lines.linewidth": 1.25,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "ocr-mech-evidence",
}


def index(path, keys):
    out = {}
    with Path(path).open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            if key in out:
                raise ValueError(f"Repeated aggregate {key}")
            out[key] = row
    if not out:
        raise ValueError("Empty aggregate")
    return out


def _ci(r):
    return np.array([float(r[k]) for k in ("mean", "low", "high")])


def _mark(ax, pos, values, model):
    y, lo, hi = values
    _, color, marker = MODELS[model]
    ax.plot([lo, hi], [pos, pos], color=color, lw=1.3, solid_capstyle="round")
    ax.plot(y, pos, marker=marker, markersize=4.4, color=color, mec="white", mew=0.35)


def _forest(ax):
    ax.grid(axis="x", color="#E2E8ED", lw=0.65)
    ax.axvline(0, color="#687582", lw=0.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 4, 5, 10], min_n_ticks=3))


def _legend(fig):
    symbols = [
        Line2D([], [], marker=marker, label=name, color=color, markersize=4)
        for name, color, marker in MODELS.values()
    ]
    fig.legend(
        handles=symbols,
        loc="upper center",
        ncols=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        handletextpad=0.6,
        columnspacing=2.5,
    )


def stopping_figure(stops, routes):
    obs = index(stops, ("model", "test"))
    cache = index(routes, ("model", "view", "test"))
    if len({a["n"] for a in [*obs.values(), *cache.values()]}) != 1:
        raise ValueError("Use matching cohorts for both panels")
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(9.25, 3.20), gridspec_kw={"width_ratios": [1.2, 0.90, 1.10]}
    )
    fig.subplots_adjust(wspace=0.64, left=0.073, right=0.985, bottom=0.19, top=0.74)
    names = ("clean", "quarter", "half", "three_quarters", "full")
    for j, model in enumerate(MODELS):
        _, color, marker = MODELS[model]
        y, low, high = np.stack([_ci(obs[model, k]) for k in names]).T
        x = np.arange(5) * 25
        a.plot(x + (j - 1) * 1.45, y, color=color, marker=marker, ms=4, mec="white", mew=0.35)
        a.vlines(x + (j - 1) * 1.45, low, high, color=color, linewidth=0.9)
        for i, key in enumerate(("flip", "reverse")):
            _mark(b, 1 - i - (j - 1) * 0.21, _ci(cache[model, "order", key]), model)
        for i, key in enumerate(("image", "prompt", "history", "memory")):
            if key != "memory" or model == "ovis":
                _mark(c, 3 - i - (j - 1) * 0.235, _ci(cache[model, "three_quarters", key]), model)
    a.set_title("(a)  Clipping a lower line", loc="left")
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("Neighbor visible (%)")
    a.set_ylabel("Change in stop log odds")
    a.grid(axis="y", color="#E2E8ED", lw=0.65)
    a.axhline(0, color="#687582", lw=0.8)
    b.set_title("(b)  Stroke controls", loc="left")
    b.set_yticks([1, 0], ["Flip within\nblocks", "Reverse\nblocks"])
    b.set_ylim(-0.45, 1.45)
    b.set_xlabel("Change in stop log odds")
    c.set_title("(c)  Restoring clean state", loc="left")
    c.set_yticks([3, 2, 1, 0], ["Image", "Prompt", "Answer", "Recurrent*"])
    c.set_ylim(-0.58, 3.55)
    c.set_xlabel("Mean marginal contribution")
    for ax in (b, c):
        _forest(ax)
    _legend(fig)
    return fig


def position_figure(first, second, natural):
    """Keep the direction of physical masking fixed, reversing previously oriented EOS CIs."""
    paired = [index(path, ("model", "history", "test", "condition")) for path in (first, second)]
    real = index(natural, ("model", "suite", "query", "test"))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.3, 3.65))
    fig.subplots_adjust(wspace=0.10, left=0.222, right=0.982, bottom=0.18, top=0.78)
    positions = (4.25, 3.25, 2, 1, 0)
    labels = ["Controlled A", "Controlled B", "Registered A", "Registered B", "Low overlap"]
    keys = ("hwdb_followup", "hwdb_test8", "hwdb_passage")
    for ax, query, title in zip(
        axes,
        ("start", "end"),
        ("(a)  First target token", "(b)  End of transcription"),
        strict=True,
    ):
        _forest(ax)
        ax.axhspan(2.73, 4.8, color="#F0F5F9", zorder=-2)
        ax.set_xlim(-18.5, 25.5)
        ax.set_xticks([-15, -10, -5, 0, 5, 10, 15, 20, 25])
        ax.set_ylim(-0.53, 4.8)
        ax.set_xlabel("Change in log odds")
        ax.set_title(title, loc="left")
        sizes = [set() for _ in positions]
        for j, model in enumerate(MODELS):
            items = [a[model, "annotated", query, "contrast"] for a in paired]
            items += [real[model, s, query, "contrast"] for s in keys]
            for i, row in enumerate(items):
                sizes[i].add(int(row["n"]))
                values = _ci(row)
                if query == "end":
                    values = -values[[0, 2, 1]]
                _mark(ax, positions[i] - (j - 1) * 0.215, values, model)
        if any(len(s) != 1 for s in sizes):
            raise ValueError("Different samples in a position comparison")
        names = [f"{k}  ({v.pop()})" for k, v in zip(labels, sizes, strict=True)]
        if query == "start":
            axes[0].set_yticks(positions, names)
        elif names != [label.get_text() for label in axes[0].get_yticklabels()]:
            raise ValueError("Mismatched endpoint samples")
    _legend(fig)
    return fig


def _improvement(row):
    # Only the plot orients values to benefit. The CSV keeps the dataset convention.
    delta, lo, hi = (float(row[k]) * 100 for k in ("delta", "ci_low", "ci_high"))
    if row["metric"] == "cer":
        return -delta, -hi, -lo
    if row["metric"] != "ar":
        raise ValueError("Expected CER or AR")
    return delta, lo, hi


def accuracy_figure(path, cohort, systems):
    data = index(path, ("cohort", "model", "dataset", "reference", "method"))
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.35))
    fig.subplots_adjust(wspace=0.53, left=0.167, right=0.98, bottom=0.18, top=0.75)
    for ax, (ds, title, metric) in zip(
        axes,
        (
            ("VisCGEC", "(a)  VisCGEC", "CER decrease"),
            ("CASIA-HWDB2-line", "(b)  CASIA-HWDB2", "AR increase"),
        ),
        strict=True,
    ):
        _forest(ax)
        sample_sizes = set()
        for i, method in enumerate(systems):
            for j, model in enumerate(MODELS):
                row = data[cohort, model, ds, "baseline", method]
                sample_sizes.add(int(row["n"]))
                _mark(ax, -i - (j - 1) * 0.22, _improvement(row), model)
        if len(sample_sizes) != 1:
            raise ValueError("Mismatched sample sizes")
        ax.set_title(f"{title}  ·  {sample_sizes.pop()} lines", loc="left")
        ax.set_yticks(-np.arange(len(systems)), list(systems.values()))
        ax.set_ylim(0.48 - len(systems), 0.51)
        ax.set_xlabel(metric + " (percentage points)")
    _legend(fig)
    return fig


def word_figure(path):
    """Benefits on unusual spellings and costs on ordinary fields use the same x scale."""
    rows = index(path, ("suite", "model", "kind", "method"))
    methods = {
        "padded": "Outer padding",
        "gap": "Middle gap",
        "majority": "All views",
        "separated": "Separated views",
        "separated_letter": "One-letter edits",
    }
    cases = [
        ("repeat", "all", "(a)  Unusual spellings", "words"),
        ("matched_repeat", "pair", "(b)  Both spellings", "pairs"),
        ("ordinary", "all", "(c)  Ordinary fields", "fields"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 3.7), sharey=True, sharex=True)
    fig.subplots_adjust(wspace=0.15, left=0.166, right=0.983, bottom=0.18, top=0.75)
    for ax, (suite, kind, title, unit) in zip(axes, cases, strict=True):
        _forest(ax)
        sizes = set()
        for i, method in enumerate(methods):
            for j, m in enumerate(MODELS):
                record = rows[suite, m, kind, method]
                sizes.add(int(record["n"]))
                values = np.array([float(record[k]) for k in ("delta", "low", "high")]) * 100
                _mark(ax, -i - (j - 1) * 0.22, values, m)
        if len(sizes) != 1:
            raise ValueError("Unpaired word results")
        ax.set_title(f"{title}\n{sizes.pop()} {unit}", loc="left")
        ax.set_ylim(0.44 - len(methods), 0.55)
    axes[0].set_yticks(-np.arange(len(methods)), list(methods.values()))
    axes[1].set_xlabel("Exact-match change from the unmodified image (percentage points)")
    _legend(fig)
    return fig


def export(fig, stem, formats):
    Path(stem).parent.mkdir(parents=True, exist_ok=True)
    try:
        for kind in formats:
            info = {"Date": None} if kind == "svg" else None
            path = Path(stem).with_suffix("." + kind)
            fig.savefig(path, dpi=220, metadata=info)
            if kind == "svg":
                # Matplotlib wraps long SVG paths with a space before each newline.
                lines = path.read_text(encoding="utf8").splitlines()
                path.write_text("".join(s.rstrip() + "\n" for s in lines), encoding="utf8")
    finally:
        plt.close(fig)


def render(*, stops, routes, scores, cohort, systems, output, formats, positions=None, words=None):
    with mpl.rc_context(STYLE):
        export(stopping_figure(stops, routes), output / "stopping", formats)
        export(accuracy_figure(scores, cohort, systems), output / "accuracy", formats)
        if words:
            export(word_figure(words), output / "words", formats)
        if positions:
            export(position_figure(*positions), output / "position", formats)
