"""Dataset-level paired scoring for frozen, already matched OCR predictions."""

from collections import Counter, defaultdict
from functools import lru_cache
from statistics import fmean

import numpy as np

from .behavior import edit_grid
from .omni_edit import edit_counts, page_id
from .table_teds import compute_teds

VIS = "VisCGEC"
CASIA = "CASIA-HWDB2-line"
HME = "OCRBench-HME100k"
OMNI = "OmniDocBench"
REAL = "Real5-OmniDocBench"

DATASETS = {
    "viscgec": VIS,
    "casia_hwdb2": CASIA,
    "ocrbench_hme": HME,
    "omnidocbench_block": OMNI,
    "omnidoc_real_plain": OMNI,
    "real5_omnidocbench_block": REAL,
}


@lru_cache(maxsize=16384)
def line_counts(gt: str, pred: str):
    """Use raw code points. Minimize gaps among alignments of minimal edit cost."""
    n, m = len(gt), len(pred)
    if not n:
        raise ValueError("Missing line transcription")
    if gt == pred:
        return n, n, 0, 0, n, n
    edits, gaps = divmod(edit_grid(gt, pred)[-1][-1], n + m + 1)
    # I+D = gaps, I-D = m-n. CR ignores insertions, AR includes them.
    insertions = (gaps + m - n) // 2
    positional = sum(x == y for x, y in zip(gt, pred, strict=False))
    overlap = sum((Counter(gt) & Counter(pred)).values())
    return n, m, edits, insertions, positional, overlap


def line_summary(dataset, counts):
    n, m, edits, insertions, matches, overlap = map(sum, zip(*counts, strict=True))
    result = {"chars": n, "predicted": m, "edits": edits}
    if dataset == CASIA:
        return dict(
            **result, insertions=insertions, ar=1 - edits / n, cr=1 - (edits - insertions) / n
        )
    if dataset != VIS:
        raise ValueError(dataset)
    # VisCGEC evaluation.py uses zip for accuracy and a per-line multiset for TP.
    return dict(
        **result,
        cer=edits / n,
        char_accuracy=matches / n,
        precision=overlap / m if m else 0.0,
        recall=overlap / n,
        f1=2 * overlap / (n + m),
    )


def hme_hit(row, pred):
    """OCRBench's case-sensitive HME100k substring test, including alternative answers."""

    def key(text):
        return text.strip().replace("\n", "").replace(" ", "")

    answers = [row["gt"], *row.get("meta", {}).get("alternatives", [])]
    if any(not key(a) for a in answers):
        raise ValueError("Missing HME reference")
    hyp = key(pred)
    return int(any(key(a) in hyp for a in answers))


@lru_cache(maxsize=4096)
def matrix_pair(dataset, task, gt, pred):
    """Reproduce the repository matrix fields on already paired regions."""
    if task == "table":
        return compute_teds(gt, pred)
    return edit_counts(task, gt, pred)


def _page_units(rows, pairs):
    pages = defaultdict(lambda: [0, 0])
    groups = {}
    for row, (errors, size) in zip(rows, pairs, strict=True):
        page = page_id(row)
        if groups.setdefault(page, row["group_id"]) != row["group_id"]:
            raise ValueError("Conflicting source groups on one page")
        pages[page][0] += errors
        pages[page][1] += size
    if any(not n for _, n in pages.values()):
        raise ValueError("Empty page denominator")
    return [(groups[k], v / n, 1) for k, (v, n) in pages.items()]


def evaluate(rows, outputs, pair=matrix_pair):
    """Score one homogeneous slice. Return totals, per-region utility and resampling units."""
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique, nonempty rows")
    dataset, task = DATASETS[rows[0]["source"]], rows[0]["task"]
    if any(DATASETS[r["source"]] != dataset or r["task"] != task for r in rows):
        raise ValueError("Mixed dataset or task")
    gt = [r["gt"] for r in rows]
    pred = [outputs[r["sample_id"]]["pred"] for r in rows]
    groups = [r["group_id"] for r in rows]
    if dataset in (VIS, CASIA):
        if task != "text":
            raise ValueError(task)
        counts = [line_counts(x, y) for x, y in zip(gt, pred, strict=True)]
        stats = line_summary(dataset, counts)
        metric = "cer" if dataset == VIS else "ar"
        utility = [1 - c[2] / c[0] for c in counts]
        units = [
            (g, c[2] if dataset == VIS else c[0] - c[2], c[0])
            for g, c in zip(groups, counts, strict=True)
        ]
    elif dataset == HME:
        if task != "formula":
            raise ValueError(task)
        metric = "hit_rate"
        utility = [hme_hit(r, p) for r, p in zip(rows, pred, strict=True)]
        stats = {"hits": sum(utility), "hit_rate": fmean(utility)}
        units = [(g, u, 1) for g, u in zip(groups, utility, strict=True)]
    else:
        if task not in {"text", "formula", "table"} or not all(gt):
            raise ValueError("Expected paired nonempty document targets")
        values = [pair(dataset, task, x, y) for x, y in zip(gt, pred, strict=True)]
        if task == "table":
            metric = "teds"
            utility = [p[0] for p in values]
            stats = {"teds": fmean(utility), "teds_s": fmean(p[1] for p in values)}
            if len(values[0]) == 4:
                pages = _page_units(rows, [p[2:] for p in values])
                stats.update(table_edit=fmean(v for _, v, _ in pages), pages=len(pages))
            units = [(g, u, 1) for g, u in zip(groups, utility, strict=True)]
        else:
            metric = task + "_edit"
            utility = [1 - d / n for d, n in values]
            units = _page_units(rows, values)
            stats = {metric: fmean(v for _, v, _ in units), "pages": len(units)}
    return (
        dict(
            dataset=dataset, task=task, n=len(rows), groups=len(set(groups)), metric=metric, **stats
        ),
        utility,
        units,
    )


def paired_ci(before, after, *, seed=20261226, draws=10000):
    """Bootstrap matched groups. Recompute the corpus ratio for each resampled cohort."""
    if draws < 1 or not before:
        raise ValueError("Expected data and at least one draw")
    grouped = defaultdict(lambda: [0.0, 0])
    for (g, old, n), (h, new, m) in zip(before, after, strict=True):
        if g != h or n != m or not n:
            raise ValueError("Inconsistent resampling units")
        grouped[g][0] += new - old
        grouped[g][1] += n
    delta, size = np.array([grouped[g] for g in sorted(grouped)]).T
    if not np.any(delta):
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 512):
        idx = rng.integers(len(delta), size=(min(512, draws - start), len(delta)))
        samples.extend(delta[idx].sum(axis=1) / size[idx].sum(axis=1))
    return tuple(map(float, np.quantile(samples, [0.025, 0.975])))


def compare(reference, candidate, *, interval=False):
    """Delta in native units. A win always means better on the individual row."""
    old, a, u = reference
    new, b, v = candidate
    metric = old["metric"]
    if (metric, old["dataset"]) != (new["metric"], new["dataset"]):
        raise ValueError("Incompatible scores")
    tol = 1e-12
    perfect = [x >= 1 - tol for x in a]
    current = [y >= 1 - tol for y in b]
    result = dict(
        **new,
        delta=new[metric] - old[metric],
        wins=sum(y > x + tol for x, y in zip(a, b, strict=True)),
        losses=sum(y < x - tol for x, y in zip(a, b, strict=True)),
        base_perfect=sum(perfect),
        perfect=sum(current),
        rescued=sum(not x and y for x, y in zip(perfect, current, strict=True)),
        harmed=sum(x and not y for x, y in zip(perfect, current, strict=True)),
    )
    if interval:
        result["ci_low"], result["ci_high"] = paired_ci(u, v)
    return result
