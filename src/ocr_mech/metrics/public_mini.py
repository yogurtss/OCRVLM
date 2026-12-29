"""Paired block metrics for the fixed public diagnostic split, independent of decoding."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import numpy as np
from scipy.stats import beta

from ..interventions.view_replay import well_formed_table
from .behavior import distance
from .formula_metrics import formula_canon_cer
from .table_teds import compute_teds


def formula_tokens(text):
    """Conservative LaTeX token edits. Do not conflate symbol or font commands."""
    s = text.strip()
    for left, right in [(r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")]:
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            s = s[len(left) : -len(right)]
            break
    tokens = re.findall(r"\\[a-zA-Z]+|\\.|\S", s)
    invisible = {r"\left", r"\right", r"\,", r"\!", r"\;", r"\:", r"\quad", r"\qquad"}
    tokens = [t for t in tokens if t not in invisible]
    # Only unwrap a single alphanumeric sub/superscript. Preserve nested groups.
    result = []
    i = 0
    while i < len(tokens):
        if (
            tokens[i] in ("^", "_")
            and i + 3 < len(tokens)
            and tokens[i + 1] == "{"
            and tokens[i + 2].isalnum()
            and tokens[i + 3] == "}"
        ):
            result.extend([tokens[i], tokens[i + 2]])
            i += 4
        else:
            result.append(tokens[i])
            i += 1
    return result


def compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text))


def error(ref, pred):
    return distance(ref, pred) / max(1, len(ref))


def formula_parts(text):
    """Separate ordinary equation labels from mathematical content, without inferring tags."""
    pattern = r"\\tag\*?\s*\{([^{}]*)\}"
    tags = [compact(tag) for tag in re.findall(pattern, text)]
    body = re.sub(pattern, "", text)
    return formula_tokens(body), tags


def text_content(s):
    return "".join(c for c in s if c.isalnum())


def paddle_rectangles(text):
    """Normalize unambiguous PaddleX span encodings for *both* sides of scoring.

    PaddleX counts <xcel> along the top and left edges as well as the interior
    of a double span. Our strict OTSL parser needs explicit <lcel>/<ucel> edges.
    Resolve only complete, disjoint rectangles. Never infer or pad a missing slot.
    """
    if "<xcel>" not in text or well_formed_table(text) or "<table" in text.lower():
        return text
    rows = text.strip().split("<nl>")
    if rows.pop() or not rows:
        return text
    grid = [re.findall(r"<([feulx])cel>", s) for s in rows]
    height, width = len(grid), len(grid[0])
    if not width or any(len(row) != width for row in grid):
        return text
    slots = {}
    for i, row in enumerate(grid):
        for j, tag in enumerate(row):
            if tag not in "fe":
                continue
            right, bottom = j + 1, i + 1
            while right < width and row[right] in "lx":
                right += 1
            while bottom < height and grid[bottom][j] in "ux":
                bottom += 1
            for r in range(i, bottom):
                for c in range(j, right):
                    if (r, c) in slots:
                        return text
                    label = tag if (r, c) == (i, j) else "l" if r == i else "u" if c == j else "x"
                    if grid[r][c] != label and grid[r][c] != "x":
                        return text
                    slots[r, c] = label
    if len(slots) != height * width:
        return text
    labels = iter(slots[r, c] for r in range(height) for c in range(width))
    result = re.sub(r"<[feulx]cel>", lambda _: f"<{next(labels)}cel>", text)
    return result if well_formed_table(result) else text


@lru_cache(maxsize=8192)
def measures(task, gt, pred):
    if task == "table":
        gt, pred = paddle_rectangles(gt), paddle_rectangles(pred)
        teds, structure = compute_teds(gt, pred)
        valid = well_formed_table(pred)
        return {
            "TEDS": teds,
            "TEDS-S": structure,
            "valid_grid": int(valid),
            "strict_structure": int(valid and structure == 1),
            "exact": int(valid and teds == 1),
        }
    if task == "formula":
        ref, hyp = formula_tokens(gt), formula_tokens(pred)
        expr, labels = formula_parts(gt)
        proposed, assigned = formula_parts(pred)
        return {
            "token_error": error(ref, hyp),
            "exact": int(ref == hyp),
            "body_token_error": error(expr, proposed),
            "body_exact": int(expr == proposed),
            "tag_exact": int(labels == assigned),
            "legacy_CER": formula_canon_cer(gt, pred),
            "raw_CER": error(compact(gt), compact(pred)),
        }
    if task == "text":
        ref, hyp = compact(gt), compact(pred)
        return {
            "CER": error(ref, hyp),
            "content_CER": error(text_content(ref), text_content(hyp)),
            "exact": int(ref == hyp),
            "space_CER": error(" ".join(gt.split()), " ".join(pred.split())),
            "digits_exact": int(re.findall(r"\d+", ref) == re.findall(r"\d+", hyp)),
            "latin_exact": int(re.findall("[A-Za-z]+", ref) == re.findall("[A-Za-z]+", hyp)),
        }
    raise ValueError(task)


PRIMARY = {"table": "TEDS", "text": "CER", "formula": "token_error"}


def higher(metric):
    return not metric.endswith(("CER", "token_error"))


def paired_interval(delta, groups, seed=20261226, draws=10000):
    """Paired document bootstrap, preserving each resampled group's entire set of blocks."""
    if not len(groups) or len(groups) != len(delta) or draws < 1:
        raise ValueError("Expected paired nonempty groups and a positive number of draws")
    if not np.any(delta):
        return [0.0, 0.0]
    _, inv = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inv)
    sums = np.bincount(inv, weights=delta)
    return list(_group_interval(tuple(sizes.tolist()), tuple(sums.tolist()), seed, draws))


@lru_cache(maxsize=256)
def _group_interval(counts, totals, seed, draws):
    """Different selectors often emit the same edits. Cache their sufficient statistics."""
    sizes, sums = np.array(counts), np.array(totals)
    rng = np.random.default_rng(seed)
    boot = np.empty(draws)
    # Bound memory on the server without changing the seeded sequence of groups.
    chunk = max(1, 500000 // len(sizes))
    for start in range(0, draws, chunk):
        block = boot[start : start + chunk]
        indices = rng.integers(len(sizes), size=(len(block), len(sizes)))
        block[:] = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    return tuple(np.quantile(boot, [0.025, 0.975]).tolist())


def harm_bound(harm, correct):
    """One-sided 95% exact binomial upper bound for independent baseline-correct items."""
    if not correct:
        return None
    if harm == correct:
        return 1.0
    return float(beta.ppf(0.95, harm + 1, correct - harm))


def summarize(rows, base, predictions):
    task = rows[0]["task"]
    ref, out = [], []
    for row in rows:
        key = row["sample_id"]
        for dest, record in ((ref, base[key]), (out, predictions[key])):
            values = measures(task, row["gt"], record["pred"])
            if row.get("source") == "ocrbench_hme":
                # Use the first reference for primary reporting. Alternative labels are
                # a sensitivity check, never used to select the emitted expression.
                refs = [row["gt"], *row["meta"]["alternatives"]]
                best = min(measures(task, t, record["pred"])["token_error"] for t in refs)
                values = dict(values, any_ref_token_error=best, any_ref_exact=int(best == 0))
            dest.append(values)
    groups = [r["group_id"] for r in rows]
    metrics = {}
    for metric in ref[0]:
        x = np.array([r[metric] for r in ref])
        y = np.array([r[metric] for r in out])
        delta = y - x
        benefit = delta if higher(metric) else -delta
        metrics[metric] = {
            "baseline": float(x.mean()),
            "method": float(y.mean()),
            "delta": float(delta.mean()),
            "ci95": paired_interval(delta, groups),
            "wins": int((benefit > 1e-9).sum()),
            "losses": int((benefit < -1e-9).sum()),
        }
    correct = sum(r["exact"] for r in ref)
    harm = metrics["exact"]["losses"]
    ids = [r["sample_id"] for r in rows]
    durations = [predictions[k]["latency_s"] for k in ids]
    correct_docs = {g for g, r in zip(groups, ref, strict=True) if r["exact"]}
    harmed_docs = {
        g for g, r, p in zip(groups, ref, out, strict=True) if r["exact"] and not p["exact"]
    }
    return {
        "n": len(ids),
        "groups": len(set(groups)),
        "metrics": metrics,
        "baseline_exact": correct,
        "correct_to_wrong": harm,
        "wrong_to_correct": metrics["exact"]["wins"],
        "retention": (correct - harm) / correct if correct else None,
        "harm_upper95": harm_bound(harm, correct) if len(set(groups)) == len(ids) else None,
        "groups_with_correct": len(correct_docs),
        "groups_harmed": len(harmed_docs),
        "group_harm_upper95": harm_bound(len(harmed_docs), len(correct_docs)),
        "changes": sum(predictions[k]["pred"] != base[k]["pred"] for k in ids),
        "truncated": sum(predictions[k]["at_limit"] for k in ids),
        "latency_ratio": sum(durations) / sum(base[k]["latency_s"] for k in ids),
        "p50_s": float(np.median(durations)),
        "p95_s": float(np.quantile(durations, 0.95)),
    }
