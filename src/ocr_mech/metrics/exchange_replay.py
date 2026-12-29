"""Track unbatched source recovery and separate API drift from batch drift."""

from collections import Counter, defaultdict

from ..interventions.line_scope import letters
from .margin_exchange import summarize


def differences(a, b, measured_a, measured_b):
    return dict(
        different_ids=int(a["ids"] != b["ids"]),
        different_text=int(a["pred"] != b["pred"]),
        different_content=int(letters(a["pred"]) != letters(b["pred"])),
        different_limit=int(a["truncated"] != b["truncated"]),
        different_source=int(any(measured_a[k] != measured_b[k] for k in ("own", "alien"))),
        both_alien=int(measured_a["alien"] and measured_b["alien"]),
        both_own=int(measured_a["own"] and measured_b["own"]),
    )


def contrast(arms, scores, primary):
    if not (arms.keys() == scores.keys() == {"single", "api", "batch", "features"}):
        raise ValueError("Require all four generation settings")
    results = {}
    for a, b in (("api", "batch"), ("single", "api"), ("single", "batch"),
                 ("single", "features"), ("batch", "features")):
        for key in ("original", "swapped"):
            result = differences(arms[a][key], arms[b][key], scores[a][key], scores[b][key])
            results[a + "_vs_" + b, key] = result
    for key in ("original", "original_filtered"):
        ids = primary[key]["token_ids"]
        if len(ids) != primary[key]["n_tokens"]:
            raise ValueError("Incomplete generation history")
        results["single_vs_matrix", key] = dict(
            different_ids=int(arms["single"][key]["ids"] != ids[:160])
        )
    return results


def aggregate(pairs):
    totals = defaultdict(Counter)
    for pair in pairs:
        for _, diagnostics in pair:
            for k, v in diagnostics.items():
                totals[k].update(v)
    n = 2 * len(pairs)
    for record in summarize([[r for r, _ in pair] for pair in pairs]):
        yield dict(analysis="exchange", **record)
    for (analysis, name), row in totals.items():
        for k, v in row.items():
            yield dict(analysis=analysis, n=n, pairs=len(pairs), condition=name, metric=k,
                       total=v, mean=v / n)
