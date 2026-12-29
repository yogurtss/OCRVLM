"""Score stability of free reads before filtering changes for format or consensus."""

from collections import defaultdict

from ..interventions.formula_phase import PLACES, summarize
from .dataset_scores import hme_hit


def controls(baseline, results):
    out = defaultdict(dict)
    if not results or results.keys() != baseline.keys():
        raise ValueError("Unpaired formula predictions")
    for key, trial in results.items():
        choices = summarize(baseline[key]["pred"], trial["phase"])
        if choices["pooled"] != trial["pred"]:
            raise ValueError("Inconsistent pooled decision")
        for name, text in choices.items():
            if name != "pooled":
                out["phase_" + name][key] = dict(pred=text)
    return out


def body(text):
    text = "".join(text.split())
    for left, right in ((r"\[", r"\]"), ("$$", "$$"), (r"\(", r"\)"), ("$", "$")):
        if text.startswith(left) and text.endswith(right):
            return text[len(left) : -len(right)]
    return text


def stability(rows, results):
    mixed = unstable = none = forms = capped = skipped = 0
    for row in rows:
        item = results[row["sample_id"]]["phase"]
        if item.get("skipped"):
            skipped += 1
            continue
        views = [item["views"][k] for k in PLACES]
        if any(r["truncated"] for r in views):
            capped += 1
        hits = [hme_hit(row, r["pred"]) for r in views]
        variants = len({r["pred"] for r in views})
        mixed += int(len(set(hits)) > 1)
        unstable += int(variants > 1)
        forms += variants
        none += int(not any(hits))
    return dict(
        phase_skipped=skipped,
        phase_capped=capped,
        phase_mixed=mixed,
        phase_unstable=unstable,
        phase_forms=forms,
        phase_all_miss=none,
    )


def matches(rows, system):
    """Keep literal and unwrapped text separate from the shared token-based body_exact."""
    preds = [system[r["sample_id"]]["pred"] for r in rows]
    return dict(
        raw_exact=sum(s == r["gt"] for s, r in zip(preds, rows, strict=True)),
        unwrapped_exact=sum(body(s) == body(r["gt"]) for s, r in zip(preds, rows, strict=True)),
    )
