"""Paired line-level and corpus metrics for the single-reader study."""

from .behavior import distance
from .dataset_scores import compare, evaluate
from .public_mini import text_content


def compare_text(rows, base, preds, *, intervals=True):
    a = evaluate(rows, base)
    b = evaluate(rows, preds)
    stats = compare(a, b, interval=intervals)
    n = old = new = completed = switches = capped = 0
    for r in rows:
        k = r["sample_id"]
        ref = text_content(r["gt"])
        n += len(ref)
        old += distance(ref, text_content(base[k]["pred"]))
        new += distance(ref, text_content(preds[k]["pred"]))
        completed += int(bool(preds[k].get("changes")))
        switches += int(base[k]["pred"] != preds[k]["pred"])
        capped += int(bool(preds[k].get("at_limit")))
    return dict(
        **stats, base_metric=a[0][stats["metric"]], base_edits=a[0]["edits"],
        content_chars=n, content_edits=new, base_content_edits=old,
        changed=switches, intervened=completed, capped=capped,
    )
