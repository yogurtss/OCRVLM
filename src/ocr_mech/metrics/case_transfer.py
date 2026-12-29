"""Exact word and ASCII case sensitivity on one fixed set of form crops."""

from collections import Counter

from .paired_blocks import exchange, holm
from .word_repair import differences

PRIMARY = (
    ("raw", "case_only"),
    ("letter_match", "case_gap"),
    ("vlm_pad", "vlm_gap"),
)


def form(word):
    return ("upper" if word.isupper() else "lower" if word.islower() else
            "title" if word.istitle() else "mixed")


def compare(rows, predictions):
    if (not rows or {r["sample_id"] for r in rows} != predictions.keys()
            or len(rows) != len(predictions)):
        raise ValueError("Every word must be scored once")
    for row in rows:
        if not row["gt"].isascii() or not row["gt"].isalpha():
            raise ValueError("Only ASCII word inputs were selected")
    forms = {"all": rows}
    for r in rows:
        forms.setdefault(form(r["gt"]), []).append(r)
    for name, group in forms.items():
        data = [predictions[r["sample_id"]] for r in group]
        texts = [r["gt"] for r in group]
        pairs = [("raw", k) for k in data[0]] + list(PRIMARY[1:])
        for left, right in pairs:
            outcome = differences(group, data, left, right)
            page = Counter()
            folded = before = case_gain = case_loss = 0
            for r, gt, obs in zip(group, texts, data, strict=True):
                a, b = obs[left], obs[right]
                page[r["group_id"]] += int(b == gt) - int(a == gt)
                same = a != b and a.isascii() and b.isascii() and a.lower() == b.lower()
                before += a.isascii() and a.lower() == gt.lower()
                folded += b.isascii() and b.lower() == gt.lower()
                case_gain += same and gt == b
                case_loss += same and gt == a
            if name == "all" and (left, right) in PRIMARY:
                outcome["probability"] = exchange(page.values())
            yield dict(form=name, folded_before=before, folded_after=folded,
                       case_gained=case_gain, case_lost=case_loss, **outcome)


def adjust(results, models):
    tests = [r for r in results if "probability" in r]
    expected = {(m, a, b) for m in models for a, b in PRIMARY}
    found = {(r["model"], r["reference"], r["method"]) for r in tests}
    if expected != found or len(tests) != len(expected):
        raise ValueError("Missing or repeated primary comparison")
    for r, q in zip(tests, holm([r["probability"] for r in tests]), strict=True):
        value = r.pop("probability")
        r.update(p_exact=str(value), p=float(value), p_holm=float(q))
