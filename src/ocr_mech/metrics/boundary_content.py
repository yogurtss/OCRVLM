"""Paired spelling and content checks against a fully isolated center-line read."""

from collections import Counter, defaultdict
from unicodedata import normalize

from ..interventions.line_scope import letters
from .dataset_scores import compare, evaluate


METHODS = ("original", "isolated", "first", "three", "stop", "first_stop", "three_stop")
NORMALIZERS = {
    "raw": lambda text: text,
    "nfkc": lambda text: normalize("NFKC", text),
    "letters": letters,
}


def checks(batch):
    """Verify prefix provenance and count within-batch replays that should be identical."""
    a, b = batch["original"]["ids"], batch["isolated"]["ids"]
    same = a[:1] == b[:1]
    for n, key in ((1, "first"), (3, "three")):
        borrowing = batch[key]["ids"]
        halted = batch[key + "_stop"]["ids"]
        if any(v[:n] != b[:n] for v in (borrowing, halted)) or borrowing[:len(halted)] != halted:
            raise ValueError("Unmatched donated prefix or extra ID on a stopped path")
    return dict(
        shared_opening=int(same),
        first_replay_drift=int(same and a != batch["first"]["ids"]),
        stop_replay_drift=int(same and batch["stop"]["ids"] != batch["first_stop"]["ids"]),
    )


def content_report(cases, flags):
    rows = defaultdict(list)
    checksums = Counter()
    outputs = {}
    for row, batch, single, masked in cases:
        key = row["sample_id"]
        if key in outputs:
            raise ValueError("Duplicate trace")
        outputs[key] = batch
        verified = checks(batch)
        checksums.update(verified)
        rows["all"].append(row)
        test = flags(batch["original"], batch["isolated"], single, masked)
        rows["same_first" if verified["shared_opening"] else "different_first"].append(row)
        for name in ("original_uncapped", "stable"):
            if test[name]:
                rows[name].append(row)
    for sample, selected in rows.items():
        for rule, norm in NORMALIZERS.items():
            reference = [dict(r, gt=norm(r["gt"])) for r in selected]
            variants = {
                k: {r["sample_id"]: dict(pred=norm(outputs[r["sample_id"]][k]["pred"]))
                    for r in selected} for k in METHODS
            }
            scored = {k: evaluate(reference, v) for k, v in variants.items()}
            contrasts = [(k, "isolated") for k in METHODS] + [("first_stop", "stop")]
            for name, ref in contrasts:
                matches = sum(v == variants[ref][i] for i, v in variants[name].items())
                yield dict(
                    sample=sample, all_rows=len(cases), **checksums, normalization=rule,
                    method=name, reference=ref, same=matches,
                    **compare(scored[ref], scored[name], interval=True),
                )
