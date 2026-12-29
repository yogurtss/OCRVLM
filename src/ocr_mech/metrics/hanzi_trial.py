"""Character errors and strict paired line scores; no alignment with the target is required."""

from collections import Counter, defaultdict

from .classical_trial import errors
from .printed_pairs import normalize


def aggregate(observations, model):
    counts = defaultdict(Counter)
    pairs = defaultdict(dict)
    ids = set()
    methods = None
    for row, texts in observations:
        if methods is None:
            methods = set(texts)
        if set(texts) != methods or row["sample_id"] in ids:
            raise ValueError("Duplicate line or missing system")
        ids.add(row["sample_id"])
        gt = row["gt"]
        n = errors(gt, texts["native"])
        a = row["form"] == "normal"
        face, size = row["face"], str(row["size"])
        for method, pred in texts.items():
            d = errors(gt, pred)
            good = int(d == 0)
            stats = Counter(
                lines=1,
                chars=len(normalize(gt)),
                errors=d,
                exact=good,
                normal=int(a),
                normal_exact=good * int(a),
                altered=int(not a),
                altered_exact=good * int(not a),
                improved=int(d < n),
                worse=int(d > n),
                spoiled=int(n == 0 and d > 0),
                same_length=int(len(pred) == len(gt)),
                fixed=int(n > 0 and d == 0),
                changed=int(pred != texts["native"]),
            )
            for subset in [
                "all",
                face,
                size,
                face + "_" + size,
                "seen" if face == "msyh.ttc" else "unseen",
            ]:
                counts[subset, method].update(stats)
                k = (subset, method, row["group_id"], face, size)
                if row["form"] in pairs[k]:
                    raise ValueError("Duplicate intervention")
                pairs[k][row["form"]] = good
    for (subset, method, *_), group in pairs.items():
        if set(group) != {"normal", "altered"}:
            raise ValueError("Missing member of pair")
        counts[subset, method].update(pairs=1, both=int(all(group.values())))
    for (subset, method), stats in counts.items():
        yield dict(
            model=model,
            split="hanzi",
            subset=subset,
            method=method,
            **stats,
            cer=stats["errors"] / stats["chars"],
        )
