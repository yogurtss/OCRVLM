import random
from itertools import product


def groups(cfg):
    dataset, limits = cfg["dataset"], cfg["limits"]
    families = dataset["families"][: limits["groups"]]
    n = len(families)
    if n < 3 or len({row[0] for row in families}) != n:
        raise ValueError("Need at least three unique template families")
    levels = limits["evidence"]
    cross = limits.get("cross_evidence", False)
    if not levels or (cross and limits["groups"] % (len(levels) * n)):
        raise ValueError("Use complete blocks of families and evidence levels")
    rng = random.Random(cfg["seed"])
    rng.shuffle(families)
    n_discovery = min(n - 2, round(n * 0.5))
    n_selection = max(1, round(n * 0.2))
    splits = ["discovery"] * n_discovery + ["selection"] * n_selection
    seen = {}
    for i in range(limits["groups"]):
        index, variant = i % n, i // n
        family, a, ca, b, cb, normal = families[index]
        if (
            len(a) != len(b)
            or len(ca) != 1
            or len(cb) != 1
            or ca == cb
            or a == b
            or normal[-2] == normal[-1]
        ):
            raise ValueError(f"Invalid family {family}")
        split = splits[index] if index < len(splits) else "heldout"
        for key in (a, b, normal, tuple(sorted((ca, cb)))):
            if seen.setdefault(key, split) != split:
                raise ValueError(f"Lexical leakage for {key}")
        block = variant // len(levels) if cross else variant
        tag = f"{block:03d} " if block else ""
        level = levels[(variant + (index if cross else 0)) % len(levels)]
        prefixes = [tag + x + dataset["separator"] for x in (a, b)]
        common = dict(
            template_id=family,
            split=split,
            seed=cfg["seed"],
            language=dataset["language"],
            task="text",
            source="project synthetic templates",
            variant=variant,
        )
        group = f"q{i:05d}"
        quartet = []
        for v, p in product(range(2), repeat=2):
            start = len(prefixes[p])
            quartet.append(
                dict(
                    **common,
                    group_id=group,
                    kind="quartet",
                    sample_id=group + "_" + "AB"[v] + "AB"[p],
                    visual="AB"[v],
                    prior="AB"[p],
                    candidate_a=ca,
                    candidate_b=cb,
                    gt=prefixes[p] + (ca, cb)[v],
                    canonical=prefixes[p] + (ca, cb)[p],
                    prefix_gt=prefixes[p],
                    target_span=[start, start + 1],
                    evidence_level=level,
                )
            )
        yield quartet

        group = f"n{i:05d}"
        # Natural controls are always clear, so use a unique prefix on each pass.
        normal = (f"{variant:03d} " if variant else "") + normal
        swapped = normal[:-2] + normal[-2:][::-1]
        yield [
            dict(
                **common,
                group_id=group,
                kind=kind,
                sample_id=group + "_" + kind,
                gt=text,
                canonical=normal,
                prefix_gt=normal[:-2],
                target_span=[len(normal) - 2, len(normal)],
                evidence_level="clear",
            )
            for kind, text in (("normal", normal), ("swap", swapped))
        ]
