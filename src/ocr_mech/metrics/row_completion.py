"""End-of-list behavior and pre-specified controlled effects on last-digit and stop logits."""

import re
from statistics import fmean

import numpy as np

from .paired_blocks import exchange, holm


def outcome(text, anchor, truth):
    """Locate the last bracketed two-digit ID. A dropped row is a failure, never a correct stop."""
    raw = re.sub(r"\s", "", text).replace("（", "(").replace("）", ")")
    word = f"({anchor})"
    found = word in raw
    tail = raw.rsplit(word, 1)[1] if found else ""
    numbers = "".join(c for c in tail if c.isdecimal())
    return dict(
        found=int(found), overrun=int(bool(tail)), digit=int(bool(numbers)),
        correct=int(found and (not tail if not truth else numbers == truth)),
        five=int(numbers == "5"), seven=int(numbers == "7"),
    )


def contrasts(readings):
    """The two prior numbers are fixed within a panel. Never condition on a free read."""
    def stops(im, prefix):
        return readings[im][prefix]["continue_log_odds"]

    def number(im, prefix):
        return readings[im][prefix]["five_over_seven"]

    def crossed(fn, a, b):
        visual = fmean(fn(a, k)-fn(b, k) for k in (a, b))
        history = fmean(fn(k, a)-fn(k, b) for k in (a, b))
        return visual, history

    visual, history = crossed(stops, "five", "none")
    digits, past = crossed(number, "five", "seven")
    return dict(
        visual=visual, history=history, digit_visual=digits, digit_history=past,
        printed_after_five=stops("five", "five")-stops("none", "five"),
        printed_after_none=stops("five", "none")-stops("none", "none"),
        same_length=fmean(stops(k, "five")-stops(k, "front") for k in ("five", "none")),
        print_mirror=fmean(stops("five", k)-stops("mirror", k) for k in ("five", "none")),
        present=stops("conflict", "five")-stops("five", "five"),
        contradictory=number("match", "five")-number("conflict", "five"),
    )


def summary(model, trials, seed):
    for scope in ("all", "en", "zh"):
        sample = [v for v in trials if scope == "all" or v["language"] == scope]
        head = dict(model=model, language=scope, n=len(sample))
        effects = [contrasts(v["logits"]) for v in sample]
        for i, e in enumerate(effects):
            free = sample[i]["free"]

            def hit(view, k, arm="raw", readings=free):
                return readings[view][arm][k]

            e.update(
                induced=hit("five", "digit")-hit("none", "digit"),
                correct=hit("five", "correct", "guard")-hit("five", "correct"),
                hurt=hit("conflict", "correct")-hit("conflict", "correct", "guard"),
            )
        rng = np.random.default_rng(seed)
        take = rng.integers(0, len(sample), (4000, len(sample)))
        for k in effects[0]:
            values = np.array([e[k] for e in effects])
            high, low = sum(values > 0), sum(values < 0)
            ci = np.quantile(values[take].mean(1), [0.025, 0.975])
            primary = scope == "all" and k in {"visual", "history", "digit_visual",
                                               "digit_history", "induced"}
            yield dict(**head, effect=k, mean=float(values.mean()), low=float(ci[0]),
                       high=float(ci[1]), positive=int(high), negative=int(low),
                       p=float(exchange(np.sign(values).astype(int).tolist())) if primary else "",
                       p_holm="")


def adjust(rows):
    selected = [r for r in rows if r["p"] != ""]
    if len(selected) != 15:
        raise ValueError("Incomplete sign-test family")
    for r, p in zip(selected, holm([r["p"] for r in selected]), strict=True):
        r["p_holm"] = p
